"""GPT-2 Small + ASPD (tueminh/wfd-runs) direct checkpoint loader, weight edits, and QK/OV bleed analysis."""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

import torch
from huggingface_hub import hf_hub_download
from torch import Tensor, nn
from transformers import AutoTokenizer, GPT2LMHeadModel

from mapping_ai.paths import CHECKPOINTS_DIR

ASPD_REPO_ID = "tueminh/wfd-runs"
ASPD_RUN_PREFIX = "aspd/gpt2_all_aspd"


@dataclass(frozen=True)
class ASPDComponentSpec:
    """Single rank-1 ASPD weight component: module path, component index, optional head restriction."""

    module: str  # e.g. "transformer.h.8.attn.c_attn.q_proj"
    idx: int
    head_only: int | None = None

    def label(self) -> str:
        base = f"{self.module}:{self.idx}"
        return f"{base}[h{self.head_only}]" if self.head_only is not None else base


def download_gpt2_aspd_artifacts(cache_dir: Path = CHECKPOINTS_DIR) -> tuple[Path, Path]:
    """Download ONLY gpt2_all_aspd experiment_config.yaml and model_250000.pth (~4.98 GB)."""
    local_dir = cache_dir / "gpt2_all_aspd"
    local_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = hf_hub_download(
        repo_id=ASPD_REPO_ID,
        filename=f"{ASPD_RUN_PREFIX}/experiment_config.yaml",
        local_dir=str(cache_dir),
    )
    ckpt_path = hf_hub_download(
        repo_id=ASPD_REPO_ID,
        filename=f"{ASPD_RUN_PREFIX}/model_250000.pth",
        local_dir=str(cache_dir),
    )
    return Path(cfg_path), Path(ckpt_path)


def parse_aspd_components(ckpt_path: Path) -> dict[str, dict[str, Tensor]]:
    """Load _components.<module>.{U, V} from ASPD checkpoint without requiring param-decomp."""
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    comps: dict[str, dict[str, Tensor]] = defaultdict(dict)
    for k, v in sd.items():
        if not k.startswith("components.") and not k.startswith("_components."):
            continue
        # Key format: components.<module_with_dots>.U or _components.<module>.U
        # Wait: param_decomp stores module names in ModuleDict where dots may be replaced or kept.
        parts = k.split(".")
        param_name = parts[-1]
        if param_name not in ("U", "V", "b_dec", "b_out"):
            continue
        mod_raw = ".".join(parts[1:-1])
        comps[mod_raw][param_name] = v.detach().float()
    return dict(comps)


def _normalize_module_key(raw_key: str, available_keys: Iterable[str]) -> str:
    """Resolve module key across dot vs dash/underscore naming conventions in ModuleDict."""
    avail = set(available_keys)
    if raw_key in avail:
        return raw_key
    # param_decomp often replaces '.' with '-' in nn.ModuleDict keys
    alt_dash = raw_key.replace(".", "-")
    if alt_dash in avail:
        return alt_dash
    alt_under = raw_key.replace(".", "_")
    if alt_under in avail:
        return alt_under
    raise KeyError(
        f"ASPD module {raw_key!r} not found; sample keys={sorted(avail)[:8]}"
    )


def _resolve_gpt2_conv1d_target(
    model: GPT2LMHeadModel,
    module_name: str,
) -> tuple[nn.Parameter, slice | None]:
    """Map an ASPD module name (e.g. transformer.h.8.attn.c_attn.q_proj) to (Conv1D.weight, out_slice)."""
    # Normalize possible '-' separators back to '.'
    norm = module_name.replace("-", ".")
    if norm.endswith(".q_proj"):
        parent_name = norm[: -len(".q_proj")]
        sl = slice(0, 768)
    elif norm.endswith(".k_proj"):
        parent_name = norm[: -len(".k_proj")]
        sl = slice(768, 1536)
    elif norm.endswith(".v_proj"):
        parent_name = norm[: -len(".v_proj")]
        sl = slice(1536, 2304)
    else:
        parent_name = norm
        sl = None

    mod = model.get_submodule(parent_name)
    if not hasattr(mod, "weight"):
        raise AttributeError(f"Submodule {parent_name!r} has no .weight")
    return mod.weight, sl  # Conv1D weight shape is [d_in, d_out]


def load_gpt2_and_aspd(
    device: str = "cuda",
    cache_dir: Path = CHECKPOINTS_DIR,
) -> tuple[GPT2LMHeadModel, AutoTokenizer, dict[str, dict[str, Tensor]]]:
    """Load GPT-2 Small (eager attention) and parsed ASPD rank-1 weight components."""
    _, ckpt_path = download_gpt2_aspd_artifacts(cache_dir)
    comps = parse_aspd_components(ckpt_path)
    tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
    model = GPT2LMHeadModel.from_pretrained("openai-community/gpt2", attn_implementation="eager")
    model = model.to(device=device, dtype=torch.float32).eval()
    model.requires_grad_(False)
    return model, tok, comps


@contextmanager
def apply_aspd_weight_edit(
    model: GPT2LMHeadModel,
    comps: dict[str, dict[str, Tensor]],
    specs: Iterable[ASPDComponentSpec],
    alpha: float = 1.0,
) -> Iterator[None]:
    """Temporarily subtract alpha * (v_c @ u_c^T) from GPT-2 Conv1D weights, then restore bit-for-bit.

    Deduplicates identical (module, idx, head_only) specs; if a full-layer edit and a head-only
    edit on the same component are passed, keeps the full-layer edit once.
    """
    # Deduplicate carefully
    by_comp: dict[tuple[str, int], set[int | None]] = defaultdict(set)
    for s in specs:
        key = _normalize_module_key(s.module, comps.keys())
        by_comp[(key, int(s.idx))].add(s.head_only)

    if alpha == 0.0 or not by_comp:
        yield
        return

    d_head = 64
    saved: list[tuple[nn.Parameter, slice | None, Tensor]] = []

    try:
        with torch.no_grad():
            for (mod_key, comp_idx), head_modes in by_comp.items():
                v_vec = comps[mod_key]["V"][:, comp_idx]  # [d_in]
                u_vec = comps[mod_key]["U"][comp_idx, :]  # [d_out]

                weight_param, base_sl = _resolve_gpt2_conv1d_target(model, mod_key)
                d_in, d_out = v_vec.shape[0], u_vec.shape[0]
                assert weight_param.shape[0] == d_in, (
                    f"{mod_key}: V d_in={d_in} != weight d_in={weight_param.shape[0]}"
                )

                if None in head_modes:
                    target_slices = [base_sl]
                    u_slices = [u_vec]
                else:
                    base_start = 0 if base_sl is None else base_sl.start
                    target_slices = []
                    u_slices = []
                    for h in sorted(h for h in head_modes if h is not None):
                        h_sl_local = slice(h * d_head, (h + 1) * d_head)
                        h_sl_global = slice(base_start + h * d_head, base_start + (h + 1) * d_head)
                        target_slices.append(h_sl_global)
                        u_slices.append(u_vec[h_sl_local])

                for w_sl, u_part in zip(target_slices, u_slices):
                    if w_sl is None:
                        backup = weight_param.data.detach().clone()
                        delta = (alpha * torch.outer(v_vec, u_part)).to(
                            device=weight_param.device, dtype=weight_param.dtype
                        )
                        weight_param.data.sub_(delta)
                    else:
                        backup = weight_param.data[:, w_sl].detach().clone()
                        delta = (alpha * torch.outer(v_vec, u_part)).to(
                            device=weight_param.device, dtype=weight_param.dtype
                        )
                        weight_param.data[:, w_sl].sub_(delta)
                    saved.append((weight_param, w_sl, backup))
        yield
    finally:
        with torch.no_grad():
            for weight_param, w_sl, backup in reversed(saved):
                if w_sl is None:
                    weight_param.data.copy_(backup)
                else:
                    weight_param.data[:, w_sl].copy_(backup)


def compute_structural_coupling(
    comps: dict[str, dict[str, Tensor]],
    spec_a: ASPDComponentSpec,
    spec_b: ASPDComponentSpec,
) -> dict[str, float]:
    """Compute structural alignment features between two ASPD rank-1 components."""
    ka = _normalize_module_key(spec_a.module, comps.keys())
    kb = _normalize_module_key(spec_b.module, comps.keys())
    ua = comps[ka]["U"][spec_a.idx]
    va = comps[ka]["V"][:, spec_a.idx]
    ub = comps[kb]["U"][spec_b.idx]
    vb = comps[kb]["V"][:, spec_b.idx]

    # Parse layer indices
    def get_layer(m: str) -> int:
        parts = m.replace("-", ".").split(".")
        for i, p in enumerate(parts):
            if p == "h" and i + 1 < len(parts):
                return int(parts[i + 1])
        return -1

    la = get_layer(ka)
    lb = get_layer(kb)

    # Bilinear QK inner product if same layer Q and K
    qk_bilinear_h6 = 0.0
    qk_bilinear_all_max = 0.0
    if la == lb and (
        ("q_proj" in ka and "k_proj" in kb) or ("k_proj" in ka and "q_proj" in kb)
    ):
        dots = []
        for h in range(12):
            sl = slice(h * 64, (h + 1) * 64)
            dots.append(float(ua[sl] @ ub[sl]) / 8.0)
        qk_bilinear_h6 = dots[6]
        qk_bilinear_all_max = max(abs(x) for x in dots)

    # Cross-component write->read overlap <u_a, v_b> when dimensions match (e.g. residual->resid)
    write_read_uv = float(ua @ vb) if ua.shape[0] == vb.shape[0] else 0.0
    write_read_vu = float(ub @ va) if ub.shape[0] == va.shape[0] else 0.0
    same_module_cos_u = (
        float((ua @ ub) / (ua.norm() * ub.norm() + 1e-8)) if ua.shape == ub.shape else 0.0
    )
    same_module_cos_v = (
        float((va @ vb) / (va.norm() * vb.norm() + 1e-8)) if va.shape == vb.shape else 0.0
    )

    return {
        "layer_a": float(la),
        "layer_b": float(lb),
        "layer_dist": float(abs(la - lb)),
        "same_layer": float(la == lb),
        "qk_bilinear_h6": qk_bilinear_h6,
        "qk_bilinear_all_max": qk_bilinear_all_max,
        "write_read_uv": write_read_uv,
        "write_read_vu": write_read_vu,
        "same_module_cos_u": same_module_cos_u,
        "same_module_cos_v": same_module_cos_v,
        "norm_prod": float(va.norm() * ua.norm() * vb.norm() * ub.norm()),
    }
