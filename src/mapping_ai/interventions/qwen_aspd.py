"""Qwen3-8B ASPD (tueminh/wfd-runs: aspd/qwen3_aspd) vs. Native Layer-17 column & MLP interventions."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Iterator, Literal

import torch
from huggingface_hub import hf_hub_download
from torch import Tensor, nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from mapping_ai.paths import CHECKPOINTS_DIR

QWEN_ASPD_REPO_ID = "tueminh/wfd-runs"
QWEN_ASPD_PREFIX = "aspd/qwen3_aspd"
QWEN_BASE_MODEL_ID = "Qwen/Qwen3-8B"


def download_qwen3_aspd_artifacts(cache_dir: Path = CHECKPOINTS_DIR) -> tuple[Path, Path]:
    """Download ONLY qwen3_aspd experiment_config.yaml (3.8 KB) and model_500000.pth (2.42 GB)."""
    local_dir = cache_dir / "qwen3_aspd"
    local_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = hf_hub_download(
        repo_id=QWEN_ASPD_REPO_ID,
        filename=f"{QWEN_ASPD_PREFIX}/experiment_config.yaml",
        local_dir=str(cache_dir),
    )
    ckpt_path = hf_hub_download(
        repo_id=QWEN_ASPD_REPO_ID,
        filename=f"{QWEN_ASPD_PREFIX}/model_500000.pth",
        local_dir=str(cache_dir),
    )
    return Path(cfg_path), Path(ckpt_path)


def parse_qwen3_aspd_oproj(ckpt_path: Path) -> tuple[Tensor, Tensor]:
    """Extract U [C=36864, 4096] and V [4096, C=36864] for model.layers.17.self_attn.o_proj."""
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    u_tensor = None
    v_tensor = None
    for k, v in sd.items():
        if "layers.17" in k or "layers-17" in k:
            if k.endswith(".U"):
                u_tensor = v.detach().float().clone()
            elif k.endswith(".V"):
                v_tensor = v.detach().float().clone()
    del sd
    if u_tensor is None or v_tensor is None:
        raise KeyError(f"Could not find Layer-17 o_proj U/V in {ckpt_path}")
    assert u_tensor.shape[1] == 4096 and v_tensor.shape[0] == 4096, (
        u_tensor.shape,
        v_tensor.shape,
    )
    assert u_tensor.shape[0] == v_tensor.shape[1]
    return u_tensor, v_tensor


def load_qwen3_and_aspd(
    device: str = "cuda",
    cache_dir: Path = CHECKPOINTS_DIR,
) -> tuple[nn.Module, AutoTokenizer, Tensor, Tensor]:
    """Load Qwen/Qwen3-8B in BF16 and Layer-17 o_proj ASPD matrices (U, V) on CPU."""
    _, ckpt_path = download_qwen3_aspd_artifacts(cache_dir)
    u_cpu, v_cpu = parse_qwen3_aspd_oproj(ckpt_path)
    tok = AutoTokenizer.from_pretrained(QWEN_BASE_MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        QWEN_BASE_MODEL_ID,
        dtype=torch.bfloat16,
        device_map={"": 0} if device == "cuda" else None,
        attn_implementation="sdpa",
    )
    if device != "cuda":
        model = model.to(device)
    model.eval().requires_grad_(False)
    return model, tok, u_cpu, v_cpu


def compute_aspd_delta(
    u_cpu: Tensor,
    v_cpu: Tensor,
    comp_indices: Iterable[int],
    target_fro_norm: float | None = None,
    head_only: int | None = None,
    head_dim: int = 128,
) -> Tensor:
    """Compute dW = u.T @ v.T in [d_out, d_in] convention for nn.Linear."""
    idxs = sorted(set(int(i) for i in comp_indices))
    if not idxs:
        return torch.zeros((u_cpu.shape[1], v_cpu.shape[0]), dtype=torch.float32)

    u = u_cpu[idxs].float()        # [s, d_out]
    v = v_cpu[:, idxs].float()     # [d_in, s]
    if head_only is not None:
        mask = torch.zeros_like(v)
        sl = slice(head_only * head_dim, (head_only + 1) * head_dim)
        mask[sl, :] = v[sl, :]
        v = mask

    delta = u.t() @ v.t()          # [d_out, d_in]
    if target_fro_norm is not None:
        nrm = float(delta.norm().item())
        if nrm > 1e-8:
            delta = delta * (float(target_fro_norm) / nrm)
    return delta


@contextmanager
def apply_qwen_linear_delta(
    linear_mod: nn.Linear,
    delta_cpu: Tensor,
    alpha: float = 1.0,
) -> Iterator[None]:
    """Subtract alpha * delta_cpu from nn.Linear.weight in-place and restore bit-for-bit."""
    if alpha == 0.0:
        yield
        return
    w = linear_mod.weight
    original = w.detach().clone()
    try:
        with torch.no_grad():
            w.sub_((alpha * delta_cpu).to(device=w.device, dtype=w.dtype))
        yield
    finally:
        with torch.no_grad():
            w.copy_(original)


@contextmanager
def apply_qwen_aspd_edit(
    model: nn.Module,
    u_cpu: Tensor,
    v_cpu: Tensor,
    comp_indices: Iterable[int],
    alpha: float = 1.0,
    target_fro_norm: float | None = None,
    head_only: int | None = None,
    layer_idx: int = 17,
) -> Iterator[None]:
    """Temporarily apply ASPD rank-1 weight edit to Qwen3 layers[layer_idx].self_attn.o_proj."""
    idxs = sorted(set(int(i) for i in comp_indices))
    if alpha == 0.0 or not idxs:
        yield
        return
    delta = compute_aspd_delta(
        u_cpu,
        v_cpu,
        idxs,
        target_fro_norm=target_fro_norm,
        head_only=head_only,
    )
    o_proj = model.model.layers[layer_idx].self_attn.o_proj  # type: ignore[attr-defined]
    with apply_qwen_linear_delta(o_proj, delta, alpha=alpha):
        yield


@contextmanager
def apply_qwen_native_column_edit(
    model: nn.Module,
    module_kind: Literal["oproj", "mlp_down"],
    col_indices: Iterable[int],
    alpha: float = 1.0,
    target_fro_norm: float | None = None,
    layer_idx: int = 17,
) -> Iterator[None]:
    """Temporarily scale/remove columns of native Layer-17 o_proj or mlp.down_proj."""
    idxs = sorted(set(int(i) for i in col_indices))
    if alpha == 0.0 or not idxs:
        yield
        return

    layer = model.model.layers[layer_idx]  # type: ignore[attr-defined]
    linear_mod: nn.Linear = (
        layer.self_attn.o_proj if module_kind == "oproj" else layer.mlp.down_proj
    )
    w = linear_mod.weight
    backup = w[:, idxs].detach().clone()
    try:
        with torch.no_grad():
            cols_f = backup.float()
            if target_fro_norm is not None:
                nrm = float(cols_f.norm().item())
                scale = alpha * (float(target_fro_norm) / max(nrm, 1e-8))
                w[:, idxs] = (cols_f * (1.0 - scale)).to(w.dtype)
            else:
                w[:, idxs] = (cols_f * (1.0 - float(alpha))).to(w.dtype)
        yield
    finally:
        with torch.no_grad():
            w[:, idxs] = backup


def get_native_column_delta(
    linear_mod: nn.Linear,
    col_indices: Iterable[int],
    target_fro_norm: float | None = None,
) -> Tensor:
    """Return dense [d_out, d_in] CPU float32 matrix representing column ablation of col_indices."""
    idxs = sorted(set(int(i) for i in col_indices))
    d_out, d_in = linear_mod.weight.shape
    delta = torch.zeros((d_out, d_in), dtype=torch.float32)
    if not idxs:
        return delta
    cols = linear_mod.weight[:, idxs].detach().float().cpu()
    if target_fro_norm is not None:
        nrm = float(cols.norm().item())
        if nrm > 1e-8:
            cols = cols * (float(target_fro_norm) / nrm)
    delta[:, idxs] = cols
    return delta


def attribute_qwen_layer17(
    model: nn.Module,
    u_cpu: Tensor,
    v_cpu: Tensor,
    prompt_batches: list[tuple[Tensor, Tensor, Tensor, Tensor]],
    layer_idx: int = 17,
) -> dict[str, Tensor]:
    """Parameter-grad-free attribution at Layer 17 for ASPD components, o_proj columns, and MLP neurons.

    Args:
        prompt_batches: list of ``(input_ids [B, T], attention_mask [B, T], target_ids [B], alt_ids [B])``.
    Returns:
        Dict with ``aspd_oproj`` [C], ``native_oproj`` [4096], ``native_mlp`` [12288] mean signed attributions.
    """
    dev = next(model.parameters()).device
    layer = model.model.layers[layer_idx]  # type: ignore[attr-defined]
    o_proj: nn.Linear = layer.self_attn.o_proj
    down_proj: nn.Linear = layer.mlp.down_proj

    u_dev = u_cpu.to(device=dev, dtype=torch.float32)
    v_dev = v_cpu.to(device=dev, dtype=torch.float32)
    w_oproj = o_proj.weight.detach().float()    # [4096, 4096]
    w_down = down_proj.weight.detach().float()   # [4096, 12288]

    sum_aspd = torch.zeros(u_cpu.shape[0], dtype=torch.float64, device=dev)
    sum_oproj = torch.zeros(o_proj.in_features, dtype=torch.float64, device=dev)
    sum_mlp = torch.zeros(down_proj.in_features, dtype=torch.float64, device=dev)
    n_tok = 0

    captured: dict[str, Tensor] = {}

    def layer_pre_hook(_mod: nn.Module, args: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
        h = args[0].detach().requires_grad_(True)
        return (h, *args[1:])

    def make_cap(key: str):
        def fwd_hook(_mod: nn.Module, args: tuple[Tensor, ...], out: Tensor) -> Tensor:
            captured[f"{key}_in"] = args[0].detach()
            captured[f"{key}_out"] = out
            out.retain_grad()
            return out

        return fwd_hook

    h_pre = layer.register_forward_pre_hook(layer_pre_hook)
    h_o = o_proj.register_forward_hook(make_cap("o"))
    h_m = down_proj.register_forward_hook(make_cap("m"))

    try:
        for input_ids, attn_mask, tgt_ids, alt_ids in prompt_batches:
            captured.clear()
            input_ids = input_ids.to(dev)
            attn_mask = attn_mask.to(dev)
            tgt_ids = tgt_ids.to(dev)
            alt_ids = alt_ids.to(dev)

            with torch.enable_grad():
                logits = model(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    use_cache=False,
                ).logits[:, -1, :].float()
                b_idx = torch.arange(input_ids.shape[0], device=dev)
                obj = (logits[b_idx, tgt_ids] - logits[b_idx, alt_ids]).sum()
                obj.backward()

            with torch.no_grad():
                # Attribute on final token position -1 where target decision is read
                x_o = captured["o_in"][:, -1, :].float()                 # [B, 4096]
                g_o = captured["o_out"].grad[:, -1, :].float()           # [B, 4096]
                x_m = captured["m_in"][:, -1, :].float()                 # [B, 12288]
                g_m = captured["m_out"].grad[:, -1, :].float()           # [B, 4096]

                # ASPD component attribution: ((x @ V) * (g @ U^T)).sum_batch
                a_aspd = (x_o @ v_dev) * (g_o @ u_dev.t())               # [B, C]
                sum_aspd += a_aspd.sum(dim=0).to(torch.float64)

                # Native o_proj input column attribution: x_j * (g @ W_[:, j])
                a_o = x_o * (g_o @ w_oproj)                              # [B, 4096]
                sum_oproj += a_o.sum(dim=0).to(torch.float64)

                # Native MLP neuron attribution: h_j * (g @ W_down[:, j])
                a_m = x_m * (g_m @ w_down)                               # [B, 12288]
                sum_mlp += a_m.sum(dim=0).to(torch.float64)

                n_tok += int(input_ids.shape[0])
    finally:
        h_pre.remove()
        h_o.remove()
        h_m.remove()

    denom = max(1, n_tok)
    return {
        "aspd_oproj": (sum_aspd / denom).detach().cpu().float(),
        "native_oproj": (sum_oproj / denom).detach().cpu().float(),
        "native_mlp": (sum_mlp / denom).detach().cpu().float(),
    }
