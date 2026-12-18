"""Second-order gradient attribution, rank-r LoRA adapters, and activation steering on Llama."""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterable, Iterator

import torch
from torch import Tensor, nn

from mapping_ai.interventions.llama_mlp import _get_llama_layers


def _get_embed_tokens(model: nn.Module) -> nn.Module:
    if hasattr(model, "model") and hasattr(model.model, "embed_tokens"):
        return model.model.embed_tokens
    if hasattr(model, "embed_tokens"):
        return model.embed_tokens
    raise AttributeError(f"Cannot locate embed_tokens on {type(model).__name__}")


def _task_chunks(task_slices: dict[str, slice], max_tasks_per_chunk: int = 2) -> list[list[str]]:
    names = list(task_slices.keys())
    return [names[i : i + max_tasks_per_chunk] for i in range(0, len(names), max_tasks_per_chunk)]


def _trim_left_pad(ids: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    """Slice away shared leading pad columns so micro-batches run at true sequence length."""
    valid_cols = (mask.sum(dim=0) > 0).nonzero(as_tuple=True)[0]
    if valid_cols.numel() == 0:
        return ids, mask
    first = int(valid_cols[0].item())
    return ids[:, first:], mask[:, first:]


def _iter_task_microbatches(
    task_slices: dict[str, slice],
    total_len: int,
    micro_batch_size: int = 10,
) -> list[tuple[str, list[int], int]]:
    batches: list[tuple[str, list[int], int]] = []
    for tname, sl in task_slices.items():
        idxs = list(range(*sl.indices(total_len)))
        n_t = len(idxs)
        for start in range(0, n_t, micro_batch_size):
            batches.append((tname, idxs[start : start + micro_batch_size], n_t))
    return batches


def compute_mlp_neuron_scale_gradients(
    model: nn.Module,
    batch_ids: Tensor,
    batch_mask: Tensor,
    task_slices: dict[str, slice],
    tgt_ids: Tensor,
    alt_ids: Tensor,
    max_tasks_per_chunk: int = 1,
    micro_batch_size: int = 10,
) -> dict[str, Tensor]:
    """Compute exact d(mean_margin_t)/d(scale_{l,i}) at s=1 in low-VRAM micro-batches.

    Returns `{task_name: float32_cpu_tensor[n_layers, d_mlp]}` while keeping model weights frozen.
    """
    _ = max_tasks_per_chunk
    layers = _get_llama_layers(model)
    n_layers = len(layers)
    d_mlp = int(layers[0].mlp.down_proj.weight.shape[1])
    device = next(model.parameters()).device
    embed_layer = _get_embed_tokens(model)

    task_accs: dict[str, Tensor] = {
        tname: torch.zeros((n_layers, d_mlp), dtype=torch.float32, device=device)
        for tname in task_slices
    }

    for tname, idxs, n_t in _iter_task_microbatches(task_slices, batch_ids.shape[0], micro_batch_size=micro_batch_size):
        idx_t = torch.tensor(idxs, dtype=torch.long, device=batch_ids.device)
        sub_ids, sub_mask = _trim_left_pad(batch_ids[idx_t].to(device), batch_mask[idx_t].to(device))
        sub_tgt = tgt_ids[idx_t].to(device)
        sub_alt = alt_ids[idx_t].to(device)
        handles = []

        def make_pre_hook(layer_idx: int, cur_task: str):
            def pre_hook(_mod: nn.Module, args: tuple[Tensor, ...]) -> None:
                h = args[0]  # [B_sub, T, d_mlp]
                if not h.requires_grad:
                    return
                h_detached = h.detach()

                def bwd_hook(grad_h: Tensor) -> None:
                    # loss divides by total n_t, so summing over micro-batches is exact
                    prod = h_detached.float() * grad_h.float()
                    task_accs[cur_task][layer_idx] += prod.sum(dim=(0, 1))

                h.register_hook(bwd_hook)

            return pre_hook

        for l in range(n_layers):
            handles.append(layers[l].mlp.down_proj.register_forward_pre_hook(make_pre_hook(l, tname)))

        try:
            with torch.enable_grad():
                embeds = embed_layer(sub_ids).detach().requires_grad_(True)
                logits_last = model(inputs_embeds=embeds, attention_mask=sub_mask, use_cache=False).logits[:, -1, :]
                row_idx = torch.arange(len(idxs), device=device)
                margins = logits_last[row_idx, sub_tgt].float() - logits_last[row_idx, sub_alt].float()
                loss = margins.sum() / float(n_t)
                loss.backward()
        finally:
            for h in handles:
                h.remove()

        del embeds, logits_last, margins, loss

    out_grads = {tname: acc.detach().cpu() for tname, acc in task_accs.items()}
    del task_accs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_grads


def compute_mlp_taylor_cross_terms(
    g0: dict[str, Tensor],
    g_a_eps: dict[str, Tensor],
    g_b_eps: dict[str, Tensor],
    neurons_a: Iterable[tuple[int, int]],
    neurons_b: Iterable[tuple[int, int]],
    task: str,
    eps: float = 0.10,
) -> tuple[float, float]:
    """Return `(overlap_slope, hessian_coeff)` such that Taylor term = alpha*overlap + alpha^2*hess."""
    sa = set((int(l), int(i)) for l, i in neurons_a)
    sb = set((int(l), int(i)) for l, i in neurons_b)
    inter = sa & sb
    b_minus_a = sb - sa
    a_minus_b = sa - sb

    g0_t = g0[task]
    ga_t = g_a_eps[task]
    gb_t = g_b_eps[task]

    overlap_slope = float(sum(g0_t[l, i].item() for l, i in inter))

    term_ab = float(sum((ga_t[l, i] - g0_t[l, i]).item() for l, i in b_minus_a))
    term_ba = float(sum((gb_t[l, i] - g0_t[l, i]).item() for l, i in a_minus_b))
    hess_coeff = -(term_ab + term_ba) / (2.0 * float(eps))
    return overlap_slope, hess_coeff


@dataclass
class LlamaLoRAAdapter:
    """Rank-r LoRA delta ΔW_l = B_l @ A_l on MLP down_proj layers."""

    adapter_id: str
    task: str
    polarity: float
    layers: list[int]
    rank: int
    lora_a: dict[int, Tensor]  # [r, d_mlp] float32 CPU
    lora_b: dict[int, Tensor]  # [d_model, r] float32 CPU

    def fro_norm_sq(self) -> float:
        total = 0.0
        for l in self.layers:
            b = self.lora_b[l]
            a = self.lora_a[l]
            # Exact low-rank ||B A||_F^2 = tr((B^T B)(A A^T))
            btb = b.t() @ b
            aat = a @ a.t()
            total += float(torch.sum(btb * aat).item())
        return max(total, 0.0)


def fit_llama_lora_adapter(
    model: nn.Module,
    adapter_id: str,
    task: str,
    layers_idx: list[int],
    fit_ids: Tensor,
    fit_mask: Tensor,
    tgt_ids: Tensor,
    alt_ids: Tensor,
    polarity: float = -1.0,
    rank: int = 4,
    n_steps: int = 24,
    lr: float = 2e-3,
    target_delta_mag: float = 1.2,
    reg_weight: float = 1e-3,
    seed: int = 0,
) -> LlamaLoRAAdapter:
    """Fit a lightweight rank-r down_proj LoRA adapter toward clean_margin + polarity * target_delta_mag."""
    dec_layers = _get_llama_layers(model)
    device = next(model.parameters()).device
    d_model = int(dec_layers[0].mlp.down_proj.weight.shape[0])
    d_mlp = int(dec_layers[0].mlp.down_proj.weight.shape[1])

    fit_ids, fit_mask = _trim_left_pad(fit_ids.to(device), fit_mask.to(device))
    tgt_ids = tgt_ids.to(device)
    alt_ids = alt_ids.to(device)
    row_idx = torch.arange(fit_ids.shape[0], device=device)

    with torch.no_grad():
        clean_logits = model(input_ids=fit_ids, attention_mask=fit_mask, use_cache=False).logits[:, -1, :]
        clean_margin = float((clean_logits[row_idx, tgt_ids].float() - clean_logits[row_idx, alt_ids].float()).mean().item())
    target_margin = clean_margin + float(polarity) * float(target_delta_mag)

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    params_a: dict[int, nn.Parameter] = {}
    params_b: dict[int, nn.Parameter] = {}
    opt_params: list[nn.Parameter] = []
    for l in layers_idx:
        pa = nn.Parameter(torch.randn((rank, d_mlp), device=device, dtype=torch.float32, generator=gen) * 0.02)
        pb = nn.Parameter(torch.zeros((d_model, rank), device=device, dtype=torch.float32))
        params_a[l] = pa
        params_b[l] = pb
        opt_params.extend([pa, pb])

    handles = []

    def make_hook(l_idx: int):
        pa = params_a[l_idx]
        pb = params_b[l_idx]

        def fwd_hook(_mod: nn.Module, inputs: tuple[Tensor, ...], output: Tensor) -> Tensor:
            inp = inputs[0]
            delta = (inp.float() @ pa.t()) @ pb.t()
            return output + delta.to(output.dtype)

        return fwd_hook

    for l in layers_idx:
        handles.append(dec_layers[l].mlp.down_proj.register_forward_hook(make_hook(l)))

    opt = torch.optim.Adam(opt_params, lr=lr)
    try:
        with torch.enable_grad():
            for _ in range(n_steps):
                opt.zero_grad()
                logits = model(input_ids=fit_ids, attention_mask=fit_mask, use_cache=False).logits[:, -1, :].float()
                mean_m = (logits[row_idx, tgt_ids] - logits[row_idx, alt_ids]).mean()
                reg = sum((pa**2).sum() + (pb**2).sum() for pa, pb in zip(params_a.values(), params_b.values()))
                loss = (mean_m - target_margin) ** 2 + reg_weight * reg
                loss.backward()
                opt.step()
    finally:
        for h in handles:
            h.remove()

    lora_a = {l: params_a[l].detach().cpu().float() for l in layers_idx}
    lora_b = {l: params_b[l].detach().cpu().float() for l in layers_idx}
    del params_a, params_b, opt_params, opt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return LlamaLoRAAdapter(
        adapter_id=adapter_id,
        task=task,
        polarity=float(polarity),
        layers=sorted(layers_idx),
        rank=rank,
        lora_a=lora_a,
        lora_b=lora_b,
    )


@contextmanager
def apply_lora_adapters(
    model: nn.Module,
    adapters_and_scales: list[tuple[LlamaLoRAAdapter, float]],
) -> Iterator[None]:
    """Reversibly merge rank-r LoRA deltas into down_proj weights inside torch.no_grad()."""
    if not adapters_and_scales:
        yield
        return

    dec_layers = _get_llama_layers(model)
    deltas_by_layer: dict[int, list[tuple[LlamaLoRAAdapter, float]]] = defaultdict(list)
    for ad, sc in adapters_and_scales:
        if sc == 0.0:
            continue
        for l in ad.layers:
            deltas_by_layer[l].append((ad, float(sc)))

    if not deltas_by_layer:
        yield
        return

    saved: list[tuple[Tensor, Tensor]] = []
    try:
        with torch.no_grad():
            for l, items in sorted(deltas_by_layer.items()):
                w = dec_layers[l].mlp.down_proj.weight
                saved.append((w, w.detach().clone()))
                dev = w.device
                acc = torch.zeros_like(w, dtype=torch.float32)
                for ad, sc in items:
                    b = ad.lora_b[l].to(device=dev, dtype=torch.float32)
                    a = ad.lora_a[l].to(device=dev, dtype=torch.float32)
                    acc += sc * (b @ a)
                w.add_(acc.to(w.dtype))
        yield
    finally:
        with torch.no_grad():
            for w, backup in saved:
                w.copy_(backup)


def lora_pair_structural_features(ad_a: LlamaLoRAAdapter, ad_b: LlamaLoRAAdapter) -> list[float]:
    """Exact low-rank geometric overlap features without full dense matrix materialization."""
    la = set(ad_a.layers)
    lb = set(ad_b.layers)
    inter = sorted(la & lb)
    shared_layers = len(inter)
    gap = max(0, min(lb) - max(la)) + max(0, min(la) - max(lb))
    early_to_late = float((max(la) < min(lb)) or (max(lb) < min(la)))
    same_task = float(ad_a.task == ad_b.task)
    polarity_prod = float(ad_a.polarity * ad_b.polarity)

    na = float(ad_a.fro_norm_sq() ** 0.5)
    nb = float(ad_b.fro_norm_sq() ** 0.5)
    denom = max(na * nb, 1e-8)

    inner_sum = 0.0
    cross_op_sum = 0.0
    for l in inter:
        ba = ad_a.lora_b[l]
        aa = ad_a.lora_a[l]
        bb = ad_b.lora_b[l]
        ab = ad_b.lora_a[l]
        m_b = ba.t() @ bb  # [r_a, r_b]
        m_a = ab @ aa.t()  # [r_b, r_a]
        inner_sum += float(torch.trace(m_b @ m_a).item())
        cross_op_sum += float(torch.linalg.matrix_norm(m_b).item() * torch.linalg.matrix_norm(m_a).item())

    fro_cos = inner_sum / denom
    cross_op_norm = cross_op_sum / denom
    return [
        float(shared_layers > 0),
        float(shared_layers),
        float(gap),
        early_to_late,
        same_task,
        polarity_prod,
        fro_cos,
        abs(fro_cos),
        cross_op_norm,
        na * nb,
    ]


def compute_lora_directional_derivatives(
    model: nn.Module,
    adapters: list[LlamaLoRAAdapter],
    batch_ids: Tensor,
    batch_mask: Tensor,
    task_slices: dict[str, slice],
    tgt_ids: Tensor,
    alt_ids: Tensor,
    max_tasks_per_chunk: int = 1,
    micro_batch_size: int = 10,
) -> dict[tuple[str, str], float]:
    """Compute exact dM_t/d(alpha_m) for all LoRA adapters simultaneously via micro-batched backward."""
    _ = max_tasks_per_chunk
    dec_layers = _get_llama_layers(model)
    device = next(model.parameters()).device
    embed_layer = _get_embed_tokens(model)

    by_layer: dict[int, list[LlamaLoRAAdapter]] = defaultdict(list)
    for ad in adapters:
        for l in ad.layers:
            by_layer[l].append(ad)

    ad_factors: dict[tuple[str, int], tuple[Tensor, Tensor]] = {
        (ad.adapter_id, l): (ad.lora_a[l].to(device), ad.lora_b[l].to(device))
        for ad in adapters
        for l in ad.layers
    }

    totals: dict[tuple[str, str], float] = {
        (ad.adapter_id, tname): 0.0 for ad in adapters for tname in task_slices
    }

    for tname, idxs, n_t in _iter_task_microbatches(task_slices, batch_ids.shape[0], micro_batch_size=micro_batch_size):
        idx_t = torch.tensor(idxs, dtype=torch.long, device=batch_ids.device)
        sub_ids, sub_mask = _trim_left_pad(batch_ids[idx_t].to(device), batch_mask[idx_t].to(device))
        sub_tgt = tgt_ids[idx_t].to(device)
        sub_alt = alt_ids[idx_t].to(device)
        handles = []

        def make_hook(l_idx: int, cur_task: str):
            layer_ads = by_layer[l_idx]

            def fwd_hook(_mod: nn.Module, inputs: tuple[Tensor, ...], output: Tensor) -> None:
                if not output.requires_grad:
                    return
                inp_det = inputs[0].detach().float()  # [B_sub, T, d_mlp]

                def bwd_hook(grad_out: Tensor) -> None:
                    go = grad_out.float()  # [B_sub, T, d_model]
                    for ad in layer_ads:
                        a_t, b_t = ad_factors[(ad.adapter_id, l_idx)]
                        proj_inp = inp_det @ a_t.t()
                        proj_grad = go @ b_t
                        totals[(ad.adapter_id, cur_task)] += float((proj_inp * proj_grad).sum().item())

                output.register_hook(bwd_hook)

            return fwd_hook

        for l_idx in by_layer:
            handles.append(dec_layers[l_idx].mlp.down_proj.register_forward_hook(make_hook(l_idx, tname)))

        try:
            with torch.enable_grad():
                embeds = embed_layer(sub_ids).detach().requires_grad_(True)
                logits_last = model(inputs_embeds=embeds, attention_mask=sub_mask, use_cache=False).logits[:, -1, :]
                row_idx = torch.arange(len(idxs), device=device)
                margins = logits_last[row_idx, sub_tgt].float() - logits_last[row_idx, sub_alt].float()
                loss = margins.sum() / float(n_t)
                loss.backward()
        finally:
            for h in handles:
                h.remove()

        del embeds, logits_last, margins, loss

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return totals


def hessian_cross_term_from_directional_derivs(
    d0: dict[tuple[str, str], float],
    d_pert: dict[str, dict[tuple[str, str], float]],
    id_a: str,
    id_b: str,
    task: str,
    eps: float = 0.10,
) -> float:
    """Symmetric 2nd-order finite difference d^2 M_t / (d alpha_A d alpha_B)."""
    da_given_b = (d_pert[id_b][(id_a, task)] - d0[(id_a, task)]) / float(eps)
    db_given_a = (d_pert[id_a][(id_b, task)] - d0[(id_b, task)]) / float(eps)
    return 0.5 * (da_given_b + db_given_a)


@dataclass
class LlamaSteeringVector:
    """Residual-stream activation steering vector injected at layer output."""

    vec_id: str
    task: str
    layer: int
    vector: Tensor  # [d_model] float32 CPU
    is_random_control: bool = False


@torch.no_grad()
def extract_contrastive_steering_vector(
    model: nn.Module,
    vec_id: str,
    task: str,
    layer: int,
    pos_ids: Tensor,
    pos_mask: Tensor,
    neg_ids: Tensor,
    neg_mask: Tensor,
    norm_fraction_of_resid: float = 0.18,
    calibrated_norm: float | None = None,
) -> LlamaSteeringVector:
    """Extract normalized mean(h_pos - h_neg) leaving `layers[layer]` and scale consistently."""
    dec_layers = _get_llama_layers(model)
    device = next(model.parameters()).device
    captured: list[Tensor] = []

    def cap_hook(_mod: nn.Module, _inp: tuple[Tensor, ...], output: Tensor | tuple[Tensor, ...]) -> None:
        h = output[0] if isinstance(output, tuple) else output
        captured.append(h[:, -1, :].detach().float().cpu())

    h = dec_layers[layer].register_forward_hook(cap_hook)
    try:
        model(input_ids=pos_ids.to(device), attention_mask=pos_mask.to(device), use_cache=False)
        model(input_ids=neg_ids.to(device), attention_mask=neg_mask.to(device), use_cache=False)
    finally:
        h.remove()

    h_pos, h_neg = captured[0], captured[1]
    diff = h_pos.mean(dim=0) - h_neg.mean(dim=0)
    unit = diff / max(float(diff.norm().item()), 1e-8)
    if calibrated_norm is None:
        mean_resid = 0.5 * (
            float(h_pos.norm(dim=-1).mean().item()) + float(h_neg.norm(dim=-1).mean().item())
        )
        target_norm = norm_fraction_of_resid * mean_resid
    else:
        target_norm = float(calibrated_norm)
    return LlamaSteeringVector(
        vec_id=vec_id,
        task=task,
        layer=int(layer),
        vector=(unit * target_norm).float().cpu(),
        is_random_control=False,
    )


def make_random_steering_vector(
    vec_id: str,
    layer: int,
    d_model: int,
    target_norm: float,
    seed: int,
) -> LlamaSteeringVector:
    """Construct norm-matched random Gaussian steering direction (arXiv:2609.06951 control)."""
    gen = torch.Generator().manual_seed(int(seed))
    v = torch.randn((d_model,), dtype=torch.float32, generator=gen)
    v = v / max(float(v.norm().item()), 1e-8) * float(target_norm)
    return LlamaSteeringVector(
        vec_id=vec_id,
        task="random_control",
        layer=int(layer),
        vector=v,
        is_random_control=True,
    )


@contextmanager
def apply_steering_vectors(
    model: nn.Module,
    vectors_and_scales: list[tuple[LlamaSteeringVector, float]],
) -> Iterator[None]:
    """Add activation steering vectors to decoder layer outputs across all token positions."""
    dec_layers = _get_llama_layers(model)
    device = next(model.parameters()).device
    summed_by_layer: dict[int, Tensor] = {}
    for sv, sc in vectors_and_scales:
        if sc == 0.0:
            continue
        delta = float(sc) * sv.vector.to(device=device, dtype=torch.float32)
        if sv.layer in summed_by_layer:
            summed_by_layer[sv.layer] = summed_by_layer[sv.layer] + delta
        else:
            summed_by_layer[sv.layer] = delta

    if not summed_by_layer:
        yield
        return

    handles = []

    def make_hook(delta_vec: Tensor):
        def fwd_hook(_mod: nn.Module, _inp: tuple[Tensor, ...], output: Tensor | tuple[Tensor, ...]):
            if isinstance(output, tuple):
                h = output[0]
                return (h + delta_vec.to(h.dtype).view(1, 1, -1), *output[1:])
            return output + delta_vec.to(output.dtype).view(1, 1, -1)

        return fwd_hook

    try:
        for l_idx, delta_vec in sorted(summed_by_layer.items()):
            handles.append(dec_layers[l_idx].register_forward_hook(make_hook(delta_vec)))
        yield
    finally:
        for h in handles:
            h.remove()


def steering_pair_structural_features(va: LlamaSteeringVector, vb: LlamaSteeringVector) -> list[float]:
    """Geometric & layer-distance features for two residual-stream steering vectors."""
    same_layer = float(va.layer == vb.layer)
    gap = float(abs(va.layer - vb.layer))
    early_to_late = float(va.layer != vb.layer)
    na = float(va.vector.norm().item())
    nb = float(vb.vector.norm().item())
    cos_sim = float(torch.dot(va.vector, vb.vector).item()) / max(na * nb, 1e-8)
    norm_comp = float((va.vector + vb.vector).norm().item()) / max(na + nb, 1e-8)
    any_rand = float(va.is_random_control or vb.is_random_control)
    same_task = float((not va.is_random_control) and (va.task == vb.task))
    return [
        same_layer,
        gap,
        early_to_late,
        cos_sim,
        abs(cos_sim),
        norm_comp,
        na * nb,
        any_rand,
        same_task,
    ]


def compute_steering_directional_derivatives(
    model: nn.Module,
    vectors: list[LlamaSteeringVector],
    batch_ids: Tensor,
    batch_mask: Tensor,
    task_slices: dict[str, slice],
    tgt_ids: Tensor,
    alt_ids: Tensor,
    max_tasks_per_chunk: int = 1,
    micro_batch_size: int = 10,
) -> dict[tuple[str, str], float]:
    """Compute exact dM_t/d(alpha_m) for all steering vectors simultaneously via micro-batched backward."""
    _ = max_tasks_per_chunk
    dec_layers = _get_llama_layers(model)
    device = next(model.parameters()).device
    embed_layer = _get_embed_tokens(model)

    by_layer: dict[int, list[LlamaSteeringVector]] = defaultdict(list)
    for sv in vectors:
        by_layer[sv.layer].append(sv)
    vecs_gpu = {sv.vec_id: sv.vector.to(device=device, dtype=torch.float32) for sv in vectors}

    totals: dict[tuple[str, str], float] = {
        (sv.vec_id, tname): 0.0 for sv in vectors for tname in task_slices
    }

    for tname, idxs, n_t in _iter_task_microbatches(task_slices, batch_ids.shape[0], micro_batch_size=micro_batch_size):
        idx_t = torch.tensor(idxs, dtype=torch.long, device=batch_ids.device)
        sub_ids, sub_mask = _trim_left_pad(batch_ids[idx_t].to(device), batch_mask[idx_t].to(device))
        sub_tgt = tgt_ids[idx_t].to(device)
        sub_alt = alt_ids[idx_t].to(device)
        handles = []

        def make_hook(l_idx: int, cur_task: str):
            layer_vecs = by_layer[l_idx]

            def fwd_hook(_mod: nn.Module, _inp: tuple[Tensor, ...], output: Tensor | tuple[Tensor, ...]) -> None:
                h = output[0] if isinstance(output, tuple) else output
                if not h.requires_grad:
                    return

                def bwd_hook(grad_h: Tensor) -> None:
                    gh = grad_h.float()  # [B_sub, T, d_model]
                    for sv in layer_vecs:
                        dot_bt = torch.einsum("btd,d->bt", gh, vecs_gpu[sv.vec_id])
                        totals[(sv.vec_id, cur_task)] += float(dot_bt.sum().item())

                h.register_hook(bwd_hook)

            return fwd_hook

        for l_idx in by_layer:
            handles.append(dec_layers[l_idx].register_forward_hook(make_hook(l_idx, tname)))

        try:
            with torch.enable_grad():
                embeds = embed_layer(sub_ids).detach().requires_grad_(True)
                logits_last = model(inputs_embeds=embeds, attention_mask=sub_mask, use_cache=False).logits[:, -1, :]
                row_idx = torch.arange(len(idxs), device=device)
                margins = logits_last[row_idx, sub_tgt].float() - logits_last[row_idx, sub_alt].float()
                loss = margins.sum() / float(n_t)
                loss.backward()
        finally:
            for h in handles:
                h.remove()

        del embeds, logits_last, margins, loss

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return totals
