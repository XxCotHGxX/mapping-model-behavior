"""Reversible Llama-3.1-8B MLP neuron interventions (hooks & weight edits) and matched controls."""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterable, Iterator, Literal

import numpy as np
import torch
from torch import Tensor, nn

# Always-on "hub" neurons in Llama-3.1-8B from Goodfire's config.py
HUBS: dict[int, int] = {
    2: 4786,
    3: 6390,
    5: 7012,
    6: 5866,
    7: 6673,
    9: 4255,
    10: 11570,
    11: 11321,
    12: 13860,
    13: 4208,
    16: 1241,
    18: 7417,
    20: 3972,
    23: 306,
    24: 5326,
    27: 8140,
    29: 12010,
}


@dataclass(frozen=True)
class LlamaAblationSpec:
    """Neurons grouped by layer after deduplication."""

    by_layer: dict[int, list[int]]

    @classmethod
    def from_coords(cls, coords: Iterable[tuple[int, int]]) -> "LlamaAblationSpec":
        grouped: dict[int, set[int]] = defaultdict(set)
        for layer, idx in coords:
            grouped[int(layer)].add(int(idx))
        return cls(by_layer={l: sorted(idxs) for l, idxs in sorted(grouped.items())})

    @property
    def all_coords(self) -> list[tuple[int, int]]:
        return [(l, idx) for l, idxs in self.by_layer.items() for idx in idxs]


def _get_llama_layers(model: nn.Module) -> nn.ModuleList:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers  # type: ignore[return-value]
    if hasattr(model, "layers"):
        return model.layers  # type: ignore[return-value]
    raise AttributeError(f"Cannot locate Llama decoder layers on {type(model).__name__}")


@contextmanager
def apply_mlp_weight_edit(
    model: nn.Module,
    neurons: Iterable[tuple[int, int]],
    alpha: float = 1.0,
    target: Literal["down_proj", "up_proj"] = "down_proj",
) -> Iterator[None]:
    """Scale neuron columns (down_proj) or rows (up_proj) by (1 - alpha) everywhere, then restore.

    Deduplicates coordinates so overlapping groups are scaled once rather than (1 - alpha)**2.
    """
    spec = LlamaAblationSpec.from_coords(neurons)
    if alpha == 0.0 or not spec.by_layer:
        yield
        return

    layers = _get_llama_layers(model)
    scale = 1.0 - float(alpha)
    saved: list[tuple[Tensor, list[int], Tensor]] = []

    try:
        with torch.no_grad():
            for layer_idx, neuron_idxs in spec.by_layer.items():
                mlp = layers[layer_idx].mlp
                if target == "down_proj":
                    w = mlp.down_proj.weight  # [hidden_size, d_mlp]
                    backup = w[:, neuron_idxs].detach().clone()
                    w[:, neuron_idxs] = backup * scale
                elif target == "up_proj":
                    w = mlp.up_proj.weight  # [d_mlp, hidden_size]
                    backup = w[neuron_idxs, :].detach().clone()
                    w[neuron_idxs, :] = backup * scale
                else:
                    raise ValueError(f"Unknown target {target!r}")
                saved.append((w, neuron_idxs, backup))
        yield
    finally:
        with torch.no_grad():
            for w, neuron_idxs, backup in saved:
                if target == "down_proj":
                    w[:, neuron_idxs] = backup
                else:
                    w[neuron_idxs, :] = backup


@contextmanager
def apply_mlp_activation_ablation(
    model: nn.Module,
    neurons: Iterable[tuple[int, int]],
    positions: Literal["last", "all"] | list[list[int]] = "last",
    alpha: float = 1.0,
) -> Iterator[None]:
    """Scale post-nonlinearity MLP activations (input to down_proj) at chosen token positions.

    Args:
        positions: "last" (position -1), "all" (every token position), or a per-batch list of
            exact token indices ``positions[b]`` when intervening on early cue tokens.
    """
    spec = LlamaAblationSpec.from_coords(neurons)
    if alpha == 0.0 or not spec.by_layer:
        yield
        return

    layers = _get_llama_layers(model)
    scale = 1.0 - float(alpha)
    handles = []

    def make_hook(idxs_list: list[int]):
        idx_tensor_cache: dict[torch.device, Tensor] = {}

        def pre_hook(_module: nn.Module, args: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
            x = args[0].clone()
            dev = x.device
            if dev not in idx_tensor_cache:
                idx_tensor_cache[dev] = torch.tensor(idxs_list, dtype=torch.long, device=dev)
            idx_t = idx_tensor_cache[dev]

            if positions == "all":
                x[..., idx_t] *= scale
            elif positions == "last":
                x[:, -1, idx_t] *= scale
            else:
                if len(positions) != x.shape[0]:
                    raise ValueError(
                        f"Batch size {x.shape[0]} != len(positions) {len(positions)}"
                    )
                for b_idx, pos_list in enumerate(positions):
                    if pos_list:
                        pos_t = torch.tensor(pos_list, dtype=torch.long, device=dev)
                        x[b_idx, pos_t[:, None], idx_t[None, :]] *= scale
            return (x, *args[1:])

        return pre_hook

    try:
        for layer_idx, idxs in spec.by_layer.items():
            h = layers[layer_idx].mlp.down_proj.register_forward_pre_hook(make_hook(idxs))
            handles.append(h)
        yield
    finally:
        for h in handles:
            h.remove()


@contextmanager
def apply_mlp_sufficiency_ablation(
    model: nn.Module,
    tested_layers: Iterable[int],
    keep_neurons: Iterable[tuple[int, int]],
    include_hubs: bool = True,
    hubs: dict[int, int] | None = None,
) -> Iterator[None]:
    """Goodfire sufficiency / layer-necessity test at target position -1.

    In each layer L in ``tested_layers``, zeros ALL MLP neurons at position -1 EXCEPT those in
    ``keep_neurons`` (plus the layer's hub neuron if ``include_hubs=True``).
    """
    layers = _get_llama_layers(model)
    hub_map = HUBS if hubs is None else hubs
    keep_by_layer: dict[int, set[int]] = defaultdict(set)
    for l, idx in keep_neurons:
        keep_by_layer[int(l)].add(int(idx))

    tested = sorted(set(int(l) for l in tested_layers))
    handles = []

    def make_hook(keep_idxs: list[int]):
        keep_cache: dict[torch.device, Tensor] = {}

        def pre_hook(_module: nn.Module, args: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
            x = args[0].clone()
            d_mlp = x.shape[-1]
            dev = x.device
            if keep_idxs:
                if dev not in keep_cache:
                    mask = torch.zeros(d_mlp, dtype=x.dtype, device=dev)
                    mask[torch.tensor(keep_idxs, dtype=torch.long, device=dev)] = 1.0
                    keep_cache[dev] = mask
                x[:, -1, :] *= keep_cache[dev]
            else:
                x[:, -1, :] = 0.0
            return (x, *args[1:])

        return pre_hook

    try:
        for l in tested:
            keep = set(keep_by_layer.get(l, set()))
            if include_hubs and l in hub_map:
                keep.add(hub_map[l])
            h = layers[l].mlp.down_proj.register_forward_pre_hook(make_hook(sorted(keep)))
            handles.append(h)
        yield
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def collect_layer_mlp_stats(
    model: nn.Module,
    tokenized_batches: list[Tensor],
) -> dict[int, dict[str, np.ndarray]]:
    """Measure per-neuron mean |h_post| across calibration batches plus down_proj column L2 norms."""
    layers = _get_llama_layers(model)
    n_layers = len(layers)
    d_mlp = layers[0].mlp.down_proj.weight.shape[1]
    dev = next(model.parameters()).device

    act_sums = [torch.zeros(d_mlp, dtype=torch.float64, device=dev) for _ in range(n_layers)]
    token_count = 0

    def make_stat_hook(layer_idx: int):
        def pre_hook(_module: nn.Module, args: tuple[Tensor, ...]) -> None:
            h = args[0]  # [B, T, d_mlp]
            act_sums[layer_idx] += h.abs().sum(dim=(0, 1)).to(torch.float64)

        return pre_hook

    handles = [
        layers[l].mlp.down_proj.register_forward_pre_hook(make_stat_hook(l))
        for l in range(n_layers)
    ]
    try:
        for batch_ids in tokenized_batches:
            batch_ids = batch_ids.to(dev)
            token_count += int(batch_ids.numel())
            model(input_ids=batch_ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    stats: dict[int, dict[str, np.ndarray]] = {}
    for l in range(n_layers):
        w_down = layers[l].mlp.down_proj.weight.detach().float()
        w_norms = torch.linalg.vector_norm(w_down, dim=0).cpu().numpy()
        mean_abs_act = (act_sums[l] / max(1, token_count)).cpu().numpy()
        stats[l] = {
            "mean_abs_act": mean_abs_act,
            "weight_norm": w_norms,
        }
    return stats


def sample_matched_controls(
    target_neurons: Iterable[tuple[int, int]],
    layer_stats: dict[int, dict[str, np.ndarray]],
    n_controls: int = 32,
    n_bins: int = 5,
    seed: int = 20261216,
    exclude_neurons: Iterable[tuple[int, int]] = (),
    hubs: dict[int, int] | None = None,
) -> list[list[tuple[int, int]]]:
    """Sample n_controls groups matched for layer, count, activity quantile, and weight norm quantile."""
    rng = np.random.default_rng(seed)
    hub_map = HUBS if hubs is None else hubs
    spec = LlamaAblationSpec.from_coords(target_neurons)
    excluded_by_layer: dict[int, set[int]] = defaultdict(set)
    for l, idx in target_neurons:
        excluded_by_layer[int(l)].add(int(idx))
    for l, idx in exclude_neurons:
        excluded_by_layer[int(l)].add(int(idx))
    for l, idx in hub_map.items():
        excluded_by_layer[int(l)].add(int(idx))

    controls: list[list[tuple[int, int]]] = [[] for _ in range(n_controls)]
    for layer_idx, idxs in spec.by_layer.items():
        acts = layer_stats[layer_idx]["mean_abs_act"]
        wnorms = layer_stats[layer_idx]["weight_norm"]
        d_mlp = len(acts)

        # Quantile bin edges on the layer's full neuron population
        act_edges = np.quantile(acts, np.linspace(0.0, 1.0, n_bins + 1))
        wn_edges = np.quantile(wnorms, np.linspace(0.0, 1.0, n_bins + 1))
        act_bins = np.clip(np.searchsorted(act_edges[1:-1], acts, side="right"), 0, n_bins - 1)
        wn_bins = np.clip(np.searchsorted(wn_edges[1:-1], wnorms, side="right"), 0, n_bins - 1)

        excl = excluded_by_layer[layer_idx]
        eligible_mask = np.ones(d_mlp, dtype=bool)
        for e in excl:
            if 0 <= e < d_mlp:
                eligible_mask[e] = False

        # Bucket eligible candidates by (act_bin, wn_bin)
        bucket_pool: dict[tuple[int, int], np.ndarray] = {}
        for ab in range(n_bins):
            for wb in range(n_bins):
                pool = np.where(eligible_mask & (act_bins == ab) & (wn_bins == wb))[0]
                if len(pool) > 0:
                    bucket_pool[(ab, wb)] = pool

        for k in range(n_controls):
            chosen_in_layer: set[int] = set()
            for target_idx in idxs:
                ab = int(act_bins[target_idx])
                wb = int(wn_bins[target_idx])
                pool = bucket_pool.get((ab, wb))
                if pool is None or len(pool) == 0:
                    # Fallback to nearest populated quantile cell in same layer
                    pool = np.where(eligible_mask)[0]
                avail = pool[~np.isin(pool, list(chosen_in_layer))] if chosen_in_layer else pool
                if len(avail) == 0:
                    avail = pool
                pick = int(rng.choice(avail))
                chosen_in_layer.add(pick)
                controls[k].append((layer_idx, pick))

    return [sorted(c) for c in controls]
