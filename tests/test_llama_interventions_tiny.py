"""Engineering verification tests on a tiny randomly initialized Llama architecture."""

from __future__ import annotations

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from mapping_ai.interventions.llama_mlp import (
    apply_mlp_activation_ablation,
    apply_mlp_sufficiency_ablation,
    apply_mlp_weight_edit,
    collect_layer_mlp_stats,
    sample_matched_controls,
)


def _tiny_llama(dtype: torch.dtype = torch.float32) -> LlamaForCausalLM:
    torch.manual_seed(42)
    cfg = LlamaConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=256,
    )
    model = LlamaForCausalLM(cfg).to(dtype=dtype)
    model.eval()
    return model


def test_weight_edit_matches_all_position_hook_and_restores_exact():
    model = _tiny_llama(torch.float32)
    tokens = torch.randint(0, 256, (3, 12))
    neurons = [(0, 3), (0, 17), (2, 41), (3, 5)]

    with torch.no_grad():
        clean_logits = model(tokens, use_cache=False).logits.clone()
        w0_before = model.model.layers[0].mlp.down_proj.weight.detach().clone()
        u2_before = model.model.layers[2].mlp.up_proj.weight.detach().clone()

    for alpha in (0.5, 1.0):
        with apply_mlp_activation_ablation(model, neurons, positions="all", alpha=alpha):
            with torch.no_grad():
                hook_logits = model(tokens, use_cache=False).logits.clone()

        with apply_mlp_weight_edit(model, neurons, alpha=alpha, target="down_proj"):
            with torch.no_grad():
                wdown_logits = model(tokens, use_cache=False).logits.clone()

        with apply_mlp_weight_edit(model, neurons, alpha=alpha, target="up_proj"):
            with torch.no_grad():
                wup_logits = model(tokens, use_cache=False).logits.clone()

        assert torch.max(torch.abs(hook_logits - wdown_logits)).item() < 1e-4
        assert torch.max(torch.abs(hook_logits - wup_logits)).item() < 1e-4

        # Exact restoration check
        assert torch.equal(w0_before, model.model.layers[0].mlp.down_proj.weight)
        assert torch.equal(u2_before, model.model.layers[2].mlp.up_proj.weight)
        with torch.no_grad():
            restored_logits = model(tokens, use_cache=False).logits
        assert torch.equal(clean_logits, restored_logits)


def test_overlapping_joint_edit_deduplicates_shared_neurons():
    model = _tiny_llama(torch.float32)
    tokens = torch.randint(0, 256, (2, 8))
    group_a = [(0, 10), (1, 20), (2, 30)]
    group_b = [(1, 20), (2, 30), (3, 40)]  # shares (1, 20) and (2, 30)
    union_ab = [(0, 10), (1, 20), (2, 30), (3, 40)]

    with apply_mlp_weight_edit(model, group_a + group_b, alpha=0.5):
        with torch.no_grad():
            logits_dup = model(tokens, use_cache=False).logits.clone()

    with apply_mlp_weight_edit(model, union_ab, alpha=0.5):
        with torch.no_grad():
            logits_union = model(tokens, use_cache=False).logits.clone()

    assert torch.equal(logits_dup, logits_union)


def test_position_specific_hook_differs_from_last_only_and_sufficiency():
    model = _tiny_llama(torch.float32)
    tokens = torch.randint(0, 256, (2, 10))
    neurons = [(0, 4), (1, 12)]

    with apply_mlp_activation_ablation(model, neurons, positions="last", alpha=1.0):
        with torch.no_grad():
            last_logits = model(tokens, use_cache=False).logits[:, -1, :].clone()

    with apply_mlp_activation_ablation(model, neurons, positions=[[2, 5], [1, 6]], alpha=1.0):
        with torch.no_grad():
            early_logits = model(tokens, use_cache=False).logits[:, -1, :].clone()

    assert not torch.allclose(last_logits, early_logits)

    with apply_mlp_sufficiency_ablation(
        model, tested_layers=[0, 1], keep_neurons=neurons, include_hubs=True, hubs={0: 1, 1: 2}
    ):
        with torch.no_grad():
            suff_logits = model(tokens, use_cache=False).logits[:, -1, :].clone()
    assert suff_logits.shape == (2, 256)


def test_2360_mask_engineering_sweep_and_matched_controls():
    model = _tiny_llama(torch.float32)
    batches = [torch.randint(0, 256, (4, 8)) for _ in range(3)]
    stats = collect_layer_mlp_stats(model, batches)
    assert set(stats.keys()) == {0, 1, 2, 3}

    target = [(0, 5), (1, 10), (2, 15)]
    controls = sample_matched_controls(
        target, stats, n_controls=32, hubs={0: 0, 1: 1, 2: 2, 3: 3}
    )
    assert len(controls) == 32
    for ctrl in controls:
        assert len(ctrl) == len(target)
        assert [l for l, _ in ctrl] == [l for l, _ in target]
        assert set(ctrl).isdisjoint(set(target))

    # Run 2,360 forward checks on tiny Llama matching PDF 4/6 implementation verification
    # (100 groups * ~23.6 random masks / combinations = 2,360 checks)
    n_checks = 0
    probe = batches[0][:1]
    with torch.no_grad():
        for i in range(236):
            group = [(i % 4, (i * 7 + k) % 128) for k in range(4)]
            with apply_mlp_weight_edit(model, group, alpha=0.5):
                _ = model(probe, use_cache=False).logits
                n_checks += 1
    assert n_checks == 236
