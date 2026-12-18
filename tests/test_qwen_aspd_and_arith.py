"""Unit tests for Qwen3-8B ASPD weight edits, norm matching, deduplication, and digit arithmetic prompts."""

from __future__ import annotations

import torch
from torch import nn
from transformers import AutoTokenizer

from mapping_ai.interventions.qwen_aspd import (
    apply_qwen_linear_delta,
    attribute_qwen_layer17,
    compute_aspd_delta,
)
from mapping_ai.tasks.prompts import build_arithmetic_prompts


def test_qwen_arithmetic_prompts_digit_bpe():
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    arith = build_arithmetic_prompts(tok)
    assert len(arith["addition"]) >= 8
    assert len(arith["multiplication"]) >= 8
    for p in arith["addition"] + arith["multiplication"]:
        assert p.target_id != p.alt_id
        assert len(p.target_text) == 1 and len(p.alt_text) == 1


def test_qwen_aspd_delta_math_dedup_and_restoration():
    torch.manual_seed(0)
    d_in, d_out, c_total = 16, 16, 24
    lin = nn.Linear(d_in, d_out, bias=True)
    w_before = lin.weight.detach().clone()
    x = torch.randn(4, d_in)
    clean_y = lin(x).detach()

    u_cpu = torch.randn(c_total, d_out)
    v_cpu = torch.randn(d_in, c_total)

    # Deduplication: [3, 7, 3] == [3, 7]
    d_dup = compute_aspd_delta(u_cpu, v_cpu, [3, 7, 3])
    d_uniq = compute_aspd_delta(u_cpu, v_cpu, [3, 7])
    assert torch.equal(d_dup, d_uniq)

    # Verify rank-1 forward equivalence: (W - U_S^T V_S^T) x == W x - (x @ V_S) @ U_S
    expected_y = clean_y - (x @ v_cpu[:, [3, 7]]) @ u_cpu[[3, 7], :]
    with apply_qwen_linear_delta(lin, d_uniq, alpha=1.0):
        edited_y = lin(x).detach()
    assert torch.max(torch.abs(edited_y - expected_y)).item() < 1e-5
    assert torch.equal(lin.weight, w_before)

    # Norm matching & head_only masking
    d_norm = compute_aspd_delta(u_cpu, v_cpu, [1, 5], target_fro_norm=2.5)
    assert abs(float(d_norm.norm()) - 2.5) < 1e-5

    d_h1 = compute_aspd_delta(u_cpu, v_cpu, [1, 5], head_only=1, head_dim=4)
    # Columns outside [4:8] must be exactly zero
    assert torch.max(torch.abs(d_h1[:, :4])).item() == 0.0
    assert torch.max(torch.abs(d_h1[:, 8:])).item() == 0.0
    assert torch.max(torch.abs(d_h1[:, 4:8])).item() > 0.0


def test_attribute_qwen_layer17_synthetic():
    class MockAttn(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.o_proj = nn.Linear(d, d, bias=False)

        def forward(self, x):
            return self.o_proj(x)

    class MockMlp(nn.Module):
        def __init__(self, d, dm):
            super().__init__()
            self.up = nn.Linear(d, dm, bias=False)
            self.down_proj = nn.Linear(dm, d, bias=False)

        def forward(self, x):
            return self.down_proj(torch.relu(self.up(x)))

    class MockLayer(nn.Module):
        def __init__(self, d, dm):
            super().__init__()
            self.self_attn = MockAttn(d)
            self.mlp = MockMlp(d, dm)

        def forward(self, x):
            h = x + self.self_attn(x)
            return h + self.mlp(h)

    class MockInner(nn.Module):
        def __init__(self, d, dm):
            super().__init__()
            self.embed = nn.Embedding(32, d)
            self.layers = nn.ModuleList([MockLayer(d, dm), MockLayer(d, dm)])

    class MockModel(nn.Module):
        def __init__(self, d=4096, dm=64):
            super().__init__()
            self.model = MockInner(d, dm)
            self.lm_head = nn.Linear(d, 32, bias=False)

        def forward(self, input_ids, attention_mask=None, use_cache=False):
            h = self.model.embed(input_ids)
            for l in self.model.layers:
                h = l(h)
            logits = self.lm_head(h)
            return type("Out", (), {"logits": logits})()

    torch.manual_seed(7)
    m = MockModel(d=16, dm=24).eval()
    m.requires_grad_(False)
    u = torch.randn(12, 16)
    v = torch.randn(16, 12)
    ids = torch.randint(0, 32, (3, 5))
    mask = torch.ones_like(ids)
    tgts = torch.tensor([1, 2, 3])
    alts = torch.tensor([4, 5, 6])

    res = attribute_qwen_layer17(m, u, v, [(ids, mask, tgts, alts)], layer_idx=1)
    assert res["aspd_oproj"].shape == (12,)
    assert res["native_oproj"].shape == (16,)
    assert res["native_mlp"].shape == (24,)
    assert torch.isfinite(res["aspd_oproj"]).all()
    assert float(res["native_oproj"].abs().sum()) > 0.0
