"""Exact verification test reproducing Cao et al. (ASPD) Figure 2 & Head 8.6 isolation on GPT-2 Small."""

from __future__ import annotations

import pytest
import torch

from mapping_ai.interventions.gpt2_aspd import (
    ASPDComponentSpec,
    apply_aspd_weight_edit,
    load_gpt2_and_aspd,
)


@pytest.fixture(scope="module")
def gpt2_bundle():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return load_gpt2_and_aspd(device=device)


def test_cao_fig2_mary_john_and_head8_6_isolation(gpt2_bundle):
    model, tok, comps = gpt2_bundle
    device = next(model.parameters()).device

    prompt = "When Mary and John went to the store, John gave a drink to"
    enc = tok(prompt, return_tensors="pt").to(device)
    input_ids = enc["input_ids"]
    pieces = [tok.decode([t]) for t in input_ids[0].tolist()]
    john_positions = [i for i, p in enumerate(pieces) if p == " John"]
    assert len(john_positions) == 2
    second_john_pos = john_positions[1]

    mary_id = tok.encode(" Mary", add_special_tokens=False)[0]
    john_id = tok.encode(" John", add_special_tokens=False)[0]

    def measure(specs: list[ASPDComponentSpec], alpha: float = 1.0):
        with apply_aspd_weight_edit(model, comps, specs, alpha=alpha):
            with torch.no_grad():
                out = model(input_ids=input_ids, output_attentions=True, use_cache=False)
        logits = out.logits[0, -1, :]
        lead = float((logits[mary_id] - logits[john_id]).item())
        attn_h86 = out.attentions[8][0, 6].detach().cpu()  # [P, P]
        attn_to_second_john = float(attn_h86[-1, second_john_pos].item())
        return lead, attn_to_second_john, attn_h86, logits.detach().cpu()

    q14 = ASPDComponentSpec("transformer.h.8.attn.c_attn.q_proj", 14)
    k101 = ASPDComponentSpec("transformer.h.8.attn.c_attn.k_proj", 101)
    q14_h6 = ASPDComponentSpec("transformer.h.8.attn.c_attn.q_proj", 14, head_only=6)
    k101_h6 = ASPDComponentSpec("transformer.h.8.attn.c_attn.k_proj", 101, head_only=6)

    lead_clean, attn_clean, _, logits_clean = measure([])
    lead_q, attn_q, _, _ = measure([q14])
    lead_k, attn_k, _, _ = measure([k101])
    lead_both, attn_both, attn_mat_all12, logits_all12 = measure([q14, k101])
    lead_h6, attn_h6, attn_mat_h6, logits_h6 = measure([q14_h6, k101_h6])

    # Verify Cao et al. Fig 2 + PDF 3 values
    assert abs(attn_clean - 0.601) < 0.015
    assert abs(lead_clean - 2.006) < 0.025
    assert abs(attn_q - 0.209) < 0.015
    assert abs(lead_q - 1.548) < 0.025
    assert abs(attn_k - 0.260) < 0.015
    assert abs(lead_k - 1.547) < 0.025
    assert abs(attn_both - 0.074) < 0.015
    assert abs(lead_both - 1.371) < 0.025

    # Sub-additive saturation: additive lead = 2.006 - (0.458 + 0.459) = 1.089 < 1.371
    additive_pred = lead_clean + (lead_q - lead_clean) + (lead_k - lead_clean)
    assert lead_both > additive_pred + 0.20

    # Head 8.6 isolation: identical Head 8.6 attention matrix, different final output logits
    assert torch.max(torch.abs(attn_mat_all12 - attn_mat_h6)).item() < 1e-5
    assert abs(attn_h6 - attn_both) < 1e-5
    assert torch.max(torch.abs(logits_all12 - logits_h6)).item() > 0.05

    # Verify clean weights restored bit-for-bit
    lead_after, attn_after, _, logits_after = measure([])
    assert lead_after == lead_clean
    assert attn_after == attn_clean
    assert torch.equal(logits_clean, logits_after)
