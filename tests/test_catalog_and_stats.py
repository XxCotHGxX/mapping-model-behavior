"""Unit tests for Goodfire catalog auditing, stats/CIs, prompt balance, and SHA-256 forecast seals."""

from __future__ import annotations

import json
import numpy as np
import pytest
from transformers import AutoTokenizer

from mapping_ai.catalog.goodfire import audit_panel, select_phase1_panel
from mapping_ai.forecasting.tournament import (
    RidgeInteractionModel,
    freeze_forecasts,
    score_forecasts,
    verify_sealed_forecasts,
)
from mapping_ai.stats.metrics import (
    PromptEvalRecord,
    benjamini_hochberg,
    check_qualification_gate,
    group_bootstrap_ci,
    summarize_task_records,
)
from mapping_ai.tasks.prompts import (
    build_arithmetic_prompts,
    build_ioi_and_role_2x2_prompts,
    build_picture_agreement_prompts,
)


def test_group_bootstrap_ci_and_bh_fdr():
    vals = {
        "fam1": [1.0, 1.0, 0.8],
        "fam2": [0.9, 1.0, 0.9],
        "fam3": [0.7, 0.8, 0.9],
        "fam4": [1.0, 0.9, 1.0],
    }
    ci = group_bootstrap_ci(vals, n_boot=500, seed=42)
    assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"]
    assert ci["n_families"] == 4

    q = benjamini_hochberg([0.001, 0.04, 0.50, 0.01])
    assert q[0] < q[3] < q[1] < q[2]
    assert all(0.0 <= x <= 1.0 for x in q)


def test_summarize_and_qualification_gate():
    recs = []
    for i in range(20):
        for side in (0, 1):
            recs.append(
                PromptEvalRecord(
                    prompt_id=f"p_{i}_{side}",
                    task="demo",
                    split="challenge",
                    family_id=f"fam_{i // 2}",
                    pair_id=f"pair_{i}",
                    subgroup=f"sg_{side}",
                    margin=1.5,
                    two_choice_correct=True,
                    full_top1_correct=True,
                    top1_token=" is",
                    target_token=" is",
                    alt_token=" are",
                    target_prob=0.8,
                )
            )
    summary = summarize_task_records(recs, n_boot=200)
    assert summary["two_choice_acc"] == 1.0
    assert summary["reversal_pair_acc"] == 1.0
    gate = check_qualification_gate(summary)
    assert gate["passed"] is True


def test_sha256_forecast_seal_and_tamper_detection(tmp_path):
    records = [
        {
            "pair_id": "pair_1",
            "task": "picture_agreement",
            "alpha": 1.0,
            "predictions": {
                "additive": {"mean": -0.5, "ci_low": -0.7, "ci_high": -0.3},
                "structural": {"mean": -0.4, "ci_low": -0.55, "ci_high": -0.25},
            },
        },
        {
            "pair_id": "pair_2",
            "task": "picture_agreement",
            "alpha": 1.0,
            "predictions": {
                "additive": {"mean": -0.2, "ci_low": -0.4, "ci_high": 0.0},
                "structural": {"mean": -0.1, "ci_low": -0.25, "ci_high": 0.05},
            },
        },
    ]
    sealed_path = freeze_forecasts("unit_test_forecast", records, tmp_path)
    payload = verify_sealed_forecasts(sealed_path)
    assert payload["forecast_id"] == "unit_test_forecast"

    obs = {
        ("pair_1", "picture_agreement", 1.0): {"delta_a": -0.25, "delta_b": -0.25, "delta_ab": -0.38},
        ("pair_2", "picture_agreement", 1.0): {"delta_a": -0.10, "delta_b": -0.10, "delta_ab": -0.10},
    }
    scored = score_forecasts(sealed_path, obs, ["additive", "structural"], nonadd_tau=0.05, n_boot=100)
    assert scored["sha256_verified"] is True
    assert scored["models"]["structural"]["overall_mae"] < scored["models"]["additive"]["overall_mae"]

    # Tamper with sealed file and confirm ValueError
    raw = json.loads(sealed_path.read_text())
    raw["payload"]["records"][0]["predictions"]["structural"]["mean"] = -0.38
    sealed_path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="Forecast seal mismatch"):
        verify_sealed_forecasts(sealed_path)


def test_ridge_interaction_model():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(20, 3))
    da = rng.normal(size=20)
    db = rng.normal(size=20)
    dab = da + db + 0.5 * x[:, 0] - 0.3 * x[:, 1]
    model = RidgeInteractionModel.fit(x, da, db, dab, l2_reg=0.1)
    pred, lo, hi = model.predict(x, da, db)
    assert np.mean(np.abs(dab - pred)) < np.mean(np.abs(dab - (da + db)))
    assert np.all(lo < hi)


def test_synthetic_catalog_sampling_and_overlap_audit():
    classes = ["calibration", "lexical", "formatting", "grammar", "topic", "retrieval"]
    comms = []
    for c_idx, cls in enumerate(classes):
        for k in range(25):
            cid = str(1000 * (c_idx + 1) + k)
            comms.append({"id": cid, "name": f"{cls}_{k}", "class": cls})
    idx_data = {"communities": comms}
    panel = select_phase1_panel(idx_data)
    assert len(panel) == 100

    details = []
    for i, entry in enumerate(panel):
        neurons = [{"layer": i % 4, "idx": i * 10 + j} for j in range(3)]
        if i == 1:
            # Force overlap with i == 0 inside displayed span
            neurons[0] = {"layer": 0, "idx": 0}
        details.append(
            {
                "id": entry["id"],
                "name": entry["name"],
                "class": entry["class"],
                "main_span": {"layers": [0, i % 4]},
                "neurons": neurons,
                "prompts": [{"prompt": f"txt_{i}", "base": {"tok": "a"}, "ablated": {"tok": "b"}}],
            }
        )
    audit = audit_panel(details, idx_data)
    assert audit["n_pairs_checked"] == 4950
    assert len(audit["displayed_overlaps"]) >= 1


def test_gpt2_prompt_suites_balanced_and_exact_spans():
    tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
    pic = build_picture_agreement_prompts(tok)["prompts"]
    is_count = sum(1 for p in pic if p.target_text == " is")
    are_count = sum(1 for p in pic if p.target_text == " are")
    assert is_count == are_count and is_count > 0
    for p in pic[:10]:
        assert len(p.early_cue_positions) >= 2
        assert max(p.early_cue_positions) < len(p.input_ids) - 1

    ioi = build_ioi_and_role_2x2_prompts(tok, max_pairs=24)
    for cell_name, items in ioi["cells"].items():
        assert len(items) > 0, cell_name

    arith_gpt2 = build_arithmetic_prompts(tok)
    assert len(arith_gpt2["addition"]) > 0 and len(arith_gpt2["multiplication"]) > 0


def test_llama_prompt_suites_tokenization_and_spans():
    tok = AutoTokenizer.from_pretrained("NousResearch/Meta-Llama-3.1-8B")
    arith = build_arithmetic_prompts(tok)
    assert len(arith["addition"]) > 0
    assert len(arith["multiplication"]) > 0

    pic = build_picture_agreement_prompts(tok)["prompts"]
    is_count = sum(1 for p in pic if p.target_text == " is")
    are_count = sum(1 for p in pic if p.target_text == " are")
    assert is_count == are_count and is_count > 0

    for p in pic[:12]:
        decoded_early = "".join(tok.decode([p.input_ids[i]]) for i in p.early_cue_positions)
        assert p.metadata["left_noun"] in decoded_early
        assert p.metadata["right_noun"] in decoded_early
        # Ensure early_cue_positions only point to line 3 (after the second newline)
        n_newlines_before = tok.decode(p.input_ids[: min(p.early_cue_positions)]).count("\n")
        assert n_newlines_before == 2
