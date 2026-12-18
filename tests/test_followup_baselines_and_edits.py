"""Unit tests for conformal heteroscedastic baselines, gradient cross-terms, LoRA, and steering."""

from __future__ import annotations

import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from mapping_ai.forecasting.tournament import (
    ConformalAdditiveIntervals,
    ConformalHeteroscedasticRidgeModel,
    build_marginal_features,
    classify_two_way_ci,
    compute_relative_mae_cis,
    freeze_forecasts,
    score_forecasts,
)
from mapping_ai.interventions.llama_mlp import apply_mlp_weight_edit
from mapping_ai.interventions.llama_real_edits import (
    LlamaLoRAAdapter,
    LlamaSteeringVector,
    apply_lora_adapters,
    apply_steering_vectors,
    compute_lora_directional_derivatives,
    compute_mlp_neuron_scale_gradients,
    compute_mlp_taylor_cross_terms,
    compute_steering_directional_derivatives,
    extract_contrastive_steering_vector,
    fit_llama_lora_adapter,
    hessian_cross_term_from_directional_derivs,
    lora_pair_structural_features,
    make_random_steering_vector,
    steering_pair_structural_features,
)


def _make_tiny_llama(seed: int = 123) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
    )
    model = LlamaForCausalLM(cfg).eval()
    model.requires_grad_(False)
    return model


def _eval_margins(model, ids, mask, task_slices, tgt_ids, alt_ids) -> dict[str, float]:
    with torch.no_grad():
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits[:, -1, :].float()
        row = torch.arange(ids.shape[0])
        margins = logits[row, tgt_ids] - logits[row, alt_ids]
        return {t: float(margins[sl].mean().item()) for t, sl in task_slices.items()}


def test_conformal_heteroscedastic_model_and_extended_scorer(tmp_path):
    rng = np.random.default_rng(42)
    n_pairs = 40
    pair_ids = []
    da_list, db_list, alpha_list, x_list = [], [], [], []
    for p in range(n_pairs):
        struct_signal = rng.normal()
        for t in ("t1", "t2"):
            pair_ids.append(f"p_{p:02d}")
            da_list.append(rng.normal(scale=0.3))
            db_list.append(rng.normal(scale=0.3))
            alpha_list.append(1.0)
            x_list.append([struct_signal, rng.normal()])

    da = np.array(da_list)
    db = np.array(db_list)
    alpha = np.array(alpha_list)
    x_s = np.array(x_list)
    x_marg = build_marginal_features(da, db, alpha)
    assert x_marg.shape == (len(da), 7)

    # Heteroscedastic non-additive noise scaling with |da|+|db|
    noise = (0.02 + 0.15 * (np.abs(da) + np.abs(db))) * rng.normal(size=len(da))
    dab = 0.85 * (da + db) + 0.4 * x_s[:, 0] + noise

    tr = np.arange(0, 40)
    te = np.arange(40, 80)

    add_int = ConformalAdditiveIntervals.fit(da[tr], db[tr], dab[tr], pair_ids=[pair_ids[i] for i in tr])
    shrk_mod = ConformalHeteroscedasticRidgeModel.fit(
        x_marg[tr], da[tr], db[tr], dab[tr], pair_ids=[pair_ids[i] for i in tr], l2_reg=5.0
    )
    struct_mod = ConformalHeteroscedasticRidgeModel.fit(
        np.hstack([x_marg[tr], x_s[tr]]), da[tr], db[tr], dab[tr], pair_ids=[pair_ids[i] for i in tr], l2_reg=5.0
    )

    p_add, lo_add, hi_add = add_int.predict(da[te], db[te])
    p_sh, lo_sh, hi_sh = shrk_mod.predict(x_marg[te], da[te], db[te])
    p_st, lo_st, hi_st = struct_mod.predict(np.hstack([x_marg[te], x_s[te]]), da[te], db[te])

    assert struct_mod.sigma1 >= 0.0
    assert np.all(hi_st - lo_st > 0)

    records = []
    obs = {}
    edit_pairs = {}
    ua_te, ub_te = [], []
    for k_i, idx in enumerate(te):
        task = "t1" if idx % 2 == 0 else "t2"
        p_idx = idx // 2
        ua = f"u_{p_idx % 6}"
        ub = f"u_{(p_idx + 2) % 6}"
        edit_pairs[pair_ids[idx]] = (ua, ub)
        ua_te.append(ua)
        ub_te.append(ub)
        records.append(
            {
                "pair_id": pair_ids[idx],
                "a": ua,
                "b": ub,
                "task": task,
                "alpha": 1.0,
                "predictions": {
                    "additive": {"mean": float(p_add[k_i]), "ci_low": float(lo_add[k_i]), "ci_high": float(hi_add[k_i])},
                    "shrunken_sum": {"mean": float(p_sh[k_i]), "ci_low": float(lo_sh[k_i]), "ci_high": float(hi_sh[k_i])},
                    "map_structural": {"mean": float(p_st[k_i]), "ci_low": float(lo_st[k_i]), "ci_high": float(hi_st[k_i])},
                },
            }
        )
        obs[(pair_ids[idx], task, 1.0)] = {"delta_a": float(da[idx]), "delta_b": float(db[idx]), "delta_ab": float(dab[idx])}

    sealed = freeze_forecasts("test_conf", records, tmp_path)
    scored = score_forecasts(
        sealed,
        obs,
        ["additive", "shrunken_sum", "map_structural"],
        nonadd_tau=0.05,
        n_boot=200,
        edit_pairs=edit_pairs,
    )
    assert scored["n_scored"] == 40
    assert scored["n_unique_pairs_scored"] == 20
    assert scored["n_distinct_test_edits"] == 6
    assert scored["n_unique_nonadd_pairs_gt_tau"] > 0
    assert "tau_0.10" in scored["collision_triage"]
    st = scored["models"]["map_structural"]
    assert "tail_precision_at_k" in st
    assert "tail_hits_at_k" in st
    assert "tail_pi95_coverage" in st
    assert st["mae_reduction_pct_vs_shrunken"] > 0.0
    assert st["mae_reduction_vs_shrunken_edit_ci_low"] < st["mae_reduction_vs_shrunken_edit_ci_high"]
    assert st["overall_mae_ci_low"] <= st["overall_mae"] <= st["overall_mae_ci_high"]

    rel = compute_relative_mae_cis(
        np.abs(dab[te] - p_sh),
        np.abs(dab[te] - p_st),
        [pair_ids[i] for i in te],
        ua_te,
        ub_te,
        n_boot=200,
    )
    assert rel["n_distinct_edits"] == 6
    assert rel["edit_ci_low"] <= rel["pct_reduction"] <= rel["edit_ci_high"]

    # Check uniform two-way CI classification and extended triage fields
    assert classify_two_way_ci(-2.0, -5.0, -10.0) == "loss_or_null"
    assert classify_two_way_ci(19.1, 4.6, -12.5) == "pair_only_edit_unconfirmed"
    assert classify_two_way_ci(6.1, -3.1, -5.3) == "unconfirmed"
    assert classify_two_way_ci(26.3, 17.7, 7.3) == "two_way_confirmed"
    assert st["vs_shrunken_verdict"] in {"two_way_confirmed", "pair_only_edit_unconfirmed", "unconfirmed", "loss_or_null"}
    assert scored["models"]["shrunken_sum"]["vs_shrunken_verdict"] == "reference"

    t10 = scored["collision_triage"]["tau_0.10"]
    assert "random_order_expected_pairs" in t10
    assert t10["by_predictor"]["shrunken_sum"]["upfront_joint_pairs_probed"] == 0
    assert t10["by_predictor"]["additive"]["upfront_joint_pairs_probed"] == 0

    # Test two-stage pipeline + upfront_joint_pairs_probed with few_prompt_pair_cal included
    recs_fp = []
    for rec in records:
        r2 = {**rec, "predictions": {**rec["predictions"], "few_prompt_pair_cal": rec["predictions"]["map_structural"]}}
        recs_fp.append(r2)
    sealed_fp = freeze_forecasts("test_conf_fp", recs_fp, tmp_path)
    scored_fp = score_forecasts(
        sealed_fp, obs, ["additive", "shrunken_sum", "map_structural", "few_prompt_pair_cal"], nonadd_tau=0.05, n_boot=50, edit_pairs=edit_pairs
    )
    t10_fp = scored_fp["collision_triage"]["tau_0.10"]
    assert t10_fp["by_predictor"]["few_prompt_pair_cal"]["upfront_joint_pairs_probed"] == 20
    assert "two_stage_shrunken_then_4prompt" in t10_fp
    assert t10_fp["two_stage_shrunken_then_4prompt"]["stage1_4prompt_checks"] == t10_fp["by_predictor"]["shrunken_sum"]["pairs_tried_for_90pct"]


def test_mlp_scale_gradients_and_hessian_cross_term_tiny_llama():
    model = _make_tiny_llama(seed=11)
    ids = torch.randint(0, 64, (8, 6))
    mask = torch.ones_like(ids)
    tgt = torch.full((8,), 5, dtype=torch.long)
    alt = torch.full((8,), 9, dtype=torch.long)
    slices = {"t1": slice(0, 4), "t2": slice(4, 8)}

    clean = _eval_margins(model, ids, mask, slices, tgt, alt)
    g0 = compute_mlp_neuron_scale_gradients(model, ids, mask, slices, tgt, alt, max_tasks_per_chunk=1)

    neurons_a = [(0, i) for i in range(0, 12)]
    neurons_b = [(2, i) for i in range(0, 12)]  # early-to-late disjoint
    eps = 0.05
    with apply_mlp_weight_edit(model, neurons_a, alpha=eps):
        da_small = _eval_margins(model, ids, mask, slices, tgt, alt)["t1"] - clean["t1"]
        g_a = compute_mlp_neuron_scale_gradients(model, ids, mask, slices, tgt, alt)
    with apply_mlp_weight_edit(model, neurons_b, alpha=eps):
        g_b = compute_mlp_neuron_scale_gradients(model, ids, mask, slices, tgt, alt)

    pred_first_order = -eps * float(sum(g0["t1"][l, i].item() for l, i in neurons_a))
    np.testing.assert_allclose(da_small, pred_first_order, rtol=0.05, atol=1e-4)

    # Check 2nd-order finite difference matches mixed finite difference at alpha=0.5
    alpha = 0.5
    with apply_mlp_weight_edit(model, neurons_a, alpha=alpha):
        da_m = _eval_margins(model, ids, mask, slices, tgt, alt)["t1"] - clean["t1"]
    with apply_mlp_weight_edit(model, neurons_b, alpha=alpha):
        db_m = _eval_margins(model, ids, mask, slices, tgt, alt)["t1"] - clean["t1"]
    with apply_mlp_weight_edit(model, neurons_a + neurons_b, alpha=alpha):
        dab_m = _eval_margins(model, ids, mask, slices, tgt, alt)["t1"] - clean["t1"]
    obs_cross = dab_m - (da_m + db_m)

    ov_slope, hess_coeff = compute_mlp_taylor_cross_terms(g0, g_a, g_b, neurons_a, neurons_b, "t1", eps=eps)
    assert ov_slope == 0.0
    pred_cross = (alpha**2) * hess_coeff
    # Should have identical sign and matching order of magnitude
    assert np.sign(pred_cross) == np.sign(obs_cross)
    np.testing.assert_allclose(pred_cross, obs_cross, rtol=0.35, atol=1e-3)


def test_lora_and_steering_edits_restoration_and_derivatives():
    model = _make_tiny_llama(seed=29)
    ids = torch.randint(0, 64, (8, 6))
    mask = torch.ones_like(ids)
    tgt = torch.full((8,), 3, dtype=torch.long)
    alt = torch.full((8,), 7, dtype=torch.long)
    slices = {"t1": slice(0, 4), "t2": slice(4, 8)}

    clean = _eval_margins(model, ids, mask, slices, tgt, alt)

    # 1. LoRA fit, exact weight restoration, low-rank inner product equality, and derivatives
    w_before = model.model.layers[1].mlp.down_proj.weight.detach().clone()
    ad_a = fit_llama_lora_adapter(
        model, "ad_a", "t1", [0, 1], ids[:4], mask[:4], tgt[:4], alt[:4], polarity=-1.0, rank=2, n_steps=12, lr=5e-2, target_delta_mag=0.5, seed=1
    )
    ad_b = fit_llama_lora_adapter(
        model, "ad_b", "t2", [1, 2], ids[4:], mask[4:], tgt[4:], alt[4:], polarity=1.0, rank=2, n_steps=12, lr=5e-2, target_delta_mag=0.5, seed=2
    )
    assert torch.equal(w_before, model.model.layers[1].mlp.down_proj.weight)

    with apply_lora_adapters(model, [(ad_a, 1.0)]):
        m_a = _eval_margins(model, ids, mask, slices, tgt, alt)
        assert abs((m_a["t1"] - clean["t1"])) > 0.05
    assert torch.equal(w_before, model.model.layers[1].mlp.down_proj.weight)

    # Verify low-rank Frobenius cosine matches dense matrix cosine on shared layer 1
    feats_lora = lora_pair_structural_features(ad_a, ad_b)
    dw_a = torch.zeros_like(model.model.layers[0].mlp.down_proj.weight, dtype=torch.float32)
    dense_inner = sum(
        float(torch.sum((ad_a.lora_b[l] @ ad_a.lora_a[l]) * (ad_b.lora_b[l] @ ad_b.lora_a[l])).item())
        for l in (1,)
    )
    dense_cos = dense_inner / ((ad_a.fro_norm_sq() ** 0.5) * (ad_b.fro_norm_sq() ** 0.5))
    np.testing.assert_allclose(feats_lora[6], dense_cos, atol=1e-5)

    d0_lora = compute_lora_directional_derivatives(model, [ad_a, ad_b], ids, mask, slices, tgt, alt)
    eps = 0.05
    with apply_lora_adapters(model, [(ad_a, eps)]):
        da_fd = _eval_margins(model, ids, mask, slices, tgt, alt)["t1"] - clean["t1"]
        d_pa = compute_lora_directional_derivatives(model, [ad_a, ad_b], ids, mask, slices, tgt, alt)
    with apply_lora_adapters(model, [(ad_b, eps)]):
        d_pb = compute_lora_directional_derivatives(model, [ad_a, ad_b], ids, mask, slices, tgt, alt)
    np.testing.assert_allclose(da_fd / eps, d0_lora[("ad_a", "t1")], rtol=0.1, atol=1e-4)
    h_lora = hessian_cross_term_from_directional_derivs(d0_lora, {"ad_a": d_pa, "ad_b": d_pb}, "ad_a", "ad_b", "t1", eps=eps)
    assert np.isfinite(h_lora)

    # 2. Steering extract, hook safety, features, and directional derivatives
    sv_a = extract_contrastive_steering_vector(model, "sv_a", "t1", 0, ids[:4], mask[:4], ids[4:], mask[4:], norm_fraction_of_resid=0.15)
    sv_r = make_random_steering_vector("sv_r", 2, 48, float(sv_a.vector.norm().item()), seed=9)
    feats_sv = steering_pair_structural_features(sv_a, sv_r)
    assert len(feats_sv) == 9 and feats_sv[7] == 1.0  # any_random_control

    d0_st = compute_steering_directional_derivatives(model, [sv_a, sv_r], ids, mask, slices, tgt, alt)
    with apply_steering_vectors(model, [(sv_a, eps)]):
        ds_fd = _eval_margins(model, ids, mask, slices, tgt, alt)["t1"] - clean["t1"]
    np.testing.assert_allclose(ds_fd / eps, d0_st[("sv_a", "t1")], rtol=0.1, atol=1e-4)


def test_fresh_prompts_constants_disjoint_from_prior_prompts():
    from mapping_ai.tasks import fresh_prompts as fp
    from mapping_ai.tasks import prompts as pr

    old_names = {a for a, b in pr.CANDIDATE_NAME_PAIRS} | {b for a, b in pr.CANDIDATE_NAME_PAIRS} | {"Bob", "Dan", "Tom", "Ben", "Alan"}
    fresh_names = {a for a, b in fp.FRESH_NAME_PAIRS} | {b for a, b in fp.FRESH_NAME_PAIRS}
    demo_names = {a for a, b in fp.FRESH_DEMO_NAME_PAIRS} | {b for a, b in fp.FRESH_DEMO_NAME_PAIRS}
    assert fresh_names.isdisjoint(old_names)
    assert demo_names.isdisjoint(fresh_names)
    assert demo_names.isdisjoint(old_names)

    old_nouns = {a for a, b in pr.REGULAR_NOUN_PAIRS}
    fresh_nouns = {a for a, b in fp.FRESH_REGULAR_NOUN_PAIRS}
    assert fresh_nouns.isdisjoint(old_nouns)
    assert len(fp.FRESH_MUL_PAIRS) >= 12
    assert len(fp.FRESH_AN_WORD_PAIRS) >= 24
