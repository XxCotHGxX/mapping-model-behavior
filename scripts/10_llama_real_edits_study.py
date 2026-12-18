"""Step 10: Sealed real-edit composition arms on Llama-3.1-8B (Rank-4 LoRA & Contrastive Steering)."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from itertools import combinations
import json
import time
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from mapping_ai.forecasting.tournament import (
    ConformalAdditiveIntervals,
    ConformalHeteroscedasticRidgeModel,
    build_marginal_features,
    freeze_forecasts,
    score_forecasts,
)
from mapping_ai.interventions.llama_real_edits import (
    LlamaLoRAAdapter,
    LlamaSteeringVector,
    apply_lora_adapters,
    apply_steering_vectors,
    compute_lora_directional_derivatives,
    compute_steering_directional_derivatives,
    extract_contrastive_steering_vector,
    fit_llama_lora_adapter,
    hessian_cross_term_from_directional_derivs,
    lora_pair_structural_features,
    make_random_steering_vector,
    steering_pair_structural_features,
)
from mapping_ai.paths import FORECASTS_DIR, LLAMA_REAL_EDITS_DIR, ensure_dirs
from mapping_ai.tasks.prompts import (
    PromptItem,
    build_an_agreement_prompts,
    build_arithmetic_prompts,
    build_copying_prompts,
    build_ioi_and_role_2x2_prompts,
    build_picture_agreement_prompts,
    build_verb_agreement_prompts,
)


def left_pad_batch(seqs: list[list[int]], pad_id: int, max_len: int = 56) -> tuple[torch.Tensor, torch.Tensor]:
    trimmed = [s[-max_len:] for s in seqs]
    t_max = max(len(s) for s in trimmed)
    ids = torch.full((len(trimmed), t_max), pad_id, dtype=torch.long)
    mask = torch.zeros((len(trimmed), t_max), dtype=torch.long)
    for i, s in enumerate(trimmed):
        ids[i, -len(s) :] = torch.tensor(s, dtype=torch.long)
        mask[i, -len(s) :] = 1
    return ids, mask


def _split_3way_disjoint(
    prompts: list[PromptItem],
    n_fit: int = 20,
    n_cal: int = 4,
    n_eval: int = 20,
) -> tuple[list[PromptItem], list[PromptItem], list[PromptItem]]:
    by_pair: dict[str, list[PromptItem]] = defaultdict(list)
    pair_order: list[str] = []
    for p in prompts:
        if p.pair_id not in by_pair:
            pair_order.append(p.pair_id)
        by_pair[p.pair_id].append(p)

    fit: list[PromptItem] = []
    cal: list[PromptItem] = []
    ev: list[PromptItem] = []
    used_pairs: set[str] = set()

    for pid in pair_order:
        items = by_pair[pid]
        if len(fit) + len(items) <= n_fit:
            fit.extend(items)
            used_pairs.add(pid)
        elif len(cal) + len(items) <= n_cal and pid not in used_pairs:
            cal.extend(items)
            used_pairs.add(pid)
        elif len(ev) + len(items) <= n_eval and pid not in used_pairs:
            ev.extend(items)
            used_pairs.add(pid)
        if len(fit) == n_fit and len(cal) == n_cal and len(ev) == n_eval:
            break

    if not (len(fit) == n_fit and len(cal) == n_cal and len(ev) == n_eval):
        fit = prompts[:n_fit]
        cal = prompts[n_fit : n_fit + n_cal]
        ev = prompts[n_fit + n_cal : n_fit + n_cal + n_eval]

    f_ids = {p.prompt_id for p in fit}
    c_ids = {p.prompt_id for p in cal}
    e_ids = {p.prompt_id for p in ev}
    assert f_ids.isdisjoint(c_ids) and f_ids.isdisjoint(e_ids) and c_ids.isdisjoint(e_ids)
    return fit, cal, ev


def build_3way_task_splits(tok) -> tuple[dict[str, list[PromptItem]], dict[str, list[PromptItem]], dict[str, list[PromptItem]]]:
    pic_reg = [p for p in build_picture_agreement_prompts(tok)["prompts"] if p.metadata["regime"] == "regular"]
    verb = build_verb_agreement_prompts(tok)
    an = build_an_agreement_prompts(tok)
    copy = build_copying_prompts(tok, max_pairs=32)
    role2x = build_ioi_and_role_2x2_prompts(tok, max_pairs=32)["cells"]["2x_role_question"]
    mult = build_arithmetic_prompts(tok)["multiplication"]

    fit_tasks: dict[str, list[PromptItem]] = {}
    cal_tasks: dict[str, list[PromptItem]] = {}
    eval_tasks: dict[str, list[PromptItem]] = {}

    for tname, plist in (
        ("picture_agreement", pic_reg),
        ("verb_agreement", verb),
        ("an_agreement", an),
        ("copying", copy),
        ("role_2x_role_question", role2x),
    ):
        ft, ct, et = _split_3way_disjoint(plist, n_fit=20, n_cal=4, n_eval=20)
        fit_tasks[tname] = ft
        cal_tasks[tname] = ct
        eval_tasks[tname] = et

    # Pure off-target 6th task (24 prompts -> 4 cal + 20 eval)
    cal_m, ev_m = mult[:4], mult[4:24]
    assert {p.prompt_id for p in cal_m}.isdisjoint({p.prompt_id for p in ev_m})
    cal_tasks["multiplication"] = cal_m
    eval_tasks["multiplication"] = ev_m
    return fit_tasks, cal_tasks, eval_tasks


def _pack_eval_tensors(tasks: dict[str, list[PromptItem]], pad_id: int, device: torch.device, max_len: int = 56):
    items: list[PromptItem] = []
    slices: dict[str, slice] = {}
    cur = 0
    for tname, plist in tasks.items():
        items.extend(plist)
        slices[tname] = slice(cur, cur + len(plist))
        cur += len(plist)
    ids, mask = left_pad_batch([p.input_ids for p in items], pad_id, max_len=max_len)
    tgt = torch.tensor([p.target_id for p in items], dtype=torch.long, device=device)
    alt = torch.tensor([p.alt_id for p in items], dtype=torch.long, device=device)
    row = torch.arange(len(items), device=device)
    return ids.to(device), mask.to(device), slices, tgt, alt, row


def _run_sealed_arm(
    arm_name: str,
    forecast_id: str,
    unit_ids: list[str],
    unit_objs: dict[str, Any],
    unit_task_map: dict[str, str],
    struct_fn,
    apply_ctx_fn,
    dir_deriv_fn,
    eval_split_means_fn,
    clean_cal: dict[str, float],
    clean_ev: dict[str, float],
    eval_tasks: dict[str, list[PromptItem]],
    seed: int,
) -> dict[str, Any]:
    """Generic sealed-forecast harness shared cleanly by LoRA and Steering arms."""
    ALPHAS = (0.5, 1.0)
    EPS = 0.10
    rng = np.random.default_rng(seed)

    single_cal: dict[tuple[str, float, str], float] = {}
    single_ev: dict[tuple[str, float, str], float] = {}
    for uid in unit_ids:
        for alpha in ALPHAS:
            with apply_ctx_fn([(unit_objs[uid], alpha)]):
                mc = eval_split_means_fn("cal4")
                me = eval_split_means_fn("eval20")
            for tname in eval_tasks:
                single_cal[(uid, alpha, tname)] = mc[tname] - clean_cal[tname]
                single_ev[(uid, alpha, tname)] = me[tname] - clean_ev[tname]

    # Log single-unit target vs off-target selectivity summary at alpha=1.0
    single_stats = []
    for uid in unit_ids:
        ut = unit_task_map[uid]
        if ut in eval_tasks:
            on_v = abs(single_ev[(uid, 1.0, ut)])
            off_v = float(np.mean([abs(single_ev[(uid, 1.0, t)]) for t in eval_tasks if t != ut]))
        else:
            on_v = 0.0
            off_v = float(np.mean([abs(single_ev[(uid, 1.0, t)]) for t in eval_tasks]))
        single_stats.append({"id": uid, "target_task": ut, "on_target_abs": on_v, "mean_off_target_abs": off_v})

    # O(N) directional derivatives for 2nd-order Hessian cross terms
    d0 = dir_deriv_fn()
    d_pert: dict[str, dict[tuple[str, str], float]] = {}
    for uid in unit_ids:
        with apply_ctx_fn([(unit_objs[uid], EPS)]):
            d_pert[uid] = dir_deriv_fn()

    # All C(14, 2) = 91 pairs -> 46 train, 45 sealed test
    raw_pairs = list(combinations(unit_ids, 2))
    pairs: list[dict[str, Any]] = []
    for p_idx, (ua, ub) in enumerate(raw_pairs):
        pairs.append(
            {
                "pair_id": f"{arm_name}_p{p_idx:02d}",
                "split": "train" if p_idx % 2 == 0 else "test",
                "a": ua,
                "b": ub,
            }
        )

    train_rows: list[dict[str, Any]] = []
    test_meta: list[dict[str, Any]] = []

    for p in pairs:
        ua, ub, split = p["a"], p["b"], p["split"]
        x_geom = np.array(struct_fn(unit_objs[ua], unit_objs[ub]), dtype=np.float64)
        for alpha in ALPHAS:
            with apply_ctx_fn([(unit_objs[ua], alpha), (unit_objs[ub], alpha)]):
                mc = eval_split_means_fn("cal4")
                me = eval_split_means_fn("eval20") if split == "train" else None
            for tname in eval_tasks:
                da_cal = single_cal[(ua, alpha, tname)]
                db_cal = single_cal[(ub, alpha, tname)]
                i_cal4 = (mc[tname] - clean_cal[tname]) - (da_cal + db_cal)

                da_ev = single_ev[(ua, alpha, tname)]
                db_ev = single_ev[(ub, alpha, tname)]
                h_c = hessian_cross_term_from_directional_derivs(d0, d_pert, ua, ub, tname, eps=EPS)
                t_hess = (alpha**2) * h_c

                xs = np.concatenate([x_geom, [alpha * x_geom[0] * (abs(da_ev) + abs(db_ev)), alpha]])
                xg = np.array([t_hess, abs(t_hess)], dtype=np.float64)
                xc = np.array([i_cal4, alpha * i_cal4], dtype=np.float64)

                item = {
                    "pair_id": p["pair_id"],
                    "a": ua,
                    "b": ub,
                    "task": tname,
                    "alpha": alpha,
                    "da": da_ev,
                    "db": db_ev,
                    "x_struct": xs,
                    "x_grad": xg,
                    "x_cal4": xc,
                }
                if split == "train":
                    assert me is not None
                    item["dab"] = me[tname] - clean_ev[tname]
                    train_rows.append(item)
                else:
                    test_meta.append(item)

    add_ints: dict[str, ConformalAdditiveIntervals] = {}
    shrk_mods: dict[str, ConformalHeteroscedasticRidgeModel] = {}
    shuf_mods: dict[str, ConformalHeteroscedasticRidgeModel] = {}
    map_mods: dict[str, ConformalHeteroscedasticRidgeModel] = {}
    grad_mods: dict[str, ConformalHeteroscedasticRidgeModel] = {}
    cal4_mods: dict[str, ConformalHeteroscedasticRidgeModel] = {}

    for tname in eval_tasks:
        sub = [r for r in train_rows if r["task"] == tname]
        da = np.array([r["da"] for r in sub], dtype=np.float64)
        db = np.array([r["db"] for r in sub], dtype=np.float64)
        dab = np.array([r["dab"] for r in sub], dtype=np.float64)
        al = np.array([r["alpha"] for r in sub], dtype=np.float64)
        pids = [str(r["pair_id"]) for r in sub]

        xm = build_marginal_features(da, db, al)
        xs = np.vstack([r["x_struct"] for r in sub])
        xg = np.vstack([r["x_grad"] for r in sub])
        xc = np.vstack([r["x_cal4"] for r in sub])
        perm = rng.permutation(len(sub))

        add_ints[tname] = ConformalAdditiveIntervals.fit(da, db, dab, pair_ids=pids)
        shrk_mods[tname] = ConformalHeteroscedasticRidgeModel.fit(xm, da, db, dab, pair_ids=pids, l2_reg=8.0)
        shuf_mods[tname] = ConformalHeteroscedasticRidgeModel.fit(np.hstack([xm, xs[perm]]), da, db, dab, pair_ids=pids, l2_reg=8.0)
        map_mods[tname] = ConformalHeteroscedasticRidgeModel.fit(np.hstack([xm, xs]), da, db, dab, pair_ids=pids, l2_reg=8.0)
        grad_mods[tname] = ConformalHeteroscedasticRidgeModel.fit(np.hstack([xm, xg]), da, db, dab, pair_ids=pids, l2_reg=8.0)
        cal4_mods[tname] = ConformalHeteroscedasticRidgeModel.fit(np.hstack([xm, xc]), da, db, dab, pair_ids=pids, l2_reg=8.0)

    forecast_records = []
    for item in test_meta:
        tname = item["task"]
        da = np.array([item["da"]], dtype=np.float64)
        db = np.array([item["db"]], dtype=np.float64)
        al = np.array([item["alpha"]], dtype=np.float64)
        xm = build_marginal_features(da, db, al)
        xs = item["x_struct"][None, :]
        xg = item["x_grad"][None, :]
        xc = item["x_cal4"][None, :]

        p_a, lo_a, hi_a = add_ints[tname].predict(da, db)
        p_sk, lo_sk, hi_sk = shrk_mods[tname].predict(xm, da, db)
        p_sf, lo_sf, hi_sf = shuf_mods[tname].predict(np.hstack([xm, xs]), da, db)
        p_mp, lo_mp, hi_mp = map_mods[tname].predict(np.hstack([xm, xs]), da, db)
        p_gr, lo_gr, hi_gr = grad_mods[tname].predict(np.hstack([xm, xg]), da, db)
        p_c4, lo_c4, hi_c4 = cal4_mods[tname].predict(np.hstack([xm, xc]), da, db)

        forecast_records.append(
            {
                "pair_id": item["pair_id"],
                "task": tname,
                "alpha": item["alpha"],
                "predictions": {
                    "additive": {"mean": float(p_a[0]), "ci_low": float(lo_a[0]), "ci_high": float(hi_a[0])},
                    "shrunken_sum": {"mean": float(p_sk[0]), "ci_low": float(lo_sk[0]), "ci_high": float(hi_sk[0])},
                    "shuffled_control": {"mean": float(p_sf[0]), "ci_low": float(lo_sf[0]), "ci_high": float(hi_sf[0])},
                    "map_structural": {"mean": float(p_mp[0]), "ci_low": float(lo_mp[0]), "ci_high": float(hi_mp[0])},
                    "second_order_grad": {"mean": float(p_gr[0]), "ci_low": float(lo_gr[0]), "ci_high": float(hi_gr[0])},
                    "few_prompt_pair_cal": {"mean": float(p_c4[0]), "ci_low": float(lo_c4[0]), "ci_high": float(hi_c4[0])},
                },
            }
        )

    sealed_path = freeze_forecasts(
        forecast_id,
        forecast_records,
        FORECASTS_DIR,
        metadata={"arm": arm_name, "n_train_rows": len(train_rows), "n_test_rows": len(test_meta)},
    )

    # Reveal eval_20 joint test outcomes
    observed: dict[tuple[str, str, float], dict[str, float]] = {}
    pair_rows: list[dict[str, Any]] = [
        {
            "pair_id": r["pair_id"],
            "split": "train",
            "a": r["a"],
            "b": r["b"],
            "task": r["task"],
            "alpha": r["alpha"],
            "delta_a": r["da"],
            "delta_b": r["db"],
            "delta_ab": r["dab"],
            "nonadditivity": r["dab"] - (r["da"] + r["db"]),
        }
        for r in train_rows
    ]

    test_by_pa: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for item in test_meta:
        test_by_pa[(item["pair_id"], item["alpha"])].append(item)

    for (pid, alpha), items in test_by_pa.items():
        ua, ub = items[0]["a"], items[0]["b"]
        with apply_ctx_fn([(unit_objs[ua], alpha), (unit_objs[ub], alpha)]):
            me = eval_split_means_fn("eval20")
        for item in items:
            tname = item["task"]
            dab = me[tname] - clean_ev[tname]
            da, db = item["da"], item["db"]
            observed[(pid, tname, alpha)] = {"delta_a": da, "delta_b": db, "delta_ab": dab}
            pair_rows.append(
                {
                    "pair_id": pid,
                    "split": "test",
                    "a": ua,
                    "b": ub,
                    "task": tname,
                    "alpha": alpha,
                    "delta_a": da,
                    "delta_b": db,
                    "delta_ab": dab,
                    "nonadditivity": dab - (da + db),
                }
            )

    predictors = [
        "additive",
        "shrunken_sum",
        "shuffled_control",
        "map_structural",
        "second_order_grad",
        "few_prompt_pair_cal",
    ]
    scores_05 = score_forecasts(sealed_path, observed, predictors, nonadd_tau=0.05)
    scores_10 = score_forecasts(sealed_path, observed, predictors, nonadd_tau=0.10)

    return {
        "arm_name": arm_name,
        "n_units": len(unit_ids),
        "n_pairs": len(pairs),
        "sealed_forecast_path": str(sealed_path),
        "single_unit_summary": single_stats,
        "scores_tau_0.05": scores_05,
        "scores_tau_0.10": scores_10,
        "pair_rows": pair_rows,
    }


def main() -> None:
    ensure_dirs()
    repo_id = "NousResearch/Meta-Llama-3.1-8B"
    print(f"Loading {repo_id} in BF16 on cuda...")
    tok = AutoTokenizer.from_pretrained(repo_id)
    tok.padding_side = "left"
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        repo_id,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    ).eval()
    model.requires_grad_(False)
    device = next(model.parameters()).device
    pad_id = tok.pad_token_id
    d_model = int(model.config.hidden_size)

    fit_tasks, cal_tasks, eval_tasks = build_3way_task_splits(tok)
    cal_ids, cal_mask, cal_slices, cal_tgt, cal_alt, cal_row = _pack_eval_tensors(cal_tasks, pad_id, device)
    ev_ids, ev_mask, ev_slices, ev_tgt, ev_alt, ev_row = _pack_eval_tensors(eval_tasks, pad_id, device)

    @torch.no_grad()
    def eval_split_means(split: str) -> dict[str, float]:
        if split == "cal4":
            la = model(input_ids=cal_ids, attention_mask=cal_mask, use_cache=False).logits[:, -1, :].float()
            margins = la[cal_row, cal_tgt] - la[cal_row, cal_alt]
            return {t: float(margins[sl].mean().item()) for t, sl in cal_slices.items()}
        l1 = model(input_ids=ev_ids[:60], attention_mask=ev_mask[:60], use_cache=False).logits[:, -1, :].float()
        l2 = model(input_ids=ev_ids[60:], attention_mask=ev_mask[60:], use_cache=False).logits[:, -1, :].float()
        logits_all = torch.cat([l1, l2], dim=0)
        margins = logits_all[ev_row, ev_tgt] - logits_all[ev_row, ev_alt]
        return {t: float(margins[sl].mean().item()) for t, sl in ev_slices.items()}

    clean_cal = eval_split_means("cal4")
    clean_ev = eval_split_means("eval20")

    # =========================================================================
    # Arm A: Rank-4 LoRA Adapter Composition (14 adapters -> 91 pairs / 540 rows)
    # =========================================================================
    print("\n=== Arm A: Training 14 Rank-4 LoRA Adapters on fit_20 ===")
    lora_specs = [
        ("lora_pic_early_neg", "picture_agreement", [6, 7, 8, 9, 10, 11], -1.0),
        ("lora_pic_late_neg", "picture_agreement", [18, 19, 20, 21, 22, 23], -1.0),
        ("lora_verb_early_neg", "verb_agreement", [6, 7, 8, 9, 10, 11], -1.0),
        ("lora_verb_late_neg", "verb_agreement", [18, 19, 20, 21, 22, 23], -1.0),
        ("lora_an_early_neg", "an_agreement", [6, 7, 8, 9, 10, 11], -1.0),
        ("lora_an_late_neg", "an_agreement", [18, 19, 20, 21, 22, 23], -1.0),
        ("lora_copy_early_neg", "copying", [6, 7, 8, 9, 10, 11], -1.0),
        ("lora_copy_late_neg", "copying", [18, 19, 20, 21, 22, 23], -1.0),
        ("lora_role_early_neg", "role_2x_role_question", [6, 7, 8, 9, 10, 11], -1.0),
        ("lora_role_late_neg", "role_2x_role_question", [18, 19, 20, 21, 22, 23], -1.0),
        ("lora_pic_ov_pos", "picture_agreement", [8, 9, 10, 11, 12, 13], 1.0),
        ("lora_pic_late_pos", "picture_agreement", [16, 17, 18, 19, 20, 21], 1.0),
        ("lora_verb_ov_neg", "verb_agreement", [8, 9, 10, 11, 12, 13], -1.0),
        ("lora_verb_late_pos", "verb_agreement", [16, 17, 18, 19, 20, 21], 1.0),
    ]
    adapters: dict[str, LlamaLoRAAdapter] = {}
    t0 = time.time()
    for idx_s, (aid, tname, layers_idx, pol) in enumerate(lora_specs):
        plist = fit_tasks[tname]
        f_ids, f_mask = left_pad_batch([p.input_ids for p in plist], pad_id, max_len=56)
        f_tgt = torch.tensor([p.target_id for p in plist], dtype=torch.long)
        f_alt = torch.tensor([p.alt_id for p in plist], dtype=torch.long)
        ad = fit_llama_lora_adapter(
            model,
            adapter_id=aid,
            task=tname,
            layers_idx=layers_idx,
            fit_ids=f_ids,
            fit_mask=f_mask,
            tgt_ids=f_tgt,
            alt_ids=f_alt,
            polarity=pol,
            rank=4,
            n_steps=24,
            lr=2e-3,
            target_delta_mag=1.2,
            seed=2026 + idx_s,
        )
        adapters[aid] = ad
    print(f"  Trained {len(adapters)} rank-4 LoRA adapters in {time.time() - t0:.1f}s.")

    lora_ids = [s[0] for s in lora_specs]
    lora_arm = _run_sealed_arm(
        arm_name="lora_r4",
        forecast_id="llama_lora_real_edits",
        unit_ids=lora_ids,
        unit_objs=adapters,
        unit_task_map={s[0]: s[1] for s in lora_specs},
        struct_fn=lora_pair_structural_features,
        apply_ctx_fn=lambda pairs_sc: apply_lora_adapters(model, pairs_sc),
        dir_deriv_fn=lambda: compute_lora_directional_derivatives(
            model, [adapters[uid] for uid in lora_ids], ev_ids, ev_mask, ev_slices, ev_tgt, ev_alt, micro_batch_size=20
        ),
        eval_split_means_fn=eval_split_means,
        clean_cal=clean_cal,
        clean_ev=clean_ev,
        eval_tasks=eval_tasks,
        seed=20261219,
    )
    print("  LoRA Arm Results (tau=0.05):")
    for pname, m in lora_arm["scores_tau_0.05"]["models"].items():
        print(
            f"    {pname:20s} | mae={m['overall_mae']:.4f} | na_mae={m['nonadd_mae']:.4f} | "
            f"P@K=R@K={m['tail_precision_at_k']:.1%} | tailPI={m['tail_pi95_coverage']:.1%} | "
            f"vs_add={m['mae_reduction_pct_vs_additive']:+.1f}% | vs_shrk={m['mae_reduction_pct_vs_shrunken']:+.1f}%"
        )

    # =========================================================================
    # Arm B: Contrastive Activation Steering + Norm-Matched Random Controls
    # =========================================================================
    print("\n=== Arm B: Extracting 10 Contrastive Steering + 4 Norm-Matched Random Vectors ===")
    vectors: dict[str, LlamaSteeringVector] = {}
    layer_norms: dict[int, list[float]] = {12: [], 20: []}

    for tname in ("picture_agreement", "verb_agreement", "an_agreement", "copying", "role_2x_role_question"):
        plist = fit_tasks[tname]
        # Contrastive halves: pair_side_0 vs pair_side_1
        by_p: dict[str, list[PromptItem]] = defaultdict(list)
        for p in plist:
            by_p[p.pair_id].append(p)
        pos_items = [v[0] for v in by_p.values() if len(v) >= 2]
        neg_items = [v[1] for v in by_p.values() if len(v) >= 2]
        pos_ids, pos_mask = left_pad_batch([p.input_ids for p in pos_items], pad_id, max_len=56)
        neg_ids, neg_mask = left_pad_batch([p.input_ids for p in neg_items], pad_id, max_len=56)
        for l_idx in (12, 20):
            vid = f"steer_{tname[:4]}_L{l_idx}"
            sv = extract_contrastive_steering_vector(
                model, vid, tname, l_idx, pos_ids, pos_mask, neg_ids, neg_mask, norm_fraction_of_resid=0.18
            )
            vectors[vid] = sv
            layer_norms[l_idx].append(float(sv.vector.norm().item()))

    for r_idx, l_idx in enumerate((12, 12, 20, 20)):
        mean_norm = float(np.mean(layer_norms[l_idx]))
        vid = f"rand_L{l_idx}_{r_idx}"
        vectors[vid] = make_random_steering_vector(vid, l_idx, d_model, target_norm=mean_norm, seed=9000 + r_idx)

    steer_ids = list(vectors.keys())
    steering_arm = _run_sealed_arm(
        arm_name="steer",
        forecast_id="llama_steering_real_edits",
        unit_ids=steer_ids,
        unit_objs=vectors,
        unit_task_map={k: vectors[k].task for k in steer_ids},
        struct_fn=steering_pair_structural_features,
        apply_ctx_fn=lambda pairs_sc: apply_steering_vectors(model, pairs_sc),
        dir_deriv_fn=lambda: compute_steering_directional_derivatives(
            model, [vectors[uid] for uid in steer_ids], ev_ids, ev_mask, ev_slices, ev_tgt, ev_alt, micro_batch_size=20
        ),
        eval_split_means_fn=eval_split_means,
        clean_cal=clean_cal,
        clean_ev=clean_ev,
        eval_tasks=eval_tasks,
        seed=20261220,
    )

    # arXiv:2609.06951 summary: Contrastive vs Random Norm-Matched off-target drift
    cont_stats = [r for r in steering_arm["single_unit_summary"] if r["target_task"] != "random_control"]
    rand_stats = [r for r in steering_arm["single_unit_summary"] if r["target_task"] == "random_control"]
    steering_arm["arxiv_2609_06951_random_vs_contrastive"] = {
        "contrastive_mean_on_target_abs": float(np.mean([r["on_target_abs"] for r in cont_stats])),
        "contrastive_mean_off_target_abs": float(np.mean([r["mean_off_target_abs"] for r in cont_stats])),
        "random_norm_matched_mean_off_target_abs": float(np.mean([r["mean_off_target_abs"] for r in rand_stats])),
    }
    print("  Steering Arm Results (tau=0.05):")
    for pname, m in steering_arm["scores_tau_0.05"]["models"].items():
        print(
            f"    {pname:20s} | mae={m['overall_mae']:.4f} | na_mae={m['nonadd_mae']:.4f} | "
            f"P@K=R@K={m['tail_precision_at_k']:.1%} | tailPI={m['tail_pi95_coverage']:.1%} | "
            f"vs_add={m['mae_reduction_pct_vs_additive']:+.1f}% | vs_shrk={m['mae_reduction_pct_vs_shrunken']:+.1f}%"
        )
    print("  arXiv:2609.06951 check:", steering_arm["arxiv_2609_06951_random_vs_contrastive"])

    out_path = LLAMA_REAL_EDITS_DIR / "llama_real_edits_study.json"
    out_path.write_text(
        json.dumps(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "model_repo": repo_id,
                "arm_a_lora_r4": lora_arm,
                "arm_b_steering": steering_arm,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved -> {out_path}")

    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
