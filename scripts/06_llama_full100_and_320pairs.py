"""Full Phase-1 100-group Llama-3.1-8B validation (x32 matched controls) + 320-pair sealed atlas."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
import json
import time
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from mapping_ai.catalog.goodfire import (
    ANCHOR_COMMUNITY_IDS,
    CATEGORY_SLOTS,
    extract_neuron_sets,
    fetch_community_detail,
    fetch_goodfire_index,
    select_phase1_panel,
    span_filtered_neurons,
)
from mapping_ai.forecasting.tournament import (
    RidgeInteractionModel,
    freeze_forecasts,
    score_forecasts,
)
from mapping_ai.interventions.llama_mlp import (
    apply_mlp_activation_ablation,
    apply_mlp_sufficiency_ablation,
    apply_mlp_weight_edit,
    collect_layer_mlp_stats,
    sample_matched_controls,
)
from mapping_ai.paths import FORECASTS_DIR, GOODFIRE_CACHE_DIR, LLAMA_RESULTS_DIR, ensure_dirs
from mapping_ai.stats.metrics import benjamini_hochberg, compute_kl_divergence
from mapping_ai.tasks.prompts import (
    PromptItem,
    build_an_agreement_prompts,
    build_arithmetic_prompts,
    build_copying_prompts,
    build_ioi_and_role_2x2_prompts,
    build_picture_agreement_prompts,
    build_verb_agreement_prompts,
)


def left_pad_batch(seqs: list[list[int]], pad_id: int, max_len: int = 48) -> tuple[torch.Tensor, torch.Tensor]:
    """Left-pad token ID lists up to max_len so position -1 is always the target prediction token."""
    trimmed = [s[-max_len:] for s in seqs]
    t_max = max(len(s) for s in trimmed)
    ids = torch.full((len(trimmed), t_max), pad_id, dtype=torch.long)
    mask = torch.zeros((len(trimmed), t_max), dtype=torch.long)
    for i, s in enumerate(trimmed):
        ids[i, -len(s) :] = torch.tensor(s, dtype=torch.long)
        mask[i, -len(s) :] = 1
    return ids, mask


@torch.no_grad()
def run_all_100_validation(
    model,
    tok,
    index_data: dict[str, Any],
    panel_entries: list[dict[str, Any]],
) -> dict[str, Any]:
    """Part 2A: Validate ALL 100 Phase-1 Goodfire groups against 32 matched controls + BH-FDR."""
    device = next(model.parameters()).device
    pad_id = tok.pad_token_id

    # Build independent synthetic prompt pools for domains with exact prompt generators
    pic_prompts = build_picture_agreement_prompts(tok)["prompts"]
    copy_prompts = build_copying_prompts(tok, max_pairs=24)
    verb_prompts = build_verb_agreement_prompts(tok)
    an_prompts = build_an_agreement_prompts(tok)
    arith = build_arithmetic_prompts(tok)

    pic_reg_pl = [p for p in pic_prompts if p.metadata["regime"] == "regular" and p.metadata["expected_plural"]]
    an_v = [p for p in an_prompts if p.subgroup == "article_an"]
    an_c = [p for p in an_prompts if p.subgroup == "article_a"]
    fixed_nocue_ids = [p.input_ids for p in copy_prompts[:8]] + [p.input_ids for p in arith["addition"][:8]]

    # Collect per-layer clean stats once
    cal_seqs = [p.input_ids for p in pic_reg_pl[:16]] + [p.input_ids for p in copy_prompts[:16]]
    cal_ids, cal_mask = left_pad_batch(cal_seqs, pad_id, max_len=48)
    print("  Collecting Llama-3.1-8B per-layer MLP activation/norm stats...")
    # Pass attention mask? collect_layer_mlp_stats takes batches; wrap clean unpadded subsets by length
    by_len: dict[int, list[list[int]]] = defaultdict(list)
    for s in cal_seqs:
        by_len[len(s)].append(s)
    cal_batches = [torch.tensor(v[:16], dtype=torch.long) for v in by_len.values()]
    layer_stats = collect_layer_mlp_stats(model, cal_batches)

    def pick_16_cue_and_16_nocue(detail: dict[str, Any]) -> tuple[str, str, list[list[int]], list[list[int]]]:
        nm = detail["name"].lower()
        if "plural" in nm:
            cues = [
                tok.encode(
                    f"The {p.metadata['left_noun']}"
                    if p.metadata["left_noun"].endswith("s")
                    else f"The {p.metadata['right_noun']}",
                    add_special_tokens=True,
                )
                for p in pic_reg_pl[:16]
            ]
            return "plural_s", "independent_synthetic", cues, fixed_nocue_ids
        if "after 'there'" in nm:
            return "there_is_are", "independent_synthetic", [p.input_ids for p in pic_prompts[:16]], fixed_nocue_ids
        if "'an'" in nm or "after 'a'" in nm:
            cues = [p.input_ids for p in an_v[:16]] if "'an'" in nm else [p.input_ids for p in an_c[:16]]
            return "article_agreement", "independent_synthetic", cues, fixed_nocue_ids
        if "copy" in nm:
            return "copying", "independent_synthetic", [p.input_ids for p in copy_prompts[8:24]], [p.input_ids for p in verb_prompts[:16]]
        if any(k in nm for k in ("multiply", "multiplication", "compute", "binary", "formula", "equation", "sum")):
            return "arithmetic", "independent_synthetic", [p.input_ids for p in arith["multiplication"][:16]], [p.input_ids for p in verb_prompts[:16]]

        # Held-out context slices from Goodfire community prompts
        rel = [
            tok.encode(pr["t"], add_special_tokens=True)[-48:]
            for pr in detail.get("prompts", [])[:16]
            if isinstance(pr, dict) and pr.get("t")
        ]
        while len(rel) < 16 and rel:
            rel.append(rel[len(rel) % len(rel)])
        if not rel:
            rel = [p.input_ids for p in verb_prompts[:16]]
        return detail["class"], "heldout_corpus_slice", rel[:16], fixed_nocue_ids

    t_start = time.time()
    ledger: list[dict[str, Any]] = []
    raw_pvals: list[float] = []

    for idx, entry in enumerate(panel_entries):
        cid = str(entry["id"])
        detail = fetch_community_detail(cid, GOODFIRE_CACHE_DIR)
        sets = extract_neuron_sets(detail)
        neurons = sets["displayed_neurons"]
        layers = sorted({l for l, _ in neurons})
        probe_domain, eval_source, cue_ids, nocue_ids = pick_16_cue_and_16_nocue(detail)

        batch_ids, batch_mask = left_pad_batch(cue_ids + nocue_ids, pad_id, max_len=48)
        batch_ids = batch_ids.to(device)
        batch_mask = batch_mask.to(device)

        clean_logits = model(input_ids=batch_ids, attention_mask=batch_mask, use_cache=False).logits[:, -1, :].float()

        def run_kl(ctx) -> tuple[float, float]:
            with ctx:
                ed = model(input_ids=batch_ids, attention_mask=batch_mask, use_cache=False).logits[:, -1, :].float()
            kls = compute_kl_divergence(clean_logits, ed)
            return float(kls[:16].mean().item()), float(kls[16:].mean().item())

        kl_rem_cue, kl_rem_nocue = run_kl(apply_mlp_activation_ablation(model, neurons, positions="last", alpha=1.0))
        kl_wt_cue, kl_wt_nocue = run_kl(apply_mlp_weight_edit(model, neurons, alpha=1.0))
        kl_suff_cue, _ = run_kl(apply_mlp_sufficiency_ablation(model, layers, neurons, include_hubs=True))
        kl_hub_cue, _ = run_kl(apply_mlp_sufficiency_ablation(model, layers, [], include_hubs=True))

        controls = sample_matched_controls(neurons, layer_stats, n_controls=32, seed=20261217 + idx)
        ctrl_diffs = []
        for c_grp in controls:
            c_cue, c_nocue = run_kl(apply_mlp_activation_ablation(model, c_grp, positions="last", alpha=1.0))
            ctrl_diffs.append(c_cue - c_nocue)

        spec_diff = kl_rem_cue - kl_rem_nocue
        n_ge = sum(1 for x in ctrl_diffs if x >= spec_diff)
        emp_p = (n_ge + 1.0) / (len(ctrl_diffs) + 1.0)
        raw_pvals.append(emp_p)

        w_to_l_ratio = kl_wt_cue / max(kl_rem_cue, 1e-4)

        ledger.append(
            {
                "id": cid,
                "name": detail["name"],
                "class": detail["class"],
                "n_displayed": len(neurons),
                "n_full": len(sets["full_neurons"]),
                "layers": layers,
                "mean_layer": float(np.mean(layers)) if layers else 0.0,
                "probe_domain": probe_domain,
                "eval_source": eval_source,
                "kl_remove_cue": kl_rem_cue,
                "kl_weight_cue": kl_wt_cue,
                "weight_to_last_kl_ratio": w_to_l_ratio,
                "kl_suff_cue": kl_suff_cue,
                "kl_hub_cue": kl_hub_cue,
                "kl_remove_nocue": kl_rem_nocue,
                "kl_weight_nocue": kl_wt_nocue,
                "specificity_diff": spec_diff,
                "matched_ctrl_mean_diff": float(np.mean(ctrl_diffs)),
                "matched_ctrl_max_diff": float(np.max(ctrl_diffs)),
                "empirical_p": emp_p,
            }
        )

        if (idx + 1) % 10 == 0:
            elapsed = time.time() - t_start
            print(f"  Validated {idx + 1}/100 groups ({elapsed:.1f}s elapsed)...")

    q_vals = benjamini_hochberg(raw_pvals)
    for row, q in zip(ledger, q_vals):
        row["bh_fdr_q"] = q
        if q <= 0.10 and row["specificity_diff"] > 0.10:
            row["status"] = "supported"
        elif row["kl_remove_cue"] < 0.10:
            row["status"] = "contradicted"
        else:
            row["status"] = "inconclusive"

    # Compute equal-group and catalog-weighted summary stats
    cat_counts = Counter(c["class"] for c in index_data["communities"])
    total_cat = len(index_data["communities"])
    class_weights = {cls: cnt / total_cat for cls, cnt in cat_counts.items()}

    by_class: dict[str, dict[str, Any]] = {}
    for cls in CATEGORY_SLOTS:
        sub = [r for r in ledger if r["class"] == cls]
        sup_rate = sum(1 for r in sub if r["status"] == "supported") / max(1, len(sub))
        con_rate = sum(1 for r in sub if r["status"] == "contradicted") / max(1, len(sub))
        by_class[cls] = {
            "n": len(sub),
            "n_supported": sum(1 for r in sub if r["status"] == "supported"),
            "n_inconclusive": sum(1 for r in sub if r["status"] == "inconclusive"),
            "n_contradicted": sum(1 for r in sub if r["status"] == "contradicted"),
            "support_rate": sup_rate,
            "contradicted_rate": con_rate,
            "median_kl_last": float(np.median([r["kl_remove_cue"] for r in sub])),
            "median_kl_weight": float(np.median([r["kl_weight_cue"] for r in sub])),
            "median_weight_to_last_ratio": float(np.median([r["weight_to_last_kl_ratio"] for r in sub])),
        }

    eq_support = sum(1 for r in ledger if r["status"] == "supported") / len(ledger)
    cat_support = sum(class_weights[cls] * by_class[cls]["support_rate"] for cls in CATEGORY_SLOTS)

    return {
        "n_groups": len(ledger),
        "elapsed_sec": round(time.time() - t_start, 2),
        "equal_group_support_rate": eq_support,
        "catalog_weighted_support_rate": cat_support,
        "status_counts": dict(Counter(r["status"] for r in ledger)),
        "by_class": by_class,
        "ledger": ledger,
    }


@torch.no_grad()
def run_320_pair_llama_tournament(
    model,
    tok,
    panel_entries: list[dict[str, Any]],
) -> dict[str, Any]:
    """Part 2B: Cache ~108 single-group weight edits & score 320 stratified pairs (1,600 sealed test rows)."""
    device = next(model.parameters()).device
    pad_id = tok.pad_token_id

    # Pool 100 Phase-1 communities + anchors
    pool_ids = list(dict.fromkeys([str(e["id"]) for e in panel_entries] + list(ANCHOR_COMMUNITY_IDS)))
    communities: dict[str, dict[str, Any]] = {}
    for cid in pool_ids:
        detail = fetch_community_detail(cid, GOODFIRE_CACHE_DIR)
        sets = extract_neuron_sets(detail)
        neurons = span_filtered_neurons(detail, 0, 6) if cid == "205874" else sets["displayed_neurons"]
        communities[cid] = {
            "id": cid,
            "name": detail["name"],
            "class": detail["class"],
            "neurons": neurons,
            "full_neurons": sets["full_neurons"],
            "layers": sorted({l for l, _ in neurons}),
        }

    # Build unified 120-prompt 5-task evaluation panel (24 challenge prompts/task)
    pic_reg = [p for p in build_picture_agreement_prompts(tok)["prompts"] if p.metadata["regime"] == "regular" and p.split == "challenge"][:24]
    an_agr = [p for p in build_an_agreement_prompts(tok) if p.split == "challenge"][:24]
    copying = [p for p in build_copying_prompts(tok, max_pairs=24) if p.split == "challenge"][:24]
    role2x = [p for p in build_ioi_and_role_2x2_prompts(tok, max_pairs=24)["cells"]["2x_role_question"] if p.split == "challenge"][:24]
    mult = build_arithmetic_prompts(tok)["multiplication"][:24]

    eval_tasks = {
        "picture_agreement": pic_reg,
        "an_agreement": an_agr,
        "copying": copying,
        "role_2x_role_question": role2x,
        "multiplication": mult,
    }
    all_eval_items: list[PromptItem] = []
    task_slices: dict[str, slice] = {}
    offset = 0
    for tname, plist in eval_tasks.items():
        all_eval_items.extend(plist)
        task_slices[tname] = slice(offset, offset + len(plist))
        offset += len(plist)

    # Pack 120 prompts into 2 left-padded batches of 60 for fast single-pass eval
    batch_a_ids, batch_a_mask = left_pad_batch([p.input_ids for p in all_eval_items[:60]], pad_id, max_len=64)
    batch_b_ids, batch_b_mask = left_pad_batch([p.input_ids for p in all_eval_items[60:]], pad_id, max_len=64)
    batch_a_ids, batch_a_mask = batch_a_ids.to(device), batch_a_mask.to(device)
    batch_b_ids, batch_b_mask = batch_b_ids.to(device), batch_b_mask.to(device)
    tgt_ids_t = torch.tensor([p.target_id for p in all_eval_items], dtype=torch.long, device=device)
    alt_ids_t = torch.tensor([p.alt_id for p in all_eval_items], dtype=torch.long, device=device)
    row_idx_t = torch.arange(len(all_eval_items), device=device)

    def eval_5tasks_means() -> dict[str, float]:
        la = model(input_ids=batch_a_ids, attention_mask=batch_a_mask, use_cache=False).logits[:, -1, :].float()
        lb = model(input_ids=batch_b_ids, attention_mask=batch_b_mask, use_cache=False).logits[:, -1, :].float()
        logits_all = torch.cat([la, lb], dim=0)
        margins = logits_all[row_idx_t, tgt_ids_t] - logits_all[row_idx_t, alt_ids_t]
        return {tname: float(margins[sl].mean().item()) for tname, sl in task_slices.items()}

    clean_means = eval_5tasks_means()

    # Construct 320 stratified pairs (80 per stratum)
    cids = sorted(communities.keys())
    pair_candidates = {
        "overlap_or_same_family": [],
        "early_to_late_coupled": [],
        "same_layer_band_parallel": [],
        "disjoint_cross_domain": [],
    }
    for a, b in combinations(cids, 2):
        na_d = set(communities[a]["neurons"])
        nb_d = set(communities[b]["neurons"])
        na_f = set(communities[a]["full_neurons"])
        nb_f = set(communities[b]["full_neurons"])
        la = set(communities[a]["layers"])
        lb = set(communities[b]["layers"])
        shared_d = len(na_d & nb_d)
        shared_f = len(na_f & nb_f)
        same_cls = communities[a]["class"] == communities[b]["class"]
        if shared_d > 0 or shared_f > 0 or (same_cls and len(la & lb) >= 2):
            pair_candidates["overlap_or_same_family"].append((-(shared_d * 100 + shared_f * 10 + len(la & lb)), a, b))
        elif (max(la) <= 14 and min(lb) >= 18) or (max(lb) <= 14 and min(la) >= 18):
            pair_candidates["early_to_late_coupled"].append((abs(np.mean(list(la)) - np.mean(list(lb))), a, b))
        elif len(la & lb) >= 2:
            pair_candidates["same_layer_band_parallel"].append((-len(la & lb), a, b))
        elif len(la & lb) == 0 and not same_cls:
            pair_candidates["disjoint_cross_domain"].append((0, a, b))

    rng = np.random.default_rng(20261217)
    pairs: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for stratum in ("overlap_or_same_family", "early_to_late_coupled", "same_layer_band_parallel", "disjoint_cross_domain"):
        cands = pair_candidates[stratum]
        if stratum in ("overlap_or_same_family", "same_layer_band_parallel"):
            cands.sort(key=lambda x: (x[0], x[1], x[2]))
        else:
            perm = rng.permutation(len(cands))
            cands = [cands[i] for i in perm]

        added = 0
        for _, a, b in cands:
            key = (a, b) if a < b else (b, a)
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            split = "train" if added % 2 == 0 else "test"
            pairs.append({"pair_id": f"{stratum[:6]}_{added:02d}", "regime": stratum, "split": split, "a": a, "b": b})
            added += 1
            if added >= 80:
                break
        print(f"  Stratum {stratum:26s}: {added} pairs")

    # Cache single-group weight edits for all participating communities
    used_cids = sorted({p["a"] for p in pairs} | {p["b"] for p in pairs})
    single_deltas: dict[tuple[str, float, str], float] = {}
    t0 = time.time()
    print(f"  Caching single-group weight edits for {len(used_cids)} communities...")
    for cid in used_cids:
        neurons = communities[cid]["neurons"]
        for alpha in (0.5, 1.0):
            with apply_mlp_weight_edit(model, neurons, alpha=alpha):
                m = eval_5tasks_means()
            for tname in eval_tasks:
                single_deltas[(cid, alpha, tname)] = m[tname] - clean_means[tname]
    print(f"  Cached {len(used_cids) * 2} single edits in {time.time() - t0:.1f}s.")

    def feat_vec(a: str, b: str, alpha: float, da: float, db: float) -> list[float]:
        na = set(communities[a]["neurons"])
        nb = set(communities[b]["neurons"])
        naf = set(communities[a]["full_neurons"])
        nbf = set(communities[b]["full_neurons"])
        la = communities[a]["layers"]
        lb = communities[b]["layers"]
        shared_d = len(na & nb)
        shared_f = len(naf & nbf)
        l_ov = len(set(la) & set(lb))
        gap = max(0, min(lb) - max(la)) + max(0, min(la) - max(lb))
        same_cls = float(communities[a]["class"] == communities[b]["class"])
        return [
            float(shared_d > 0),
            float(shared_d),
            float(shared_f),
            float(l_ov),
            float(gap),
            same_cls,
            float(len(na) + len(nb)),
            alpha,
            da * db,
            abs(da) + abs(db),
        ]

    # Measure TRAIN pairs first
    train_rows = []
    test_meta = []
    t1 = time.time()
    for p_idx, p in enumerate(pairs):
        a, b = p["a"], p["b"]
        union_neurons = sorted(set(communities[a]["neurons"]) | set(communities[b]["neurons"]))
        for alpha in (0.5, 1.0):
            if p["split"] == "train":
                with apply_mlp_weight_edit(model, union_neurons, alpha=alpha):
                    m = eval_5tasks_means()
                for tname in eval_tasks:
                    da = single_deltas[(a, alpha, tname)]
                    db = single_deltas[(b, alpha, tname)]
                    dab = m[tname] - clean_means[tname]
                    train_rows.append(
                        {
                            "pair_id": p["pair_id"],
                            "regime": p["regime"],
                            "a": a,
                            "b": b,
                            "task": tname,
                            "alpha": alpha,
                            "da": da,
                            "db": db,
                            "dab": dab,
                            "features": feat_vec(a, b, alpha, da, db),
                        }
                    )
            else:
                for tname in eval_tasks:
                    da = single_deltas[(a, alpha, tname)]
                    db = single_deltas[(b, alpha, tname)]
                    test_meta.append(
                        {
                            "pair_id": p["pair_id"],
                            "regime": p["regime"],
                            "a": a,
                            "b": b,
                            "union_neurons": union_neurons,
                            "task": tname,
                            "alpha": alpha,
                            "da": da,
                            "db": db,
                            "features": feat_vec(a, b, alpha, da, db),
                        }
                    )
        if (p_idx + 1) % 80 == 0:
            print(f"  Processed {p_idx + 1}/{len(pairs)} pairs (train phase, {time.time() - t1:.1f}s)...")

    # Fit per-task structural models & shuffled control
    struct_models: dict[str, RidgeInteractionModel] = {}
    shuf_models: dict[str, RidgeInteractionModel] = {}
    for tname in eval_tasks:
        t_rows = [r for r in train_rows if r["task"] == tname]
        x_tr = np.array([r["features"] for r in t_rows], dtype=np.float64)
        da_tr = np.array([r["da"] for r in t_rows], dtype=np.float64)
        db_tr = np.array([r["db"] for r in t_rows], dtype=np.float64)
        dab_tr = np.array([r["dab"] for r in t_rows], dtype=np.float64)
        struct_models[tname] = RidgeInteractionModel.fit(x_tr, da_tr, db_tr, dab_tr, l2_reg=10.0)
        perm = rng.permutation(len(x_tr))
        shuf_models[tname] = RidgeInteractionModel.fit(x_tr[perm], da_tr, db_tr, dab_tr, l2_reg=10.0)

    # Freeze & SHA-256 seal all 1,600 test forecasts
    forecast_records = []
    for item in test_meta:
        tname = item["task"]
        x_te = np.array([item["features"]], dtype=np.float64)
        da_te = np.array([item["da"]], dtype=np.float64)
        db_te = np.array([item["db"]], dtype=np.float64)
        p_s, lo_s, hi_s = struct_models[tname].predict(x_te, da_te, db_te)
        p_sh, lo_sh, hi_sh = shuf_models[tname].predict(x_te, da_te, db_te)
        add_v = float(item["da"] + item["db"])
        forecast_records.append(
            {
                "pair_id": item["pair_id"],
                "regime": item["regime"],
                "task": tname,
                "alpha": item["alpha"],
                "predictions": {
                    "zero_change": {"mean": 0.0, "ci_low": -0.05, "ci_high": 0.05},
                    "additive": {"mean": add_v, "ci_low": add_v - 0.10, "ci_high": add_v + 0.10},
                    "map_structural": {"mean": float(p_s[0]), "ci_low": float(lo_s[0]), "ci_high": float(hi_s[0])},
                    "shuffled_control": {"mean": float(p_sh[0]), "ci_low": float(lo_sh[0]), "ci_high": float(hi_sh[0])},
                },
            }
        )

    sealed_path = freeze_forecasts(
        "llama_full100_320pair_test",
        forecast_records,
        FORECASTS_DIR,
        metadata={"n_train_rows": len(train_rows), "n_test_rows": len(test_meta)},
    )

    # Reveal TEST pairs
    TOLERANCE = 0.10
    observed: dict[tuple[str, str, float], dict[str, float]] = {}
    all_pair_rows = [
        {
            "pair_id": r["pair_id"],
            "regime": r["regime"],
            "split": "train",
            "a": r["a"],
            "b": r["b"],
            "task": r["task"],
            "alpha": r["alpha"],
            "delta_a": r["da"],
            "delta_b": r["db"],
            "delta_ab": r["dab"],
            "nonadditivity": r["dab"] - (r["da"] + r["db"]),
            "preserved_within_tol": abs(r["dab"]) <= TOLERANCE,
        }
        for r in train_rows
    ]

    test_by_pa: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for item in test_meta:
        test_by_pa[(item["pair_id"], item["alpha"])].append(item)

    t2 = time.time()
    for idx_pa, ((pid, alpha), items) in enumerate(test_by_pa.items()):
        union_neurons = items[0]["union_neurons"]
        with apply_mlp_weight_edit(model, union_neurons, alpha=alpha):
            m = eval_5tasks_means()
        for item in items:
            tname = item["task"]
            dab = m[tname] - clean_means[tname]
            da, db = item["da"], item["db"]
            observed[(pid, tname, alpha)] = {"delta_a": da, "delta_b": db, "delta_ab": dab}
            all_pair_rows.append(
                {
                    "pair_id": pid,
                    "regime": item["regime"],
                    "split": "test",
                    "a": item["a"],
                    "b": item["b"],
                    "task": tname,
                    "alpha": alpha,
                    "delta_a": da,
                    "delta_b": db,
                    "delta_ab": dab,
                    "nonadditivity": dab - (da + db),
                    "preserved_within_tol": abs(dab) <= TOLERANCE,
                }
            )
        if (idx_pa + 1) % 80 == 0:
            print(f"  Revealed {idx_pa + 1}/{len(test_by_pa)} test (pair, alpha) edits ({time.time() - t2:.1f}s)...")

    tournament_scores = score_forecasts(
        sealed_path,
        observed,
        ["zero_change", "additive", "map_structural", "shuffled_control"],
        nonadd_tau=0.05,
    )

    return {
        "n_pairs": len(pairs),
        "n_communities_pooled": len(communities),
        "tolerance_logits": TOLERANCE,
        "sealed_forecast_path": str(sealed_path),
        "tournament_scores": tournament_scores,
        "pair_rows": all_pair_rows,
    }


def main() -> None:
    ensure_dirs()
    index_data = fetch_goodfire_index(GOODFIRE_CACHE_DIR)
    panel_entries = select_phase1_panel(index_data)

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

    print("\n=== Part 2A: Validating ALL 100 Phase-1 Goodfire Communities (x32 matched controls) ===")
    val_100 = run_all_100_validation(model, tok, index_data, panel_entries)
    print("Status counts:", val_100["status_counts"])
    print(
        f"Support rate: equal-group={val_100['equal_group_support_rate']:.1%}, "
        f"catalog-weighted={val_100['catalog_weighted_support_rate']:.1%}"
    )

    print("\n=== Part 2B: 320-Pair Stratified Llama Interaction Atlas & 1,600-Row Sealed Tournament ===")
    tourn_320 = run_320_pair_llama_tournament(model, tok, panel_entries)
    print("320-pair tournament models:", json.dumps(tourn_320["tournament_scores"]["models"], indent=2))

    out_path = LLAMA_RESULTS_DIR / "llama_full100_320pairs.json"
    out_path.write_text(
        json.dumps(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "model_repo": repo_id,
                "part_2a_100group_validation": val_100,
                "part_2b_320pair_tournament": tourn_320,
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
