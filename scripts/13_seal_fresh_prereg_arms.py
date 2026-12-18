"""Stage 1 (True Pre-Registration): Freeze & SHA-256 seal fresh Arms 10-12 BEFORE any held-out eval_20 joint run.

Fresh Arms 10-12 use:
- 100% disjoint prompt bank (`mapping_ai.tasks.fresh_prompts`) vs. Arms 7-9
- Arm 10: 560 brand-new Goodfire community pairs (0 overlap with Arms 1, 2, 7) from 250 pooled communities
- Arm 11: 16 fresh Rank-4 LoRA adapters (120 pairs: 60 train / 60 test) on fresh fit_20 prompts & fresh layers/seeds
- Arm 12: 12 fresh contrastive steering vectors (L10, L14, L18) + 4 norm-matched random vectors (120 pairs: 60 train / 60 test)
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
from itertools import combinations
import json
from pathlib import Path
import subprocess
import time
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from mapping_ai.catalog.goodfire import fetch_goodfire_index
from mapping_ai.forecasting.tournament import (
    ConformalAdditiveIntervals,
    ConformalHeteroscedasticRidgeModel,
    build_marginal_features,
    freeze_forecasts,
    verify_sealed_forecasts,
)
from mapping_ai.interventions.llama_mlp import apply_mlp_weight_edit
from mapping_ai.interventions.llama_real_edits import (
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
from mapping_ai.paths import DATA_DIR, FORECASTS_DIR, GOODFIRE_CACHE_DIR, LLAMA_RESULTS_DIR, ROOT_DIR, ensure_dirs
from mapping_ai.tasks.fresh_prompts import (
    assert_zero_overlap_with_prior_arms,
    build_fresh_2way_splits,
    build_fresh_3way_splits,
)
from mapping_ai.tasks.prompts import PromptItem


def _load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _verify_clean_git() -> str:
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=ROOT_DIR,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if status:
        raise RuntimeError(f"Git working tree must be clean before Stage 1 sealing:\n{status}")
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT_DIR,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _load_excluded_goodfire_pairs() -> set[tuple[str, str]]:
    """Collect every Goodfire (min(a,b), max(a,b)) pair ever used in Arms 1, 2, or 7."""
    excluded: set[tuple[str, str]] = set()
    sources = [
        (LLAMA_RESULTS_DIR / "llama_goodfire_study.json", ("exp_3c_36pair_tournament", "pair_rows")),
        (LLAMA_RESULTS_DIR / "llama_full100_320pairs.json", ("part_2b_320pair_tournament", "pair_rows")),
        (LLAMA_RESULTS_DIR / "llama_followup_tail_and_baselines.json", ("pair_rows",)),
    ]
    for path, keys in sources:
        data: Any = json.loads(path.read_text(encoding="utf-8"))
        for k in keys:
            data = data[k]
        for r in data:
            a, b = str(r["a"]), str(r["b"])
            excluded.add((a, b) if a < b else (b, a))
    return excluded


def _fit_and_freeze_predictors(
    forecast_id: str,
    task_names: list[str],
    train_rows: list[dict[str, Any]],
    test_meta: list[dict[str, Any]],
    metadata: dict[str, Any],
    l2_reg: float,
    rng: np.random.Generator,
) -> Path:
    add_ints: dict[str, ConformalAdditiveIntervals] = {}
    shrk_mods: dict[str, ConformalHeteroscedasticRidgeModel] = {}
    shuf_mods: dict[str, ConformalHeteroscedasticRidgeModel] = {}
    map_mods: dict[str, ConformalHeteroscedasticRidgeModel] = {}
    grad_mods: dict[str, ConformalHeteroscedasticRidgeModel] = {}
    cal4_mods: dict[str, ConformalHeteroscedasticRidgeModel] = {}

    for tname in task_names:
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
        shrk_mods[tname] = ConformalHeteroscedasticRidgeModel.fit(xm, da, db, dab, pair_ids=pids, l2_reg=l2_reg)
        shuf_mods[tname] = ConformalHeteroscedasticRidgeModel.fit(np.hstack([xm, xs[perm]]), da, db, dab, pair_ids=pids, l2_reg=l2_reg)
        map_mods[tname] = ConformalHeteroscedasticRidgeModel.fit(np.hstack([xm, xs]), da, db, dab, pair_ids=pids, l2_reg=l2_reg)
        grad_mods[tname] = ConformalHeteroscedasticRidgeModel.fit(np.hstack([xm, xg]), da, db, dab, pair_ids=pids, l2_reg=l2_reg)
        cal4_mods[tname] = ConformalHeteroscedasticRidgeModel.fit(np.hstack([xm, xc]), da, db, dab, pair_ids=pids, l2_reg=l2_reg)

    forecast_records: list[dict[str, Any]] = []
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

        rec = {
            "pair_id": item["pair_id"],
            "a": item["a"],
            "b": item["b"],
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
        if "regime" in item:
            rec["regime"] = item["regime"]
        forecast_records.append(rec)

    return freeze_forecasts(forecast_id, forecast_records, FORECASTS_DIR, metadata=metadata)


def main() -> None:
    ensure_dirs()
    code_git_commit = _verify_clean_git()
    print(f"Verified clean git checkout at commit: {code_git_commit}")

    s09 = _load_mod(ROOT_DIR / "scripts" / "09_llama_followup_tail_and_baselines.py", "s09_mod")
    s10 = _load_mod(ROOT_DIR / "scripts" / "10_llama_real_edits_study.py", "s10_mod")

    repo_id = "NousResearch/Meta-Llama-3.1-8B"
    tok = AutoTokenizer.from_pretrained(repo_id)
    tok.padding_side = "left"
    tok.pad_token = tok.eos_token

    # Verify 0 exact prompt overlap with Arms 7-9 BEFORE touching the GPU!
    old_texts: set[str] = set()
    for d in (*s09.build_disjoint_6task_splits(tok), *s10.build_3way_task_splits(tok)):
        for plist in d.values():
            for p in plist:
                old_texts.add(p.text)
    overlap_chk = assert_zero_overlap_with_prior_arms(tok, old_texts)
    print(f"Verified zero prompt overlap vs. Arms 7-9: {overlap_chk}")

    excluded_pairs = _load_excluded_goodfire_pairs()
    print(f"Loaded {len(excluded_pairs)} excluded prior Goodfire pairs from Arms 1, 2, 7.")

    print(f"Loading {repo_id} in BF16 on cuda...")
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

    # =========================================================================
    # ARM 10 (Fresh 7R): Collision-Enriched Fresh Goodfire Pairs on Fresh Prompts
    # =========================================================================
    print("\n=== Stage 1 — Arm 10 (Fresh 7R): Fresh Goodfire Communities & Pairs ===")
    index_data = fetch_goodfire_index(GOODFIRE_CACHE_DIR)
    communities = s09.select_pooled_220_communities(index_data, target_total=250)
    print(f"  Pooled {len(communities)} Goodfire communities.")
    cal_tasks_10, eval_tasks_10 = build_fresh_2way_splits(tok)
    cal_ids_10, cal_mask_10, cal_sl_10, cal_tgt_10, cal_alt_10, cal_row_10 = s09._pack_eval_tensors(cal_tasks_10, pad_id, device)
    ev_ids_10, ev_mask_10, ev_sl_10, ev_tgt_10, ev_alt_10, ev_row_10 = s09._pack_eval_tensors(eval_tasks_10, pad_id, device)

    @torch.no_grad()
    def eval_arm10(split: str) -> dict[str, float]:
        if split == "cal4":
            la = model(input_ids=cal_ids_10, attention_mask=cal_mask_10, use_cache=False).logits[:, -1, :].float()
            margins = la[cal_row_10, cal_tgt_10] - la[cal_row_10, cal_alt_10]
            return {t: float(margins[sl].mean().item()) for t, sl in cal_sl_10.items()}
        l1 = model(input_ids=ev_ids_10[:60], attention_mask=ev_mask_10[:60], use_cache=False).logits[:, -1, :].float()
        l2 = model(input_ids=ev_ids_10[60:], attention_mask=ev_mask_10[60:], use_cache=False).logits[:, -1, :].float()
        logits_all = torch.cat([l1, l2], dim=0)
        margins = logits_all[ev_row_10, ev_tgt_10] - logits_all[ev_row_10, ev_alt_10]
        return {t: float(margins[sl].mean().item()) for t, sl in ev_sl_10.items()}

    clean_cal_10 = eval_arm10("cal4")
    clean_ev_10 = eval_arm10("eval20")
    comm_dirs = s09.compute_community_weight_dirs(model, communities)
    cids = sorted(communities.keys())
    ALPHAS_10 = (0.5, 0.8, 1.0)
    single_cal_10: dict[tuple[str, float, str], float] = {}
    single_ev_10: dict[tuple[str, float, str], float] = {}
    t0 = time.time()
    for i, cid in enumerate(cids):
        neurons = communities[cid]["neurons"]
        for alpha in ALPHAS_10:
            with apply_mlp_weight_edit(model, neurons, alpha=alpha):
                mc = eval_arm10("cal4")
                me = eval_arm10("eval20")
            for tname in eval_tasks_10:
                single_cal_10[(cid, alpha, tname)] = mc[tname] - clean_cal_10[tname]
                single_ev_10[(cid, alpha, tname)] = me[tname] - clean_ev_10[tname]
        if (i + 1) % 50 == 0:
            print(f"  Arm 10 single forward passes: {i + 1}/{len(cids)} ({time.time() - t0:.1f}s)")

    EPS_GRAD = 0.10
    g0_10 = compute_mlp_neuron_scale_gradients(model, ev_ids_10, ev_mask_10, ev_sl_10, ev_tgt_10, ev_alt_10, micro_batch_size=20)
    g_eps_10: dict[str, dict[str, torch.Tensor]] = {}
    t1 = time.time()
    for i, cid in enumerate(cids):
        with apply_mlp_weight_edit(model, communities[cid]["neurons"], alpha=EPS_GRAD):
            g_eps_10[cid] = compute_mlp_neuron_scale_gradients(
                model, ev_ids_10, ev_mask_10, ev_sl_10, ev_tgt_10, ev_alt_10, micro_batch_size=20
            )
        if (i + 1) % 50 == 0:
            print(f"  Arm 10 single gradient passes: {i + 1}/{len(cids)} ({time.time() - t1:.1f}s)")

    rng10 = np.random.default_rng(20261221)
    overlap_cands, cross_cands, bg_cands = [], [], []
    for a, b in combinations(cids, 2):
        key = (a, b) if a < b else (b, a)
        if key in excluded_pairs:
            continue
        c_ab = max(min(abs(single_cal_10[(a, 1.0, t)]), abs(single_cal_10[(b, 1.0, t)])) for t in eval_tasks_10)
        p_ab = max(abs(single_cal_10[(a, 1.0, t)] * single_cal_10[(b, 1.0, t)]) for t in eval_tasks_10)
        sh_d = len(set(communities[a]["neurons"]) & set(communities[b]["neurons"]))
        sh_f = len(set(communities[a]["full_neurons"]) & set(communities[b]["full_neurons"]))
        sh_l = len(set(communities[a]["layers"]) & set(communities[b]["layers"]))
        if sh_f > 0 or sh_l >= 1:
            overlap_cands.append((-(1000.0 * (c_ab >= 0.03) + 500.0 * (c_ab >= 0.02) + 100.0 * (sh_d > 0) + 10.0 * (sh_f > 0) + p_ab), a, b))
        elif sh_d == 0 and sh_f == 0 and sh_l == 0 and c_ab >= 0.02:
            cross_cands.append((-(1000.0 * (c_ab >= 0.03) + 500.0 * (c_ab >= 0.02) + p_ab), a, b))
        else:
            bg_cands.append((-p_ab, a, b))

    overlap_cands.sort(key=lambda x: (x[0], x[1], x[2]))
    cross_cands.sort(key=lambda x: (x[0], x[1], x[2]))
    # If fewer than 220 disjoint co-active pairs >=0.02, top up from remaining disjoint pairs sorted by p_ab
    if len(cross_cands) < 220:
        disjoint_extra = []
        used_cross = {(a, b) for _, a, b in cross_cands}
        for _, a, b in bg_cands:
            if (a, b) in used_cross:
                continue
            la, lb = set(communities[a]["layers"]), set(communities[b]["layers"])
            sh_f = len(set(communities[a]["full_neurons"]) & set(communities[b]["full_neurons"]))
            if sh_f == 0 and not (la & lb):
                p_ab = max(abs(single_cal_10[(a, 1.0, t)] * single_cal_10[(b, 1.0, t)]) for t in eval_tasks_10)
                disjoint_extra.append((-p_ab, a, b))
        disjoint_extra.sort(key=lambda x: (x[0], x[1], x[2]))
        cross_cands.extend(disjoint_extra[: max(0, 220 - len(cross_cands))])

    bg_cands = [bg_cands[i] for i in rng10.permutation(len(bg_cands))]

    pairs10: list[dict[str, Any]] = []
    seen10: set[tuple[str, str]] = set()
    for pool, stratum, target_n in (
        (overlap_cands, "coactive_overlap_or_same_band", 220),
        (cross_cands, "coactive_cross_layer_disjoint", 220),
        (bg_cands, "random_background", 120),
    ):
        chosen: list[tuple[str, str]] = []
        for _, a, b in pool:
            key = (a, b) if a < b else (b, a)
            if key in seen10 or key in excluded_pairs:
                continue
            seen10.add(key)
            chosen.append((a, b))
            if len(chosen) >= target_n:
                break
        assert len(chosen) == target_n, f"Arm 10 stratum {stratum} got {len(chosen)} < {target_n}"
        splits = ["train"] * (target_n // 2) + ["test"] * (target_n - target_n // 2)
        rng10.shuffle(splits)
        for (a, b), sp in zip(chosen, splits):
            pairs10.append(
                {
                    "pair_id": f"f{stratum[:5]}_{len(pairs10):03d}",
                    "regime": stratum,
                    "split": sp,
                    "a": a,
                    "b": b,
                }
            )

    assert len(pairs10) == 560, f"Expected 560 fresh pairs, got {len(pairs10)}"
    assert seen10.isdisjoint(excluded_pairs), "Pair overlap detected with Arms 1, 2, or 7!"

    def struct10(a: str, b: str, alpha: float, da: float, db: float) -> np.ndarray:
        na, nb = set(communities[a]["neurons"]), set(communities[b]["neurons"])
        naf, nbf = set(communities[a]["full_neurons"]), set(communities[b]["full_neurons"])
        la, lb = set(communities[a]["layers"]), set(communities[b]["layers"])
        sh_d, sh_f = len(na & nb), len(naf & nbf)
        gap = max(0, min(lb) - max(la)) + max(0, min(la) - max(lb))
        e2l = float((max(la) <= 14 and min(lb) >= 18) or (max(lb) <= 14 and min(la) >= 18))
        w_cos = float(torch.dot(comm_dirs[a]["total_unit"], comm_dirs[b]["total_unit"]).item())
        return np.array(
            [
                float(sh_d > 0),
                float(sh_d),
                float(sh_d) / max(1, len(na | nb)),
                float(sh_f),
                float(sh_f) / max(1, len(naf | nbf)),
                float(len(la & lb)),
                float(gap),
                e2l,
                float(communities[a]["class"] == communities[b]["class"]),
                w_cos,
                abs(w_cos),
                alpha * float(sh_d > 0) * (abs(da) + abs(db)),
            ],
            dtype=np.float64,
        )

    train10: list[dict[str, Any]] = []
    test10_meta: list[dict[str, Any]] = []
    t2 = time.time()
    for idx_p, p in enumerate(pairs10):
        a, b, split = p["a"], p["b"], p["split"]
        union_n = sorted(set(communities[a]["neurons"]) | set(communities[b]["neurons"]))
        for alpha in ALPHAS_10:
            with apply_mlp_weight_edit(model, union_n, alpha=alpha):
                mc = eval_arm10("cal4")
                # STRICT PRE-REVEAL RULE: NEVER evaluate held-out test pairs on eval20 before sealing & git push!
                me = eval_arm10("eval20") if split == "train" else None
            for tname in eval_tasks_10:
                i_cal4 = (mc[tname] - clean_cal_10[tname]) - (single_cal_10[(a, alpha, tname)] + single_cal_10[(b, alpha, tname)])
                da_ev, db_ev = single_ev_10[(a, alpha, tname)], single_ev_10[(b, alpha, tname)]
                ov_s, h_c = compute_mlp_taylor_cross_terms(
                    g0_10, g_eps_10[a], g_eps_10[b], communities[a]["neurons"], communities[b]["neurons"], tname, eps=EPS_GRAD
                )
                t_ov, t_h = alpha * ov_s, (alpha**2) * h_c
                entry = {
                    "pair_id": p["pair_id"],
                    "regime": p["regime"],
                    "a": a,
                    "b": b,
                    "task": tname,
                    "alpha": alpha,
                    "da": da_ev,
                    "db": db_ev,
                    "x_struct": struct10(a, b, alpha, da_ev, db_ev),
                    "x_grad": np.array([t_ov, t_h, abs(t_ov) + abs(t_h)], dtype=np.float64),
                    "x_cal4": np.array([i_cal4, alpha * i_cal4], dtype=np.float64),
                }
                if split == "train":
                    assert me is not None
                    entry["dab"] = me[tname] - clean_ev_10[tname]
                    train10.append(entry)
                else:
                    test10_meta.append(entry)
        if (idx_p + 1) % 140 == 0:
            print(f"  Arm 10 pre-seal pairs: {idx_p + 1}/{len(pairs10)} ({time.time() - t2:.1f}s)")

    arm10_units_te = sorted({r["a"] for r in test10_meta} | {r["b"] for r in test10_meta})
    arm10_seal_path = _fit_and_freeze_predictors(
        "llama_fresh_prereg_tail",
        list(eval_tasks_10.keys()),
        train10,
        test10_meta,
        metadata={
            "code_git_commit": code_git_commit,
            "arm": "arm10_fresh_prereg_tail",
            "n_communities_pooled": len(communities),
            "n_total_pairs": len(pairs10),
            "n_test_pairs": len({r["pair_id"] for r in test10_meta}),
            "n_distinct_test_edits": len(arm10_units_te),
            "n_train_rows": len(train10),
            "n_test_rows": len(test10_meta),
            "n_excluded_prior_pairs": len(excluded_pairs),
            "n_prompt_overlap_with_arms_7_9": 0,
        },
        l2_reg=10.0,
        rng=rng10,
    )
    print(f"  Sealed Arm 10 -> {arm10_seal_path} ({len(test10_meta)} test rows, {len(arm10_units_te)} distinct edits)")
    del g0_10, g_eps_10, comm_dirs

    # =========================================================================
    # ARMS 11 & 12 (Fresh 8R & 9R): 16 Fresh LoRA Adapters & 16 Fresh Steering Vectors
    # =========================================================================
    fit_tasks_re, cal_tasks_re, eval_tasks_re = build_fresh_3way_splits(tok)
    cal_ids_re, cal_mask_re, cal_sl_re, cal_tgt_re, cal_alt_re, cal_row_re = s10._pack_eval_tensors(cal_tasks_re, pad_id, device)
    ev_ids_re, ev_mask_re, ev_sl_re, ev_tgt_re, ev_alt_re, ev_row_re = s10._pack_eval_tensors(eval_tasks_re, pad_id, device)

    @torch.no_grad()
    def eval_re(split: str) -> dict[str, float]:
        if split == "cal4":
            la = model(input_ids=cal_ids_re, attention_mask=cal_mask_re, use_cache=False).logits[:, -1, :].float()
            margins = la[cal_row_re, cal_tgt_re] - la[cal_row_re, cal_alt_re]
            return {t: float(margins[sl].mean().item()) for t, sl in cal_sl_re.items()}
        l1 = model(input_ids=ev_ids_re[:60], attention_mask=ev_mask_re[:60], use_cache=False).logits[:, -1, :].float()
        l2 = model(input_ids=ev_ids_re[60:], attention_mask=ev_mask_re[60:], use_cache=False).logits[:, -1, :].float()
        logits_all = torch.cat([l1, l2], dim=0)
        margins = logits_all[ev_row_re, ev_tgt_re] - logits_all[ev_row_re, ev_alt_re]
        return {t: float(margins[sl].mean().item()) for t, sl in ev_sl_re.items()}

    clean_cal_re = eval_re("cal4")
    clean_ev_re = eval_re("eval20")

    def prepare_re_arm_stage1(
        arm_name: str,
        forecast_id: str,
        unit_ids: list[str],
        unit_objs: dict[str, Any],
        unit_task_map: dict[str, str],
        struct_fn,
        apply_ctx_fn,
        dir_deriv_fn,
        seed: int,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], Path]:
        ALPHAS = (0.5, 1.0)
        EPS = 0.10
        rng = np.random.default_rng(seed)

        single_cal: dict[tuple[str, float, str], float] = {}
        single_ev: dict[tuple[str, float, str], float] = {}
        for uid in unit_ids:
            for alpha in ALPHAS:
                with apply_ctx_fn([(unit_objs[uid], alpha)]):
                    mc = eval_re("cal4")
                    me = eval_re("eval20")
                for tname in eval_tasks_re:
                    single_cal[(uid, alpha, tname)] = mc[tname] - clean_cal_re[tname]
                    single_ev[(uid, alpha, tname)] = me[tname] - clean_ev_re[tname]

        single_stats = []
        for uid in unit_ids:
            ut = unit_task_map[uid]
            if ut in eval_tasks_re:
                on_v = abs(single_ev[(uid, 1.0, ut)])
                off_v = float(np.mean([abs(single_ev[(uid, 1.0, t)]) for t in eval_tasks_re if t != ut]))
            else:
                on_v = 0.0
                off_v = float(np.mean([abs(single_ev[(uid, 1.0, t)]) for t in eval_tasks_re]))
            single_stats.append({"id": uid, "target_task": ut, "on_target_abs": on_v, "mean_off_target_abs": off_v})

        d0 = dir_deriv_fn()
        d_pert: dict[str, dict[tuple[str, str], float]] = {}
        for uid in unit_ids:
            with apply_ctx_fn([(unit_objs[uid], EPS)]):
                d_pert[uid] = dir_deriv_fn()

        raw_pairs = list(combinations(unit_ids, 2))
        splits = ["train"] * (len(raw_pairs) // 2) + ["test"] * (len(raw_pairs) - len(raw_pairs) // 2)
        rng.shuffle(splits)
        pairs = [
            {"pair_id": f"{arm_name}_p{p_idx:03d}", "split": sp, "a": ua, "b": ub}
            for p_idx, ((ua, ub), sp) in enumerate(zip(raw_pairs, splits))
        ]

        tr_rows, te_meta = [], []
        for p in pairs:
            ua, ub, split = p["a"], p["b"], p["split"]
            x_geom = np.array(struct_fn(unit_objs[ua], unit_objs[ub]), dtype=np.float64)
            for alpha in ALPHAS:
                with apply_ctx_fn([(unit_objs[ua], alpha), (unit_objs[ub], alpha)]):
                    mc = eval_re("cal4")
                    # STRICT PRE-REVEAL RULE: NEVER evaluate held-out test pairs on eval20 before sealing & git push!
                    me = eval_re("eval20") if split == "train" else None
                for tname in eval_tasks_re:
                    i_cal4 = (mc[tname] - clean_cal_re[tname]) - (single_cal[(ua, alpha, tname)] + single_cal[(ub, alpha, tname)])
                    da_ev, db_ev = single_ev[(ua, alpha, tname)], single_ev[(ub, alpha, tname)]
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
                        item["dab"] = me[tname] - clean_ev_re[tname]
                        tr_rows.append(item)
                    else:
                        te_meta.append(item)

        n_dist = len({r["a"] for r in te_meta} | {r["b"] for r in te_meta})
        seal_p = _fit_and_freeze_predictors(
            forecast_id,
            list(eval_tasks_re.keys()),
            tr_rows,
            te_meta,
            metadata={
                "code_git_commit": code_git_commit,
                "arm": arm_name,
                "n_units": len(unit_ids),
                "n_total_pairs": len(pairs),
                "n_test_pairs": len({r["pair_id"] for r in te_meta}),
                "n_distinct_test_edits": n_dist,
                "n_train_rows": len(tr_rows),
                "n_test_rows": len(te_meta),
                "n_prompt_overlap_with_arms_7_9": 0,
            },
            l2_reg=8.0,
            rng=rng,
        )
        return single_stats, tr_rows, te_meta, seal_p

    # Arm 11: 16 Fresh Rank-4 LoRA Adapters on fresh layer bands & seeds
    print("\n=== Stage 1 — Arm 11 (Fresh 8R): Training 16 Fresh Rank-4 LoRA Adapters ===")
    lora_specs = [
        ("flora_pic_b1_neg", "picture_agreement", [4, 5, 6, 7, 8, 9], -1.0),
        ("flora_pic_b4_neg", "picture_agreement", [20, 21, 22, 23, 24, 25], -1.0),
        ("flora_verb_b1_neg", "verb_agreement", [4, 5, 6, 7, 8, 9], -1.0),
        ("flora_verb_b4_neg", "verb_agreement", [20, 21, 22, 23, 24, 25], -1.0),
        ("flora_an_b1_neg", "an_agreement", [4, 5, 6, 7, 8, 9], -1.0),
        ("flora_an_b4_neg", "an_agreement", [20, 21, 22, 23, 24, 25], -1.0),
        ("flora_copy_b1_neg", "copying", [4, 5, 6, 7, 8, 9], -1.0),
        ("flora_copy_b4_neg", "copying", [20, 21, 22, 23, 24, 25], -1.0),
        ("flora_role_b1_neg", "role_2x_role_question", [4, 5, 6, 7, 8, 9], -1.0),
        ("flora_role_b4_neg", "role_2x_role_question", [20, 21, 22, 23, 24, 25], -1.0),
        ("flora_pic_b2_pos", "picture_agreement", [10, 11, 12, 13, 14, 15], 1.0),
        ("flora_pic_b3_pos", "picture_agreement", [14, 15, 16, 17, 18, 19], 1.0),
        ("flora_verb_b2_neg", "verb_agreement", [10, 11, 12, 13, 14, 15], -1.0),
        ("flora_verb_b3_pos", "verb_agreement", [14, 15, 16, 17, 18, 19], 1.0),
        ("flora_copy_b2_pos", "copying", [10, 11, 12, 13, 14, 15], 1.0),
        ("flora_role_b3_pos", "role_2x_role_question", [14, 15, 16, 17, 18, 19], 1.0),
    ]
    adapters = {}
    for idx_s, (aid, tname, layers_idx, pol) in enumerate(lora_specs):
        plist = fit_tasks_re[tname]
        f_ids, f_mask = s10.left_pad_batch([p.input_ids for p in plist], pad_id, max_len=56)
        f_tgt = torch.tensor([p.target_id for p in plist], dtype=torch.long)
        f_alt = torch.tensor([p.alt_id for p in plist], dtype=torch.long)
        adapters[aid] = fit_llama_lora_adapter(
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
            seed=3100 + idx_s,
        )
    lora_ids = [s[0] for s in lora_specs]
    arm11_stats, arm11_train, arm11_test_meta, arm11_seal_path = prepare_re_arm_stage1(
        "fresh_lora_r4",
        "llama_fresh_prereg_lora",
        lora_ids,
        adapters,
        {s[0]: s[1] for s in lora_specs},
        lora_pair_structural_features,
        lambda pairs_sc: apply_lora_adapters(model, pairs_sc),
        lambda: compute_lora_directional_derivatives(
            model, [adapters[uid] for uid in lora_ids], ev_ids_re, ev_mask_re, ev_sl_re, ev_tgt_re, ev_alt_re, micro_batch_size=20
        ),
        seed=20261222,
    )
    print(f"  Sealed Arm 11 -> {arm11_seal_path} ({len(arm11_test_meta)} test rows)")

    # Arm 12: 12 Fresh Contrastive Steering Vectors (L10, L14, L18) + 4 Fresh Random Vectors
    print("\n=== Stage 1 — Arm 12 (Fresh 9R): 12 Fresh Contrastive + 4 Random Vectors ===")
    vectors = {}
    layer_norms: dict[int, list[float]] = {10: [], 14: [], 18: []}
    for tname in ("picture_agreement", "verb_agreement", "an_agreement", "copying", "role_2x_role_question"):
        plist = fit_tasks_re[tname]
        by_p: dict[str, list[PromptItem]] = defaultdict(list)
        for p in plist:
            by_p[p.pair_id].append(p)
        pos_items = [v[0] for v in by_p.values() if len(v) >= 2]
        neg_items = [v[1] for v in by_p.values() if len(v) >= 2]
        pos_ids, pos_mask = s10.left_pad_batch([p.input_ids for p in pos_items], pad_id, max_len=56)
        neg_ids, neg_mask = s10.left_pad_batch([p.input_ids for p in neg_items], pad_id, max_len=56)
        layers_for_task = (10, 14, 18) if tname in ("picture_agreement", "verb_agreement") else (10, 18)
        for l_idx in layers_for_task:
            vid = f"fsteer_{tname[:4]}_L{l_idx}"
            sv = extract_contrastive_steering_vector(
                model, vid, tname, l_idx, pos_ids, pos_mask, neg_ids, neg_mask, norm_fraction_of_resid=0.18
            )
            vectors[vid] = sv
            layer_norms[l_idx].append(float(sv.vector.norm().item()))

    for r_idx, l_idx in enumerate((10, 10, 18, 18)):
        vid = f"frand_L{l_idx}_{r_idx}"
        vectors[vid] = make_random_steering_vector(
            vid, l_idx, d_model, target_norm=float(np.mean(layer_norms[l_idx])), seed=9500 + r_idx
        )

    steer_ids = list(vectors.keys())
    assert len(steer_ids) == 16
    arm12_stats, arm12_train, arm12_test_meta, arm12_seal_path = prepare_re_arm_stage1(
        "fresh_steer",
        "llama_fresh_prereg_steering",
        steer_ids,
        vectors,
        {k: vectors[k].task for k in steer_ids},
        steering_pair_structural_features,
        lambda pairs_sc: apply_steering_vectors(model, pairs_sc),
        lambda: compute_steering_directional_derivatives(
            model, [vectors[uid] for uid in steer_ids], ev_ids_re, ev_mask_re, ev_sl_re, ev_tgt_re, ev_alt_re, micro_batch_size=20
        ),
        seed=20261223,
    )
    cont_stats = [r for r in arm12_stats if r["target_task"] != "random_control"]
    rand_stats = [r for r in arm12_stats if r["target_task"] == "random_control"]
    arm12_chk = {
        "contrastive_mean_on_target_abs": float(np.mean([r["on_target_abs"] for r in cont_stats])),
        "contrastive_mean_off_target_abs": float(np.mean([r["mean_off_target_abs"] for r in cont_stats])),
        "random_norm_matched_mean_off_target_abs": float(np.mean([r["mean_off_target_abs"] for r in rand_stats])),
    }
    print(f"  Sealed Arm 12 -> {arm12_seal_path} ({len(arm12_test_meta)} test rows)")

    # Save frozen Stage-1 bundle outside git, record SHA-256 publicly
    cache_dir = DATA_DIR / "stage1_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = cache_dir / "fresh_arms_10_to_12_stage1_bundle.pt"

    def _slim(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{k: v for k, v in r.items() if k not in ("x_struct", "x_grad", "x_cal4")} for r in rows]

    bundle = {
        "code_git_commit": code_git_commit,
        "prompt_overlap_check": overlap_chk,
        "arm10": {
            "n_communities_pooled": len(communities),
            "n_pairs_total": len(pairs10),
            "n_excluded_prior_pairs": len(excluded_pairs),
            "community_neurons": {cid: communities[cid]["neurons"] for cid in communities},
            "clean_ev": clean_ev_10,
            "train_rows": _slim(train10),
            "test_meta": _slim(test10_meta),
        },
        "arm11": {
            "n_units": len(lora_ids),
            "n_pairs_total": len(list(combinations(lora_ids, 2))),
            "adapters": adapters,
            "clean_ev": clean_ev_re,
            "single_stats": arm11_stats,
            "train_rows": _slim(arm11_train),
            "test_meta": _slim(arm11_test_meta),
        },
        "arm12": {
            "n_units": len(steer_ids),
            "n_pairs_total": len(list(combinations(steer_ids, 2))),
            "vectors": vectors,
            "clean_ev": clean_ev_re,
            "single_stats": arm12_stats,
            "arxiv_2609_06951_check": arm12_chk,
            "train_rows": _slim(arm12_train),
            "test_meta": _slim(arm12_test_meta),
        },
    }
    torch.save(bundle, bundle_path)
    bundle_sha256 = _sha256_file(bundle_path)

    fresh_seal_files = [
        FORECASTS_DIR / "llama_fresh_prereg_tail_sealed.json",
        FORECASTS_DIR / "llama_fresh_prereg_lora_sealed.json",
        FORECASTS_DIR / "llama_fresh_prereg_steering_sealed.json",
    ]
    manifest_files: dict[str, Any] = {}
    for p in fresh_seal_files:
        wrapper = json.loads(p.read_text(encoding="utf-8"))
        verify_sealed_forecasts(p)
        recs = wrapper["payload"]["records"]
        manifest_files[p.name] = {
            "file_sha256": _sha256_file(p),
            "payload_sha256": wrapper["sha256"],
            "sealed_at_utc": wrapper["payload"]["sealed_at_utc"],
            "n_test_rows": len(recs),
            "n_test_pairs": len({str(r["pair_id"]) for r in recs}),
            "metadata": wrapper["payload"].get("metadata", {}),
        }

    manifest = {
        "preregistered_at_utc": datetime.now(timezone.utc).isoformat(),
        "code_git_commit": code_git_commit,
        "prompt_overlap_check": overlap_chk,
        "n_excluded_prior_goodfire_pairs": len(excluded_pairs),
        "stage1_bundle_path": str(bundle_path.relative_to(ROOT_DIR)),
        "stage1_bundle_sha256": bundle_sha256,
        "sealed_forecasts": manifest_files,
    }
    manifest_path = FORECASTS_DIR / "PREREGISTERED_FRESH_HASHES.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nStage 1 complete. Manifest written -> {manifest_path}")
    print("STOP: Commit and git push origin main BEFORE running scripts/14_reveal_fresh_prereg_arms.py!")

    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
