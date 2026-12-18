"""Step 9: Collision-enriched Llama-3.1-8B 100+ tail study, 3 new baselines, and legacy shrinkage audits."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from itertools import combinations
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from mapping_ai.catalog.goodfire import (
    ANCHOR_COMMUNITY_IDS,
    extract_neuron_sets,
    fetch_community_detail,
    fetch_goodfire_index,
    select_phase1_panel,
    span_filtered_neurons,
)
from mapping_ai.forecasting.tournament import (
    ConformalAdditiveIntervals,
    ConformalHeteroscedasticRidgeModel,
    build_marginal_features,
    freeze_forecasts,
    score_forecasts,
)
from mapping_ai.interventions.llama_mlp import _get_llama_layers, apply_mlp_weight_edit
from mapping_ai.interventions.llama_real_edits import (
    compute_mlp_neuron_scale_gradients,
    compute_mlp_taylor_cross_terms,
)
from mapping_ai.paths import (
    FORECASTS_DIR,
    GOODFIRE_CACHE_DIR,
    GPT2_RESULTS_DIR,
    LLAMA_RESULTS_DIR,
    RESULTS_DIR,
    ensure_dirs,
)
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


def _split_disjoint_cal4_eval20(
    prompts: list[PromptItem],
    n_cal: int = 4,
    n_eval: int = 20,
) -> tuple[list[PromptItem], list[PromptItem]]:
    """Take disjoint balanced reversal-pair slices without prompt or pair overlap."""
    by_pair: dict[str, list[PromptItem]] = defaultdict(list)
    pair_order: list[str] = []
    for p in prompts:
        if p.pair_id not in by_pair:
            pair_order.append(p.pair_id)
        by_pair[p.pair_id].append(p)

    # Prefer challenge split pairs when present, fall back to all balanced pairs
    chal_pairs = [pid for pid in pair_order if any(x.split == "challenge" for x in by_pair[pid])]
    ordered_pairs = chal_pairs if sum(len(by_pair[pid]) for pid in chal_pairs) >= (n_cal + n_eval) else pair_order

    cal: list[PromptItem] = []
    ev: list[PromptItem] = []
    used_pairs: set[str] = set()
    for pid in ordered_pairs:
        items = by_pair[pid]
        if len(cal) + len(items) <= n_cal:
            cal.extend(items)
            used_pairs.add(pid)
        elif len(ev) + len(items) <= n_eval and pid not in used_pairs:
            ev.extend(items)
            used_pairs.add(pid)
        if len(cal) >= n_cal and len(ev) >= n_eval:
            break

    if len(cal) < n_cal or len(ev) < n_eval:
        # Fallback item-level slicing if items don't align cleanly in pair_ids
        cal = prompts[:n_cal]
        ev = prompts[n_cal : n_cal + n_eval]

    cal_ids = {p.prompt_id for p in cal}
    ev_ids = {p.prompt_id for p in ev}
    assert cal_ids.isdisjoint(ev_ids), "cal_4 and eval_20 prompt_ids must be strictly disjoint"
    assert len(cal) == n_cal and len(ev) == n_eval, f"Expected ({n_cal}, {n_eval}), got ({len(cal)}, {len(ev)})"
    return cal, ev


def build_disjoint_6task_splits(tok) -> tuple[dict[str, list[PromptItem]], dict[str, list[PromptItem]]]:
    pic_reg = [p for p in build_picture_agreement_prompts(tok)["prompts"] if p.metadata["regime"] == "regular"]
    verb = build_verb_agreement_prompts(tok)
    an = build_an_agreement_prompts(tok)
    copy = build_copying_prompts(tok, max_pairs=24)
    role2x = build_ioi_and_role_2x2_prompts(tok, max_pairs=24)["cells"]["2x_role_question"]
    mult = build_arithmetic_prompts(tok)["multiplication"]

    raw_tasks = {
        "picture_agreement": pic_reg,
        "verb_agreement": verb,
        "an_agreement": an,
        "copying": copy,
        "role_2x_role_question": role2x,
        "multiplication": mult,
    }
    cal_tasks: dict[str, list[PromptItem]] = {}
    eval_tasks: dict[str, list[PromptItem]] = {}
    for tname, plist in raw_tasks.items():
        cal_t, eval_t = _split_disjoint_cal4_eval20(plist, n_cal=4, n_eval=20)
        cal_tasks[tname] = cal_t
        eval_tasks[tname] = eval_t
    return cal_tasks, eval_tasks


def select_pooled_220_communities(index_data: dict[str, Any], target_total: int = 220) -> dict[str, dict[str, Any]]:
    panel = select_phase1_panel(index_data)
    base_ids = list(dict.fromkeys([str(e["id"]) for e in panel] + list(ANCHOR_COMMUNITY_IDS)))

    kws = (
        "plural", "singular", "agreement", "'is'", "'are'", "'was'", "'were'",
        "'has'", "'have'", "'an'", "'a'", "there", "verb", "subject",
        "pronoun", "copy", "multiply", "number", "digit", "'a' / 'b'",
    )
    remaining = [c for c in index_data["communities"] if str(c["id"]) not in set(base_ids)]

    def sort_key(c: dict[str, Any]) -> tuple[int, float, str]:
        nm = str(c.get("name", "")).lower()
        hit = 1 if any(k in nm for k in kws) else 0
        score = float(c.get("nec_med") or 0.0) * float(np.sqrt(max(1, int(c.get("n_neurons") or 1))))
        return (-hit, -score, str(c["id"]))

    remaining.sort(key=sort_key)
    pool_ids = base_ids + [str(c["id"]) for c in remaining[: max(0, target_total - len(base_ids))]]

    communities: dict[str, dict[str, Any]] = {}
    for cid in pool_ids:
        try:
            detail = fetch_community_detail(cid, GOODFIRE_CACHE_DIR)
        except Exception as exc:
            print(f"  Warning: skipping community {cid} due to fetch error: {exc}")
            continue
        sets = extract_neuron_sets(detail)
        neurons = span_filtered_neurons(detail, 0, 6) if cid == "205874" else sets["displayed_neurons"]
        if not neurons:
            continue
        communities[cid] = {
            "id": cid,
            "name": detail["name"],
            "class": detail["class"],
            "neurons": neurons,
            "full_neurons": sets["full_neurons"],
            "layers": sorted({l for l, _ in neurons}),
        }
    return communities


@torch.no_grad()
def compute_community_weight_dirs(model, communities: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Precompute mean down_proj column directions per community on CPU float32 for cosine overlap features."""
    layers = _get_llama_layers(model)
    w_cpu = [layers[l].mlp.down_proj.weight.detach().float().cpu() for l in range(len(layers))]
    dirs: dict[str, dict[str, Any]] = {}
    for cid, cinfo in communities.items():
        by_l: dict[int, list[int]] = defaultdict(list)
        for l, idx in cinfo["neurons"]:
            by_l[l].append(idx)
        tot = torch.zeros(w_cpu[0].shape[0], dtype=torch.float32)
        per_l: dict[int, torch.Tensor] = {}
        for l, idxs in by_l.items():
            v = w_cpu[l][:, idxs].sum(dim=1)
            tot += v
            nrm = float(v.norm().item())
            per_l[l] = v / max(nrm, 1e-8)
        tot_nrm = float(tot.norm().item())
        dirs[cid] = {
            "total_unit": tot / max(tot_nrm, 1e-8),
            "per_layer_unit": per_l,
        }
    return dirs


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


def run_legacy_shrinkage_audits(rng: np.random.Generator) -> dict[str, Any]:
    """Audit existing sealed arms for exact tail metrics + post-hoc shrunken_sum baseline."""
    audit: dict[str, Any] = {}

    # 1. GPT-2 24-pair
    g2_path = GPT2_RESULTS_DIR / "gpt2_aspd_study.json"
    g2_seal = FORECASTS_DIR / "gpt2_aspd_24pair_test_sealed.json"
    if g2_path.exists() and g2_seal.exists():
        g2 = json.loads(g2_path.read_text())["exp_2c_24pair_tournament"]
        rows = g2["pair_rows"]
        tr = [r for r in rows if r["split"] == "train"]
        te = [r for r in rows if r["split"] == "test"]
        obs = {(str(r["pair_id"]), str(r["task"]), float(r["alpha"])): {"delta_a": r["delta_a"], "delta_b": r["delta_b"], "delta_ab": r["delta_ab"]} for r in te}
        rescored = score_forecasts(g2_seal, obs, ["zero_change", "additive", "aspd_structural", "shuffled_control"], nonadd_tau=0.05)
        audit["gpt2_aspd_24pair"] = {"rescored": rescored, "posthoc_shrunken": _posthoc_shrunken_eval(tr, te, "task")}

    # 2. Llama 36-pair pilot
    l36_path = LLAMA_RESULTS_DIR / "llama_goodfire_study.json"
    l36_seal = FORECASTS_DIR / "llama_goodfire_36pair_test_sealed.json"
    if l36_path.exists() and l36_seal.exists():
        l36 = json.loads(l36_path.read_text())["exp_3c_36pair_tournament"]
        rows = l36["pair_rows"]
        tr = [r for r in rows if r["split"] == "train"]
        te = [r for r in rows if r["split"] == "test"]
        obs = {(str(r["pair_id"]), str(r["task"]), float(r["alpha"])): {"delta_a": r["delta_a"], "delta_b": r["delta_b"], "delta_ab": r["delta_ab"]} for r in te}
        rescored = score_forecasts(l36_seal, obs, ["zero_change", "additive", "map_structural", "shuffled_control"], nonadd_tau=0.05)
        audit["llama_goodfire_36pair"] = {"rescored": rescored, "posthoc_shrunken": _posthoc_shrunken_eval(tr, te, "task")}

    # 3. Llama 320-pair
    l320_path = LLAMA_RESULTS_DIR / "llama_full100_320pairs.json"
    l320_seal = FORECASTS_DIR / "llama_full100_320pair_test_sealed.json"
    if l320_path.exists() and l320_seal.exists():
        l320 = json.loads(l320_path.read_text())["part_2b_320pair_tournament"]
        rows = l320["pair_rows"]
        tr = [r for r in rows if r["split"] == "train"]
        te = [r for r in rows if r["split"] == "test"]
        obs = {(str(r["pair_id"]), str(r["task"]), float(r["alpha"])): {"delta_a": r["delta_a"], "delta_b": r["delta_b"], "delta_ab": r["delta_ab"]} for r in te}
        rescored = score_forecasts(l320_seal, obs, ["zero_change", "additive", "map_structural", "shuffled_control"], nonadd_tau=0.05)
        audit["llama_full100_320pair"] = {"rescored": rescored, "posthoc_shrunken": _posthoc_shrunken_eval(tr, te, "task")}

    # 4. Qwen3 90-pair across 3 paradigms
    q_path = RESULTS_DIR / "qwen3_comparison" / "qwen3_native_vs_aspd.json"
    q_seal = FORECASTS_DIR / "qwen3_native_vs_aspd_sealed.json"
    if q_path.exists() and q_seal.exists():
        q = json.loads(q_path.read_text())
        q_rows = q["exp_q3_pair_rows"]
        by_rep: dict[str, Any] = {}
        for rep in ("aspd_oproj", "native_oproj", "native_mlp"):
            sub = [r for r in q_rows if r["rep"] == rep]
            tr = [r for r in sub if r["split"] == "train"]
            te = [r for r in sub if r["split"] == "test"]
            obs = {(str(r["pair_id"]), str(r["task"]), float(r["alpha"])): {"delta_a": r["delta_a"], "delta_b": r["delta_b"], "delta_ab": r["delta_ab"]} for r in te}
            rescored = score_forecasts(q_seal, obs, ["additive", "subspace_structural", "shuffled_control"], nonadd_tau=0.05)
            by_rep[rep] = {"rescored": rescored, "posthoc_shrunken": _posthoc_shrunken_eval(tr, te, "task", l2_reg=8.0)}
        audit["qwen3_by_rep"] = by_rep

    return audit


def _posthoc_shrunken_eval(
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    group_key: str,
    l2_reg: float = 10.0,
) -> dict[str, Any]:
    models: dict[str, ConformalHeteroscedasticRidgeModel] = {}
    for gval in sorted({r[group_key] for r in train_rows}):
        sub = [r for r in train_rows if r[group_key] == gval]
        da = np.array([r["delta_a"] for r in sub], dtype=np.float64)
        db = np.array([r["delta_b"] for r in sub], dtype=np.float64)
        al = np.array([r["alpha"] for r in sub], dtype=np.float64)
        dab = np.array([r["delta_ab"] for r in sub], dtype=np.float64)
        pids = [str(r["pair_id"]) for r in sub]
        x_m = build_marginal_features(da, db, al)
        models[gval] = ConformalHeteroscedasticRidgeModel.fit(x_m, da, db, dab, pair_ids=pids, l2_reg=l2_reg)

    err_add = []
    err_sh = []
    pids_te = []
    is_nonadd = []
    cov_all = []
    cov_tail = []
    for r in test_rows:
        gval = r[group_key]
        da = np.array([r["delta_a"]], dtype=np.float64)
        db = np.array([r["delta_b"]], dtype=np.float64)
        al = np.array([r["alpha"]], dtype=np.float64)
        p, lo, hi = models[gval].predict(build_marginal_features(da, db, al), da, db)
        y = float(r["delta_ab"])
        ya = float(r["delta_a"] + r["delta_b"])
        ea = abs(y - ya)
        es = abs(y - float(p[0]))
        err_add.append(ea)
        err_sh.append(es)
        pids_te.append(str(r["pair_id"]))
        flag = abs(y - ya) > 0.05
        is_nonadd.append(flag)
        in_pi = float(lo[0]) <= y <= float(hi[0])
        cov_all.append(in_pi)
        if flag:
            cov_tail.append(in_pi)

    err_add_arr = np.array(err_add)
    err_sh_arr = np.array(err_sh)
    na_mask = np.array(is_nonadd)
    m_add = float(np.mean(err_add_arr))
    m_sh = float(np.mean(err_sh_arr))
    red_pct = 100.0 * (m_add - m_sh) / max(m_add, 1e-8)

    # Pair-cluster bootstrap CI
    u_pids = sorted(set(pids_te))
    p2i = {p: np.array([i for i, x in enumerate(pids_te) if x == p], dtype=np.int64) for p in u_pids}
    rng = np.random.default_rng(20261217)
    diffs = []
    for _ in range(1000):
        idxs = np.concatenate([p2i[u_pids[s]] for s in rng.integers(0, len(u_pids), size=len(u_pids))])
        ma = float(np.mean(err_add_arr[idxs]))
        ms = float(np.mean(err_sh_arr[idxs]))
        diffs.append(100.0 * (ma - ms) / max(ma, 1e-8))

    return {
        "n_test_rows": len(test_rows),
        "additive_mae": m_add,
        "shrunken_sum_mae": m_sh,
        "shrunken_nonadd_mae": float(np.mean(err_sh_arr[na_mask])) if np.any(na_mask) else float("nan"),
        "mae_reduction_pct_vs_additive": red_pct,
        "mae_reduction_ci_low": float(np.quantile(diffs, 0.025)),
        "mae_reduction_ci_high": float(np.quantile(diffs, 0.975)),
        "pi95_coverage": float(np.mean(cov_all)),
        "tail_pi95_coverage": float(np.mean(cov_tail)) if cov_tail else float("nan"),
    }


def main() -> None:
    ensure_dirs()
    index_data = fetch_goodfire_index(GOODFIRE_CACHE_DIR)
    communities = select_pooled_220_communities(index_data, target_total=220)
    print(f"Pooled {len(communities)} Goodfire communities.")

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

    cal_tasks, eval_tasks = build_disjoint_6task_splits(tok)
    cal_ids, cal_mask, cal_slices, cal_tgt, cal_alt, cal_row = _pack_eval_tensors(cal_tasks, pad_id, device)
    ev_ids, ev_mask, ev_slices, ev_tgt, ev_alt, ev_row = _pack_eval_tensors(eval_tasks, pad_id, device)

    @torch.no_grad()
    def eval_split_means(split: str) -> dict[str, float]:
        if split == "cal4":
            la = model(input_ids=cal_ids, attention_mask=cal_mask, use_cache=False).logits[:, -1, :].float()
            margins = la[cal_row, cal_tgt] - la[cal_row, cal_alt]
            return {t: float(margins[sl].mean().item()) for t, sl in cal_slices.items()}
        # Pack eval20 (120 prompts) in 2 halves of 60 for low memory overhead
        l1 = model(input_ids=ev_ids[:60], attention_mask=ev_mask[:60], use_cache=False).logits[:, -1, :].float()
        l2 = model(input_ids=ev_ids[60:], attention_mask=ev_mask[60:], use_cache=False).logits[:, -1, :].float()
        logits_all = torch.cat([l1, l2], dim=0)
        margins = logits_all[ev_row, ev_tgt] - logits_all[ev_row, ev_alt]
        return {t: float(margins[sl].mean().item()) for t, sl in ev_slices.items()}

    clean_cal = eval_split_means("cal4")
    clean_ev = eval_split_means("eval20")

    print("\n=== Phase 1: Caching Weight Directions & O(N) Single-Community Scales (cal4 + eval20) ===")
    comm_dirs = compute_community_weight_dirs(model, communities)
    cids = sorted(communities.keys())
    ALPHAS = (0.5, 0.8, 1.0)
    single_cal: dict[tuple[str, float, str], float] = {}
    single_ev: dict[tuple[str, float, str], float] = {}

    t0 = time.time()
    for i, cid in enumerate(cids):
        neurons = communities[cid]["neurons"]
        for alpha in ALPHAS:
            with apply_mlp_weight_edit(model, neurons, alpha=alpha):
                mc = eval_split_means("cal4")
                me = eval_split_means("eval20")
            for tname in eval_tasks:
                single_cal[(cid, alpha, tname)] = mc[tname] - clean_cal[tname]
                single_ev[(cid, alpha, tname)] = me[tname] - clean_ev[tname]
        if (i + 1) % 40 == 0:
            print(f"  Single forward passes: {i + 1}/{len(cids)} ({time.time() - t0:.1f}s)")

    print("\n=== Phase 2: Caching O(N) Single-Community First/Second-Order Gradients (eps=0.10) ===")
    EPS_GRAD = 0.10
    g0 = compute_mlp_neuron_scale_gradients(model, ev_ids, ev_mask, ev_slices, ev_tgt, ev_alt, micro_batch_size=20)
    g_eps: dict[str, dict[str, torch.Tensor]] = {}
    t1 = time.time()
    for i, cid in enumerate(cids):
        with apply_mlp_weight_edit(model, communities[cid]["neurons"], alpha=EPS_GRAD):
            g_eps[cid] = compute_mlp_neuron_scale_gradients(
                model, ev_ids, ev_mask, ev_slices, ev_tgt, ev_alt, micro_batch_size=20
            )
        if (i + 1) % 40 == 0:
            print(f"  Gradient passes: {i + 1}/{len(cids)} ({time.time() - t1:.1f}s)")

    print("\n=== Phase 3: Pre-Reveal Collision-Enriched Stratified Pair Selection (cal4 only!) ===")
    rng = np.random.default_rng(20261218)

    overlap_cands = []
    cross_cands = []
    bg_cands = []
    for a, b in combinations(cids, 2):
        # Co-activity score uses ONLY cal4 single-community shifts (zero eval_20 joint leakage!)
        c_ab = max(min(abs(single_cal[(a, 1.0, t)]), abs(single_cal[(b, 1.0, t)])) for t in eval_tasks)
        p_ab = max(abs(single_cal[(a, 1.0, t)] * single_cal[(b, 1.0, t)]) for t in eval_tasks)
        sh_d = len(set(communities[a]["neurons"]) & set(communities[b]["neurons"]))
        sh_f = len(set(communities[a]["full_neurons"]) & set(communities[b]["full_neurons"]))
        sh_l = len(set(communities[a]["layers"]) & set(communities[b]["layers"]))
        if c_ab >= 0.03 and (sh_f > 0 or sh_l >= 1):
            overlap_cands.append((-(1000 * (sh_d > 0) + 100 * (sh_f > 0) + p_ab), a, b))
        elif c_ab >= 0.03 and sh_d == 0 and sh_f == 0 and sh_l == 0:
            cross_cands.append((-p_ab, a, b))
        else:
            bg_cands.append((-p_ab, a, b))

    overlap_cands.sort(key=lambda x: (x[0], x[1], x[2]))
    cross_cands.sort(key=lambda x: (x[0], x[1], x[2]))
    perm_bg = rng.permutation(len(bg_cands))
    bg_cands = [bg_cands[i] for i in perm_bg]

    print(f"  Candidate pools: coactive_overlap={len(overlap_cands)}, coactive_cross={len(cross_cands)}, background={len(bg_cands)}")

    pairs: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()

    def add_from_pool(pool: list[tuple[float, str, str]], stratum: str, target_n: int) -> None:
        added = 0
        for _, a, b in pool:
            key = (a, b) if a < b else (b, a)
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            split = "train" if added % 2 == 0 else "test"
            pairs.append({"pair_id": f"{stratum[:6]}_{len(pairs):03d}", "regime": stratum, "split": split, "a": a, "b": b})
            added += 1
            if added >= target_n:
                break

    add_from_pool(overlap_cands, "coactive_overlap_or_same_band", 220)
    add_from_pool(cross_cands, "coactive_cross_layer_disjoint", 220)
    add_from_pool(bg_cands, "random_background", 120)

    def struct_features(a: str, b: str, alpha: float, da: float, db: float) -> np.ndarray:
        na = set(communities[a]["neurons"])
        nb = set(communities[b]["neurons"])
        naf = set(communities[a]["full_neurons"])
        nbf = set(communities[b]["full_neurons"])
        la = set(communities[a]["layers"])
        lb = set(communities[b]["layers"])
        sh_d = len(na & nb)
        sh_f = len(naf & nbf)
        union_d = max(1, len(na | nb))
        union_f = max(1, len(naf | nbf))
        sh_l = len(la & lb)
        gap = max(0, min(lb) - max(la)) + max(0, min(la) - max(lb))
        early_to_late = float((max(la) <= 14 and min(lb) >= 18) or (max(lb) <= 14 and min(la) >= 18))
        same_cls = float(communities[a]["class"] == communities[b]["class"])
        w_cos = float(torch.dot(comm_dirs[a]["total_unit"], comm_dirs[b]["total_unit"]).item())
        return np.array(
            [
                float(sh_d > 0),
                float(sh_d),
                float(sh_d) / union_d,
                float(sh_f),
                float(sh_f) / union_f,
                float(sh_l),
                float(gap),
                early_to_late,
                same_cls,
                w_cos,
                abs(w_cos),
                alpha * float(sh_d > 0) * (abs(da) + abs(db)),
            ],
            dtype=np.float64,
        )

    def run_joint_pair_split(a: str, b: str, alpha: float, measure_eval: bool) -> tuple[dict[str, float], dict[str, float] | None]:
        union_neurons = sorted(set(communities[a]["neurons"]) | set(communities[b]["neurons"]))
        with apply_mlp_weight_edit(model, union_neurons, alpha=alpha):
            mc = eval_split_means("cal4")
            me = eval_split_means("eval20") if measure_eval else None
        return mc, me

    print("\n=== Phase 4: Measuring Train Pairs & Pre-Seal cal_4 Joint Probes ===")
    train_rows: list[dict[str, Any]] = []
    test_meta: list[dict[str, Any]] = []

    def process_pair_batch(pair_subset: list[dict[str, Any]]) -> None:
        t_p = time.time()
        for idx_p, p in enumerate(pair_subset):
            a, b, split = p["a"], p["b"], p["split"]
            for alpha in ALPHAS:
                mc, me = run_joint_pair_split(a, b, alpha, measure_eval=(split == "train"))
                for tname in eval_tasks:
                    da_cal = single_cal[(a, alpha, tname)]
                    db_cal = single_cal[(b, alpha, tname)]
                    i_cal4 = (mc[tname] - clean_cal[tname]) - (da_cal + db_cal)

                    da_ev = single_ev[(a, alpha, tname)]
                    db_ev = single_ev[(b, alpha, tname)]
                    ov_s, h_c = compute_mlp_taylor_cross_terms(
                        g0, g_eps[a], g_eps[b], communities[a]["neurons"], communities[b]["neurons"], tname, eps=EPS_GRAD
                    )
                    t_ov = alpha * ov_s
                    t_h = (alpha**2) * h_c
                    x_struct = struct_features(a, b, alpha, da_ev, db_ev)
                    x_grad = np.array([t_ov, t_h, abs(t_ov) + abs(t_h)], dtype=np.float64)
                    x_cal4 = np.array([i_cal4, alpha * i_cal4], dtype=np.float64)

                    base_entry = {
                        "pair_id": p["pair_id"],
                        "regime": p["regime"],
                        "a": a,
                        "b": b,
                        "task": tname,
                        "alpha": alpha,
                        "da": da_ev,
                        "db": db_ev,
                        "x_struct": x_struct,
                        "x_grad": x_grad,
                        "x_cal4": x_cal4,
                    }
                    if split == "train":
                        assert me is not None
                        base_entry["dab"] = me[tname] - clean_ev[tname]
                        train_rows.append(base_entry)
                    else:
                        test_meta.append(base_entry)
            if (idx_p + 1) % 100 == 0:
                print(f"  Pre-seal pair processing: {idx_p + 1}/{len(pair_subset)} ({time.time() - t_p:.1f}s)")

    process_pair_batch(pairs)

    n_train_nonadd = sum(1 for r in train_rows if abs(r["dab"] - (r["da"] + r["db"])) > 0.05)
    print(f"  Initial train non-additive (>0.05) count: {n_train_nonadd} across {len(train_rows)} rows.")

    if n_train_nonadd < 130:
        print("  Train tail < 130; expanding with additional top co-active pairs before revealing any test eval20...")
        extra_pool = [c for c in sorted(overlap_cands + cross_cands, key=lambda x: x[0]) if (min(x[1], x[2]), max(x[1], x[2])) not in seen_pairs]
        extra_pairs: list[dict[str, Any]] = []
        for idx_ex, (_, a, b) in enumerate(extra_pool[:160]):
            key = (a, b) if a < b else (b, a)
            seen_pairs.add(key)
            stratum = "coactive_overlap_or_same_band" if len(set(communities[a]["layers"]) & set(communities[b]["layers"])) > 0 or len(set(communities[a]["full_neurons"]) & set(communities[b]["full_neurons"])) > 0 else "coactive_cross_layer_disjoint"
            split = "train" if idx_ex % 2 == 0 else "test"
            p_rec = {"pair_id": f"extra_{len(pairs) + len(extra_pairs):03d}", "regime": stratum, "split": split, "a": a, "b": b}
            extra_pairs.append(p_rec)
        pairs.extend(extra_pairs)
        process_pair_batch(extra_pairs)
        n_train_nonadd = sum(1 for r in train_rows if abs(r["dab"] - (r["da"] + r["db"])) > 0.05)
        print(f"  Post-expansion train non-additive (>0.05) count: {n_train_nonadd}.")

    print("\n=== Phase 5: Fitting All 6 Predictors & Sealing SHA-256 Forecasts ===")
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
        shrk_mods[tname] = ConformalHeteroscedasticRidgeModel.fit(xm, da, db, dab, pair_ids=pids, l2_reg=10.0)
        shuf_mods[tname] = ConformalHeteroscedasticRidgeModel.fit(np.hstack([xm, xs[perm]]), da, db, dab, pair_ids=pids, l2_reg=10.0)
        map_mods[tname] = ConformalHeteroscedasticRidgeModel.fit(np.hstack([xm, xs]), da, db, dab, pair_ids=pids, l2_reg=10.0)
        grad_mods[tname] = ConformalHeteroscedasticRidgeModel.fit(np.hstack([xm, xg]), da, db, dab, pair_ids=pids, l2_reg=10.0)
        cal4_mods[tname] = ConformalHeteroscedasticRidgeModel.fit(np.hstack([xm, xc]), da, db, dab, pair_ids=pids, l2_reg=10.0)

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

        forecast_records.append(
            {
                "pair_id": item["pair_id"],
                "regime": item["regime"],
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
        "llama_collision_enriched_test",
        forecast_records,
        FORECASTS_DIR,
        metadata={"n_train_rows": len(train_rows), "n_test_rows": len(test_meta)},
    )
    print(f"  Sealed {len(forecast_records)} test forecasts -> {sealed_path}")

    print("\n=== Phase 6: Revealing eval_20 Joint Test Pairs & Scoring ===")
    observed: dict[tuple[str, str, float], dict[str, float]] = {}
    all_pair_rows: list[dict[str, Any]] = [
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
        }
        for r in train_rows
    ]

    test_by_pa: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for item in test_meta:
        test_by_pa[(item["pair_id"], item["alpha"])].append(item)

    t_rev = time.time()
    for idx_pa, ((pid, alpha), items) in enumerate(test_by_pa.items()):
        a, b = items[0]["a"], items[0]["b"]
        union_neurons = sorted(set(communities[a]["neurons"]) | set(communities[b]["neurons"]))
        with apply_mlp_weight_edit(model, union_neurons, alpha=alpha):
            me = eval_split_means("eval20")
        for item in items:
            tname = item["task"]
            dab = me[tname] - clean_ev[tname]
            da, db = item["da"], item["db"]
            observed[(pid, tname, alpha)] = {"delta_a": da, "delta_b": db, "delta_ab": dab}
            all_pair_rows.append(
                {
                    "pair_id": pid,
                    "regime": item["regime"],
                    "split": "test",
                    "a": a,
                    "b": b,
                    "task": tname,
                    "alpha": alpha,
                    "delta_a": da,
                    "delta_b": db,
                    "delta_ab": dab,
                    "nonadditivity": dab - (da + db),
                }
            )
        if (idx_pa + 1) % 150 == 0:
            print(f"  Revealed {idx_pa + 1}/{len(test_by_pa)} test (pair, alpha) edits ({time.time() - t_rev:.1f}s)")

    predictors = [
        "additive",
        "shrunken_sum",
        "shuffled_control",
        "map_structural",
        "second_order_grad",
        "few_prompt_pair_cal",
    ]
    scores_tau05 = score_forecasts(sealed_path, observed, predictors, nonadd_tau=0.05)
    scores_tau10 = score_forecasts(sealed_path, observed, predictors, nonadd_tau=0.10)

    by_stratum: dict[str, Any] = {}
    for stratum in sorted({item["regime"] for item in test_meta}):
        sub_obs = {
            (item["pair_id"], item["task"], item["alpha"]): observed[(item["pair_id"], item["task"], item["alpha"])]
            for item in test_meta
            if item["regime"] == stratum
        }
        by_stratum[stratum] = score_forecasts(sealed_path, sub_obs, predictors, nonadd_tau=0.05)

    print("  Test non-additive rows (>0.05):", scores_tau05["n_nonadditive_gt_tau"], "distinct pairs:", scores_tau05["n_unique_nonadd_pairs_gt_tau"])
    print("  Test non-additive rows (>0.10):", scores_tau10["n_nonadditive_gt_tau"], "distinct pairs:", scores_tau10["n_unique_nonadd_pairs_gt_tau"])
    for pname in predictors:
        m = scores_tau05["models"][pname]
        print(
            f"    {pname:20s} | mae={m['overall_mae']:.4f} | na_mae={m['nonadd_mae']:.4f} | "
            f"P@K=R@K={m['tail_precision_at_k']:.1%} | tailPI={m['tail_pi95_coverage']:.1%} | "
            f"vs_add={m['mae_reduction_pct_vs_additive']:+.1f}% | vs_shrk={m['mae_reduction_pct_vs_shrunken']:+.1f}%"
        )

    del model
    torch.cuda.empty_cache()

    print("\n=== Phase 7: Legacy Arm Audits & Qwen3 Shrunken-Sum Decomposition ===")
    legacy_audits = run_legacy_shrinkage_audits(rng)

    out_path = LLAMA_RESULTS_DIR / "llama_followup_tail_and_baselines.json"
    out_path.write_text(
        json.dumps(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "model_repo": repo_id,
                "n_communities_pooled": len(communities),
                "n_pairs_total": len(pairs),
                "sealed_forecast_path": str(sealed_path),
                "scores_tau_0.05": scores_tau05,
                "scores_tau_0.10": scores_tau10,
                "scores_by_stratum_tau_0.05": by_stratum,
                "legacy_shrinkage_and_tail_audits": legacy_audits,
                "pair_rows": all_pair_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
