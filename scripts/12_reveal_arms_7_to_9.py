"""Stage 2 (Post-Push Reveal): Verify GitHub-pushed hashes & clean checkout, then reveal Arms 7-9 and score all 9 arms."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import time
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from mapping_ai.forecasting.tournament import (
    ConformalHeteroscedasticRidgeModel,
    build_marginal_features,
    compute_collision_triage,
    compute_relative_mae_cis,
    score_forecasts,
    verify_sealed_forecasts,
)
from mapping_ai.interventions.llama_mlp import apply_mlp_weight_edit
from mapping_ai.interventions.llama_real_edits import apply_lora_adapters, apply_steering_vectors
from mapping_ai.paths import (
    FORECASTS_DIR,
    GPT2_RESULTS_DIR,
    LLAMA_REAL_EDITS_DIR,
    LLAMA_RESULTS_DIR,
    RESULTS_DIR,
    ROOT_DIR,
    ensure_dirs,
)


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


def _verify_preregistered_github_state() -> dict[str, Any]:
    """Assert clean checkout, origin/main == HEAD, and 100% hash match against PREREGISTERED_HASHES.json."""
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=ROOT_DIR, capture_output=True, text=True, check=True
    ).stdout.strip()
    if status:
        raise RuntimeError(f"Git working tree must be clean before Stage 2 reveal:\n{status}")

    head_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT_DIR, capture_output=True, text=True, check=True
    ).stdout.strip()
    subprocess.run(["git", "fetch", "origin", "main"], cwd=ROOT_DIR, capture_output=True, text=True, check=True)
    remote_sha = subprocess.run(
        ["git", "rev-parse", "origin/main"], cwd=ROOT_DIR, capture_output=True, text=True, check=True
    ).stdout.strip()
    if head_sha != remote_sha:
        raise RuntimeError(f"HEAD ({head_sha}) != origin/main ({remote_sha}); push pre-registered hashes first!")

    remote_url = subprocess.run(
        ["git", "remote", "get-url", "origin"], cwd=ROOT_DIR, capture_output=True, text=True, check=True
    ).stdout.strip()

    manifest_path = FORECASTS_DIR / "PREREGISTERED_HASHES.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for fname, info in manifest["sealed_forecasts"].items():
        p = FORECASTS_DIR / fname
        actual_file_hash = _sha256_file(p)
        if actual_file_hash != info["file_sha256"]:
            raise RuntimeError(f"File hash mismatch on {fname}: {actual_file_hash} != {info['file_sha256']}")
        pl = verify_sealed_forecasts(p)
        wrapper = json.loads(p.read_text(encoding="utf-8"))
        if wrapper["sha256"] != info["payload_sha256"]:
            raise RuntimeError(f"Payload hash mismatch on {fname}")
        _ = pl

    bundle_path = ROOT_DIR / manifest["stage1_bundle_path"]
    actual_bundle_hash = _sha256_file(bundle_path)
    if actual_bundle_hash != manifest["stage1_bundle_sha256"]:
        raise RuntimeError(f"Stage-1 bundle hash mismatch: {actual_bundle_hash} != {manifest['stage1_bundle_sha256']}")

    print(f"Verified clean pushed checkout on origin/main: {head_sha}")
    print(f"Verified PREREGISTERED_HASHES.json & all 7 SHA-256 sealed forecast files.")
    return {
        "preregistered_git_commit": head_sha,
        "code_git_commit": manifest["code_git_commit"],
        "github_remote_url": remote_url,
        "preregistered_at_utc": manifest["preregistered_at_utc"],
        "manifest": manifest,
    }


def _recover_units_from_marginals(rows: list[dict[str, Any]]) -> dict[str, tuple[str, str]]:
    """Recover exact participating unit identities when pair_rows omitted a/b fields (Qwen3 & GPT-2)."""
    by_p: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_p[str(r["pair_id"])].append(r)
    unit_sigs: dict[tuple[float, ...], str] = {}
    edit_pairs: dict[str, tuple[str, str]] = {}
    for pid, prows in sorted(by_p.items()):
        prows_s = sorted(prows, key=lambda x: (str(x["task"]), float(x["alpha"])))
        sig_a = tuple(round(float(x["delta_a"]), 7) for x in prows_s)
        sig_b = tuple(round(float(x["delta_b"]), 7) for x in prows_s)
        ua = unit_sigs.setdefault(sig_a, f"u_{len(unit_sigs):02d}")
        ub = unit_sigs.setdefault(sig_b, f"u_{len(unit_sigs):02d}")
        edit_pairs[pid] = (ua, ub)
    return edit_pairs


def _posthoc_shrunken_audit(
    pair_rows: list[dict[str, Any]],
    sealed_path: Path,
    struct_key: str,
    edit_pairs: dict[str, tuple[str, str]],
    l2_reg: float = 10.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    tr = [r for r in pair_rows if r["split"] == "train"]
    te = [r for r in pair_rows if r["split"] == "test"]
    obs = {
        (str(r["pair_id"]), str(r["task"]), float(r["alpha"])): {
            "delta_a": float(r["delta_a"]),
            "delta_b": float(r["delta_b"]),
            "delta_ab": float(r["delta_ab"]),
        }
        for r in te
    }
    pred_names = (
        ["additive", "subspace_structural", "shuffled_control"]
        if struct_key == "subspace_structural"
        else ["zero_change", "additive", struct_key, "shuffled_control"]
    )
    rescored = score_forecasts(sealed_path, obs, pred_names, nonadd_tau=0.05, edit_pairs=edit_pairs)

    # Fit post-hoc shrunken_sum on train rows
    mods: dict[str, ConformalHeteroscedasticRidgeModel] = {}
    for tname in sorted({str(r["task"]) for r in tr}):
        sub = [r for r in tr if str(r["task"]) == tname]
        da = np.array([r["delta_a"] for r in sub], dtype=np.float64)
        db = np.array([r["delta_b"] for r in sub], dtype=np.float64)
        al = np.array([r["alpha"] for r in sub], dtype=np.float64)
        dab = np.array([r["delta_ab"] for r in sub], dtype=np.float64)
        mods[tname] = ConformalHeteroscedasticRidgeModel.fit(
            build_marginal_features(da, db, al), da, db, dab, pair_ids=[str(r["pair_id"]) for r in sub], l2_reg=l2_reg
        )

    pl = verify_sealed_forecasts(sealed_path)
    struct_preds = {
        (str(rec["pair_id"]), str(rec["task"]), float(rec["alpha"])): float(rec["predictions"][struct_key]["mean"])
        for rec in pl["records"]
    }

    err_add, err_sh, err_st = [], [], []
    pids, uas, ubs = [], [], []
    is_na, cov_all, cov_tail = [], [], []
    for r in te:
        key = (str(r["pair_id"]), str(r["task"]), float(r["alpha"]))
        if key not in struct_preds:
            continue
        da = np.array([r["delta_a"]], dtype=np.float64)
        db = np.array([r["delta_b"]], dtype=np.float64)
        al = np.array([r["alpha"]], dtype=np.float64)
        psh, lo, hi = mods[str(r["task"])].predict(build_marginal_features(da, db, al), da, db)
        y = float(r["delta_ab"])
        ya = float(r["delta_a"] + r["delta_b"])
        err_add.append(abs(y - ya))
        err_sh.append(abs(y - float(psh[0])))
        err_st.append(abs(y - struct_preds[key]))
        pid = str(r["pair_id"])
        pids.append(pid)
        uas.append(edit_pairs[pid][0])
        ubs.append(edit_pairs[pid][1])
        flag = abs(y - ya) > 0.05
        is_na.append(flag)
        in_pi = float(lo[0]) <= y <= float(hi[0])
        cov_all.append(in_pi)
        if flag:
            cov_tail.append(in_pi)

    err_add_a = np.array(err_add)
    err_sh_a = np.array(err_sh)
    err_st_a = np.array(err_st)
    na_mask = np.array(is_na, dtype=bool)

    sh_vs_add = compute_relative_mae_cis(err_add_a, err_sh_a, pids, uas, ubs)
    st_vs_shrk = compute_relative_mae_cis(err_sh_a, err_st_a, pids, uas, ubs)

    posthoc = {
        "n_test_rows": len(err_add_a),
        "n_test_pairs": len(set(pids)),
        "n_distinct_test_edits": sh_vs_add["n_distinct_edits"],
        "additive_mae": float(np.mean(err_add_a)),
        "shrunken_sum_mae": float(np.mean(err_sh_a)),
        "shrunken_nonadd_mae": float(np.mean(err_sh_a[na_mask])) if np.any(na_mask) else float("nan"),
        "pi95_coverage": float(np.mean(cov_all)),
        "tail_pi95_coverage": float(np.mean(cov_tail)) if cov_tail else float("nan"),
        "mae_reduction_pct_vs_additive": sh_vs_add["pct_reduction"],
        "mae_reduction_ci_low": sh_vs_add["pair_ci_low"],
        "mae_reduction_ci_high": sh_vs_add["pair_ci_high"],
        "mae_reduction_edit_ci_low": sh_vs_add["edit_ci_low"],
        "mae_reduction_edit_ci_high": sh_vs_add["edit_ci_high"],
        "struct_pct_vs_shrunken": st_vs_shrk["pct_reduction"],
        "struct_vs_shrunken_pair_ci_low": st_vs_shrk["pair_ci_low"],
        "struct_vs_shrunken_pair_ci_high": st_vs_shrk["pair_ci_high"],
        "struct_vs_shrunken_edit_ci_low": st_vs_shrk["edit_ci_low"],
        "struct_vs_shrunken_edit_ci_high": st_vs_shrk["edit_ci_high"],
    }
    return rescored, posthoc


def run_all_legacy_audits() -> dict[str, Any]:
    out: dict[str, Any] = {}

    # 1. GPT-2 24-pair
    g2_rows = json.loads((GPT2_RESULTS_DIR / "gpt2_aspd_study.json").read_text())["exp_2c_24pair_tournament"]["pair_rows"]
    g2_ep = _recover_units_from_marginals(g2_rows)
    res, ph = _posthoc_shrunken_audit(g2_rows, FORECASTS_DIR / "gpt2_aspd_24pair_test_sealed.json", "aspd_structural", g2_ep)
    out["gpt2_aspd_24pair"] = {"rescored": res, "posthoc_shrunken": ph, "n_total_pairs": 24}

    # 2. Llama 36-pair
    l36_rows = json.loads((LLAMA_RESULTS_DIR / "llama_goodfire_study.json").read_text())["exp_3c_36pair_tournament"]["pair_rows"]
    l36_ep = {str(r["pair_id"]): (str(r["a"]), str(r["b"])) for r in l36_rows}
    res, ph = _posthoc_shrunken_audit(l36_rows, FORECASTS_DIR / "llama_goodfire_36pair_test_sealed.json", "map_structural", l36_ep)
    out["llama_goodfire_36pair"] = {"rescored": res, "posthoc_shrunken": ph, "n_total_pairs": 36}

    # 3. Llama 320-pair
    l320_rows = json.loads((LLAMA_RESULTS_DIR / "llama_full100_320pairs.json").read_text())["part_2b_320pair_tournament"]["pair_rows"]
    l320_ep = {str(r["pair_id"]): (str(r["a"]), str(r["b"])) for r in l320_rows}
    res, ph = _posthoc_shrunken_audit(l320_rows, FORECASTS_DIR / "llama_full100_320pair_test_sealed.json", "map_structural", l320_ep)
    out["llama_full100_320pair"] = {"rescored": res, "posthoc_shrunken": ph, "n_total_pairs": 320}

    # 4-6. Qwen3 90-pair across 3 paradigms
    q_rows = json.loads((RESULTS_DIR / "qwen3_comparison" / "qwen3_native_vs_aspd.json").read_text())["exp_q3_pair_rows"]
    by_rep = {}
    for rep in ("aspd_oproj", "native_oproj", "native_mlp"):
        sub = [r for r in q_rows if r["rep"] == rep]
        q_ep = _recover_units_from_marginals(sub)
        res, ph = _posthoc_shrunken_audit(sub, FORECASTS_DIR / "qwen3_native_vs_aspd_sealed.json", "subspace_structural", q_ep, l2_reg=8.0)
        by_rep[rep] = {"rescored": res, "posthoc_shrunken": ph, "n_total_pairs": 30}
    out["qwen3_by_rep"] = by_rep
    return out


def main() -> None:
    ensure_dirs()
    git_info = _verify_preregistered_github_state()
    bundle_path = ROOT_DIR / git_info["manifest"]["stage1_bundle_path"]
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)

    s09 = _load_mod(ROOT_DIR / "scripts" / "09_llama_followup_tail_and_baselines.py", "s09_mod")
    s10 = _load_mod(ROOT_DIR / "scripts" / "10_llama_real_edits_study.py", "s10_mod")

    repo_id = "NousResearch/Meta-Llama-3.1-8B"
    print(f"Loading {repo_id} in BF16 on cuda for test eval_20 reveal...")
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

    predictors = [
        "additive",
        "shrunken_sum",
        "shuffled_control",
        "map_structural",
        "second_order_grad",
        "few_prompt_pair_cal",
    ]

    # =========================================================================
    # REVEAL ARM 7: Llama Collision-Enriched Test Pairs on eval_20
    # =========================================================================
    print("\n=== Revealing Arm 7 (280 Test Pairs x 3 Alphas = 5,040 Rows) ===")
    arm7_b = bundle["arm7"]
    comm_neurons = arm7_b["community_neurons"]
    clean_ev_7 = arm7_b["clean_ev"]
    _, eval_tasks_7 = s09.build_disjoint_6task_splits(tok)
    ev_ids_7, ev_mask_7, ev_sl_7, ev_tgt_7, ev_alt_7, ev_row_7 = s09._pack_eval_tensors(eval_tasks_7, pad_id, device)

    @torch.no_grad()
    def eval7_ev() -> dict[str, float]:
        l1 = model(input_ids=ev_ids_7[:60], attention_mask=ev_mask_7[:60], use_cache=False).logits[:, -1, :].float()
        l2 = model(input_ids=ev_ids_7[60:], attention_mask=ev_mask_7[60:], use_cache=False).logits[:, -1, :].float()
        logits_all = torch.cat([l1, l2], dim=0)
        margins = logits_all[ev_row_7, ev_tgt_7] - logits_all[ev_row_7, ev_alt_7]
        return {t: float(margins[sl].mean().item()) for t, sl in ev_sl_7.items()}

    arm7_rows = [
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
        for r in arm7_b["train_rows"]
    ]
    obs7: dict[tuple[str, str, float], dict[str, float]] = {}
    te7_by_pa: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for item in arm7_b["test_meta"]:
        te7_by_pa[(item["pair_id"], item["alpha"])].append(item)

    t0 = time.time()
    for idx_pa, ((pid, alpha), items) in enumerate(te7_by_pa.items()):
        a, b = items[0]["a"], items[0]["b"]
        union_n = sorted(set(comm_neurons[a]) | set(comm_neurons[b]))
        with apply_mlp_weight_edit(model, union_n, alpha=alpha):
            me = eval7_ev()
        for item in items:
            tname = item["task"]
            dab = me[tname] - clean_ev_7[tname]
            da, db = item["da"], item["db"]
            obs7[(pid, tname, alpha)] = {"delta_a": da, "delta_b": db, "delta_ab": dab}
            arm7_rows.append(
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
        if (idx_pa + 1) % 200 == 0:
            print(f"  Revealed {idx_pa + 1}/{len(te7_by_pa)} Arm 7 (pair, alpha) edits ({time.time() - t0:.1f}s)")

    arm7_seal_p = FORECASTS_DIR / "llama_collision_enriched_test_sealed.json"
    ep7 = {item["pair_id"]: (item["a"], item["b"]) for item in arm7_b["test_meta"]}
    scores7_05 = score_forecasts(arm7_seal_p, obs7, predictors, nonadd_tau=0.05, edit_pairs=ep7)
    scores7_10 = score_forecasts(arm7_seal_p, obs7, predictors, nonadd_tau=0.10, edit_pairs=ep7)
    by_stratum_7 = {}
    for stratum in sorted({item["regime"] for item in arm7_b["test_meta"]}):
        sub_obs = {
            (item["pair_id"], item["task"], item["alpha"]): obs7[(item["pair_id"], item["task"], item["alpha"])]
            for item in arm7_b["test_meta"]
            if item["regime"] == stratum
        }
        sub_ep = {item["pair_id"]: (item["a"], item["b"]) for item in arm7_b["test_meta"] if item["regime"] == stratum}
        by_stratum_7[stratum] = score_forecasts(arm7_seal_p, sub_obs, predictors, nonadd_tau=0.05, edit_pairs=sub_ep)

    print("  Arm 7 Tail (>0.05):", scores7_05["n_nonadditive_gt_tau"], "rows /", scores7_05["n_unique_nonadd_pairs_gt_tau"], "pairs /", scores7_05["n_distinct_test_edits"], "edits")
    for p in predictors:
        mv = scores7_05["models"][p]
        print(
            f"    {p:20s}: mae={mv['overall_mae']:.4f} na={mv['nonadd_mae']:.4f} hits={mv['tail_hits_at_k']}/{scores7_05['k_budget_positives']} "
            f"tPI={mv['tail_pi95_coverage']:.1%} vs_add={mv['mae_reduction_pct_vs_additive']:+.1f}% "
            f"vs_shrk={mv['mae_reduction_pct_vs_shrunken']:+.1f}% "
            f"(pair [{mv['mae_reduction_vs_shrunken_ci_low']:+.1f}%,{mv['mae_reduction_vs_shrunken_ci_high']:+.1f}%], "
            f"edit [{mv['mae_reduction_vs_shrunken_edit_ci_low']:+.1f}%,{mv['mae_reduction_vs_shrunken_edit_ci_high']:+.1f}%])"
        )

    # =========================================================================
    # REVEAL ARMS 8 & 9: LoRA r=4 & Contrastive Steering
    # =========================================================================
    _, _, eval_tasks_re = s10.build_3way_task_splits(tok)
    ev_ids_re, ev_mask_re, ev_sl_re, ev_tgt_re, ev_alt_re, ev_row_re = s10._pack_eval_tensors(eval_tasks_re, pad_id, device)

    @torch.no_grad()
    def eval_re_ev() -> dict[str, float]:
        l1 = model(input_ids=ev_ids_re[:60], attention_mask=ev_mask_re[:60], use_cache=False).logits[:, -1, :].float()
        l2 = model(input_ids=ev_ids_re[60:], attention_mask=ev_mask_re[60:], use_cache=False).logits[:, -1, :].float()
        logits_all = torch.cat([l1, l2], dim=0)
        margins = logits_all[ev_row_re, ev_tgt_re] - logits_all[ev_row_re, ev_alt_re]
        return {t: float(margins[sl].mean().item()) for t, sl in ev_sl_re.items()}

    def reveal_re_arm(arm_b: dict[str, Any], obj_key: str, apply_ctx_fn, seal_fname: str) -> dict[str, Any]:
        objs = arm_b[obj_key]
        clean_ev = arm_b["clean_ev"]
        rows_all = [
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
            for r in arm_b["train_rows"]
        ]
        obs: dict[tuple[str, str, float], dict[str, float]] = {}
        te_by_pa: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
        for item in arm_b["test_meta"]:
            te_by_pa[(item["pair_id"], item["alpha"])].append(item)
        for (pid, alpha), items in te_by_pa.items():
            ua, ub = items[0]["a"], items[0]["b"]
            with apply_ctx_fn([(objs[ua], alpha), (objs[ub], alpha)]):
                me = eval_re_ev()
            for item in items:
                tname = item["task"]
                dab = me[tname] - clean_ev[tname]
                da, db = item["da"], item["db"]
                obs[(pid, tname, alpha)] = {"delta_a": da, "delta_b": db, "delta_ab": dab}
                rows_all.append(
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
        sp = FORECASTS_DIR / seal_fname
        ep = {item["pair_id"]: (item["a"], item["b"]) for item in arm_b["test_meta"]}
        sc05 = score_forecasts(sp, obs, predictors, nonadd_tau=0.05, edit_pairs=ep)
        sc10 = score_forecasts(sp, obs, predictors, nonadd_tau=0.10, edit_pairs=ep)
        return {
            "n_units": arm_b["n_units"],
            "n_pairs": arm_b["n_pairs_total"],
            "sealed_forecast_path": str(sp),
            "single_unit_summary": arm_b["single_stats"],
            "scores_tau_0.05": sc05,
            "scores_tau_0.10": sc10,
            "pair_rows": rows_all,
        }

    print("\n=== Revealing Arm 8 (Rank-4 LoRA: 45 Test Pairs / 14 Adapters) ===")
    lora_res = reveal_re_arm(
        bundle["arm8"], "adapters", lambda ps: apply_lora_adapters(model, ps), "llama_lora_real_edits_sealed.json"
    )
    print("\n=== Revealing Arm 9 (Contrastive Steering: 45 Test Pairs / 14 Vectors) ===")
    steer_res = reveal_re_arm(
        bundle["arm9"], "vectors", lambda ps: apply_steering_vectors(model, ps), "llama_steering_real_edits_sealed.json"
    )
    steer_res["arxiv_2609_06951_random_vs_contrastive"] = bundle["arm9"]["arxiv_2609_06951_check"]

    for lbl, arm_d in (("Arm 8 LoRA", lora_res), ("Arm 9 Steering", steer_res)):
        sc = arm_d["scores_tau_0.05"]
        print(f"  {lbl}: tail={sc['n_nonadditive_gt_tau']} rows / {sc['n_unique_nonadd_pairs_gt_tau']} pairs / {sc['n_distinct_test_edits']} edits")
        for p in predictors:
            mv = sc["models"][p]
            print(
                f"    {p:20s}: mae={mv['overall_mae']:.4f} vs_add={mv['mae_reduction_pct_vs_additive']:+.1f}% "
                f"vs_shrk={mv['mae_reduction_pct_vs_shrunken']:+.1f}% "
                f"(pair [{mv['mae_reduction_vs_shrunken_ci_low']:+.1f}%,{mv['mae_reduction_vs_shrunken_ci_high']:+.1f}%], "
                f"edit [{mv['mae_reduction_vs_shrunken_edit_ci_low']:+.1f}%,{mv['mae_reduction_vs_shrunken_edit_ci_high']:+.1f}%])"
            )

    del model
    torch.cuda.empty_cache()

    print("\n=== Running Upgraded Two-Way Legacy Audits (Arms 1-6) ===")
    legacy_audits = run_all_legacy_audits()

    fup_out = LLAMA_RESULTS_DIR / "llama_followup_tail_and_baselines.json"
    fup_out.write_text(
        json.dumps(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "preregistration": {
                    "preregistered_git_commit": git_info["preregistered_git_commit"],
                    "code_git_commit": git_info["code_git_commit"],
                    "github_remote_url": git_info["github_remote_url"],
                    "preregistered_at_utc": git_info["preregistered_at_utc"],
                },
                "model_repo": repo_id,
                "n_communities_pooled": arm7_b["n_communities_pooled"],
                "n_pairs_total": arm7_b["n_pairs_total"],
                "sealed_forecast_path": str(arm7_seal_p),
                "scores_tau_0.05": scores7_05,
                "scores_tau_0.10": scores7_10,
                "scores_by_stratum_tau_0.05": by_stratum_7,
                "legacy_shrinkage_and_tail_audits": legacy_audits,
                "pair_rows": arm7_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    real_out = LLAMA_REAL_EDITS_DIR / "llama_real_edits_study.json"
    real_out.write_text(
        json.dumps(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "preregistration": {
                    "preregistered_git_commit": git_info["preregistered_git_commit"],
                    "code_git_commit": git_info["code_git_commit"],
                    "github_remote_url": git_info["github_remote_url"],
                    "preregistered_at_utc": git_info["preregistered_at_utc"],
                },
                "model_repo": repo_id,
                "arm_a_lora_r4": lora_res,
                "arm_b_steering": steer_res,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\nSaved -> {fup_out}")
    print(f"Saved -> {real_out}")


if __name__ == "__main__":
    main()
