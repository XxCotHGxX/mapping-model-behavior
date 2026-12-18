"""Stage 2 (Post-Push Reveal): Verify public GitHub-pushed hashes for fresh Arms 10-12, reveal ONCE, and refresh triage metadata on Arms 7-9."""

from __future__ import annotations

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

from mapping_ai.forecasting.tournament import score_forecasts, verify_sealed_forecasts
from mapping_ai.interventions.llama_mlp import apply_mlp_weight_edit
from mapping_ai.interventions.llama_real_edits import apply_lora_adapters, apply_steering_vectors
from mapping_ai.paths import (
    FORECASTS_DIR,
    LLAMA_REAL_EDITS_DIR,
    LLAMA_RESULTS_DIR,
    ROOT_DIR,
    ensure_dirs,
)
from mapping_ai.tasks.fresh_prompts import build_fresh_2way_splits, build_fresh_3way_splits

PRED_NAMES = [
    "additive",
    "shrunken_sum",
    "shuffled_control",
    "map_structural",
    "second_order_grad",
    "few_prompt_pair_cal",
]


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
    """Assert clean checkout, origin/main == HEAD, and 100% hash match against both hash manifests."""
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
        raise RuntimeError(f"HEAD ({head_sha}) != origin/main ({remote_sha}); push fresh pre-registered hashes first!")

    remote_url = subprocess.run(
        ["git", "remote", "get-url", "origin"], cwd=ROOT_DIR, capture_output=True, text=True, check=True
    ).stdout.strip()

    # Verify prior 7 seals remained untouched
    old_manifest = json.loads((FORECASTS_DIR / "PREREGISTERED_HASHES.json").read_text(encoding="utf-8"))
    for fname, info in old_manifest["sealed_forecasts"].items():
        p = FORECASTS_DIR / fname
        if _sha256_file(p) != info["file_sha256"]:
            raise RuntimeError(f"Prior seal tampered: {fname}")
        verify_sealed_forecasts(p)

    # Verify fresh Arms 10-12 manifest & bundle
    manifest_path = FORECASTS_DIR / "PREREGISTERED_FRESH_HASHES.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for fname, info in manifest["sealed_forecasts"].items():
        p = FORECASTS_DIR / fname
        if _sha256_file(p) != info["file_sha256"]:
            raise RuntimeError(f"Fresh file hash mismatch on {fname}")
        verify_sealed_forecasts(p)
        wrapper = json.loads(p.read_text(encoding="utf-8"))
        if wrapper["sha256"] != info["payload_sha256"]:
            raise RuntimeError(f"Fresh payload hash mismatch on {fname}")

    bundle_path = ROOT_DIR / manifest["stage1_bundle_path"]
    if _sha256_file(bundle_path) != manifest["stage1_bundle_sha256"]:
        raise RuntimeError("Fresh Stage-1 bundle hash mismatch!")

    print(f"Verified clean pushed checkout on origin/main: {head_sha}")
    print("Verified all 10 SHA-256 sealed forecast files (7 prior + 3 fresh).")
    return {
        "preregistered_git_commit": head_sha,
        "code_git_commit": manifest["code_git_commit"],
        "github_remote_url": remote_url,
        "preregistered_at_utc": manifest["preregistered_at_utc"],
        "manifest": manifest,
    }


def _refresh_arms_7_to_9_scoring_metadata() -> None:
    """CPU-only refresh of random-order, two-stage triage, and uniform vs_shrunken_verdict on Arms 7-9."""
    p7 = LLAMA_RESULTS_DIR / "llama_followup_tail_and_baselines.json"
    d7 = json.loads(p7.read_text(encoding="utf-8"))
    te7 = [r for r in d7["pair_rows"] if r["split"] == "test"]
    obs7 = {(str(r["pair_id"]), str(r["task"]), float(r["alpha"])): {"delta_a": float(r["delta_a"]), "delta_b": float(r["delta_b"]), "delta_ab": float(r["delta_ab"])} for r in te7}
    ep7 = {str(r["pair_id"]): (str(r["a"]), str(r["b"])) for r in te7}
    s7_path = FORECASTS_DIR / "llama_collision_enriched_test_sealed.json"
    d7["scores_tau_0.05"] = score_forecasts(s7_path, obs7, PRED_NAMES, nonadd_tau=0.05, edit_pairs=ep7)
    d7["scores_tau_0.10"] = score_forecasts(s7_path, obs7, PRED_NAMES, nonadd_tau=0.10, edit_pairs=ep7)
    strata_scores: dict[str, Any] = {}
    for reg in sorted({str(r["regime"]) for r in te7}):
        sub = [r for r in te7 if str(r["regime"]) == reg]
        sub_obs = {(str(r["pair_id"]), str(r["task"]), float(r["alpha"])): {"delta_a": float(r["delta_a"]), "delta_b": float(r["delta_b"]), "delta_ab": float(r["delta_ab"])} for r in sub}
        sub_ep = {str(r["pair_id"]): (str(r["a"]), str(r["b"])) for r in sub}
        strata_scores[reg] = score_forecasts(s7_path, sub_obs, PRED_NAMES, nonadd_tau=0.05, edit_pairs=sub_ep)
    d7["scores_by_stratum_tau_0.05"] = strata_scores
    d7["verification_tier"] = "local_seal_github_reproducibility_check"
    p7.write_text(json.dumps(d7, indent=2), encoding="utf-8")

    pre = LLAMA_REAL_EDITS_DIR / "llama_real_edits_study.json"
    dre = json.loads(pre.read_text(encoding="utf-8"))
    for arm_key, seal_name in (
        ("arm_a_lora_r4", "llama_lora_real_edits_sealed.json"),
        ("arm_b_steering", "llama_steering_real_edits_sealed.json"),
    ):
        te = [r for r in dre[arm_key]["pair_rows"] if r["split"] == "test"]
        obs = {(str(r["pair_id"]), str(r["task"]), float(r["alpha"])): {"delta_a": float(r["delta_a"]), "delta_b": float(r["delta_b"]), "delta_ab": float(r["delta_ab"])} for r in te}
        ep = {str(r["pair_id"]): (str(r["a"]), str(r["b"])) for r in te}
        sp = FORECASTS_DIR / seal_name
        dre[arm_key]["scores_tau_0.05"] = score_forecasts(sp, obs, PRED_NAMES, nonadd_tau=0.05, edit_pairs=ep)
        dre[arm_key]["scores_tau_0.10"] = score_forecasts(sp, obs, PRED_NAMES, nonadd_tau=0.10, edit_pairs=ep)
    dre["verification_tier"] = "local_seal_github_reproducibility_check"
    pre.write_text(json.dumps(dre, indent=2), encoding="utf-8")
    print("Refreshed CPU-only triage & two-way verdict metadata on Arms 7-9.")


def main() -> None:
    ensure_dirs()
    git_info = _verify_preregistered_github_state()
    bundle_path = ROOT_DIR / git_info["manifest"]["stage1_bundle_path"]
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)

    s09 = _load_mod(ROOT_DIR / "scripts" / "09_llama_followup_tail_and_baselines.py", "s09_mod")
    s10 = _load_mod(ROOT_DIR / "scripts" / "10_llama_real_edits_study.py", "s10_mod")

    repo_id = "NousResearch/Meta-Llama-3.1-8B"
    print(f"Loading {repo_id} in BF16 on cuda for one-shot reveal of fresh Arms 10-12...")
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

    # =========================================================================
    # ARM 10 (Fresh 7R): One-Shot Reveal of Held-Out Fresh Goodfire Pairs
    # =========================================================================
    print("\n=== Stage 2 — Revealing Arm 10 (Fresh 7R: 280 held-out fresh pairs) ===")
    _, eval_tasks_10 = build_fresh_2way_splits(tok)
    ev_ids_10, ev_mask_10, ev_sl_10, ev_tgt_10, ev_alt_10, ev_row_10 = s09._pack_eval_tensors(eval_tasks_10, pad_id, device)

    @torch.no_grad()
    def eval_ev10() -> dict[str, float]:
        l1 = model(input_ids=ev_ids_10[:60], attention_mask=ev_mask_10[:60], use_cache=False).logits[:, -1, :].float()
        l2 = model(input_ids=ev_ids_10[60:], attention_mask=ev_mask_10[60:], use_cache=False).logits[:, -1, :].float()
        logits_all = torch.cat([l1, l2], dim=0)
        margins = logits_all[ev_row_10, ev_tgt_10] - logits_all[ev_row_10, ev_alt_10]
        return {t: float(margins[sl].mean().item()) for t, sl in ev_sl_10.items()}

    clean_ev_10 = eval_ev10()
    saved_clean_10 = bundle["arm10"]["clean_ev"]
    for tname, val in clean_ev_10.items():
        assert abs(val - saved_clean_10[tname]) < 1e-3, f"Arm 10 clean baseline drift on {tname}: {val} vs {saved_clean_10[tname]}"

    comm_neurons = bundle["arm10"]["community_neurons"]
    by_pa_10: dict[tuple[str, float], list[dict[str, Any]]] = {}
    for item in bundle["arm10"]["test_meta"]:
        by_pa_10.setdefault((str(item["pair_id"]), float(item["alpha"])), []).append(item)

    obs10: dict[tuple[str, str, float], dict[str, float]] = {}
    te_rows_10: list[dict[str, Any]] = []
    t0 = time.time()
    for idx_pa, ((pid, alpha), items) in enumerate(sorted(by_pa_10.items())):
        a, b = str(items[0]["a"]), str(items[0]["b"])
        reg = str(items[0]["regime"])
        union_n = sorted(set(comm_neurons[a]) | set(comm_neurons[b]))
        with apply_mlp_weight_edit(model, union_n, alpha=alpha):
            me = eval_ev10()
        for item in items:
            tname = str(item["task"])
            dab = me[tname] - clean_ev_10[tname]
            da, db = float(item["da"]), float(item["db"])
            obs10[(pid, tname, alpha)] = {"delta_a": da, "delta_b": db, "delta_ab": dab}
            te_rows_10.append(
                {
                    "pair_id": pid,
                    "regime": reg,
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
        if (idx_pa + 1) % 210 == 0:
            print(f"  Arm 10 revealed pair-alphas: {idx_pa + 1}/{len(by_pa_10)} ({time.time() - t0:.1f}s)")

    all_rows_10 = [
        {
            "pair_id": str(r["pair_id"]),
            "regime": str(r["regime"]),
            "split": "train",
            "a": str(r["a"]),
            "b": str(r["b"]),
            "task": str(r["task"]),
            "alpha": float(r["alpha"]),
            "delta_a": float(r["da"]),
            "delta_b": float(r["db"]),
            "delta_ab": float(r["dab"]),
            "nonadditivity": float(r["dab"]) - (float(r["da"]) + float(r["db"])),
        }
        for r in bundle["arm10"]["train_rows"]
    ] + te_rows_10

    arm10_seal = FORECASTS_DIR / "llama_fresh_prereg_tail_sealed.json"
    ep10 = {str(r["pair_id"]): (str(r["a"]), str(r["b"])) for r in te_rows_10}
    scores10_05 = score_forecasts(arm10_seal, obs10, PRED_NAMES, nonadd_tau=0.05, edit_pairs=ep10)
    scores10_10 = score_forecasts(arm10_seal, obs10, PRED_NAMES, nonadd_tau=0.10, edit_pairs=ep10)
    strata10: dict[str, Any] = {}
    for reg in sorted({str(r["regime"]) for r in te_rows_10}):
        sub = [r for r in te_rows_10 if str(r["regime"]) == reg]
        sub_obs = {(str(r["pair_id"]), str(r["task"]), float(r["alpha"])): {"delta_a": r["delta_a"], "delta_b": r["delta_b"], "delta_ab": r["delta_ab"]} for r in sub}
        sub_ep = {str(r["pair_id"]): (str(r["a"]), str(r["b"])) for r in sub}
        strata10[reg] = score_forecasts(arm10_seal, sub_obs, PRED_NAMES, nonadd_tau=0.05, edit_pairs=sub_ep)

    out10 = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "verification_tier": "public_github_preregistered_fresh_onetime_reveal",
        "preregistration": {
            "preregistered_git_commit": git_info["preregistered_git_commit"],
            "code_git_commit": git_info["code_git_commit"],
            "github_remote_url": git_info["github_remote_url"],
            "preregistered_at_utc": git_info["preregistered_at_utc"],
            "manifest_path": "results/forecasts/PREREGISTERED_FRESH_HASHES.json",
            "prompt_overlap_check": bundle["prompt_overlap_check"],
            "n_excluded_prior_pairs": bundle["arm10"]["n_excluded_prior_pairs"],
        },
        "model_repo": repo_id,
        "n_communities_pooled": bundle["arm10"]["n_communities_pooled"],
        "n_pairs_total": bundle["arm10"]["n_pairs_total"],
        "sealed_forecast_path": str(arm10_seal),
        "scores_tau_0.05": scores10_05,
        "scores_tau_0.10": scores10_10,
        "scores_by_stratum_tau_0.05": strata10,
        "pair_rows": all_rows_10,
    }
    p10_out = LLAMA_RESULTS_DIR / "llama_fresh_prereg_tail.json"
    p10_out.write_text(json.dumps(out10, indent=2), encoding="utf-8")
    print(f"  Arm 10 saved -> {p10_out}")

    # =========================================================================
    # ARMS 11 & 12 (Fresh 8R & 9R): One-Shot Reveal of LoRA & Steering
    # =========================================================================
    _, _, eval_tasks_re = build_fresh_3way_splits(tok)
    ev_ids_re, ev_mask_re, ev_sl_re, ev_tgt_re, ev_alt_re, ev_row_re = s10._pack_eval_tensors(eval_tasks_re, pad_id, device)

    @torch.no_grad()
    def eval_ev_re() -> dict[str, float]:
        l1 = model(input_ids=ev_ids_re[:60], attention_mask=ev_mask_re[:60], use_cache=False).logits[:, -1, :].float()
        l2 = model(input_ids=ev_ids_re[60:], attention_mask=ev_mask_re[60:], use_cache=False).logits[:, -1, :].float()
        logits_all = torch.cat([l1, l2], dim=0)
        margins = logits_all[ev_row_re, ev_tgt_re] - logits_all[ev_row_re, ev_alt_re]
        return {t: float(margins[sl].mean().item()) for t, sl in ev_sl_re.items()}

    clean_ev_re = eval_ev_re()
    for tname, val in clean_ev_re.items():
        assert abs(val - bundle["arm11"]["clean_ev"][tname]) < 1e-3, f"Arm 11/12 clean drift on {tname}"

    def reveal_re(arm_key: str, seal_path: Path, unit_map: dict[str, Any], apply_ctx_fn) -> dict[str, Any]:
        by_pa: dict[tuple[str, float], list[dict[str, Any]]] = {}
        for item in bundle[arm_key]["test_meta"]:
            by_pa.setdefault((str(item["pair_id"]), float(item["alpha"])), []).append(item)
        obs: dict[tuple[str, str, float], dict[str, float]] = {}
        te_rows: list[dict[str, Any]] = []
        for (pid, alpha), items in sorted(by_pa.items()):
            ua, ub = str(items[0]["a"]), str(items[0]["b"])
            with apply_ctx_fn([(unit_map[ua], alpha), (unit_map[ub], alpha)]):
                me = eval_ev_re()
            for item in items:
                tname = str(item["task"])
                dab = me[tname] - clean_ev_re[tname]
                da, db = float(item["da"]), float(item["db"])
                obs[(pid, tname, alpha)] = {"delta_a": da, "delta_b": db, "delta_ab": dab}
                te_rows.append(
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
        all_rows = [
            {
                "pair_id": str(r["pair_id"]),
                "split": "train",
                "a": str(r["a"]),
                "b": str(r["b"]),
                "task": str(r["task"]),
                "alpha": float(r["alpha"]),
                "delta_a": float(r["da"]),
                "delta_b": float(r["db"]),
                "delta_ab": float(r["dab"]),
                "nonadditivity": float(r["dab"]) - (float(r["da"]) + float(r["db"])),
            }
            for r in bundle[arm_key]["train_rows"]
        ] + te_rows
        ep = {str(r["pair_id"]): (str(r["a"]), str(r["b"])) for r in te_rows}
        sc05 = score_forecasts(seal_path, obs, PRED_NAMES, nonadd_tau=0.05, edit_pairs=ep)
        sc10 = score_forecasts(seal_path, obs, PRED_NAMES, nonadd_tau=0.10, edit_pairs=ep)
        return {
            "n_units": bundle[arm_key]["n_units"],
            "n_pairs_total": bundle[arm_key]["n_pairs_total"],
            "single_unit_stats": bundle[arm_key]["single_stats"],
            "sealed_forecast_path": str(seal_path),
            "scores_tau_0.05": sc05,
            "scores_tau_0.10": sc10,
            "pair_rows": all_rows,
        }

    print("\n=== Stage 2 — Revealing Arm 11 (Fresh 8R: 60 held-out LoRA pairs) ===")
    res11 = reveal_re(
        "arm11",
        FORECASTS_DIR / "llama_fresh_prereg_lora_sealed.json",
        bundle["arm11"]["adapters"],
        lambda pairs_sc: apply_lora_adapters(model, pairs_sc),
    )

    print("\n=== Stage 2 — Revealing Arm 12 (Fresh 9R: 60 held-out Steering pairs) ===")
    res12 = reveal_re(
        "arm12",
        FORECASTS_DIR / "llama_fresh_prereg_steering_sealed.json",
        bundle["arm12"]["vectors"],
        lambda pairs_sc: apply_steering_vectors(model, pairs_sc),
    )
    res12["arxiv_2609_06951_random_vs_contrastive"] = bundle["arm12"]["arxiv_2609_06951_check"]

    out_re = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "verification_tier": "public_github_preregistered_fresh_onetime_reveal",
        "preregistration": {
            "preregistered_git_commit": git_info["preregistered_git_commit"],
            "code_git_commit": git_info["code_git_commit"],
            "github_remote_url": git_info["github_remote_url"],
            "preregistered_at_utc": git_info["preregistered_at_utc"],
            "manifest_path": "results/forecasts/PREREGISTERED_FRESH_HASHES.json",
            "prompt_overlap_check": bundle["prompt_overlap_check"],
        },
        "model_repo": repo_id,
        "arm_11_fresh_lora_r4": res11,
        "arm_12_fresh_steering": res12,
    }
    p_re_out = LLAMA_REAL_EDITS_DIR / "llama_fresh_prereg_real_edits.json"
    p_re_out.write_text(json.dumps(out_re, indent=2), encoding="utf-8")
    print(f"  Arms 11-12 saved -> {p_re_out}")

    # Refresh CPU-only triage / verdict metadata on Arms 7-9
    _refresh_arms_7_to_9_scoring_metadata()

    # Concise stdout summary
    print("\n=== FRESH PRE-REGISTERED REVEAL SUMMARY (vs. Shrunken Sum; Two-Way Verdict) ===")
    for label, sc in (
        ("Arm 10 Fresh Tail", scores10_05),
        ("Arm 11 Fresh LoRA", res11["scores_tau_0.05"]),
        ("Arm 12 Fresh Steering", res12["scores_tau_0.05"]),
    ):
        ms = sc["models"]
        st_m = ms["map_structural"]
        c4_m = ms["few_prompt_pair_cal"]
        gr_m = ms["second_order_grad"]
        print(
            f"  {label}: K={sc['k_budget_positives']} ({sc['n_unique_nonadd_pairs_gt_tau']}p) | "
            f"map vs shrk={st_m['mae_reduction_pct_vs_shrunken']:+.1f}% (p[{st_m['mae_reduction_vs_shrunken_ci_low']:+.1f},{st_m['mae_reduction_vs_shrunken_ci_high']:+.1f}] e[{st_m['mae_reduction_vs_shrunken_edit_ci_low']:+.1f},{st_m['mae_reduction_vs_shrunken_edit_ci_high']:+.1f}]) [{st_m['vs_shrunken_verdict']}] | "
            f"grad vs add={gr_m['mae_reduction_pct_vs_additive']:+.1f}% | "
            f"4-prompt vs shrk={c4_m['mae_reduction_pct_vs_shrunken']:+.1f}% (p[{c4_m['mae_reduction_vs_shrunken_ci_low']:+.1f},{c4_m['mae_reduction_vs_shrunken_ci_high']:+.1f}] e[{c4_m['mae_reduction_vs_shrunken_edit_ci_low']:+.1f},{c4_m['mae_reduction_vs_shrunken_edit_ci_high']:+.1f}]) [{c4_m['vs_shrunken_verdict']}]"
        )
        t10 = sc["collision_triage"]["tau_0.10"]
        print(
            f"    triage τ=0.10 ({t10['target_90pct_pairs']}/{t10['n_colliding_pairs']} of {t10['n_total_pairs']}): "
            f"rand={t10['random_order_expected_pairs']:.1f} | add={t10['by_predictor']['additive']['pairs_tried_for_90pct']} | "
            f"shrk={t10['by_predictor']['shrunken_sum']['pairs_tried_for_90pct']} | map={t10['by_predictor']['map_structural']['pairs_tried_for_90pct']} | "
            f"cal4_ref={t10['by_predictor']['few_prompt_pair_cal']['pairs_tried_for_90pct']} (probed {t10['n_total_pairs']})"
        )

    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
