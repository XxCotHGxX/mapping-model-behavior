"""Generate UNIVERSITY_BRIEF.md and a 2-page TMLR-ready technical brief across 12 sealed arms."""

from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path
from typing import Any

from mapping_ai.paths import (
    FIGURES_DIR,
    LLAMA_REAL_EDITS_DIR,
    LLAMA_RESULTS_DIR,
    RESULTS_DIR,
    ROOT_DIR,
    ensure_dirs,
)


def _img_data_uri(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _collect_summary(
    llama_data: dict[str, Any],
    llama100_data: dict[str, Any],
    followup_data: dict[str, Any],
    real_edits_data: dict[str, Any],
    fresh_tail_data: dict[str, Any],
    fresh_re_data: dict[str, Any],
) -> dict[str, Any]:
    leg = followup_data["legacy_shrinkage_and_tail_audits"]
    f05 = followup_data["scores_tau_0.05"]
    f_str = followup_data["scores_by_stratum_tau_0.05"]
    la = real_edits_data["arm_a_lora_r4"]["scores_tau_0.05"]
    lb = real_edits_data["arm_b_steering"]["scores_tau_0.05"]
    s10 = fresh_tail_data["scores_tau_0.05"]
    s11 = fresh_re_data["arm_11_fresh_lora_r4"]["scores_tau_0.05"]
    s12 = fresh_re_data["arm_12_fresh_steering"]["scores_tau_0.05"]
    steer9_chk = real_edits_data["arm_b_steering"]["arxiv_2609_06951_random_vs_contrastive"]
    steer12_chk = fresh_re_data["arm_12_fresh_steering"]["arxiv_2609_06951_random_vs_contrastive"]
    repro_prereg = followup_data.get("preregistration", {})
    fresh_prereg = fresh_tail_data.get("preregistration", {})

    ll_20 = llama_data["exp_3a_20group_validation"]["ledger"]
    n20_sup = sum(1 for r in ll_20 if "supported" in r["status"])
    n20_con = sum(1 for r in ll_20 if r["status"] == "contradicted")

    n_test_pairs_total = (
        leg["gpt2_aspd_24pair"]["rescored"]["n_unique_pairs_scored"]
        + leg["llama_goodfire_36pair"]["rescored"]["n_unique_pairs_scored"]
        + leg["llama_full100_320pair"]["rescored"]["n_unique_pairs_scored"]
        + sum(leg["qwen3_by_rep"][r]["rescored"]["n_unique_pairs_scored"] for r in ("aspd_oproj", "native_oproj", "native_mlp"))
        + f05["n_unique_pairs_scored"]
        + la["n_unique_pairs_scored"]
        + lb["n_unique_pairs_scored"]
        + s10["n_unique_pairs_scored"]
        + s11["n_unique_pairs_scored"]
        + s12["n_unique_pairs_scored"]
    )
    n_all_pairs_total = (
        leg["gpt2_aspd_24pair"]["n_total_pairs"]
        + leg["llama_goodfire_36pair"]["n_total_pairs"]
        + leg["llama_full100_320pair"]["n_total_pairs"]
        + sum(leg["qwen3_by_rep"][r]["n_total_pairs"] for r in ("aspd_oproj", "native_oproj", "native_mlp"))
        + followup_data["n_pairs_total"]
        + 91
        + 91
        + fresh_tail_data["n_pairs_total"]
        + fresh_re_data["arm_11_fresh_lora_r4"]["n_pairs_total"]
        + fresh_re_data["arm_12_fresh_steering"]["n_pairs_total"]
    )
    n_rows_total = (
        leg["gpt2_aspd_24pair"]["rescored"]["n_scored"]
        + leg["llama_goodfire_36pair"]["rescored"]["n_scored"]
        + leg["llama_full100_320pair"]["rescored"]["n_scored"]
        + sum(leg["qwen3_by_rep"][r]["rescored"]["n_scored"] for r in ("aspd_oproj", "native_oproj", "native_mlp"))
        + f05["n_scored"]
        + la["n_scored"]
        + lb["n_scored"]
        + s10["n_scored"]
        + s11["n_scored"]
        + s12["n_scored"]
    )

    return {
        "leg": leg,
        "f05": f05,
        "f_str": f_str,
        "la": la,
        "lb": lb,
        "s10": s10,
        "s11": s11,
        "s12": s12,
        "steer9_chk": steer9_chk,
        "steer12_chk": steer12_chk,
        "n20_sup": n20_sup,
        "n20_con": n20_con,
        "n_test_pairs_total": n_test_pairs_total,
        "n_all_pairs_total": n_all_pairs_total,
        "n_rows_total": n_rows_total,
        "repro_sha": repro_prereg.get("preregistered_git_commit", "d9932bc")[:10],
        "fresh_sha": fresh_prereg.get("preregistered_git_commit", "44b0643")[:10],
        "gh_url": fresh_prereg.get("github_remote_url", "https://github.com/XxCotHGxX/mapping-model-behavior").replace(".git", ""),
    }


def build_markdown(s: dict[str, Any]) -> str:
    f05, la, lb = s["f05"], s["la"], s["lb"]
    s10, s11, s12 = s["s10"], s["s11"], s["s12"]
    t7_10 = f05["collision_triage"]["tau_0.10"]
    t10_10 = s10["collision_triage"]["tau_0.10"]
    st9, st12 = s["steer9_chk"], s["steer12_chk"]

    return rf"""# Empirical Technical Brief: Static Structural Maps vs. Marginal Saturation and Two-Stage Triage (12 Sealed Arms)

**Prepared by:** Michael Hernandez · **Hardware:** 1× NVIDIA GeForce RTX 5090 (32 GB VRAM) · **Repo:** `{s['gh_url']}` · **Fresh Pre-Registration:** `{s['fresh_sha']}` · **Repro Check:** `{s['repro_sha']}`

## Executive Summary (`0 / 3` Fresh Pre-Registered; `0 / 12` Confirmed Across All Arms)

Across **12 sealed arms** spanning **`{s['n_test_pairs_total']:,}` held-out test pairs / `{s['n_all_pairs_total']:,}` total pairs (`{s['n_rows_total']:,}` test rows)** on `Llama-3.1-8B`, `Qwen3-8B`, and `GPT-2 Small`, static structural maps do **not** beat non-structural marginal saturation (`shrunken_sum`) under a **uniform two-way CI rule** (both pair 95% CI and dyadic edit-unit 95% CI over `shrunken_sum` > 0):

1. **Three Explicit Verification Tiers:**
   * **Arms 1–6 (`233/470` pairs, `2,282` test rows) — Local Seal:** SHA-256 sealed locally before first reveal; `shrunken_sum` added post-hoc. `0/6` confirmed (Arms 2 & 4 cross zero).
   * **Arms 7–9 (`370/742` pairs, `6,120` test rows) — Reproducibility Check:** Locally sealed before first reveal; hashes published at `{s['repro_sha']}` and reproduced identically from a clean checkout (`d70a100`). `0/3` vs `shrunken_sum`.
   * **Arms 10–12 (`400/800` fresh pairs, `6,480` fresh test rows) — Genuine Public Pre-Registration (`{s['fresh_sha']}`):** 100% disjoint fresh prompt bank (`0` overlap vs `299` prior) and fresh pairs (`0` overlap vs `890` prior Goodfire pairs, fresh LoRA layers/seeds, fresh steering layers `L10/L14/L18`). Hashes pushed publicly to GitHub *before* held-out `eval_20` was ever executed, revealed once. **`0/3` confirmed** (Arm 10 `+0.1%` unconfirmed; **Arm 11 Fresh LoRA `-10.2%` two-way significant loss**, pair `[-15.9%, -5.5%]`, edit `[-26.5%, -0.7%]`; Arm 12 Fresh Steering `+4.6%` unconfirmed).
2. **Uniform Two-Way CI Standard Applied to Every Predictor:**
   * **`few_prompt_pair_cal` vs. `shrunken_sum`:** **`two_way_confirmed` on all 4 real-edit arms** (`Arm 8: +26.3%`, `Arm 9: +22.5%`, `Arm 11: +18.2%`, `Arm 12: +17.6%`), and **`pair_only_edit_unconfirmed`** on both Goodfire community arms (`Arm 7: +19.1%`, edit `[-12.5%, +49.4%]`; `Arm 10: +0.6%`, edit `[-0.1%, +1.2%]`).
   * **`second_order_grad` vs. `shrunken_sum`:** `two_way_confirmed` on steering Arms 9 (`+11.4%`, though `+3.8%` null vs add) & 12 (`+12.0%`, `+14.2%` vs add pair `[+3.4%, +23.4%]` edit `[-5.5%, +29.2%]`), `pair_only_edit_unconfirmed` on Arm 7 disjoint (`+9.5%`) & Arm 11 LoRA (`+11.5%`).
3. **Two-Stage Collision-Triage Pipeline (`Shrunken Sum` Orders With 0 Joint Runs → `4-Prompt` Confirms):**
   * The `4-prompt` trial requires probing **all `N` pairs upfront** and is reported strictly as a reference measurement, not "pairs tried."
   * At **`τ = 0.10`** in the sparse Goodfire neuron-community arms: **Arm 7 (`11/12` collisions of `280` pairs):** `shrunken_sum` finds them in its first **`{t7_10['by_predictor']['shrunken_sum']['pairs_tried_for_90pct']}/280` (`12.1%`)** pairs (vs `{t7_10['random_order_expected_pairs']:.1f}` random, `{t7_10['by_predictor']['additive']['pairs_tried_for_90pct']}` solo) — **`34` confirmation checks instead of `280`**. **Arm 10 Fresh Pre-Reg (`3/3` collisions of `280` pairs):** `shrunken_sum` finds them in its first **`{t10_10['by_predictor']['shrunken_sum']['pairs_tried_for_90pct']}/280` (`1.1%`)** pairs (vs `{t10_10['random_order_expected_pairs']:.1f}` random, `{t10_10['by_predictor']['additive']['pairs_tried_for_90pct']}` solo; small `n = 3` positive set). Savings are modest or absent in denser/smaller real-edit arms (`30–50` of `45–60`) and at `τ = 0.05`.
4. **Detection vs. Coverage, Context Shift & Steering Drift Replication:**
   * Arm 7 `80.5%` is tail interval coverage, *not* detection; top-`128` detection is **`40/128` map vs. `44/128` shuffled and `58/128` 4-prompt**.
   * Norm-matched random steering drift replicates across disjoint layers: **`{st9['random_norm_matched_mean_off_target_abs']:.3f}` vs `{st9['contrastive_mean_off_target_abs']:.3f}` (~65%, Arm 9)** and **`{st12['random_norm_matched_mean_off_target_abs']:.3f}` vs `{st12['contrastive_mean_off_target_abs']:.3f}` (~70%, Arm 12)**.
   * Goodfire `×32` controls: **`90/90`** author corpus slices vs **`{s['n20_sup']}/20`** counterexamples (`{s['n20_con']}/20` contradicted) and **`0/10`** synthetic templates.
5. **Target Venue (`TMLR`) & Related Work Verified Against Full Papers:**
   * Positioned directly from full PDFs of **Ma, Mei & Sala (`arXiv:2610.21261v2`)**, **Vaidyanathan et al. (`arXiv:2606.27510v2`, NeurIPS 2026)**, **Malla, Choi & Choi (`arXiv:2609.06951v4`)**, and **Kolbeinsson et al. (`arXiv:2407.06483v2`, ICLR 2025; `417` sequential compositions)**. Targeted for **TMLR** (with double-blind anonymized repo export and AI-tool use disclosure). `27B–70B` runs remain on hold until 8B baselines settle.
"""


def build_html(s: dict[str, Any]) -> str:
    leg = s["leg"]
    f05, la, lb = s["f05"], s["la"], s["lb"]
    s10, s11, s12 = s["s10"], s["s11"], s["s12"]
    st9, st12 = s["steer9_chk"], s["steer12_chk"]

    fig9_uri = _img_data_uri(FIGURES_DIR / "fig9_followup_tail_and_baselines.png")
    fig7_uri = _img_data_uri(FIGURES_DIR / "fig7_qwen3_native_vs_aspd.png")

    def _lrow(arm: str, tier: str, d: dict[str, Any], sk: str, status: str) -> str:
        r = d["rescored"]
        ph = d["posthoc_shrunken"]
        m_st = r["models"][sk]
        return (
            f"<tr><td><strong>{arm}</strong></td><td>{tier}</td>"
            f"<td>{r['n_unique_pairs_scored']}/{d['n_total_pairs']} ({r['n_distinct_test_edits']}u)</td>"
            f"<td>{r['k_budget_positives']} ({r['n_unique_nonadd_pairs_gt_tau']}p)</td>"
            f"<td>{ph['shrunken_sum_mae']:.4f}*</td>"
            f"<td>{m_st['overall_mae']:.4f}</td>"
            f"<td>{ph['struct_pct_vs_shrunken']:+.1f}% (p[{ph['struct_vs_shrunken_pair_ci_low']:+.1f},{ph['struct_vs_shrunken_pair_ci_high']:+.1f}] e[{ph['struct_vs_shrunken_edit_ci_low']:+.1f},{ph['struct_vs_shrunken_edit_ci_high']:+.1f}])</td>"
            f"<td>{status}</td></tr>"
        )

    def _nrow(arm: str, tier: str, sc: dict[str, Any], tot_p: int, status: str) -> str:
        ms = sc["models"]
        st_m = ms["map_structural"]
        return (
            f"<tr><td><strong>{arm}</strong></td><td>{tier}</td>"
            f"<td>{sc['n_unique_pairs_scored']}/{tot_p} ({sc['n_distinct_test_edits']}u)</td>"
            f"<td>{sc['k_budget_positives']} ({sc['n_unique_nonadd_pairs_gt_tau']}p)</td>"
            f"<td>{ms['shrunken_sum']['overall_mae']:.4f}</td>"
            f"<td>{st_m['overall_mae']:.4f}</td>"
            f"<td>{st_m['mae_reduction_pct_vs_shrunken']:+.1f}% (p[{st_m['mae_reduction_vs_shrunken_ci_low']:+.1f},{st_m['mae_reduction_vs_shrunken_ci_high']:+.1f}] e[{st_m['mae_reduction_vs_shrunken_edit_ci_low']:+.1f},{st_m['mae_reduction_vs_shrunken_edit_ci_high']:+.1f}])</td>"
            f"<td>{status}</td></tr>"
        )

    def _trow(lbl: str, t: dict[str, Any]) -> str:
        bp = t["by_predictor"]
        n_p = t["n_total_pairs"]
        ts = t["two_stage_shrunken_then_4prompt"]
        return (
            f"<tr><td><strong>{lbl}</strong></td>"
            f"<td>{t['n_colliding_pairs']}/{n_p} ({t['target_90pct_pairs']})</td>"
            f"<td>{t['random_order_expected_pairs']:.1f} ({t['random_order_pct_pairs']:.0f}%)</td>"
            f"<td>{bp['additive']['pairs_tried_for_90pct']}</td>"
            f"<td><strong>{bp['shrunken_sum']['pairs_tried_for_90pct']}</strong></td>"
            f"<td>{bp['map_structural']['pairs_tried_for_90pct']}</td>"
            f"<td><strong>{ts['stage1_4prompt_checks']}/{n_p}</strong> ({ts['pct_4prompt_checks_saved']:.0f}% saved)</td>"
            f"<td>{bp['few_prompt_pair_cal']['pairs_tried_for_90pct']} <em>(all {n_p})</em></td></tr>"
        )

    rows_html = "".join(
        [
            _lrow("1. Llama 36p", "Local", leg["llama_goodfire_36pair"], "map_structural", "Null vs shrk"),
            _lrow("2. Llama 320p", "Local", leg["llama_full100_320pair"], "map_structural", "Unconfirmed"),
            _lrow("3. GPT-2 ASPD", "Local", leg["gpt2_aspd_24pair"], "aspd_structural", "Small-n overfit"),
            _lrow("4. Qwen ASPD", "Local", leg["qwen3_by_rep"]["aspd_oproj"], "subspace_structural", "Unconfirmed"),
            _lrow("5. Qwen Nat o_proj", "Local", leg["qwen3_by_rep"]["native_oproj"], "subspace_structural", "Null (shrk≈shuf)"),
            _lrow("6. Qwen Nat MLP", "Local", leg["qwen3_by_rep"]["native_mlp"], "subspace_structural", "Near-additive"),
            _nrow("7. Llama Tail", f"Repro", f05, 560, "Null; 40/128 vs 44 shuf; Cal* p-only"),
            _nrow("8. Llama LoRA", f"Repro", la, 91, "Null; Cal* 2-way (+26.3%)"),
            _nrow("9. Steering", f"Repro", lb, 91, "Geom −24%; Grad/Cal 2-way vs shrk"),
            _nrow("10. Fresh Tail", f"<strong>Pre-reg</strong>", s10, 560, "Unconf.; Cal* p-only (+0.6%)"),
            _nrow("11. Fresh LoRA", f"<strong>Pre-reg</strong>", s11, 120, "<strong>2-way loss (−10.2%)</strong>; Cal 2-way"),
            _nrow("12. Fresh Steer", f"<strong>Pre-reg</strong>", s12, 120, "Unconf.; Grad/Cal 2-way"),
        ]
    )

    triage_html = "".join(
        [
            _trow("Arm 7 Tail τ=0.10 [repro]", f05["collision_triage"]["tau_0.10"]),
            _trow("Arm 10 Fresh τ=0.10 [pre-reg]", s10["collision_triage"]["tau_0.10"]),
            _trow("Arm 8 LoRA τ=0.10 [repro]", la["collision_triage"]["tau_0.10"]),
            _trow("Arm 11 LoRA τ=0.10 [pre-reg]", s11["collision_triage"]["tau_0.10"]),
            _trow("Arm 9 Steer τ=0.10 [repro]", lb["collision_triage"]["tau_0.10"]),
            _trow("Arm 12 Steer τ=0.10 [pre-reg]", s12["collision_triage"]["tau_0.10"]),
            _trow("Arm 7 Tail τ=0.05 [repro]", f05["collision_triage"]["tau_0.05"]),
            _trow("Arm 10 Fresh τ=0.05 [pre-reg]", s10["collision_triage"]["tau_0.05"]),
        ]
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Static Structural Maps vs. Marginal Saturation and Two-Stage Triage (12 Sealed Arms)</title>
<style>
  @page {{ size: letter; margin: 0.30in 0.42in; }}
  * {{ box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #1A242B; margin: 0; font-size: 8.2pt; line-height: 1.26; }}
  .page {{ width: 100%; page-break-after: always; }}
  .page:last-child {{ page-break-after: auto; }}
  .top-rule {{ width: 34px; height: 4px; background: #0F6B5D; margin-bottom: 3px; }}
  .kicker-row {{ display: flex; justify-content: space-between; font-size: 6.9pt; font-weight: 700; letter-spacing: 0.08em; color: #0F6B5D; text-transform: uppercase; margin-bottom: 3px; }}
  h1 {{ font-family: Georgia, "Times New Roman", serif; font-size: 14.3pt; line-height: 1.14; margin: 0 0 3px 0; color: #111B21; }}
  .subtitle {{ font-size: 8.15pt; color: #3B4954; margin: 0 0 4px 0; }}
  h2 {{ font-family: Georgia, "Times New Roman", serif; font-size: 9.7pt; color: #111B21; margin: 5px 0 2.5px 0; border-bottom: 1px solid #DCE5E5; padding-bottom: 1.5px; }}
  .kpi-strip {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 5px; margin: 4px 0 5px 0; }}
  .kpi {{ background: #F1F6F5; border-left: 3px solid #0F6B5D; padding: 4px 6px; }}
  .kpi .num {{ font-size: 10.3pt; font-weight: 700; color: #0F6B5D; line-height: 1.12; }}
  .kpi .lbl {{ font-size: 6.65pt; color: #465563; margin-top: 1.5px; }}
  .callout {{ background: #F4F8F7; border-left: 3.5px solid #0F6B5D; padding: 4.5px 7px; margin: 3.5px 0; font-size: 7.45pt; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 6.35pt; margin: 2.5px 0 4px 0; }}
  th {{ background: #EBF2F1; color: #13352F; text-align: left; padding: 2.5px 3.5px; font-weight: 700; border-bottom: 1.5px solid #0F6B5D; }}
  td {{ padding: 2.1px 3.5px; border-bottom: 1px solid #E2E9EA; vertical-align: top; }}
  .fig-box {{ margin: 2.5px 0; text-align: center; }}
  .fig-box img {{ width: 100%; max-height: 2.18in; object-fit: contain; border: 1px solid #E2E9EA; border-radius: 3px; }}
  .fig-box-p2 img {{ width: 100%; max-height: 1.38in; object-fit: contain; border: 1px solid #E2E9EA; border-radius: 3px; }}
  .caption {{ font-size: 6.85pt; color: #4E5D68; text-align: left; margin-top: 1.5px; }}
  .lit-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 4.5px; margin: 3px 0 4px 0; }}
  .lit-card {{ background: #F8FAFA; border: 1px solid #DCE5E5; border-left: 3px solid #0F6B5D; padding: 3.5px 6px; font-size: 7.0pt; }}
  .lit-card strong {{ color: #0F6B5D; }}
  .footer {{ margin-top: 4px; padding-top: 2.5px; border-top: 1px solid #DCE5E5; display: flex; justify-content: space-between; font-size: 6.6pt; color: #5C6B75; letter-spacing: 0.04em; text-transform: uppercase; }}
</style>
</head>
<body>

<div class="page">
  <div class="top-rule"></div>
  <div class="kicker-row">
    <span>Fresh Public Pre-Reg ({s['fresh_sha']}) · Repro ({s['repro_sha']}) · 8B Empirical Study</span>
    <span>01 / Complete 12-Arm Scorecard (Three Tiers)</span>
  </div>
  <h1>Static Structural Maps Go 0 for 3 Pre-Registered (0/12 Confirmed) vs. Shrinkage</h1>
  <p class="subtitle">
    Across <strong>{s['n_test_pairs_total']:,} held-out test pairs / {s['n_all_pairs_total']:,} total pairs ({s['n_rows_total']:,} test rows)</strong>, static maps fail to beat marginal saturation (<code>shrunken_sum</code>) under a uniform <strong>two-way (<code>Pair</code> &amp; <code>Edit</code>) 95% CI rule</strong>—including <strong>3 brand-new disjoint arms pre-registered publicly on GitHub</strong> before reveal.
  </p>

  <div class="kpi-strip">
    <div class="kpi">
      <div class="num">0 / 3 (0 / 12)</div>
      <div class="lbl">Fresh pre-reg wins (10–12) &amp; all 12 arms confirmed vs. shrunken sum</div>
    </div>
    <div class="kpi">
      <div class="num">34 &amp; 3 / 280</div>
      <div class="lbl">Two-stage checks (shrunken → 4-prompt) at τ=0.10 (vs 238 &amp; 211 rand)</div>
    </div>
    <div class="kpi">
      <div class="num">40/128 vs. 80.5%</div>
      <div class="lbl">Arm 7 top-128 detection (shuf 44/128) vs. conformal PI95 coverage</div>
    </div>
    <div class="kpi">
      <div class="num">90/90 vs. 0/10</div>
      <div class="lbl">Goodfire corpus slices vs. synthetic drills (11/20 counterexamples)</div>
    </div>
  </div>

  <h2>1. Complete 12-Arm Scorecard (<code>*</code> Post-Hoc 1–6; <code>p</code> Pair CI &amp; <code>e</code> Edit-Unit CI vs. Shrunken Sum)</h2>
  <table>
    <thead>
      <tr>
        <th>Arm</th><th>Tier</th><th>Test/Tot (Units)</th><th>Tail &gt;0.05</th><th>Shrk MAE</th><th>Struct MAE</th><th>Struct vs. Shrk (p · e 95% CI)</th><th>Uniform Status</th>
      </tr>
    </thead>
    <tbody>{rows_html}</tbody>
  </table>
  <p style="margin:0 0 3px 0; font-size:6.5pt; color:#4E5D68;">
    <strong>Verification tiers:</strong> <em>Local</em> (Arms 1–6): locally sealed pre-reveal, shrinkage post-hoc. <em>Repro</em> (Arms 7–9): locally sealed pre-reveal, hashes published (<code>{s['repro_sha']}</code>) &amp; reproduced cleanly (<code>d70a100</code>). <em>Pre-reg</em> (Arms 10–12): 100% disjoint fresh prompts/pairs, hashes pushed publicly (<code>{s['fresh_sha']}</code>) <em>before</em> held-out <code>eval_20</code> ran once. <strong>Uniform two-way rule:</strong> <code>Cal*</code> (<code>few_prompt_pair_cal</code>, all N pairs probed upfront) is 2-way confirmed on all 4 real-edit arms (8, 9, 11, 12) and <em>pair-only / edit-unconfirmed</em> on both community arms (7: +19.1%, e[−12.5,+49.4]; 10: +0.6%, e[−0.1,+1.2]).
  </p>

  <h2>2. 12-Arm Scorecard, Arm 7 Tail Detection &amp; Unclipped Margins vs. Shrunken Sum</h2>
  <div class="fig-box">
    <img src="{fig9_uri}" alt="12-Arm Scorecard and Follow-Up Baselines" />
    <div class="caption">
      <strong>Figure 1.</strong> (A) All 12 arms ({s['n_test_pairs_total']:,} test pairs) across local, reproducibility, and fresh pre-registered tiers. (B) On Arm 7 (128 tail rows), <code>map_structural</code> detects 40/128 collisions vs. 44/128 shuffled and 58/128 4-prompt reference, despite 80.5% conformal PI95 coverage. (C) Unclipped margins vs. <code>shrunken_sum</code>: Arm 7 overlap <code>second_order_grad</code> (−65.8%) and fresh pre-registered Arm 11 LoRA <code>map_structural</code> (−10.2%, two-way loss).
    </div>
  </div>

  <div class="footer">
    <span>Mapping Model Behavior · GitHub Pre-Reg {s['fresh_sha']} · Repro {s['repro_sha']}</span>
    <span>Page 1 / 2</span>
  </div>
</div>

<div class="page">
  <div class="top-rule"></div>
  <div class="kicker-row">
    <span>Two-Stage Pipeline · Full-Paper Related Work · TMLR Target</span>
    <span>02 / Triage, Context Shift &amp; Literature</span>
  </div>
  <h1>Two-Stage Triage Pipeline, Feature Selectivity &amp; Full-Paper Positioning</h1>

  <h2>3. Two-Stage Collision Triage: <code>Shrunken Sum</code> Orders (0 Joint Runs) → <code>4-Prompt</code> Confirms</h2>
  <table>
    <thead>
      <tr><th>Arm &amp; Threshold</th><th>Colliding (90%)</th><th>Random E[n]</th><th>Solo Size</th><th>Shrunken</th><th>Map</th><th>Two-Stage (Shrk→4p)</th><th>4-Prompt Ref*</th></tr>
    </thead>
    <tbody>{triage_html}</tbody>
  </table>
  <p style="margin:0 0 3px 0; font-size:6.55pt; color:#4E5D68;">
    <em>4-Prompt Ref*</em> already probes <strong>all N pairs upfront</strong> on 4 prompts and is <strong>not</strong> "pairs tried." Strong zero-joint-run savings occur in the sparse Goodfire neuron-community <code>τ=0.10</code> rows—<strong>Arm 7 (34 vs 280; 237.8 rand)</strong> and <strong>Arm 10 Fresh Pre-Reg (3 vs 280; 210.8 rand; small n=3)</strong>—while denser/smaller real-edit arms and <code>τ=0.05</code> show modest or absent savings (e.g., Arm 12 steering <code>τ=0.10</code>: solo 26 vs shrunken 33).
  </p>

  <div class="fig-box fig-box-p2">
    <img src="{fig7_uri}" alt="Qwen3 Native vs ASPD and Role Tracking" />
    <div class="caption">
      <strong>Figure 2.</strong> 2×2 role tracking separates GPT-2 Small (3.1%) from 8B models (76%–88%), while Qwen3 Layer-17 ASPD <code>o_proj</code> bleeds across all 32 heads (−4.21 vs. −0.16 isolated). Post-hoc <code>shrunken_sum</code> shrinks Qwen3 ASPD to an unconfirmed +5.2% (pair CI [−1.9%, +10.6%]) and explains Qwen3 <code>native_oproj</code> (+21.5% vs. +12.5% shuffled).
    </div>
  </div>

  <div class="callout">
    <strong>Context Shift &amp; Steering Drift Replication:</strong> Goodfire <code>×32</code> controls pass <strong>90/90</strong> on authors' corpus slices vs. <strong>{s['n20_sup']}/20</strong> counterexamples (<strong>{s['n20_con']}/20</strong> contradicted) and <strong>0/10</strong> synthetic drills. Random norm-matched steering drift replicates on disjoint layers: <strong>{st9['random_norm_matched_mean_off_target_abs']:.3f} vs. {st9['contrastive_mean_off_target_abs']:.3f} (~65%, Arm 9 L12/L20)</strong> and <strong>{st12['random_norm_matched_mean_off_target_abs']:.3f} vs. {st12['contrastive_mean_off_target_abs']:.3f} (~70%, Arm 12 L10/L14/L18)</strong>.
  </div>

  <h2>4. Related Work (Verified Against Full Papers) &amp; TMLR Submission Note</h2>
  <div class="lit-grid">
    <div class="lit-card">
      <strong>Ma, Mei &amp; Sala (arXiv:2610.21261v2):</strong> Measure <code>SAR</code> over top-16 SAE features using <strong>384</strong> coalitions/prompt (256 fit/128 eval; 137 pairwise coeffs) and <strong>1,024</strong> CorrSteer coalitions on MMLU-Pro (0.5874→0.7790). <code>SAR_1</code> is uncorrelated with <code>FVU_x</code> (−0.114 to +0.028). Their pairwise gains fit to <em>hundreds of observed joint runs</em>, motivating our two-stage pipeline.
    </div>
    <div class="lit-card">
      <strong>Vaidyanathan et al. (arXiv:2606.27510v2, NeurIPS 2026):</strong> Derive <code>NIE = PIE + INT</code> and <code>INT = δ_M^T H̄ δ_B</code> (<code>|INT|&lt;1e-5</code> on 99/129 Tracr programs) plus multi-mediator <code>xINT</code> (144-head IOI knockout 3.68 vs 4.75 circuit), explaining why norm-product shrinkage helps and why clean-origin <code>second_order_grad</code> fails under saturation.
    </div>
    <div class="lit-card">
      <strong>Malla, Choi &amp; Choi (arXiv:2609.06951v4):</strong> Leave-one-behavior-out CV on 380 ordered pairs across 10 instruct &amp; 4 base models yields held-out <code>R²≤0.15</code> (all probes/cones); 0.68 norm share is antisymmetric; random pushes hit ρ=0.90 on Qwen2.5-7B vs 0.36–0.51 on Llama-3.1-8B. Our base-model Arms 9 &amp; 12 replicate geometric failure &amp; 65–70% random drift.
    </div>
    <div class="lit-card">
      <strong>Kolbeinsson et al. (arXiv:2407.06483v2, ICLR 2025):</strong> Study <strong>417 sequential compositions</strong> across 10 editing/compression/unlearning methods on 3 models; LoRA composes poorly (4 wins vs 14 MEMIT) and aggregate MMLU masks failures. Our 12-arm study adds micro-level baselines (<code>shrunken_sum</code> triage + 4-prompt confirmation).
    </div>
  </div>
  <p style="margin: 2px 0 0 0; font-size: 6.95pt; color:#3B4954;">
    <strong>TMLR &amp; Scale-Up Note:</strong> Prepared for <strong>TMLR</strong> (double-blind anonymized repo export &amp; transparent AI-tool use disclosure: AI assisted code scaffolding, auditing, literature cross-checking, and editing; all metrics derive deterministically from saved artifacts). <code>27B–70B</code> runs remain on hold until 8B baselines settle, targeting cataloged models (<code>Gemma-2-27B</code> Gemma Scope or cataloged <code>Llama-3.3-70B</code>).
  </p>

  <div class="footer">
    <span>Mapping Model Behavior · Full Record in RESULTS.md &amp; PREREGISTERED_FRESH_HASHES.json</span>
    <span>Page 2 / 2</span>
  </div>
</div>

</body>
</html>
"""


def main() -> None:
    ensure_dirs()
    out_dir = RESULTS_DIR / "university_brief"
    out_dir.mkdir(parents=True, exist_ok=True)

    llama_data = json.loads((LLAMA_RESULTS_DIR / "llama_goodfire_study.json").read_text(encoding="utf-8"))
    llama100_data = json.loads((LLAMA_RESULTS_DIR / "llama_full100_320pairs.json").read_text(encoding="utf-8"))
    followup_data = json.loads((LLAMA_RESULTS_DIR / "llama_followup_tail_and_baselines.json").read_text(encoding="utf-8"))
    real_edits_data = json.loads((LLAMA_REAL_EDITS_DIR / "llama_real_edits_study.json").read_text(encoding="utf-8"))
    fresh_tail_data = json.loads((LLAMA_RESULTS_DIR / "llama_fresh_prereg_tail.json").read_text(encoding="utf-8"))
    fresh_re_data = json.loads((LLAMA_REAL_EDITS_DIR / "llama_fresh_prereg_real_edits.json").read_text(encoding="utf-8"))

    summary = _collect_summary(llama_data, llama100_data, followup_data, real_edits_data, fresh_tail_data, fresh_re_data)

    md_path = ROOT_DIR / "UNIVERSITY_BRIEF.md"
    md_path.write_text(build_markdown(summary), encoding="utf-8")

    html_path = out_dir / "preliminary_results_university_review.html"
    html_path.write_text(build_html(summary), encoding="utf-8")

    pdf_path = out_dir / "preliminary_results_university_review.pdf"
    cmd = [
        "chromium",
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not pdf_path.exists():
        raise RuntimeError(f"Chromium PDF render failed ({res.returncode}): {res.stderr}")

    print("Generated:", md_path)
    print("Generated:", html_path)
    print("Generated:", pdf_path, f"({pdf_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
