"""Generate UNIVERSITY_BRIEF.md and a 2-page technical brief framed as a sealed negative result on static maps."""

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
    qwen_data: dict[str, Any],
    followup_data: dict[str, Any],
    real_edits_data: dict[str, Any],
) -> dict[str, Any]:
    leg = followup_data["legacy_shrinkage_and_tail_audits"]
    f05 = followup_data["scores_tau_0.05"]
    f10 = followup_data["scores_tau_0.10"]
    f_str = followup_data["scores_by_stratum_tau_0.05"]
    la = real_edits_data["arm_a_lora_r4"]["scores_tau_0.05"]
    lb = real_edits_data["arm_b_steering"]["scores_tau_0.05"]
    steer_chk = real_edits_data["arm_b_steering"]["arxiv_2609_06951_random_vs_contrastive"]
    prereg = followup_data.get("preregistration", {})

    ll_20 = llama_data["exp_3a_20group_validation"]["ledger"]
    n20_sup = sum(1 for r in ll_20 if "supported" in r["status"])
    n20_orth = sum(1 for r in ll_20 if r["status"] == "orthographic_shortcut")
    n20_con = sum(1 for r in ll_20 if r["status"] == "contradicted")

    v100 = llama100_data["part_2a_100group_validation"]
    n_test_pairs_total = (
        leg["gpt2_aspd_24pair"]["rescored"]["n_unique_pairs_scored"]
        + leg["llama_goodfire_36pair"]["rescored"]["n_unique_pairs_scored"]
        + leg["llama_full100_320pair"]["rescored"]["n_unique_pairs_scored"]
        + sum(leg["qwen3_by_rep"][r]["rescored"]["n_unique_pairs_scored"] for r in ("aspd_oproj", "native_oproj", "native_mlp"))
        + f05["n_unique_pairs_scored"]
        + la["n_unique_pairs_scored"]
        + lb["n_unique_pairs_scored"]
    )
    n_all_pairs_total = (
        leg["gpt2_aspd_24pair"]["n_total_pairs"]
        + leg["llama_goodfire_36pair"]["n_total_pairs"]
        + leg["llama_full100_320pair"]["n_total_pairs"]
        + sum(leg["qwen3_by_rep"][r]["n_total_pairs"] for r in ("aspd_oproj", "native_oproj", "native_mlp"))
        + followup_data["n_pairs_total"]
        + 91
        + 91
    )
    n_rows_total = (
        leg["gpt2_aspd_24pair"]["rescored"]["n_scored"]
        + leg["llama_goodfire_36pair"]["rescored"]["n_scored"]
        + leg["llama_full100_320pair"]["rescored"]["n_scored"]
        + sum(leg["qwen3_by_rep"][r]["rescored"]["n_scored"] for r in ("aspd_oproj", "native_oproj", "native_mlp"))
        + f05["n_scored"]
        + la["n_scored"]
        + lb["n_scored"]
    )

    return {
        "leg": leg,
        "f05": f05,
        "f10": f10,
        "f_str": f_str,
        "la": la,
        "lb": lb,
        "steer_chk": steer_chk,
        "v100": v100,
        "n20_sup": n20_sup,
        "n20_orth": n20_orth,
        "n20_con": n20_con,
        "n_test_pairs_total": n_test_pairs_total,
        "n_all_pairs_total": n_all_pairs_total,
        "n_rows_total": n_rows_total,
        "prereg_sha": prereg.get("preregistered_git_commit", "local")[:10],
        "gh_url": prereg.get("github_remote_url", "https://github.com/XxCotHGxX/mapping-model-behavior").replace(".git", ""),
    }


def build_markdown(s: dict[str, Any]) -> str:
    leg = s["leg"]
    f05 = s["f05"]
    f_str = s["f_str"]
    la = s["la"]
    lb = s["lb"]
    st = s["steer_chk"]
    t7_10 = f05["collision_triage"]["tau_0.10"]
    t8_10 = la["collision_triage"]["tau_0.10"]
    t9_10 = lb["collision_triage"]["tau_0.10"]

    return rf"""# Empirical Technical Brief: A Sealed Negative Result on Static Structural Maps for Predicting AI Edit Interactions

**Prepared by:** Michael Hernandez · **Hardware:** 1× NVIDIA GeForce RTX 5090 (32 GB VRAM) · **Public Pre-Registration:** `{s['gh_url']}` (commit `{s['prereg_sha']}`)

## Executive Summary (0 for 3 Sealed vs. `shrunken_sum`; 0 for 6 Confirmed Over Post-Hoc `shrunken_sum`)

Across **9 SHA-256 pre-reveal sealed arms** spanning **`{s['n_test_pairs_total']}` held-out test pairs / `{s['n_all_pairs_total']:,}` total pairs (`{s['n_rows_total']:,}` test rows)** on `Llama-3.1-8B`, `Qwen3-8B`, and `GPT-2 Small`, static map/subspace structure does **not** consistently outperform a non-structural marginal saturation rule (`shrunken_sum`)—while a lightweight **4-prompt empirical trial (`few_prompt_pair_cal`)** emerges as the practical reference baseline everything else is chasing:

1. **0 for 3 on Pre-Sealed Arms 7–9 (Run From Clean GitHub-Pushed Checkout `{s['prereg_sha']}`):**
   * **Arm 7 (`Llama-3.1` 220-community tail, `280/560` pairs spanning `175` communities, `5,040` rows, `128` tail `>0.05` across `94` pairs):** `map_structural` (`0.0159`) trails pre-sealed `shrunken_sum` (`0.0156`, **`-2.0%`**, pair 95% CI `[-5.6%, +1.4%]`, edit 95% CI `[-10.7%, +3.0%]`). `80.5%` (`103/128`) is tail **interval coverage**, *not* detection; on top-`128` detection, `map_structural` finds **`40/128` (`31.2%`)**, trailing `shuffled_control` (`44/128`, `34.4%`) and `shrunken_sum` (`43/128`, `33.6%`), while `few_prompt_pair_cal` finds **`58/128` (`45.3%`; `25/25` at `K=25`)**.
   * **Arm 8 (`Llama-3.1` Rank-4 LoRA, `45/91` pairs spanning `14` adapters, `540` rows, `144` tail across `41` pairs):** `map_structural` (`0.0631`, `+35.5%` vs add) ties `shrunken_sum` (`0.0621`, `+36.5%`; margin `-1.5%`, pair `[-11.2%, +6.5%]`, edit `[-20.1%, +12.5%]`), while **`few_prompt_pair_cal` reaches `0.0458` (`+53.2%` vs add; `+26.3%` vs `shrunken_sum`, pair `[+17.7%, +33.8%]`, edit `[+7.3%, +41.5%]`)**.
   * **Arm 9 (`Llama-3.1` Contrastive Steering, `45/91` pairs spanning `14` vectors [`10` contrastive + `4` norm-matched random], `540` rows, `46` tail across `29` pairs):** Vector geometry loses `-23.9%` vs. simple addition (`0.0256` vs `0.0206`; `-14.1%` vs `shrunken_sum`, pair `[-32.2%, -1.1%]`, edit `[-45.1%, +3.4%]`). Against simple addition, `second_order_grad` is only **`+3.8%` (`[-6.9%, +13.6%]`, null)** even though it is `+11.4%` vs `shrunken_sum` (since `shrunken_sum` itself lost `-8.6%` to addition). Only **`few_prompt_pair_cal` (`0.0174`) beats simple addition (`+15.9%`, CI `[+7.3%, +23.0%]`)**.
2. **0 for 6 Unconfirmed on Legacy Arms 1–6 Once Post-Hoc `shrunken_sum` & Two-Way CIs Are Added:**
   * **Arm 2 (`Llama 320p`, `160/320` pairs, `96` communities):** `+6.1%` over post-hoc `shrunken_sum`, pair CI `[-3.1%, +15.8%]`, edit CI `[-5.3%, +24.5%]` — **unconfirmed**.
   * **Arm 4 (`Qwen3 ASPD`, `15/30` pairs, `9` test groups):** `+5.2%` over post-hoc `shrunken_sum`, pair CI `[-1.9%, +10.6%]`, edit CI `[-7.9%, +15.9%]` — **unconfirmed**.
   * Arms 1, 3, 5, 6: `-3.4%` (Llama 36p), `-26.0%` (GPT-2 small-`n` overfit, `-216.0%` vs add), `-13.5%` (Qwen Native `o_proj`), `-1.4%` (Qwen Native MLP, near-additive).
3. **Practical 90%-Collision Pair-Triage Benchmark (`τ = 0.10` Substantive Collisions):**
   * **Arm 7 (`12/280` colliding pairs, need `11`):** Solo magnitude (`additive`) needs **`{t7_10['by_predictor']['additive']['pairs_tried_for_90pct']}/280` (`{t7_10['by_predictor']['additive']['pct_pairs_tried_for_90pct']:.1f}%`)**; **`shrunken_sum` cuts this 6× to `{t7_10['by_predictor']['shrunken_sum']['pairs_tried_for_90pct']}/280` (`{t7_10['by_predictor']['shrunken_sum']['pct_pairs_tried_for_90pct']:.1f}%`)** (`map_structural` `{t7_10['by_predictor']['map_structural']['pairs_tried_for_90pct']}/280` = zero map advantage); **`few_prompt_pair_cal` drops it to `{t7_10['by_predictor']['few_prompt_pair_cal']['pairs_tried_for_90pct']}/280` (`{t7_10['by_predictor']['few_prompt_pair_cal']['pct_pairs_tried_for_90pct']:.1f}%`)**.
   * **Arm 8 LoRA (`30/45` colliding):** `shrunken_sum` `{t8_10['by_predictor']['shrunken_sum']['pairs_tried_for_90pct']}/45`, `few_prompt_pair_cal` **`{t8_10['by_predictor']['few_prompt_pair_cal']['pairs_tried_for_90pct']}/45` (`{t8_10['by_predictor']['few_prompt_pair_cal']['pct_pairs_tried_for_90pct']:.1f}%`)**. **Arm 9 Steering (`5/45` colliding):** `shrunken_sum` `{t9_10['by_predictor']['shrunken_sum']['pairs_tried_for_90pct']}/45`, `few_prompt_pair_cal` **`{t9_10['by_predictor']['few_prompt_pair_cal']['pairs_tried_for_90pct']}/45` (`{t9_10['by_predictor']['few_prompt_pair_cal']['pct_pairs_tried_for_90pct']:.1f}%`)**.
4. **Goodfire Context Shift & Literature Positioning (From Direct Abstracts):**
   * Goodfire `× 32` matched controls: **`90/90` passed on Goodfire's own held-out corpus slices** vs **`{s['n20_sup']}/20` on counterexamples** (`{s['n20_con']}/20` contradicted) and **`0/10` on generic synthetic templates**.
   * Positioned against **Ma, Mei & Sala (`arXiv:2610.21261v2`)** (whose pairwise SAE ranking gains rely on *observed subset responses*, analogous to empirical pair probing), **Vaidyanathan et al. (`arXiv:2606.27510v2`)** (`INT` vanishes only in affine regimes), **Malla, Choi & Choi (`arXiv:2609.06951v4`)** (LLM-judged open-ended instruction defaults vs. our base-model logit margins confirming geometry failure & random-steer drift `{st['random_norm_matched_mean_off_target_abs']:.3f}` vs `{st['contrastive_mean_off_target_abs']:.3f}`), and **Kolbeinsson et al. (`arXiv:2407.06483v2`, ICLR 2025)**.
   * **Scale-Up Held:** `27B–70B` runs remain on hold until these 8B baselines settle, targeting cataloged models (`Gemma-2-27B` Gemma Scope / cataloged `Llama-3.3-70B`) if resumed.
"""


def build_html(s: dict[str, Any]) -> str:
    leg = s["leg"]
    f05 = s["f05"]
    f_str = s["f_str"]
    la = s["la"]
    lb = s["lb"]
    st = s["steer_chk"]
    t7_10 = f05["collision_triage"]["tau_0.10"]
    t8_10 = la["collision_triage"]["tau_0.10"]
    t9_10 = lb["collision_triage"]["tau_0.10"]

    fig9_uri = _img_data_uri(FIGURES_DIR / "fig9_followup_tail_and_baselines.png")
    fig7_uri = _img_data_uri(FIGURES_DIR / "fig7_qwen3_native_vs_aspd.png")

    def _lrow(arm: str, d: dict[str, Any], sk: str, status: str) -> str:
        r = d["rescored"]
        ph = d["posthoc_shrunken"]
        m_st = r["models"][sk]
        k = r["k_budget_positives"]
        return (
            f"<tr><td><strong>{arm}</strong></td>"
            f"<td>{r['n_unique_pairs_scored']}/{d['n_total_pairs']} ({r['n_distinct_test_edits']}u)</td>"
            f"<td>{k} ({r['n_unique_nonadd_pairs_gt_tau']}p)</td>"
            f"<td>{r['models']['additive']['overall_mae']:.4f}</td>"
            f"<td>{ph['shrunken_sum_mae']:.4f}* ({ph['mae_reduction_pct_vs_additive']:+.1f}%)</td>"
            f"<td>{m_st['overall_mae']:.4f} ({m_st['mae_reduction_pct_vs_additive']:+.1f}%)</td>"
            f"<td>{ph['struct_pct_vs_shrunken']:+.1f}% (p [{ph['struct_vs_shrunken_pair_ci_low']:+.1f},{ph['struct_vs_shrunken_pair_ci_high']:+.1f}] · e [{ph['struct_vs_shrunken_edit_ci_low']:+.1f},{ph['struct_vs_shrunken_edit_ci_high']:+.1f}])</td>"
            f"<td>{m_st['tail_hits_at_k']}/{k}</td>"
            f"<td>{status}</td></tr>"
        )

    def _nrow(arm: str, sc: dict[str, Any], tot_p: int, status: str) -> str:
        ms = sc["models"]
        st_m = ms["map_structural"]
        k = sc["k_budget_positives"]
        return (
            f"<tr><td><strong>{arm}</strong></td>"
            f"<td>{sc['n_unique_pairs_scored']}/{tot_p} ({sc['n_distinct_test_edits']}u)</td>"
            f"<td>{k} ({sc['n_unique_nonadd_pairs_gt_tau']}p)</td>"
            f"<td>{ms['additive']['overall_mae']:.4f}</td>"
            f"<td>{ms['shrunken_sum']['overall_mae']:.4f} ({ms['shrunken_sum']['mae_reduction_pct_vs_additive']:+.1f}%)</td>"
            f"<td>{st_m['overall_mae']:.4f} ({st_m['mae_reduction_pct_vs_additive']:+.1f}%)</td>"
            f"<td>{st_m['mae_reduction_pct_vs_shrunken']:+.1f}% (p [{st_m['mae_reduction_vs_shrunken_ci_low']:+.1f},{st_m['mae_reduction_vs_shrunken_ci_high']:+.1f}] · e [{st_m['mae_reduction_vs_shrunken_edit_ci_low']:+.1f},{st_m['mae_reduction_vs_shrunken_edit_ci_high']:+.1f}])</td>"
            f"<td>Map {st_m['tail_hits_at_k']}/{k} · Cal {ms['few_prompt_pair_cal']['tail_hits_at_k']}/{k}</td>"
            f"<td>{status}</td></tr>"
        )

    rows_html = "".join(
        [
            _lrow("1. Llama 36p", leg["llama_goodfire_36pair"], "map_structural", "Null vs shrunken"),
            _lrow("2. Llama 320p", leg["llama_full100_320pair"], "map_structural", "Unconfirmed (CIs cross 0)"),
            _lrow("3. GPT-2 ASPD", leg["gpt2_aspd_24pair"], "aspd_structural", "Small-n overfit (-216%)"),
            _lrow("4. Qwen ASPD", leg["qwen3_by_rep"]["aspd_oproj"], "subspace_structural", "Unconfirmed (CIs cross 0)"),
            _lrow("5. Qwen Nat o_proj", leg["qwen3_by_rep"]["native_oproj"], "subspace_structural", "Null (shrk explains shuf)"),
            _lrow("6. Qwen Nat MLP", leg["qwen3_by_rep"]["native_mlp"], "subspace_structural", "Near-additive"),
            _nrow("7. Llama Tail", f05, 560, "Null; Shuf 44>40; 4-Prompt wins"),
            _nrow("8. Llama LoRA", la, 91, "Null; 4-Prompt +26.3% vs shrk"),
            _nrow("9. Steering", lb, 91, "Geom -24%; Grad +3.8% add; Cal wins"),
        ]
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>A Sealed Negative Result on Static Structural Maps for Predicting AI Edit Interactions</title>
<style>
  @page {{ size: letter; margin: 0.34in 0.44in; }}
  * {{ box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #1A242B; margin: 0; font-size: 8.5pt; line-height: 1.30; }}
  .page {{ width: 100%; page-break-after: always; }}
  .page:last-child {{ page-break-after: auto; }}
  .top-rule {{ width: 34px; height: 4px; background: #0F6B5D; margin-bottom: 4px; }}
  .kicker-row {{ display: flex; justify-content: space-between; font-size: 7.1pt; font-weight: 700; letter-spacing: 0.08em; color: #0F6B5D; text-transform: uppercase; margin-bottom: 3px; }}
  h1 {{ font-family: Georgia, "Times New Roman", serif; font-size: 15.2pt; line-height: 1.15; margin: 0 0 3px 0; color: #111B21; }}
  .subtitle {{ font-size: 8.6pt; color: #3B4954; margin: 0 0 5px 0; }}
  h2 {{ font-family: Georgia, "Times New Roman", serif; font-size: 10.2pt; color: #111B21; margin: 6px 0 3px 0; border-bottom: 1px solid #DCE5E5; padding-bottom: 2px; }}
  .kpi-strip {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 5px; margin: 4px 0 6px 0; }}
  .kpi {{ background: #F1F6F5; border-left: 3px solid #0F6B5D; padding: 4.5px 6px; }}
  .kpi .num {{ font-size: 10.8pt; font-weight: 700; color: #0F6B5D; line-height: 1.12; }}
  .kpi .lbl {{ font-size: 6.95pt; color: #465563; margin-top: 1.5px; }}
  .callout {{ background: #F4F8F7; border-left: 3.5px solid #0F6B5D; padding: 5px 8px; margin: 4px 0; font-size: 8.0pt; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 6.85pt; margin: 3px 0 5px 0; }}
  th {{ background: #EBF2F1; color: #13352F; text-align: left; padding: 3px 4px; font-weight: 700; border-bottom: 1.5px solid #0F6B5D; }}
  td {{ padding: 2.8px 4px; border-bottom: 1px solid #E2E9EA; vertical-align: top; }}
  .fig-box {{ margin: 3px 0; text-align: center; }}
  .fig-box img {{ width: 100%; max-height: 2.12in; object-fit: contain; border: 1px solid #E2E9EA; border-radius: 3px; }}
  .fig-box-p2 img {{ width: 100%; max-height: 1.55in; object-fit: contain; border: 1px solid #E2E9EA; border-radius: 3px; }}
  .caption {{ font-size: 7.2pt; color: #4E5D68; text-align: left; margin-top: 2px; }}
  .lit-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 5px; margin: 4px 0 5px 0; }}
  .lit-card {{ background: #F8FAFA; border: 1px solid #DCE5E5; border-left: 3px solid #0F6B5D; padding: 4px 6.5px; font-size: 7.45pt; }}
  .lit-card strong {{ color: #0F6B5D; }}
  .footer {{ margin-top: 4px; padding-top: 3px; border-top: 1px solid #DCE5E5; display: flex; justify-content: space-between; font-size: 6.95pt; color: #5C6B75; letter-spacing: 0.04em; text-transform: uppercase; }}
  strong.teal {{ color: #0F6B5D; }}
</style>
</head>
<body>

<div class="page">
  <div class="top-rule"></div>
  <div class="kicker-row">
    <span>Pre-Registered GitHub Seal ({s['prereg_sha']}) · 8B Empirical Study</span>
    <span>01 / Complete 9-Arm Sealed Negative Result</span>
  </div>
  <h1>Static Structural Maps Are 0 for 3 vs. Pre-Sealed Shrinkage Across Edit Types</h1>
  <p class="subtitle">
    A SHA-256 pre-reveal study across <strong>{s['n_test_pairs_total']} test pairs / {s['n_all_pairs_total']:,} total pairs ({s['n_rows_total']:,} test rows)</strong>: non-structural marginal saturation explains static map "gains," while a <strong>4-prompt empirical trial</strong> sets the reference benchmark.
  </p>

  <div class="kpi-strip">
    <div class="kpi">
      <div class="num">0 / 3 (0 / 6)</div>
      <div class="lbl">Sealed static map wins vs. shrunken sum (Arms 7–9 &amp; unconfirmed 1–6)</div>
    </div>
    <div class="kpi">
      <div class="num">40/128 vs. 80.5%</div>
      <div class="lbl">Map top-K detection (shuf 44/128) vs. conformal tail PI95 coverage</div>
    </div>
    <div class="kpi">
      <div class="num">12/280 (4.3%)</div>
      <div class="lbl">Pairs tried via 4-prompt probe to catch ≥90% of τ&gt;0.10 collisions (vs 34/280 shrk)</div>
    </div>
    <div class="kpi">
      <div class="num">90/90 vs. 0/10</div>
      <div class="lbl">Goodfire corpus slices vs. generic synthetic drills (11/20 counterexamples)</div>
    </div>
  </div>

  <h2>1. Complete 9-Arm Scorecard With Two-Way Intervals (<code>Pair</code> &amp; <code>Edit</code> 95% CIs Over Shrinkage)</h2>
  <table>
    <thead>
      <tr>
        <th>Sealed Arm</th><th>Test/Tot Pairs (Units)</th><th>Tail &gt;0.05</th><th>Add MAE</th><th>Shrunken MAE</th><th>Struct MAE</th><th>Struct Margin vs. Shrk (Pair · Edit CI)</th><th>Top-K Det</th><th>Status</th>
      </tr>
    </thead>
    <tbody>{rows_html}</tbody>
  </table>

  <h2>2. 128-Row Tail, Non-Structural Shrinkage &amp; Unclipped Stratum Dissociation</h2>
  <div class="fig-box">
    <img src="{fig9_uri}" alt="9-Arm Scorecard and Follow-Up Baselines" />
    <div class="caption">
      <strong>Figure 1.</strong> (A) Across all 9 arms ({s['n_test_pairs_total']} test pairs), static structure matches or trails <code>shrunken_sum</code> on all 3 new sealed arms and is unconfirmed (two-way CIs cross 0) on Arms 2 &amp; 4. (B) On Arm 7 (128 tail rows / 94 pairs), <code>map_structural</code> finds <code>40/128</code> collisions vs. <code>44/128</code> shuffled and <code>58/128</code> 4-prompt trial, despite <code>80%</code> conformal PI95 coverage. (C) Unclipped margins over <code>shrunken_sum</code>: <code>second_order_grad</code> improves disjoint cross-layer pairs (<code>+9.5%</code> pair CI only) but overshoots overlapping pairs (<code>−65.8%</code>); on steering, it is <code>+11.4%</code> vs. shrunken yet only <code>+3.8%</code> vs. addition.
    </div>
  </div>

  <div class="footer">
    <span>Mapping Model Behavior · GitHub Pre-Reg Commit {s['prereg_sha']}</span>
    <span>Page 1 / 2</span>
  </div>
</div>

<div class="page">
  <div class="top-rule"></div>
  <div class="kicker-row">
    <span>Pre-Registered GitHub Seal ({s['prereg_sha']}) · Triage &amp; Literature</span>
    <span>02 / Collision Triage, Context Shift &amp; Papers</span>
  </div>
  <h1>90%-Collision Pair Triage, Feature Selectivity &amp; Literature Context</h1>

  <h2>3. Practical Benchmark: Pairs Tried to Catch ≥90% of Colliding Pairs (<code>τ = 0.10</code> Logits)</h2>
  <table>
    <thead>
      <tr><th>Arm (Test Pairs / Units)</th><th>Colliding Pairs (Need ≥90%)</th><th>Solo Magnitude (Add)</th><th>Shrunken Sum</th><th>Shuffled Ctrl</th><th>Map Structural</th><th>2nd-Order Grad</th><th>4-Prompt Trial</th></tr>
    </thead>
    <tbody>
      <tr><td><strong>Arm 7 Llama Tail</strong> (280p / 175u)</td><td>12/280 (need 11)</td><td>{t7_10['by_predictor']['additive']['pairs_tried_for_90pct']}/280 ({t7_10['by_predictor']['additive']['pct_pairs_tried_for_90pct']:.1f}%)</td><td>{t7_10['by_predictor']['shrunken_sum']['pairs_tried_for_90pct']}/280 ({t7_10['by_predictor']['shrunken_sum']['pct_pairs_tried_for_90pct']:.1f}%)</td><td>{t7_10['by_predictor']['shuffled_control']['pairs_tried_for_90pct']}/280 ({t7_10['by_predictor']['shuffled_control']['pct_pairs_tried_for_90pct']:.1f}%)</td><td>{t7_10['by_predictor']['map_structural']['pairs_tried_for_90pct']}/280 ({t7_10['by_predictor']['map_structural']['pct_pairs_tried_for_90pct']:.1f}%)</td><td>{t7_10['by_predictor']['second_order_grad']['pairs_tried_for_90pct']}/280 ({t7_10['by_predictor']['second_order_grad']['pct_pairs_tried_for_90pct']:.1f}%)</td><td><strong>{t7_10['by_predictor']['few_prompt_pair_cal']['pairs_tried_for_90pct']}/280 ({t7_10['by_predictor']['few_prompt_pair_cal']['pct_pairs_tried_for_90pct']:.1f}%)</strong></td></tr>
      <tr><td><strong>Arm 8 LoRA r=4</strong> (45p / 14u)</td><td>30/45 (need 27)</td><td>{t8_10['by_predictor']['additive']['pairs_tried_for_90pct']}/45 ({t8_10['by_predictor']['additive']['pct_pairs_tried_for_90pct']:.1f}%)</td><td>{t8_10['by_predictor']['shrunken_sum']['pairs_tried_for_90pct']}/45 ({t8_10['by_predictor']['shrunken_sum']['pct_pairs_tried_for_90pct']:.1f}%)</td><td>{t8_10['by_predictor']['shuffled_control']['pairs_tried_for_90pct']}/45 ({t8_10['by_predictor']['shuffled_control']['pct_pairs_tried_for_90pct']:.1f}%)</td><td>{t8_10['by_predictor']['map_structural']['pairs_tried_for_90pct']}/45 ({t8_10['by_predictor']['map_structural']['pct_pairs_tried_for_90pct']:.1f}%)</td><td>{t8_10['by_predictor']['second_order_grad']['pairs_tried_for_90pct']}/45 ({t8_10['by_predictor']['second_order_grad']['pct_pairs_tried_for_90pct']:.1f}%)</td><td><strong>{t8_10['by_predictor']['few_prompt_pair_cal']['pairs_tried_for_90pct']}/45 ({t8_10['by_predictor']['few_prompt_pair_cal']['pct_pairs_tried_for_90pct']:.1f}%)</strong></td></tr>
      <tr><td><strong>Arm 9 Steering</strong> (45p / 14u)</td><td>5/45 (need 5)</td><td>{t9_10['by_predictor']['additive']['pairs_tried_for_90pct']}/45 ({t9_10['by_predictor']['additive']['pct_pairs_tried_for_90pct']:.1f}%)</td><td>{t9_10['by_predictor']['shrunken_sum']['pairs_tried_for_90pct']}/45 ({t9_10['by_predictor']['shrunken_sum']['pct_pairs_tried_for_90pct']:.1f}%)</td><td>{t9_10['by_predictor']['shuffled_control']['pairs_tried_for_90pct']}/45 ({t9_10['by_predictor']['shuffled_control']['pct_pairs_tried_for_90pct']:.1f}%)</td><td>{t9_10['by_predictor']['map_structural']['pairs_tried_for_90pct']}/45 ({t9_10['by_predictor']['map_structural']['pct_pairs_tried_for_90pct']:.1f}%)</td><td>{t9_10['by_predictor']['second_order_grad']['pairs_tried_for_90pct']}/45 ({t9_10['by_predictor']['second_order_grad']['pct_pairs_tried_for_90pct']:.1f}%)</td><td><strong>{t9_10['by_predictor']['few_prompt_pair_cal']['pairs_tried_for_90pct']}/45 ({t9_10['by_predictor']['few_prompt_pair_cal']['pct_pairs_tried_for_90pct']:.1f}%)</strong></td></tr>
    </tbody>
  </table>

  <div class="fig-box fig-box-p2">
    <img src="{fig7_uri}" alt="Qwen3 Native vs ASPD and Role Tracking" />
    <div class="caption">
      <strong>Figure 2.</strong> 2×2 role tracking separates GPT-2 Small (3.1%) from 8B models (76%–88%), while Qwen3 Layer-17 ASPD <code>o_proj</code> bleeds across all 32 heads (−4.21 vs. −0.16 head-isolated). Post-hoc <code>shrunken_sum</code> shrinks the Qwen3 ASPD gain to an unconfirmed +5.2% (pair CI [−1.9%, +10.6%]) and explains Qwen3 <code>native_oproj</code> (+21.5% vs. +12.5% shuffled).
    </div>
  </div>

  <div class="callout">
    <strong>Context Shift &amp; Base-Model Steering Check:</strong> Goodfire validation splits cleanly into <strong>90/90</strong> on Goodfire's own context slices vs. <strong>{s['n20_sup']}/20</strong> on counterexamples (<strong>{s['n20_con']}/20</strong> contradicted) and <strong>0/10</strong> on synthetic templates. On base Llama-3.1-8B steering (Arm 9), random norm-matched vectors induce {st['random_norm_matched_mean_off_target_abs']:.3f} off-target logits vs. {st['contrastive_mean_off_target_abs']:.3f} contrastive; vs. simple addition, <code>second_order_grad</code> gains only +3.8% (null), while <code>4-prompt trial</code> wins at +15.9%.
  </div>

  <h2>4. Literature Positioning (Verified Against Full Abstracts) &amp; Held Scale-Up</h2>
  <div class="lit-grid">
    <div class="lit-card">
      <strong>Ma, Mei &amp; Sala (arXiv:2610.21261v2, SAE Compositionality):</strong> Boost MMLU-Pro combination ranking (0.587→0.779) by fitting pairwise models to <em>observed subset behavioral responses</em>—matching our finding that empirical 4-prompt trials succeed where zero-shot static maps fail.
    </div>
    <div class="lit-card">
      <strong>Vaidyanathan et al. (arXiv:2606.27510v2, Multiple Mediators):</strong> Prove patching interaction (INT) vanishes only in locally affine regimes and grows with activation distance, motivating empirical search and explaining our disjoint vs. overlapping split.
    </div>
    <div class="lit-card">
      <strong>Malla, Choi &amp; Choi (arXiv:2609.06951v4, Steering Interference):</strong> Evaluate LLM-judged open-ended instruction defaults across 24 behaviors; our base-model logit study confirms geometric failure (−23.9%) and random-vector off-target drift (0.070 logits).
    </div>
    <div class="lit-card">
      <strong>Kolbeinsson et al. (arXiv:2407.06483v2, ICLR 2025):</strong> Study 310 macro-level intervention compositions (editing, compression, unlearning); we add micro-level baselines (<code>shrunken_sum</code> + 90%-triage via 4-prompt probes).
    </div>
  </div>
  <p style="margin: 2px 0 0 0; font-size: 7.7pt;">
    <strong>Research Stance:</strong> 27B–70B runs remain on hold until these 8B baselines settle; any eventual scale-up will target cataloged models (e.g., <code>Gemma-2-27B</code> Gemma Scope or cataloged <code>Llama-3.3-70B</code>).
  </p>

  <div class="footer">
    <span>Mapping Model Behavior · Full Logs &amp; Hashes in RESULTS.md &amp; results/forecasts/PREREGISTERED_HASHES.json</span>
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
    qwen_data = json.loads((RESULTS_DIR / "qwen3_comparison" / "qwen3_native_vs_aspd.json").read_text(encoding="utf-8"))
    followup_data = json.loads((LLAMA_RESULTS_DIR / "llama_followup_tail_and_baselines.json").read_text(encoding="utf-8"))
    real_edits_data = json.loads((LLAMA_REAL_EDITS_DIR / "llama_real_edits_study.json").read_text(encoding="utf-8"))

    summary = _collect_summary(llama_data, llama100_data, qwen_data, followup_data, real_edits_data)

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
