"""Generate UNIVERSITY_BRIEF.md and a 2-page technical brief for the 9-arm mixed-result 8B study."""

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

    ll_20 = llama_data["exp_3a_20group_validation"]["ledger"]
    n20_sup = sum(1 for r in ll_20 if "supported" in r["status"])
    n20_orth = sum(1 for r in ll_20 if r["status"] == "orthographic_shortcut")
    n20_con = sum(1 for r in ll_20 if r["status"] == "contradicted")

    v100 = llama100_data["part_2a_100group_validation"]
    n_pairs_total = (
        leg["gpt2_aspd_24pair"]["rescored"]["n_unique_pairs_scored"]
        + leg["llama_goodfire_36pair"]["rescored"]["n_unique_pairs_scored"]
        + leg["llama_full100_320pair"]["rescored"]["n_unique_pairs_scored"]
        + sum(leg["qwen3_by_rep"][r]["rescored"]["n_unique_pairs_scored"] for r in ("aspd_oproj", "native_oproj", "native_mlp"))
        + f05["n_unique_pairs_scored"]
        + la["n_unique_pairs_scored"]
        + lb["n_unique_pairs_scored"]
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
        "n_pairs_total": n_pairs_total,
        "n_rows_total": n_rows_total,
    }


def build_markdown(s: dict[str, Any]) -> str:
    leg = s["leg"]
    f05 = s["f05"]
    f_str = s["f_str"]
    la = s["la"]
    lb = s["lb"]
    st = s["steer_chk"]

    return rf"""# Empirical Research Brief: When Does Internal Structure Predict Interactions Between AI Edits?

**Prepared by:** Michael Hernandez · **Local Hardware:** 1× NVIDIA GeForce RTX 5090 (32 GB VRAM) · **Models Studied:** `Llama-3.1-8B`, `Qwen3-8B`, `GPT-2 Small`

## Executive Summary (Mixed-Result Record Across 9 Sealed Arms)

Rather than assuming structural maps universally forecast joint-edit interactions, we evaluate **when internal structure adds signal beyond non-structural baselines** across **9 SHA-256 pre-reveal sealed arms** (**{s['n_pairs_total']}** test pairs, **{s['n_rows_total']:,}** test rows; **2 / 5 / 2** record: 2 static-structure wins beyond shrinkage, 5 shrinkage/near-additive nulls, and 2 static-structure losses):
1. **The 2 arms where static structure adds verified signal beyond shrinkage &amp; shuffled controls:**
   * **Qwen3-8B ASPD `o_proj`** (`150` rows, `95` non-additive `>0.05` across `15` pairs): `subspace_structural` achieves **`+18.9%`** MAE reduction vs. addition (`0.2621 → 0.2126`, CI `[5.9%, 30.3%]`), outperforming post-hoc `shrunken_sum` (`0.2243`, `+14.4%`) and `shuffled_control` (`+1.2%`) due to Layer-17 cross-head bleed across all 32 attention heads.
   * **Llama-3.1-8B 320-Pair Stratified** (`1,600` rows, `11` non-additive `>0.05` across `9` pairs): `map_structural` (`0.0135`, **`+24.5%`**) edges out post-hoc `shrunken_sum` (`0.0144`, `+19.6%`) and `shuffled_control` (`-4.3%`). *Caveat:* the original homoscedastic 95% PI (`width 0.052`) covered only **`4/11` (`36.4%`)** tail rows (`P@11 = R@11 = 45.5%`).
2. **The 5 nulls where non-structural marginal saturation (`shrunken_sum`) or near-additivity explains the overall error (`Qwen3 Native MLP` near-additive `+1.8%`, plus the 4 shrinkage-matched arms below):**
   * **Llama-3.1-8B Collision-Enriched Tail (`{f05['n_scored']:,}` rows, `{f05['n_nonadditive_gt_tau']}` non-additive `>0.05` across `{f05['n_unique_nonadd_pairs_gt_tau']}` pairs):** `shrunken_sum` (`{f05['models']['shrunken_sum']['overall_mae']:.4f}`, `{f05['models']['shrunken_sum']['mae_reduction_pct_vs_additive']:+.1f}%`) matches `map_structural` (`{f05['models']['map_structural']['overall_mae']:.4f}`, `{f05['models']['map_structural']['mae_reduction_pct_vs_additive']:+.1f}%`) overall (`-2.0%` vs shrunken, CI `[{f05['models']['map_structural']['mae_reduction_vs_shrunken_ci_low']:+.1f}%, {f05['models']['map_structural']['mae_reduction_vs_shrunken_ci_high']:+.1f}%]`), though `map_structural` narrows tail MAE (`{f05['models']['map_structural']['nonadd_mae']:.4f}` vs `{f05['models']['shrunken_sum']['nonadd_mae']:.4f}`) and achieves **`{f05['models']['map_structural']['tail_pi95_coverage']:.1%}`** conformal tail PI coverage.
   * **Qwen3 Native `o_proj`** (`+11.0%` struct vs `+12.5%` shuffled): post-hoc `shrunken_sum` gets **`+21.5%`** (`0.0200`), proving a non-structural per-task offset explained the apparent shuffled gain. **Llama 36p** (`+57.3%` struct vs `+58.7%` shrunken) and **Rank-4 LoRA** (`+35.5%` struct vs `+36.5%` shrunken, `{la['n_nonadditive_gt_tau']}` tail rows / `{la['n_unique_nonadd_pairs_gt_tau']}` pairs) show the same shrinkage pattern.
3. **The 2 static-structure losses (small-`n` GPT-2 overfitting, plus steering geometry failure where local derivatives still win):**
   * **GPT-2 Small ASPD (`72` rows):** small-`n` ridge overfits (`-216.0%` vs `0.0164` additive).
   * **Contrastive Activation Steering (`540` rows, `{lb['n_nonadditive_gt_tau']}` tail / `{lb['n_unique_nonadd_pairs_gt_tau']}` pairs):** vector geometry (`-23.9%` vs add) and `shrunken_sum` (`-8.6%`) both lose to addition (`0.0206`), and norm-matched random vectors induce `{st['random_norm_matched_mean_off_target_abs']:.3f}` off-target logits (~65% of contrastive vectors' `{st['contrastive_mean_off_target_abs']:.3f}`). Meanwhile, **`second_order_grad` beats `shrunken_sum` by `+11.4%`** (CI `[+4.5%, +18.0%]`, `91.3%` tail PI coverage) and also beats it by **`+9.5%`** on disjoint cross-layer neuron pairs (`{f_str['coactive_cross_layer_disjoint']['n_nonadditive_gt_tau']}` tail rows), while breaking down on overlapping communities (`-65.8%`).
4. **Best practical interaction predictor & catalog validity boundary:**
   * Measuring a pair on just **`4` disjoint prompts (`few_prompt_pair_cal`)** outperforms every $O(N)$ rule across all high-interaction arms (`+19.1%` over `shrunken_sum` on Llama tail with **`100%` `Precision@25`**, `+26.3%` on LoRA, `+22.5%` on Steering).
   * In Goodfire community validation (`× 32` matched controls), **`90/90` passed on Goodfire's own held-out corpus slices**, versus **`{s['n20_sup']}/20` on targeted counterexample probes** (`{s['n20_con']}/20` contradicted) and **`0/10` on broad synthetic transfers**.

---

## Literature Positioning & Next-Step Hardware Stance

* **`arXiv:2610.21261` (SAE Additivity Residuals):** We separate structural interaction signal (ASPD cross-head bleed) from marginal saturation (`shrunken_sum`).
* **`arXiv:2606.27510` (Multiple-Mediator Interactions):** Our disjoint (`+9.5%`) vs. overlapping (`-65.8%`) split maps directly onto smooth cascading vs. saturating multi-mediator regimes.
* **`arXiv:2609.06951` (Steering Defaults vs. Directions):** Confirmed under seals (`-23.9%` for vector geometry; norm-matched random off-target drift `0.070` vs `0.107`).
* **`arXiv:2407.06483` (Composable Interventions):** Across LoRA, steering, and unit ablations, `few_prompt_pair_cal` establishes a strong empirical benchmark (`+19%` to `+26%` over `shrunken_sum`).
* **Scale-Up Held:** `27B–70B` experiments remain **on hold** until these 8B baselines settle; any eventual scale-up will target models with established public feature catalogs (e.g., `Gemma-2-27B` Gemma Scope or cataloged `Llama-3.3-70B`).
"""


def build_html(s: dict[str, Any]) -> str:
    leg = s["leg"]
    f05 = s["f05"]
    f_str = s["f_str"]
    la = s["la"]
    lb = s["lb"]
    st = s["steer_chk"]

    fig9_uri = _img_data_uri(FIGURES_DIR / "fig9_followup_tail_and_baselines.png")
    fig7_uri = _img_data_uri(FIGURES_DIR / "fig7_qwen3_native_vs_aspd.png")

    def _row(name: str, sc: dict[str, Any], struct_k: str, shrk_val: str, extra_val: str, verdict: str) -> str:
        ms = sc["models"]
        return (
            f"<tr><td><strong>{name}</strong></td>"
            f"<td>{sc['n_scored']}</td>"
            f"<td>{sc['n_nonadditive_gt_tau']} ({sc['n_unique_nonadd_pairs_gt_tau']}p)</td>"
            f"<td>{ms['additive']['overall_mae']:.4f}</td>"
            f"<td>{shrk_val}</td>"
            f"<td>{ms[struct_k]['overall_mae']:.4f} ({ms[struct_k]['mae_reduction_pct_vs_additive']:+.1f}%)</td>"
            f"<td>{extra_val}</td>"
            f"<td>{ms['shuffled_control']['mae_reduction_pct_vs_additive']:+.1f}%</td>"
            f"<td>{ms[struct_k]['tail_pi95_coverage']:.1%}</td>"
            f"<td>{verdict}</td></tr>"
        )

    def _lshrk(d: dict[str, Any]) -> str:
        ps = d["posthoc_shrunken"]
        return f"{ps['shrunken_sum_mae']:.4f}* ({ps['mae_reduction_pct_vs_additive']:+.1f}%)"

    def _nshrk(sc: dict[str, Any]) -> str:
        m = sc["models"]["shrunken_sum"]
        return f"{m['overall_mae']:.4f} ({m['mae_reduction_pct_vs_additive']:+.1f}%)"

    rows_html = "".join(
        [
            _row("1. Llama 36p", leg["llama_goodfire_36pair"]["rescored"], "map_structural", _lshrk(leg["llama_goodfire_36pair"]), "—", "Shrinkage matches"),
            _row("2. Llama 320p", leg["llama_full100_320pair"]["rescored"], "map_structural", _lshrk(leg["llama_full100_320pair"]), "—", "Struct +5pp vs shrk; 36% tail PI"),
            _row("3. GPT-2 ASPD", leg["gpt2_aspd_24pair"]["rescored"], "aspd_structural", _lshrk(leg["gpt2_aspd_24pair"]), "—", "Small-n overfit (3.2× worse)"),
            _row("4. Qwen ASPD", leg["qwen3_by_rep"]["aspd_oproj"]["rescored"], "subspace_structural", _lshrk(leg["qwen3_by_rep"]["aspd_oproj"]), "—", "<strong>Subspace win</strong> (+18.9% vs +1.2%)"),
            _row("5. Qwen Nat o_proj", leg["qwen3_by_rep"]["native_oproj"]["rescored"], "subspace_structural", _lshrk(leg["qwen3_by_rep"]["native_oproj"]), "—", "Null (shrk explains +12.5% shuf)"),
            _row("6. Qwen Nat MLP", leg["qwen3_by_rep"]["native_mlp"]["rescored"], "subspace_structural", _lshrk(leg["qwen3_by_rep"]["native_mlp"]), "—", "Near-additive"),
            _row("7. Llama Tail (220c)", f05, "map_structural", _nshrk(f05), f"Grad {f05['models']['second_order_grad']['mae_reduction_pct_vs_additive']:+.1f}% / Cal {f05['models']['few_prompt_pair_cal']['mae_reduction_pct_vs_additive']:+.1f}%", "Shrk ties all; 80.5% tail PI; Cal +45%"),
            _row("8. Llama LoRA r=4", la, "map_structural", _nshrk(la), f"Grad {la['models']['second_order_grad']['mae_reduction_pct_vs_additive']:+.1f}% / Cal {la['models']['few_prompt_pair_cal']['mae_reduction_pct_vs_additive']:+.1f}%", "Shrk +36.5%; Cal +53.2%"),
            _row("9. Llama Steering", lb, "map_structural", _nshrk(lb), f"Grad {lb['models']['second_order_grad']['mae_reduction_pct_vs_additive']:+.1f}% / Cal {lb['models']['few_prompt_pair_cal']['mae_reduction_pct_vs_additive']:+.1f}%", "Geom -24%; <strong>Grad +11.4% vs shrk</strong>"),
        ]
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>When Does Internal Structure Predict Edit Interactions? — 9-Arm Sealed Study</title>
<style>
  @page {{ size: letter; margin: 0.36in 0.46in; }}
  * {{ box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #1A242B; margin: 0; font-size: 8.65pt; line-height: 1.32; }}
  .page {{ width: 100%; page-break-after: always; }}
  .page:last-child {{ page-break-after: auto; }}
  .top-rule {{ width: 34px; height: 4px; background: #0F6B5D; margin-bottom: 4px; }}
  .kicker-row {{ display: flex; justify-content: space-between; font-size: 7.3pt; font-weight: 700; letter-spacing: 0.08em; color: #0F6B5D; text-transform: uppercase; margin-bottom: 4px; }}
  h1 {{ font-family: Georgia, "Times New Roman", serif; font-size: 16.0pt; line-height: 1.15; margin: 0 0 4px 0; color: #111B21; }}
  .subtitle {{ font-size: 8.85pt; color: #3B4954; margin: 0 0 6px 0; }}
  h2 {{ font-family: Georgia, "Times New Roman", serif; font-size: 10.6pt; color: #111B21; margin: 7px 0 3px 0; border-bottom: 1px solid #DCE5E5; padding-bottom: 2px; }}
  .kpi-strip {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; margin: 5px 0 7px 0; }}
  .kpi {{ background: #F1F6F5; border-left: 3px solid #0F6B5D; padding: 5px 7px; }}
  .kpi .num {{ font-size: 11.4pt; font-weight: 700; color: #0F6B5D; line-height: 1.12; }}
  .kpi .lbl {{ font-size: 7.1pt; color: #465563; margin-top: 2px; }}
  .callout {{ background: #F4F8F7; border-left: 3.5px solid #0F6B5D; padding: 6px 9px; margin: 5px 0; font-size: 8.2pt; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 7.35pt; margin: 4px 0 6px 0; }}
  th {{ background: #EBF2F1; color: #13352F; text-align: left; padding: 3.5px 4.5px; font-weight: 700; border-bottom: 1.5px solid #0F6B5D; }}
  td {{ padding: 3px 4.5px; border-bottom: 1px solid #E2E9EA; vertical-align: top; }}
  .fig-box {{ margin: 4px 0; text-align: center; }}
  .fig-box img {{ width: 100%; max-height: 2.15in; object-fit: contain; border: 1px solid #E2E9EA; border-radius: 3px; }}
  .fig-box-p2 img {{ width: 100%; max-height: 1.85in; object-fit: contain; border: 1px solid #E2E9EA; border-radius: 3px; }}
  .caption {{ font-size: 7.35pt; color: #4E5D68; text-align: left; margin-top: 2px; }}
  .lit-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 5px; margin: 4px 0 5px 0; }}
  .lit-card {{ background: #F8FAFA; border: 1px solid #DCE5E5; border-left: 3px solid #0F6B5D; padding: 4.5px 7px; font-size: 7.7pt; }}
  .lit-card strong {{ color: #0F6B5D; }}
  .footer {{ margin-top: 5px; padding-top: 3px; border-top: 1px solid #DCE5E5; display: flex; justify-content: space-between; font-size: 7.1pt; color: #5C6B75; letter-spacing: 0.04em; text-transform: uppercase; }}
  strong.teal {{ color: #0F6B5D; }}
</style>
</head>
<body>

<div class="page">
  <div class="top-rule"></div>
  <div class="kicker-row">
    <span>Empirical Mixed-Result Study · RTX 5090 (8B Scale)</span>
    <span>01 / Complete 9-Arm Sealed Scorecard</span>
  </div>
  <h1>When Does Internal Structure Predict Edit Interactions?</h1>
  <p class="subtitle">
    A SHA-256 pre-reveal sealed study across <strong>{s['n_pairs_total']}</strong> test pairs and <strong>{s['n_rows_total']:,}</strong> test rows separating genuine structural signals from marginal saturation shrinkage, local Hessian interactions, and few-prompt probes.
  </p>

  <div class="kpi-strip">
    <div class="kpi">
      <div class="num">2 / 5 / 2</div>
      <div class="lbl">9 sealed arms: 2 struct wins, 5 shrk/add nulls, 2 losses</div>
    </div>
    <div class="kpi">
      <div class="num">128 rows / 94p</div>
      <div class="lbl">Expanded Llama tail; conformal tail PI cov 80.5% (up from 36.4%)</div>
    </div>
    <div class="kpi">
      <div class="num">+9.5% / +11.4%</div>
      <div class="lbl">2nd-order grad vs. shrunken sum on disjoint &amp; steering arms</div>
    </div>
    <div class="kpi">
      <div class="num">90/90 vs. 0/10</div>
      <div class="lbl">Goodfire corpus slices vs. synthetic drills (11/20 counterexamples)</div>
    </div>
  </div>

  <h2>1. Complete 9-Arm Sealed Pre-Reveal Scorecard (<code>tau = 0.05</code> Logits)</h2>
  <table>
    <thead>
      <tr>
        <th>Sealed Arm</th><th>Rows</th><th>Tail &gt;0.05</th><th>Add MAE</th><th>Shrunken MAE</th><th>Struct MAE</th><th>Grad / 4-Prompt</th><th>Shuf %</th><th>Tail PI95</th><th>Outcome</th>
      </tr>
    </thead>
    <tbody>{rows_html}</tbody>
  </table>

  <h2>2. 128-Row Tail, Non-Structural Shrinkage &amp; Real-Edit Dissociation</h2>
  <div class="fig-box">
    <img src="{fig9_uri}" alt="9-Arm Scorecard and Follow-Up Baselines" />
    <div class="caption">
      <strong>Figure 1.</strong> (A) Across all 9 sealed arms, <code>shrunken_sum</code> explains much of the average-error drop in Goodfire 36p, LoRA, and Qwen <code>native_oproj</code> (<code>+21.5%</code>), whereas Qwen ASPD (<code>+18.9%</code> vs. <code>+1.2%</code> shuffled) retains genuine subspace signal. (B) On the <code>128</code>-row (<code>94</code>-pair) Llama tail, <code>map_structural</code> narrows tail MAE (<code>0.1197</code> vs. <code>0.1406</code>) with <code>80.5%</code> conformal tail PI coverage, while 4-prompt pair calibration reaches <code>0.0365</code> (<code>P@25=100%</code>). (C) <code>second_order_grad</code> beats <code>shrunken_sum</code> on disjoint cross-layer neurons (<code>+9.5%</code>) and steering (<code>+11.4%</code>) but fails on overlapping same-band pairs (<code>-65.8%</code>).
    </div>
  </div>

  <div class="footer">
    <span>Mapping Model Behavior · Michael Hernandez</span>
    <span>Page 1 / 2</span>
  </div>
</div>

<div class="page">
  <div class="top-rule"></div>
  <div class="kicker-row">
    <span>Empirical Mixed-Result Study · Mechanism &amp; Literature</span>
    <span>02 / Validation Boundaries &amp; Held Scale-Up</span>
  </div>
  <h1>Feature Selectivity, Context Shift &amp; Literature Positioning</h1>

  <div class="fig-box fig-box-p2">
    <img src="{fig7_uri}" alt="Qwen3 Native vs ASPD and Role Tracking" />
    <div class="caption">
      <strong>Figure 2.</strong> (A) 2×2 role tracking separates GPT-2 Small (3.1% balanced reversals) from Llama-3.1-8B (87.5%) and Qwen3-8B (76.0%). (B–C) On Qwen3 Layer 17 (k=16, matched norm), ASPD <code>o_proj</code> bleeds across all 32 attention heads (−4.21 vs. −0.16 head-isolated), explaining why subspace overlap beats addition (+18.9%) and shuffled (+1.2%), whereas <code>native_oproj</code> (+11.0% vs. +12.5% shuffled; +21.5% shrunken) reflects non-structural shrinkage.
    </div>
  </div>

  <div class="callout">
    <strong>Goodfire Validation Contrast &amp; Steering Null:</strong> Testing all 100 Goodfire groups × 32 matched controls gave <strong>90/90</strong> on Goodfire's own context slices vs. <strong>{s['n20_sup']}/20</strong> on counterexample probes (<strong>{s['n20_con']}/20</strong> contradicted) and <strong>0/10</strong> on generic synthetic templates. On contrastive activation steering (Arm 9), vector geometry loses to simple addition (−23.9%), and norm-matched random vectors still produce {st['random_norm_matched_mean_off_target_abs']:.3f} off-target logits (~65% of contrastive vectors' {st['contrastive_mean_off_target_abs']:.3f}).
  </div>

  <h2>3. Positioning Against Recent Composable-Intervention &amp; SAE Work</h2>
  <div class="lit-grid">
    <div class="lit-card">
      <strong>arXiv:2610.21261 (SAE Compositionality):</strong> Documents SAE Additivity Residuals (SAR). We show when marginal saturation shrinkage (<code>shrunken_sum</code>) explains SAR vs. when weight-subspace overlap (ASPD) adds real signal.
    </div>
    <div class="lit-card">
      <strong>arXiv:2606.27510 (Multiple Mediators):</strong> Warns of cross-mediator cascades. Our Step 9 split isolates where 2nd-order Taylor gradients work (+9.5% disjoint cross-layer) vs. fail (−65.8% overlapping saturation).
    </div>
    <div class="lit-card">
      <strong>arXiv:2609.06951 (Steering Interference):</strong> Confirmed under seals: steering geometry fails (−23.9%) and random vectors drift (0.070 logits), while functional Hessians (+11.4% vs. shrk) &amp; 4-prompt probes still predict collisions.
    </div>
    <div class="lit-card">
      <strong>arXiv:2407.06483 (Composable Interventions):</strong> Establishes intervention composition tests. We show evaluating a pair on just 4 held-out prompts (<code>+19.1%</code> to <code>+26.3%</code> over shrunken sum) is the strongest practical baseline.
    </div>
  </div>

  <h2>4. Research Stance: 8B First, Hold 27B–70B Until Cataloged &amp; Settled</h2>
  <p style="margin: 2px 0 4px 0;">
    <strong>27B–70B scaling is placed on hold.</strong> All local runs on 8B models (<strong>Llama-3.1-8B</strong>, <strong>Qwen3-8B</strong>, <strong>GPT-2 Small</strong>) are complete on RTX 5090 (32 GB), with all 7 SHA-256 forecast seals verified and code/tests committed in <code>scripts/01</code>–<code>10</code> and <code>results/atlas/index.html</code>. Before moving to multi-GPU 27B–70B runs, remaining 8B questions (why static map structure only separates from shrinkage on ASPD and severe tail errors) should be settled, and any future larger-model test should target a model with an established public feature catalog (e.g., <code>Gemma-2-27B</code> Gemma Scope or cataloged <code>Llama-3.3-70B</code>).
  </p>

  <div class="footer">
    <span>Mapping Model Behavior · Full Scorecard in RESULTS.md</span>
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
