"""Generate a candid, zero-jargon plain-English explainer, summary figure, and 2-page PDF."""

from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mapping_ai.paths import (
    FIGURES_DIR,
    LLAMA_REAL_EDITS_DIR,
    LLAMA_RESULTS_DIR,
    RESULTS_DIR,
    ROOT_DIR,
    ensure_dirs,
)

TEAL = "#0F6B5D"
SLATE = "#51616E"
AMBER = "#B85D19"
CRIMSON = "#A63A32"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 220,
    }
)


def _img_data_uri(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _extract_metrics(
    llama_data: dict[str, Any],
    llama100_data: dict[str, Any],
    qwen_data: dict[str, Any],
    followup_data: dict[str, Any],
    real_edits_data: dict[str, Any],
) -> dict[str, Any]:
    leg = followup_data["legacy_shrinkage_and_tail_audits"]
    f05 = followup_data["scores_tau_0.05"]
    f_str = followup_data["scores_by_stratum_tau_0.05"]
    la = real_edits_data["arm_a_lora_r4"]["scores_tau_0.05"]
    lb = real_edits_data["arm_b_steering"]["scores_tau_0.05"]
    st_chk = real_edits_data["arm_b_steering"]["arxiv_2609_06951_random_vs_contrastive"]
    prereg = followup_data.get("preregistration", {})

    v100 = llama100_data["part_2a_100group_validation"]
    ledger100 = v100["ledger"]
    corpus_rows = [r for r in ledger100 if r["eval_source"] == "heldout_corpus_slice"]
    synth_rows = [r for r in ledger100 if r["eval_source"] == "independent_synthetic"]

    ledger20 = llama_data["exp_3a_20group_validation"]["ledger"]
    n20_sup = sum(1 for r in ledger20 if "supported" in r["status"])
    n20_orth = sum(1 for r in ledger20 if r["status"] == "orthographic_shortcut")
    n20_con = sum(1 for r in ledger20 if r["status"] == "contradicted")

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
        "f_str": f_str,
        "la": la,
        "lb": lb,
        "st_chk": st_chk,
        "n_corpus_sup": sum(1 for r in corpus_rows if r["status"] == "supported"),
        "n_corpus_tot": len(corpus_rows),
        "n_synth_sup": sum(1 for r in synth_rows if r["status"] == "supported"),
        "n_synth_tot": len(synth_rows),
        "n20_sup": n20_sup,
        "n20_orth": n20_orth,
        "n20_con": n20_con,
        "n_test_pairs_total": n_test_pairs_total,
        "n_all_pairs_total": n_all_pairs_total,
        "n_rows_total": n_rows_total,
        "n_tail_rows": f05["n_nonadditive_gt_tau"],
        "n_tail_pairs": f05["n_unique_nonadd_pairs_gt_tau"],
        "prereg_sha": prereg.get("preregistered_git_commit", "local")[:10],
        "gh_url": prereg.get("github_remote_url", "https://github.com/XxCotHGxX/mapping-model-behavior").replace(".git", ""),
    }


def make_fig8_plain_english_summary(m: dict[str, Any]) -> Path:
    """Create a 3-panel, zero-jargon figure on label validity, 0/3 map margins over math, and 90%-collision triage."""
    leg = m["leg"]
    f05 = m["f05"]
    la = m["la"]
    lb = m["lb"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.0, 4.95))
    fig.patch.set_facecolor("white")

    # Panel A: When Published Brain-Map Labels Hold Up
    labels_a = [
        f"Authors' Own\nText Contexts\n({m['n_corpus_tot']} tested)",
        "Tricky\nCounterexamples\n(20 tested)",
        f"Broad Textbook\nDrills\n({m['n_synth_tot']} tested)",
    ]
    vals_a = [
        100.0 * m["n_corpus_sup"] / m["n_corpus_tot"],
        100.0 * m["n20_sup"] / 20.0,
        100.0 * m["n_synth_sup"] / m["n_synth_tot"],
    ]
    bars_a = ax1.bar(range(3), vals_a, color=[TEAL, AMBER, CRIMSON], width=0.54)
    ax1.set_xticks(range(3))
    ax1.set_xticklabels(labels_a, fontsize=8.2)
    ax1.set_ylim(0, 122)
    ax1.set_ylabel("Share Passing Random-Decoy Checks (%)")
    ax1.set_title("A. When Do Published Brain-Map Labels Work?\n(Context-shift boundary in Llama-3.1)", fontsize=9.6, fontweight="bold", pad=8)
    notes_a = [
        f"{m['n_corpus_sup']}/{m['n_corpus_tot']} passed\n(100%)",
        f"{m['n20_sup']}/20 passed\n({m['n20_con']} failed)",
        f"{m['n_synth_sup']}/{m['n_synth_tot']} passed\n(too narrow)",
    ]
    for bar, note, v in zip(bars_a, notes_a, vals_a):
        ax1.text(bar.get_x() + bar.get_width() / 2, max(v, 3.0) + 3.0, note, ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    # Panel B: Static Map Edge Over Diminishing-Returns Math Across All 9 Tests
    arm_specs = [
        (
            "1. Llama Pilot (post-hoc)",
            leg["llama_goodfire_36pair"]["posthoc_shrunken"]["struct_pct_vs_shrunken"],
            leg["llama_goodfire_36pair"]["posthoc_shrunken"]["struct_vs_shrunken_pair_ci_low"],
            leg["llama_goodfire_36pair"]["posthoc_shrunken"]["struct_vs_shrunken_pair_ci_high"],
        ),
        (
            "2. Llama Wide (post-hoc)",
            leg["llama_full100_320pair"]["posthoc_shrunken"]["struct_pct_vs_shrunken"],
            leg["llama_full100_320pair"]["posthoc_shrunken"]["struct_vs_shrunken_pair_ci_low"],
            leg["llama_full100_320pair"]["posthoc_shrunken"]["struct_vs_shrunken_pair_ci_high"],
        ),
        (
            "3. Small GPT-2 (post-hoc)",
            leg["gpt2_aspd_24pair"]["posthoc_shrunken"]["struct_pct_vs_shrunken"],
            leg["gpt2_aspd_24pair"]["posthoc_shrunken"]["struct_vs_shrunken_pair_ci_low"],
            leg["gpt2_aspd_24pair"]["posthoc_shrunken"]["struct_vs_shrunken_pair_ci_high"],
        ),
        (
            "4. Qwen3 Paths (post-hoc)",
            leg["qwen3_by_rep"]["aspd_oproj"]["posthoc_shrunken"]["struct_pct_vs_shrunken"],
            leg["qwen3_by_rep"]["aspd_oproj"]["posthoc_shrunken"]["struct_vs_shrunken_pair_ci_low"],
            leg["qwen3_by_rep"]["aspd_oproj"]["posthoc_shrunken"]["struct_vs_shrunken_pair_ci_high"],
        ),
        (
            "5. Qwen3 Wires (post-hoc)",
            leg["qwen3_by_rep"]["native_oproj"]["posthoc_shrunken"]["struct_pct_vs_shrunken"],
            leg["qwen3_by_rep"]["native_oproj"]["posthoc_shrunken"]["struct_vs_shrunken_pair_ci_low"],
            leg["qwen3_by_rep"]["native_oproj"]["posthoc_shrunken"]["struct_vs_shrunken_pair_ci_high"],
        ),
        (
            "6. Qwen3 Cells (post-hoc)",
            leg["qwen3_by_rep"]["native_mlp"]["posthoc_shrunken"]["struct_pct_vs_shrunken"],
            leg["qwen3_by_rep"]["native_mlp"]["posthoc_shrunken"]["struct_vs_shrunken_pair_ci_low"],
            leg["qwen3_by_rep"]["native_mlp"]["posthoc_shrunken"]["struct_vs_shrunken_pair_ci_high"],
        ),
        (
            "7. Llama Tail [pre-sealed]",
            f05["models"]["map_structural"]["mae_reduction_pct_vs_shrunken"],
            f05["models"]["map_structural"]["mae_reduction_vs_shrunken_ci_low"],
            f05["models"]["map_structural"]["mae_reduction_vs_shrunken_ci_high"],
        ),
        (
            "8. Llama LoRA [pre-sealed]",
            la["models"]["map_structural"]["mae_reduction_pct_vs_shrunken"],
            la["models"]["map_structural"]["mae_reduction_vs_shrunken_ci_low"],
            la["models"]["map_structural"]["mae_reduction_vs_shrunken_ci_high"],
        ),
        (
            "9. Steering [pre-sealed]",
            lb["models"]["map_structural"]["mae_reduction_pct_vs_shrunken"],
            lb["models"]["map_structural"]["mae_reduction_vs_shrunken_ci_low"],
            lb["models"]["map_structural"]["mae_reduction_vs_shrunken_ci_high"],
        ),
    ]
    yb = np.arange(len(arm_specs))
    pts = [row[1] for row in arm_specs]
    p_lo = [row[2] for row in arm_specs]
    p_hi = [row[3] for row in arm_specs]
    colors_b = [AMBER if v > 0 else CRIMSON for v in pts]

    ax2.axvline(0.0, color="#222222", linewidth=1.1)
    ax2.axhline(5.5, color="#888888", linestyle="--", linewidth=0.9)
    ax2.barh(yb, pts, height=0.58, color=colors_b, alpha=0.88)
    for idx, (pt, lo, hi) in enumerate(zip(pts, p_lo, p_hi)):
        lo_c, hi_c = max(-36.0, lo), min(28.0, hi)
        ax2.plot([lo_c, hi_c], [idx, idx], color="#1A242B", linewidth=1.5)
        ax2.plot([hi_c, hi_c], [idx - 0.14, idx + 0.14], color="#1A242B", linewidth=1.3)
        if lo >= -36.0:
            ax2.plot([lo_c, lo_c], [idx - 0.14, idx + 0.14], color="#1A242B", linewidth=1.3)
        lbl = f"{pt:+.1f}%" + (" (unconf.)" if pt > 0 else "")
        x_txt = min(28.5, hi_c + 1.2) if pt >= -4.0 else min(28.5, max(1.4, hi_c + 1.2))
        ax2.text(x_txt, idx, lbl, va="center", ha="left", fontsize=7.5, fontweight="bold")

    ax2.set_yticks(yb)
    ax2.set_yticklabels([row[0] for row in arm_specs], fontsize=7.9)
    ax2.invert_yaxis()
    ax2.set_xlim(-37.0, 44.0)
    ax2.set_xlabel("% Margin vs. Diminishing-Returns Math (with 95% Pair CI)")
    ax2.set_title("B. Does Static Structure Beat Simple Shrinkage?\n(0/3 pre-sealed wins; 0/6 confirmed legacy)", fontsize=9.6, fontweight="bold", pad=8)
    ax2.text(-35.5, 6.08, "Pre-sealed (Arm 7-9):", fontsize=7.2, color="#465563", fontweight="bold")

    # Panel C: How Many Pairs Must Be Checked to Catch >=90% of Serious Collisions (>0.10)?
    t7_10 = f05["collision_triage"]["tau_0.10"]
    bp7 = t7_10["by_predictor"]
    preds_c = [
        ("4 Sample\nSentences", bp7["few_prompt_pair_cal"], "#0A4A40"),
        ("Shrinkage\nMath", bp7["shrunken_sum"], AMBER),
        ("Internal\nBrain Map", bp7["map_structural"], TEAL),
        ("Scrambled\nMap Check", bp7["shuffled_control"], SLATE),
        ("Local\nCalculus", bp7["second_order_grad"], "#3B7A8C"),
        ("Solo Size\nOnly", bp7["additive"], CRIMSON),
    ]
    xc = np.arange(len(preds_c))
    pairs_needed = [p[1]["pairs_tried_for_90pct"] for p in preds_c]
    pct_needed = [p[1]["pct_pairs_tried_for_90pct"] for p in preds_c]
    bars_c = ax3.bar(xc, pct_needed, color=[p[2] for p in preds_c], width=0.56)
    ax3.set_xticks(xc)
    ax3.set_xticklabels([p[0] for p in preds_c], fontsize=7.5)
    ax3.set_ylim(0, 92)
    ax3.set_ylabel("% of All 280 Test Pairs Checked")
    ax3.set_title(
        f"C. Finding 90% of Serious Collisions ({t7_10['target_90pct_pairs']}/{t7_10['n_colliding_pairs']} Pairs >0.10)\n(Lower = Fewer Edit Pairs to Test Live)",
        fontsize=9.6,
        fontweight="bold",
        pad=8,
    )
    for bar, n_p, pct in zip(bars_c, pairs_needed, pct_needed):
        ax3.text(bar.get_x() + bar.get_width() / 2, pct + 1.8, f"{n_p}/280\n({pct:.1f}%)", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    fig.tight_layout(pad=1.2, w_pad=1.5)
    out = FIGURES_DIR / "fig8_plain_english_summary.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def build_markdown(m: dict[str, Any]) -> str:
    leg = m["leg"]
    f05 = m["f05"]
    f_str = m["f_str"]
    la = m["la"]
    lb = m["lb"]
    st = m["st_chk"]
    t7_10 = f05["collision_triage"]["tau_0.10"]
    t8_10 = la["collision_triage"]["tau_0.10"]
    t9_10 = lb["collision_triage"]["tau_0.10"]

    m7_hits = f05["models"]["map_structural"]["tail_hits_at_k"]
    shuf7_hits = f05["models"]["shuffled_control"]["tail_hits_at_k"]
    shrk7_hits = f05["models"]["shrunken_sum"]["tail_hits_at_k"]
    f4_hits = f05["models"]["few_prompt_pair_cal"]["tail_hits_at_k"]

    return rf"""# Why Static AI Brain Maps Failed to Beat Simple Math—and What Actually Works Instead
### A Plain-Language Guide to Our Sealed Negative-Result Study (No AI Background Required)

**Author:** Michael Hernandez · **Hardware Used:** 1× Desktop Graphics Card (NVIDIA RTX 5090, 32 GB) · **Public Pre-Registration:** [{m['gh_url']}]({m['gh_url']}) (pre-reveal seal `{m['prereg_sha']}`)

> **The 30-Second Summary**
>
> Engineers increasingly adjust small parts inside large AI models—dialing down memory-cell clusters, adding lightweight fine-tuning patches (**LoRA**), or nudging hidden signals (**steering**). Normally edits are checked one at a time. When two edits run together, their side effects can stop adding cleanly.
>
> We ran **9 digitally sealed ("sealed-envelope") benchmark tests** spanning **`{m['n_test_pairs_total']}` held-out edit pairs** (**`{m['n_all_pairs_total']:,}` total pairs**, **`{m['n_rows_total']:,}` test predictions**) on `Llama-3.1-8B`, `Qwen3-8B`, and `GPT-2 Small`. To prevent hindsight drift, Arms 7–9 were re-run from a clean checkout after hashing and pushing our sealed forecast files publicly to GitHub first (`{m['prereg_sha']}`).
>
> **The result is a sealed negative result on static structural maps:**
> * **0 for 3** against a pre-sealed *"diminishing-returns"* formula (`shrunken_sum`) on Arms 7–9, and **0 for 6 confirmed** on legacy Arms 1–6 once post-hoc shrinkage and uncertainty ranges (by pair and by shared edit unit) are checked.
> * **What actually works:** testing a combined pair on just **4 quick sample sentences** (`few_prompt_pair_cal`) is the clear reference benchmark everything else chases—catching **90% (`11/12`) of serious collisions (`>0.10`)** by flagging just **`{t7_10['by_predictor']['few_prompt_pair_cal']['pairs_tried_for_90pct']}/280` (`4.3%`)** pairs, compared with **`{t7_10['by_predictor']['shrunken_sum']['pairs_tried_for_90pct']}/280` (`12.1%`)** for diminishing-returns math and **`{t7_10['by_predictor']['additive']['pairs_tried_for_90pct']}/280` (`72.1%`)** from solo magnitude alone.
> * Larger **27B–70B multi-GPU runs remain on hold** until these 8B findings settle.

---

## 1. How We Tested Without Wishful Thinking (And Pre-Registered Publicly)

Think of stacking two AI edits like combining two medications. Even if Edit A behaves cleanly alone and Edit B behaves cleanly alone, applying both together can saturate (diminishing returns), cancel out, or disrupt an unrelated skill.

To avoid cherry-picking favorable runs, every claim passed four strict checks:
1. **32 Random Decoys per Published Feature:** Every published brain-map cluster had to beat **32 same-sized random groups** from the same AI layers after false-alarm filtering.
2. **Public Pre-Reveal GitHub Seal (`{m['prereg_sha']}`):** For Arms 7–9, we wrote our SHA-256 forecast hashes (`PREREGISTERED_HASHES.json`) and pushed them to public GitHub *before* revealing the clean-checkout runs (`scripts/11_seal_arms_7_to_9.py` → `git push` → `scripts/12_reveal_arms_7_to_9.py`).
3. **Both Pair & Edit-Unit Uncertainty Ranges:** Pairs share edits (for instance, `175` clusters across `280` pairs, `14` LoRA patches across `45` pairs, and `14` steering vectors across `45` pairs). We therefore compute 95% confidence ranges clustered **both by pair and by shared edit unit**.
4. **Three Non-Map Rivals:**
   * **Diminishing-Returns Formula (`shrunken_sum`):** Expects combined edits to flatten slightly based only on solo sizes—using **zero wiring information**.
   * **Local Calculus Slope (`second_order_grad`):** Measures how sensitively Edit A changes the moment Edit B nudges the model.
   * **4-Prompt Pair Check (`few_prompt_pair_cal`):** Runs both edits together on just **4 disjoint sentences** first, then predicts fresh held-out sentences.

---

## 2. All 9 Sealed Tests vs. Diminishing-Returns Math (**0/3 Pre-Sealed; 0/6 Confirmed Legacy**)

| Sealed Test Arm | Edit Type (`Test / Total` Pairs; Shared Edits) | Collisions `>0.05` (Pairs) | Map vs. Addition | Map Margin vs. Diminishing-Returns (`shrunken_sum`) | Candid Verdict |
|---|---|---:|---:|---|---|
| **1. Llama Pilot** | 16 Goodfire clusters (`16/36`; `14` edits) | 4 (`3p`) | `+57.3%` | `-3.4%` (`pair [-20.5, +2.7]`, `edit [-29.3, +9.2]`) | **Tie** (shrinkage matches) |
| **2. Llama Wide** | 100 Goodfire clusters (`160/320`; `96` edits) | 11 (`9p`) | `+24.5%` | `+6.1%` (`pair [-3.1, +15.8]`, `edit [-5.3, +24.5]`) | **Unconfirmed** (range crosses zero; detected only `5/11`) |
| **3. Small GPT-2** | ASPD paths (`12/24`; `18` edits) | 6 (`4p`) | `-216.0%` | `-26.0%` (`pair [-141.1, +14.0]`, `edit [-376.1, +31.1]`) | **Loss** (small-sample overfit) |
| **4. Qwen3 Paths** | ASPD attention paths (`15/30`; `9` edits) | 95 (`15p`) | `+18.9%` | `+5.2%` (`pair [-1.9, +10.6]`, `edit [-7.9, +15.9]`) | **Unconfirmed** (range crosses zero) |
| **5. Qwen3 Wires** | Native raw wires (`15/30`; `10` edits) | 19 (`10p`) | `+11.0%` | `-13.5%` (`pair [-26.2, -0.0]`, `edit [-32.4, +7.7]`) | **Loss / Null** (shrinkage explained scrambled map) |
| **6. Qwen3 Cells** | Native memory cells (`15/30`; `10` edits) | 16 (`10p`) | `+1.8%` | `-1.4%` (`pair [-11.4, +8.5]`, `edit [-19.4, +17.8]`) | **Near-additive** |
| **7. Llama Tail [Pre-Sealed]** | 220 Goodfire clusters (`280/560`; `175` edits; `5,040` rows) | **{m['n_tail_rows']} (`{m['n_tail_pairs']}p`)** | `+30.7%` | **`-2.0%`** (`pair [-5.6, +1.4]`, `edit [-10.7, +3.0]`) | **Loss/Tie vs math**; detects `{m7_hits}/128` vs scrambled `{shuf7_hits}/128`; **4-Prompt wins (`+45.1%`)** |
| **8. Real LoRA [Pre-Sealed]** | Rank-4 weight patches (`45/91`; `14` adapters; `540` rows) | {la['n_nonadditive_gt_tau']} (`{la['n_unique_nonadd_pairs_gt_tau']}p`) | `+35.5%` | **`-1.5%`** (`pair [-11.2, +6.5]`, `edit [-20.1, +12.5]`) | **Tie**; **4-Prompt wins (`+53.2%`, `+26.3%` over math)** |
| **9. Real Steering [Pre-Sealed]** | Signal nudges (`45/91`; `14` vectors: `10` behavioral + `4` random) | {lb['n_nonadditive_gt_tau']} (`{lb['n_unique_nonadd_pairs_gt_tau']}p`) | `-23.9%` | **`-14.1%`** (`pair [-32.2, -1.1]`, `edit [-45.1, +3.4]`) | **Map loses**; calculus is only **`+3.8%` vs add** (null); **4-Prompt wins (`+15.9%`)** |

*Total across all 9 arms:* **`{m['n_test_pairs_total']}` held-out test pairs** (**`{m['n_all_pairs_total']:,}` total pairs**, **`{m['n_rows_total']:,}` test rows**). Note carefully why detection and coverage differ: in Arm 7, **`80.5%` (`103/128`)** is how often the map's 95% warning band spans the true outcome on collisions (*interval coverage*), **not** how many collisions it flags (`top-128` detection is only **`{m7_hits}/128` (`31.2%`)**, slightly *behind* the scrambled map's **`{shuf7_hits}/128` (`34.4%`)** and diminishing-returns math's **`{shrk7_hits}/128` (`33.6%`)**).

---

## 3. How Many Pairs Have to Be Tried Live to Catch 90% of Serious Collisions?

Rather than scoring formulas in the abstract, a practical question is **triage**: if an engineering rule sorts pairs from riskiest to safest, how many combined pairs must be run live to catch **90% of all substantive collisions**?

| Arm (Serious Collisions `>0.10`) | 4 Sample Sentences (`few_prompt`) | Diminishing-Returns (`shrunken_sum`) | Internal Map (`map_structural`) | Scrambled Map (`shuffled`) | Local Calculus (`2nd_order`) | Solo Size (`additive`) |
|---|---:|---:|---:|---:|---:|---:|
| **Arm 7: Llama Tail** (need `11/12` in `280` pairs) | **`{t7_10['by_predictor']['few_prompt_pair_cal']['pairs_tried_for_90pct']}/280` (`4.3%`)** | `{t7_10['by_predictor']['shrunken_sum']['pairs_tried_for_90pct']}/280` (`12.1%`) | `{t7_10['by_predictor']['map_structural']['pairs_tried_for_90pct']}/280` (`12.5%`) | `{t7_10['by_predictor']['shuffled_control']['pairs_tried_for_90pct']}/280` (`12.5%`) | `{t7_10['by_predictor']['second_order_grad']['pairs_tried_for_90pct']}/280` (`14.3%`) | `{t7_10['by_predictor']['additive']['pairs_tried_for_90pct']}/280` (`72.1%`) |
| **Arm 8: Rank-4 LoRA** (need `27/30` in `45` pairs) | **`{t8_10['by_predictor']['few_prompt_pair_cal']['pairs_tried_for_90pct']}/45` (`60.0%`)** | `{t8_10['by_predictor']['shrunken_sum']['pairs_tried_for_90pct']}/45` (`77.8%`) | `{t8_10['by_predictor']['map_structural']['pairs_tried_for_90pct']}/45` (`77.8%`) | `{t8_10['by_predictor']['shuffled_control']['pairs_tried_for_90pct']}/45` (`71.1%`) | `{t8_10['by_predictor']['second_order_grad']['pairs_tried_for_90pct']}/45` (`62.2%`) | `{t8_10['by_predictor']['additive']['pairs_tried_for_90pct']}/45` (`73.3%`) |
| **Arm 9: Steering** (need `5/5` in `45` pairs) | **`{t9_10['by_predictor']['few_prompt_pair_cal']['pairs_tried_for_90pct']}/45` (`24.4%`)** | `{t9_10['by_predictor']['shrunken_sum']['pairs_tried_for_90pct']}/45` (`66.7%`) | `{t9_10['by_predictor']['map_structural']['pairs_tried_for_90pct']}/45` (`44.4%`) | `{t9_10['by_predictor']['shuffled_control']['pairs_tried_for_90pct']}/45` (`100.0%`) | `{t9_10['by_predictor']['second_order_grad']['pairs_tried_for_90pct']}/45` (`33.3%`) | `{t9_10['by_predictor']['additive']['pairs_tried_for_90pct']}/45` (`86.7%`) |

*(At the softer `>0.05` threshold in Arm 7, where `94/280` pairs exceed `0.05`, all rules require `70%–81%` of pairs to reach 90% recall—showing why screening focuses on larger `>0.10` collisions first.)*

---

## 4. Four Plain-English Takeaways & Current Literature Context

1. **Diminishing Returns Explained Earlier Structural Hopes (`0/3` Pre-Sealed; `0/6` Confirmed):**
   When two strong edits run together, they saturate naturally. Once we pitted static maps against a pre-sealed curve that only knows each edit's solo size (`shrunken_sum`), the static map finished behind in all 3 new arms (`-2.0%`, `-1.5%`, `-14.1%`) and held zero statistically confirmed wins across Arms 1–6 (even the two legacy +5% to +6% margins on Llama 320p and Qwen3 Paths cross zero under both pair and edit intervals).
2. **Local Calculus Helps Only on Smooth Cross-Layer Cascades—Not Everywhere:**
   Splitting Arm 7 showed two mechanisms: when disjoint clusters sit in separate layers (`59` collisions), local calculus beat shrinking math (`+9.5%`, pair `[+3.4%, +15.5%]`, edit `[-1.9%, +21.8%]`); when they share layers (`49` collisions), local calculus blew up (`-65.8%`). On Arm 9 steering, local calculus looked good against `shrunken_sum` (`+11.4%`) only because `shrunken_sum` itself performed badly (`-8.6%` vs addition); compared cleanly against simple addition, calculus was just **`+3.8%` (`[-6.9%, +13.6%]`, null)**.
3. **Published Labels (`90/90` vs `0/10`) & Steering Off-Target Drift (`arXiv:2609.06951`):**
   Goodfire cell clusters pass `90/90` decoy tests on examples drawn from the authors' own corpus contexts, `11/20` on targeted counterexamples (`8` failed), and `0/10` on broad textbook drills. On steering, matching vector size with random directions still caused **`{st['random_norm_matched_mean_off_target_abs']:.3f}`** off-target shift vs **`{st['contrastive_mean_off_target_abs']:.3f}`** for behavioral vectors.
4. **Positioned Directly Against Four Verified Papers & Holding Larger Models:**
   * **`arXiv:2610.21261v2` (Ma, Mei & Sala):** Improves MMLU-Pro pairwise SAE ranking (`0.587→0.779`) by fitting predictors to *observed subset responses*—conceptually matching our **4-prompt empirical trial** rather than zero-shot static wiring maps (which go `0/3` vs shrinkage).
   * **`arXiv:2606.27510v2` (Vaidyanathan, Arbour, Mueller, Niekum & Jensen):** Proves activation-patching interaction (`INT`) vanishes only in locally affine regimes and grows with activation distance—clarifying why smooth second-order slopes work on disjoint cross-layer chains (`+9.5%`) yet fail under same-layer overlap (`-65.8%`).
   * **`arXiv:2609.06951v4` (Malla, Choi & Choi):** Tests multi-behavior activation steering (`Llama-3-8B`, `Qwen2.5-7B`) with LLM-judged open-ended outputs and finds steering interferes via model defaults rather than clean vector geometry—consistent with our base-model logit finding (`-23.9%` geometric loss and `{st['random_norm_matched_mean_off_target_abs']:.3f}` random-vector drift).
   * **`arXiv:2407.06483v2` (Kolbeinsson et al., ICLR 2025):** Benchmarks `310` macro-level model intervention compositions across benchmarks—contrasting cleanly with our micro-level baseline (`shrunken_sum` and `4-prompt` collision triage).
   * Multi-GPU **`27B–70B` scaling remains on hold** while we settle why tiny live probes outperform static wiring maps at 8B scale.

---

## 5. Quick Translation Glossary (For Reading [RESULTS.md](file:///home/michael/code/MappingAI/RESULTS.md))

| Technical Term | Plain-English Meaning |
|---|---|
| **Pre-Sealed vs. Unconfirmed** | Arms 7–9 predictions were hashed and pushed to GitHub *before* testing (`pre-sealed`). Legacy Arms 1–6 margins over `shrunken_sum` had their baseline added afterward (`post-hoc`) and overlapping confidence ranges (`unconfirmed`). |
| **Pair vs. Shared-Edit CI** | Uncertainty ranges computed both by treating each pair as a cluster *and* by resampling over the underlying `175` / `14` / `14` individual edits so popular edits do not inflate certainty. |
| **Detection (`Hits/K`) vs. Band Coverage** | **Detection (`40/128`)** counts how many of the real top-128 collisions the predictor ranks in its own top 128; **band coverage (`80.5%`)** checks whether the true outcome landed inside the predicted 95% error bar. |
| **90%-Collision Pair Triage** | How many pairs (`e.g. 12/280 = 4.3%`) must be run live in ranked order to catch at least 90% of serious (`>0.10`) collisions. |
| **4-Prompt Trial (`few_prompt_pair_cal`)** | Measuring the joint effect of Edit A + Edit B directly on 4 separate sample sentences before forecasting fresh held-out prompts. |
"""


def build_pdf_html(m: dict[str, Any], fig8_uri: str) -> str:
    leg = m["leg"]
    f05 = m["f05"]
    la = m["la"]
    lb = m["lb"]
    st = m["st_chk"]
    t7_10 = f05["collision_triage"]["tau_0.10"]

    def _tr(arm: str, kind: str, tail: str, map_add: str, map_shrk: str, outcome: str) -> str:
        return f"<tr><td><strong>{arm}</strong></td><td>{kind}</td><td>{tail}</td><td>{map_add}</td><td>{map_shrk}</td><td>{outcome}</td></tr>"

    tbl_rows = "".join(
        [
            _tr("1. Llama Pilot", "Clusters (16/36p; 14e)", "4 (3p)", "+57.3%", "-3.4% [-29,+9]", "Tie (post-hoc shrinkage matches)"),
            _tr("2. Llama Wide", "Clusters (160/320p; 96e)", "11 (9p)", "+24.5%", "+6.1% [-5,+25]", "<strong>Unconfirmed</strong>; only 5/11 detected"),
            _tr("3. Small GPT-2", "ASPD paths (12/24p; 18e)", "6 (4p)", "-216.0%", "-26.0% [-376,+31]", "Loss (small-sample overfit)"),
            _tr("4. Qwen3 Paths", "ASPD paths (15/30p; 9e)", "95 (15p)", "+18.9%", "+5.2% [-8,+16]", "<strong>Unconfirmed</strong> (edit CI crosses 0)"),
            _tr("5. Qwen3 Wires", "Native wires (15/30p; 10e)", "19 (10p)", "+11.0%", "-13.5% [-32,+8]", "Null (shrinkage explains +12.5% shuf)"),
            _tr("6. Qwen3 Cells", "Native cells (15/30p; 10e)", "16 (10p)", "+1.8%", "-1.4% [-19,+18]", "Near-additive"),
            _tr("7. Llama Tail [Pre-Sealed]", "220 clusters (280/560p; 175e)", f"{m['n_tail_rows']} ({m['n_tail_pairs']}p)", "+30.7%", "<strong>-2.0%</strong> [-11,+3]", "<strong>Loss/Tie</strong>; 40/128 det; <strong>4-Prompt 12/280 triage</strong>"),
            _tr("8. LoRA r=4 [Pre-Sealed]", "14 adapters (45/91p)", f"{la['n_nonadditive_gt_tau']} ({la['n_unique_nonadd_pairs_gt_tau']}p)", "+35.5%", "<strong>-1.5%</strong> [-20,+13]", "<strong>Tie</strong>; <strong>4-Prompt +53.2% (+26.3% vs math)</strong>"),
            _tr("9. Steering [Pre-Sealed]", "14 vectors (45/91p)", f"{lb['n_nonadditive_gt_tau']} ({lb['n_unique_nonadd_pairs_gt_tau']}p)", "-23.9%", "<strong>-14.1%</strong> [-45,+3]", "<strong>Loss</strong>; Calculus +3.8% vs add; <strong>4-Prompt +15.9%</strong>"),
        ]
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Why Static AI Brain Maps Failed to Beat Simple Math — Plain-Language Overview</title>
<style>
  @page {{ size: letter; margin: 0.34in 0.45in; }}
  * {{ box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #1A242B; margin: 0; font-size: 8.5pt; line-height: 1.29; }}
  .page {{ width: 100%; page-break-after: always; }}
  .page:last-child {{ page-break-after: auto; }}
  .top-rule {{ width: 34px; height: 4px; background: #A63A32; margin-bottom: 4px; }}
  .kicker-row {{ display: flex; justify-content: space-between; font-size: 7.15pt; font-weight: 700; letter-spacing: 0.08em; color: #0F6B5D; text-transform: uppercase; margin-bottom: 4px; }}
  h1 {{ font-family: Georgia, "Times New Roman", serif; font-size: 15.2pt; line-height: 1.15; margin: 0 0 4px 0; color: #111B21; }}
  .subtitle {{ font-size: 8.6pt; color: #3B4954; margin: 0 0 6px 0; }}
  h2 {{ font-family: Georgia, "Times New Roman", serif; font-size: 10.3pt; color: #111B21; margin: 6px 0 3px 0; border-bottom: 1px solid #DCE5E5; padding-bottom: 2px; }}
  .kpi-strip {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; margin: 5px 0 6px 0; }}
  .kpi {{ background: #F1F6F5; border-left: 3px solid #0F6B5D; padding: 5px 7px; }}
  .kpi.warn {{ background: #FDF4F3; border-left-color: #A63A32; }}
  .kpi .num {{ font-size: 11.1pt; font-weight: 700; color: #0F6B5D; line-height: 1.12; }}
  .kpi.warn .num {{ color: #A63A32; }}
  .kpi .lbl {{ font-size: 6.95pt; color: #465563; margin-top: 2px; }}
  .callout {{ background: #FBF5F4; border-left: 3.5px solid #A63A32; padding: 5.5px 9px; margin: 4px 0 5px 0; font-size: 8.05pt; }}
  .trust-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin: 4px 0 6px 0; }}
  .trust-card {{ background: #F7F9FA; border: 1px solid #DCE5E5; border-top: 2.5px solid #0F6B5D; border-radius: 3px; padding: 4.5px 7px; font-size: 7.65pt; }}
  .trust-card > strong:first-child {{ color: #0F6B5D; display: block; margin-bottom: 2px; font-size: 7.9pt; }}
  .fig-box {{ margin: 4px 0 2px 0; text-align: center; }}
  .fig-box img {{ width: 100%; max-height: 2.38in; object-fit: contain; border: 1px solid #E2E9EA; border-radius: 3px; }}
  .caption {{ font-size: 7.2pt; color: #4E5D68; text-align: left; margin-top: 2px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 7.2pt; margin: 4px 0 5px 0; }}
  th {{ background: #EBF2F1; color: #13352F; text-align: left; padding: 3.5px 4.5px; font-weight: 700; border-bottom: 1.5px solid #0F6B5D; }}
  td {{ padding: 2.8px 4.5px; border-bottom: 1px solid #E2E9EA; vertical-align: top; }}
  .findings-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 5px; margin: 4px 0 5px 0; }}
  .finding-card {{ background: #F9FBFA; border: 1px solid #DCE5E5; border-left: 3px solid #0F6B5D; border-radius: 3px; padding: 4.5px 7px; font-size: 7.65pt; }}
  .finding-card h3 {{ margin: 0 0 2px 0; font-size: 8.2pt; color: #111B21; font-family: Georgia, "Times New Roman", serif; }}
  .glossary-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 4.5px; margin-top: 3px; }}
  .g-item {{ background: #F7F9FA; border: 1px solid #E2E9EA; border-radius: 3px; padding: 3.5px 6px; font-size: 7.3pt; }}
  .g-item strong {{ color: #0F6B5D; }}
  .footer {{ margin-top: 5px; padding-top: 3px; border-top: 1px solid #DCE5E5; display: flex; justify-content: space-between; font-size: 6.95pt; color: #5C6B75; letter-spacing: 0.04em; text-transform: uppercase; }}
  strong.teal {{ color: #0F6B5D; }}
</style>
</head>
<body>

<div class="page">
  <div class="top-rule"></div>
  <div class="kicker-row">
    <span>Plain-Language Research Summary · Sealed Negative Result (Pre-Reg {m['prereg_sha']})</span>
    <span>01 / Why Static Maps Lost to Shrinkage &amp; 4-Prompt Checks</span>
  </div>
  <h1>Why Static AI Brain Maps Failed to Beat Simple Math—and What Works Instead</h1>
  <p class="subtitle">
    A GitHub pre-registered, SHA-256 sealed empirical study across <strong>{m['n_test_pairs_total']} held-out edit pairs</strong> (<strong>{m['n_all_pairs_total']:,} total pairs</strong>, <strong>{m['n_rows_total']:,} test cases</strong>) on three open AI models—showing a <strong>0-for-3 sealed negative result</strong> for static maps against diminishing-returns math, and a <strong>4-prompt live check</strong> that solves collision screening.
  </p>

  <div class="kpi-strip">
    <div class="kpi warn">
      <div class="num">0 / 3 &amp; 0 / 6</div>
      <div class="lbl">Pre-sealed losses/ties vs. shrinkage (0/6 confirmed legacy)</div>
    </div>
    <div class="kpi warn">
      <div class="num">40/128 vs. 80.5%</div>
      <div class="lbl">Map collision detection (31.2%, behind shuf 44) vs. band coverage</div>
    </div>
    <div class="kpi">
      <div class="num">{t7_10['by_predictor']['few_prompt_pair_cal']['pairs_tried_for_90pct']}/280 (4.3%)</div>
      <div class="lbl">Pairs checked via 4 sample sentences to catch 90% of &gt;0.10 collisions</div>
    </div>
    <div class="kpi">
      <div class="num">90/90 vs. 0/10</div>
      <div class="lbl">Authors' own text contexts vs. broad drills (11/20 tricky probes)</div>
    </div>
  </div>

  <div class="callout">
    <strong>The Core Finding (Sealed Negative Result):</strong> Engineers edit AI models via memory-cell clusters, <strong>LoRA</strong> patches, or <strong>steering</strong> nudges, usually checking edits one at a time. Earlier, internal brain-map wiring appeared to predict combined side effects. When we added a pre-sealed <strong>diminishing-returns formula</strong> (using solo edit size only) and pushed forecast hashes to public GitHub (<code>{m['prereg_sha']}</code>) before clean-checkout evaluation of Arms 7–9, <strong>static maps went 0 for 3</strong>—while testing both edits on just <strong>4 sample sentences</strong> emerged as the clear practical benchmark.
  </div>

  <h2>1. Safeguards &amp; Uncertainty Accounting Across All {m['n_test_pairs_total']} Held-Out Pairs</h2>
  <div class="trust-grid">
    <div class="trust-card">
      <strong>Public Hash Seal Before Reveal</strong>
      Arms 7–9 forecasts were hashed (SHA-256) and pushed to public GitHub (<code>{m['prereg_sha']}</code>) prior to clean-checkout testing—fixing both wins and failures cleanly on the record.
    </div>
    <div class="trust-card">
      <strong>Pair + Shared-Edit Confidence Ranges</strong>
      Because pairs share underlying clusters (175), LoRA patches (14), or vectors (14), margins over diminishing-returns math carry 95% intervals resampled both by pair and by shared edit unit.
    </div>
    <div class="trust-card">
      <strong>Triage Benchmark: Catch 90% Live</strong>
      Instead of just quoting warning-band width, we measure how many pairs (<strong>{t7_10['by_predictor']['few_prompt_pair_cal']['pairs_tried_for_90pct']}/280</strong> for 4 prompts vs. <strong>{t7_10['by_predictor']['shrunken_sum']['pairs_tried_for_90pct']}/280</strong> shrinkage vs. <strong>{t7_10['by_predictor']['additive']['pairs_tried_for_90pct']}/280</strong> solo) catch 90% of collisions &gt;0.10.
    </div>
  </div>

  <h2>2. Empirical Summary: Context Shift, 0/3 Static-Map Margins &amp; 90%-Collision Triage</h2>
  <div class="fig-box">
    <img src="{fig8_uri}" alt="Plain-English Summary of Sealed Negative Result and 90%-Collision Triage" />
    <div class="caption">
      <strong>Figure 1.</strong> (A) Published brain-map labels hold on 90/90 author text slices, 11/20 tricky counterexamples, and 0/10 broad textbook drills. (B) Margin of static structural maps over diminishing-returns math with 95% pair intervals: <strong>0/3 pre-sealed wins</strong> on Arms 7–9, and both legacy +5% to +6% edges (Arms 2, 4) cross zero (<em>Unconfirmed</em>). (C) Screening pairs to catch 90% of serious collisions (&gt;0.10) on Arm 7: 4 sample sentences require only <strong>12/280 pairs (4.3%)</strong> vs. 34 (shrinkage) or 202 (solo magnitude).
    </div>
  </div>

  <div class="footer">
    <span>Mapping Model Behavior · Michael Hernandez · GitHub Pre-Reg {m['prereg_sha']}</span>
    <span>Page 1 / 2</span>
  </div>
</div>

<div class="page">
  <div class="top-rule"></div>
  <div class="kicker-row">
    <span>Plain-Language Research Summary · Complete 9-Arm Record &amp; Literature</span>
    <span>02 / Full Evidence Table, Physics &amp; Held Scale-Up</span>
  </div>
  <h1>Complete 9-Test Evidence, Why 4 Prompts Win &amp; Held 27B–70B Scale-Up</h1>

  <table>
    <thead>
      <tr><th>Test Arm</th><th>Edits (Test/Total Pairs; Edits)</th><th>Collisions</th><th>Map vs. Add</th><th>Map vs. Math [Edit CI]</th><th>Candid Verdict</th></tr>
    </thead>
    <tbody>{tbl_rows}</tbody>
  </table>

  <h2>3. Four Key Takeaways &amp; How This Fits Published Literature</h2>
  <div class="findings-grid">
    <div class="finding-card">
      <h3>1. Detection (40/128) Is Not Warning-Band Coverage (80.5%)</h3>
      In Arm 7 (5,040 rows across 175 communities), 80.5% measures how often the widened 95% band spans true collisions—not detection. Ranking the top 128 predicted collisions spots only <strong>40/128 (31.2%)</strong> with the map, behind scrambled controls (<strong>44/128</strong>) and shrinkage (<strong>43/128</strong>), while 4 prompts find <strong>58/128</strong> (<strong>25/25</strong> at K=25).
    </div>
    <div class="finding-card">
      <h3>2. Real Edits Confirm Shrinkage &amp; Calculus Caveat</h3>
      Rank-4 LoRA (14 adapters) matches simple shrinkage (-1.5% map margin). On steering (14 vectors: 10 contrastive + 4 random), map geometry loses -23.9%, local calculus beats shrinkage (+11.4%) only because shrinkage loses -8.6% to addition (against addition, calculus is just <strong>+3.8%</strong>, null), and random vectors still drift {st['random_norm_matched_mean_off_target_abs']:.3f} vs. {st['contrastive_mean_off_target_abs']:.3f}.
    </div>
    <div class="finding-card">
      <h3>3. Two Physics Regimes &amp; Why 4 Sample Sentences Win</h3>
      Disjoint cross-layer cluster pairs (59 collisions) follow smooth calculus (+9.5% vs. shrinkage), while same-layer overlaps (49 collisions) overshoot (-65.8%). Bypassing both assumptions, <strong>testing 4 sample sentences</strong> wins Arms 7–9 overall (+45.1%, +53.2%, +15.9%) and cuts 90%-collision triage to <strong>4.3%</strong> of pairs (&gt;0.10).
    </div>
    <div class="finding-card">
      <h3>4. Literature Fit &amp; Why 27B–70B Remains On Hold</h3>
      Results engage arXiv <strong>2610.21261</strong> (feature additivity), <strong>2606.27510</strong> (higher-order patching terms), <strong>2609.06951</strong> (steering model-default drift), and <strong>2407.06483</strong> (composable predictors). Until we verify why tiny live probes outperform static maps at 8B scale on one 32 GB GPU, multi-GPU 27B–70B runs stay on hold.
    </div>
  </div>

  <h2>4. Quick Translation Glossary (For Reading Technical Reports)</h2>
  <div class="glossary-grid">
    <div class="g-item"><strong>Pre-Sealed vs. Unconfirmed:</strong> Arms 7–9 were hashed &amp; pushed to GitHub before reveal; Arms 1–6 margins compare post-hoc to shrinkage with CIs crossing zero.</div>
    <div class="g-item"><strong>Pair vs. Edit-Unit CIs:</strong> Resamples uncertainty both across pairs (e.g., 280) and across underlying shared edits (e.g., 175 clusters, 14 adapters, 14 vectors).</div>
    <div class="g-item"><strong>90%-Collision Pair Triage:</strong> Share of pairs run live in ranked order to catch 90% of serious (&gt;0.10) collisions (12/280 via 4 prompts vs. 202/280 solo).</div>
    <div class="g-item"><strong>4-Prompt Trial (<code>few_prompt</code>):</strong> Measuring both edits together on 4 disjoint sample sentences before predicting fresh held-out tasks.</div>
  </div>

  <div class="footer">
    <span>Mapping Model Behavior · Full record in PLAIN_ENGLISH_OVERVIEW.md &amp; RESULTS.md</span>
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

    metrics = _extract_metrics(llama_data, llama100_data, qwen_data, followup_data, real_edits_data)
    fig8_path = make_fig8_plain_english_summary(metrics)
    fig8_uri = _img_data_uri(fig8_path)

    md_path = ROOT_DIR / "PLAIN_ENGLISH_OVERVIEW.md"
    md_path.write_text(build_markdown(metrics), encoding="utf-8")

    html_path = out_dir / "plain_english_project_overview.html"
    html_path.write_text(build_pdf_html(metrics, fig8_uri), encoding="utf-8")

    pdf_path = out_dir / "plain_english_project_overview.pdf"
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

    print("Generated:", fig8_path)
    print("Generated:", md_path)
    print("Generated:", html_path)
    print("Generated:", pdf_path, f"({pdf_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
