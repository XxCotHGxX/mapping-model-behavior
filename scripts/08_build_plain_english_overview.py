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
        "font.size": 9.3,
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

    v100 = llama100_data["part_2a_100group_validation"]
    ledger100 = v100["ledger"]
    corpus_rows = [r for r in ledger100 if r["eval_source"] == "heldout_corpus_slice"]
    synth_rows = [r for r in ledger100 if r["eval_source"] == "independent_synthetic"]

    ledger20 = llama_data["exp_3a_20group_validation"]["ledger"]
    n20_sup = sum(1 for r in ledger20 if "supported" in r["status"])
    n20_orth = sum(1 for r in ledger20 if r["status"] == "orthographic_shortcut")
    n20_con = sum(1 for r in ledger20 if r["status"] == "contradicted")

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
        "n_pairs_total": n_pairs_total,
        "n_rows_total": n_rows_total,
        "n_tail_rows": f05["n_nonadditive_gt_tau"],
        "n_tail_pairs": f05["n_unique_nonadd_pairs_gt_tau"],
    }


def make_fig8_plain_english_summary(m: dict[str, Any]) -> Path:
    """Create a 3-panel, zero-jargon figure covering validity boundaries, all 9 tests, and the 128-collision tail."""
    leg = m["leg"]
    f05 = m["f05"]["models"]
    la = m["la"]["models"]
    lb = m["lb"]["models"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.8, 4.9))
    fig.patch.set_facecolor("white")

    # Panel A: Where Published Brain-Map Labels Hold Up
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
    bars_a = ax1.bar(range(3), vals_a, color=[TEAL, AMBER, CRIMSON], width=0.55)
    ax1.set_xticks(range(3))
    ax1.set_xticklabels(labels_a, fontsize=8.3)
    ax1.set_ylim(0, 122)
    ax1.set_ylabel("Share Passing Random-Decoy Checks (%)")
    ax1.set_title("A. When Do Published Brain-Map Labels Work?\n(Context-shift reality check in Llama-3.1)", fontsize=9.8, fontweight="bold", pad=8)
    notes_a = [
        f"{m['n_corpus_sup']}/{m['n_corpus_tot']} passed\n(100%)",
        f"{m['n20_sup']}/20 passed\n({m['n20_con']} failed)",
        f"{m['n_synth_sup']}/{m['n_synth_tot']} passed\n(too narrow)",
    ]
    for bar, note, v in zip(bars_a, notes_a, vals_a):
        ax1.text(bar.get_x() + bar.get_width() / 2, max(v, 3.0) + 3.0, note, ha="center", va="bottom", fontsize=8.1, fontweight="bold")

    # Panel B: All 9 Locked Tests: Internal Map vs. Diminishing-Returns Formula
    arm_rows = [
        ("Llama Pilot (160)", leg["llama_goodfire_36pair"]["rescored"]["models"]["map_structural"]["mae_reduction_pct_vs_additive"], leg["llama_goodfire_36pair"]["posthoc_shrunken"]["mae_reduction_pct_vs_additive"]),
        ("Llama 320p (1,600)", leg["llama_full100_320pair"]["rescored"]["models"]["map_structural"]["mae_reduction_pct_vs_additive"], leg["llama_full100_320pair"]["posthoc_shrunken"]["mae_reduction_pct_vs_additive"]),
        ("Qwen Path (150)", leg["qwen3_by_rep"]["aspd_oproj"]["rescored"]["models"]["subspace_structural"]["mae_reduction_pct_vs_additive"], leg["qwen3_by_rep"]["aspd_oproj"]["posthoc_shrunken"]["mae_reduction_pct_vs_additive"]),
        ("Qwen Wire (150)", leg["qwen3_by_rep"]["native_oproj"]["rescored"]["models"]["subspace_structural"]["mae_reduction_pct_vs_additive"], leg["qwen3_by_rep"]["native_oproj"]["posthoc_shrunken"]["mae_reduction_pct_vs_additive"]),
        ("Qwen Cell (150)", leg["qwen3_by_rep"]["native_mlp"]["rescored"]["models"]["subspace_structural"]["mae_reduction_pct_vs_additive"], leg["qwen3_by_rep"]["native_mlp"]["posthoc_shrunken"]["mae_reduction_pct_vs_additive"]),
        ("Small GPT-2 (72)", max(-70.0, leg["gpt2_aspd_24pair"]["rescored"]["models"]["aspd_structural"]["mae_reduction_pct_vs_additive"]), max(-70.0, leg["gpt2_aspd_24pair"]["posthoc_shrunken"]["mae_reduction_pct_vs_additive"])),
        ("Llama Tail (5,040)", f05["map_structural"]["mae_reduction_pct_vs_additive"], f05["shrunken_sum"]["mae_reduction_pct_vs_additive"]),
        ("Llama LoRA (540)", la["map_structural"]["mae_reduction_pct_vs_additive"], la["shrunken_sum"]["mae_reduction_pct_vs_additive"]),
        ("Steering (540)", lb["map_structural"]["mae_reduction_pct_vs_additive"], lb["shrunken_sum"]["mae_reduction_pct_vs_additive"]),
    ]
    yb = np.arange(len(arm_rows))
    ax2.barh(yb - 0.18, [r[1] for r in arm_rows], 0.34, color=TEAL, label="Internal Map")
    ax2.barh(yb + 0.18, [r[2] for r in arm_rows], 0.34, color=AMBER, label="Diminishing-Returns Math")
    ax2.axvline(0.0, color="#444444", linewidth=0.9)
    ax2.set_yticks(yb)
    ax2.set_yticklabels([r[0] for r in arm_rows], fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlim(-78, 72)
    ax2.set_xlabel("% Accuracy Gain Over Simple Addition (GPT-2 clipped)")
    ax2.set_title("B. All 9 Locked Tests: Map vs. Simple Math\n(2 map wins, 5 ties/additive, 2 losses)", fontsize=9.8, fontweight="bold", pad=8)
    ax2.legend(frameon=False, fontsize=7.6, loc="lower left")

    # Panel C: Predicting 128 Real Collisions on Llama-3.1
    preds_c = [
        ("Assume\nAdd-Up", f05["additive"]["nonadd_mae"], 100.0 * f05["additive"]["tail_pi95_coverage"], SLATE),
        ("Local Slope\n(Calculus)", f05["second_order_grad"]["nonadd_mae"], 100.0 * f05["second_order_grad"]["tail_pi95_coverage"], "#3B7A8C"),
        ("Diminishing-\nReturns Math", f05["shrunken_sum"]["nonadd_mae"], 100.0 * f05["shrunken_sum"]["tail_pi95_coverage"], AMBER),
        ("Internal\nMap", f05["map_structural"]["nonadd_mae"], 100.0 * f05["map_structural"]["tail_pi95_coverage"], TEAL),
        ("4 Sample\nSentences", f05["few_prompt_pair_cal"]["nonadd_mae"], 100.0 * f05["few_prompt_pair_cal"]["tail_pi95_coverage"], "#0A4A40"),
    ]
    xc = np.arange(len(preds_c))
    vals_c = [p[1] for p in preds_c]
    bars_c = ax3.bar(xc, vals_c, color=[p[3] for p in preds_c], width=0.56)
    ax3.set_xticks(xc)
    ax3.set_xticklabels([p[0] for p in preds_c], fontsize=8.0)
    ax3.set_ylim(0, 0.40)
    ax3.set_ylabel("Error on Colliding Cases (Lower Is Better)")
    ax3.set_title(f"C. Predicting {m['n_tail_rows']} Real Collisions ({m['n_tail_pairs']} Pairs)\n(4 sample sentences beat every formula)", fontsize=9.8, fontweight="bold", pad=8)
    for bar, p in zip(bars_c, preds_c):
        ax3.text(bar.get_x() + bar.get_width() / 2, p[1] + 0.009, f"{p[1]:.3f}\n({p[2]:.0f}% band)", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    fig.tight_layout(pad=1.25, w_pad=1.6)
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

    return rf"""# When Two AI Edits Combine, When Does an Internal Map Predict Side Effects—and When Does Simple Math Do Just as Well?
### A Plain-Language Guide to Our 9-Test Empirical Study (No AI Background Required)

**Author:** Michael Hernandez · **Hardware Used:** 1× Desktop Graphics Card (NVIDIA RTX 5090, 32 GB) · **Models Tested:** Llama-3.1-8B, Qwen3-8B, GPT-2 Small

> **The 30-Second Summary**
>
> Engineers increasingly adjust small parts inside large AI models—turning off groups of memory cells, adding lightweight fine-tuning patches (**LoRA**), or nudging internal signals (**steering**). Normally those edits are tested one at a time. When two edits are applied together, their effects can stop simply adding up.
>
> Rather than claiming one universal forecasting tool works everywhere, we ran **9 digitally locked ("sealed-envelope") benchmark tests** spanning **{m['n_pairs_total']} held-out edit pairs** and **{m['n_rows_total']:,} test predictions** on three open AI models to find out *when* an internal map actually beats simple mathematical shortcuts. The result is an honest mixed record (**2 clear structural wins**, **5 ties/near-additive cases**, and **2 losses**): a simple **"diminishing-returns" rule** explains much of what looked like map signal on routine edits, **testing a pair on just 4 quick sample sentences beats every map and formula**, and **bigger model scale-ups remain on hold** until these 8-billion-dial lessons settle.

---

## 1. Why Combining AI Edits Can Go Wrong (And How We Tested It Honestly)

Think of combining two AI adjustments like giving two medications together. Even if Adjustment A works cleanly alone and Adjustment B works cleanly alone, running both inside the same AI assembly line can produce a smaller effect (diminishing returns), cancel out, or spill over into an unrelated skill.

To prevent ourselves from cherry-picking flattering examples, we locked every prediction rule behind three safeguards:
1. **32 Random Decoys per Published Feature:** Every published "brain-map" cell group had to beat **32 same-sized random groups** from the same AI layers after false-alarm filtering.
2. **Digital Sealed Envelopes (SHA-256 Locking):** Across all **9 tests ({m['n_rows_total']:,} predictions)**, our software wrote and cryptographically locked every forecast *before* running the combined AI edits—including recording all arms where our map failed or tied.
3. **Stronger Non-Structural Baselines:** Alongside our **Scrambled-Map Sanity Check**, we added three direct rivals requested during review:
   * **Diminishing-Returns Formula (`shrunken_sum`):** A simple curve that expects combined edits to saturate slightly based only on each edit's solo size—using **zero information** about where switches sit inside the AI.
   * **Local Slope / Calculus Estimate (`second_order_grad`):** A mathematical measure of how sensitively Edit A changes the exact moment Edit B starts nudging the model.
   * **4-Prompt Pair Check (`few_prompt_pair_cal`):** Measuring both edits together on just **4 separate sample sentences** first, then predicting how they behave on fresh sentences.

---

## 2. What All 9 Locked Tests Showed: An Honest Mixed Record (2 Wins / 5 Ties / 2 Losses)

| Test Arm | What Kind of Edits | Colliding Cases `>0.05` (Pairs) | Does the Internal Map Beat Simple Diminishing-Returns Math? |
|---|---|---:|---|
| **1. Llama Pilot (`36` pairs)** | Goodfire cell clusters | 4 rows (`3` pairs) | **Tie** — Map gains `+57.3%` over addition, but diminishing-returns math gets `+58.7%`. |
| **2. Llama Wide (`320` pairs)** | Goodfire cell clusters | 11 rows (`9` pairs) | **Map win (`+24.5%` vs `+19.6%`)**, *but* early warning bands missed 7/11 collisions (`36.4%`). |
| **3. Small GPT-2 (`24` pairs)** | Learned pathways | 6 rows (`4` pairs) | **Loss** — Small training data caused both formulas to overfit (`3.2×` worse than addition). |
| **4. Qwen3 Learned Paths (`30` pairs)** | Attention-layer pathways | 95 rows (`15` pairs) | **Map win (`+18.9%` vs `+14.4%`, scrambled `+1.2%`)** — Bleed across 32 channels needs the map. |
| **5. Qwen3 Raw Wires (`30` pairs)** | Raw layer wires | 19 rows (`10` pairs) | **Null** — Diminishing-returns math (`+21.5%`) explains why even a scrambled map got `+12.5%`. |
| **6. Qwen3 Single Cells (`30` pairs)** | Native memory cells | 16 rows (`10` pairs) | **Already additive** — Memory cells barely interfere with one another (`0.0224` error). |
| **7. Llama Colliding Tail (`5,040` tests)** | 220 Goodfire clusters | **{m['n_tail_rows']} rows (`{m['n_tail_pairs']}` pairs)** | **Tie overall (`+30.7%` vs `+32.1%`)**, *but* map lowers severe tail error (`0.120` vs `0.141`) & hits **`80.5%` warning-band catch**. **4 sample sentences win overall (`+45.1%`)**. |
| **8. Real Edit: LoRA Patches (`540` tests)** | Rank-4 weight patches | {la['n_nonadditive_gt_tau']} rows ({la['n_unique_nonadd_pairs_gt_tau']} pairs) | **Tie (`+35.5%` vs `+36.5%`)** — Calculus slope improves (`+38.4%`), and **4 sample sentences win (`+53.2%`)**. |
| **9. Real Edit: Steering (`540` tests)** | Nudging hidden signals | {lb['n_nonadditive_gt_tau']} rows ({lb['n_unique_nonadd_pairs_gt_tau']} pairs) | **Map loses (`-23.9%` vs addition)** — **Calculus slope (`+11.4%` vs math, `91.3%` catch)** and **4 sample sentences (`+15.9%`) win**. |

---

## 3. Four Takeaways Explained Without Jargon

1. **A Good Part of Earlier Map "Gains" Was Really Simple Diminishing Returns:**
   Earlier on Qwen3 raw wires, even a scrambled map improved predictions by `12.5%`. Adding our new **Diminishing-Returns Baseline** solved the mystery: because two strong edits naturally saturate slightly when stacked, a non-structural shrinkage rule explains `+21.5%` on Qwen3 raw wires, `+58.7%` on our 36-pair Llama pilot, and matches the overall average accuracy of the map on the new `5,040`-test Llama run (`+32.1%` vs `+30.7%`).
2. **Expanding Collisions From `11` to `128` Exposed Where Structure *and* Calculus Matter:**
   Our earlier `320`-pair test only caught **11 colliding tests** across **9 pairs**, and its fixed-width warning bands covered only **4 out of 11 (`36.4%`)**. By prioritizing pairs already active on the same skills and widening warning bands for larger solo edits, we tested **`128` colliding rows across `94` pairs**: the map lifted collision-band catch rate to **`80.5%`** and cut severe collision error lower than simple shrinkage (`0.1197` vs `0.1406`). Even more revealing: when two disjoint clusters sat in **different layers** (`59` collisions), the **calculus slope estimate beat diminishing-returns math by `+9.5%`**; when clusters overlapped in the **same layers** (`49` collisions), smooth calculus overshot badly (`-65.8%`), showing two physically distinct interaction mechanisms.
3. **Published Brain Maps Pass `90/90` on Author Examples—Far Less Elsewhere:**
   When we tested 100 Goodfire cell clusters on held-out examples from Goodfire's own text distribution, **`90/90` passed decoy checks**. When tested against tricky targeted counterexamples, only **`11/20` held up (`8` contradicted, `1` shortcut)**. And **`0/10`** narrow formula clusters generalized to broad textbook math or copying templates.
4. **Testing 4 Sample Sentences Beats Every Map and Formula on Hard Collisions:**
   Across the colliding Llama tail (**`+45.1%`** overall, **`100%` of the top 25 severe collisions spotted**), LoRA patches (**`+53.2%`**), and activation steering (**`+15.9%`**), trying both edits together on just **4 disjoint prompts** beat every $O(N)$ map, shrinkage, and gradient predictor. On steering, norm-matched random nudges also caused **`0.070`** units of off-target drift (compared to **`0.107`** for real behavioral steering vectors), echoing recent findings (`arXiv:2609.06951`) that steering side effects reflect model defaults rather than vector geometry.

---

## 4. Connecting to Current AI Research & Holding Larger Models

* **How this fits recent studies:** Our 9 tests bridge four active threads: why sparse feature edits fail additivity (`arXiv:2610.21261`), why multi-step paths inside an AI create hidden cross-layer interactions (`arXiv:2606.27510`), why steering vector angles fail to predict interference (`arXiv:2609.06951`), and how composing real interventions (`arXiv:2407.06483`) benefits from tiny 4-prompt validation probes.
* **Why 27B–70B model runs are currently on hold:** Everything above ran locally on a single 32 GB desktop GPU (`Llama-3.1-8B` takes ~16 GB just to load). Larger `27B–70B` models require `54–140+ GB` of multi-GPU server memory, and we are **holding any larger-model runs** until these 8-billion-dial questions are settled. If we later scale up, we will target models that already have public feature/community catalogs (such as `Gemma-2-27B` or `Llama-3.3-70B`) rather than uncataloged weights.

---

## 5. Quick Translation Glossary (For Reading [RESULTS.md](file:///home/michael/code/MappingAI/RESULTS.md))

| Technical Term | Plain-English Meaning |
|---|---|
| **8B / 27B / 70B Parameters** | Number of internal numerical dials inside the AI (8 billion vs. 70 billion). Larger models need more GPU memory just to load. |
| **Goodfire Clusters / ASPD Paths / LoRA / Steering** | Four ways to modify an AI: editing published memory-cell teams, editing layer-wide learned pathways, adding small weight patches (`LoRA`), or nudging signal vectors (`Steering`). |
| **Shrunken Sum (`shrunken_sum`)** | Our non-structural diminishing-returns baseline that shrinks `Edit A + Edit B` using only solo edit sizes. |
| **2nd-Order Grad (`second_order_grad`)** | Calculus cross-term measuring how each edit shifts the sensitivity of the other—accurate for smooth cross-layer cascades, fragile on overlapping switches. |
| **4-Prompt Cal (`few_prompt_pair_cal`)** | Measuring both edits together on just 4 separate sample sentences before predicting held-out tasks. |
| **Tail MAE & Tail PI95 Coverage** | Average error specifically on the harder cases where `Edit A + Edit B` misses by `>0.05` confidence units, and how often our 95% warning band catches the real outcome on those collisions. |
"""


def build_pdf_html(m: dict[str, Any], fig8_uri: str) -> str:
    leg = m["leg"]
    f05 = m["f05"]
    f_str = m["f_str"]
    la = m["la"]
    lb = m["lb"]

    def _tr(arm: str, kind: str, tail: str, map_s: str, shrk_s: str, outcome: str) -> str:
        return f"<tr><td><strong>{arm}</strong></td><td>{kind}</td><td>{tail}</td><td>{map_s}</td><td>{shrk_s}</td><td>{outcome}</td></tr>"

    tbl_rows = "".join(
        [
            _tr("1. Llama Pilot", "Published clusters", "4 (3p)", "+57.3%", "+58.7%", "Tie (shrinkage matches)"),
            _tr("2. Llama 320p", "Published clusters", "11 (9p)", "+24.5%", "+19.6%", "<strong>Map win</strong>; early bands hit 36% tail"),
            _tr("3. Small GPT-2", "Learned paths", "6 (4p)", "-216.0%", "-150.7%", "Loss (small-sample overfit)"),
            _tr("4. Qwen3 Paths", "Learned paths", "95 (15p)", "+18.9%", "+14.4%", "<strong>Map win</strong> (bleeds across 32 channels)"),
            _tr("5. Qwen3 Wires", "Raw layer wires", "19 (10p)", "+11.0%", "+21.5%", "Null (shrinkage explains +12.5% shuf)"),
            _tr("6. Qwen3 Cells", "Memory cells", "16 (10p)", "+1.8%", "+3.2%", "Near-additive"),
            _tr("7. Llama Tail", "220 clusters (5,040r)", f"{m['n_tail_rows']} ({m['n_tail_pairs']}p)", "+30.7%", "+32.1%", "Tie avg; <strong>80.5% tail band</strong>; 4-Prompt +45%"),
            _tr("8. Llama LoRA", "Weight patches (540r)", f"{la['n_nonadditive_gt_tau']} ({la['n_unique_nonadd_pairs_gt_tau']}p)", "+35.5%", "+36.5%", "Tie avg; Slope +38%; <strong>4-Prompt +53%</strong>"),
            _tr("9. Steering", "Signal nudges (540r)", f"{lb['n_nonadditive_gt_tau']} ({lb['n_unique_nonadd_pairs_gt_tau']}p)", "-23.9%", "-8.6%", "Map loses; <strong>Slope +11% vs math</strong>; 4-Prompt +16%"),
        ]
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>When Does an Internal AI Map Predict Edit Side Effects? — Plain-Language Overview</title>
<style>
  @page {{ size: letter; margin: 0.34in 0.46in; }}
  * {{ box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #1A242B; margin: 0; font-size: 8.65pt; line-height: 1.31; }}
  .page {{ width: 100%; page-break-after: always; }}
  .page:last-child {{ page-break-after: auto; }}
  .top-rule {{ width: 34px; height: 4px; background: #0F6B5D; margin-bottom: 4px; }}
  .kicker-row {{ display: flex; justify-content: space-between; font-size: 7.25pt; font-weight: 700; letter-spacing: 0.08em; color: #0F6B5D; text-transform: uppercase; margin-bottom: 4px; }}
  h1 {{ font-family: Georgia, "Times New Roman", serif; font-size: 15.6pt; line-height: 1.15; margin: 0 0 4px 0; color: #111B21; }}
  .subtitle {{ font-size: 8.8pt; color: #3B4954; margin: 0 0 6px 0; }}
  h2 {{ font-family: Georgia, "Times New Roman", serif; font-size: 10.5pt; color: #111B21; margin: 6px 0 3px 0; border-bottom: 1px solid #DCE5E5; padding-bottom: 2px; }}
  .kpi-strip {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; margin: 5px 0 6px 0; }}
  .kpi {{ background: #F1F6F5; border-left: 3px solid #0F6B5D; padding: 5px 7px; }}
  .kpi .num {{ font-size: 11.4pt; font-weight: 700; color: #0F6B5D; line-height: 1.12; }}
  .kpi .lbl {{ font-size: 7.05pt; color: #465563; margin-top: 2px; }}
  .callout {{ background: #F4F8F7; border-left: 3.5px solid #0F6B5D; padding: 6px 9px; margin: 4px 0 5px 0; font-size: 8.2pt; }}
  .trust-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin: 4px 0 6px 0; }}
  .trust-card {{ background: #F7F9FA; border: 1px solid #DCE5E5; border-top: 2.5px solid #0F6B5D; border-radius: 3px; padding: 4.5px 7px; font-size: 7.75pt; }}
  .trust-card > strong:first-child {{ color: #0F6B5D; display: block; margin-bottom: 2px; font-size: 8.0pt; }}
  .fig-box {{ margin: 4px 0 2px 0; text-align: center; }}
  .fig-box img {{ width: 100%; max-height: 2.38in; object-fit: contain; border: 1px solid #E2E9EA; border-radius: 3px; }}
  .caption {{ font-size: 7.3pt; color: #4E5D68; text-align: left; margin-top: 2px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 7.45pt; margin: 4px 0 5px 0; }}
  th {{ background: #EBF2F1; color: #13352F; text-align: left; padding: 3.5px 5px; font-weight: 700; border-bottom: 1.5px solid #0F6B5D; }}
  td {{ padding: 3px 5px; border-bottom: 1px solid #E2E9EA; vertical-align: top; }}
  .findings-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 5px; margin: 4px 0 5px 0; }}
  .finding-card {{ background: #F9FBFA; border: 1px solid #DCE5E5; border-left: 3px solid #0F6B5D; border-radius: 3px; padding: 5px 7px; font-size: 7.8pt; }}
  .finding-card h3 {{ margin: 0 0 2px 0; font-size: 8.4pt; color: #111B21; font-family: Georgia, "Times New Roman", serif; }}
  .glossary-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 4.5px; margin-top: 3px; }}
  .g-item {{ background: #F7F9FA; border: 1px solid #E2E9EA; border-radius: 3px; padding: 3.5px 6px; font-size: 7.45pt; }}
  .g-item strong {{ color: #0F6B5D; }}
  .footer {{ margin-top: 5px; padding-top: 3px; border-top: 1px solid #DCE5E5; display: flex; justify-content: space-between; font-size: 7.05pt; color: #5C6B75; letter-spacing: 0.04em; text-transform: uppercase; }}
  strong.teal {{ color: #0F6B5D; }}
</style>
</head>
<body>

<div class="page">
  <div class="top-rule"></div>
  <div class="kicker-row">
    <span>Plain-Language Research Summary · No AI Background Required</span>
    <span>01 / Mixed Results Across 9 Locked Tests</span>
  </div>
  <h1>When Does an Internal AI Map Predict Edit Side Effects—and When Does Simple Math Tie?</h1>
  <p class="subtitle">
    A digitally locked ("sealed-envelope") scientific study across <strong>{m['n_pairs_total']} edit pairs</strong>, <strong>{m['n_rows_total']:,} test cases</strong>, and three AI models testing whether brain-map wiring actually outperforms simple mathematical shortcuts.
  </p>

  <div class="kpi-strip">
    <div class="kpi">
      <div class="num">2 / 5 / 2</div>
      <div class="lbl">9 locked tests: 2 map wins, 5 ties/additive, 2 losses</div>
    </div>
    <div class="kpi">
      <div class="num">{m['n_tail_rows']} ({m['n_tail_pairs']} pairs)</div>
      <div class="lbl">Real Llama collisions tested (up from 11); 80.5% warning catch</div>
    </div>
    <div class="kpi">
      <div class="num">+45% / +53%</div>
      <div class="lbl">4 sample sentences beat every map &amp; formula on collisions</div>
    </div>
    <div class="kpi">
      <div class="num">90/90 vs. 0/10</div>
      <div class="lbl">Authors' own contexts vs. broad textbook drills (11/20 tricky)</div>
    </div>
  </div>

  <div class="callout">
    <strong>The Core Question:</strong> Engineers routinely tweak AI models without full retraining—turning off neuron clusters, adding lightweight weight patches (<strong>LoRA</strong>), or nudging hidden signals (<strong>steering</strong>). Edits are usually checked one at a time. We ran <strong>9 blind tests</strong> to ask honestly: when two edits combine, does an internal structural map predict collisions better than simple rules like <em>"edits saturate slightly"</em> or <em>"try 4 quick test sentences first"</em>?
  </div>

  <h2>1. How We Tested Without Wishful Thinking (Plus Three Tougher Rivals)</h2>
  <div class="trust-grid">
    <div class="trust-card">
      <strong>32 Decoys &amp; Locked Envelopes</strong>
      Every published cell group had to beat 32 random groups, and all {m['n_rows_total']:,} joint predictions were locked with a digital fingerprint <em>before</em> testing—publishing wins, ties, and failures alike.
    </div>
    <div class="trust-card">
      <strong>New Rival: Diminishing-Returns Math</strong>
      Predicts combined edits flatten out using solo edit sizes alone—knowing zero internal wiring. This exposed earlier cases where even scrambled maps seemed to "help."
    </div>
    <div class="trust-card">
      <strong>New Rivals: Calculus &amp; 4 Sample Prompts</strong>
      Compares a local calculus cross-sensitivity estimate against simply testing both edits together on 4 separate sample sentences before predicting held-out tasks.
    </div>
  </div>

  <h2>2. The Honest Evidence Across All 9 Locked Tests</h2>
  <div class="fig-box">
    <img src="{fig8_uri}" alt="Plain-English 9-Arm Summary" />
    <div class="caption">
      <strong>Figure 1.</strong> (Left) Published labels pass 90/90 on examples from the catalog authors' own text, 11/20 on tricky counterexamples, and 0/10 on broad textbook drills. (Middle) Across all 9 locked tests, diminishing-returns math (orange) explains much of the error reduction previously credited to maps (teal), leaving 2 genuine map wins, 5 ties/additive cases, and 2 losses. (Right) On {m['n_tail_rows']} real Llama collisions ({m['n_tail_pairs']} pairs), testing 4 sample sentences achieves far lower error (0.036) than any formula.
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
    <span>Plain-Language Research Summary · Honest Record &amp; Next Steps</span>
    <span>02 / Complete Table, Findings &amp; Held Scale-Up</span>
  </div>
  <h1>The Complete 9-Test Record &amp; Why Larger Models Are On Hold</h1>

  <table>
    <thead>
      <tr><th>Locked Test</th><th>Edit Type (Test Size)</th><th>Collisions</th><th>Map vs. Add</th><th>Math Rule</th><th>Honest Outcome</th></tr>
    </thead>
    <tbody>{tbl_rows}</tbody>
  </table>

  <h2>3. Four Key Lessons &amp; How This Connects to Current Research</h2>
  <div class="findings-grid">
    <div class="finding-card">
      <h3>Lesson 1: Diminishing Returns Explains Most Map "Gains"</h3>
      Our new diminishing-returns math explains why scrambled maps earlier gained +12.5% on raw Qwen3 wires (+21.5% from simple math) and matches the map on average across our {f05['n_scored']:,}-test Llama follow-up (+32.1% vs. +30.7%).
    </div>
    <div class="finding-card">
      <h3>Lesson 2: Where Structure &amp; Calculus Still Win</h3>
      When edits overlap poorly on severe collisions ({m['n_tail_rows']} cases), the map lowers tail error (0.120 vs. 0.141) and hits <strong class="teal">80.5% warning-band catch</strong> (up from 36.4%). On separate-layer paths (59 cases) and steering, calculus beats math by <strong class="teal">+9.5% and +11.4%</strong>—before failing under same-layer overlap (−65.8%).
    </div>
    <div class="finding-card">
      <h3>Lesson 3: Real Edits Confirm Steering Limits &amp; 4-Prompt Power</h3>
      Rank-4 LoRA patches follow diminishing returns (+36.5%). Signal steering vector angles fail (−23.9%) and random nudges still shift other tasks by {m['st_chk']['random_norm_matched_mean_off_target_abs']:.3f} vs. {m['st_chk']['contrastive_mean_off_target_abs']:.3f} (matching arXiv:2609.06951). Trying <strong>4 sample sentences</strong> wins every interacting arm (+45% to +53%).
    </div>
    <div class="finding-card">
      <h3>Lesson 4: Bigger Models On Hold Until 8B Settles</h3>
      Everything here ran on a 32 GB desktop card. Multi-GPU 27B–70B runs (54–140+ GB) are <strong>on hold</strong> until these 8B findings settle—and if later scaled, should target models with public parts catalogs (matching arXiv:2610.21261, 2606.27510, 2407.06483).
    </div>
  </div>

  <h2>4. Quick Translation Glossary (For Reading the Technical Attachments)</h2>
  <div class="glossary-grid">
    <div class="g-item"><strong>8B / 27B / 70B Parameters:</strong> Total learned numerical dials in an AI (8 billion vs. 70 billion). Bigger models exceed desktop GPU memory.</div>
    <div class="g-item"><strong>LoRA vs. Steering vs. Clusters:</strong> Three edit styles tested—adding small weight patches, nudging hidden layer signals, or dialing down neuron teams.</div>
    <div class="g-item"><strong>Diminishing-Returns Math:</strong> Non-structural baseline shrinking <code>Edit A + Edit B</code> using only each edit's solo strength.</div>
    <div class="g-item"><strong>Local Calculus Slope:</strong> Measures how sensitively one edit changes right as the second edit starts—accurate on smooth cascades, brittle on overlaps.</div>
    <div class="g-item"><strong>Collisions (&gt;0.05) &amp; Warning Band:</strong> Cases where combined outputs miss <code>A + B</code> by over 0.05 logits, and how often the 95% band catches them.</div>
    <div class="g-item"><strong>Sealed Envelopes (SHA-256):</strong> Tamper-proof digital fingerprints locking all {m['n_rows_total']:,} predictions before running tests.</div>
  </div>

  <div class="footer">
    <span>Mapping Model Behavior · Full details in PLAIN_ENGLISH_OVERVIEW.md &amp; RESULTS.md</span>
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
