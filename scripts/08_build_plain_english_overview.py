"""Generate plain-English overview, fig8, and 2-page PDF across all 12 arms (including fresh pre-reg 44b0643)."""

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
        "font.size": 8.9,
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
    followup_data: dict[str, Any],
    real_edits_data: dict[str, Any],
    fresh_tail_data: dict[str, Any],
    fresh_re_data: dict[str, Any],
) -> dict[str, Any]:
    leg = followup_data["legacy_shrinkage_and_tail_audits"]
    f05 = followup_data["scores_tau_0.05"]
    la = real_edits_data["arm_a_lora_r4"]["scores_tau_0.05"]
    lb = real_edits_data["arm_b_steering"]["scores_tau_0.05"]
    s10 = fresh_tail_data["scores_tau_0.05"]
    s11 = fresh_re_data["arm_11_fresh_lora_r4"]["scores_tau_0.05"]
    s12 = fresh_re_data["arm_12_fresh_steering"]["scores_tau_0.05"]
    st9 = real_edits_data["arm_b_steering"]["arxiv_2609_06951_random_vs_contrastive"]
    st12 = fresh_re_data["arm_12_fresh_steering"]["arxiv_2609_06951_random_vs_contrastive"]
    repro_prereg = followup_data.get("preregistration", {})
    fresh_prereg = fresh_tail_data.get("preregistration", {})

    v100 = llama100_data["part_2a_100group_validation"]["ledger"]
    corpus_rows = [r for r in v100 if r["eval_source"] == "heldout_corpus_slice"]
    synth_rows = [r for r in v100 if r["eval_source"] == "independent_synthetic"]

    l20 = llama_data["exp_3a_20group_validation"]["ledger"]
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
        "la": la,
        "lb": lb,
        "s10": s10,
        "s11": s11,
        "s12": s12,
        "st9": st9,
        "st12": st12,
        "n_corpus_sup": sum(1 for r in corpus_rows if r["status"] == "supported"),
        "n_corpus_tot": len(corpus_rows),
        "n_synth_sup": sum(1 for r in synth_rows if r["status"] == "supported"),
        "n_synth_tot": len(synth_rows),
        "n20_sup": sum(1 for r in l20 if "supported" in r["status"]),
        "n20_con": sum(1 for r in l20 if r["status"] == "contradicted"),
        "n_test_pairs_total": n_test_pairs_total,
        "n_all_pairs_total": n_all_pairs_total,
        "n_rows_total": n_rows_total,
        "repro_sha": repro_prereg.get("preregistered_git_commit", "d9932bc")[:10],
        "fresh_sha": fresh_prereg.get("preregistered_git_commit", "44b0643")[:10],
        "gh_url": fresh_prereg.get("github_remote_url", "https://github.com/XxCotHGxX/mapping-model-behavior").replace(".git", ""),
    }


def make_fig8_plain_english_summary(m: dict[str, Any]) -> Path:
    """3-panel plain-English summary: label validity, 0/12 map margins vs shrinkage, and zero-run triage vs random."""
    leg, f05, la, lb = m["leg"], m["f05"], m["la"], m["lb"]
    s10, s11, s12 = m["s10"], m["s11"], m["s12"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.2, 5.25))
    fig.patch.set_facecolor("white")

    # Panel A: Published Brain-Map Label Validity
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
    ax1.set_xticklabels(labels_a, fontsize=8.0)
    ax1.set_ylim(0, 122)
    ax1.set_ylabel("Share Passing Random-Decoy Checks (%)")
    ax1.set_title("A. When Do Published Brain-Map Labels Work?\n(Context-shift boundary in Llama-3.1)", fontsize=9.4, fontweight="bold", pad=8)
    for bar, note, v in zip(
        bars_a,
        [f"{m['n_corpus_sup']}/{m['n_corpus_tot']} passed\n(100%)", f"{m['n20_sup']}/20 passed\n({m['n20_con']} failed)", f"{m['n_synth_sup']}/{m['n_synth_tot']} passed\n(too narrow)"],
        vals_a,
    ):
        ax1.text(bar.get_x() + bar.get_width() / 2, max(v, 3.0) + 3.0, note, ha="center", va="bottom", fontsize=7.9, fontweight="bold")

    # Panel B: Static Map Margin vs. Shrinkage Math Across All 12 Arms
    arm_specs = [
        ("1. Llama Pilot [loc]", leg["llama_goodfire_36pair"]["posthoc_shrunken"]["struct_pct_vs_shrunken"], leg["llama_goodfire_36pair"]["posthoc_shrunken"]["struct_vs_shrunken_pair_ci_low"], leg["llama_goodfire_36pair"]["posthoc_shrunken"]["struct_vs_shrunken_pair_ci_high"]),
        ("2. Llama Wide [loc]", leg["llama_full100_320pair"]["posthoc_shrunken"]["struct_pct_vs_shrunken"], leg["llama_full100_320pair"]["posthoc_shrunken"]["struct_vs_shrunken_pair_ci_low"], leg["llama_full100_320pair"]["posthoc_shrunken"]["struct_vs_shrunken_pair_ci_high"]),
        ("3. Small GPT-2 [loc]", leg["gpt2_aspd_24pair"]["posthoc_shrunken"]["struct_pct_vs_shrunken"], leg["gpt2_aspd_24pair"]["posthoc_shrunken"]["struct_vs_shrunken_pair_ci_low"], leg["gpt2_aspd_24pair"]["posthoc_shrunken"]["struct_vs_shrunken_pair_ci_high"]),
        ("4. Qwen3 Paths [loc]", leg["qwen3_by_rep"]["aspd_oproj"]["posthoc_shrunken"]["struct_pct_vs_shrunken"], leg["qwen3_by_rep"]["aspd_oproj"]["posthoc_shrunken"]["struct_vs_shrunken_pair_ci_low"], leg["qwen3_by_rep"]["aspd_oproj"]["posthoc_shrunken"]["struct_vs_shrunken_pair_ci_high"]),
        ("5. Qwen3 Wires [loc]", leg["qwen3_by_rep"]["native_oproj"]["posthoc_shrunken"]["struct_pct_vs_shrunken"], leg["qwen3_by_rep"]["native_oproj"]["posthoc_shrunken"]["struct_vs_shrunken_pair_ci_low"], leg["qwen3_by_rep"]["native_oproj"]["posthoc_shrunken"]["struct_vs_shrunken_pair_ci_high"]),
        ("6. Qwen3 Cells [loc]", leg["qwen3_by_rep"]["native_mlp"]["posthoc_shrunken"]["struct_pct_vs_shrunken"], leg["qwen3_by_rep"]["native_mlp"]["posthoc_shrunken"]["struct_vs_shrunken_pair_ci_low"], leg["qwen3_by_rep"]["native_mlp"]["posthoc_shrunken"]["struct_vs_shrunken_pair_ci_high"]),
        ("7. Llama Tail [repro]", f05["models"]["map_structural"]["mae_reduction_pct_vs_shrunken"], f05["models"]["map_structural"]["mae_reduction_vs_shrunken_ci_low"], f05["models"]["map_structural"]["mae_reduction_vs_shrunken_ci_high"]),
        ("8. Llama LoRA [repro]", la["models"]["map_structural"]["mae_reduction_pct_vs_shrunken"], la["models"]["map_structural"]["mae_reduction_vs_shrunken_ci_low"], la["models"]["map_structural"]["mae_reduction_vs_shrunken_ci_high"]),
        ("9. Steering [repro]", lb["models"]["map_structural"]["mae_reduction_pct_vs_shrunken"], lb["models"]["map_structural"]["mae_reduction_vs_shrunken_ci_low"], lb["models"]["map_structural"]["mae_reduction_vs_shrunken_ci_high"]),
        ("10. Fresh Tail [pre-reg]", s10["models"]["map_structural"]["mae_reduction_pct_vs_shrunken"], s10["models"]["map_structural"]["mae_reduction_vs_shrunken_ci_low"], s10["models"]["map_structural"]["mae_reduction_vs_shrunken_ci_high"]),
        ("11. Fresh LoRA [pre-reg]", s11["models"]["map_structural"]["mae_reduction_pct_vs_shrunken"], s11["models"]["map_structural"]["mae_reduction_vs_shrunken_ci_low"], s11["models"]["map_structural"]["mae_reduction_vs_shrunken_ci_high"]),
        ("12. Fresh Steer [pre-reg]", s12["models"]["map_structural"]["mae_reduction_pct_vs_shrunken"], s12["models"]["map_structural"]["mae_reduction_vs_shrunken_ci_low"], s12["models"]["map_structural"]["mae_reduction_vs_shrunken_ci_high"]),
    ]
    yb = np.arange(len(arm_specs))
    pts = [r[1] for r in arm_specs]
    p_lo = [r[2] for r in arm_specs]
    p_hi = [r[3] for r in arm_specs]
    ax2.axvline(0.0, color="#222222", linewidth=1.1)
    ax2.axhline(5.5, color="#AAAAAA", linestyle=":", linewidth=0.8)
    ax2.axhline(8.5, color=TEAL, linestyle="--", linewidth=0.95)
    ax2.barh(yb, pts, height=0.60, color=[AMBER if v > 0 else CRIMSON for v in pts], alpha=0.88)
    for idx, (pt, lo, hi) in enumerate(zip(pts, p_lo, p_hi)):
        lo_c, hi_c = max(-36.0, lo), min(28.0, hi)
        ax2.plot([lo_c, hi_c], [idx, idx], color="#1A242B", linewidth=1.35)
        ax2.plot([hi_c, hi_c], [idx - 0.16, idx + 0.16], color="#1A242B", linewidth=1.2)
        if lo >= -36.0:
            ax2.plot([lo_c, lo_c], [idx - 0.16, idx + 0.16], color="#1A242B", linewidth=1.2)
        lbl = f"{pt:+.1f}%" + (" (unconf.)" if pt > 0 else "")
        ax2.text(min(28.5, max(1.4, hi_c + 1.2)), idx, lbl, va="center", ha="left", fontsize=6.75, fontweight="bold")
    ax2.set_yticks(yb)
    ax2.set_yticklabels([r[0] for r in arm_specs], fontsize=7.0)
    ax2.invert_yaxis()
    ax2.set_xlim(-37.0, 44.5)
    ax2.set_xlabel("% Margin vs. Shrinkage Math (95% Pair CI)")
    ax2.set_title("B. Does Static Structure Beat Shrinkage?\n(0/3 fresh pre-reg; 0/12 confirmed)", fontsize=9.4, fontweight="bold", pad=8)

    # Panel C: Zero-Joint-Run Screening Order (Arm 7 & Arm 10 τ=0.10 vs Random Order!)
    t7 = f05["collision_triage"]["tau_0.10"]
    t10 = s10["collision_triage"]["tau_0.10"]
    cats = ["Random\nOrder", "Solo Size\n(0 joint)", "Brain Map\n(0 joint)", "Shrinkage\nMath (0 joint)"]
    v7 = [
        t7["random_order_pct_pairs"],
        t7["by_predictor"]["additive"]["pct_pairs_tried_for_90pct"],
        t7["by_predictor"]["map_structural"]["pct_pairs_tried_for_90pct"],
        t7["by_predictor"]["shrunken_sum"]["pct_pairs_tried_for_90pct"],
    ]
    v10 = [
        t10["random_order_pct_pairs"],
        t10["by_predictor"]["additive"]["pct_pairs_tried_for_90pct"],
        t10["by_predictor"]["map_structural"]["pct_pairs_tried_for_90pct"],
        t10["by_predictor"]["shrunken_sum"]["pct_pairs_tried_for_90pct"],
    ]
    lbls7 = [f"{t7['random_order_expected_pairs']:.0f}", str(t7["by_predictor"]["additive"]["pairs_tried_for_90pct"]), str(t7["by_predictor"]["map_structural"]["pairs_tried_for_90pct"]), str(t7["by_predictor"]["shrunken_sum"]["pairs_tried_for_90pct"])]
    lbls10 = [f"{t10['random_order_expected_pairs']:.0f}", str(t10["by_predictor"]["additive"]["pairs_tried_for_90pct"]), str(t10["by_predictor"]["map_structural"]["pairs_tried_for_90pct"]), str(t10["by_predictor"]["shrunken_sum"]["pairs_tried_for_90pct"])]

    xc = np.arange(len(cats))
    bw = 0.36
    b7 = ax3.bar(xc - bw / 2, v7, bw, color=AMBER, label="Arm 7 Repro (11/12 of 280)")
    b10 = ax3.bar(xc + bw / 2, v10, bw, color=TEAL, label="Arm 10 Pre-Reg (3/3 of 280)")
    ax3.set_xticks(xc)
    ax3.set_xticklabels(cats, fontsize=7.5)
    ax3.set_ylim(0, 102)
    ax3.set_ylabel("% of 280 Pairs Sent to 4-Prompt Check")
    ax3.set_title("C. Two-Stage Triage (τ>0.10, 0 Joint Runs)\n(Shrinkage orders → 4-prompt confirms)", fontsize=9.4, fontweight="bold", pad=8)
    for bar, txt, pct in zip(b7, lbls7, v7):
        ax3.text(bar.get_x() + bar.get_width() / 2, pct + 1.5, f"{txt}/280", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=AMBER)
    for bar, txt, pct in zip(b10, lbls10, v10):
        ax3.text(bar.get_x() + bar.get_width() / 2, pct + 1.5, f"{txt}/280", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=TEAL)
    ax3.legend(frameon=False, fontsize=7.2, loc="upper right")

    fig.tight_layout(pad=1.15, w_pad=1.45)
    out = FIGURES_DIR / "fig8_plain_english_summary.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def build_markdown(m: dict[str, Any]) -> str:
    f05, la, lb = m["f05"], m["la"], m["lb"]
    s10, s11, s12 = m["s10"], m["s11"], m["s12"]
    t7 = f05["collision_triage"]["tau_0.10"]
    t10 = s10["collision_triage"]["tau_0.10"]
    st9, st12 = m["st9"], m["st12"]

    return rf"""# Why Static AI Brain Maps Failed to Beat Simple Math—and the Two-Stage Check That Actually Helps
### A Plain-Language Guide to Our 12-Test Study (No AI Background Required)

**Author:** Michael Hernandez · **Hardware:** 1× Desktop GPU (RTX 5090, 32 GB) · **Repo:** [{m['gh_url']}]({m['gh_url']}) · **Fresh Pre-Registration:** `{m['fresh_sha']}` · **Repro Check:** `{m['repro_sha']}`

> **The 30-Second Summary**
>
> Engineers tweak large AI models by dialing down memory-cell clusters, adding small weight patches (**LoRA**), or nudging hidden signals (**steering**). Edits are normally checked one at a time, so combining two edits can trigger unexpected side effects.
>
> Across **12 sealed benchmark tests** (**`{m['n_test_pairs_total']:,}` held-out edit pairs / `{m['n_all_pairs_total']:,}` total pairs, `{m['n_rows_total']:,}` test cases**), we tested whether internal brain-map wiring beats a simple **"diminishing-returns" formula** (`shrunken_sum`) that only knows each edit's solo size. To earn the **pre-registered** label genuinely, our final 3 tests (**Arms 10–12**) used **brand-new sentences and brand-new edit pairs**, with locked digital fingerprints pushed publicly to GitHub (`{m['fresh_sha']}`) *before* running the held-out tests once.
>
> **Bottom line:**
> * **Static brain maps went `0 for 3`** on our fresh pre-registered tests (and **`0 for 12` confirmed overall**—including a clear `-10.2%` loss on fresh LoRA weight patches).
> * **What actually works (two-stage triage):** On sparse neuron-cluster collisions (`>0.10`), the diminishing-returns formula uses **zero combined runs** to sort pairs so **`34/280` (`12.1%`)** checks catch `11/12` serious collisions in Arm 7 (vs **`237.8`** random order and **`202`** solo size), and **`3/280` (`1.1%`)** catch `3/3` in fresh Arm 10 (vs **`210.8`** random and **`130`** solo size). A quick **4-sentence combined check** then confirms those top flagged pairs. (In dense real-edit arms and at softer `>0.05` thresholds, savings are modest or absent.)
> * Larger **27B–70B multi-GPU runs remain on hold** until these 8B findings settle.

---

## 1. Three Honest Evidence Tiers (Clearly Separated)

To make sure nothing is overstated, our 12 tests are grouped by exactly *when* their digital fingerprints were published:
1. **Local Seal (Arms 1–6; `233/470` pairs, `2,282` tests):** Sealed locally before first reveal; the diminishing-returns baseline was added afterward (`post-hoc`).
2. **Reproducibility Check (Arms 7–9; `370/742` pairs, `6,120` tests):** Sealed locally before first reveal; hashes were published publicly at `{m['repro_sha']}` and reproduced identically from a clean checkout (`d70a100`).
3. **Genuine Public Pre-Registration (Arms 10–12; `400/800` fresh pairs, `6,480` tests):** 100% disjoint fresh sentences (`0` overlap with `299` earlier sentences) and fresh pairs (`0` overlap with `890` earlier Goodfire pairs; fresh LoRA bands/seeds; fresh steering layers `L10/L14/L18`). Digital fingerprints pushed publicly at **`{m['fresh_sha']}`** *before* the held-out tests ran once.

---

## 2. All 12 Tests Under One Fair Uncertainty Rule (**`0 / 3` Fresh Pre-Reg; `0 / 12` Confirmed**)

Every method is judged by the **exact same rule**: to count as **confirmed**, *both* the pair-by-pair 95% confidence range **and** the shared-edit 95% confidence range over diminishing-returns math must stay above zero.

| Test Arm | Tier | Collisions `>0.05` (Pairs) | Map vs. Math (`pair` · `edit` CI) | Candid Outcome |
|---|---|---:|---|---|
| **1. Llama Pilot** (`16/36p`, `14u`) | Local | 4 (`3p`) | `-3.4%` (`[-20.5,+2.7]` · `[-29.3,+9.2]`) | Null (shrinkage matches) |
| **2. Llama Wide** (`160/320p`, `96u`) | Local | 11 (`9p`) | `+6.1%` (`[-3.1,+15.8]` · `[-5.3,+24.5]`) | **Unconfirmed** (crosses zero) |
| **3. Small GPT-2** (`12/24p`, `18u`) | Local | 6 (`4p`) | `-26.0%` (`[-141,+14]` · `[-376,+31]`) | Loss (small-sample overfit) |
| **4. Qwen3 Paths** (`15/30p`, `9u`) | Local | 95 (`15p`) | `+5.2%` (`[-1.9,+10.6]` · `[-7.9,+15.9]`) | **Unconfirmed** (crosses zero) |
| **5. Qwen3 Wires** (`15/30p`, `10u`) | Local | 19 (`10p`) | `-13.5%` (`[-26.2,-0.0]` · `[-32.4,+7.7]`) | Null (shrinkage explains scrambled map) |
| **6. Qwen3 Cells** (`15/30p`, `10u`) | Local | 16 (`10p`) | `-1.4%` (`[-11.4,+8.5]` · `[-19.4,+17.8]`) | Near-additive |
| **7. Llama Tail** (`280/560p`, `175u`) | Repro | 128 (`94p`) | `-2.0%` (`[-5.6,+1.4]` · `[-10.7,+3.0]`) | Null; detects `40/128` vs `44` scrambled; 4-prompt `+19.1%` *(pair-only)* |
| **8. Llama LoRA** (`45/91p`, `14u`) | Repro | 144 (`41p`) | `-1.5%` (`[-11.2,+6.5]` · `[-20.1,+12.5]`) | Null; 4-prompt **`+26.3%` confirmed** |
| **9. Steering** (`45/91p`, `14u`) | Repro | 46 (`29p`) | `-14.1%` (`[-32.2,-1.1]` · `[-45.1,+3.4]`) | Map loses (`-23.9%` vs add); Grad/4-prompt **confirmed vs math** |
| **10. Fresh Tail** (`280/560p`, `155u`) | **Pre-reg** | 41 (`32p`) | `+0.1%` (`[-0.7,+0.8]` · `[-2.0,+1.5]`) | **Unconfirmed**; 4-prompt `+0.6%` *(pair-only)*; **2-stage `3/280`** |
| **11. Fresh LoRA** (`60/120p`, `16u`) | **Pre-reg** | 112 (`47p`) | **`-10.2%` (`[-15.9,-5.5]` · `[-26.5,-0.7]`)** | **Confirmed loss**; 4-prompt **`+18.2%` confirmed** |
| **12. Fresh Steer** (`60/120p`, `16u`) | **Pre-reg** | 47 (`32p`) | `+4.6%` (`[-0.6,+9.1]` · `[-5.4,+12.2]`) | **Unconfirmed**; Grad & 4-prompt **confirmed** |

---

## 3. Why the Two-Stage Pipeline Replaces "12/280"

A subtle trap in our earlier summary was listing `12/280` next to the 4-prompt check: **sorting pairs by the 4-prompt check means you already ran all `280` pairs on 4 sentences!** So the 4-prompt check is our **reference measurement** (every pair probed), not a shortcut count.

The genuinely useful workflow uses **diminishing-returns math (`0` combined runs)** to sort pairs first, then runs **4-sentence confirmation checks** only on the riskiest pairs:

| Test & Serious Collisions (`>0.10`) | Random Order (average) | Solo Size (0 joint) | Brain Map (0 joint) | **Two-Stage (`Shrinkage` → `4-Prompt`)** | 4-Prompt Reference *(all pairs probed)* |
|---|---:|---:|---:|---:|---:|
| **Arm 7 Repro** (need `11/12` of `280`) | `{t7['random_order_expected_pairs']:.1f}` (`84.9%`) | `{t7['by_predictor']['additive']['pairs_tried_for_90pct']}` (`72.1%`) | `{t7['by_predictor']['map_structural']['pairs_tried_for_90pct']}` (`12.5%`) | **`{t7['by_predictor']['shrunken_sum']['pairs_tried_for_90pct']}/280` (`12.1%`)** | `12/280` *(all 280 probed)* |
| **Arm 10 Fresh Pre-Reg** (need `3/3` of `280`) | `{t10['random_order_expected_pairs']:.1f}` (`75.3%`) | `{t10['by_predictor']['additive']['pairs_tried_for_90pct']}` (`46.4%`) | `{t10['by_predictor']['map_structural']['pairs_tried_for_90pct']}` (`1.1%`) | **`{t10['by_predictor']['shrunken_sum']['pairs_tried_for_90pct']}/280` (`1.1%`)** *(small n=3)* | `3/280` *(all 280 probed)* |

*Where it does **not** save much:* In smaller/denser real-edit sets (Arms 8, 9, 11, 12 at `>0.10`: `30–50` of `45–60` pairs, and on Arm 12 solo size `26/60` beats shrinkage `33/60`) and at the softer `>0.05` cutoff (`161–215/280`), most pairs collide anyway, so sorting provides little reduction.

---

## 4. Plain-English Takeaways & Full-Paper Literature Context

1. **Detection (`40/128`) ≠ Warning-Band Coverage (`80.5%`):** In Arm 7, `80.5%` measures how often the widened error bar covered true collisions; ranking the top 128 predicted collisions actually caught **`40/128` (`31.2%`)** with the map vs **`44/128` (`34.4%`)** scrambled and **`58/128`** with the 4-prompt reference.
2. **Random Steering Drift Replicates at ~65%–70%:** Matching vector length with random noise still caused **`{st9['random_norm_matched_mean_off_target_abs']:.3f}`** off-target shift vs **`{st9['contrastive_mean_off_target_abs']:.3f}`** real steering in Arm 9 (`L12/L20`), and **`{st12['random_norm_matched_mean_off_target_abs']:.3f}` vs `{st12['contrastive_mean_off_target_abs']:.3f}`** in fresh Arm 12 (`L10/L14/L18`).
3. **Published Labels Hold Narrowly (`90/90` vs `0/10`):** Goodfire clusters pass `90/90` decoy checks on the authors' own text slices, `11/20` on tricky counterexamples (`8` failed), and `0/10` on broad textbook drills.
4. **Verified Against Four Full Papers (`TMLR` target):** **Ma, Mei & Sala (`arXiv:2610.21261v2`)** fit pairwise SAE models using *384–1,024 observed joint runs*; **Vaidyanathan et al. (`arXiv:2606.27510v2`, NeurIPS 2026)** prove interaction equals path-averaged curvature (`δ_M^T H̄ δ_B`); **Malla, Choi & Choi (`arXiv:2609.06951v4`)** show geometry explains `R² ≤ 0.15` out-of-sample across 380 behavior pairs; **Kolbeinsson et al. (`arXiv:2407.06483v2`, ICLR 2025)** test `417` sequential compositions and find LoRA fragile. Multi-GPU **`27B–70B` runs remain on hold**.
"""


def build_pdf_html(m: dict[str, Any], fig8_uri: str) -> str:
    leg, f05, la, lb = m["leg"], m["f05"], m["la"], m["lb"]
    s10, s11, s12 = m["s10"], m["s11"], m["s12"]
    t7 = f05["collision_triage"]["tau_0.10"]
    t10 = s10["collision_triage"]["tau_0.10"]
    st9, st12 = m["st9"], m["st12"]

    def _tr(arm: str, tier: str, col: str, margin: str, outcome: str) -> str:
        return f"<tr><td><strong>{arm}</strong></td><td>{tier}</td><td>{col}</td><td>{margin}</td><td>{outcome}</td></tr>"

    tbl_rows = "".join(
        [
            _tr("1. Llama Pilot (16/36p)", "Local", "4 (3p)", "-3.4% [-29,+9]", "Null (shrinkage matches)"),
            _tr("2. Llama Wide (160/320p)", "Local", "11 (9p)", "+6.1% [-5,+25]", "<strong>Unconfirmed</strong> (crosses 0)"),
            _tr("3. Small GPT-2 (12/24p)", "Local", "6 (4p)", "-26.0% [-376,+31]", "Loss (small-sample overfit)"),
            _tr("4. Qwen3 Paths (15/30p)", "Local", "95 (15p)", "+5.2% [-8,+16]", "<strong>Unconfirmed</strong> (crosses 0)"),
            _tr("5. Qwen3 Wires (15/30p)", "Local", "19 (10p)", "-13.5% [-32,+8]", "Null (shrk explains shuf)"),
            _tr("6. Qwen3 Cells (15/30p)", "Local", "16 (10p)", "-1.4% [-19,+18]", "Near-additive"),
            _tr("7. Llama Tail (280/560p)", "Repro", "128 (94p)", "-2.0% [-11,+3]", "Null; 40/128 vs 44 shuf; <strong>2-stage 34/280</strong>"),
            _tr("8. Llama LoRA (45/91p)", "Repro", "144 (41p)", "-1.5% [-20,+13]", "Null; 4-prompt <strong>+26.3% confirmed</strong>"),
            _tr("9. Steering (45/91p)", "Repro", "46 (29p)", "-14.1% [-45,+3]", "Loss; Grad &amp; 4p confirmed vs math"),
            _tr("10. Fresh Tail (280/560p)", "<strong>Pre-reg</strong>", "41 (32p)", "+0.1% [-2,+2]", "<strong>Unconf.</strong>; <strong>2-stage 3/280</strong> (n=3)"),
            _tr("11. Fresh LoRA (60/120p)", "<strong>Pre-reg</strong>", "112 (47p)", "<strong>-10.2% [-27,-1]</strong>", "<strong>2-way loss</strong>; 4p +18.2% confirmed"),
            _tr("12. Fresh Steer (60/120p)", "<strong>Pre-reg</strong>", "47 (32p)", "+4.6% [-5,+12]", "<strong>Unconf.</strong>; Grad &amp; 4p confirmed"),
        ]
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Why Static AI Brain Maps Failed to Beat Simple Math — Plain-Language Overview</title>
<style>
  @page {{ size: letter; margin: 0.31in 0.43in; }}
  * {{ box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #1A242B; margin: 0; font-size: 8.2pt; line-height: 1.26; }}
  .page {{ width: 100%; page-break-after: always; }}
  .page:last-child {{ page-break-after: auto; }}
  .top-rule {{ width: 34px; height: 4px; background: #A63A32; margin-bottom: 3px; }}
  .kicker-row {{ display: flex; justify-content: space-between; font-size: 6.9pt; font-weight: 700; letter-spacing: 0.08em; color: #0F6B5D; text-transform: uppercase; margin-bottom: 3px; }}
  h1 {{ font-family: Georgia, "Times New Roman", serif; font-size: 14.5pt; line-height: 1.14; margin: 0 0 3px 0; color: #111B21; }}
  .subtitle {{ font-size: 8.2pt; color: #3B4954; margin: 0 0 5px 0; }}
  h2 {{ font-family: Georgia, "Times New Roman", serif; font-size: 9.8pt; color: #111B21; margin: 5px 0 2.5px 0; border-bottom: 1px solid #DCE5E5; padding-bottom: 1.5px; }}
  .kpi-strip {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 5px; margin: 4px 0 5px 0; }}
  .kpi {{ background: #F1F6F5; border-left: 3px solid #0F6B5D; padding: 4.5px 6px; }}
  .kpi.warn {{ background: #FDF4F3; border-left-color: #A63A32; }}
  .kpi .num {{ font-size: 10.6pt; font-weight: 700; color: #0F6B5D; line-height: 1.12; }}
  .kpi.warn .num {{ color: #A63A32; }}
  .kpi .lbl {{ font-size: 6.7pt; color: #465563; margin-top: 1.5px; }}
  .callout {{ background: #FBF5F4; border-left: 3.5px solid #A63A32; padding: 5px 8px; margin: 3.5px 0 4.5px 0; font-size: 7.75pt; }}
  .trust-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 5px; margin: 3.5px 0 5px 0; }}
  .trust-card {{ background: #F7F9FA; border: 1px solid #DCE5E5; border-top: 2.5px solid #0F6B5D; border-radius: 3px; padding: 4px 6.5px; font-size: 7.35pt; }}
  .trust-card > strong:first-child {{ color: #0F6B5D; display: block; margin-bottom: 1.5px; font-size: 7.6pt; }}
  .fig-box {{ margin: 3.5px 0 2px 0; text-align: center; }}
  .fig-box img {{ width: 100%; max-height: 2.38in; object-fit: contain; border: 1px solid #E2E9EA; border-radius: 3px; }}
  .caption {{ font-size: 7.0pt; color: #4E5D68; text-align: left; margin-top: 2px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 6.85pt; margin: 3px 0 4px 0; }}
  th {{ background: #EBF2F1; color: #13352F; text-align: left; padding: 2.8px 4px; font-weight: 700; border-bottom: 1.5px solid #0F6B5D; }}
  td {{ padding: 2.3px 4px; border-bottom: 1px solid #E2E9EA; vertical-align: top; }}
  .findings-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 4.5px; margin: 3.5px 0 4.5px 0; }}
  .finding-card {{ background: #F9FBFA; border: 1px solid #DCE5E5; border-left: 3px solid #0F6B5D; border-radius: 3px; padding: 4px 6.5px; font-size: 7.3pt; }}
  .finding-card h3 {{ margin: 0 0 1.5px 0; font-size: 7.9pt; color: #111B21; font-family: Georgia, "Times New Roman", serif; }}
  .glossary-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 4px; margin-top: 2.5px; }}
  .g-item {{ background: #F7F9FA; border: 1px solid #E2E9EA; border-radius: 3px; padding: 3px 5.5px; font-size: 7.0pt; }}
  .g-item strong {{ color: #0F6B5D; }}
  .footer {{ margin-top: 4px; padding-top: 2.5px; border-top: 1px solid #DCE5E5; display: flex; justify-content: space-between; font-size: 6.7pt; color: #5C6B75; letter-spacing: 0.04em; text-transform: uppercase; }}
</style>
</head>
<body>

<div class="page">
  <div class="top-rule"></div>
  <div class="kicker-row">
    <span>Plain-Language Summary · Fresh Pre-Reg {m['fresh_sha']} · Repro {m['repro_sha']}</span>
    <span>01 / 12-Test Study Across Three Evidence Tiers</span>
  </div>
  <h1>Why Static AI Brain Maps Failed to Beat Simple Math—and the Two-Stage Check That Helps</h1>
  <p class="subtitle">
    An empirical study across <strong>{m['n_test_pairs_total']:,} held-out edit pairs</strong> (<strong>{m['n_all_pairs_total']:,} total pairs</strong>, <strong>{m['n_rows_total']:,} tests</strong>) on three open AI models, including <strong>3 fresh pre-registered tests</strong> pushed publicly to GitHub before running once.
  </p>

  <div class="kpi-strip">
    <div class="kpi warn">
      <div class="num">0 / 3 &amp; 0 / 12</div>
      <div class="lbl">Fresh pre-reg wins &amp; all 12 confirmed vs. shrinkage math</div>
    </div>
    <div class="kpi">
      <div class="num">34 &amp; 3 / 280</div>
      <div class="lbl">Shrinkage order → 4-prompt check (vs 238 &amp; 211 random)</div>
    </div>
    <div class="kpi warn">
      <div class="num">40/128 vs. 80.5%</div>
      <div class="lbl">Map detection (behind shuf 44) vs. warning-band coverage</div>
    </div>
    <div class="kpi">
      <div class="num">90/90 vs. 0/10</div>
      <div class="lbl">Authors' own text contexts vs. broad drills (11/20 tricky)</div>
    </div>
  </div>

  <div class="callout">
    <strong>Core Finding:</strong> Engineers edit AI models via neuron clusters, <strong>LoRA</strong> patches, or <strong>steering</strong> nudges. When we locked fresh sentences and brand-new edit pairs (Arms 10–12) on public GitHub (<code>{m['fresh_sha']}</code>) <em>before</em> testing once, <strong>static brain maps went 0 for 3</strong> against simple diminishing-returns math (and lost <strong>−10.2%</strong> on fresh LoRA). Instead, a <strong>two-stage pipeline</strong>—diminishing-returns math sets the order with <strong>0 combined runs</strong>, then a 4-sentence check confirms—cuts serious-collision screening on sparse clusters from <strong>280 checks down to 34</strong> (Arm 7) and <strong>3</strong> (fresh Arm 10).
  </div>

  <h2>1. Three Honest Evidence Tiers (When Each Forecast Was Locked)</h2>
  <div class="trust-grid">
    <div class="trust-card">
      <strong>Local Seal (Arms 1–6)</strong>
      233/470 pairs sealed locally before first reveal; diminishing-returns math was added afterward (<em>post-hoc</em>).
    </div>
    <div class="trust-card">
      <strong>Repro Check (Arms 7–9)</strong>
      370/742 pairs sealed locally pre-reveal; hashes pushed publicly (<code>{m['repro_sha']}</code>) &amp; reproduced cleanly (<code>d70a100</code>).
    </div>
    <div class="trust-card">
      <strong>Fresh Pre-Reg (Arms 10–12)</strong>
      400/800 brand-new pairs on 100% fresh sentences; hashes pushed publicly (<code>{m['fresh_sha']}</code>) <em>before</em> running once.
    </div>
  </div>

  <h2>2. Empirical Summary: Label Validity, 0/12 Static-Map Margins &amp; Two-Stage Triage</h2>
  <div class="fig-box">
    <img src="{fig8_uri}" alt="Plain-English Summary of 12-Arm Study and Two-Stage Triage" />
    <div class="caption">
      <strong>Figure 1.</strong> (A) Published brain-map labels pass 90/90 on author text slices, 11/20 on tricky counterexamples, and 0/10 on broad drills. (B) Margin of static maps over diminishing-returns math across all 12 arms (95% pair CI): <strong>0/3 fresh pre-reg wins</strong> and <strong>0/12 confirmed overall</strong>. (C) On sparse neuron-cluster collisions (&gt;0.10), diminishing-returns math (0 combined runs) narrows 90% recall to <strong>34/280</strong> (Arm 7) and <strong>3/280</strong> (Arm 10, small n=3), beating random order (238 &amp; 211) and solo size (202 &amp; 130).
    </div>
  </div>

  <div class="footer">
    <span>Mapping Model Behavior · Michael Hernandez · Fresh Pre-Reg {m['fresh_sha']}</span>
    <span>Page 1 / 2</span>
  </div>
</div>

<div class="page">
  <div class="top-rule"></div>
  <div class="kicker-row">
    <span>Plain-Language Summary · Complete 12-Test Record &amp; Literature</span>
    <span>02 / Uniform Verdict Rule, Physics &amp; Next Steps</span>
  </div>
  <h1>All 12 Tests Under One Rule &amp; Where the Two-Stage Pipeline Helps</h1>

  <table>
    <thead>
      <tr><th>Test Arm (Test/Total Pairs)</th><th>Tier</th><th>Collisions</th><th>Map vs. Math [Edit CI]</th><th>Honest Verdict</th></tr>
    </thead>
    <tbody>{tbl_rows}</tbody>
  </table>

  <h2>3. Four Key Lessons &amp; How This Fits Four Full Papers</h2>
  <div class="findings-grid">
    <div class="finding-card">
      <h3>1. Why We Stopped Saying "12/280" for 4-Prompt Checks</h3>
      Ranking by 4-sentence checks requires <strong>already running all 280 pairs</strong> on 4 sentences—so that is a reference measurement, not "pairs tried." The real saving is letting diminishing-returns math order pairs first (<strong>34/280</strong> in Arm 7, <strong>3/280</strong> in fresh Arm 10 at &gt;0.10). In denser real-edit sets and at &gt;0.05, savings are modest or absent.
    </div>
    <div class="finding-card">
      <h3>2. One Fair Interval Rule Applied to Every Method</h3>
      For a win to count as <em>confirmed</em>, both pair and shared-edit 95% ranges over math must stay above zero. Under that rule, 4-prompt checks are <strong>confirmed on all 4 real-edit arms</strong> (8, 9, 11, 12) and <em>pair-only</em> on both cluster arms (7: +19.1%, edit [−12.5,+49.4]; 10: +0.6%, edit [−0.1,+1.2]).
    </div>
    <div class="finding-card">
      <h3>3. Detection ≠ Coverage &amp; Random Steering Drift</h3>
      Arm 7's 80.5% is warning-band coverage, not detection (map caught <strong>40/128</strong> vs. <strong>44/128</strong> scrambled). Matching steering strength with random noise still drifted <strong>{st9['random_norm_matched_mean_off_target_abs']:.3f} vs {st9['contrastive_mean_off_target_abs']:.3f} (~65%, Arm 9)</strong> and <strong>{st12['random_norm_matched_mean_off_target_abs']:.3f} vs {st12['contrastive_mean_off_target_abs']:.3f} (~70%, Arm 12)</strong>.
    </div>
    <div class="finding-card">
      <h3>4. Verified Full Papers &amp; TMLR Target</h3>
      Matches <strong>arXiv:2610.21261v2</strong> (pairwise SAE gains fit 384–1,024 joint runs), <strong>2606.27510v2</strong> (path curvature), <strong>2609.06951v4</strong> (R²≤0.15 geometry; random drift), and <strong>2407.06483v2</strong> (417 sequential compositions). Target venue: <strong>TMLR</strong>. Larger 27B–70B runs stay on hold until 8B settles.
    </div>
  </div>

  <h2>4. Quick Translation Glossary</h2>
  <div class="glossary-grid">
    <div class="g-item"><strong>Fresh Pre-Reg vs. Repro:</strong> Arms 10–12 pushed hashes of fresh prompts/pairs publicly <em>before</em> running once; Arms 7–9 checked reproducibility from a clean checkout.</div>
    <div class="g-item"><strong>Two-Stage Triage:</strong> Zero-joint-run diminishing-returns math sorts pairs first; 4-sentence checks confirm only the top flagged slice.</div>
    <div class="g-item"><strong>Random-Order Baseline:</strong> Average pairs checked if you test pairs blindly at random (238/280 in Arm 7, 211/280 in Arm 10 at &gt;0.10).</div>
    <div class="g-item"><strong>Uniform Two-Way Rule:</strong> A gain is confirmed only when <em>both</em> pair-level and shared-edit 95% confidence ranges stay above zero.</div>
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
    followup_data = json.loads((LLAMA_RESULTS_DIR / "llama_followup_tail_and_baselines.json").read_text(encoding="utf-8"))
    real_edits_data = json.loads((LLAMA_REAL_EDITS_DIR / "llama_real_edits_study.json").read_text(encoding="utf-8"))
    fresh_tail_data = json.loads((LLAMA_RESULTS_DIR / "llama_fresh_prereg_tail.json").read_text(encoding="utf-8"))
    fresh_re_data = json.loads((LLAMA_REAL_EDITS_DIR / "llama_fresh_prereg_real_edits.json").read_text(encoding="utf-8"))

    metrics = _extract_metrics(llama_data, llama100_data, followup_data, real_edits_data, fresh_tail_data, fresh_re_data)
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
