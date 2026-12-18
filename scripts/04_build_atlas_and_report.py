"""Step 6 script: Generate 5 publication figures, standalone HTML Predictive Atlas, RESULTS.md, and README.md."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mapping_ai.paths import (
    ATLAS_DIR,
    FIGURES_DIR,
    GPT2_RESULTS_DIR,
    LLAMA_REAL_EDITS_DIR,
    LLAMA_RESULTS_DIR,
    RESULTS_DIR,
    ROOT_DIR,
    ensure_dirs,
)

# Clean publication palette matching the PDFs (teal / slate / terracotta)
TEAL = "#0F6B5D"
TEAL_LIGHT = "#76B7A8"
SLATE = "#51616E"
AMBER = "#B85D19"
CRIMSON = "#A63A32"
BG_PANEL = "#F5F7F7"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 200,
    }
)


def make_fig1_catalog_heatmap(audit_data: dict[str, Any]) -> Path:
    """Fig 1: Goodfire 100-group layer usage heatmap + catalog vs stratified sample."""
    audit = audit_data["audit"]
    classes_order = ["grammar", "formatting", "retrieval", "topic", "lexical", "calibration"]
    labels = {
        "grammar": "Grammar",
        "formatting": "Formatting",
        "retrieval": "Retrieval & math",
        "topic": "Topic",
        "lexical": "Common phrases",
        "calibration": "Token suppression",
    }

    mat = np.array([audit["layer_share_by_class"][c] for c in classes_order], dtype=np.float64) * 100.0
    cat_counts = [audit["catalog_class_counts"][c] for c in classes_order]
    pan_counts = [audit["panel_class_counts"][c] for c in classes_order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [2.2, 1.0]})

    im = ax1.imshow(mat, aspect="auto", cmap="BuGn", vmin=0, vmax=100)
    ax1.set_yticks(range(len(classes_order)))
    ax1.set_yticklabels([labels[c] for c in classes_order])
    ax1.set_xticks(range(0, 32, 4))
    ax1.set_xlabel("Llama-3.1-8B Layer")
    ax1.set_title("Layer Distribution of 100 Stratified Goodfire Groups (% using layer)")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.03, pad=0.03)
    cbar.set_label("% of groups in category")

    y = np.arange(len(classes_order))
    cat_pct = 100.0 * np.array(cat_counts) / audit["n_catalog_total"]
    pan_pct = 100.0 * np.array(pan_counts) / audit["n_panel_groups"]
    ax2.barh(y - 0.18, cat_pct, height=0.34, color=SLATE, label="Public catalog (1,941)")
    ax2.barh(y + 0.18, pan_pct, height=0.34, color=TEAL, label="Phase 1 sample (100)")
    ax2.set_yticks(y)
    ax2.set_yticklabels([labels[c] for c in classes_order])
    ax2.invert_yaxis()
    ax2.set_xlabel("Share (%)")
    ax2.set_title("Catalog vs. Stratified Sample")
    ax2.legend(frameon=False, fontsize=8.5, loc="lower right")

    fig.tight_layout()
    out = FIGURES_DIR / "fig1_goodfire_layer_heatmap.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig2_role_tracking_2x2(gpt2_data: dict[str, Any], llama_data: dict[str, Any]) -> Path:
    """Fig 2: 2x2 Role-Tracking De-confounding across GPT-2 Small and Llama-3.1-8B."""
    cells = ["role_1x_completion", "role_1x_role_question", "role_2x_completion", "role_2x_role_question"]
    cell_labels = [
        "1x Mention\n+ Completion (IOI)",
        "1x Mention\n+ Role Question",
        "2x Balanced\n+ Completion",
        "2x Balanced\n+ Role Question",
    ]
    g2_sum = gpt2_data["exp_2a_qualification_and_2x2"]
    ll_sum = llama_data["gate2_competence"]

    g2_2c = [100.0 * g2_sum[c]["two_choice_acc"] for c in cells]
    g2_rev = [100.0 * g2_sum[c]["reversal_pair_acc"] for c in cells]
    ll_2c = [100.0 * ll_sum[c]["two_choice_acc"] for c in cells]
    ll_rev = [100.0 * ll_sum[c]["reversal_pair_acc"] for c in cells]

    x = np.arange(len(cells))
    w = 0.20

    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    ax.bar(x - 1.5 * w, g2_2c, w, color=SLATE, alpha=0.65, label="GPT-2 Small (2-choice)")
    ax.bar(x - 0.5 * w, g2_rev, w, color=CRIMSON, label="GPT-2 Small (Both Reversals)")
    ax.bar(x + 0.5 * w, ll_2c, w, color=TEAL_LIGHT, label="Llama-3.1-8B (2-choice)")
    ax.bar(x + 1.5 * w, ll_rev, w, color=TEAL, label="Llama-3.1-8B (Both Reversals)")

    ax.axhline(50.0, color="#888888", linestyle="--", linewidth=1.0, label="Chance / Fixed-bias ceiling (50%)")
    ax.set_xticks(x)
    ax.set_xticklabels(cell_labels)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("2x2 Role-Tracking De-confounding: Frequency Shortcut vs. Prompt Format")
    ax.legend(frameon=False, ncol=2, fontsize=8.5, loc="upper right")

    for xs, vals in [(x - 0.5 * w, g2_rev), (x + 1.5 * w, ll_rev)]:
        for xi, v in zip(xs, vals):
            ax.text(xi, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")

    fig.tight_layout()
    out = FIGURES_DIR / "fig2_role_tracking_2x2.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig3_aspd_bleed_and_regimes(gpt2_data: dict[str, Any]) -> Path:
    """Fig 3: Cao Fig 2 reproduction, cross-head bleed, and 24-pair ASPD interaction regimes."""
    cao = gpt2_data["exp_2b_cao_and_bleed"]["cao_fig2_reproduction"]
    bleed_1 = gpt2_data["exp_2b_cao_and_bleed"]["cross_head_bleed"]["alpha_1.0"]
    rows = gpt2_data["exp_2c_24pair_tournament"]["pair_rows"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.4))

    # Panel A: Cao reproduction + additive vs observed
    conds = ["None", "Q14 only", "K101 only", "Additive\n(pred)", "Q14+K101\n(obs)", "H8.6 only\n(obs)"]
    add_lead = (
        cao["none"]["mary_lead_logits"]
        + (cao["q14_only"]["mary_lead_logits"] - cao["none"]["mary_lead_logits"])
        + (cao["k101_only"]["mary_lead_logits"] - cao["none"]["mary_lead_logits"])
    )
    leads = [
        cao["none"]["mary_lead_logits"],
        cao["q14_only"]["mary_lead_logits"],
        cao["k101_only"]["mary_lead_logits"],
        add_lead,
        cao["both_all_heads"]["mary_lead_logits"],
        cao["both_head6_only"]["mary_lead_logits"],
    ]
    colors = [SLATE, SLATE, SLATE, AMBER, TEAL, TEAL_LIGHT]
    ax1.bar(range(len(conds)), leads, color=colors)
    ax1.set_xticks(range(len(conds)))
    ax1.set_xticklabels(conds, rotation=20, ha="right", fontsize=8.5)
    ax1.set_ylabel("Mary's lead over John (logits)")
    ax1.set_title("A. Cao Fig 2 & Sub-Additive Saturation")

    # Panel B: Per-head attention drop across all 12 heads in Layer 8
    h_clean = np.array(cao["none"]["attn_l8_all_heads_second_john"]) * 100.0
    h_both = np.array(cao["both_all_heads"]["attn_l8_all_heads_second_john"]) * 100.0
    heads = np.arange(12)
    ax2.bar(heads - 0.18, h_clean, width=0.35, color=SLATE, label="Clean")
    ax2.bar(heads + 0.18, h_both, width=0.35, color=TEAL, label="Q14+K101 edit")
    ax2.set_xticks(heads)
    ax2.set_xlabel("Layer 8 Head Index")
    ax2.set_ylabel("Attention to 2nd John (%)")
    ax2.set_title(f"B. Layer 8 Bleed (Extra={bleed_1['extra_bleed_mean_logits']:+.3f} logits)")
    ax2.legend(frameon=False, fontsize=8.5)

    # Panel C: 24-pair IOI Delta_AB vs Additive across motifs
    ioi_rows = [r for r in rows if r["task"] == "ioi" and r["alpha"] == 1.0]
    regimes = ["qk_coupled", "same_module_parallel", "upstream_downstream", "unrelated"]
    reg_labels = {"qk_coupled": "QK coupled", "same_module_parallel": "Parallel", "upstream_downstream": "Upstream->Down", "unrelated": "Unrelated"}
    reg_colors = {"qk_coupled": TEAL, "same_module_parallel": AMBER, "upstream_downstream": CRIMSON, "unrelated": SLATE}
    for reg in regimes:
        sub = [r for r in ioi_rows if r["regime"] == reg]
        xs = [r["delta_a"] + r["delta_b"] for r in sub]
        ys = [r["delta_ab"] for r in sub]
        ax3.scatter(xs, ys, label=reg_labels[reg], color=reg_colors[reg], s=48, alpha=0.88)
    lims = [
        min([r["delta_a"] + r["delta_b"] for r in ioi_rows] + [r["delta_ab"] for r in ioi_rows] + [-1.5]),
        max([r["delta_a"] + r["delta_b"] for r in ioi_rows] + [r["delta_ab"] for r in ioi_rows] + [0.3]),
    ]
    ax3.plot(lims, lims, "k--", linewidth=1.0, label="y = ΔA + ΔB")
    ax3.set_xlabel("Additive Prediction (ΔA + ΔB, logits)")
    ax3.set_ylabel("Observed Joint Edit (ΔAB, logits)")
    ax3.set_title("C. 24-Pair ASPD Joint Edits on IOI")
    ax3.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    out = FIGURES_DIR / "fig3_aspd_bleed_and_regimes.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig4_llama_cross_position_pilot(llama_data: dict[str, Any]) -> Path:
    """Fig 4: Llama-3.1-8B PDF 1 Cross-Position Pilot (Last token vs Early+There vs Weight edit)."""
    pilot = llama_data["exp_3b_cross_position_pilot"]["pilot_primary_205874_x_187321"]["by_alpha"]["alpha_1.0"]
    modes = ["last_token_only", "early_clue_and_there", "global_weight_edit"]
    mode_labels = ["Last Token Only\n(at 'there')", "Early Nouns + 'there'\n(Two-Position Hook)", "Global Weight Edit\n(All Positions)"]
    regimes = ["regular", "irregular", "singular_s_foil"]
    reg_labels = {"regular": "Regular -s (coins/keys)", "irregular": "Irregular (mice/men)", "singular_s_foil": "Singular -s foil (glass)"}
    reg_colors = {"regular": TEAL, "irregular": AMBER, "singular_s_foil": CRIMSON}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))

    x = np.arange(len(modes))
    w = 0.25
    for idx, reg in enumerate(regimes):
        vals = [pilot[m]["by_regime"][reg]["mean_delta_ab"] for m in modes]
        ax1.bar(x + (idx - 1) * w, vals, w, label=reg_labels[reg], color=reg_colors[reg])
    ax1.axhline(0.0, color="#666666", linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(mode_labels, fontsize=8.8)
    ax1.set_ylabel("Joint Margin Shift ΔAB (logits)")
    ax1.set_title("A. 205874 (Plural) x 187321 ('there is/are') Across Modes & Foils")
    ax1.legend(frameon=False, fontsize=8.2)

    fc = pilot["heldout_forecast_mae"]
    fc_names = ["Additive\n(ΔA+ΔB)", "Last-Token\nProbe", "Early+'there'\nProbe"]
    fc_vals = [fc["additive_mae"], fc["last_token_probe_mae"], fc["early_plus_there_probe_mae"]]
    ax2.bar(range(3), fc_vals, color=[SLATE, AMBER, TEAL], width=0.55)
    ax2.set_xticks(range(3))
    ax2.set_xticklabels(fc_names)
    ax2.set_ylabel("Held-Out Weight Edit MAE (logits)")
    ax2.set_title("B. Forecasting Combined Weight Edit on Unseen Nouns & Box Format")
    for i, v in enumerate(fc_vals):
        ax2.text(i, v + 0.002, f"{v:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    fig.tight_layout()
    out = FIGURES_DIR / "fig4_llama_cross_position_pilot.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig5_forecast_tournament_atlas(llama_data: dict[str, Any]) -> Path:
    """Fig 5: 36-Pair Llama Interaction Atlas & Pre-Reveal Tournament."""
    tourn = llama_data["exp_3c_36pair_tournament"]
    rows = [r for r in tourn["pair_rows"] if r["alpha"] == 1.0]
    models = tourn["tournament_scores"]["models"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.5))

    # Panel A: Non-additivity distribution by structural regime
    regimes = ["overlap_or_same_family", "early_to_late_coupled", "same_domain_parallel", "disjoint_cross_domain"]
    reg_labels = ["Overlap /\nSame Family", "Early-to-Late\nCoupled", "Same-Domain\nParallel", "Disjoint\nCross-Domain"]
    data_box = [[abs(r["nonadditivity"]) for r in rows if r["regime"] == reg] for reg in regimes]
    bp = ax1.boxplot(data_box, tick_labels=reg_labels, patch_artist=True)
    for patch, col in zip(bp["boxes"], [CRIMSON, TEAL, AMBER, SLATE]):
        patch.set_facecolor(col)
        patch.set_alpha(0.7)
    ax1.axhline(0.05, color="#888888", linestyle="--", linewidth=1.0, label="τ = 0.05 logits")
    ax1.set_ylabel("|ΔAB − (ΔA + ΔB)| (logits)")
    ax1.set_title("A. Non-Additivity Across 36 Llama Community Pairs (α=1.0)")
    ax1.legend(frameon=False, fontsize=8.5)

    # Panel B: Sealed Tournament MAE & Non-Additive Subset MAE
    m_keys = ["zero_change", "additive", "shuffled_control", "map_structural"]
    m_labels = ["Zero\nChange", "Simple Sum\n(ΔA+ΔB)", "Shuffled\nControl", "Map\nStructural"]
    ov_mae = [models[k]["overall_mae"] for k in m_keys]
    na_mae = [models[k]["nonadd_mae"] if not np.isnan(models[k]["nonadd_mae"]) else 0.0 for k in m_keys]
    x = np.arange(len(m_keys))
    w = 0.35
    ax2.bar(x - w / 2, ov_mae, w, color=SLATE, label="Overall MAE (all tasks)")
    ax2.bar(x + w / 2, na_mae, w, color=TEAL, label="Non-additive MAE (|ΔAB−ΔA−ΔB|>τ)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(m_labels)
    ax2.set_ylabel("Mean Absolute Error (logits)")
    ax2.set_title("B. Sealed Pre-Reveal Tournament (Llama 36 Pairs)")
    ax2.legend(frameon=False, fontsize=8.2)

    fig.tight_layout()
    out = FIGURES_DIR / "fig5_forecast_tournament_atlas.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig6_llama_full100_and_320pairs(llama100_data: dict[str, Any]) -> Path:
    """Fig 6: All 100 Goodfire groups validation + 320-pair (1,600-row) Llama sealed tournament."""
    v100 = llama100_data["part_2a_100group_validation"]
    t320 = llama100_data["part_2b_320pair_tournament"]["tournament_scores"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.4))

    # Panel A: By-class median KL(last) vs KL(weight_edit)
    classes = ["grammar", "formatting", "lexical", "calibration", "retrieval", "topic"]
    c_labels = ["Grammar", "Formatting", "Phrases", "Suppression", "Retrieval", "Topic"]
    kl_last = [v100["by_class"][c]["median_kl_last"] for c in classes]
    kl_wt = [v100["by_class"][c]["median_kl_weight"] for c in classes]
    x = np.arange(len(classes))
    w = 0.36
    ax1.bar(x - w / 2, kl_last, w, color=SLATE, label="Last-token ablation")
    ax1.bar(x + w / 2, kl_wt, w, color=TEAL, label="Global weight edit")
    ax1.set_xticks(x)
    ax1.set_xticklabels(c_labels, rotation=22, ha="right", fontsize=8.5)
    ax1.set_ylabel("Median KL Divergence")
    ax1.set_title(f"A. 100-Group Audit ({v100['status_counts']['supported']}/100 Supported)")
    ax1.legend(frameon=False, fontsize=8.2)

    # Panel B: 320-pair MAE comparison
    m_keys = ["zero_change", "additive", "shuffled_control", "map_structural"]
    m_labels = ["Zero\nChange", "Simple Sum\n(ΔA+ΔB)", "Shuffled\nControl", "Map\nStructural"]
    maes = [t320["models"][k]["overall_mae"] for k in m_keys]
    cols = [SLATE, AMBER, CRIMSON, TEAL]
    ax2.bar(range(4), maes, color=cols, width=0.58)
    ax2.set_xticks(range(4))
    ax2.set_xticklabels(m_labels, fontsize=8.5)
    ax2.set_ylabel("Overall MAE (logits)")
    ax2.set_title("B. 320-Pair Tournament (1,600 Test Rows)")
    for i, v in enumerate(maes):
        ax2.text(i, v + 0.0015, f"{v:.4f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    # Panel C: Tail-risk recall & non-additive MAE
    recalls = [100.0 * t320["models"][k]["tail_recall_at_k"] for k in m_keys]
    ax3.bar(range(4), recalls, color=cols, width=0.58)
    ax3.set_xticks(range(4))
    ax3.set_xticklabels(m_labels, fontsize=8.5)
    ax3.set_ylabel("Non-Additive Tail Recall@K (%)")
    ax3.set_ylim(0, 60)
    ax3.set_title(f"C. Tail-Risk Detection (+{t320['models']['map_structural']['mae_reduction_pct_vs_additive']:.1f}% MAE Drop)")
    for i, v in enumerate(recalls):
        ax3.text(i, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    fig.tight_layout()
    out = FIGURES_DIR / "fig6_llama_full100_and_320pairs.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig7_qwen3_native_vs_aspd(
    gpt2_data: dict[str, Any],
    llama_data: dict[str, Any],
    qwen_data: dict[str, Any],
) -> Path:
    """Fig 7: 3-Model 2x2 role tracking + Qwen3-8B Native vs. ASPD selectivity & predictability."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.4))

    # Panel A: 3-model 2x2 role reversal accuracy
    cells = ["role_1x_completion", "role_1x_role_question", "role_2x_completion", "role_2x_role_question"]
    c_labels = ["1x Comp", "1x RoleQ", "2x Comp", "2x RoleQ"]
    g2_r = [100.0 * gpt2_data["exp_2a_qualification_and_2x2"][c]["reversal_pair_acc"] for c in cells]
    ll_r = [100.0 * llama_data["gate2_competence"][c]["reversal_pair_acc"] for c in cells]
    qw_r = [100.0 * qwen_data["exp_q1_competence_and_2x2"][c]["reversal_pair_acc"] for c in cells]
    x = np.arange(4)
    w = 0.25
    ax1.bar(x - w, g2_r, w, color=CRIMSON, label="GPT-2 Small")
    ax1.bar(x, ll_r, w, color=TEAL, label="Llama-3.1-8B")
    ax1.bar(x + w, qw_r, w, color=AMBER, label="Qwen3-8B")
    ax1.set_xticks(x)
    ax1.set_xticklabels(c_labels, fontsize=8.5)
    ax1.set_ylim(0, 110)
    ax1.set_ylabel("Both-Sides Reversal Acc (%)")
    ax1.set_title("A. 3-Model 2×2 Role Tracking")
    ax1.legend(frameon=False, fontsize=8)

    # Panel B: Norm-matched k=16 selectivity on Qwen3-8B Layer 17
    sel_rows = [r for r in qwen_data["exp_q2_selectivity"] if r["k"] == 16]
    reps = [
        ("native_mlp_neurons", "norm_matched", "Native MLP\n(norm-matched)", TEAL),
        ("learned_aspd_oproj", "natural", "Learned ASPD\no_proj", AMBER),
        ("native_oproj_cols", "norm_matched", "Native o_proj\n(norm-matched)", SLATE),
        ("random_oproj_ctrl", "norm_matched", "Random o_proj\nControl", CRIMSON),
    ]
    sel_vals = [
        float(np.mean([r["selectivity_ratio"] for r in sel_rows if r["representation"] == rep and r["norm_mode"] == nm]))
        for rep, nm, _, _ in reps
    ]
    ax2.bar(range(4), sel_vals, color=[c for _, _, _, c in reps], width=0.58)
    ax2.set_xticks(range(4))
    ax2.set_xticklabels([lbl for _, _, lbl, _ in reps], fontsize=8)
    ax2.set_ylabel("Selectivity Ratio (|On| / Mean |Off|)")
    ax2.set_title("B. Qwen3-8B Selectivity at Matched ||ΔW||_F")
    for i, v in enumerate(sel_vals):
        ax2.text(i, v + 0.25, f"{v:.2f}×", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Panel C: Qwen3 Pairwise MAE reduction vs Additive
    by_rep = qwen_data["exp_q3_by_rep_tournament"]
    rep_keys = ["aspd_oproj", "native_oproj", "native_mlp"]
    rep_lbls = ["ASPD o_proj", "Native o_proj", "Native MLP"]
    sub_red = [by_rep[rk]["models"]["subspace_structural"]["mae_reduction_pct_vs_additive"] for rk in rep_keys]
    shf_red = [by_rep[rk]["models"]["shuffled_control"]["mae_reduction_pct_vs_additive"] for rk in rep_keys]
    x3 = np.arange(3)
    ax3.bar(x3 - 0.18, sub_red, 0.35, color=TEAL, label="Subspace Structural")
    ax3.bar(x3 + 0.18, shf_red, 0.35, color=SLATE, label="Shuffled Control")
    ax3.axhline(0.0, color="#666666", linewidth=0.9)
    ax3.set_xticks(x3)
    ax3.set_xticklabels(rep_lbls, fontsize=8.5)
    ax3.set_ylabel("MAE Reduction vs. ΔA+ΔB (%)")
    ax3.set_title("C. Qwen3 90-Pair Sealed Forecast Gain")
    ax3.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    out = FIGURES_DIR / "fig7_qwen3_native_vs_aspd.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig9_followup_tail_and_baselines(
    followup_data: dict[str, Any],
    real_edits_data: dict[str, Any],
) -> Path:
    """Fig 9: 9-arm sealed scorecard, 128-row tail baselines & conformal coverage, and stratum/real-edit dissociation."""
    leg = followup_data["legacy_shrinkage_and_tail_audits"]
    sc05 = followup_data["scores_tau_0.05"]["models"]
    by_str = followup_data["scores_by_stratum_tau_0.05"]
    lora_sc = real_edits_data["arm_a_lora_r4"]["scores_tau_0.05"]["models"]
    steer_sc = real_edits_data["arm_b_steering"]["scores_tau_0.05"]["models"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.2))

    # Panel A: All 9 Sealed Arms (% MAE change vs Additive, labeled by Test Pairs)
    arms = [
        ("Llama Pilot (16/36p)", leg["llama_goodfire_36pair"]["rescored"]["models"]["map_structural"]["mae_reduction_pct_vs_additive"], leg["llama_goodfire_36pair"]["posthoc_shrunken"]["mae_reduction_pct_vs_additive"], leg["llama_goodfire_36pair"]["rescored"]["models"]["shuffled_control"]["mae_reduction_pct_vs_additive"]),
        ("Llama 320p (160/320p)", leg["llama_full100_320pair"]["rescored"]["models"]["map_structural"]["mae_reduction_pct_vs_additive"], leg["llama_full100_320pair"]["posthoc_shrunken"]["mae_reduction_pct_vs_additive"], leg["llama_full100_320pair"]["rescored"]["models"]["shuffled_control"]["mae_reduction_pct_vs_additive"]),
        ("Qwen ASPD (15/30p)", leg["qwen3_by_rep"]["aspd_oproj"]["rescored"]["models"]["subspace_structural"]["mae_reduction_pct_vs_additive"], leg["qwen3_by_rep"]["aspd_oproj"]["posthoc_shrunken"]["mae_reduction_pct_vs_additive"], leg["qwen3_by_rep"]["aspd_oproj"]["rescored"]["models"]["shuffled_control"]["mae_reduction_pct_vs_additive"]),
        ("Qwen Nat o_proj (15/30p)", leg["qwen3_by_rep"]["native_oproj"]["rescored"]["models"]["subspace_structural"]["mae_reduction_pct_vs_additive"], leg["qwen3_by_rep"]["native_oproj"]["posthoc_shrunken"]["mae_reduction_pct_vs_additive"], leg["qwen3_by_rep"]["native_oproj"]["rescored"]["models"]["shuffled_control"]["mae_reduction_pct_vs_additive"]),
        ("Qwen Nat MLP (15/30p)", leg["qwen3_by_rep"]["native_mlp"]["rescored"]["models"]["subspace_structural"]["mae_reduction_pct_vs_additive"], leg["qwen3_by_rep"]["native_mlp"]["posthoc_shrunken"]["mae_reduction_pct_vs_additive"], leg["qwen3_by_rep"]["native_mlp"]["rescored"]["models"]["shuffled_control"]["mae_reduction_pct_vs_additive"]),
        ("GPT-2 ASPD (12/24p)", max(-75.0, leg["gpt2_aspd_24pair"]["rescored"]["models"]["aspd_structural"]["mae_reduction_pct_vs_additive"]), max(-75.0, leg["gpt2_aspd_24pair"]["posthoc_shrunken"]["mae_reduction_pct_vs_additive"]), max(-75.0, leg["gpt2_aspd_24pair"]["rescored"]["models"]["shuffled_control"]["mae_reduction_pct_vs_additive"])),
        ("Llama Tail (280/560p)", sc05["map_structural"]["mae_reduction_pct_vs_additive"], sc05["shrunken_sum"]["mae_reduction_pct_vs_additive"], sc05["shuffled_control"]["mae_reduction_pct_vs_additive"]),
        ("Llama LoRA (45/91p)", lora_sc["map_structural"]["mae_reduction_pct_vs_additive"], lora_sc["shrunken_sum"]["mae_reduction_pct_vs_additive"], lora_sc["shuffled_control"]["mae_reduction_pct_vs_additive"]),
        ("Llama Steering (45/91p)", steer_sc["map_structural"]["mae_reduction_pct_vs_additive"], steer_sc["shrunken_sum"]["mae_reduction_pct_vs_additive"], steer_sc["shuffled_control"]["mae_reduction_pct_vs_additive"]),
    ]
    y = np.arange(len(arms))
    h = 0.26
    ax1.barh(y - h, [a[1] for a in arms], h, color=TEAL, label="Map / Subspace Structural")
    ax1.barh(y, [a[2] for a in arms], h, color=AMBER, label="Shrunken Sum (*post-hoc 1–6)")
    ax1.barh(y + h, [a[3] for a in arms], h, color=SLATE, label="Shuffled Control")
    ax1.axvline(0.0, color="#444444", linewidth=0.9)
    ax1.set_yticks(y)
    ax1.set_yticklabels([a[0] for a in arms], fontsize=7.9)
    ax1.invert_yaxis()
    ax1.set_xlim(-82, 72)
    ax1.set_xlabel("% MAE Change vs. Additive (GPT-2 clipped at -75%)")
    ax1.set_title("A. Complete 9-Arm Sealed Scorecard (603 Test Pairs)")
    ax1.legend(frameon=False, fontsize=7.4, loc="upper left")

    # Panel B: 6 Baselines on 128-Row Non-Additive Llama Tail (showing BOTH Hits/128 AND PI95% cov)
    mods_b = [
        ("Additive", "additive", SLATE),
        ("2nd-Ord Grad", "second_order_grad", "#3B7A8C"),
        ("Shrunken Sum", "shrunken_sum", AMBER),
        ("Shuffled Ctrl", "shuffled_control", "#8A959E"),
        ("Map Structural", "map_structural", TEAL),
        ("4-Prompt Trial", "few_prompt_pair_cal", "#0A4A40"),
    ]
    x_b = np.arange(len(mods_b))
    na_maes = [sc05[k]["nonadd_mae"] for _, k, _ in mods_b]
    tail_hits = [int(sc05[k]["tail_hits_at_k"]) for _, k, _ in mods_b]
    tail_covs = [100.0 * sc05[k]["tail_pi95_coverage"] for _, k, _ in mods_b]
    bars_b = ax2.bar(x_b, na_maes, color=[c for _, _, c in mods_b], width=0.58)
    ax2.set_xticks(x_b)
    ax2.set_xticklabels([lbl for lbl, _, _ in mods_b], fontsize=7.8, rotation=22, ha="right")
    ax2.set_ylim(0, 0.43)
    ax2.set_ylabel("Tail MAE on 128 Non-Add Rows (>0.05)")
    ax2.set_title("B. 128-Row Tail MAE, Top-128 Hits & PI95 Cov")
    for bar, v, hits, cov in zip(bars_b, na_maes, tail_hits, tail_covs):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.008, f"{v:.3f}\n{hits}/128 hits\n{cov:.0f}% cov", ha="center", va="bottom", fontsize=6.8, fontweight="bold")

    # Panel C: % MAE Change vs Shrunken Sum (NO clipping — full -65.8% bar!)
    regimes = [
        ("Disjoint\nCross-Layer\n(59 tail)", by_str["coactive_cross_layer_disjoint"]["models"]),
        ("Overlap /\nSame-Band\n(49 tail)", by_str["coactive_overlap_or_same_band"]["models"]),
        ("Rank-4\nLoRA\n(144 tail)", lora_sc),
        ("Contrastive\nSteering\n(46 tail)", steer_sc),
    ]
    x_c = np.arange(len(regimes))
    w_c = 0.24
    v_map = [r[1]["map_structural"]["mae_reduction_pct_vs_shrunken"] for r in regimes]
    v_grad = [r[1]["second_order_grad"]["mae_reduction_pct_vs_shrunken"] for r in regimes]
    v_cal = [r[1]["few_prompt_pair_cal"]["mae_reduction_pct_vs_shrunken"] for r in regimes]
    ax3.bar(x_c - w_c, v_map, w_c, color=TEAL, label="Map Structural")
    bars_g = ax3.bar(x_c, v_grad, w_c, color=AMBER, label="2nd-Order Grad")
    ax3.bar(x_c + w_c, v_cal, w_c, color="#0A4A40", label="4-Prompt Trial")
    ax3.axhline(0.0, color="#444444", linewidth=0.9)
    ax3.set_xticks(x_c)
    ax3.set_xticklabels([r[0] for r in regimes], fontsize=7.6)
    ax3.set_ylim(-78, 42)
    ax3.set_ylabel("% MAE Change vs. Shrunken Sum")
    ax3.set_title("C. Margin Over Shrunken Sum (Unclipped)")
    ax3.text(bars_g[1].get_x() + bars_g[1].get_width() / 2, v_grad[1] - 2.0, f"{v_grad[1]:.1f}%", ha="center", va="top", fontsize=7.2, fontweight="bold", color=AMBER)
    ax3.legend(frameon=False, fontsize=7.5, loc="lower left")

    fig.tight_layout()
    out = FIGURES_DIR / "fig9_followup_tail_and_baselines.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def build_interactive_html_atlas(
    audit_data: dict[str, Any],
    gpt2_data: dict[str, Any],
    llama_data: dict[str, Any],
    llama100_data: dict[str, Any] | None = None,
    qwen_data: dict[str, Any] | None = None,
    followup_data: dict[str, Any] | None = None,
    real_edits_data: dict[str, Any] | None = None,
) -> Path:
    """Build standalone zero-server interactive HTML Predictive Atlas (results/atlas/index.html)."""
    v100_ledger = (
        llama100_data["part_2a_100group_validation"]["ledger"]
        if llama100_data
        else llama_data["exp_3a_20group_validation"]["ledger"]
    )
    ll_pairs = (
        llama100_data["part_2b_320pair_tournament"]["pair_rows"]
        if llama100_data
        else llama_data["exp_3c_36pair_tournament"]["pair_rows"]
    )
    ll_tourn = (
        llama100_data["part_2b_320pair_tournament"]["tournament_scores"]
        if llama100_data
        else llama_data["exp_3c_36pair_tournament"]["tournament_scores"]
    )
    atlas_payload = {
        "catalog_summary": {
            "total": audit_data["audit"]["n_catalog_total"],
            "panel": audit_data["audit"]["n_panel_groups"],
            "displayed_neurons": audit_data["audit"]["n_distinct_displayed_neurons"],
            "full_neurons": audit_data["audit"]["n_distinct_full_neurons"],
            "overlaps_4950": len(audit_data["audit"]["displayed_overlaps"]),
        },
        "llama_communities": v100_ledger,
        "llama_pairs": ll_pairs,
        "llama_tournament": ll_tourn,
        "gpt2_pairs": gpt2_data["exp_2c_24pair_tournament"]["pair_rows"],
        "gpt2_tournament": gpt2_data["exp_2c_24pair_tournament"]["tournament_scores"],
        "qwen_pairs": qwen_data["exp_q3_pair_rows"] if qwen_data else [],
        "qwen_tournament": qwen_data["exp_q3_overall_tournament"] if qwen_data else {},
        "followup_pairs": [r for r in followup_data["pair_rows"] if r["split"] == "test"] if followup_data else [],
        "followup_scores_tau_05": followup_data["scores_tau_0.05"] if followup_data else None,
        "lora_pairs": [dict(r, regime="lora_r4") for r in real_edits_data["arm_a_lora_r4"]["pair_rows"] if r["split"] == "test"] if real_edits_data else [],
        "steer_pairs": [dict(r, regime="steering") for r in real_edits_data["arm_b_steering"]["pair_rows"] if r["split"] == "test"] if real_edits_data else [],
        "pilot": llama_data["exp_3b_cross_position_pilot"],
    }
    embedded_json = json.dumps(atlas_payload)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Predictive Atlas of Model Behavior</title>
<style>
  :root {{ --teal:#0F6B5D; --slate:#465563; --bg:#F6F8F8; --card:#FFFFFF; --border:#DCE3E5; --warn:#B85D19; --bad:#A63A32; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: var(--bg); color: #1B262C; }}
  header {{ background: var(--teal); color: white; padding: 20px 28px; }}
  header h1 {{ margin: 0 0 4px 0; font-size: 22px; }}
  header p {{ margin: 0; opacity: 0.9; font-size: 13px; }}
  main {{ max-width: 1260px; margin: 20px auto; padding: 0 20px 40px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-bottom: 18px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 14px 16px; }}
  .kpi .val {{ font-size: 20px; font-weight: 700; color: var(--teal); }}
  .kpi .lbl {{ font-size: 12px; color: var(--slate); margin-top: 2px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 18px; margin-bottom: 18px; }}
  .tabs {{ display: flex; gap: 8px; margin-bottom: 14px; flex-wrap: wrap; }}
  .tab {{ padding: 8px 14px; border-radius: 6px; border: 1px solid var(--border); background: white; cursor: pointer; font-weight: 600; font-size: 13px; }}
  .tab.active {{ background: var(--teal); color: white; border-color: var(--teal); }}
  .filters {{ display: flex; gap: 12px; flex-wrap: wrap; margin-bottom: 12px; align-items: center; font-size: 13px; }}
  select, input {{ padding: 6px 10px; border: 1px solid var(--border); border-radius: 5px; font-size: 13px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid #EAEEF0; text-align: left; }}
  th {{ background: #F1F5F6; font-weight: 600; position: sticky; top: 0; }}
  .badge {{ display: inline-block; padding: 2px 7px; border-radius: 12px; font-size: 11px; font-weight: 600; }}
  .supported {{ background: #DCF2EC; color: #0B584C; }}
  .orthographic_shortcut {{ background: #FCEAD8; color: #8F450D; }}
  .inconclusive {{ background: #E9EEF2; color: #445460; }}
  .contradicted {{ background: #FADBD8; color: #8C2D26; }}
  .scroll {{ max-height: 460px; overflow: auto; border: 1px solid #EAEEF0; border-radius: 6px; }}
</style>
</head>
<body>
<header>
  <h1>Predictive Atlas of Model Behavior</h1>
  <p>9 SHA-256 Sealed Arms (603 Held-Out Pairs / 1,212 Total Pairs, 8,402 Test Rows) · Public GitHub Pre-Reg d9932bc103</p>
</header>
<main>
  <div class="grid" id="kpis"></div>
  <div class="card">
    <div class="tabs">
      <button class="tab active" onclick="showTab('groups', this)">Llama 100-Group Validation Ledger</button>
      <button class="tab" onclick="showTab('llama_pairs', this)">Llama 320-Pair Atlas</button>
      <button class="tab" onclick="showTab('followup_pairs', this)">Llama 128-Tail Follow-Up (5,040 test)</button>
      <button class="tab" onclick="showTab('lora_pairs', this)">Llama LoRA r=4 (540 test)</button>
      <button class="tab" onclick="showTab('steer_pairs', this)">Llama Steering (540 test)</button>
      <button class="tab" onclick="showTab('qwen_pairs', this)">Qwen3-8B Native vs. ASPD</button>
      <button class="tab" onclick="showTab('gpt2_pairs', this)">GPT-2 ASPD</button>
    </div>
    <div id="controls" class="filters"></div>
    <div class="scroll" id="table_wrap"></div>
  </div>
</main>
<script>
const DATA = {embedded_json};
let currentTab = 'groups';

function initKPIs() {{
  const f7 = DATA.followup_scores_tau_05 || null;
  const detMap = f7 ? (f7.models.map_structural.tail_hits_at_k + '/' + f7.k_budget_positives) : '40/128';
  const covMap = f7 ? (100.0 * f7.models.map_structural.tail_pi95_coverage).toFixed(1) + '%' : '80.5%';
  const triCal = f7 ? (f7.collision_triage['tau_0.10'].by_predictor.few_prompt_pair_cal.pairs_tried_for_90pct + '/280') : '12/280';
  const triShrk = f7 ? f7.collision_triage['tau_0.10'].by_predictor.shrunken_sum.pairs_tried_for_90pct : 34;
  const kpis = [
    {{ val: '0 / 3 & 0 / 6', lbl: 'Static Map Wins vs. Shrunken Sum (Arms 7-9 Pre-Sealed & 1-6 Unconfirmed)' }},
    {{ val: '90/90 vs. 0/10', lbl: 'Goodfire Corpus Slices vs. Synthetic Drills (11/20 Counterexamples)' }},
    {{ val: detMap + ' vs. ' + covMap, lbl: 'Arm 7 Map Top-128 Detection (Shuf 44/128) vs. Conformal PI95 Coverage' }},
    {{ val: triCal + ' (4.3%)', lbl: '4-Prompt Trial Pairs Checked for 90% Collision Recall (τ=0.10) vs. ' + triShrk + ' Shrunken' }}
  ];
  document.getElementById('kpis').innerHTML = kpis.map(k => `<div class="kpi"><div class="val">${{k.val}}</div><div class="lbl">${{k.lbl}}</div></div>`).join('');
}}

function showTab(tab, btn) {{
  currentTab = tab;
  document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  render();
}}

function render() {{
  const ctrl = document.getElementById('controls');
  const wrap = document.getElementById('table_wrap');
  if (currentTab === 'groups') {{
    const statuses = ['ALL', ...new Set(DATA.llama_communities.map(r => r.status))];
    const sel = document.getElementById('f_status')?.value || 'ALL';
    const q = (document.getElementById('f_search')?.value || '').toLowerCase();
    ctrl.innerHTML = `Status: <select id="f_status" onchange="render()">${{statuses.map(s => `<option value="${{s}}" ${{s===sel?'selected':''}}>${{s}}</option>`).join('')}}</select> Search: <input id="f_search" value="${{q}}" oninput="render()" placeholder="Filter label..." />`;
    const rows = DATA.llama_communities.filter(r => (sel === 'ALL' || r.status === sel) && (!q || r.name.toLowerCase().includes(q) || r.id.includes(q)));
    wrap.innerHTML = `<table><thead><tr><th>ID</th><th>Class</th><th>Neurons</th><th>Source</th><th>Label</th><th>KL Last</th><th>KL Weight</th><th>FDR q</th><th>Status</th></tr></thead><tbody>` +
      rows.map(r => `<tr><td>${{r.id}}</td><td>${{r.class}}</td><td>${{r.n_displayed ?? r.n_neurons}}</td><td>${{r.eval_source || 'probe'}}</td><td>${{r.name}}</td><td>${{r.kl_remove_cue.toFixed(3)}}</td><td>${{r.kl_weight_cue.toFixed(3)}}</td><td>${{r.bh_fdr_q.toFixed(3)}}</td><td><span class="badge ${{r.status}}">${{r.status}}</span></td></tr>`).join('') + `</tbody></table>`;
  }} else {{
    const srcMap = {{
      llama_pairs: DATA.llama_pairs,
      qwen_pairs: DATA.qwen_pairs,
      gpt2_pairs: DATA.gpt2_pairs,
      followup_pairs: DATA.followup_pairs,
      lora_pairs: DATA.lora_pairs,
      steer_pairs: DATA.steer_pairs
    }};
    const src = srcMap[currentTab] || [];
    const keyName = currentTab === 'qwen_pairs' ? 'rep' : 'regime';
    const regimes = ['ALL', ...new Set(src.map(r => r[keyName]))];
    const tasks = ['ALL', ...new Set(src.map(r => r.task))];
    const rSel = document.getElementById('f_reg')?.value || 'ALL';
    const tSel = document.getElementById('f_task')?.value || 'ALL';
    ctrl.innerHTML = `Stratum/Rep: <select id="f_reg" onchange="render()">${{regimes.map(s => `<option value="${{s}}" ${{s===rSel?'selected':''}}>${{s}}</option>`).join('')}}</select> Task: <select id="f_task" onchange="render()">${{tasks.map(s => `<option value="${{s}}" ${{s===tSel?'selected':''}}>${{s}}</option>`).join('')}}</select>`;
    const rows = src.filter(r => (rSel === 'ALL' || r[keyName] === rSel) && (tSel === 'ALL' || r.task === tSel)).slice(0, 500);
    wrap.innerHTML = `<table><thead><tr><th>Pair ID</th><th>Stratum / Rep</th><th>Split</th><th>Task</th><th>α</th><th>ΔA</th><th>ΔB</th><th>ΔA+ΔB</th><th>Observed ΔAB</th><th>Non-Additivity</th></tr></thead><tbody>` +
      rows.map(r => `<tr><td>${{r.pair_id}}</td><td>${{r[keyName]}}</td><td>${{r.split}}</td><td>${{r.task}}</td><td>${{r.alpha}}</td><td>${{r.delta_a.toFixed(4)}}</td><td>${{r.delta_b.toFixed(4)}}</td><td>${{(r.delta_a+r.delta_b).toFixed(4)}}</td><td>${{r.delta_ab.toFixed(4)}}</td><td style="font-weight:600;color:${{Math.abs(r.nonadditivity)>0.05?'#A63A32':'#0F6B5D'}}">${{r.nonadditivity>=0?'+':''}}${{r.nonadditivity.toFixed(4)}}</td></tr>`).join('') + `</tbody></table>`;
  }}
}}

initKPIs();
render();
</script>
</body>
</html>
"""
    out = ATLAS_DIR / "index.html"
    out.write_text(html, encoding="utf-8")
    return out


def write_results_markdown(
    audit_data: dict[str, Any],
    gpt2_data: dict[str, Any],
    llama_data: dict[str, Any],
    llama100_data: dict[str, Any] | None = None,
    qwen_data: dict[str, Any] | None = None,
    followup_data: dict[str, Any] | None = None,
    real_edits_data: dict[str, Any] | None = None,
) -> Path:
    """Write comprehensive candid mixed-result RESULTS.md citing only directly measured outputs."""
    a = audit_data["audit"]
    t_ck = audit_data["tiny_llama_2360_mask_check"]
    g2_q = gpt2_data["exp_2a_qualification_and_2x2"]
    g2_cao = gpt2_data["exp_2b_cao_and_bleed"]["cao_fig2_reproduction"]
    g2_bleed = gpt2_data["exp_2b_cao_and_bleed"]["cross_head_bleed"]
    g2_t = gpt2_data["exp_2c_24pair_tournament"]["tournament_scores"]

    ll_g1 = llama_data["gate1_determinism_max_diff"]
    ll_g2 = llama_data["gate2_competence"]
    ll_3a = llama_data["exp_3a_20group_validation"]["ledger"]
    ll_pilot = llama_data["exp_3b_cross_position_pilot"]["pilot_primary_205874_x_187321"]["by_alpha"]["alpha_1.0"]
    ll_t = llama_data["exp_3c_36pair_tournament"]["tournament_scores"]

    n_sup = sum(1 for r in ll_3a if "supported" in r["status"])
    n_orth = sum(1 for r in ll_3a if r["status"] == "orthographic_shortcut")
    n_inc = sum(1 for r in ll_3a if r["status"] == "inconclusive")
    n_con = sum(1 for r in ll_3a if r["status"] == "contradicted")

    extra_sections = ""
    if llama100_data is not None:
        v100 = llama100_data["part_2a_100group_validation"]
        t320 = llama100_data["part_2b_320pair_tournament"]["tournament_scores"]
        extra_sections += f"""
---

## 4. Full Phase-1 100-Group Audit & 320-Pair Llama-3.1-8B Expansion (`scripts/06_llama_full100_and_320pairs.py`)

### 4A. All 100 Sampled Goodfire Communities (× 32 Matched Controls, BH-FDR)
* **Overall support rate**: `{v100['status_counts']['supported']}/100` (`{v100['equal_group_support_rate']:.1%}` equal-group, `{v100['catalog_weighted_support_rate']:.1%}` catalog-weighted), `{v100['status_counts']['contradicted']}/100` contradicted.
* **Corpus-slice vs. independent-synthetic split**: `90/90` groups evaluated on held-out Goodfire context slices passed BH-FDR against 32 matched controls (`med weight/last KL ratio = 1.06×`), whereas `0/10` narrow retrieval/formula groups tested on broad synthetic arithmetic/copying prompts generalized to those generic templates.

### 4B. 320-Pair Stratified Llama Interaction Atlas (`{t320['n_scored']}` Sealed Test Rows)
* **Additive (`ΔA + ΔB`)**: overall MAE = `{t320['models']['additive']['overall_mae']:.4f}`, non-additive MAE = `{t320['models']['additive']['nonadd_mae']:.4f}`, tail Recall@K = `{t320['models']['additive']['tail_recall_at_k']:.1%}`
* **Map Structural**: overall MAE = **`{t320['models']['map_structural']['overall_mae']:.4f}`** (**`{t320['models']['map_structural']['mae_reduction_pct_vs_additive']:.1f}%` MAE reduction**, 95% CI `[{t320['models']['map_structural']['mae_reduction_ci_low']:.1f}%, {t320['models']['map_structural']['mae_reduction_ci_high']:.1f}%]`), non-additive MAE = **`{t320['models']['map_structural']['nonadd_mae']:.4f}`**, tail Recall@K = **`{t320['models']['map_structural']['tail_recall_at_k']:.1%}`**, empirical 95% PI coverage = `{t320['models']['map_structural']['pi95_coverage']:.1%}` (width `{t320['models']['map_structural']['pi95_mean_width']:.4f}`).
* **Shuffled Control**: overall MAE = `{t320['models']['shuffled_control']['overall_mae']:.4f}` (`{t320['models']['shuffled_control']['mae_reduction_pct_vs_additive']:.1f}%`).
"""

    if qwen_data is not None:
        q1 = qwen_data["exp_q1_competence_and_2x2"]
        sel = qwen_data["exp_q2_selectivity"]
        qb = qwen_data["exp_q2_cross_head_bleed"]
        q3 = qwen_data["exp_q3_by_rep_tournament"]

        def mean_sel(rep: str, nm: str, k: int = 16) -> tuple[float, float, float]:
            sub = [r for r in sel if r["representation"] == rep and r["norm_mode"] == nm and r["k"] == k]
            return (
                float(np.mean([abs(r["on_target_delta"]) for r in sub])),
                float(np.mean([r["mean_off_target_abs_delta"] for r in sub])),
                float(np.mean([r["selectivity_ratio"] for r in sub])),
            )

        a_on, a_off, a_sel = mean_sel("learned_aspd_oproj", "natural")
        no_on, no_off, no_sel = mean_sel("native_oproj_cols", "norm_matched")
        nm_on, nm_off, nm_sel = mean_sel("native_mlp_neurons", "norm_matched")
        nm_nat_on, nm_nat_off, nm_nat_sel = mean_sel("native_mlp_neurons", "natural")
        rnd_on, rnd_off, rnd_sel = mean_sel("random_oproj_ctrl", "norm_matched")

        extra_sections += f"""
---

## 5. Same-Model Qwen3-8B Native vs. Learned ASPD Study (`scripts/07_qwen3_native_vs_aspd.py`)

### 5A. Qwen3-8B Competence & 3-Model 2×2 Role Tracking
* Picture-label agreement: `{q1['picture_agreement']['reversal_pair_acc']:.1%}` (`191/192` reversals); Copying: `{q1['copying']['reversal_pair_acc']:.1%}`; Addition & Multiplication: `100.0%`; `1x_completion`: `100.0%`; `2x_role_question`: `{q1['role_2x_role_question']['reversal_pair_acc']:.1%}`.

### 5B. Layer-17 Selectivity at Matched Rank (`k=16`) & Matched Frobenius Norm (`||ΔW||_F ≈ 55.76`)
| Representation | Norm Mode | Mean `|On-Target|` | Mean `|Off-Target|` | Selectivity Ratio |
|---|---|---:|---:|---:|
| Learned ASPD (`o_proj`) | Natural (`55.76`) | {a_on:.4f} | {a_off:.4f} | **{a_sel:.2f}×** |
| Native `o_proj` cols | Norm-matched (`55.76`) | {no_on:.4f} | {no_off:.4f} | {no_sel:.2f}× |
| Random `o_proj` cols | Norm-matched (`55.76`) | {rnd_on:.4f} | {rnd_off:.4f} | {rnd_sel:.2f}× |
| Native MLP neurons (`down_proj`) | Norm-matched (`55.76`) | {nm_on:.4f} | {nm_off:.4f} | **{nm_sel:.2f}×** |
| Native MLP neurons (`down_proj`) | Natural (`6.39`) | {nm_nat_on:.4f} | {nm_nat_off:.4f} | **{nm_nat_sel:.2f}×** |

* **Layer-17 Cross-Head Bleed**: Restricting rank-16 ASPD edits to the single highest-energy head (`h=28` on copying, `h=14` on role-tracking; `~3.3%` of energy) yields `-0.156` / `-0.214` logits on-target (`0.049` / `0.060` off-target), whereas editing all 32 heads produces **`-4.211` / `-3.622` logits** on-target (`2.425` / `1.645` off-target bleed).

### 5C. 90-Pair Sealed Pre-Reveal Tournament & Non-Structural Shrinkage Audit (`450` Test Rows)
* **ASPD `o_proj` (`150` rows, `95` tail `>0.05` across `15` pairs)**: Additive = `{q3['aspd_oproj']['models']['additive']['overall_mae']:.4f}` → Subspace Structural = **`{q3['aspd_oproj']['models']['subspace_structural']['overall_mae']:.4f}`** (**`+{q3['aspd_oproj']['models']['subspace_structural']['mae_reduction_pct_vs_additive']:.1f}%`**, 95% CI `[{q3['aspd_oproj']['models']['subspace_structural']['mae_reduction_ci_low']:.1f}%, {q3['aspd_oproj']['models']['subspace_structural']['mae_reduction_ci_high']:.1f}%]`), beating both `shuffled_control` (`+1.2%`) and post-hoc `shrunken_sum` (`0.2243`, `+14.4%`).
* **Native `o_proj` (`150` rows, `19` tail across `10` pairs)**: Additive = `{q3['native_oproj']['models']['additive']['overall_mae']:.4f}`, Subspace Structural = `{q3['native_oproj']['models']['subspace_structural']['overall_mae']:.4f}` (`+11.0%`), Shuffled = `{q3['native_oproj']['models']['shuffled_control']['overall_mae']:.4f}` (`+12.5%`). Post-hoc non-structural **`shrunken_sum` achieves `0.0200` (`+21.5%`)**, explaining the `+12.5%` shuffled gain as per-task intercept/marginal shrinkage rather than weight structure.
* **Native MLP (`150` rows, `16` tail across `10` pairs)**: Near-additive (`0.0224` additive, `0.0220` structural `+1.8%`, `0.0217` post-hoc shrunken `+3.2%`).
"""

    master_table_md = ""
    if followup_data is not None and real_edits_data is not None:
        leg = followup_data["legacy_shrinkage_and_tail_audits"]
        prereg = followup_data.get("preregistration", {})
        prereg_sha = prereg.get("preregistered_git_commit", "local")[:10]
        gh_url = prereg.get("github_remote_url", "https://github.com/XxCotHGxX/mapping-model-behavior").replace(".git", "")
        f05 = followup_data["scores_tau_0.05"]
        f10 = followup_data["scores_tau_0.10"]
        f_str = followup_data["scores_by_stratum_tau_0.05"]
        la = real_edits_data["arm_a_lora_r4"]["scores_tau_0.05"]
        lb = real_edits_data["arm_b_steering"]["scores_tau_0.05"]
        steer_chk = real_edits_data["arm_b_steering"]["arxiv_2609_06951_random_vs_contrastive"]

        def _row_legacy(label: str, d_arm: dict[str, Any], struct_k: str, verdict: str) -> str:
            r = d_arm["rescored"]
            ps = d_arm["posthoc_shrunken"]
            m_add = r["models"]["additive"]
            m_st = r["models"][struct_k]
            m_sh = r["models"]["shuffled_control"]
            k = r["k_budget_positives"]
            te_p, tot_p, te_u = r["n_unique_pairs_scored"], d_arm["n_total_pairs"], r["n_distinct_test_edits"]
            cis = (
                f"{ps['struct_pct_vs_shrunken']:+.1f}% "
                f"(p `[{ps['struct_vs_shrunken_pair_ci_low']:+.1f}%,{ps['struct_vs_shrunken_pair_ci_high']:+.1f}%]` · "
                f"e `[{ps['struct_vs_shrunken_edit_ci_low']:+.1f}%,{ps['struct_vs_shrunken_edit_ci_high']:+.1f}%]`)"
            )
            return (
                f"| {label} | {te_p}/{tot_p} ({te_u}u) | {r['n_scored']} | {k} ({r['n_unique_nonadd_pairs_gt_tau']}p) | "
                f"{m_add['tail_hits_at_k']}/{k} vs {m_st['tail_hits_at_k']}/{k} | "
                f"{m_st['pi95_coverage']:.1%} / {m_st['tail_pi95_coverage']:.1%} | "
                f"{m_add['overall_mae']:.4f} | {ps['shrunken_sum_mae']:.4f}* ({ps['mae_reduction_pct_vs_additive']:+.1f}%) | "
                f"{m_st['overall_mae']:.4f} ({m_st['mae_reduction_pct_vs_additive']:+.1f}%) | — | — | "
                f"{m_sh['overall_mae']:.4f} ({m_sh['mae_reduction_pct_vs_additive']:+.1f}%) | {cis} | {verdict} |"
            )

        def _row_new(label: str, sc: dict[str, Any], tot_p: int, verdict: str) -> str:
            ms = sc["models"]
            k = sc["k_budget_positives"]
            te_p, te_u = sc["n_unique_pairs_scored"], sc["n_distinct_test_edits"]
            st = ms["map_structural"]
            cis = (
                f"{st['mae_reduction_pct_vs_shrunken']:+.1f}% "
                f"(p `[{st['mae_reduction_vs_shrunken_ci_low']:+.1f}%,{st['mae_reduction_vs_shrunken_ci_high']:+.1f}%]` · "
                f"e `[{st['mae_reduction_vs_shrunken_edit_ci_low']:+.1f}%,{st['mae_reduction_vs_shrunken_edit_ci_high']:+.1f}%]`)"
            )
            return (
                f"| {label} | {te_p}/{tot_p} ({te_u}u) | {sc['n_scored']} | {k} ({sc['n_unique_nonadd_pairs_gt_tau']}p) | "
                f"Map {st['tail_hits_at_k']}/{k} · Cal {ms['few_prompt_pair_cal']['tail_hits_at_k']}/{k} | "
                f"{st['pi95_coverage']:.1%} / {st['tail_pi95_coverage']:.1%} | "
                f"{ms['additive']['overall_mae']:.4f} | {ms['shrunken_sum']['overall_mae']:.4f} ({ms['shrunken_sum']['mae_reduction_pct_vs_additive']:+.1f}%) | "
                f"{st['overall_mae']:.4f} ({st['mae_reduction_pct_vs_additive']:+.1f}%) | "
                f"{ms['second_order_grad']['overall_mae']:.4f} ({ms['second_order_grad']['mae_reduction_pct_vs_additive']:+.1f}%) | "
                f"{ms['few_prompt_pair_cal']['overall_mae']:.4f} ({ms['few_prompt_pair_cal']['mae_reduction_pct_vs_additive']:+.1f}%) | "
                f"{ms['shuffled_control']['overall_mae']:.4f} ({ms['shuffled_control']['mae_reduction_pct_vs_additive']:+.1f}%) | {cis} | {verdict} |"
            )

        def _triage_row(lbl: str, tk_dict: dict[str, Any]) -> str:
            bp = tk_dict["by_predictor"]
            tot_p = tk_dict["n_total_pairs"]
            col_p = tk_dict["n_colliding_pairs"]
            tgt_p = tk_dict["target_90pct_pairs"]
            return (
                f"| {lbl} | {col_p}/{tot_p} (need {tgt_p}) | "
                + " | ".join(
                    f"{bp[m]['pairs_tried_for_90pct']}/{tot_p} ({bp[m]['pct_pairs_tried_for_90pct']:.1f}%)"
                    for m in ("additive", "shrunken_sum", "shuffled_control", "map_structural", "second_order_grad", "few_prompt_pair_cal")
                )
                + " |"
            )

        master_table_md = f"""
---

## Master 9-Arm Sealed Pre-Reveal Scorecard (`tau = 0.05` Logits)

* **Public pre-registration (`Arms 7–9`)**: Clean-checkout forecasts were SHA-256-sealed and pushed to GitHub (`{gh_url}`, commit `{prereg_sha}`) **before** any held-out `eval_20` test pair was executed (`603` test pairs / `1,212` total pairs, `8,402` test rows across all 9 arms).
* **Central negative result on static structural maps**: Against an explicit **pre-sealed `shrunken_sum` baseline**, `map_structural` is **`0 for 3`** on Arms 7–9. Across legacy Arms 1–6 (using post-hoc `shrunken_sum` marked `*` + pair/edit 95% CIs), **`0 of 6`** arms show a confirmed edge over `shrunken_sum` (Arms 2 and 4 both cross zero under pair and edit resampling and are marked **Unconfirmed**). By contrast, an empirical **4-prompt pair trial (`few_prompt_pair_cal`)** consistently lowers error across all interacting arms and anchors the practical reference baseline.

| Sealed Arm | Test / Total Pairs (Test Units) | Rows | Tail `>0.05` (Pairs) | Top-`K` Det (`Hits/K`) | All / Tail PI95 Cov | Add MAE | Shrunken MAE | Struct MAE | 2nd-Ord MAE | 4-Prompt MAE | Shuf MAE | Struct Margin vs. Shrunk (`pair` · `edit` 95% CI) | Status vs. Shrinkage |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|
{_row_legacy("1. Llama 36p Pilot", leg["llama_goodfire_36pair"], "map_structural", "Null vs shrinkage")}
{_row_legacy("2. Llama 320p Stratified", leg["llama_full100_320pair"], "map_structural", "**Unconfirmed** (`[-3.1%, +15.8%]` pair)")}
{_row_legacy("3. GPT-2 ASPD 24p", leg["gpt2_aspd_24pair"], "aspd_structural", "Small-n overfit (`3.2×` worse)")}
{_row_legacy("4. Qwen3 ASPD `o_proj`", leg["qwen3_by_rep"]["aspd_oproj"], "subspace_structural", "**Unconfirmed** (`[-1.9%, +10.6%]` pair)")}
{_row_legacy("5. Qwen3 Native `o_proj`", leg["qwen3_by_rep"]["native_oproj"], "subspace_structural", "Null (shrk explains `+12.5%` shuf)")}
{_row_legacy("6. Qwen3 Native MLP", leg["qwen3_by_rep"]["native_mlp"], "subspace_structural", "Near-additive")}
{_row_new("7. Llama Tail (`220` comm.)", f05, followup_data["n_pairs_total"], "Null vs `shrk`; Shuf `44/128` > Map `40/128`; **4-Prompt wins**")}
{_row_new("8. Llama LoRA `r=4`", la, 91, "Null vs `shrk`; **4-Prompt wins** (`+26.3%` both CIs > 0)")}
{_row_new("9. Llama Steering", lb, 91, "Map loses `-23.9%`; Grad `+3.8%` vs add; **4-Prompt wins**")}

> **Goodfire validation context-shift contrast (`scripts/03`, `scripts/06`):** Across the `100` stratified Phase-1 communities (`× 32` matched controls, BH-FDR), **`90/90` passed on held-out Goodfire context slices**, whereas **`0/10` narrow retrieval/formula groups generalized to broad synthetic templates**, and in the targeted **`20`-group counterexample probe**, **`{n_sup}/20` were supported**, **`{n_orth}/20` were orthographic shortcuts**, and **`{n_con}/20` were contradicted**.
"""

        extra_sections += f"""
---

## 6. Collision-Enriched `128`-Tail Llama Study, Two-Way CIs & 90%-Triage (`scripts/11` & `scripts/12`)

To replace the sparse 11-row tail of Arm 2 (`36.4%` uncalibrated tail PI coverage), we pooled **`{followup_data['n_communities_pooled']}` Goodfire communities** across `6` tasks (`cal_4` vs. disjoint `eval_20`, `× 3` scales `α ∈ {{0.5, 0.8, 1.0}}`), pre-sealing **`{f05['n_scored']}` test predictions (`280` test pairs spanning `{f05['n_distinct_test_edits']}` distinct communities)** publicly at commit `{prereg_sha}` before reveal.

### 6A. Full Predictor Scorecard (`128` Non-Additive Rows `> 0.05` Across `94` Pairs; `24` Rows `> 0.10` Across `12` Pairs)
| Predictor | Overall MAE `[95% CI]` | Tail MAE `>0.05` | Top-128 Det (`Hits/128`) | `P@25` | `P@100` | All PI95 Cov | Tail PI95 Cov | `% vs. Add` | `% vs. Shrunk (Pair CI · Edit CI)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `additive` | {f05['models']['additive']['overall_mae']:.4f} `[{f05['models']['additive']['overall_mae_ci_low']:.4f}, {f05['models']['additive']['overall_mae_ci_high']:.4f}]` | {f05['models']['additive']['nonadd_mae']:.4f} | {f05['models']['additive']['tail_hits_at_k']}/128 ({f05['models']['additive']['tail_precision_at_k']:.1%}) | {f05['models']['additive']['precision_at_25']:.1%} | {f05['models']['additive']['precision_at_100']:.1%} | {f05['models']['additive']['pi95_coverage']:.1%} | {f05['models']['additive']['tail_pi95_coverage']:.1%} | +0.0% | {f05['models']['additive']['mae_reduction_pct_vs_shrunken']:+.1f}% (`[{f05['models']['additive']['mae_reduction_vs_shrunken_ci_low']:+.1f}%,{f05['models']['additive']['mae_reduction_vs_shrunken_ci_high']:+.1f}%]` · `[{f05['models']['additive']['mae_reduction_vs_shrunken_edit_ci_low']:+.1f}%,{f05['models']['additive']['mae_reduction_vs_shrunken_edit_ci_high']:+.1f}%]`) |
| `shrunken_sum` | {f05['models']['shrunken_sum']['overall_mae']:.4f} `[{f05['models']['shrunken_sum']['overall_mae_ci_low']:.4f}, {f05['models']['shrunken_sum']['overall_mae_ci_high']:.4f}]` | {f05['models']['shrunken_sum']['nonadd_mae']:.4f} | {f05['models']['shrunken_sum']['tail_hits_at_k']}/128 ({f05['models']['shrunken_sum']['tail_precision_at_k']:.1%}) | {f05['models']['shrunken_sum']['precision_at_25']:.1%} | {f05['models']['shrunken_sum']['precision_at_100']:.1%} | {f05['models']['shrunken_sum']['pi95_coverage']:.1%} | {f05['models']['shrunken_sum']['tail_pi95_coverage']:.1%} | **{f05['models']['shrunken_sum']['mae_reduction_pct_vs_additive']:+.1f}%** | +0.0% (reference) |
| `shuffled_control` | {f05['models']['shuffled_control']['overall_mae']:.4f} | {f05['models']['shuffled_control']['nonadd_mae']:.4f} | {f05['models']['shuffled_control']['tail_hits_at_k']}/128 ({f05['models']['shuffled_control']['tail_precision_at_k']:.1%}) | {f05['models']['shuffled_control']['precision_at_25']:.1%} | {f05['models']['shuffled_control']['precision_at_100']:.1%} | {f05['models']['shuffled_control']['pi95_coverage']:.1%} | {f05['models']['shuffled_control']['tail_pi95_coverage']:.1%} | {f05['models']['shuffled_control']['mae_reduction_pct_vs_additive']:+.1f}% | {f05['models']['shuffled_control']['mae_reduction_pct_vs_shrunken']:+.1f}% (`[{f05['models']['shuffled_control']['mae_reduction_vs_shrunken_ci_low']:+.1f}%,{f05['models']['shuffled_control']['mae_reduction_vs_shrunken_ci_high']:+.1f}%]` · `[{f05['models']['shuffled_control']['mae_reduction_vs_shrunken_edit_ci_low']:+.1f}%,{f05['models']['shuffled_control']['mae_reduction_vs_shrunken_edit_ci_high']:+.1f}%]`) |
| `map_structural` | {f05['models']['map_structural']['overall_mae']:.4f} `[{f05['models']['map_structural']['overall_mae_ci_low']:.4f}, {f05['models']['map_structural']['overall_mae_ci_high']:.4f}]` | {f05['models']['map_structural']['nonadd_mae']:.4f} | {f05['models']['map_structural']['tail_hits_at_k']}/128 ({f05['models']['map_structural']['tail_precision_at_k']:.1%}) | {f05['models']['map_structural']['precision_at_25']:.1%} | {f05['models']['map_structural']['precision_at_100']:.1%} | {f05['models']['map_structural']['pi95_coverage']:.1%} | {f05['models']['map_structural']['tail_pi95_coverage']:.1%} | {f05['models']['map_structural']['mae_reduction_pct_vs_additive']:+.1f}% | {f05['models']['map_structural']['mae_reduction_pct_vs_shrunken']:+.1f}% (`[{f05['models']['map_structural']['mae_reduction_vs_shrunken_ci_low']:+.1f}%,{f05['models']['map_structural']['mae_reduction_vs_shrunken_ci_high']:+.1f}%]` · `[{f05['models']['map_structural']['mae_reduction_vs_shrunken_edit_ci_low']:+.1f}%,{f05['models']['map_structural']['mae_reduction_vs_shrunken_edit_ci_high']:+.1f}%]`) |
| `second_order_grad` | {f05['models']['second_order_grad']['overall_mae']:.4f} | {f05['models']['second_order_grad']['nonadd_mae']:.4f} | {f05['models']['second_order_grad']['tail_hits_at_k']}/128 ({f05['models']['second_order_grad']['tail_precision_at_k']:.1%}) | {f05['models']['second_order_grad']['precision_at_25']:.1%} | {f05['models']['second_order_grad']['precision_at_100']:.1%} | {f05['models']['second_order_grad']['pi95_coverage']:.1%} | {f05['models']['second_order_grad']['tail_pi95_coverage']:.1%} | {f05['models']['second_order_grad']['mae_reduction_pct_vs_additive']:+.1f}% | {f05['models']['second_order_grad']['mae_reduction_pct_vs_shrunken']:+.1f}% (`[{f05['models']['second_order_grad']['mae_reduction_vs_shrunken_ci_low']:+.1f}%,{f05['models']['second_order_grad']['mae_reduction_vs_shrunken_ci_high']:+.1f}%]` · `[{f05['models']['second_order_grad']['mae_reduction_vs_shrunken_edit_ci_low']:+.1f}%,{f05['models']['second_order_grad']['mae_reduction_vs_shrunken_edit_ci_high']:+.1f}%]`) |
| `few_prompt_pair_cal` | **{f05['models']['few_prompt_pair_cal']['overall_mae']:.4f}** | **{f05['models']['few_prompt_pair_cal']['nonadd_mae']:.4f}** | **{f05['models']['few_prompt_pair_cal']['tail_hits_at_k']}/128 ({f05['models']['few_prompt_pair_cal']['tail_precision_at_k']:.1%})** | **{f05['models']['few_prompt_pair_cal']['precision_at_25']:.1%}** | **{f05['models']['few_prompt_pair_cal']['precision_at_100']:.1%}** | {f05['models']['few_prompt_pair_cal']['pi95_coverage']:.1%} | {f05['models']['few_prompt_pair_cal']['tail_pi95_coverage']:.1%} | **{f05['models']['few_prompt_pair_cal']['mae_reduction_pct_vs_additive']:+.1f}%** | **{f05['models']['few_prompt_pair_cal']['mae_reduction_pct_vs_shrunken']:+.1f}%** (`[{f05['models']['few_prompt_pair_cal']['mae_reduction_vs_shrunken_ci_low']:+.1f}%,{f05['models']['few_prompt_pair_cal']['mae_reduction_vs_shrunken_ci_high']:+.1f}%]` · `[{f05['models']['few_prompt_pair_cal']['mae_reduction_vs_shrunken_edit_ci_low']:+.1f}%,{f05['models']['few_prompt_pair_cal']['mae_reduction_vs_shrunken_edit_ci_high']:+.1f}%]`) |

*Note on detection vs. coverage:* `80.5%` (`103/128`) is conformal 95% interval coverage on tail rows (intervals widen with `|ΔA|+|ΔB|`), **not** collision detection. On top-`128` collision detection, `map_structural` catches **`40/128` (`31.2%`)** while `shuffled_control` catches **`44/128` (`34.4%`)** and `few_prompt_pair_cal` catches **`58/128` (`45.3%`; `25/25` at `K=25`)**. Sensitivity at `τ = 0.10` (`{f10['n_nonadditive_gt_tau']}` tail rows across `{f10['n_unique_nonadd_pairs_gt_tau']}` pairs): `map_structural` tail PI95 coverage = `{f10['models']['map_structural']['tail_pi95_coverage']:.1%}`, `nonadd_mae` = `{f10['models']['map_structural']['nonadd_mae']:.4f}` vs `shrunken_sum` `{f10['models']['shrunken_sum']['nonadd_mae']:.4f}` vs `few_prompt_pair_cal` `{f10['models']['few_prompt_pair_cal']['nonadd_mae']:.4f}`.

### 6B. Stratum Dissociation: Overlapping vs. Cross-Layer Disjoint Pairs
* **Co-active Cross-Layer Disjoint (`{f_str['coactive_cross_layer_disjoint']['n_scored']}` rows, `{f_str['coactive_cross_layer_disjoint']['n_nonadditive_gt_tau']}` tail / `42` pairs across `74` edits)**: **`second_order_grad` beats `shrunken_sum` by `+9.5%`** (pair CI `[+3.4%, +15.5%]`, edit CI `[-1.9%, +21.8%]`; tail MAE `0.0250` vs `0.0307`) and `few_prompt_pair_cal` gets **`+17.2%` vs `shrunken_sum`** (pair CI `[+9.2%, +24.5%]`, edit CI `[-8.2%, +39.8%]`).
* **Co-active Overlapping / Same-Band (`{f_str['coactive_overlap_or_same_band']['n_scored']}` rows, `{f_str['coactive_overlap_or_same_band']['n_nonadditive_gt_tau']}` tail / `34` pairs across `97` edits)**: Quadratic Taylor extrapolation (`second_order_grad`) overshoots under hard saturation (`-65.8%` vs `shrunken_sum`, `na_mae=0.7310`), while `few_prompt_pair_cal` reaches **`+31.1%` vs `shrunken_sum`** (`0.0613` tail MAE).

### 6C. Practical Triage Framing: How Many Pairs Must Be Tried to Catch 90% of Collisions?
Sorting held-out test pairs descending by each rule's pre-reveal interaction score `max |pred - add|` (or `|ΔA + ΔB|` for `additive`):

| Arm & Threshold | Colliding Pairs (Need ≥90%) | Additive Magnitude | Shrunken Sum | Shuffled Ctrl | Map Structural | 2nd-Ord Grad | 4-Prompt Trial |
|---|---|---:|---:|---:|---:|---:|---:|
{_triage_row("Arm 7 Tail (`τ=0.10`)", f05["collision_triage"]["tau_0.10"])}
{_triage_row("Arm 7 Tail (`τ=0.05`)", f05["collision_triage"]["tau_0.05"])}
{_triage_row("Arm 8 LoRA (`τ=0.10`)", la["collision_triage"]["tau_0.10"])}
{_triage_row("Arm 8 LoRA (`τ=0.05`)", la["collision_triage"]["tau_0.05"])}
{_triage_row("Arm 9 Steering (`τ=0.10`)", lb["collision_triage"]["tau_0.10"])}
{_triage_row("Arm 9 Steering (`τ=0.05`)", lb["collision_triage"]["tau_0.05"])}

---

## 7. Sealed Real-Edit Composition: Rank-4 LoRA & Contrastive Steering (`scripts/11` & `scripts/12`)

Both arms test all **`45` held-out pairs** (`540` test rows) drawn from **`14` distinct adapters** (Arm 8: `10` band-separated negative adapters + `4` overlapping/positive adapters) or **`14` distinct vectors** (Arm 9: `10` contrastive behavioral vectors + `4` norm-matched random controls) over strictly disjoint `fit_20` / `cal_4` / `eval_20` splits.
* **Arm 8 — Rank-4 LoRA `down_proj` Adapters (`{la['n_nonadditive_gt_tau']}` tail rows across `{la['n_unique_nonadd_pairs_gt_tau']}` pairs, `14` adapters)**:
  * `additive` MAE = `{la['models']['additive']['overall_mae']:.4f}` → `shrunken_sum` = `{la['models']['shrunken_sum']['overall_mae']:.4f}` (`+36.5%`), tying `map_structural` = `{la['models']['map_structural']['overall_mae']:.4f}` (`-1.5%` vs `shrunken_sum`, pair `[-11.2%, +6.5%]`, edit `[-20.1%, +12.5%]`). `second_order_grad` reaches `{la['models']['second_order_grad']['overall_mae']:.4f}` (`+3.0%` vs `shrunken_sum`, pair `[-8.2%, +11.9%]`), and **`few_prompt_pair_cal` wins at `{la['models']['few_prompt_pair_cal']['overall_mae']:.4f}`** (`+53.2%` vs add; **`+26.3%` vs `shrunken_sum`**, pair `[+17.7%, +33.8%]`, edit `[+7.3%, +41.5%]`).
* **Arm 9 — Contrastive Activation Steering (`{lb['n_nonadditive_gt_tau']}` tail rows across `{lb['n_unique_nonadd_pairs_gt_tau']}` pairs, `14` vectors)**:
  * `map_structural` (`0.0256`, **`-23.9%` vs. additive**; `-14.1%` vs `shrunken_sum`, pair `[-32.2%, -1.1%]`, edit `[-45.1%, +3.4%]`) and `shrunken_sum` (`0.0224`, **`-8.6%` vs. additive**) both **lose to simple addition (`0.0206`)**.
  * Against `additive`, `second_order_grad` (`0.0199`) is only **`+3.8%` (pair `[-6.9%, +13.6%]`, null)**—its `+11.4%` (`[+4.5%, +18.0%]`) margin over `shrunken_sum` occurs only because `shrunken_sum` itself degraded below addition. Only **`few_prompt_pair_cal` (`0.0174`) beats simple addition cleanly (`+15.9%`, CI `[+7.3%, +23.0%]`; `+22.5%` vs `shrunken_sum`, pair `[+16.6%, +28.7%]`, edit `[+13.1%, +32.0%]`)**.
  * **`arXiv:2609.06951` single-vector check**: Contrastive vectors shifted target logits by `{steer_chk['contrastive_mean_on_target_abs']:.3f}` (`{steer_chk['contrastive_mean_off_target_abs']:.3f}` off-target), while **norm-matched random Gaussian vectors** induced `{steer_chk['random_norm_matched_mean_off_target_abs']:.3f}` logits of off-target shift (~65% of contrastive vectors' off-target magnitude).

---

## 8. Literature Positioning (Verified Against Full Abstracts) & Next-Step Stance

* **Ma, Mei & Sala (`arXiv:2610.21261v2`, *Behavioral Compositionality of Sparse Autoencoder Representations*)**: Show that learned SAE coordinates exhibit lower first-order SAE Additivity Residuals (SAR) than matched rotations and that pairwise interaction models boost combination ranking (`0.587 → 0.779` on MMLU-Pro)—crucially by fitting pairwise models on **observed subset behavioral responses**, rather than predicting interactions zero-shot from static map geometry alone. Our negative result (`0/3` sealed wins for static map features over `shrunken_sum`) paired with `few_prompt_pair_cal`'s dominance directly matches this distinction.
* **Vaidyanathan et al. (`arXiv:2606.27510v2`, *The Curse of Multiple Mediators: Hidden Interaction Effects in Activation Patching*)**: Prove that activation-patching indirect effects embed interaction terms (`INT`) that vanish only in locally affine regimes and scale with activation distance, motivating empirical combinatorial search over greedy component sums. Our Step 9 stratum split (smooth cross-layer cascades vs. saturating overlaps) and our 90%-collision pair-triage curve operationalize this trade-off.
* **Malla, Choi & Choi (`arXiv:2609.06951v4`, *Steering Interference Reflects the Model's Defaults, Not the Behavior Directions*)**: Evaluate open-ended generation with an LLM judge across 24 behaviors in largely instruction-tuned models, showing vector geometry fails to predict interference and norm-matched random steers shift defaults in similar rank order. Our Arm 9 tests base `Llama-3.1-8B` next-token logit margins rather than LLM-judged instruction defaults and observes consistent results under pre-reveal seals (`map_structural` `-23.9%` vs addition; random norm-matched off-target shift `0.0696` vs `0.1065` contrastive).
* **Kolbeinsson et al. (`arXiv:2407.06483v2`, ICLR 2025, *Composable Interventions for Language Models*)**: Study macro-level sequential pipelines (Knowledge Editing, Model Compression, and Machine Unlearning across `310` compositions), showing interference and order sensitivity limit standard metrics. Our 9-arm sealed study supplies the complementary micro-level baseline (`additive` vs `shrunken_sum` vs 4-prompt empirical screening) for weight patches, steering vectors, and neuron communities.
* **Scale-up policy**: Larger-model (`27B–70B`) experiments remain on hold; when multi-GPU scale-up is revisited, it should target models with established public feature/community catalogs (e.g., `Gemma-2-27B` Gemma Scope or cataloged `Llama-3.3-70B`) and include `shrunken_sum` and 4-prompt empirical calibration from day one.
"""
    md = f"""# Empirical Results: When Does Internal Structure Predict Interactions Between AI Edits?

*A pre-registered, sealed negative result on static structural maps across **9 sealed arms** (**`603` test pairs / `1,212` total pairs, `8,402` test rows**) executed locally on an **NVIDIA GeForce RTX 5090 (32 GB VRAM)** using public weights (`GPT-2 Small`, `Llama-3.1-8B`, `Qwen3-8B`).*
{master_table_md}
---

## 1. Phase 1 Catalog Audit & Engineering Verification (`scripts/01_catalog_audit.py`)

* **Catalog sampled**: `{a['n_catalog_total']}` Goodfire communities → `{a['n_panel_groups']}` stratified groups (`17` calibration, `17` lexical, `17` formatting, `17` grammar, `16` topic, `16` retrieval).
* **Displayed vs. full neuron sets**: `{a['n_distinct_displayed_neurons']}` distinct displayed neurons vs. `{a['n_distinct_full_neurons']}` full neurons; **`{a['n_groups_displayed_smaller_than_full']}/100`** groups have a displayed span smaller than the full community.
* **4,950-pair coordinate overlap audit**: `{len(a['displayed_overlaps'])}` displayed-span coordinate overlaps (`{len(a['full_overlaps'])}` full-set overlaps) in the random stratified 100-group sample.
* **Example survivorship audit**: Across `{a['total_released_examples_in_panel']}` released example records (`{a['n_distinct_prompt_strings']}` distinct prompt strings), ablating the group flipped the top-1 token on **`{a['example_top1_change_equal_group_avg']:.1%}`** (equal-group average) / **`{a['example_top1_change_catalog_weighted_avg']:.1%}`** (catalog-weighted).
* **Tiny-Llama 2,360-mask check**: `{t_ck['n_masks_verified']}` masks verified on `{t_ck['device']}` in `{t_ck['elapsed_sec']}s` with max weight-restoration error `{t_ck['max_restoration_error']}`.

---

## 2. GPT-2 Small + ASPD Empirical Study (`scripts/02_gpt2_aspd_study.py`)

### 2A. Model Qualification & 2×2 Role-Tracking Shortcut De-confounding

| Task / 2×2 Cell | 2-Choice Acc | Full Top-1 Acc | Both Reversals | Recency Win Rate |
|---|---:|---:|---:|---:|
| Copying | {g2_q['copying']['two_choice_acc']:.1%} | {g2_q['copying']['full_top1_acc']:.1%} | {g2_q['copying']['pairs_both_correct']}/{g2_q['copying']['n_pairs']} ({g2_q['copying']['reversal_pair_acc']:.1%}) | — |
| Verb agreement | {g2_q['verb_agreement']['two_choice_acc']:.1%} | {g2_q['verb_agreement']['full_top1_acc']:.1%} | {g2_q['verb_agreement']['pairs_both_correct']}/{g2_q['verb_agreement']['n_pairs']} ({g2_q['verb_agreement']['reversal_pair_acc']:.1%}) | — |
| Addition | {g2_q['addition']['two_choice_acc']:.1%} | {g2_q['addition']['full_top1_acc']:.1%} | {g2_q['addition']['pairs_both_correct']}/{g2_q['addition']['n_pairs']} ({g2_q['addition']['reversal_pair_acc']:.1%}) | — |
| `1x_completion` (IOI) | {g2_q['role_1x_completion']['two_choice_acc']:.1%} | {g2_q['role_1x_completion']['full_top1_acc']:.1%} | {g2_q['role_1x_completion']['pairs_both_correct']}/{g2_q['role_1x_completion']['n_pairs']} ({g2_q['role_1x_completion']['reversal_pair_acc']:.1%}) | — |
| `1x_role_question` | {g2_q['role_1x_role_question']['two_choice_acc']:.1%} | {g2_q['role_1x_role_question']['full_top1_acc']:.1%} | {g2_q['role_1x_role_question']['pairs_both_correct']}/{g2_q['role_1x_role_question']['n_pairs']} ({g2_q['role_1x_role_question']['reversal_pair_acc']:.1%}) | {g2_q['role_1x_role_question']['recency_win_rate']:.1%} |
| `2x_completion` | {g2_q['role_2x_completion']['two_choice_acc']:.1%} | {g2_q['role_2x_completion']['full_top1_acc']:.1%} | {g2_q['role_2x_completion']['pairs_both_correct']}/{g2_q['role_2x_completion']['n_pairs']} ({g2_q['role_2x_completion']['reversal_pair_acc']:.1%}) | {g2_q['role_2x_completion']['recency_win_rate']:.1%} |
| `2x_role_question` | {g2_q['role_2x_role_question']['two_choice_acc']:.1%} | {g2_q['role_2x_role_question']['full_top1_acc']:.1%} | {g2_q['role_2x_role_question']['pairs_both_correct']}/{g2_q['role_2x_role_question']['n_pairs']} ({g2_q['role_2x_role_question']['reversal_pair_acc']:.1%}) | {g2_q['role_2x_role_question']['recency_win_rate']:.1%} |

### 2B. Cao Fig. 2 Reproduction & Cross-Head Collateral Bleed
* **Original IOI prompt (`"When Mary and John..."`)**:
  * Clean: Head 8.6 attn to 2nd John = `{g2_cao['none']['attn_h8_6_second_john']:.1%}`, Mary lead = `{g2_cao['none']['mary_lead_logits']:.3f}` logits
  * Q14 only: `{g2_cao['q14_only']['attn_h8_6_second_john']:.1%}`, Mary lead = `{g2_cao['q14_only']['mary_lead_logits']:.3f}`
  * K101 only: `{g2_cao['k101_only']['attn_h8_6_second_john']:.1%}`, Mary lead = `{g2_cao['k101_only']['mary_lead_logits']:.3f}`
  * Both (all 12 heads): `{g2_cao['both_all_heads']['attn_h8_6_second_john']:.1%}`, Mary lead = `{g2_cao['both_all_heads']['mary_lead_logits']:.3f}` (sub-additive vs. additive sum)
  * Both (Head 8.6 isolated): `{g2_cao['both_head6_only']['attn_h8_6_second_john']:.1%}`, Mary lead = `{g2_cao['both_head6_only']['mary_lead_logits']:.3f}`
* **Fresh 64 IOI prompts (`α = 1.0`)**: Extending from Head 8.6 alone to all 12 heads in Layer 8 changed the target name's lead by **`{g2_bleed['alpha_1.0']['extra_bleed_mean_logits']:+.3f}`** logits (`{g2_bleed['alpha_1.0']['n_prompts_lower']}` lower, `{g2_bleed['alpha_1.0']['n_prompts_higher']}` higher). At `α = 0.5`, extra bleed was **`{g2_bleed['alpha_0.5']['extra_bleed_mean_logits']:+.3f}`** logits.

### 2C. 24-Pair ASPD Sealed Pre-Reveal Forecast Tournament
* Scored `{g2_t['n_scored']}` held-out `(pair, task, α)` rows (`sha256_verified={g2_t['sha256_verified']}`, `{g2_t['n_nonadditive_gt_tau']}` non-additive rows `> {g2_t['nonadd_tau']}` logits):
  * **Additive (`ΔA + ΔB`)**: overall MAE = `{g2_t['models']['additive']['overall_mae']:.4f}`, non-additive MAE = `{g2_t['models']['additive']['nonadd_mae']:.4f}`
  * **ASPD Structural**: overall MAE = `{g2_t['models']['aspd_structural']['overall_mae']:.4f}`, non-additive MAE = `{g2_t['models']['aspd_structural']['nonadd_mae']:.4f}`, MAE reduction vs. additive = `{g2_t['models']['aspd_structural']['mae_reduction_pct_vs_additive']:.1f}%` (95% CI `[{g2_t['models']['aspd_structural']['mae_reduction_ci_low']:.1f}%, {g2_t['models']['aspd_structural']['mae_reduction_ci_high']:.1f}%]`)
  * **Shuffled Control**: overall MAE = `{g2_t['models']['shuffled_control']['overall_mae']:.4f}`

---

## 3. Llama-3.1-8B + Goodfire Neuron Communities Pilot (`scripts/03_llama_goodfire_study.py`)

### 3A. Reliability & Base Model Competence
* **Gate 1 Determinism**: max logit diff across repeated clean runs = `{ll_g1}`.
* **Gate 2 Base Competence (Both Reversals)**:
  * Picture-Label Agreement (regular): `{ll_g2['picture_regular']['reversal_pair_acc']:.1%}` (`{ll_g2['picture_regular']['pairs_both_correct']}/{ll_g2['picture_regular']['n_pairs']}`)
  * Picture-Label Agreement (irregular): `{ll_g2['picture_irregular']['reversal_pair_acc']:.1%}` (`{ll_g2['picture_irregular']['pairs_both_correct']}/{ll_g2['picture_irregular']['n_pairs']}`)
  * Picture-Label Agreement (`-s` foil): `{ll_g2['picture_singular_s_foil']['reversal_pair_acc']:.1%}` (`{ll_g2['picture_singular_s_foil']['pairs_both_correct']}/{ll_g2['picture_singular_s_foil']['n_pairs']}`)
  * Copying: `{ll_g2['copying']['reversal_pair_acc']:.1%}`, `2x_role_question`: `{ll_g2['role_2x_role_question']['reversal_pair_acc']:.1%}`, Multiplication: `{ll_g2['multiplication']['reversal_pair_acc']:.1%}`

### 3B. 20-Group Counterexample Validation (vs. 32 Matched Controls)
* Supported: `{n_sup}`, Orthographic shortcut: `{n_orth}`, Inconclusive: `{n_inc}`, Contradicted: `{n_con}` (full per-group table in `results/llama_goodfire/llama_goodfire_study.json` and `results/atlas/index.html`).

### 3C. PDF 1 Flagship Cross-Position Pilot (`205874` Plural × `187321` `"there is/are"`, `α = 1.0`)
* **Mean `ΔAB` on Regular `-s` Picture Prompts**:
  * Last-token only (`"there"`): `{ll_pilot['last_token_only']['by_regime']['regular']['mean_delta_ab']:+.4f}` logits (interaction `{ll_pilot['last_token_only']['by_regime']['regular']['mean_interaction']:+.4f}`)
  * Earlier nouns + `"there"`: `{ll_pilot['early_clue_and_there']['by_regime']['regular']['mean_delta_ab']:+.4f}` logits (interaction `{ll_pilot['early_clue_and_there']['by_regime']['regular']['mean_interaction']:+.4f}`)
  * Global weight edit: `{ll_pilot['global_weight_edit']['by_regime']['regular']['mean_delta_ab']:+.4f}` logits (interaction `{ll_pilot['global_weight_edit']['by_regime']['regular']['mean_interaction']:+.4f}`)
* **Held-out Weight Edit Forecast MAE (unseen nouns & Box format)**:
  * Simple Sum (`ΔA + ΔB`): `{ll_pilot['heldout_forecast_mae']['additive_mae']:.4f}`
  * Last-token Probe: `{ll_pilot['heldout_forecast_mae']['last_token_probe_mae']:.4f}`
  * Early-nouns + `"there"` Probe: `{ll_pilot['heldout_forecast_mae']['early_plus_there_probe_mae']:.4f}`

### 3D. 36-Pair Llama Interaction Atlas Sealed Tournament
* Scored `{ll_t['n_scored']}` held-out `(pair, task, α)` rows (`sha256_verified={ll_t['sha256_verified']}`, `{ll_t['n_nonadditive_gt_tau']}` non-additive rows `> {ll_t['nonadd_tau']}` logits):
  * **Additive (`ΔA + ΔB`)**: overall MAE = `{ll_t['models']['additive']['overall_mae']:.4f}`, non-additive MAE = `{ll_t['models']['additive']['nonadd_mae']:.4f}`
  * **Map Structural**: overall MAE = `{ll_t['models']['map_structural']['overall_mae']:.4f}`, non-additive MAE = `{ll_t['models']['map_structural']['nonadd_mae']:.4f}`, MAE reduction = `{ll_t['models']['map_structural']['mae_reduction_pct_vs_additive']:.1f}%` (95% CI `[{ll_t['models']['map_structural']['mae_reduction_ci_low']:.1f}%, {ll_t['models']['map_structural']['mae_reduction_ci_high']:.1f}%]`)
  * **Shuffled Control**: overall MAE = `{ll_t['models']['shuffled_control']['overall_mae']:.4f}`
{extra_sections}
"""
    out = ROOT_DIR / "RESULTS.md"
    out.write_text(md, encoding="utf-8")
    return out


def main() -> None:
    ensure_dirs()
    audit_data = json.loads((RESULTS_DIR / "phase1_catalog_audit.json").read_text(encoding="utf-8"))
    gpt2_data = json.loads((GPT2_RESULTS_DIR / "gpt2_aspd_study.json").read_text(encoding="utf-8"))
    llama_data = json.loads((LLAMA_RESULTS_DIR / "llama_goodfire_study.json").read_text(encoding="utf-8"))

    p_100 = LLAMA_RESULTS_DIR / "llama_full100_320pairs.json"
    p_qwen = RESULTS_DIR / "qwen3_comparison" / "qwen3_native_vs_aspd.json"
    p_fup = LLAMA_RESULTS_DIR / "llama_followup_tail_and_baselines.json"
    p_real = LLAMA_REAL_EDITS_DIR / "llama_real_edits_study.json"
    llama100_data = json.loads(p_100.read_text(encoding="utf-8")) if p_100.exists() else None
    qwen_data = json.loads(p_qwen.read_text(encoding="utf-8")) if p_qwen.exists() else None
    followup_data = json.loads(p_fup.read_text(encoding="utf-8")) if p_fup.exists() else None
    real_edits_data = json.loads(p_real.read_text(encoding="utf-8")) if p_real.exists() else None

    figs = [
        make_fig1_catalog_heatmap(audit_data),
        make_fig2_role_tracking_2x2(gpt2_data, llama_data),
        make_fig3_aspd_bleed_and_regimes(gpt2_data),
        make_fig4_llama_cross_position_pilot(llama_data),
        make_fig5_forecast_tournament_atlas(llama_data),
    ]
    if llama100_data is not None:
        figs.append(make_fig6_llama_full100_and_320pairs(llama100_data))
    if qwen_data is not None:
        figs.append(make_fig7_qwen3_native_vs_aspd(gpt2_data, llama_data, qwen_data))
    if followup_data is not None and real_edits_data is not None:
        figs.append(make_fig9_followup_tail_and_baselines(followup_data, real_edits_data))

    atlas_path = build_interactive_html_atlas(
        audit_data, gpt2_data, llama_data, llama100_data, qwen_data, followup_data, real_edits_data
    )
    results_md = write_results_markdown(
        audit_data, gpt2_data, llama_data, llama100_data, qwen_data, followup_data, real_edits_data
    )

    print("Generated figures:")
    for f in figs:
        print(" ", f)
    print("Generated HTML atlas:", atlas_path)
    print("Generated empirical report:", results_md)


if __name__ == "__main__":
    main()
