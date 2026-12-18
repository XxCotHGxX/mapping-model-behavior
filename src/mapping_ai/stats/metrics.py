"""Evaluation metrics, paired reversals, group-bootstrap CIs, and BH-FDR correction."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor


@dataclass
class PromptEvalRecord:
    """Single prompt's next-token outcome under one model condition."""

    prompt_id: str
    task: str
    split: str
    family_id: str
    pair_id: str
    subgroup: str
    margin: float              # logit(target) - logit(alternative)
    two_choice_correct: bool   # margin > 0
    full_top1_correct: bool    # argmax(logits) == target_id
    top1_token: str
    target_token: str
    alt_token: str
    target_prob: float
    kl_from_clean: float = 0.0


def compute_kl_divergence(clean_logits: Tensor, edit_logits: Tensor) -> Tensor:
    """Compute KL(p_clean || p_edit) in float32 for batched [B, V] logit tensors."""
    c_f = clean_logits.float()
    e_f = edit_logits.float()
    log_p_clean = F.log_softmax(c_f, dim=-1)
    log_p_edit = F.log_softmax(e_f, dim=-1)
    p_clean = torch.exp(log_p_clean)
    return torch.sum(p_clean * (log_p_clean - log_p_edit), dim=-1)


def group_bootstrap_ci(
    values_by_family: dict[str, Sequence[float]],
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 20261216,
) -> dict[str, float]:
    """Cluster/group-bootstrap over prompt families so shared templates never inflate precision."""
    families = [k for k, vals in values_by_family.items() if len(vals) > 0]
    if not families:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n_families": 0}

    fam_means = np.array([float(np.mean(values_by_family[f])) for f in families], dtype=np.float64)
    fam_counts = np.array([len(values_by_family[f]) for f in families], dtype=np.float64)
    total_mean = float(np.sum(fam_means * fam_counts) / np.sum(fam_counts))

    if len(families) == 1:
        return {
            "mean": total_mean,
            "ci_low": total_mean,
            "ci_high": total_mean,
            "n_families": 1,
        }

    rng = np.random.default_rng(seed)
    n_fam = len(families)
    idx_mat = rng.integers(0, n_fam, size=(n_boot, n_fam))
    boot_weights = fam_counts[idx_mat]
    boot_means = np.sum(fam_means[idx_mat] * boot_weights, axis=1) / np.sum(boot_weights, axis=1)

    alpha = (1.0 - ci) / 2.0
    lo = float(np.quantile(boot_means, alpha))
    hi = float(np.quantile(boot_means, 1.0 - alpha))
    return {
        "mean": total_mean,
        "ci_low": lo,
        "ci_high": hi,
        "n_families": n_fam,
    }


def benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """Compute Benjamini-Hochberg FDR-adjusted q-values preserving input order."""
    n = len(p_values)
    if n == 0:
        return []
    arr = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(arr)
    ranked = arr[order]
    q_ranked = np.empty(n, dtype=np.float64)
    prev = 1.0
    for rank_rev in range(n - 1, -1, -1):
        rank = rank_rev + 1
        val = min(prev, ranked[rank_rev] * n / rank)
        q_ranked[rank_rev] = val
        prev = val
    q_out = np.empty(n, dtype=np.float64)
    q_out[order] = np.clip(q_ranked, 0.0, 1.0)
    return q_out.tolist()


def summarize_task_records(
    records: Iterable[PromptEvalRecord],
    n_boot: int = 2000,
    seed: int = 20261216,
) -> dict[str, object]:
    """Summarize 2-choice accuracy, full top-1, paired reversals, margin, and group-bootstrap CIs."""
    rec_list = list(records)
    if not rec_list:
        return {"n_prompts": 0}

    by_family_2c: dict[str, list[float]] = defaultdict(list)
    by_family_margin: dict[str, list[float]] = defaultdict(list)
    by_pair: dict[str, list[PromptEvalRecord]] = defaultdict(list)
    by_subgroup: dict[str, list[float]] = defaultdict(list)

    for r in rec_list:
        by_family_2c[r.family_id].append(float(r.two_choice_correct))
        by_family_margin[r.family_id].append(r.margin)
        by_pair[r.pair_id].append(r)
        by_subgroup[r.subgroup].append(float(r.two_choice_correct))

    pair_reversals = [
        float(all(x.two_choice_correct for x in grp))
        for grp in by_pair.values()
        if len(grp) >= 2
    ]
    n_pairs = len(pair_reversals)
    n_both_right = sum(1 for x in pair_reversals if x == 1.0)
    n_one_right = sum(
        1
        for grp in by_pair.values()
        if len(grp) >= 2 and 0 < sum(1 for x in grp if x.two_choice_correct) < len(grp)
    )
    n_both_wrong = sum(
        1
        for grp in by_pair.values()
        if len(grp) >= 2 and sum(1 for x in grp if x.two_choice_correct) == 0
    )

    two_choice_ci = group_bootstrap_ci(by_family_2c, n_boot=n_boot, seed=seed)
    margin_ci = group_bootstrap_ci(by_family_margin, n_boot=n_boot, seed=seed)

    subgroup_acc = {sg: float(np.mean(vals)) for sg, vals in sorted(by_subgroup.items())}

    return {
        "n_prompts": len(rec_list),
        "n_pairs": n_pairs,
        "two_choice_acc": float(np.mean([r.two_choice_correct for r in rec_list])),
        "two_choice_ci_low": two_choice_ci["ci_low"],
        "two_choice_ci_high": two_choice_ci["ci_high"],
        "full_top1_acc": float(np.mean([r.full_top1_correct for r in rec_list])),
        "reversal_pair_acc": float(np.mean(pair_reversals)) if pair_reversals else float("nan"),
        "pairs_both_correct": n_both_right,
        "pairs_one_correct": n_one_right,
        "pairs_both_wrong": n_both_wrong,
        "mean_margin": float(np.mean([r.margin for r in rec_list])),
        "margin_ci_low": margin_ci["ci_low"],
        "margin_ci_high": margin_ci["ci_high"],
        "mean_target_prob": float(np.mean([r.target_prob for r in rec_list])),
        "mean_kl": float(np.mean([r.kl_from_clean for r in rec_list])),
        "subgroup_two_choice_acc": subgroup_acc,
    }


def check_qualification_gate(
    summary: dict[str, object],
    min_two_choice: float = 0.65,
    min_ci_low: float = 0.50,
    min_reversal: float = 0.50,
    min_subgroup: float = 0.55,
) -> dict[str, object]:
    """Evaluate PDF 2 pre-registered task competence gate."""
    acc = float(summary["two_choice_acc"])  # type: ignore[arg-type]
    ci_lo = float(summary["two_choice_ci_low"])  # type: ignore[arg-type]
    rev = float(summary["reversal_pair_acc"])  # type: ignore[arg-type]
    sg_accs = dict(summary["subgroup_two_choice_acc"])  # type: ignore[arg-type]
    min_sg = min(sg_accs.values()) if sg_accs else 0.0

    passed = (
        acc >= min_two_choice
        and ci_lo > min_ci_low
        and rev >= min_reversal
        and min_sg >= min_subgroup
    )
    return {
        "passed": passed,
        "two_choice_ok": acc >= min_two_choice,
        "ci_low_ok": ci_lo > min_ci_low,
        "reversal_ok": rev >= min_reversal,
        "subgroup_ok": min_sg >= min_subgroup,
        "min_subgroup_acc": min_sg,
    }
