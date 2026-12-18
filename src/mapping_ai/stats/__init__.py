"""Evaluation metrics, group-bootstrap CIs, BH-FDR, and qualification gates."""

from mapping_ai.stats.metrics import (
    PromptEvalRecord,
    benjamini_hochberg,
    check_qualification_gate,
    compute_kl_divergence,
    group_bootstrap_ci,
    summarize_task_records,
)

__all__ = [
    "PromptEvalRecord",
    "benjamini_hochberg",
    "check_qualification_gate",
    "compute_kl_divergence",
    "group_bootstrap_ci",
    "summarize_task_records",
]
