"""Token-verified behavioral prompt suites and exact early-cue position mapping."""

from mapping_ai.tasks.prompts import (
    PromptItem,
    build_an_agreement_prompts,
    build_arithmetic_prompts,
    build_copying_prompts,
    build_ioi_and_role_2x2_prompts,
    build_picture_agreement_prompts,
    build_verb_agreement_prompts,
    find_token_indices_for_char_span,
)

__all__ = [
    "PromptItem",
    "build_an_agreement_prompts",
    "build_arithmetic_prompts",
    "build_copying_prompts",
    "build_ioi_and_role_2x2_prompts",
    "build_picture_agreement_prompts",
    "build_verb_agreement_prompts",
    "find_token_indices_for_char_span",
]
