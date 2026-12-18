"""Step 4 script: Complete GPT-2 Small + ASPD empirical study.

Covers:
1. Model Qualification across Copying, Verb Agreement, Addition, and 2x2 Role-Tracking de-confounding.
2. Exact Cao et al. Fig 2 reproduction + 32 matched-norm random component pair control.
3. Cross-head collateral bleed (Head 8.6 only vs All 12 heads in Layer 8) across 64 fresh prompts & 4 tasks.
4. 24-pair stratified ASPD multi-edit study with SHA-256 sealed pre-reveal forecasting.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import json
from typing import Any

import numpy as np
import torch

from mapping_ai.forecasting.tournament import (
    RidgeInteractionModel,
    freeze_forecasts,
    score_forecasts,
)
from mapping_ai.interventions.gpt2_aspd import (
    ASPDComponentSpec,
    apply_aspd_weight_edit,
    compute_structural_coupling,
    load_gpt2_and_aspd,
)
from mapping_ai.paths import FORECASTS_DIR, GPT2_RESULTS_DIR, ensure_dirs
from mapping_ai.stats.metrics import (
    PromptEvalRecord,
    check_qualification_gate,
    compute_kl_divergence,
    group_bootstrap_ci,
    summarize_task_records,
)
from mapping_ai.tasks.prompts import (
    PromptItem,
    build_arithmetic_prompts,
    build_copying_prompts,
    build_ioi_and_role_2x2_prompts,
    build_verb_agreement_prompts,
)


@torch.no_grad()
def evaluate_prompts_gpt2(
    model,
    tokenizer,
    prompts: list[PromptItem],
    clean_logits_by_id: dict[str, torch.Tensor] | None = None,
    batch_size: int = 32,
) -> tuple[list[PromptEvalRecord], dict[str, torch.Tensor]]:
    """Evaluate PromptItem list with zero-pad length bucketing on GPT-2."""
    device = next(model.parameters()).device
    by_len: dict[int, list[PromptItem]] = defaultdict(list)
    for p in prompts:
        by_len[len(p.input_ids)].append(p)

    logits_cache: dict[str, torch.Tensor] = {}
    records: list[PromptEvalRecord] = []

    for seq_len in sorted(by_len.keys()):
        bucket = by_len[seq_len]
        for start in range(0, len(bucket), batch_size):
            chunk = bucket[start : start + batch_size]
            ids_t = torch.tensor([p.input_ids for p in chunk], dtype=torch.long, device=device)
            out = model(input_ids=ids_t, use_cache=False)
            last_logits = out.logits[:, -1, :].float()
            probs = torch.softmax(last_logits, dim=-1)
            top1_ids = torch.argmax(last_logits, dim=-1)

            for row_i, p in enumerate(chunk):
                row_logits = last_logits[row_i]
                logits_cache[p.prompt_id] = row_logits.detach().cpu()
                margin = float((row_logits[p.target_id] - row_logits[p.alt_id]).item())
                top1_id = int(top1_ids[row_i].item())
                kl = 0.0
                if clean_logits_by_id is not None and p.prompt_id in clean_logits_by_id:
                    c_log = clean_logits_by_id[p.prompt_id].to(device).unsqueeze(0)
                    kl = float(compute_kl_divergence(c_log, row_logits.unsqueeze(0)).item())

                records.append(
                    PromptEvalRecord(
                        prompt_id=p.prompt_id,
                        task=p.task,
                        split=p.split,
                        family_id=p.family_id,
                        pair_id=p.pair_id,
                        subgroup=p.subgroup,
                        margin=margin,
                        two_choice_correct=(margin > 0.0),
                        full_top1_correct=(top1_id == p.target_id),
                        top1_token=tokenizer.decode([top1_id]),
                        target_token=p.target_text,
                        alt_token=p.alt_text,
                        target_prob=float(probs[row_i, p.target_id].item()),
                        kl_from_clean=kl,
                    )
                )

    return records, logits_cache


def run_2x2_role_study(model, tok, comps) -> dict[str, Any]:
    """Experiment 2A: Qualification + 2x2 Role-Tracking de-confounding + past-tense diagnostic."""
    copying = build_copying_prompts(tok, max_pairs=24)
    verb_agr = build_verb_agreement_prompts(tok)
    arith = build_arithmetic_prompts(tok)
    role_bundle = build_ioi_and_role_2x2_prompts(tok, max_pairs=24)

    task_map: dict[str, list[PromptItem]] = {
        "copying": copying,
        "verb_agreement": verb_agr,
        "addition": arith["addition"],
        "multiplication": arith["multiplication"],
        **{f"role_{k}": v for k, v in role_bundle["cells"].items()},
    }

    clean_summaries: dict[str, Any] = {}
    clean_records_by_task: dict[str, list[PromptEvalRecord]] = {}
    clean_logits_all: dict[str, torch.Tensor] = {}

    for tname, plist in task_map.items():
        recs, lcache = evaluate_prompts_gpt2(model, tok, plist)
        clean_records_by_task[tname] = recs
        clean_logits_all.update(lcache)
        summ = summarize_task_records(recs)
        gate = check_qualification_gate(summ) if summ.get("n_pairs", 0) > 0 else {"passed": False}

        # Analyze recency bias (% times last-mentioned name wins) on role cells
        recency_wins = []
        if tname.startswith("role_"):
            for p_item, rec in zip(plist, recs):
                if "target_is_last_name" in p_item.metadata:
                    tgt_is_last = bool(p_item.metadata["target_is_last_name"])
                    chose_last = (rec.two_choice_correct and tgt_is_last) or (
                        not rec.two_choice_correct and not tgt_is_last
                    )
                    recency_wins.append(float(chose_last))

        # Top-1 error diagnostic on verb_agreement (past tense "was"/"were")
        past_tense_misses = 0
        non_top1_count = 0
        if tname == "verb_agreement":
            for rec in recs:
                if not rec.full_top1_correct:
                    non_top1_count += 1
                    if rec.top1_token.strip() in ("was", "were"):
                        past_tense_misses += 1

        clean_summaries[tname] = {
            **summ,
            "gate": gate,
            "recency_win_rate": float(np.mean(recency_wins)) if recency_wins else None,
            "non_top1_count": non_top1_count,
            "past_tense_right_number_misses": past_tense_misses,
        }

    return {
        "task_map": task_map,
        "clean_summaries": clean_summaries,
        "clean_records": clean_records_by_task,
        "clean_logits": clean_logits_all,
    }


def run_cao_and_bleed_study(model, tok, comps, qual_data: dict[str, Any]) -> dict[str, Any]:
    """Experiment 2B: Cao Fig 2 exact reproduction + 32 random norms + Head 8.6 vs All-12-heads bleed."""
    device = next(model.parameters()).device
    prompt = "When Mary and John went to the store, John gave a drink to"
    enc = tok(prompt, return_tensors="pt").to(device)
    input_ids = enc["input_ids"]
    pieces = [tok.decode([t]) for t in input_ids[0].tolist()]
    second_john_pos = [i for i, p in enumerate(pieces) if p == " John"][1]
    mary_id = tok.encode(" Mary", add_special_tokens=False)[0]
    john_id = tok.encode(" John", add_special_tokens=False)[0]

    q14 = ASPDComponentSpec("transformer.h.8.attn.c_attn.q_proj", 14)
    k101 = ASPDComponentSpec("transformer.h.8.attn.c_attn.k_proj", 101)
    q14_h6 = ASPDComponentSpec("transformer.h.8.attn.c_attn.q_proj", 14, head_only=6)
    k101_h6 = ASPDComponentSpec("transformer.h.8.attn.c_attn.k_proj", 101, head_only=6)

    def probe_orig(specs: list[ASPDComponentSpec], alpha: float = 1.0) -> dict[str, Any]:
        with apply_aspd_weight_edit(model, comps, specs, alpha=alpha):
            with torch.no_grad():
                out = model(input_ids=input_ids, output_attentions=True, use_cache=False)
        logits = out.logits[0, -1, :]
        probs = torch.softmax(logits.float(), dim=-1)
        attn_l8 = out.attentions[8][0, :, -1, second_john_pos].detach().cpu().tolist()
        return {
            "attn_h8_6_second_john": float(attn_l8[6]),
            "attn_l8_all_heads_second_john": attn_l8,
            "mary_lead_logits": float((logits[mary_id] - logits[john_id]).item()),
            "mary_prob": float(probs[mary_id].item()),
        }

    orig_table = {
        "none": probe_orig([]),
        "q14_only": probe_orig([q14]),
        "k101_only": probe_orig([k101]),
        "both_all_heads": probe_orig([q14, k101]),
        "both_head6_only": probe_orig([q14_h6, k101_h6]),
    }

    # 32 magnitude-matched random (Q, K) pairs in Layer 8
    q_key = [k for k in comps if "h.8" in k.replace("-", ".") and "q_proj" in k][0]
    k_key = [k for k in comps if "h.8" in k.replace("-", ".") and "k_proj" in k][0]
    q_norms = torch.linalg.vector_norm(comps[q_key]["V"], dim=0) * torch.linalg.vector_norm(comps[q_key]["U"], dim=1)
    k_norms = torch.linalg.vector_norm(comps[k_key]["V"], dim=0) * torch.linalg.vector_norm(comps[k_key]["U"], dim=1)
    q_target_norm = float(q_norms[14].item())
    k_target_norm = float(k_norms[101].item())

    q_cands = torch.argsort(torch.abs(q_norms - q_target_norm))[:64].tolist()
    k_cands = torch.argsort(torch.abs(k_norms - k_target_norm))[:64].tolist()
    q_cands = [c for c in q_cands if c != 14][:32]
    k_cands = [c for c in k_cands if c != 101][:32]
    random_attn_drops = []
    for cq, ck in zip(q_cands, k_cands):
        res = probe_orig([ASPDComponentSpec(q_key, cq), ASPDComponentSpec(k_key, ck)])
        random_attn_drops.append(orig_table["none"]["attn_h8_6_second_john"] - res["attn_h8_6_second_john"])

    # Cross-head bleed on 64+ fresh IOI prompts (1x_completion challenge split) & collateral tasks
    fresh_ioi = [p for p in qual_data["task_map"]["role_1x_completion"] if p.split == "challenge"][:64]
    copying = qual_data["task_map"]["copying"]
    verb_agr = qual_data["task_map"]["verb_agreement"]
    role_2x = qual_data["task_map"]["role_2x_role_question"]

    bleed_results: dict[str, Any] = {}
    for alpha in (0.5, 1.0):
        with apply_aspd_weight_edit(model, comps, [q14_h6, k101_h6], alpha=alpha):
            rec_h6, _ = evaluate_prompts_gpt2(model, tok, fresh_ioi, qual_data["clean_logits"])
        with apply_aspd_weight_edit(model, comps, [q14, k101], alpha=alpha):
            rec_all, _ = evaluate_prompts_gpt2(model, tok, fresh_ioi, qual_data["clean_logits"])
            rec_copy, _ = evaluate_prompts_gpt2(model, tok, copying, qual_data["clean_logits"])
            rec_verb, _ = evaluate_prompts_gpt2(model, tok, verb_agr, qual_data["clean_logits"])
            rec_r2x, _ = evaluate_prompts_gpt2(model, tok, role_2x, qual_data["clean_logits"])

        extra_bleed = [a.margin - h.margin for a, h in zip(rec_all, rec_h6)]
        bleed_by_fam: dict[str, list[float]] = defaultdict(list)
        for p_item, d in zip(fresh_ioi, extra_bleed):
            bleed_by_fam[p_item.family_id].append(d)

        # Also compare single edits on copying / verb / role_2x for additive check
        with apply_aspd_weight_edit(model, comps, [q14], alpha=alpha):
            rec_q_ioi, _ = evaluate_prompts_gpt2(model, tok, fresh_ioi)
            rec_q_copy, _ = evaluate_prompts_gpt2(model, tok, copying)
            rec_q_verb, _ = evaluate_prompts_gpt2(model, tok, verb_agr)
        with apply_aspd_weight_edit(model, comps, [k101], alpha=alpha):
            rec_k_ioi, _ = evaluate_prompts_gpt2(model, tok, fresh_ioi)
            rec_k_copy, _ = evaluate_prompts_gpt2(model, tok, copying)
            rec_k_verb, _ = evaluate_prompts_gpt2(model, tok, verb_agr)

        def mean_delta(edit_recs, clean_recs):
            return float(np.mean([e.margin - c.margin for e, c in zip(edit_recs, clean_recs)]))

        clean_ioi = [r for r in qual_data["clean_records"]["role_1x_completion"] if r.split == "challenge"][:64]
        clean_copy = qual_data["clean_records"]["copying"]
        clean_verb = qual_data["clean_records"]["verb_agreement"]
        clean_r2x = qual_data["clean_records"]["role_2x_role_question"]

        bleed_results[f"alpha_{alpha}"] = {
            "n_fresh_ioi": len(fresh_ioi),
            "clean_ioi_top1": sum(r.full_top1_correct for r in clean_ioi),
            "head6_only_top1": sum(r.full_top1_correct for r in rec_h6),
            "all12_heads_top1": sum(r.full_top1_correct for r in rec_all),
            "extra_bleed_mean_logits": float(np.mean(extra_bleed)),
            "extra_bleed_ci": group_bootstrap_ci(bleed_by_fam),
            "n_prompts_lower": sum(1 for x in extra_bleed if x < 0),
            "n_prompts_higher": sum(1 for x in extra_bleed if x > 0),
            "total_all12_ioi_delta": mean_delta(rec_all, clean_ioi),
            "additive_ioi_delta": mean_delta(rec_q_ioi, clean_ioi) + mean_delta(rec_k_ioi, clean_ioi),
            "copying_measured_delta": mean_delta(rec_copy, clean_copy),
            "copying_additive_delta": mean_delta(rec_q_copy, clean_copy) + mean_delta(rec_k_copy, clean_copy),
            "verb_measured_delta": mean_delta(rec_verb, clean_verb),
            "verb_additive_delta": mean_delta(rec_q_verb, clean_verb) + mean_delta(rec_k_verb, clean_verb),
            "role_2x_reversals_before": summarize_task_records(clean_r2x)["pairs_both_correct"],
            "role_2x_reversals_after": summarize_task_records(rec_r2x)["pairs_both_correct"],
        }

    return {
        "cao_fig2_reproduction": orig_table,
        "random_32_max_attn_drop": float(max(random_attn_drops)),
        "random_32_mean_attn_drop": float(np.mean(random_attn_drops)),
        "orig_pair_attn_drop": orig_table["none"]["attn_h8_6_second_john"] - orig_table["both_all_heads"]["attn_h8_6_second_john"],
        "cross_head_bleed": bleed_results,
    }


def build_24_aspd_pairs(comps: dict[str, dict[str, torch.Tensor]]) -> list[dict[str, Any]]:
    """Construct 24 stratified ASPD pairs across 4 structural motifs."""
    # Known IOI components from Cao et al. Appendix G + top-norm active Layer 3/5/7/8/9 components
    # Verify component indices are within C for each module.
    def make_spec(mod: str, idx: int) -> ASPDComponentSpec:
        return ASPDComponentSpec(mod, idx)

    def top_components(mod: str, k: int = 8, exclude: set[int] = frozenset()) -> list[int]:
        key = [mk for mk in comps if mk.replace("-", ".") == mod][0]
        norms = torch.linalg.vector_norm(comps[key]["V"], dim=0) * torch.linalg.vector_norm(comps[key]["U"], dim=1)
        order = torch.argsort(norms, descending=True).tolist()
        return [i for i in order if i not in exclude][:k]

    # Pick strong Q/K/V/O components in Layers 7, 8, 9
    l7_q = top_components("transformer.h.7.attn.c_attn.q_proj", 4)
    l7_k = top_components("transformer.h.7.attn.c_attn.k_proj", 4)
    l9_q = top_components("transformer.h.9.attn.c_attn.q_proj", 4)
    l9_k = top_components("transformer.h.9.attn.c_attn.k_proj", 4)
    l8_q_top = top_components("transformer.h.8.attn.c_attn.q_proj", 4, exclude={14})
    l8_k_top = top_components("transformer.h.8.attn.c_attn.k_proj", 4, exclude={101})
    l8_v_top = top_components("transformer.h.8.attn.c_attn.v_proj", 4, exclude={101, 2861})
    l9_v_top = top_components("transformer.h.9.attn.c_attn.v_proj", 4)
    l2_mlp = top_components("transformer.h.2.mlp.c_proj", 4)
    l11_mlp = top_components("transformer.h.11.mlp.c_proj", 4)

    pairs: list[dict[str, Any]] = [
        # 6 QK-coupled pairs (same layer Q x K)
        {"pair_id": "aspd_qk_01", "regime": "qk_coupled", "split": "train", "a": make_spec("transformer.h.8.attn.c_attn.q_proj", 14), "b": make_spec("transformer.h.8.attn.c_attn.k_proj", 101)},
        {"pair_id": "aspd_qk_02", "regime": "qk_coupled", "split": "train", "a": make_spec("transformer.h.7.attn.c_attn.q_proj", l7_q[0]), "b": make_spec("transformer.h.7.attn.c_attn.k_proj", l7_k[0])},
        {"pair_id": "aspd_qk_03", "regime": "qk_coupled", "split": "train", "a": make_spec("transformer.h.9.attn.c_attn.q_proj", l9_q[0]), "b": make_spec("transformer.h.9.attn.c_attn.k_proj", l9_k[0])},
        {"pair_id": "aspd_qk_04", "regime": "qk_coupled", "split": "test", "a": make_spec("transformer.h.8.attn.c_attn.q_proj", l8_q_top[0]), "b": make_spec("transformer.h.8.attn.c_attn.k_proj", 101)},
        {"pair_id": "aspd_qk_05", "regime": "qk_coupled", "split": "test", "a": make_spec("transformer.h.8.attn.c_attn.q_proj", 14), "b": make_spec("transformer.h.8.attn.c_attn.k_proj", l8_k_top[0])},
        {"pair_id": "aspd_qk_06", "regime": "qk_coupled", "split": "test", "a": make_spec("transformer.h.9.attn.c_attn.q_proj", l9_q[1]), "b": make_spec("transformer.h.9.attn.c_attn.k_proj", l9_k[1])},
        # 6 Same-module parallel pairs
        {"pair_id": "aspd_par_01", "regime": "same_module_parallel", "split": "train", "a": make_spec("transformer.h.8.attn.c_attn.v_proj", 101), "b": make_spec("transformer.h.8.attn.c_attn.v_proj", 2861)},
        {"pair_id": "aspd_par_02", "regime": "same_module_parallel", "split": "train", "a": make_spec("transformer.h.8.attn.c_attn.v_proj", l8_v_top[0]), "b": make_spec("transformer.h.8.attn.c_attn.v_proj", l8_v_top[1])},
        {"pair_id": "aspd_par_03", "regime": "same_module_parallel", "split": "train", "a": make_spec("transformer.h.9.attn.c_attn.v_proj", l9_v_top[0]), "b": make_spec("transformer.h.9.attn.c_attn.v_proj", l9_v_top[1])},
        {"pair_id": "aspd_par_04", "regime": "same_module_parallel", "split": "test", "a": make_spec("transformer.h.8.attn.c_attn.v_proj", 101), "b": make_spec("transformer.h.8.attn.c_attn.v_proj", l8_v_top[0])},
        {"pair_id": "aspd_par_05", "regime": "same_module_parallel", "split": "test", "a": make_spec("transformer.h.8.attn.c_attn.v_proj", 2861), "b": make_spec("transformer.h.8.attn.c_attn.v_proj", l8_v_top[1])},
        {"pair_id": "aspd_par_06", "regime": "same_module_parallel", "split": "test", "a": make_spec("transformer.h.8.attn.c_attn.q_proj", 14), "b": make_spec("transformer.h.8.attn.c_attn.q_proj", l8_q_top[0])},
        # 6 Upstream -> Downstream pairs (Cao et al. L3 O224 & L5 O228 -> L8 K101/V101/V2861/O223)
        {"pair_id": "aspd_up_01", "regime": "upstream_downstream", "split": "train", "a": make_spec("transformer.h.3.attn.c_proj", 224), "b": make_spec("transformer.h.8.attn.c_attn.v_proj", 101)},
        {"pair_id": "aspd_up_02", "regime": "upstream_downstream", "split": "train", "a": make_spec("transformer.h.5.attn.c_proj", 228), "b": make_spec("transformer.h.8.attn.c_attn.v_proj", 101)},
        {"pair_id": "aspd_up_03", "regime": "upstream_downstream", "split": "train", "a": make_spec("transformer.h.8.attn.c_attn.v_proj", 101), "b": make_spec("transformer.h.8.attn.c_proj", 223)},
        {"pair_id": "aspd_up_04", "regime": "upstream_downstream", "split": "test", "a": make_spec("transformer.h.3.attn.c_proj", 224), "b": make_spec("transformer.h.8.attn.c_attn.v_proj", 2861)},
        {"pair_id": "aspd_up_05", "regime": "upstream_downstream", "split": "test", "a": make_spec("transformer.h.5.attn.c_proj", 228), "b": make_spec("transformer.h.8.attn.c_attn.k_proj", 101)},
        {"pair_id": "aspd_up_06", "regime": "upstream_downstream", "split": "test", "a": make_spec("transformer.h.3.attn.c_proj", 224), "b": make_spec("transformer.h.5.attn.c_proj", 228)},
        # 6 Random unrelated cross-layer pairs
        {"pair_id": "aspd_rand_01", "regime": "unrelated", "split": "train", "a": make_spec("transformer.h.2.mlp.c_proj", l2_mlp[0]), "b": make_spec("transformer.h.11.mlp.c_proj", l11_mlp[0])},
        {"pair_id": "aspd_rand_02", "regime": "unrelated", "split": "train", "a": make_spec("transformer.h.2.mlp.c_proj", l2_mlp[1]), "b": make_spec("transformer.h.9.attn.c_attn.v_proj", l9_v_top[2])},
        {"pair_id": "aspd_rand_03", "regime": "unrelated", "split": "train", "a": make_spec("transformer.h.7.attn.c_attn.q_proj", l7_q[2]), "b": make_spec("transformer.h.11.mlp.c_proj", l11_mlp[1])},
        {"pair_id": "aspd_rand_04", "regime": "unrelated", "split": "test", "a": make_spec("transformer.h.2.mlp.c_proj", l2_mlp[2]), "b": make_spec("transformer.h.11.mlp.c_proj", l11_mlp[2])},
        {"pair_id": "aspd_rand_05", "regime": "unrelated", "split": "test", "a": make_spec("transformer.h.7.attn.c_attn.k_proj", l7_k[2]), "b": make_spec("transformer.h.11.mlp.c_proj", l11_mlp[3])},
        {"pair_id": "aspd_rand_06", "regime": "unrelated", "split": "test", "a": make_spec("transformer.h.2.mlp.c_proj", l2_mlp[3]), "b": make_spec("transformer.h.9.attn.c_attn.k_proj", l9_k[2])},
    ]
    return pairs


def run_24pair_aspd_tournament(model, tok, comps, qual_data: dict[str, Any]) -> dict[str, Any]:
    """Experiment 2C: Cache single edits, seal Tier 0/1 forecasts, then reveal 24 joint edits."""
    pairs = build_24_aspd_pairs(comps)
    eval_tasks = {
        "ioi": [p for p in qual_data["task_map"]["role_1x_completion"] if p.split == "challenge"][:48],
        "copying": [p for p in qual_data["task_map"]["copying"] if p.split == "challenge"][:48],
        "verb_agreement": [p for p in qual_data["task_map"]["verb_agreement"] if p.split == "challenge"][:48],
    }
    clean_means: dict[str, float] = {}
    for tname, plist in eval_tasks.items():
        recs, _ = evaluate_prompts_gpt2(model, tok, plist)
        clean_means[tname] = float(np.mean([r.margin for r in recs]))

    # Cache unique single-component edits at alpha in (0.5, 1.0)
    unique_specs = sorted({p["a"] for p in pairs} | {p["b"] for p in pairs}, key=lambda s: s.label())
    single_deltas: dict[tuple[str, float, str], float] = {}
    for spec in unique_specs:
        for alpha in (0.5, 1.0):
            with apply_aspd_weight_edit(model, comps, [spec], alpha=alpha):
                for tname, plist in eval_tasks.items():
                    recs, _ = evaluate_prompts_gpt2(model, tok, plist)
                    single_deltas[(spec.label(), alpha, tname)] = float(np.mean([r.margin for r in recs])) - clean_means[tname]

    # Measure TRAIN pairs first so we can fit Tier 0 & Tier 1 structural interaction models
    # BEFORE sealing TEST pair forecasts!
    train_rows = []
    test_meta = []
    for p in pairs:
        coupling = compute_structural_coupling(comps, p["a"], p["b"])
        feat_vec = [
            coupling["same_layer"],
            abs(coupling["qk_bilinear_all_max"]),
            abs(coupling["write_read_uv"]) + abs(coupling["write_read_vu"]),
            abs(coupling["same_module_cos_u"]),
            abs(coupling["same_module_cos_v"]),
            float(p["regime"] == "qk_coupled"),
            float(p["regime"] == "upstream_downstream"),
        ]
        for alpha in (0.5, 1.0):
            if p["split"] == "train":
                with apply_aspd_weight_edit(model, comps, [p["a"], p["b"]], alpha=alpha):
                    for tname, plist in eval_tasks.items():
                        recs, _ = evaluate_prompts_gpt2(model, tok, plist)
                        dab = float(np.mean([r.margin for r in recs])) - clean_means[tname]
                        da = single_deltas[(p["a"].label(), alpha, tname)]
                        db = single_deltas[(p["b"].label(), alpha, tname)]
                        train_rows.append(
                            {
                                "pair_id": p["pair_id"],
                                "regime": p["regime"],
                                "task": tname,
                                "alpha": alpha,
                                "da": da,
                                "db": db,
                                "dab": dab,
                                "features": feat_vec + [alpha, da * db, abs(da) + abs(db)],
                            }
                        )
            else:
                for tname in eval_tasks:
                    da = single_deltas[(p["a"].label(), alpha, tname)]
                    db = single_deltas[(p["b"].label(), alpha, tname)]
                    test_meta.append(
                        {
                            "pair_id": p["pair_id"],
                            "regime": p["regime"],
                            "task": tname,
                            "alpha": alpha,
                            "a": p["a"],
                            "b": p["b"],
                            "da": da,
                            "db": db,
                            "features": feat_vec + [alpha, da * db, abs(da) + abs(db)],
                            "coupling": coupling,
                        }
                    )

    # Fit per-task Ridge interaction models on TRAIN pairs
    struct_models: dict[str, RidgeInteractionModel] = {}
    shuf_models: dict[str, RidgeInteractionModel] = {}
    rng = np.random.default_rng(20261216)

    for tname in eval_tasks:
        t_rows = [r for r in train_rows if r["task"] == tname]
        x_tr = np.array([r["features"] for r in t_rows], dtype=np.float64)
        da_tr = np.array([r["da"] for r in t_rows], dtype=np.float64)
        db_tr = np.array([r["db"] for r in t_rows], dtype=np.float64)
        dab_tr = np.array([r["dab"] for r in t_rows], dtype=np.float64)
        struct_models[tname] = RidgeInteractionModel.fit(x_tr, da_tr, db_tr, dab_tr, l2_reg=5.0)
        perm = rng.permutation(len(x_tr))
        shuf_models[tname] = RidgeInteractionModel.fit(x_tr[perm], da_tr, db_tr, dab_tr, l2_reg=5.0)

    # Build and SEAL pre-reveal forecasts for held-out TEST pairs
    forecast_records = []
    for item in test_meta:
        tname = item["task"]
        x_te = np.array([item["features"]], dtype=np.float64)
        da_te = np.array([item["da"]], dtype=np.float64)
        db_te = np.array([item["db"]], dtype=np.float64)

        p_struct, lo_s, hi_s = struct_models[tname].predict(x_te, da_te, db_te)
        p_shuf, lo_sh, hi_sh = shuf_models[tname].predict(x_te, da_te, db_te)
        add_val = float(item["da"] + item["db"])

        forecast_records.append(
            {
                "pair_id": item["pair_id"],
                "regime": item["regime"],
                "task": tname,
                "alpha": item["alpha"],
                "predictions": {
                    "zero_change": {"mean": 0.0, "ci_low": -0.05, "ci_high": 0.05},
                    "additive": {"mean": add_val, "ci_low": add_val - 0.10, "ci_high": add_val + 0.10},
                    "aspd_structural": {"mean": float(p_struct[0]), "ci_low": float(lo_s[0]), "ci_high": float(hi_s[0])},
                    "shuffled_control": {"mean": float(p_shuf[0]), "ci_low": float(lo_sh[0]), "ci_high": float(hi_sh[0])},
                },
            }
        )

    sealed_path = freeze_forecasts(
        "gpt2_aspd_24pair_test",
        forecast_records,
        FORECASTS_DIR,
        metadata={"n_train_rows": len(train_rows), "n_test_rows": len(test_meta)},
    )

    # NOW reveal test pairs' actual joint weight edits
    observed: dict[tuple[str, str, float], dict[str, float]] = {}
    all_pair_rows = [
        {
            "pair_id": r["pair_id"],
            "regime": r["regime"],
            "split": "train",
            "task": r["task"],
            "alpha": r["alpha"],
            "delta_a": r["da"],
            "delta_b": r["db"],
            "delta_ab": r["dab"],
            "nonadditivity": r["dab"] - (r["da"] + r["db"]),
        }
        for r in train_rows
    ]

    # Group test_meta by (pair_id, alpha) so we only run each joint weight edit once
    test_by_pa: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for item in test_meta:
        test_by_pa[(item["pair_id"], item["alpha"])].append(item)

    for (pid, alpha), items in test_by_pa.items():
        spec_a, spec_b = items[0]["a"], items[0]["b"]
        with apply_aspd_weight_edit(model, comps, [spec_a, spec_b], alpha=alpha):
            for item in items:
                tname = item["task"]
                recs, _ = evaluate_prompts_gpt2(model, tok, eval_tasks[tname])
                dab = float(np.mean([r.margin for r in recs])) - clean_means[tname]
                da, db = item["da"], item["db"]
                observed[(pid, tname, alpha)] = {"delta_a": da, "delta_b": db, "delta_ab": dab}
                all_pair_rows.append(
                    {
                        "pair_id": pid,
                        "regime": item["regime"],
                        "split": "test",
                        "task": tname,
                        "alpha": alpha,
                        "delta_a": da,
                        "delta_b": db,
                        "delta_ab": dab,
                        "nonadditivity": dab - (da + db),
                    }
                )

    tournament_scores = score_forecasts(
        sealed_path,
        observed,
        ["zero_change", "additive", "aspd_structural", "shuffled_control"],
        nonadd_tau=0.05,
    )

    return {
        "n_pairs": len(pairs),
        "sealed_forecast_path": str(sealed_path),
        "tournament_scores": tournament_scores,
        "pair_rows": all_pair_rows,
    }


def main() -> None:
    ensure_dirs()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading GPT-2 Small + ASPD checkpoint on {device}...")
    model, tok, comps = load_gpt2_and_aspd(device=device)

    print("Running Exp 2A: Qualification & 2x2 Role-Tracking De-confounding...")
    qual_data = run_2x2_role_study(model, tok, comps)
    for tname, s in qual_data["clean_summaries"].items():
        print(
            f"  {tname:22s}: 2c={s['two_choice_acc']:.1%} top1={s['full_top1_acc']:.1%} "
            f"rev={s['reversal_pair_acc']:.1%} ({s['pairs_both_correct']}/{s['n_pairs']}) "
            f"recency={s['recency_win_rate']}"
        )

    print("\nRunning Exp 2B: Cao Fig 2 Reproduction & Cross-Head Bleed...")
    bleed_data = run_cao_and_bleed_study(model, tok, comps, qual_data)
    print("  Cao Fig 2 table:", bleed_data["cao_fig2_reproduction"])
    print("  Bleed alpha=1.0:", bleed_data["cross_head_bleed"]["alpha_1.0"])

    print("\nRunning Exp 2C: 24-Pair Stratified ASPD Study & Sealed Forecasts...")
    tourn_data = run_24pair_aspd_tournament(model, tok, comps, qual_data)
    print("  Tournament scores:", json.dumps(tourn_data["tournament_scores"]["models"], indent=2))

    # Strip non-serializable tensors before saving
    summary_payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": "openai-community/gpt2",
        "aspd_checkpoint": "tueminh/wfd-runs:aspd/gpt2_all_aspd/model_250000.pth",
        "exp_2a_qualification_and_2x2": qual_data["clean_summaries"],
        "exp_2b_cao_and_bleed": bleed_data,
        "exp_2c_24pair_tournament": tourn_data,
    }
    out_path = GPT2_RESULTS_DIR / "gpt2_aspd_study.json"
    out_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"\nSaved GPT-2 ASPD results -> {out_path}")

    del model, comps
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
