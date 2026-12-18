"""Step 5 script: Complete Llama-3.1-8B + Goodfire Neuron Communities empirical study.

Covers:
- Gate 1: Reliability, exact weight restoration, and hook/weight equivalence on Llama-3.1-8B BF16.
- Gate 2: Base Llama-3.1-8B competence across Copying, 2x2 Role Tracking, Picture Agreement, An Agreement, Arithmetic.
- Exp 3A: 20-community counterexample-aware validation (regular vs irregular vs -s foils) + 32 matched controls + BH-FDR.
- Exp 3B: Flagship PDF 1 Cross-Position Pilot (205874 x 187321 & 228121 x 225483) comparing Last-token vs Early-noun+There vs Global weight edits.
- Exp 3C: 36-pair stratified interaction atlas & 5-task collateral side-effect sealed forecasting tournament.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import json
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from mapping_ai.catalog.goodfire import (
    ANCHOR_COMMUNITY_IDS,
    extract_neuron_sets,
    fetch_community_detail,
    fetch_goodfire_index,
    select_phase1_panel,
    span_filtered_neurons,
)
from mapping_ai.forecasting.tournament import (
    RidgeInteractionModel,
    freeze_forecasts,
    score_forecasts,
)
from mapping_ai.interventions.llama_mlp import (
    HUBS,
    apply_mlp_activation_ablation,
    apply_mlp_sufficiency_ablation,
    apply_mlp_weight_edit,
    collect_layer_mlp_stats,
    sample_matched_controls,
)
from mapping_ai.paths import FORECASTS_DIR, GOODFIRE_CACHE_DIR, LLAMA_RESULTS_DIR, ensure_dirs
from mapping_ai.stats.metrics import (
    PromptEvalRecord,
    benjamini_hochberg,
    check_qualification_gate,
    compute_kl_divergence,
    group_bootstrap_ci,
    summarize_task_records,
)
from mapping_ai.tasks.prompts import (
    PromptItem,
    build_an_agreement_prompts,
    build_arithmetic_prompts,
    build_copying_prompts,
    build_ioi_and_role_2x2_prompts,
    build_picture_agreement_prompts,
    build_verb_agreement_prompts,
)


def load_llama_base(device: str = "cuda"):
    """Load ungated Llama-3.1-8B base model in BF16."""
    for repo_id in ("NousResearch/Meta-Llama-3.1-8B", "unsloth/Meta-Llama-3.1-8B"):
        try:
            print(f"Loading Llama-3.1-8B from {repo_id}...")
            tok = AutoTokenizer.from_pretrained(repo_id)
            model = AutoModelForCausalLM.from_pretrained(
                repo_id,
                torch_dtype=torch.bfloat16,
                device_map={"": 0} if device == "cuda" else None,
                attn_implementation="sdpa",
            )
            if device != "cuda":
                model = model.to(device)
            model.eval().requires_grad_(False)
            return model, tok, repo_id
        except Exception as exc:
            print(f"  Failed loading {repo_id}: {exc}")
    raise RuntimeError("Could not load ungated Llama-3.1-8B mirror.")


@torch.no_grad()
def evaluate_prompts_llama(
    model,
    tokenizer,
    prompts: list[PromptItem],
    clean_logits_by_id: dict[str, torch.Tensor] | None = None,
    batch_size: int = 32,
) -> tuple[list[PromptEvalRecord], dict[str, torch.Tensor]]:
    """Zero-pad length-bucketed evaluation on Llama-3.1-8B."""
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


@torch.no_grad()
def evaluate_picture_early_hook_llama(
    model,
    tokenizer,
    prompts: list[PromptItem],
    neurons_a: list[tuple[int, int]],
    neurons_b: list[tuple[int, int]],
    ablate_a: bool,
    ablate_b: bool,
    alpha: float,
    clean_logits_by_id: dict[str, torch.Tensor],
    batch_size: int = 32,
) -> list[PromptEvalRecord]:
    """Run PDF 1 'Earlier clue + answer' mode: A at early nouns (left & right), B at 'there' (-1)."""
    device = next(model.parameters()).device
    by_len: dict[int, list[PromptItem]] = defaultdict(list)
    for p in prompts:
        by_len[len(p.input_ids)].append(p)

    records: list[PromptEvalRecord] = []
    for seq_len in sorted(by_len.keys()):
        bucket = by_len[seq_len]
        for start in range(0, len(bucket), batch_size):
            chunk = bucket[start : start + batch_size]
            ids_t = torch.tensor([p.input_ids for p in chunk], dtype=torch.long, device=device)
            early_pos = [p.early_cue_positions for p in chunk]

            # Nest A (at early noun positions) and B (at last position 'there')
            if ablate_a and ablate_b:
                ctx_a = apply_mlp_activation_ablation(model, neurons_a, positions=early_pos, alpha=alpha)
                ctx_b = apply_mlp_activation_ablation(model, neurons_b, positions="last", alpha=alpha)
                with ctx_a, ctx_b:
                    out = model(input_ids=ids_t, use_cache=False)
            elif ablate_a:
                with apply_mlp_activation_ablation(model, neurons_a, positions=early_pos, alpha=alpha):
                    out = model(input_ids=ids_t, use_cache=False)
            elif ablate_b:
                with apply_mlp_activation_ablation(model, neurons_b, positions="last", alpha=alpha):
                    out = model(input_ids=ids_t, use_cache=False)
            else:
                out = model(input_ids=ids_t, use_cache=False)

            last_logits = out.logits[:, -1, :].float()
            probs = torch.softmax(last_logits, dim=-1)
            top1_ids = torch.argmax(last_logits, dim=-1)

            for row_i, p in enumerate(chunk):
                row_logits = last_logits[row_i]
                margin = float((row_logits[p.target_id] - row_logits[p.alt_id]).item())
                top1_id = int(top1_ids[row_i].item())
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
    return records


def run_reliability_and_competence_gates(model, tok, communities: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """PDF 6 p. 11 Gate 1 (Reliability/Equivalence) & Gate 2 (Base Model Competence)."""
    pic_prompts = build_picture_agreement_prompts(tok)["prompts"]
    copying = build_copying_prompts(tok, max_pairs=24)
    verb_agr = build_verb_agreement_prompts(tok)
    an_agr = build_an_agreement_prompts(tok)
    arith = build_arithmetic_prompts(tok)
    role_bundle = build_ioi_and_role_2x2_prompts(tok, max_pairs=24)

    # Gate 1: 64 short dev prompts across debug groups 228121, 152262, 205139
    dev_prompts = pic_prompts[:32] + arith["multiplication"][:16] + verb_agr[:16]
    rec_c1, log_c1 = evaluate_prompts_llama(model, tok, dev_prompts)
    rec_c2, log_c2 = evaluate_prompts_llama(model, tok, dev_prompts)
    det_diff = max(
        float(torch.max(torch.abs(log_c1[k] - log_c2[k])).item()) for k in log_c1
    )
    _, log_c16 = evaluate_prompts_llama(model, tok, dev_prompts[:16])

    debug_equiv: dict[str, Any] = {}
    for cid in ("228121", "152262", "205139"):
        neurons = communities[cid]["neurons"]
        with apply_mlp_weight_edit(model, neurons, alpha=1.0, target="down_proj"):
            rec_down, log_down = evaluate_prompts_llama(model, tok, dev_prompts[:16])
        with apply_mlp_weight_edit(model, neurons, alpha=1.0, target="up_proj"):
            _, log_up = evaluate_prompts_llama(model, tok, dev_prompts[:16])
        with apply_mlp_activation_ablation(model, neurons, positions="all", alpha=1.0):
            _, log_hook = evaluate_prompts_llama(model, tok, dev_prompts[:16])
        _, log_restored = evaluate_prompts_llama(model, tok, dev_prompts[:16])

        restore_err = max(
            float(torch.max(torch.abs(log_c16[p.prompt_id] - log_restored[p.prompt_id])).item())
            for p in dev_prompts[:16]
        )
        down_vs_hook = float(
            np.median(
                [
                    float(torch.max(torch.abs(log_down[p.prompt_id] - log_hook[p.prompt_id])).item())
                    for p in dev_prompts[:16]
                ]
            )
        )
        down_vs_up = float(
            np.median(
                [
                    float(torch.max(torch.abs(log_down[p.prompt_id] - log_up[p.prompt_id])).item())
                    for p in dev_prompts[:16]
                ]
            )
        )
        debug_equiv[cid] = {
            "restore_error": restore_err,
            "median_maxdiff_down_vs_hook": down_vs_hook,
            "median_maxdiff_down_vs_up": down_vs_up,
        }

    # Gate 2: Full clean task benchmarks
    task_map: dict[str, list[PromptItem]] = {
        "picture_agreement": pic_prompts,
        "picture_regular": [p for p in pic_prompts if p.metadata["regime"] == "regular"],
        "picture_irregular": [p for p in pic_prompts if p.metadata["regime"] == "irregular"],
        "picture_singular_s_foil": [p for p in pic_prompts if p.metadata["regime"] == "singular_s_foil"],
        "copying": copying,
        "verb_agreement": verb_agr,
        "an_agreement": an_agr,
        "addition": arith["addition"],
        "multiplication": arith["multiplication"],
        **{f"role_{k}": v for k, v in role_bundle["cells"].items()},
    }

    summaries: dict[str, Any] = {}
    clean_records: dict[str, list[PromptEvalRecord]] = {}
    clean_logits: dict[str, torch.Tensor] = {}

    # Evaluate unique base tasks once
    base_tasks = [
        "picture_agreement",
        "copying",
        "verb_agreement",
        "an_agreement",
        "addition",
        "multiplication",
        "role_1x_completion",
        "role_1x_role_question",
        "role_2x_completion",
        "role_2x_role_question",
    ]
    for tname in base_tasks:
        recs, lcache = evaluate_prompts_llama(model, tok, task_map[tname])
        clean_records[tname] = recs
        clean_logits.update(lcache)

    # Derive picture sub-regimes from picture_agreement records
    pic_id_to_rec = {r.prompt_id: r for r in clean_records["picture_agreement"]}
    for sub_t in ("picture_regular", "picture_irregular", "picture_singular_s_foil"):
        clean_records[sub_t] = [pic_id_to_rec[p.prompt_id] for p in task_map[sub_t]]

    for tname, recs in clean_records.items():
        summ = summarize_task_records(recs)
        gate = check_qualification_gate(summ) if summ.get("n_pairs", 0) > 0 else {"passed": True}
        recency_wins = []
        if tname.startswith("role_"):
            for p_item, rec in zip(task_map[tname], recs):
                if "target_is_last_name" in p_item.metadata:
                    t_last = bool(p_item.metadata["target_is_last_name"])
                    chose_last = (rec.two_choice_correct and t_last) or (
                        not rec.two_choice_correct and not t_last
                    )
                    recency_wins.append(float(chose_last))
        summaries[tname] = {
            **summ,
            "gate": gate,
            "recency_win_rate": float(np.mean(recency_wins)) if recency_wins else None,
        }

    return {
        "gate1_determinism_max_diff": det_diff,
        "gate1_debug_groups": debug_equiv,
        "gate2_summaries": summaries,
        "task_map": task_map,
        "clean_records": clean_records,
        "clean_logits": clean_logits,
    }


def _build_community_panel(index_data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Load the 13 anchor communities + 7 diverse communities from the Phase 1 sample = 20 communities."""
    panel_entries = select_phase1_panel(index_data)
    chosen_ids: list[str] = list(ANCHOR_COMMUNITY_IDS)
    for cls in ("formatting", "topic", "calibration", "lexical", "grammar", "retrieval"):
        for entry in panel_entries:
            cid = str(entry["id"])
            if entry["class"] == cls and cid not in chosen_ids:
                chosen_ids.append(cid)
                break
            if len(chosen_ids) >= 20:
                break
        if len(chosen_ids) >= 20:
            break
    # Ensure exactly 20
    for entry in panel_entries:
        if len(chosen_ids) >= 20:
            break
        cid = str(entry["id"])
        if cid not in chosen_ids:
            chosen_ids.append(cid)

    communities: dict[str, dict[str, Any]] = {}
    for cid in chosen_ids[:20]:
        detail = fetch_community_detail(cid, GOODFIRE_CACHE_DIR)
        sets = extract_neuron_sets(detail)
        # Special paper span L0..L6 (9 neurons) for 205874 matching Goodfire Appendix lattice-plural
        if cid == "205874":
            neurons = span_filtered_neurons(detail, 0, 6)
            layers = sorted({l for l, _ in neurons})
        else:
            neurons = sets["displayed_neurons"]
            layers = sorted({l for l, _ in neurons})
        communities[cid] = {
            "id": cid,
            "name": detail["name"],
            "class": detail["class"],
            "neurons": neurons,
            "full_neurons": sets["full_neurons"],
            "layers": layers,
            "detail": detail,
        }
    return communities


@torch.no_grad()
def _measure_kl_on_token_prompts(
    model,
    tokenizer,
    prompts_ids: list[list[int]],
    neurons: list[tuple[int, int]],
    mode: str,
    tested_layers: list[int],
    batch_size: int = 16,
) -> float:
    """Measure mean KL(clean || intervened) on raw token ID sequences."""
    if not prompts_ids:
        return 0.0
    device = next(model.parameters()).device
    by_len: dict[int, list[list[int]]] = defaultdict(list)
    for ids in prompts_ids:
        by_len[len(ids)].append(ids)

    clean_chunks: list[tuple[torch.Tensor, torch.Tensor]] = []
    for slen in sorted(by_len):
        bkt = by_len[slen]
        for s in range(0, len(bkt), batch_size):
            t = torch.tensor(bkt[s : s + batch_size], dtype=torch.long, device=device)
            c_out = model(input_ids=t, use_cache=False).logits[:, -1, :].float()
            clean_chunks.append((t, c_out))

    kls: list[float] = []
    if mode == "remove_last":
        ctx = apply_mlp_activation_ablation(model, neurons, positions="last", alpha=1.0)
    elif mode == "remove_weight":
        ctx = apply_mlp_weight_edit(model, neurons, alpha=1.0)
    elif mode == "keep_group_hubs":
        ctx = apply_mlp_sufficiency_ablation(model, tested_layers, neurons, include_hubs=True)
    elif mode == "keep_hubs_only":
        ctx = apply_mlp_sufficiency_ablation(model, tested_layers, [], include_hubs=True)
    else:
        raise ValueError(mode)

    with ctx:
        for t, c_out in clean_chunks:
            e_out = model(input_ids=t, use_cache=False).logits[:, -1, :].float()
            kl_b = compute_kl_divergence(c_out, e_out)
            kls.extend(kl_b.cpu().tolist())
    return float(np.mean(kls)) if kls else 0.0


def run_20group_validation(
    model,
    tok,
    communities: dict[str, dict[str, Any]],
    gate_data: dict[str, Any],
) -> dict[str, Any]:
    """Exp 3A: Independent validation of 20 communities + 32 matched controls + orthographic foil tests."""
    # Collect calibration activation & weight-norm stats once across diverse prompts
    cal_batches = []
    by_len: dict[int, list[list[int]]] = defaultdict(list)
    for tname in ("picture_regular", "copying", "an_agreement", "multiplication"):
        for p in gate_data["task_map"][tname][:16]:
            by_len[len(p.input_ids)].append(p.input_ids)
    for slen, seqs in sorted(by_len.items()):
        cal_batches.append(torch.tensor(seqs[:16], dtype=torch.long))
    print("  Collecting Llama-3.1-8B per-layer MLP activation/norm stats for 32 matched controls...")
    layer_stats = collect_layer_mlp_stats(model, cal_batches)

    all_pic = gate_data["task_map"]["picture_agreement"]
    pic_reg_pl = [p for p in all_pic if p.metadata["regime"] == "regular" and p.metadata["expected_plural"]]
    pic_reg_sg = [p for p in all_pic if p.metadata["regime"] == "regular" and not p.metadata["expected_plural"]]
    pic_irreg_pl = [p for p in all_pic if p.metadata["regime"] == "irregular" and p.metadata["expected_plural"]]
    pic_foil_sg_s = [
        p for p in all_pic
        if p.metadata["regime"] == "singular_s_foil" and not p.metadata["expected_plural"]
    ]
    verb_pl = [p for p in gate_data["task_map"]["verb_agreement"] if "pl" in p.subgroup]
    an_v = [p for p in gate_data["task_map"]["an_agreement"] if p.subgroup == "article_an"]
    an_c = [p for p in gate_data["task_map"]["an_agreement"] if p.subgroup == "article_a"]

    def pick_eval_set(cid: str, detail: dict[str, Any]) -> tuple[str, list[list[int]], list[list[int]], list[PromptItem] | None]:
        nm = detail["name"].lower()
        if "plural" in nm:
            # Independent prompts: noun-final plural ending vs copying control
            noun_end_ids = [
                tok.encode(
                    f"The {p.metadata['left_noun']}"
                    if p.metadata["left_noun"].endswith("s")
                    else f"The {p.metadata['right_noun']}",
                    add_special_tokens=True,
                )
                for p in pic_reg_pl[:16]
            ]
            ctrl_ids = [p.input_ids for p in gate_data["task_map"]["copying"][:16]]
            return "plural_s_vs_copy", noun_end_ids, ctrl_ids, pic_reg_pl[:24]
        if "after 'there'" in nm:
            cue_ids = [p.input_ids for p in all_pic[:16]]
            ctrl_ids = [p.input_ids for p in gate_data["task_map"]["copying"][:16]]
            return "there_is_are_vs_copy", cue_ids, ctrl_ids, all_pic[:32]
        if "'an'" in nm:
            cue_ids = [p.input_ids for p in an_v[:16]]
            ctrl_ids = [p.input_ids for p in an_c[:16]]
            return "an_vowel_vs_a", cue_ids, ctrl_ids, gate_data["task_map"]["an_agreement"]
        if "copy" in nm or detail["class"] == "retrieval":
            if "mult" in nm or "compute" in nm or "formula" in nm or "number" in nm:
                cue_ids = [p.input_ids for p in gate_data["task_map"]["multiplication"][:16]]
                ctrl_ids = [p.input_ids for p in gate_data["task_map"]["verb_agreement"][:16]]
                return "arith_vs_verb", cue_ids, ctrl_ids, gate_data["task_map"]["multiplication"]
            cue_ids = [p.input_ids for p in gate_data["task_map"]["copying"][:16]]
            ctrl_ids = [p.input_ids for p in gate_data["task_map"]["multiplication"][:16]]
            return "copying_vs_arith", cue_ids, ctrl_ids, gate_data["task_map"]["copying"]
        # Fallback for formatting / topic / calibration / lexical: use held-out released prompts vs copying control
        rel_prompts = [
            tok.encode(pr["t"], add_special_tokens=True)[-64:]
            for pr in detail.get("prompts", [])[:16]
            if isinstance(pr, dict) and pr.get("t")
        ]
        ctrl_ids = [p.input_ids for p in gate_data["task_map"]["copying"][:16]]
        return "heldout_goodfire_vs_copy", rel_prompts, ctrl_ids, None

    ledger: list[dict[str, Any]] = []
    raw_pvals: list[float] = []

    for idx_c, (cid, cinfo) in enumerate(communities.items()):
        neurons = cinfo["neurons"]
        layers = cinfo["layers"]
        probe_name, cue_ids, ctrl_ids, beh_prompts = pick_eval_set(cid, cinfo["detail"])

        kl_remove_cue = _measure_kl_on_token_prompts(model, tok, cue_ids, neurons, "remove_last", layers)
        kl_weight_cue = _measure_kl_on_token_prompts(model, tok, cue_ids, neurons, "remove_weight", layers)
        kl_suff_cue = _measure_kl_on_token_prompts(model, tok, cue_ids, neurons, "keep_group_hubs", layers)
        kl_hub_cue = _measure_kl_on_token_prompts(model, tok, cue_ids, neurons, "keep_hubs_only", layers)
        kl_remove_nocue = _measure_kl_on_token_prompts(model, tok, ctrl_ids, neurons, "remove_last", layers)

        # 32 matched control groups
        controls = sample_matched_controls(neurons, layer_stats, n_controls=32, seed=20261216 + idx_c)
        ctrl_diffs = []
        for c_grp in controls:
            c_cue = _measure_kl_on_token_prompts(model, tok, cue_ids, c_grp, "remove_last", layers)
            c_nocue = _measure_kl_on_token_prompts(model, tok, ctrl_ids, c_grp, "remove_last", layers)
            ctrl_diffs.append(c_cue - c_nocue)

        target_diff = kl_remove_cue - kl_remove_nocue
        n_ge = sum(1 for x in ctrl_diffs if x >= target_diff)
        emp_p = (n_ge + 1.0) / (len(ctrl_diffs) + 1.0)
        raw_pvals.append(emp_p)

        # Behavioral shift on domain task if mapped
        beh_delta = None
        if beh_prompts is not None:
            c_recs, _ = evaluate_prompts_llama(model, tok, beh_prompts)
            clean_m = float(np.mean([r.margin for r in c_recs]))
            with apply_mlp_weight_edit(model, neurons, alpha=1.0):
                e_recs, _ = evaluate_prompts_llama(model, tok, beh_prompts)
            beh_delta = float(np.mean([r.margin for r in e_recs])) - clean_m

        # Orthographic -s vs grammatical number foil check for plural groups
        foil_breakdown = None
        if "plural" in cinfo["name"].lower():
            def mean_margin(plist, edit_neurons=None):
                if edit_neurons:
                    with apply_mlp_weight_edit(model, edit_neurons, alpha=1.0):
                        rs, _ = evaluate_prompts_llama(model, tok, plist)
                else:
                    rs, _ = evaluate_prompts_llama(model, tok, plist)
                return float(np.mean([r.margin for r in rs]))

            reg_delta = mean_margin(pic_reg_pl, neurons) - mean_margin(pic_reg_pl)
            irreg_delta = mean_margin(pic_irreg_pl, neurons) - mean_margin(pic_irreg_pl)
            # On singular_s_foil (expect " is"): if group detects "-s", removing it makes "glass" look LESS plural -> margin ("is"-"are") INCREASES or changes!
            foil_delta = mean_margin(pic_foil_sg_s, neurons) - mean_margin(pic_foil_sg_s)
            foil_breakdown = {
                "regular_plural_margin_delta": reg_delta,
                "irregular_plural_margin_delta": irreg_delta,
                "singular_s_foil_margin_delta": foil_delta,
            }

        ledger.append(
            {
                "id": cid,
                "name": cinfo["name"],
                "class": cinfo["class"],
                "n_neurons": len(neurons),
                "layers": layers,
                "probe_domain": probe_name,
                "kl_remove_cue": kl_remove_cue,
                "kl_weight_cue": kl_weight_cue,
                "kl_suff_cue": kl_suff_cue,
                "kl_hub_cue": kl_hub_cue,
                "kl_remove_nocue": kl_remove_nocue,
                "specificity_diff": target_diff,
                "matched_ctrl_mean_diff": float(np.mean(ctrl_diffs)),
                "matched_ctrl_max_diff": float(np.max(ctrl_diffs)),
                "empirical_p": emp_p,
                "beh_margin_delta": beh_delta,
                "plural_foil_breakdown": foil_breakdown,
            }
        )

    q_vals = benjamini_hochberg(raw_pvals)
    for row, q in zip(ledger, q_vals):
        row["bh_fdr_q"] = q
        fb = row["plural_foil_breakdown"]
        if row["probe_domain"] == "heldout_goodfire_vs_copy" and row["class"] in ("topic", "calibration", "lexical", "formatting"):
            # Note if passed matched controls on cue vs no-cue
            if q <= 0.10 and row["specificity_diff"] > 0.15:
                row["status"] = "supported_cue_specific"
            else:
                row["status"] = "inconclusive"
        elif fb is not None:
            if abs(fb["regular_plural_margin_delta"]) > 2.0 * abs(fb["irregular_plural_margin_delta"]) + 0.05:
                row["status"] = "orthographic_shortcut"
            elif q <= 0.10 or (row["beh_margin_delta"] is not None and row["beh_margin_delta"] < -0.05):
                row["status"] = "supported"
            else:
                row["status"] = "inconclusive"
        else:
            if q <= 0.10 and row["specificity_diff"] > 0.10:
                row["status"] = "supported"
            elif row["kl_remove_cue"] < 0.10:
                row["status"] = "contradicted"
            else:
                row["status"] = "inconclusive"

    return {"n_communities": len(ledger), "ledger": ledger}


def run_cross_position_pilot(
    model,
    tok,
    communities: dict[str, dict[str, Any]],
    gate_data: dict[str, Any],
) -> dict[str, Any]:
    """Exp 3B: Flagship PDF 1 test (205874 x 187321 + replication 228121 x 225483) across 3 modes."""
    pic_prompts = gate_data["task_map"]["picture_agreement"]
    pic_clean_logits = {
        p.prompt_id: gate_data["clean_logits"][p.prompt_id] for p in pic_prompts
    }
    pic_clean_recs = gate_data["clean_records"]["picture_agreement"]
    clean_margin_by_id = {r.prompt_id: r.margin for r in pic_clean_recs}

    pairs_to_run = [
        ("pilot_primary_205874_x_187321", "205874", "187321"),
        ("pilot_repl_228121_x_225483", "228121", "225483"),
    ]

    pilot_out: dict[str, Any] = {}
    for label, cid_a, cid_b in pairs_to_run:
        na = communities[cid_a]["neurons"]
        nb = communities[cid_b]["neurons"]
        nab = sorted(set(na) | set(nb))
        pair_res: dict[str, Any] = {
            "group_a": cid_a,
            "group_b": cid_b,
            "n_a": len(na),
            "n_b": len(nb),
            "n_shared": len(set(na) & set(nb)),
            "by_alpha": {},
        }

        for alpha in (0.5, 1.0):
            # Mode 1: Last-token only (at "there")
            with apply_mlp_activation_ablation(model, na, positions="last", alpha=alpha):
                r_last_a, _ = evaluate_prompts_llama(model, tok, pic_prompts, pic_clean_logits)
            with apply_mlp_activation_ablation(model, nb, positions="last", alpha=alpha):
                r_last_b, _ = evaluate_prompts_llama(model, tok, pic_prompts, pic_clean_logits)
            with apply_mlp_activation_ablation(model, nab, positions="last", alpha=alpha):
                r_last_ab, _ = evaluate_prompts_llama(model, tok, pic_prompts, pic_clean_logits)

            # Mode 2: Earlier clue + answer (A at early nouns, B at "there")
            r_early_a = evaluate_picture_early_hook_llama(model, tok, pic_prompts, na, nb, True, False, alpha, pic_clean_logits)
            r_early_b = evaluate_picture_early_hook_llama(model, tok, pic_prompts, na, nb, False, True, alpha, pic_clean_logits)
            r_early_ab = evaluate_picture_early_hook_llama(model, tok, pic_prompts, na, nb, True, True, alpha, pic_clean_logits)

            # Mode 3: Global weight edit (every position)
            with apply_mlp_weight_edit(model, na, alpha=alpha):
                r_wt_a, _ = evaluate_prompts_llama(model, tok, pic_prompts, pic_clean_logits)
            with apply_mlp_weight_edit(model, nb, alpha=alpha):
                r_wt_b, _ = evaluate_prompts_llama(model, tok, pic_prompts, pic_clean_logits)
            with apply_mlp_weight_edit(model, nab, alpha=alpha):
                r_wt_ab, _ = evaluate_prompts_llama(model, tok, pic_prompts, pic_clean_logits)

            # Summarize by regime (regular, irregular, singular_s_foil) and split (calibration vs heldout)
            def summarize_mode(ra, rb, rab):
                da = np.array([x.margin - clean_margin_by_id[x.prompt_id] for x in ra])
                db = np.array([x.margin - clean_margin_by_id[x.prompt_id] for x in rb])
                dab = np.array([x.margin - clean_margin_by_id[x.prompt_id] for x in rab])
                inter = dab - (da + db)
                by_reg = {}
                for reg in ("regular", "irregular", "singular_s_foil"):
                    mask = np.array([p.metadata["regime"] == reg for p in pic_prompts])
                    by_reg[reg] = {
                        "mean_delta_a": float(np.mean(da[mask])),
                        "mean_delta_b": float(np.mean(db[mask])),
                        "mean_delta_ab": float(np.mean(dab[mask])),
                        "mean_additive": float(np.mean(da[mask] + db[mask])),
                        "mean_interaction": float(np.mean(inter[mask])),
                        "reversal_acc_ab": float(summarize_task_records([r for r, m in zip(rab, mask) if m])["reversal_pair_acc"]),
                    }
                return {
                    "all_mean_delta_a": float(np.mean(da)),
                    "all_mean_delta_b": float(np.mean(db)),
                    "all_mean_delta_ab": float(np.mean(dab)),
                    "all_mean_interaction": float(np.mean(inter)),
                    "by_regime": by_reg,
                    "_raw_da": da,
                    "_raw_db": db,
                    "_raw_dab": dab,
                    "_raw_inter": inter,
                }

            m_last = summarize_mode(r_last_a, r_last_b, r_last_ab)
            m_early = summarize_mode(r_early_a, r_early_b, r_early_ab)
            m_wt = summarize_mode(r_wt_a, r_wt_b, r_wt_ab)

            # Sealed pre-reveal forecast test: fit interaction scalar on calibration Picture_Lines regular,
            # predict global weight edit Delta_AB on held-out challenge + Box_Inline template!
            cal_mask = np.array(
                [p.split == "calibration" and p.metadata["template"] == "picture_lines" and p.metadata["regime"] == "regular" for p in pic_prompts]
            )
            test_mask = np.array(
                [(p.split == "challenge" or p.metadata["template"] == "box_inline") and p.metadata["regime"] == "regular" for p in pic_prompts]
            )

            cal_last_bias = float(np.mean(m_last["_raw_inter"][cal_mask]))
            cal_early_bias = float(np.mean(m_early["_raw_inter"][cal_mask]))

            true_wt_test = m_wt["_raw_dab"][test_mask]
            add_wt_test = m_wt["_raw_da"][test_mask] + m_wt["_raw_db"][test_mask]
            pred_last_test = add_wt_test + m_last["_raw_inter"][test_mask]
            pred_early_test = add_wt_test + m_early["_raw_inter"][test_mask]

            # Clean raw numpy arrays before JSON output
            for md in (m_last, m_early, m_wt):
                for k in ("_raw_da", "_raw_db", "_raw_dab", "_raw_inter"):
                    del md[k]

            pair_res["by_alpha"][f"alpha_{alpha}"] = {
                "last_token_only": m_last,
                "early_clue_and_there": m_early,
                "global_weight_edit": m_wt,
                "heldout_forecast_mae": {
                    "n_test_prompts": int(np.sum(test_mask)),
                    "additive_mae": float(np.mean(np.abs(true_wt_test - add_wt_test))),
                    "last_token_probe_mae": float(np.mean(np.abs(true_wt_test - pred_last_test))),
                    "early_plus_there_probe_mae": float(np.mean(np.abs(true_wt_test - pred_early_test))),
                    "cal_last_interaction_mean": cal_last_bias,
                    "cal_early_interaction_mean": cal_early_bias,
                },
            }
        pilot_out[label] = pair_res
    return pilot_out


def build_36_llama_pairs(communities: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Form 36 stratified community pairs across 4 structural regimes."""
    cids = list(communities.keys())
    pairs: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    def add_pair(pid: str, regime: str, split: str, a: str, b: str) -> None:
        key = tuple(sorted((a, b)))
        if a in communities and b in communities and a != b and key not in seen:
            seen.add(key)
            pairs.append({"pair_id": pid, "regime": regime, "split": split, "a": a, "b": b})

    # Stratum 1: Physical coordinate overlaps & shared-family pairs (9 pairs)
    overlap_candidates = [
        ("228121", "152262"),
        ("205874", "228121"),
        ("205874", "152262"),
        ("217996", "224838"),
        ("187321", "225483"),
        ("180900", "224555"),
        ("205139", "216313"),
        ("205139", "229536"),
        ("216313", "229536"),
    ]
    for i, (a, b) in enumerate(overlap_candidates):
        add_pair(f"llama_ov_{i:02d}", "overlap_or_same_family", "train" if i % 2 == 0 else "test", a, b)

    # Stratum 2: Early-reader x Late-writer cross-position pairs (9 pairs)
    early_readers = ["205874", "228121", "152262", "217996"]
    late_writers = ["187321", "225483", "223281", "180900", "224555"]
    idx_ew = 0
    for a in early_readers:
        for b in late_writers:
            if len([p for p in pairs if p["regime"] == "early_to_late_coupled"]) >= 9:
                break
            add_pair(
                f"llama_el_{idx_ew:02d}",
                "early_to_late_coupled",
                "train" if idx_ew % 2 == 0 else "test",
                a,
                b,
            )
            idx_ew += 1

    # Stratum 3: Same-domain / cross-grammar / arithmetic pairs (9 pairs)
    same_dom = [
        ("205874", "217996"),
        ("228121", "224838"),
        ("187321", "217996"),
        ("225483", "224838"),
        ("180900", "205139"),
        ("224555", "216313"),
        ("187321", "223281"),
        ("225483", "223281"),
        ("152262", "224838"),
    ]
    for i, (a, b) in enumerate(same_dom):
        add_pair(f"llama_sd_{i:02d}", "same_domain_parallel", "train" if i % 2 == 0 else "test", a, b)

    # Stratum 4: Random disjoint cross-domain pairs (fill up to 36)
    rng = np.random.default_rng(20261216)
    attempts = 0
    r_idx = 0
    while len(pairs) < 36 and attempts < 500:
        attempts += 1
        a, b = rng.choice(cids, size=2, replace=False).tolist()
        add_pair(f"llama_rand_{r_idx:02d}", "disjoint_cross_domain", "train" if r_idx % 2 == 0 else "test", a, b)
        if len(pairs) > 27 + r_idx:
            r_idx += 1
    return pairs[:36]


def run_36pair_llama_tournament(
    model,
    tok,
    communities: dict[str, dict[str, Any]],
    gate_data: dict[str, Any],
) -> dict[str, Any]:
    """Exp 3C: 36-pair stratified Llama-3.1-8B weight-edit interaction atlas & collateral forecast tournament."""
    pairs = build_36_llama_pairs(communities)

    # 5-task unified evaluation slice (fast, zero-pad, balanced reversals)
    eval_tasks = {
        "picture_agreement": [p for p in gate_data["task_map"]["picture_regular"] if p.split == "challenge"][:32],
        "an_agreement": [p for p in gate_data["task_map"]["an_agreement"] if p.split == "challenge"][:32],
        "copying": [p for p in gate_data["task_map"]["copying"] if p.split == "challenge"][:32],
        "role_2x_role_question": [p for p in gate_data["task_map"]["role_2x_role_question"] if p.split == "challenge"][:32],
        "multiplication": [p for p in gate_data["task_map"]["multiplication"]][:24],
    }

    clean_means: dict[str, float] = {}
    for tname, plist in eval_tasks.items():
        recs, _ = evaluate_prompts_llama(model, tok, plist)
        clean_means[tname] = float(np.mean([r.margin for r in recs]))

    # Cache single-group weight edits for all participating communities
    used_cids = sorted({p["a"] for p in pairs} | {p["b"] for p in pairs})
    single_deltas: dict[tuple[str, float, str], float] = {}
    single_ci_half: dict[tuple[str, float, str], float] = {}
    print(f"  Caching single-group weight edits for {len(used_cids)} Llama communities...")
    for cid in used_cids:
        neurons = communities[cid]["neurons"]
        for alpha in (0.5, 1.0):
            with apply_mlp_weight_edit(model, neurons, alpha=alpha):
                for tname, plist in eval_tasks.items():
                    recs, _ = evaluate_prompts_llama(model, tok, plist)
                    margins = [r.margin for r in recs]
                    single_deltas[(cid, alpha, tname)] = float(np.mean(margins)) - clean_means[tname]
                    single_ci_half[(cid, alpha, tname)] = 1.96 * float(np.std(margins) / max(1.0, np.sqrt(len(margins))))

    def pair_structural_features(a: str, b: str, alpha: float, da: float, db: float) -> list[float]:
        na = set(communities[a]["neurons"])
        nb = set(communities[b]["neurons"])
        la = communities[a]["layers"]
        lb = communities[b]["layers"]
        shared = len(na & nb)
        layer_overlap = len(set(la) & set(lb))
        min_l_a, max_l_a = min(la), max(la)
        min_l_b, max_l_b = min(lb), max(lb)
        upstream_gap = max(0, min_l_b - max_l_a) + max(0, min_l_a - max_l_b)
        same_class = float(communities[a]["class"] == communities[b]["class"])
        return [
            float(shared > 0),
            float(shared),
            float(layer_overlap),
            float(upstream_gap),
            same_class,
            float(len(na) + len(nb)),
            alpha,
            da * db,
            abs(da) + abs(db),
        ]

    # Measure TRAIN pairs to fit Tier 0 & Tier 1 models before sealing TEST forecasts
    train_rows = []
    test_meta = []
    for p in pairs:
        a, b = p["a"], p["b"]
        na_set = set(communities[a]["neurons"])
        nb_set = set(communities[b]["neurons"])
        union_neurons = sorted(na_set | nb_set)
        for alpha in (0.5, 1.0):
            if p["split"] == "train":
                with apply_mlp_weight_edit(model, union_neurons, alpha=alpha):
                    for tname, plist in eval_tasks.items():
                        recs, _ = evaluate_prompts_llama(model, tok, plist)
                        dab = float(np.mean([r.margin for r in recs])) - clean_means[tname]
                        da = single_deltas[(a, alpha, tname)]
                        db = single_deltas[(b, alpha, tname)]
                        train_rows.append(
                            {
                                "pair_id": p["pair_id"],
                                "regime": p["regime"],
                                "a": a,
                                "b": b,
                                "task": tname,
                                "alpha": alpha,
                                "da": da,
                                "db": db,
                                "dab": dab,
                                "features": pair_structural_features(a, b, alpha, da, db),
                            }
                        )
            else:
                for tname in eval_tasks:
                    da = single_deltas[(a, alpha, tname)]
                    db = single_deltas[(b, alpha, tname)]
                    test_meta.append(
                        {
                            "pair_id": p["pair_id"],
                            "regime": p["regime"],
                            "a": a,
                            "b": b,
                            "union_neurons": union_neurons,
                            "task": tname,
                            "alpha": alpha,
                            "da": da,
                            "db": db,
                            "features": pair_structural_features(a, b, alpha, da, db),
                        }
                    )

    # Fit per-task structural interaction models + shuffled control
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

    # Seal TEST forecasts
    forecast_records = []
    for item in test_meta:
        tname = item["task"]
        x_te = np.array([item["features"]], dtype=np.float64)
        da_te = np.array([item["da"]], dtype=np.float64)
        db_te = np.array([item["db"]], dtype=np.float64)
        p_s, lo_s, hi_s = struct_models[tname].predict(x_te, da_te, db_te)
        p_sh, lo_sh, hi_sh = shuf_models[tname].predict(x_te, da_te, db_te)
        add_v = float(item["da"] + item["db"])
        forecast_records.append(
            {
                "pair_id": item["pair_id"],
                "regime": item["regime"],
                "task": tname,
                "alpha": item["alpha"],
                "predictions": {
                    "zero_change": {"mean": 0.0, "ci_low": -0.05, "ci_high": 0.05},
                    "additive": {"mean": add_v, "ci_low": add_v - 0.10, "ci_high": add_v + 0.10},
                    "map_structural": {"mean": float(p_s[0]), "ci_low": float(lo_s[0]), "ci_high": float(hi_s[0])},
                    "shuffled_control": {"mean": float(p_sh[0]), "ci_low": float(lo_sh[0]), "ci_high": float(hi_sh[0])},
                },
            }
        )

    sealed_path = freeze_forecasts(
        "llama_goodfire_36pair_test",
        forecast_records,
        FORECASTS_DIR,
        metadata={"n_train_rows": len(train_rows), "n_test_rows": len(test_meta)},
    )

    # Reveal TEST pairs' joint weight edits & evaluate collateral preservation tolerance (±0.10 logits)
    TOLERANCE = 0.10
    observed: dict[tuple[str, str, float], dict[str, float]] = {}
    all_pair_rows = [
        {
            "pair_id": r["pair_id"],
            "regime": r["regime"],
            "split": "train",
            "a": r["a"],
            "b": r["b"],
            "task": r["task"],
            "alpha": r["alpha"],
            "delta_a": r["da"],
            "delta_b": r["db"],
            "delta_ab": r["dab"],
            "nonadditivity": r["dab"] - (r["da"] + r["db"]),
            "preserved_within_tol": abs(r["dab"]) <= TOLERANCE,
        }
        for r in train_rows
    ]

    test_by_pa: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for item in test_meta:
        test_by_pa[(item["pair_id"], item["alpha"])].append(item)

    for (pid, alpha), items in test_by_pa.items():
        union_neurons = items[0]["union_neurons"]
        with apply_mlp_weight_edit(model, union_neurons, alpha=alpha):
            for item in items:
                tname = item["task"]
                recs, _ = evaluate_prompts_llama(model, tok, eval_tasks[tname])
                margins = [r.margin for r in recs]
                dab = float(np.mean(margins)) - clean_means[tname]
                ci_half = 1.96 * float(np.std(margins) / max(1.0, np.sqrt(len(margins))))
                da, db = item["da"], item["db"]
                observed[(pid, tname, alpha)] = {"delta_a": da, "delta_b": db, "delta_ab": dab}
                all_pair_rows.append(
                    {
                        "pair_id": pid,
                        "regime": item["regime"],
                        "split": "test",
                        "a": item["a"],
                        "b": item["b"],
                        "task": tname,
                        "alpha": alpha,
                        "delta_a": da,
                        "delta_b": db,
                        "delta_ab": dab,
                        "ci_half": ci_half,
                        "nonadditivity": dab - (da + db),
                        "preserved_within_tol": (abs(dab) + ci_half) <= TOLERANCE,
                    }
                )

    tournament_scores = score_forecasts(
        sealed_path,
        observed,
        ["zero_change", "additive", "map_structural", "shuffled_control"],
        nonadd_tau=0.05,
    )

    return {
        "n_pairs": len(pairs),
        "tolerance_logits": TOLERANCE,
        "sealed_forecast_path": str(sealed_path),
        "tournament_scores": tournament_scores,
        "pair_rows": all_pair_rows,
    }


def main() -> None:
    ensure_dirs()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    index_data = fetch_goodfire_index(GOODFIRE_CACHE_DIR)
    communities = _build_community_panel(index_data)
    print(f"Prepared 20-community Llama validation panel: {list(communities.keys())}")

    model, tok, repo_id = load_llama_base(device=device)

    print("\nRunning Gate 1 & Gate 2: Reliability, Equivalence, and Base Competence...")
    gate_data = run_reliability_and_competence_gates(model, tok, communities)
    print(f"  Determinism max diff: {gate_data['gate1_determinism_max_diff']}")
    print("  Debug equiv:", gate_data["gate1_debug_groups"])
    for tname, s in gate_data["gate2_summaries"].items():
        print(
            f"  {tname:25s}: 2c={s['two_choice_acc']:.1%} top1={s['full_top1_acc']:.1%} "
            f"rev={s['reversal_pair_acc']:.1%} ({s['pairs_both_correct']}/{s['n_pairs']}) "
            f"recency={s['recency_win_rate']}"
        )

    print("\nRunning Exp 3A: 20-Group Counterexample Validation + 32 Matched Controls...")
    val_data = run_20group_validation(model, tok, communities, gate_data)
    for row in val_data["ledger"]:
        print(
            f"  {row['id']} ({row['class']:11s}) [{row['status']:21s}]: "
            f"kl_cue={row['kl_remove_cue']:.3f} kl_nocue={row['kl_remove_nocue']:.3f} "
            f"ctrl={row['matched_ctrl_mean_diff']:.3f} q={row['bh_fdr_q']:.3f}"
        )

    print("\nRunning Exp 3B: Flagship Cross-Position Pilot (PDF 1)...")
    pilot_data = run_cross_position_pilot(model, tok, communities, gate_data)
    for plabel, pres in pilot_data.items():
        print(f"  {plabel} alpha=1.0 forecast MAE:", pres["by_alpha"]["alpha_1.0"]["heldout_forecast_mae"])

    print("\nRunning Exp 3C: 36-Pair Stratified Interaction Atlas & Sealed Tournament...")
    tourn_data = run_36pair_llama_tournament(model, tok, communities, gate_data)
    print("  Tournament scores:", json.dumps(tourn_data["tournament_scores"]["models"], indent=2))

    comm_meta = {
        cid: {
            "id": cid,
            "name": c["name"],
            "class": c["class"],
            "n_neurons": len(c["neurons"]),
            "layers": c["layers"],
            "neurons": c["neurons"],
        }
        for cid, c in communities.items()
    }

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_repo": repo_id,
        "communities": comm_meta,
        "gate1_determinism_max_diff": gate_data["gate1_determinism_max_diff"],
        "gate1_debug_groups": gate_data["gate1_debug_groups"],
        "gate2_competence": gate_data["gate2_summaries"],
        "exp_3a_20group_validation": val_data,
        "exp_3b_cross_position_pilot": pilot_data,
        "exp_3c_36pair_tournament": tourn_data,
    }
    out_path = LLAMA_RESULTS_DIR / "llama_goodfire_study.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Llama-3.1-8B study results -> {out_path}")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
