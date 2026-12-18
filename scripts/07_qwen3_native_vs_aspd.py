"""Step 3 script: Same-model Qwen3-8B Native Neurons vs. Learned ASPD Components comparison.

Covers:
- Exp Q1: Unedited Qwen3-8B competence & 3-model 2x2 role-tracking comparison.
- Exp Q2: Same-model selectivity & collateral drift at matched rank k in {8, 16, 32} AND matched ||ΔW||_F,
          plus Layer-17 Qwen3 cross-head collateral bleed (top head vs all 32 heads).
- Exp Q3: 90-pair (30 ASPD + 30 Native o_proj + 30 Native MLP) sealed pre-reveal forecast tournament (450 test rows).
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from itertools import combinations
import json
import time
from typing import Any

import numpy as np
import torch

from mapping_ai.forecasting.tournament import (
    RidgeInteractionModel,
    freeze_forecasts,
    score_forecasts,
)
from mapping_ai.interventions.qwen_aspd import (
    apply_qwen_aspd_edit,
    apply_qwen_native_column_edit,
    attribute_qwen_layer17,
    compute_aspd_delta,
    get_native_column_delta,
    load_qwen3_and_aspd,
)
from mapping_ai.paths import FORECASTS_DIR, RESULTS_DIR, ensure_dirs
from mapping_ai.stats.metrics import (
    PromptEvalRecord,
    check_qualification_gate,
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


def left_pad_prompts(
    items: list[PromptItem],
    pad_id: int,
    max_len: int = 96,
) -> tuple[torch.Tensor, torch.Tensor]:
    trimmed = [p.input_ids[-max_len:] for p in items]
    t_max = max(len(s) for s in trimmed)
    ids = torch.full((len(trimmed), t_max), pad_id, dtype=torch.long)
    mask = torch.zeros((len(trimmed), t_max), dtype=torch.long)
    for i, s in enumerate(trimmed):
        ids[i, -len(s) :] = torch.tensor(s, dtype=torch.long)
        mask[i, -len(s) :] = 1
    return ids, mask


@torch.no_grad()
def evaluate_prompts_qwen(
    model,
    tokenizer,
    prompts: list[PromptItem],
    batch_size: int = 32,
) -> list[PromptEvalRecord]:
    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id
    records: list[PromptEvalRecord] = []

    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        ids_t, mask_t = left_pad_prompts(chunk, pad_id)
        ids_t, mask_t = ids_t.to(device), mask_t.to(device)
        last_logits = model(input_ids=ids_t, attention_mask=mask_t, use_cache=False).logits[:, -1, :].float()
        probs = torch.softmax(last_logits, dim=-1)
        top1_ids = torch.argmax(last_logits, dim=-1)

        for row_i, p in enumerate(chunk):
            row_logits = last_logits[row_i]
            margin = float((row_logits[p.target_id] - row_logits[p.alt_id]).item())
            top1_id = int(top1_ids[row_i].item())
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
                )
            )
    return records


def main() -> None:
    ensure_dirs()
    out_dir = RESULTS_DIR / "qwen3_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading Qwen3-8B + ASPD Layer-17 o_proj checkpoint on {device}...")
    model, tok, u_cpu, v_cpu = load_qwen3_and_aspd(device=device)
    pad_id = tok.pad_token_id
    print(f"Loaded ASPD Layer-17 o_proj: U={tuple(u_cpu.shape)}, V={tuple(v_cpu.shape)}")

    # === Exp Q1: Base Qwen3-8B Competence & 2x2 Role Tracking ===
    print("\n=== Exp Q1: Qwen3-8B Base Competence & 2x2 Role Tracking ===")
    pic_all = build_picture_agreement_prompts(tok)["prompts"]
    copying_all = build_copying_prompts(tok, max_pairs=24)
    verb_all = build_verb_agreement_prompts(tok)
    an_all = build_an_agreement_prompts(tok)
    arith_all = build_arithmetic_prompts(tok)
    role_bundle = build_ioi_and_role_2x2_prompts(tok, max_pairs=24)

    q1_tasks: dict[str, list[PromptItem]] = {
        "picture_agreement": pic_all,
        "copying": copying_all,
        "verb_agreement": verb_all,
        "an_agreement": an_all,
        "addition": arith_all["addition"],
        "multiplication": arith_all["multiplication"],
        **{f"role_{k}": v for k, v in role_bundle["cells"].items()},
    }
    q1_summaries: dict[str, Any] = {}
    q1_recs: dict[str, list[PromptEvalRecord]] = {}
    for tname, plist in q1_tasks.items():
        recs = evaluate_prompts_qwen(model, tok, plist)
        q1_recs[tname] = recs
        summ = summarize_task_records(recs)
        gate = check_qualification_gate(summ) if summ.get("n_pairs", 0) > 0 else {"passed": False}
        q1_summaries[tname] = {**summ, "gate": gate}
        print(
            f"  {tname:22s}: 2c={summ['two_choice_acc']:.1%} top1={summ['full_top1_acc']:.1%} "
            f"rev={summ['reversal_pair_acc']:.1%} ({summ['pairs_both_correct']}/{summ['n_pairs']})"
        )

    # 5 core tasks with clean calibration / challenge splits
    core_cal = {
        "picture_agreement": [p for p in pic_all if p.metadata["regime"] == "regular" and p.split == "calibration"][:24],
        "an_agreement": [p for p in an_all if p.split == "calibration"][:24],
        "copying": [p for p in copying_all if p.split == "calibration"][:24],
        "role_2x_role_question": [p for p in role_bundle["cells"]["2x_role_question"] if p.split == "calibration"][:24],
        "multiplication": [p for p in arith_all["multiplication"] if p.split == "calibration"][:12],
    }
    core_test = {
        "picture_agreement": [p for p in pic_all if p.metadata["regime"] == "regular" and p.split == "challenge"][:24],
        "an_agreement": [p for p in an_all if p.split == "challenge"][:24],
        "copying": [p for p in copying_all if p.split == "challenge"][:24],
        "role_2x_role_question": [p for p in role_bundle["cells"]["2x_role_question"] if p.split == "challenge"][:24],
        "multiplication": [p for p in arith_all["multiplication"] if p.split == "challenge"][:12],
    }

    # Pack all 108 challenge items into 2 left-padded batches for fast evaluation
    all_test_items: list[PromptItem] = []
    test_slices: dict[str, slice] = {}
    off = 0
    for tname, plist in core_test.items():
        all_test_items.extend(plist)
        test_slices[tname] = slice(off, off + len(plist))
        off += len(plist)

    b1_ids, b1_mask = left_pad_prompts(all_test_items[:54], pad_id)
    b2_ids, b2_mask = left_pad_prompts(all_test_items[54:], pad_id)
    b1_ids, b1_mask = b1_ids.to(device), b1_mask.to(device)
    b2_ids, b2_mask = b2_ids.to(device), b2_mask.to(device)
    tgt_t = torch.tensor([p.target_id for p in all_test_items], dtype=torch.long, device=device)
    alt_t = torch.tensor([p.alt_id for p in all_test_items], dtype=torch.long, device=device)
    row_t = torch.arange(len(all_test_items), device=device)

    @torch.no_grad()
    def eval_core_test_means() -> dict[str, float]:
        l1 = model(input_ids=b1_ids, attention_mask=b1_mask, use_cache=False).logits[:, -1, :].float()
        l2 = model(input_ids=b2_ids, attention_mask=b2_mask, use_cache=False).logits[:, -1, :].float()
        lg = torch.cat([l1, l2], dim=0)
        margins = lg[row_t, tgt_t] - lg[row_t, alt_t]
        return {tname: float(margins[sl].mean().item()) for tname, sl in test_slices.items()}

    clean_test_means = eval_core_test_means()

    # === Layer-17 Attribution on Calibration Splits ONLY ===
    print("\n=== Discovering Layer-17 Groups on Calibration Prompts ===")
    attrs_by_task: dict[str, dict[str, torch.Tensor]] = {}
    for tname, plist in core_cal.items():
        batches = []
        for s in range(0, len(plist), 8):
            ch = plist[s : s + 8]
            ids_b, mask_b = left_pad_prompts(ch, pad_id)
            tgts = torch.tensor([p.target_id for p in ch], dtype=torch.long)
            alts = torch.tensor([p.alt_id for p in ch], dtype=torch.long)
            batches.append((ids_b, mask_b, tgts, alts))
        attrs_by_task[tname] = attribute_qwen_layer17(model, u_cpu, v_cpu, batches, layer_idx=17)
        print(
            f"  Attributed {tname:22s}: max ASPD={float(attrs_by_task[tname]['aspd_oproj'].max()):.4f}, "
            f"max o_proj={float(attrs_by_task[tname]['native_oproj'].max()):.4f}, "
            f"max MLP={float(attrs_by_task[tname]['native_mlp'].max()):.4f}"
        )

    # === Exp Q2: Same-Model Selectivity at Matched Rank & Matched Frobenius Norm + Cross-Head Bleed ===
    print("\n=== Exp Q2: Selectivity & Collateral Drift (Matched Rank vs. Matched ||ΔW||_F) ===")
    o_proj_mod = model.model.layers[17].self_attn.o_proj
    down_proj_mod = model.model.layers[17].mlp.down_proj

    ranked_indices: dict[tuple[str, str], list[int]] = {}
    for tname, ad in attrs_by_task.items():
        for rep in ("aspd_oproj", "native_oproj", "native_mlp"):
            order = torch.argsort(ad[rep], descending=True)[:32].tolist()
            ranked_indices[(rep, tname)] = order

    selectivity_rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(20261217)

    for tname in core_test:
        for k in (8, 16, 32):
            # Reference Frobenius norm from ASPD rank-k edit on this task
            aspd_idxs = ranked_indices[("aspd_oproj", tname)][:k]
            aspd_fro = float(compute_aspd_delta(u_cpu, v_cpu, aspd_idxs).norm().item())

            configs = [
                ("learned_aspd_oproj", "natural", None, aspd_idxs),
                ("native_oproj_cols", "natural", None, ranked_indices[("native_oproj", tname)][:k]),
                ("native_mlp_neurons", "natural", None, ranked_indices[("native_mlp", tname)][:k]),
                ("native_oproj_cols", "norm_matched", aspd_fro, ranked_indices[("native_oproj", tname)][:k]),
                ("native_mlp_neurons", "norm_matched", aspd_fro, ranked_indices[("native_mlp", tname)][:k]),
            ]
            if k == 16:
                rand_cols = rng.choice(4096, size=16, replace=False).tolist()
                configs.append(("random_oproj_ctrl", "norm_matched", aspd_fro, rand_cols))

            for rep_name, norm_mode, fro_tgt, idxs in configs:
                if rep_name == "learned_aspd_oproj":
                    ctx = apply_qwen_aspd_edit(model, u_cpu, v_cpu, idxs, alpha=1.0, target_fro_norm=fro_tgt)
                elif rep_name in ("native_oproj_cols", "random_oproj_ctrl"):
                    ctx = apply_qwen_native_column_edit(model, "oproj", idxs, alpha=1.0, target_fro_norm=fro_tgt)
                else:
                    ctx = apply_qwen_native_column_edit(model, "mlp_down", idxs, alpha=1.0, target_fro_norm=fro_tgt)

                with ctx:
                    m = eval_core_test_means()
                deltas = {tt: m[tt] - clean_test_means[tt] for tt in core_test}
                on_tgt = deltas[tname]
                off_abs = float(np.mean([abs(deltas[tt]) for tt in core_test if tt != tname]))
                selectivity = abs(on_tgt) / max(off_abs, 1e-4)

                selectivity_rows.append(
                    {
                        "target_task": tname,
                        "representation": rep_name,
                        "norm_mode": norm_mode,
                        "k": k,
                        "fro_norm": aspd_fro if fro_tgt is not None or rep_name == "learned_aspd_oproj" else (
                            float(get_native_column_delta(o_proj_mod if "oproj" in rep_name else down_proj_mod, idxs).norm().item())
                        ),
                        "on_target_delta": on_tgt,
                        "mean_off_target_abs_delta": off_abs,
                        "selectivity_ratio": selectivity,
                        "all_task_deltas": deltas,
                    }
                )

    # Summarize mean selectivity by (representation, norm_mode, k)
    for rep in ("learned_aspd_oproj", "native_oproj_cols", "native_mlp_neurons", "random_oproj_ctrl"):
        for nm in ("natural", "norm_matched"):
            sub = [r for r in selectivity_rows if r["representation"] == rep and r["norm_mode"] == nm and r["k"] == 16]
            if sub:
                print(
                    f"  k=16 {rep:20s} ({nm:12s}): mean|on|={np.mean([abs(r['on_target_delta']) for r in sub]):.4f}, "
                    f"mean_off={np.mean([r['mean_off_target_abs_delta'] for r in sub]):.4f}, "
                    f"selectivity={np.mean([r['selectivity_ratio'] for r in sub]):.2f}x"
                )

    # Cross-head bleed on Qwen3 Layer 17 (top head vs all 32 heads for k=16 ASPD on copying & role_2x)
    qwen_bleed: dict[str, Any] = {}
    for tname in ("copying", "role_2x_role_question"):
        idxs = ranked_indices[("aspd_oproj", tname)][:16]
        v_sub = v_cpu[:, idxs].reshape(32, 128, -1)
        head_energies = v_sub.norm(dim=(1, 2))
        top_head = int(torch.argmax(head_energies).item())

        with apply_qwen_aspd_edit(model, u_cpu, v_cpu, idxs, alpha=1.0, head_only=top_head):
            m_head = eval_core_test_means()
        with apply_qwen_aspd_edit(model, u_cpu, v_cpu, idxs, alpha=1.0, head_only=None):
            m_all = eval_core_test_means()

        qwen_bleed[tname] = {
            "top_head": top_head,
            "top_head_energy_share": float(head_energies[top_head] / head_energies.sum()),
            "head_only_on_target_delta": m_head[tname] - clean_test_means[tname],
            "all32_heads_on_target_delta": m_all[tname] - clean_test_means[tname],
            "extra_bleed_on_target": m_all[tname] - m_head[tname],
            "head_only_off_target_abs": float(np.mean([abs(m_head[tt] - clean_test_means[tt]) for tt in core_test if tt != tname])),
            "all32_off_target_abs": float(np.mean([abs(m_all[tt] - clean_test_means[tt]) for tt in core_test if tt != tname])),
        }
    print("  Qwen3 Layer-17 Cross-Head Bleed:", json.dumps(qwen_bleed, indent=2))

    # === Exp Q3: 90-Pair (30 per paradigm) Sealed Forecast Tournament ===
    print("\n=== Exp Q3: 90-Pair Native vs. ASPD Combined-Edit Sealed Tournament ===")
    # Build 10 groups per paradigm (5 tasks x 2 rank tiers: top 1..8 and top 9..16)
    task_list = list(core_test.keys())
    groups_by_rep: dict[str, dict[str, list[int]]] = {}
    for rep in ("aspd_oproj", "native_oproj", "native_mlp"):
        gmap: dict[str, list[int]] = {}
        for tname in task_list:
            order = ranked_indices[(rep, tname)]
            gmap[f"{tname}_t1"] = order[:8]
            gmap[f"{tname}_t2"] = order[8:16]
        groups_by_rep[rep] = gmap

    # Cache single-group deltas and Frobenius-normalized delta matrices for structural features
    single_deltas: dict[tuple[str, str, float, str], float] = {}
    delta_mats: dict[tuple[str, str], torch.Tensor] = {}

    for rep in ("aspd_oproj", "native_oproj", "native_mlp"):
        for gname, idxs in groups_by_rep[rep].items():
            if rep == "aspd_oproj":
                delta_mats[(rep, gname)] = compute_aspd_delta(u_cpu, v_cpu, idxs)
            elif rep == "native_oproj":
                delta_mats[(rep, gname)] = get_native_column_delta(o_proj_mod, idxs)
            else:
                delta_mats[(rep, gname)] = get_native_column_delta(down_proj_mod, idxs)

            for alpha in (0.5, 1.0):
                if rep == "aspd_oproj":
                    ctx = apply_qwen_aspd_edit(model, u_cpu, v_cpu, idxs, alpha=alpha)
                elif rep == "native_oproj":
                    ctx = apply_qwen_native_column_edit(model, "oproj", idxs, alpha=alpha)
                else:
                    ctx = apply_qwen_native_column_edit(model, "mlp_down", idxs, alpha=alpha)
                with ctx:
                    m = eval_core_test_means()
                for tt in core_test:
                    single_deltas[(rep, gname, alpha, tt)] = m[tt] - clean_test_means[tt]

    # Build 30 pairs per paradigm (15 train, 15 test -> 450 test rows total)
    all_pairs: list[dict[str, Any]] = []
    for rep in ("aspd_oproj", "native_oproj", "native_mlp"):
        gnames = list(groups_by_rep[rep].keys())
        cands = list(combinations(gnames, 2))
        # Prioritize same-task pairs first, then cross-task
        cands.sort(key=lambda ab: (0 if ab[0].rsplit("_", 1)[0] == ab[1].rsplit("_", 1)[0] else 1, ab[0], ab[1]))
        chosen = cands[:10] + [cands[i] for i in rng.choice(range(10, len(cands)), size=20, replace=False)]
        for p_idx, (ga, gb) in enumerate(chosen):
            all_pairs.append(
                {
                    "pair_id": f"{rep}_p{p_idx:02d}",
                    "rep": rep,
                    "split": "train" if p_idx % 2 == 0 else "test",
                    "ga": ga,
                    "gb": gb,
                }
            )

    def pair_subspace_features(rep: str, ga: str, gb: str, alpha: float, da: float, db: float) -> list[float]:
        sa = set(groups_by_rep[rep][ga])
        sb = set(groups_by_rep[rep][gb])
        shared = len(sa & sb)
        dw_a = delta_mats[(rep, ga)]
        dw_b = delta_mats[(rep, gb)]
        na = float(dw_a.norm().item())
        nb = float(dw_b.norm().item())
        fro_cos = float((dw_a * dw_b).sum().item()) / max(na * nb, 1e-8)
        same_task_src = float(ga.rsplit("_", 1)[0] == gb.rsplit("_", 1)[0])
        return [float(shared > 0), float(shared), fro_cos, abs(fro_cos), same_task_src, na * nb, alpha, da * db, abs(da) + abs(db)]

    def run_joint_edit(rep: str, ga: str, gb: str, alpha: float) -> dict[str, float]:
        merged = sorted(set(groups_by_rep[rep][ga]) | set(groups_by_rep[rep][gb]))
        if rep == "aspd_oproj":
            ctx = apply_qwen_aspd_edit(model, u_cpu, v_cpu, merged, alpha=alpha)
        elif rep == "native_oproj":
            ctx = apply_qwen_native_column_edit(model, "oproj", merged, alpha=alpha)
        else:
            ctx = apply_qwen_native_column_edit(model, "mlp_down", merged, alpha=alpha)
        with ctx:
            return eval_core_test_means()

    train_rows = []
    test_meta = []
    for p in all_pairs:
        rep, ga, gb = p["rep"], p["ga"], p["gb"]
        for alpha in (0.5, 1.0):
            if p["split"] == "train":
                m = run_joint_edit(rep, ga, gb, alpha)
                for tt in core_test:
                    da = single_deltas[(rep, ga, alpha, tt)]
                    db = single_deltas[(rep, gb, alpha, tt)]
                    dab = m[tt] - clean_test_means[tt]
                    train_rows.append(
                        {
                            "pair_id": p["pair_id"],
                            "rep": rep,
                            "task": tt,
                            "alpha": alpha,
                            "da": da,
                            "db": db,
                            "dab": dab,
                            "features": pair_subspace_features(rep, ga, gb, alpha, da, db),
                        }
                    )
            else:
                for tt in core_test:
                    da = single_deltas[(rep, ga, alpha, tt)]
                    db = single_deltas[(rep, gb, alpha, tt)]
                    test_meta.append(
                        {
                            "pair_id": p["pair_id"],
                            "rep": rep,
                            "ga": ga,
                            "gb": gb,
                            "task": tt,
                            "alpha": alpha,
                            "da": da,
                            "db": db,
                            "features": pair_subspace_features(rep, ga, gb, alpha, da, db),
                        }
                    )

    # Fit per-(rep, task) RidgeInteractionModel
    struct_models: dict[tuple[str, str], RidgeInteractionModel] = {}
    shuf_models: dict[tuple[str, str], RidgeInteractionModel] = {}
    for rep in ("aspd_oproj", "native_oproj", "native_mlp"):
        for tt in core_test:
            sub = [r for r in train_rows if r["rep"] == rep and r["task"] == tt]
            x_tr = np.array([r["features"] for r in sub], dtype=np.float64)
            da_tr = np.array([r["da"] for r in sub], dtype=np.float64)
            db_tr = np.array([r["db"] for r in sub], dtype=np.float64)
            dab_tr = np.array([r["dab"] for r in sub], dtype=np.float64)
            struct_models[(rep, tt)] = RidgeInteractionModel.fit(x_tr, da_tr, db_tr, dab_tr, l2_reg=8.0)
            perm = rng.permutation(len(x_tr))
            shuf_models[(rep, tt)] = RidgeInteractionModel.fit(x_tr[perm], da_tr, db_tr, dab_tr, l2_reg=8.0)

    forecast_records = []
    for item in test_meta:
        key = (item["rep"], item["task"])
        x_te = np.array([item["features"]], dtype=np.float64)
        da_te = np.array([item["da"]], dtype=np.float64)
        db_te = np.array([item["db"]], dtype=np.float64)
        p_s, lo_s, hi_s = struct_models[key].predict(x_te, da_te, db_te)
        p_sh, lo_sh, hi_sh = shuf_models[key].predict(x_te, da_te, db_te)
        add_v = float(item["da"] + item["db"])
        forecast_records.append(
            {
                "pair_id": item["pair_id"],
                "rep": item["rep"],
                "task": item["task"],
                "alpha": item["alpha"],
                "predictions": {
                    "additive": {"mean": add_v, "ci_low": add_v - 0.10, "ci_high": add_v + 0.10},
                    "subspace_structural": {"mean": float(p_s[0]), "ci_low": float(lo_s[0]), "ci_high": float(hi_s[0])},
                    "shuffled_control": {"mean": float(p_sh[0]), "ci_low": float(lo_sh[0]), "ci_high": float(hi_sh[0])},
                },
            }
        )

    sealed_path = freeze_forecasts(
        "qwen3_native_vs_aspd",
        forecast_records,
        FORECASTS_DIR,
        metadata={"n_train_rows": len(train_rows), "n_test_rows": len(test_meta)},
    )

    observed: dict[tuple[str, str, float], dict[str, float]] = {}
    all_pair_rows = [
        {
            "pair_id": r["pair_id"],
            "rep": r["rep"],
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

    test_by_pa: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for item in test_meta:
        test_by_pa[(item["pair_id"], item["alpha"])].append(item)

    for (pid, alpha), items in test_by_pa.items():
        first = items[0]
        m = run_joint_edit(first["rep"], first["ga"], first["gb"], alpha)
        for item in items:
            tt = item["task"]
            dab = m[tt] - clean_test_means[tt]
            da, db = item["da"], item["db"]
            observed[(pid, tt, alpha)] = {"delta_a": da, "delta_b": db, "delta_ab": dab}
            all_pair_rows.append(
                {
                    "pair_id": pid,
                    "rep": item["rep"],
                    "split": "test",
                    "task": tt,
                    "alpha": alpha,
                    "delta_a": da,
                    "delta_b": db,
                    "delta_ab": dab,
                    "nonadditivity": dab - (da + db),
                }
            )

    overall_scores = score_forecasts(
        sealed_path,
        observed,
        ["additive", "subspace_structural", "shuffled_control"],
        nonadd_tau=0.05,
    )
    by_rep_scores = {}
    for rep in ("aspd_oproj", "native_oproj", "native_mlp"):
        obs_rep = {k: v for k, v in observed.items() if k[0].startswith(rep)}
        by_rep_scores[rep] = score_forecasts(
            sealed_path,
            obs_rep,
            ["additive", "subspace_structural", "shuffled_control"],
            nonadd_tau=0.05,
        )

    print("  Qwen3 Overall Tournament:", json.dumps(overall_scores["models"], indent=2))
    for rep, sc in by_rep_scores.items():
        print(f"  [{rep}] models:", json.dumps(sc["models"], indent=2))

    out_path = out_dir / "qwen3_native_vs_aspd.json"
    out_path.write_text(
        json.dumps(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "model_repo": "Qwen/Qwen3-8B",
                "aspd_checkpoint": "tueminh/wfd-runs:aspd/qwen3_aspd/model_500000.pth",
                "exp_q1_competence_and_2x2": q1_summaries,
                "exp_q2_selectivity": selectivity_rows,
                "exp_q2_cross_head_bleed": qwen_bleed,
                "exp_q3_sealed_forecast_path": str(sealed_path),
                "exp_q3_overall_tournament": overall_scores,
                "exp_q3_by_rep_tournament": by_rep_scores,
                "exp_q3_pair_rows": all_pair_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved Qwen3 Native vs. ASPD results -> {out_path}")

    del model, u_cpu, v_cpu
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
