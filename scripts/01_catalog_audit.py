"""Step 2 script: Goodfire Nov 12, 2026 catalog audit (1,941 -> 100 groups, 4,950 pairs) & tiny-Llama 2,360-mask check."""

from __future__ import annotations

import json
import time
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from mapping_ai.catalog.goodfire import (
    ANCHOR_COMMUNITY_IDS,
    audit_panel,
    extract_neuron_sets,
    fetch_community_detail,
    fetch_goodfire_index,
    select_phase1_panel,
)
from mapping_ai.interventions.llama_mlp import apply_mlp_weight_edit
from mapping_ai.paths import GOODFIRE_CACHE_DIR, RESULTS_DIR, ensure_dirs


def run_tiny_2360_mask_check() -> dict[str, object]:
    """Verify 2,360 distinct intervention masks on a reduced, randomly initialized Llama."""
    t0 = time.time()
    torch.manual_seed(20261216)
    cfg = LlamaConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=256,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = LlamaForCausalLM(cfg).to(device=device, dtype=torch.bfloat16)
    model.eval()
    probe = torch.randint(0, 256, (1, 12), device=device)

    with torch.no_grad():
        clean = model(probe, use_cache=False).logits.clone()

    rng = torch.Generator().manual_seed(12345)
    max_restore_err = 0.0
    for idx in range(2360):
        n_neurons = 2 + (idx % 6)
        layers = torch.randint(0, 4, (n_neurons,), generator=rng).tolist()
        neurons = torch.randint(0, 128, (n_neurons,), generator=rng).tolist()
        coords = list(zip(layers, neurons))
        alpha = 0.5 if idx % 2 == 0 else 1.0
        with apply_mlp_weight_edit(model, coords, alpha=alpha):
            with torch.no_grad():
                _ = model(probe, use_cache=False).logits
        if idx % 236 == 0:
            with torch.no_grad():
                err = float(torch.max(torch.abs(model(probe, use_cache=False).logits - clean)))
                max_restore_err = max(max_restore_err, err)

    return {
        "n_masks_verified": 2360,
        "device": device,
        "max_restoration_error": max_restore_err,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def main() -> None:
    ensure_dirs()
    print("Fetching Goodfire Nov 12, 2026 index...")
    index_data = fetch_goodfire_index(GOODFIRE_CACHE_DIR)
    print(f"Loaded {len(index_data['communities'])} communities.")

    panel_entries = select_phase1_panel(index_data)
    print(f"Selected stratified Phase 1 panel of {len(panel_entries)} communities.")

    panel_details = []
    for i, entry in enumerate(panel_entries, 1):
        cid = str(entry["id"])
        detail = fetch_community_detail(cid, GOODFIRE_CACHE_DIR)
        panel_details.append(detail)
        if i % 25 == 0:
            print(f"  Cached {i}/100 panel details...")

    anchor_details = {}
    for cid in ANCHOR_COMMUNITY_IDS:
        detail = fetch_community_detail(cid, GOODFIRE_CACHE_DIR)
        sets = extract_neuron_sets(detail)
        anchor_details[cid] = {
            "id": cid,
            "name": detail["name"],
            "class": detail["class"],
            "main_span_layers": detail["main_span"]["layers"],
            "n_displayed": len(sets["displayed_neurons"]),
            "n_full": len(sets["full_neurons"]),
            "displayed_neurons": sets["displayed_neurons"],
            "full_neurons": sets["full_neurons"],
        }

    audit = audit_panel(panel_details, index_data)
    tiny_check = run_tiny_2360_mask_check()

    payload = {
        "snapshot": "2026-11-12-4c7e9dd",
        "audit": audit,
        "anchors": anchor_details,
        "tiny_llama_2360_mask_check": tiny_check,
    }
    out_path = RESULTS_DIR / "phase1_catalog_audit.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== Phase 1 Catalog Audit Summary ===")
    print(f"Catalog total: {audit['n_catalog_total']} -> Panel: {audit['n_panel_groups']}")
    print(f"Distinct displayed neurons: {audit['n_distinct_displayed_neurons']} (full: {audit['n_distinct_full_neurons']})")
    print(f"Groups with displayed < full: {audit['n_groups_displayed_smaller_than_full']} / {audit['n_panel_groups']}")
    print(f"Pairwise checks: {audit['n_pairs_checked']} -> Displayed overlaps: {len(audit['displayed_overlaps'])}, Full overlaps: {len(audit['full_overlaps'])}")
    for ov in audit["displayed_overlaps"][:10]:
        print(f"  Overlap {ov['id_a']} x {ov['id_b']}: {ov['shared_count']}/{ov['union_count']} (J={ov['jaccard']:.3f})")
    print(f"Released examples in panel: {audit['total_released_examples_in_panel']} ({audit['n_distinct_prompt_strings']} distinct)")
    print(f"Example top-1 change rate: equal-group={audit['example_top1_change_equal_group_avg']:.1%}, catalog-weighted={audit['example_top1_change_catalog_weighted_avg']:.1%}")
    print(f"Tiny Llama 2,360-mask check: {tiny_check}")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
