"""Goodfire Llama-3.1-8B Neuron Communities (Nov 12, 2026) fetcher and Phase 1 auditor."""

from __future__ import annotations

import gzip
import hashlib
import json
import urllib.request
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

GOODFIRE_BASE_URL = "https://static.goodfire.ai/neuron-communities/2026-11-12-4c7e9dd"

# Paper anchor communities (31 total neurons in their tested spans: 6 + 9 + 9 + 7)
# plus overlapping plural & arithmetic/retrieval groups for targeted validation.
ANCHOR_COMMUNITY_IDS: tuple[str, ...] = (
    "217996",  # Agreement: 'an' -> vowel-initial next word (6n in main_span)
    "205874",  # Detect the plural '-s' ending: L0..L6 (9n in paper lattice-plural)
    "187321",  # Choose 'are' / 'is' / 'were' after 'there' (9n)
    "180900",  # Copy the title term from earlier in the document (7n)
    "228121",  # Detect the plural '-s' ending (pre-inspected ID, overlaps 152262)
    "152262",  # Detect the plural '-s' ending (5n, overlaps 228121)
    "225483",  # Choose 'are' / 'is' / 'were' after 'there' (larger span)
    "224838",  # Agreement: 'an' -> vowel-initial next word
    "224555",  # Copy the segment name ('AB', 'PQ', 'xy')
    "205139",  # Compute the next number in a multiplication table
    "216313",  # Compute the result number
    "229536",  # Compute the next term after '+' / '-' in a formula
    "223281",  # Choose 'st' / 'nd' / 'rd' / 'th' after a number
)

# Goodfire paper cutoffs (Section 3)
TAU_NEC = 0.7
TAU_SUFF = 0.2
TAU_LAYER_NEC = 0.7

# Category slots for 100-group stratified sample (16 base + 1 extra for 4 largest classes)
CATEGORY_SLOTS: dict[str, int] = {
    "calibration": 17,  # Token suppression
    "lexical": 17,      # Common phrases
    "formatting": 17,   # Formatting
    "grammar": 17,      # Grammar
    "topic": 16,        # Topic
    "retrieval": 16,    # Retrieval and computation
}


def _fetch_json_gz_aware(url: str, timeout: int = 30) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "MappingAI/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return json.loads(raw.decode("utf-8"))


def fetch_goodfire_index(cache_dir: Path, force: bool = False) -> dict[str, Any]:
    """Fetch and cache the Goodfire Nov 12, 2026 explorer index.json (1,941 communities)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / "index.json"
    if path.exists() and not force:
        return json.loads(path.read_text(encoding="utf-8"))
    data = _fetch_json_gz_aware(f"{GOODFIRE_BASE_URL}/index.json")
    path.write_text(json.dumps(data), encoding="utf-8")
    return data


def fetch_community_detail(
    community_id: str | int,
    cache_dir: Path,
    force: bool = False,
) -> dict[str, Any]:
    """Fetch and cache an individual community JSON card."""
    cid = str(community_id)
    comm_dir = cache_dir / "communities"
    comm_dir.mkdir(parents=True, exist_ok=True)
    path = comm_dir / f"{cid}.json"
    if path.exists() and not force:
        return json.loads(path.read_text(encoding="utf-8"))
    data = _fetch_json_gz_aware(f"{GOODFIRE_BASE_URL}/communities/{cid}.json")
    path.write_text(json.dumps(data), encoding="utf-8")
    return data


def select_phase1_panel(
    index_data: dict[str, Any],
    seed_salt: str = "mapping-model-behavior-phase1-v1",
    flagged_preinspected: tuple[str, ...] = ("228121",),
) -> list[dict[str, Any]]:
    """Deterministically sample 100 communities stratified across Goodfire's 6 classes."""
    by_class: dict[str, list[dict[str, Any]]] = {k: [] for k in CATEGORY_SLOTS}
    for entry in index_data["communities"]:
        cls = entry["class"]
        if cls in by_class:
            by_class[cls].append(entry)

    selected: list[dict[str, Any]] = []
    flagged_set = set(flagged_preinspected)
    for cls, n_slots in CATEGORY_SLOTS.items():
        ranked = sorted(
            by_class[cls],
            key=lambda e: hashlib.sha256(f"{seed_salt}:{e['id']}".encode("utf-8")).hexdigest(),
        )
        for rank_idx, entry in enumerate(ranked[:n_slots]):
            rec = dict(entry)
            rec["sample_rank_in_class"] = rank_idx
            rec["hash_salt"] = seed_salt
            rec["pre_inspected_flag"] = str(entry["id"]) in flagged_set
            selected.append(rec)
    return selected


def extract_neuron_sets(detail_json: dict[str, Any]) -> dict[str, list[tuple[int, int]]]:
    """Return both displayed-span neurons and full-community neuron coordinates."""
    span_layers = set(detail_json.get("main_span", {}).get("layers", []))
    full = sorted({(int(n["layer"]), int(n["idx"])) for n in detail_json.get("neurons", [])})
    displayed = sorted({(l, idx) for (l, idx) in full if l in span_layers})
    return {
        "displayed_neurons": displayed,
        "full_neurons": full,
    }


def span_filtered_neurons(
    detail_json: dict[str, Any],
    layer_min: int,
    layer_max: int,
) -> list[tuple[int, int]]:
    """Return sorted (layer, idx) coordinates filtered to [layer_min, layer_max]."""
    return sorted(
        {
            (int(n["layer"]), int(n["idx"]))
            for n in detail_json.get("neurons", [])
            if layer_min <= int(n["layer"]) <= layer_max
        }
    )


def _passes_goodfire_cutoffs(example: dict[str, Any], tol: float = 1e-6) -> bool:
    """Check whether a released example record meets tau_nec>=0.7, tau_suff<=0.2, tau_layer>=0.7."""
    # Goodfire JSON stores example-level kl or base/ablated or community-level tests; inspect both.
    if all(k in example for k in ("nec", "suff", "layer_nec")):
        return (
            float(example["nec"]) >= TAU_NEC - tol
            and float(example["suff"]) <= TAU_SUFF + tol
            and float(example["layer_nec"]) >= TAU_LAYER_NEC - tol
        )
    return True


def audit_panel(
    panel_details: list[dict[str, Any]],
    index_data: dict[str, Any],
    n_layers: int = 32,
) -> dict[str, Any]:
    """Audit coordinates, 4,950 pairwise overlaps, layer density, and released examples."""
    catalog_counts = Counter(c["class"] for c in index_data["communities"])
    total_catalog = len(index_data["communities"])
    class_weights = {cls: count / total_catalog for cls, count in catalog_counts.items()}

    panel_counts = Counter(d["class"] for d in panel_details)

    coord_records: list[dict[str, Any]] = []
    disp_sets: dict[str, set[tuple[int, int]]] = {}
    full_sets: dict[str, set[tuple[int, int]]] = {}
    n_displayed_smaller = 0

    # Layer usage matrix: class -> length n_layers count of groups using layer
    layer_counts_by_class: dict[str, list[int]] = {cls: [0] * n_layers for cls in CATEGORY_SLOTS}

    example_top1_changes_by_class: dict[str, list[float]] = {cls: [] for cls in CATEGORY_SLOTS}
    total_examples = 0
    distinct_prompts: set[str] = set()

    for d in panel_details:
        cid = str(d["id"])
        cls = d["class"]
        sets = extract_neuron_sets(d)
        disp = set(sets["displayed_neurons"])
        full = set(sets["full_neurons"])
        disp_sets[cid] = disp
        full_sets[cid] = full
        if len(disp) < len(full):
            n_displayed_smaller += 1

        layers_used = {l for (l, _) in disp}
        for l in layers_used:
            if 0 <= l < n_layers:
                layer_counts_by_class[cls][l] += 1

        prompts = d.get("prompts", [])
        tokens_vocab = d.get("tokens", [])
        changed_flags: list[float] = []
        cutoff_pass_flags: list[float] = []
        for p in prompts:
            total_examples += 1
            if isinstance(p, dict):
                txt = p.get("t") or p.get("prompt") or p.get("text") or ""
                if txt:
                    distinct_prompts.add(txt)
                # compact-v2 schema: n=nec, s=suff, l=layer_nec, b=[[tok_idx, p],...], a=[[tok_idx, p],...]
                if all(k in p for k in ("n", "s", "l")):
                    passes = (
                        float(p["n"]) >= TAU_NEC - 1e-6
                        and float(p["s"]) <= TAU_SUFF + 1e-6
                        and float(p["l"]) >= TAU_LAYER_NEC - 1e-6
                    )
                    cutoff_pass_flags.append(float(passes))
                if isinstance(p.get("b"), list) and isinstance(p.get("a"), list) and p["b"] and p["a"]:
                    b_idx = p["b"][0][0]
                    a_idx = p["a"][0][0]
                    b_tok = tokens_vocab[b_idx] if b_idx < len(tokens_vocab) else b_idx
                    a_tok = tokens_vocab[a_idx] if a_idx < len(tokens_vocab) else a_idx
                    changed_flags.append(float(b_tok != a_tok))
                else:
                    base_tok = p.get("base", {}).get("tok") if isinstance(p.get("base"), dict) else p.get("base_tok")
                    abl_tok = p.get("ablated", {}).get("tok") if isinstance(p.get("ablated"), dict) else p.get("ablated_tok")
                    if base_tok is not None and abl_tok is not None:
                        changed_flags.append(float(base_tok != abl_tok))
        if changed_flags:
            example_top1_changes_by_class[cls].append(sum(changed_flags) / len(changed_flags))

        coord_records.append(
            {
                "id": cid,
                "name": d["name"],
                "class": cls,
                "n_displayed": len(disp),
                "n_full": len(full),
                "displayed_layers": sorted(layers_used),
                "n_examples": len(prompts),
                "example_cutoff_pass_rate": (
                    sum(cutoff_pass_flags) / len(cutoff_pass_flags) if cutoff_pass_flags else None
                ),
                "top1_change_rate": (
                    sum(changed_flags) / len(changed_flags) if changed_flags else None
                ),
            }
        )

    # All C(N, 2) = 4,950 pairwise coordinate intersections
    cids = [str(d["id"]) for d in panel_details]
    displayed_overlaps: list[dict[str, Any]] = []
    full_overlaps: list[dict[str, Any]] = []
    n_pairs = 0
    for a, b in combinations(cids, 2):
        n_pairs += 1
        inter_d = disp_sets[a] & disp_sets[b]
        if inter_d:
            union_d = disp_sets[a] | disp_sets[b]
            displayed_overlaps.append(
                {
                    "id_a": a,
                    "id_b": b,
                    "shared_count": len(inter_d),
                    "union_count": len(union_d),
                    "jaccard": len(inter_d) / len(union_d),
                    "shared_coords": sorted(inter_d),
                }
            )
        inter_f = full_sets[a] & full_sets[b]
        if inter_f:
            union_f = full_sets[a] | full_sets[b]
            full_overlaps.append(
                {
                    "id_a": a,
                    "id_b": b,
                    "shared_count": len(inter_f),
                    "union_count": len(union_f),
                    "jaccard": len(inter_f) / len(union_f),
                    "shared_coords": sorted(inter_f),
                }
            )

    displayed_overlaps.sort(key=lambda r: (-r["shared_count"], -r["jaccard"]))
    full_overlaps.sort(key=lambda r: (-r["shared_count"], -r["jaccard"]))

    # Equal-group vs catalog-weighted example top-1 change rate
    all_group_rates = [r for rates in example_top1_changes_by_class.values() for r in rates]
    equal_top1_change = sum(all_group_rates) / len(all_group_rates) if all_group_rates else 0.0
    catalog_weighted_top1_change = sum(
        class_weights[cls] * (sum(rates) / len(rates))
        for cls, rates in example_top1_changes_by_class.items()
        if rates
    )

    layer_share_by_class = {
        cls: [cnt / max(1, panel_counts[cls]) for cnt in counts]
        for cls, counts in layer_counts_by_class.items()
    }

    distinct_disp_neurons = set().union(*disp_sets.values()) if disp_sets else set()
    distinct_full_neurons = set().union(*full_sets.values()) if full_sets else set()

    return {
        "n_catalog_total": total_catalog,
        "catalog_class_counts": dict(catalog_counts),
        "catalog_class_shares": class_weights,
        "n_panel_groups": len(panel_details),
        "panel_class_counts": dict(panel_counts),
        "n_distinct_displayed_neurons": len(distinct_disp_neurons),
        "n_distinct_full_neurons": len(distinct_full_neurons),
        "n_groups_displayed_smaller_than_full": n_displayed_smaller,
        "n_pairs_checked": n_pairs,
        "displayed_overlaps": displayed_overlaps,
        "full_overlaps": full_overlaps,
        "total_released_examples_in_panel": total_examples,
        "n_distinct_prompt_strings": len(distinct_prompts),
        "example_top1_change_equal_group_avg": equal_top1_change,
        "example_top1_change_catalog_weighted_avg": catalog_weighted_top1_change,
        "layer_counts_by_class": layer_counts_by_class,
        "layer_share_by_class": layer_share_by_class,
        "groups": coord_records,
    }
