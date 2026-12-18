"""Strictly disjoint fresh prompt bank for pre-registered Arms 10-12 (no overlap with Arms 1-9)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from transformers import PreTrainedTokenizerBase

from mapping_ai.tasks.prompts import (
    PromptItem,
    _tokenize_prompt,
    find_token_indices_for_char_span,
    single_token_id,
)

# Fresh single-token name pairs (disjoint from prompts.py CANDIDATE_NAME_PAIRS and demo names Bob/Dan/Tom/Ben/Alan/Hal/Gus/Ned/Ike)
FRESH_NAME_PAIRS: list[tuple[str, str]] = [
    ("Scott", "Chris"),
    ("Victor", "Walter"),
    ("Arthur", "Albert"),
    ("Craig", "Bruce"),
    ("Sean", "Keith"),
    ("Roger", "Terry"),
    ("Gary", "Larry"),
    ("Stephen", "Andrew"),
    ("Raymond", "Gregory"),
    ("Joshua", "Dennis"),
    ("Jerry", "Tyler"),
    ("Aaron", "Nathan"),
    ("Douglas", "Kyle"),
    ("Noah", "Ethan"),
    ("Jeremy", "Austin"),
    ("Diana", "Ruth"),
    ("Sharon", "Michelle"),
    ("Cynthia", "Angela"),
    ("Rebecca", "Virginia"),
    ("Martha", "Amanda"),
    ("Carolyn", "Christine"),
    ("Marie", "Janet"),
    ("Catherine", "Frances"),
    ("Gloria", "Evelyn"),
    ("Teresa", "Doris"),
    ("Jean", "Cheryl"),
    ("Carl", "Roy"),
    ("Philip", "Louis"),
    ("Russell", "Bobby"),
    ("Harry", "Vincent"),
    ("Martin", "Ernest"),
]

FRESH_DEMO_NAME_PAIRS: list[tuple[str, str]] = [("Hal", "Gus"), ("Ned", "Ike")]
FRESH_PLACES: list[str] = ["harbor", "museum", "garden", "bakery", "clinic", "hotel"]
FRESH_OBJECTS: list[str] = ["map", "folder", "badge", "camera", "parcel", "watch"]

# Fresh regular (sg, pl) noun pairs disjoint from REGULAR_NOUN_PAIRS and all 2-shot demo nouns
FRESH_REGULAR_NOUN_PAIRS: list[tuple[str, str]] = [
    ("ship", "ships"),
    ("plane", "planes"),
    ("truck", "trucks"),
    ("bike", "bikes"),
    ("wall", "walls"),
    ("floor", "floors"),
    ("roof", "roofs"),
    ("gate", "gates"),
    ("path", "paths"),
    ("road", "roads"),
    ("hill", "hills"),
    ("lake", "lakes"),
    ("farm", "farms"),
    ("shop", "shops"),
    ("bank", "banks"),
    ("coat", "coats"),
    ("boot", "boots"),
    ("glove", "gloves"),
    ("belt", "belts"),
    ("bowl", "bowls"),
    ("pot", "pots"),
    ("pan", "pans"),
    ("jar", "jars"),
    ("note", "notes"),
    ("page", "pages"),
    ("line", "lines"),
    ("word", "words"),
    ("song", "songs"),
    ("game", "games"),
    ("film", "films"),
    ("show", "shows"),
    ("gift", "gifts"),
    ("prize", "prizes"),
    ("bill", "bills"),
    ("seed", "seeds"),
    ("root", "roots"),
    ("rope", "ropes"),
    ("chain", "chains"),
    ("wire", "wires"),
    ("pipe", "pipes"),
    ("brick", "bricks"),
    ("tile", "tiles"),
    ("beam", "beams"),
    ("post", "posts"),
]

# Fresh consonant vs vowel-initial noun pairs (disjoint from prompts.py an_agreement word_pairs)
FRESH_AN_WORD_PAIRS: list[tuple[str, str]] = [
    ("ship", "airport"),
    ("truck", "oven"),
    ("phone", "ear"),
    ("coat", "arm"),
    ("plate", "egg"),
    ("stone", "owl"),
    ("train", "uncle"),
    ("clock", "ant"),
    ("bridge", "actor"),
    ("shirt", "angel"),
    ("cloud", "insect"),
    ("river", "organ"),
    ("window", "exit"),
    ("bottle", "item"),
    ("garden", "office"),
    ("ticket", "agent"),
    ("wallet", "image"),
    ("basket", "entry"),
    ("jacket", "award"),
    ("mirror", "error"),
    ("pillow", "album"),
    ("candle", "object"),
    ("hammer", "option"),
    ("pocket", "event"),
    ("ladder", "effort"),
    ("bucket", "answer"),
    ("ribbon", "issue"),
    ("blanket", "aspect"),
]

# Fresh multiplication reversal pairs (disjoint from all 12 prompts.py mul_pairs)
FRESH_MUL_PAIRS: list[tuple[int, int, int, int, int, int]] = [
    (2, 6, 12, 2, 9, 18),
    (3, 5, 15, 3, 8, 24),
    (3, 6, 18, 3, 9, 27),
    (4, 5, 20, 4, 8, 32),
    (5, 4, 20, 5, 8, 40),
    (6, 4, 24, 6, 5, 30),
    (6, 8, 48, 6, 3, 18),
    (7, 3, 21, 7, 4, 28),
    (7, 9, 63, 7, 2, 14),
    (8, 3, 24, 8, 4, 32),
    (8, 5, 40, 9, 3, 27),
    (9, 4, 36, 9, 6, 54),
    (9, 7, 63, 9, 8, 72),
    (11, 3, 33, 11, 5, 55),
]


def _resolve_fresh_mul(
    tokenizer: PreTrainedTokenizerBase,
    x: int,
    y: int,
    tgt: int,
    alt: int,
) -> tuple[str, str, int, str, int] | None:
    """Resolve multiplication prompt with fresh wording and single-token target/alt."""
    id_sp_t = single_token_id(tokenizer, " " + str(tgt))
    id_sp_a = single_token_id(tokenizer, " " + str(alt))
    if id_sp_t is not None and id_sp_a is not None:
        return f"Compute {x} x {y} =", " " + str(tgt), id_sp_t, " " + str(alt), id_sp_a
    id_raw_t = single_token_id(tokenizer, str(tgt))
    id_raw_a = single_token_id(tokenizer, str(alt))
    if id_raw_t is not None and id_raw_a is not None:
        return f"Compute {x} x {y} = ", str(tgt), id_raw_t, str(alt), id_raw_a
    return None


def build_fresh_picture_agreement_prompts(tokenizer: PreTrainedTokenizerBase) -> list[PromptItem]:
    is_id = single_token_id(tokenizer, " is")
    are_id = single_token_id(tokenizer, " are")
    assert is_id is not None and are_id is not None

    prompts: list[PromptItem] = []
    for p_idx, (sg_noun, pl_noun) in enumerate(FRESH_REGULAR_NOUN_PAIRS):
        if single_token_id(tokenizer, " " + sg_noun) is None or single_token_id(tokenizer, " " + pl_noun) is None:
            continue
        fam = f"fpic_{sg_noun}_{pl_noun}"
        split = "calibration" if p_idx < len(FRESH_REGULAR_NOUN_PAIRS) // 2 else "challenge"
        for ord_idx, (left_n, right_n, left_is_pl) in enumerate(
            [(sg_noun, pl_noun, False), (pl_noun, sg_noun, True)]
        ):
            for tmpl_name in ("panel_lines", "slot_inline"):
                pair_id = f"fpic_{p_idx}_{ord_idx}_{tmpl_name}"
                for side in ("left", "right"):
                    is_pl = left_is_pl if side == "left" else (not left_is_pl)
                    tgt, alt = (" are", " is") if is_pl else (" is", " are")
                    tgt_id, alt_id = (are_id, is_id) if is_pl else (is_id, are_id)
                    if tmpl_name == "panel_lines":
                        demo = (
                            "Panel L: drum. Panel R: flutes. In Panel L there is a drum.\n"
                            "Panel L: vase. Panel R: brushes. In Panel R there are brushes.\n"
                        )
                        p_l, mid, q_lbl = "Panel L: ", ". Panel R: ", ("Panel L" if side == "left" else "Panel R")
                        tail = f". In {q_lbl} there"
                    else:
                        demo = (
                            "Slot 1: tray. Slot 2: mugs. In Slot 2 there are mugs.\n"
                            "Slot 1: rack. Slot 2: hooks. In Slot 1 there is a rack.\n"
                        )
                        p_l, mid, q_lbl = "Slot 1: ", ". Slot 2: ", ("Slot 1" if side == "left" else "Slot 2")
                        tail = f". In {q_lbl} there"

                    full_text = demo + p_l + left_n + mid + right_n + tail
                    l_s = len(demo) + len(p_l)
                    l_e = l_s + len(left_n)
                    r_s = l_e + len(mid)
                    r_e = r_s + len(right_n)
                    ids_l, tok_l = find_token_indices_for_char_span(tokenizer, full_text, l_s, l_e)
                    _, tok_r = find_token_indices_for_char_span(tokenizer, full_text, r_s, r_e)
                    prompts.append(
                        PromptItem(
                            prompt_id=f"{pair_id}_{side}",
                            task="picture_agreement",
                            split=split,
                            family_id=fam,
                            pair_id=pair_id,
                            subgroup=f"fresh_{tmpl_name}_{'pl' if is_pl else 'sg'}",
                            text=full_text,
                            target_text=tgt,
                            alt_text=alt,
                            target_id=tgt_id,
                            alt_id=alt_id,
                            input_ids=ids_l,
                            early_cue_positions=sorted(set(tok_l + tok_r)),
                            metadata={"regime": "regular", "template": tmpl_name, "fresh": True},
                        )
                    )
    return prompts


def build_fresh_verb_agreement_prompts(tokenizer: PreTrainedTokenizerBase) -> list[PromptItem]:
    is_id = single_token_id(tokenizer, " is")
    are_id = single_token_id(tokenizer, " are")
    assert is_id is not None and are_id is not None

    prompts: list[PromptItem] = []
    for p_idx, (sg, pl) in enumerate(FRESH_REGULAR_NOUN_PAIRS[:30]):
        if single_token_id(tokenizer, " " + sg) is None or single_token_id(tokenizer, " " + pl) is None:
            continue
        fam = f"fverbagr_{sg}_{pl}"
        split = "calibration" if p_idx < 15 else "challenge"
        for t_idx, tmpl in enumerate(
            [
                "Every morning the {noun} near the stone wall",
                "Clearly the {noun} beside the wooden gate",
            ]
        ):
            pair_id = f"fva_{p_idx}_{t_idx}"
            for num, noun, tgt, tgt_id, alt, alt_id in [
                ("sg", sg, " is", is_id, " are", are_id),
                ("pl", pl, " are", are_id, " is", is_id),
            ]:
                txt = tmpl.format(noun=noun)
                prompts.append(
                    PromptItem(
                        prompt_id=f"{pair_id}_{num}",
                        task="verb_agreement",
                        split=split,
                        family_id=fam,
                        pair_id=pair_id,
                        subgroup=f"ftmpl{t_idx}_{num}",
                        text=txt,
                        target_text=tgt,
                        alt_text=alt,
                        target_id=tgt_id,
                        alt_id=alt_id,
                        input_ids=_tokenize_prompt(tokenizer, txt),
                        metadata={"fresh": True},
                    )
                )
    return prompts


def build_fresh_an_agreement_prompts(tokenizer: PreTrainedTokenizerBase) -> list[PromptItem]:
    prompts: list[PromptItem] = []
    for p_idx, (c_word, v_word) in enumerate(FRESH_AN_WORD_PAIRS):
        c_id = single_token_id(tokenizer, " " + c_word)
        v_id = single_token_id(tokenizer, " " + v_word)
        if c_id is None or v_id is None:
            continue
        fam = f"fan_{c_word}_{v_word}"
        split = "calibration" if p_idx < len(FRESH_AN_WORD_PAIRS) // 2 else "challenge"
        for t_idx, tmpl in enumerate(
            [
                "He reached for",
                "Inside the crate she spotted",
            ]
        ):
            pair_id = f"fan_post_{p_idx}_{t_idx}"
            for art, tgt, tgt_id, alt, alt_id in [
                ("an", " " + v_word, v_id, " " + c_word, c_id),
                ("a", " " + c_word, c_id, " " + v_word, v_id),
            ]:
                txt = f"{tmpl} {art}"
                prompts.append(
                    PromptItem(
                        prompt_id=f"{pair_id}_{art}",
                        task="an_agreement",
                        split=split,
                        family_id=fam,
                        pair_id=pair_id,
                        subgroup=f"farticle_{art}",
                        text=txt,
                        target_text=tgt,
                        alt_text=alt,
                        target_id=tgt_id,
                        alt_id=alt_id,
                        input_ids=_tokenize_prompt(tokenizer, txt),
                        metadata={"fresh": True},
                    )
                )
    return prompts


def _valid_fresh_names(tokenizer: PreTrainedTokenizerBase, max_pairs: int = 28) -> list[tuple[str, str, int, int]]:
    out: list[tuple[str, str, int, int]] = []
    for n1, n2 in FRESH_NAME_PAIRS:
        id1 = single_token_id(tokenizer, " " + n1)
        id2 = single_token_id(tokenizer, " " + n2)
        if id1 is not None and id2 is not None and id1 != id2:
            out.append((n1, n2, id1, id2))
        if len(out) >= max_pairs:
            break
    return out


def build_fresh_copying_prompts(tokenizer: PreTrainedTokenizerBase, max_pairs: int = 28) -> list[PromptItem]:
    valid = _valid_fresh_names(tokenizer, max_pairs=max_pairs)
    prompts: list[PromptItem] = []
    for p_idx, (n1, n2, id1, id2) in enumerate(valid):
        fam = f"fcopy_{n1}_{n2}"
        split = "calibration" if p_idx < len(valid) // 2 else "challenge"
        for ord_idx, (first, f_id, second, s_id) in enumerate([(n1, id1, n2, id2), (n2, id2, n1, id1)]):
            for tag_idx, (da, db) in enumerate(FRESH_DEMO_NAME_PAIRS):
                pair_id = f"fcopy_{p_idx}_{ord_idx}_{tag_idx}"
                for q_idx, (cue, d_ans, tgt, tgt_id, alt, alt_id) in enumerate(
                    [("first", da, first, f_id, second, s_id), ("second", db, second, s_id, first, f_id)]
                ):
                    txt = (
                        f"Items: {da}, {db}. Repeat {cue}: {d_ans}.\n"
                        f"Items: {first}, {second}. Repeat {cue}:"
                    )
                    prompts.append(
                        PromptItem(
                            prompt_id=f"{pair_id}_q{q_idx}",
                            task="copying",
                            split=split,
                            family_id=fam,
                            pair_id=pair_id,
                            subgroup=f"ftag_{tag_idx}_q{q_idx}",
                            text=txt,
                            target_text=" " + tgt,
                            alt_text=" " + alt,
                            target_id=tgt_id,
                            alt_id=alt_id,
                            input_ids=_tokenize_prompt(tokenizer, txt),
                            metadata={"fresh": True},
                        )
                    )
    return prompts


def build_fresh_role_2x_prompts(tokenizer: PreTrainedTokenizerBase, max_pairs: int = 28) -> list[PromptItem]:
    valid = _valid_fresh_names(tokenizer, max_pairs=max_pairs)
    prompts: list[PromptItem] = []
    for p_idx, (n1, n2, id1, id2) in enumerate(valid):
        fam = f"frole_{n1}_{n2}"
        place = FRESH_PLACES[p_idx % len(FRESH_PLACES)]
        obj = FRESH_OBJECTS[p_idx % len(FRESH_OBJECTS)]
        split = "calibration" if p_idx < len(valid) // 2 else "challenge"
        for ord_idx, (a_n, b_n, a_id, b_id) in enumerate([(n1, n2, id1, id2), (n2, n1, id2, id1)]):
            for voice in ("active", "passive"):
                if voice == "active":
                    story = f"Near the {place}, {a_n} and {b_n} spoke. {a_n} handed a {obj} to {b_n}."
                    giver, g_id, rec, r_id = a_n, a_id, b_n, b_id
                else:
                    story = f"Near the {place}, {a_n} and {b_n} spoke. {a_n} was handed a {obj} by {b_n}."
                    giver, g_id, rec, r_id = b_n, b_id, a_n, a_id
                pair_id = f"f2x_rq_{p_idx}_{ord_idx}_{voice}"
                for q_role, tgt, tgt_id, alt, alt_id in [
                    ("handed", giver, g_id, rec, r_id),
                    ("took", rec, r_id, giver, g_id),
                ]:
                    txt = f"{story} The one who {q_role} the {obj} was"
                    prompts.append(
                        PromptItem(
                            prompt_id=f"{pair_id}_{q_role}",
                            task="role_2x_question",
                            split=split,
                            family_id=fam,
                            pair_id=pair_id,
                            subgroup=f"f{voice}_{q_role}",
                            text=txt,
                            target_text=" " + tgt,
                            alt_text=" " + alt,
                            target_id=tgt_id,
                            alt_id=alt_id,
                            input_ids=_tokenize_prompt(tokenizer, txt),
                            metadata={"fresh": True, "voice": voice},
                        )
                    )
    return prompts


def build_fresh_multiplication_prompts(tokenizer: PreTrainedTokenizerBase) -> list[PromptItem]:
    prompts: list[PromptItem] = []
    for p_idx, (a1, b1, r1_v, a2, b2, r2_v) in enumerate(FRESH_MUL_PAIRS):
        r1 = _resolve_fresh_mul(tokenizer, a1, b1, r1_v, r2_v)
        r2 = _resolve_fresh_mul(tokenizer, a2, b2, r2_v, r1_v)
        if r1 is None or r2 is None:
            continue
        split = "calibration" if p_idx < len(FRESH_MUL_PAIRS) // 2 else "challenge"
        pair_id = f"fmul_{p_idx}"
        for k, (txt, tgt_s, tgt_id, alt_s, alt_id) in enumerate([r1, r2]):
            prompts.append(
                PromptItem(
                    prompt_id=f"{pair_id}_{k}",
                    task="multiplication",
                    split=split,
                    family_id=f"fmul_fam_{p_idx}",
                    pair_id=pair_id,
                    subgroup="fmul_table",
                    text=txt,
                    target_text=tgt_s,
                    alt_text=alt_s,
                    target_id=tgt_id,
                    alt_id=alt_id,
                    input_ids=_tokenize_prompt(tokenizer, txt),
                    metadata={"fresh": True},
                )
            )
    return prompts


def build_fresh_prereg_raw_tasks(tokenizer: PreTrainedTokenizerBase) -> dict[str, list[PromptItem]]:
    return {
        "picture_agreement": build_fresh_picture_agreement_prompts(tokenizer),
        "verb_agreement": build_fresh_verb_agreement_prompts(tokenizer),
        "an_agreement": build_fresh_an_agreement_prompts(tokenizer),
        "copying": build_fresh_copying_prompts(tokenizer, max_pairs=28),
        "role_2x_role_question": build_fresh_role_2x_prompts(tokenizer, max_pairs=28),
        "multiplication": build_fresh_multiplication_prompts(tokenizer),
    }


def _split_pairs_disjoint(
    prompts: list[PromptItem],
    sizes: tuple[int, ...],
) -> tuple[list[PromptItem], ...]:
    by_pair: dict[str, list[PromptItem]] = defaultdict(list)
    pair_order: list[str] = []
    for p in prompts:
        if p.pair_id not in by_pair:
            pair_order.append(p.pair_id)
        by_pair[p.pair_id].append(p)

    buckets: list[list[PromptItem]] = [[] for _ in sizes]
    for pid in pair_order:
        items = by_pair[pid]
        for b_idx, cap in enumerate(sizes):
            if len(buckets[b_idx]) + len(items) <= cap:
                buckets[b_idx].extend(items)
                break
        if all(len(buckets[i]) == sizes[i] for i in range(len(sizes))):
            break

    for b_idx, cap in enumerate(sizes):
        assert len(buckets[b_idx]) == cap, f"Fresh split bucket {b_idx} expected {cap}, got {len(buckets[b_idx])}"
    all_ids = [{p.prompt_id for p in b} for b in buckets]
    all_pids = [{p.pair_id for p in b} for b in buckets]
    for i in range(len(buckets)):
        for j in range(i + 1, len(buckets)):
            assert all_ids[i].isdisjoint(all_ids[j]), "Prompt ID overlap between fresh splits!"
            assert all_pids[i].isdisjoint(all_pids[j]), "Pair ID overlap between fresh splits!"
    return tuple(buckets)


def build_fresh_2way_splits(
    tokenizer: PreTrainedTokenizerBase,
) -> tuple[dict[str, list[PromptItem]], dict[str, list[PromptItem]]]:
    raw = build_fresh_prereg_raw_tasks(tokenizer)
    cal_tasks: dict[str, list[PromptItem]] = {}
    eval_tasks: dict[str, list[PromptItem]] = {}
    for tname, plist in raw.items():
        c, e = _split_pairs_disjoint(plist, (4, 20))
        cal_tasks[tname] = c
        eval_tasks[tname] = e
    return cal_tasks, eval_tasks


def build_fresh_3way_splits(
    tokenizer: PreTrainedTokenizerBase,
) -> tuple[dict[str, list[PromptItem]], dict[str, list[PromptItem]], dict[str, list[PromptItem]]]:
    raw = build_fresh_prereg_raw_tasks(tokenizer)
    fit_tasks: dict[str, list[PromptItem]] = {}
    cal_tasks: dict[str, list[PromptItem]] = {}
    eval_tasks: dict[str, list[PromptItem]] = {}
    for tname, plist in raw.items():
        if tname == "multiplication":
            c, e = _split_pairs_disjoint(plist, (4, 20))
            cal_tasks[tname] = c
            eval_tasks[tname] = e
        else:
            f, c, e = _split_pairs_disjoint(plist, (20, 4, 20))
            fit_tasks[tname] = f
            cal_tasks[tname] = c
            eval_tasks[tname] = e
    return fit_tasks, cal_tasks, eval_tasks


def assert_zero_overlap_with_prior_arms(
    tokenizer: PreTrainedTokenizerBase,
    old_texts: set[str],
) -> dict[str, int]:
    """Assert zero exact prompt text overlap between fresh Arms 10-12 and prior Arms 7-9."""
    c2, e2 = build_fresh_2way_splits(tokenizer)
    f3, c3, e3 = build_fresh_3way_splits(tokenizer)
    fresh_texts: set[str] = set()
    for d in (c2, e2, f3, c3, e3):
        for plist in d.values():
            for p in plist:
                fresh_texts.add(p.text)
    overlap = fresh_texts & old_texts
    assert len(overlap) == 0, f"Found {len(overlap)} overlapping prompt texts with prior arms: {list(overlap)[:3]}"
    return {
        "n_old_texts": len(old_texts),
        "n_fresh_texts": len(fresh_texts),
        "n_overlap": 0,
    }
