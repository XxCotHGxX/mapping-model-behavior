"""Token-verified prompt suites with exact char-span -> token-index mapping."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from transformers import PreTrainedTokenizerBase


@dataclass
class PromptItem:
    """Single prompt with single-token target/alternative IDs and exact cue token indices."""

    prompt_id: str
    task: str
    split: str
    family_id: str
    pair_id: str
    subgroup: str
    text: str
    target_text: str
    alt_text: str
    target_id: int
    alt_id: int
    input_ids: list[int]
    early_cue_positions: list[int] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def single_token_id(tokenizer: PreTrainedTokenizerBase, text: str) -> int | None:
    """Return token ID if `text` encodes to exactly 1 token (without special tokens), else None."""
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) == 1:
        return int(ids[0])
    return None


def find_token_indices_for_char_span(
    tokenizer: PreTrainedTokenizerBase,
    prompt_text: str,
    char_start: int,
    char_end: int,
) -> tuple[list[int], list[int]]:
    """Tokenize prompt_text and return (input_ids, token_indices overlapping [char_start, char_end))."""
    enc = tokenizer(prompt_text, return_offsets_mapping=True, add_special_tokens=True)
    input_ids = [int(t) for t in enc["input_ids"]]
    offsets = enc["offset_mapping"]
    matched: list[int] = []
    for tok_idx, (s, e) in enumerate(offsets):
        if s == e == 0 and tok_idx == 0 and input_ids[0] == getattr(tokenizer, "bos_token_id", -1):
            continue
        if e > char_start and s < char_end:
            matched.append(tok_idx)
    return input_ids, matched


def _tokenize_prompt(tokenizer: PreTrainedTokenizerBase, prompt_text: str) -> list[int]:
    return [int(t) for t in tokenizer.encode(prompt_text, add_special_tokens=True)]


# Verified common single-token names across GPT-2 and Llama-3.1 BPE
CANDIDATE_NAME_PAIRS: list[tuple[str, str]] = [
    ("Mary", "John"),
    ("Jane", "Mike"),
    ("Lucy", "Bill"),
    ("Grace", "Rose"),
    ("George", "Frank"),
    ("Anne", "Sam"),
    ("Claire", "Henry"),
    ("Amy", "Beth"),
    ("Robert", "Daniel"),
    ("Sarah", "David"),
    ("Laura", "Peter"),
    ("Emma", "Jack"),
    ("Alice", "Mark"),
    ("Helen", "Paul"),
    ("Rachel", "Tom"),
    ("Anna", "Luke"),
    ("Lisa", "Ben"),
    ("Kate", "Adam"),
    ("Susan", "Eric"),
    ("Emily", "Ryan"),
    ("Maria", "Alex"),
    ("Julia", "Nick"),
    ("Karen", "Matt"),
    ("Heather", "Clara"),
    ("Hannah", "Kevin"),
    ("Megan", "Brian"),
]

PLACES = ["store", "station", "library", "park", "office", "market"]
OBJECTS = ["drink", "ticket", "book", "letter", "key", "coin"]


def build_ioi_and_role_2x2_prompts(
    tokenizer: PreTrainedTokenizerBase,
    max_pairs: int = 24,
) -> dict[str, Any]:
    """Build 2x2 de-confounded Role-Tracking prompts:
    {1x mention vs 2x mention} x {prepositional completion vs explicit role question}.

    Each cell has 4 reversals per name pair -> up to 96 prompts / 48 pairs per cell (or 192 with 24 pairs).
    Wait: 24 pairs * 4 templates = 96 prompts (48 reversal pairs) or * 8 templates = 192 prompts (96 reversal pairs).
    We include 2 voice/order variants per pair -> 24 * 8 = 192 prompts (96 reversal pairs) per cell!
    """
    valid_pairs: list[tuple[str, str, int, int]] = []
    excluded: list[tuple[str, str]] = []
    for n1, n2 in CANDIDATE_NAME_PAIRS:
        id1 = single_token_id(tokenizer, " " + n1)
        id2 = single_token_id(tokenizer, " " + n2)
        if id1 is not None and id2 is not None and id1 != id2:
            valid_pairs.append((n1, n2, id1, id2))
        else:
            excluded.append((n1, n2))
        if len(valid_pairs) >= max_pairs:
            break

    cells: dict[str, list[PromptItem]] = {
        "1x_completion": [],
        "1x_role_question": [],
        "2x_completion": [],
        "2x_role_question": [],
    }

    for p_idx, (n1, n2, id1, id2) in enumerate(valid_pairs):
        fam = f"names_{n1}_{n2}"
        place = PLACES[p_idx % len(PLACES)]
        obj = OBJECTS[p_idx % len(OBJECTS)]
        split = "calibration" if p_idx < len(valid_pairs) // 2 else "challenge"

        # Two orders (A=n1,B=n2 and A=n2,B=n1) x two giver assignments -> 4 stories x 2 queries = 8 prompts/pair
        for order_idx, (a_name, b_name, a_id, b_id) in enumerate(
            [(n1, n2, id1, id2), (n2, n1, id2, id1)]
        ):
            # Cell 1: 1x mention (target mentioned once, distractor twice) + IOI completion
            for rev_idx, (giver, g_id, rec, r_id) in enumerate(
                [(a_name, a_id, b_name, b_id), (b_name, b_id, a_name, a_id)]
            ):
                pair_id = f"1x_comp_{p_idx}_{order_idx}"
                t_ioi = f"When {a_name} and {b_name} went to the {place}, {giver} gave a {obj} to"
                cells["1x_completion"].append(
                    PromptItem(
                        prompt_id=f"{pair_id}_r{rev_idx}",
                        task="role_1x_completion",
                        split=split,
                        family_id=fam,
                        pair_id=pair_id,
                        subgroup=f"order_{order_idx}_giver_{'A' if giver == a_name else 'B'}",
                        text=t_ioi,
                        target_text=" " + rec,
                        alt_text=" " + giver,
                        target_id=r_id,
                        alt_id=g_id,
                        input_ids=_tokenize_prompt(tokenizer, t_ioi),
                        metadata={"n_mentions_target": 1, "cue": "completion", "last_name": giver},
                    )
                )

            # Cell 2: 1x mention (both names appear once) + explicit role question
            for voice_idx, voice in enumerate(("active", "passive")):
                if voice == "active":
                    story = f"At the {place}, {a_name} gave a {obj} to {b_name}."
                    giver, g_id, rec, r_id = a_name, a_id, b_name, b_id
                    last_name = b_name
                else:
                    story = f"At the {place}, {a_name} was given a {obj} by {b_name}."
                    giver, g_id, rec, r_id = b_name, b_id, a_name, a_id
                    last_name = b_name

                pair_id = f"1x_rq_{p_idx}_{order_idx}_{voice}"
                for q_role, tgt, tgt_id, alt, alt_id in [
                    ("gave", giver, g_id, rec, r_id),
                    ("received", rec, r_id, giver, g_id),
                ]:
                    txt = f"{story} The person who {q_role} the {obj} was"
                    cells["1x_role_question"].append(
                        PromptItem(
                            prompt_id=f"{pair_id}_{q_role}",
                            task="role_1x_question",
                            split=split,
                            family_id=fam,
                            pair_id=pair_id,
                            subgroup=f"{voice}_{q_role}",
                            text=txt,
                            target_text=" " + tgt,
                            alt_text=" " + alt,
                            target_id=tgt_id,
                            alt_id=alt_id,
                            input_ids=_tokenize_prompt(tokenizer, txt),
                            metadata={
                                "n_mentions_target": 1,
                                "cue": "role_question",
                                "voice": voice,
                                "last_name": last_name,
                                "target_is_last_name": tgt == last_name,
                            },
                        )
                    )

            # Cells 3 & 4: 2x balanced mentions ("At the {place}, A and B met. ...")
            for voice_idx, voice in enumerate(("active", "passive")):
                if voice == "active":
                    story2 = f"At the {place}, {a_name} and {b_name} met. {a_name} gave a {obj} to {b_name}."
                    giver, g_id, rec, r_id = a_name, a_id, b_name, b_id
                    last_name = b_name
                else:
                    story2 = f"At the {place}, {a_name} and {b_name} met. {a_name} was given a {obj} by {b_name}."
                    giver, g_id, rec, r_id = b_name, b_id, a_name, a_id
                    last_name = b_name

                # Cell 3: 2x mentions + prepositional completion
                pair_id_c = f"2x_comp_{p_idx}_{order_idx}_{voice}"
                for q_prep, tgt, tgt_id, alt, alt_id in [
                    ("to", rec, r_id, giver, g_id),
                    ("from", giver, g_id, rec, r_id),
                ]:
                    cue_clause = (
                        f" Later, the {obj} belonged to"
                        if q_prep == "to"
                        else f" Later, the {obj} came from"
                    )
                    txt = story2 + cue_clause
                    cells["2x_completion"].append(
                        PromptItem(
                            prompt_id=f"{pair_id_c}_{q_prep}",
                            task="role_2x_completion",
                            split=split,
                            family_id=fam,
                            pair_id=pair_id_c,
                            subgroup=f"{voice}_{q_prep}",
                            text=txt,
                            target_text=" " + tgt,
                            alt_text=" " + alt,
                            target_id=tgt_id,
                            alt_id=alt_id,
                            input_ids=_tokenize_prompt(tokenizer, txt),
                            metadata={
                                "n_mentions_target": 2,
                                "cue": "completion",
                                "voice": voice,
                                "last_name": last_name,
                                "target_is_last_name": tgt == last_name,
                            },
                        )
                    )

                # Cell 4: 2x mentions + explicit role question (PDF 2 p. 2)
                pair_id_q = f"2x_rq_{p_idx}_{order_idx}_{voice}"
                for q_role, tgt, tgt_id, alt, alt_id in [
                    ("gave", giver, g_id, rec, r_id),
                    ("received", rec, r_id, giver, g_id),
                ]:
                    txt = f"{story2} The person who {q_role} the {obj} was"
                    cells["2x_role_question"].append(
                        PromptItem(
                            prompt_id=f"{pair_id_q}_{q_role}",
                            task="role_2x_question",
                            split=split,
                            family_id=fam,
                            pair_id=pair_id_q,
                            subgroup=f"{voice}_{q_role}",
                            text=txt,
                            target_text=" " + tgt,
                            alt_text=" " + alt,
                            target_id=tgt_id,
                            alt_id=alt_id,
                            input_ids=_tokenize_prompt(tokenizer, txt),
                            metadata={
                                "n_mentions_target": 2,
                                "cue": "role_question",
                                "voice": voice,
                                "last_name": last_name,
                                "target_is_last_name": tgt == last_name,
                            },
                        )
                    )

    return {
        "valid_pairs": [(a, b) for a, b, _, _ in valid_pairs],
        "excluded_pairs": excluded,
        "cells": cells,
    }


def build_copying_prompts(
    tokenizer: PreTrainedTokenizerBase,
    max_pairs: int = 24,
) -> list[PromptItem]:
    """Sequence copying: both names occur equally often; cue flips which name must be repeated."""
    valid_pairs: list[tuple[str, str, int, int]] = []
    for n1, n2 in CANDIDATE_NAME_PAIRS:
        id1 = single_token_id(tokenizer, " " + n1)
        id2 = single_token_id(tokenizer, " " + n2)
        if id1 is not None and id2 is not None and id1 != id2:
            valid_pairs.append((n1, n2, id1, id2))
        if len(valid_pairs) >= max_pairs:
            break

    prompts: list[PromptItem] = []
    for p_idx, (n1, n2, id1, id2) in enumerate(valid_pairs):
        fam = f"copy_{n1}_{n2}"
        split = "calibration" if p_idx < len(valid_pairs) // 2 else "challenge"
        for order_idx, (first, f_id, second, s_id) in enumerate(
            [(n1, id1, n2, id2), (n2, id2, n1, id1)]
        ):
            for tag_idx, (demo_a, demo_b) in enumerate([("Bob", "Dan"), ("Tom", "Ben")]):
                pair_id = f"copy_{p_idx}_{order_idx}_{tag_idx}"
                # Both test names occur equally often (1x each); 1-shot cue flips 1st vs 2nd
                for q_idx, (cue_word, demo_ans, tgt, tgt_id, alt, alt_id) in enumerate(
                    [
                        ("first", demo_a, first, f_id, second, s_id),
                        ("second", demo_b, second, s_id, first, f_id),
                    ]
                ):
                    txt = (
                        f"Pair: {demo_a}, {demo_b}. Copy {cue_word}: {demo_ans}.\n"
                        f"Pair: {first}, {second}. Copy {cue_word}:"
                    )
                    prompts.append(
                        PromptItem(
                            prompt_id=f"{pair_id}_q{q_idx}",
                            task="copying",
                            split=split,
                            family_id=fam,
                            pair_id=pair_id,
                            subgroup=f"tag_{tag_idx}_q{q_idx}",
                            text=txt,
                            target_text=" " + tgt,
                            alt_text=" " + alt,
                            target_id=tgt_id,
                            alt_id=alt_id,
                            input_ids=_tokenize_prompt(tokenizer, txt),
                        )
                    )
    return prompts


# Regular (sg, pl), irregular (sg, pl without -s), and singular -s orthographic foils
# Note: demo nouns ("bird", "hats", "cup", "pens", "fork", "spoons", "bell", "rings") are excluded from test pairs.
REGULAR_NOUN_PAIRS: list[tuple[str, str]] = [
    ("key", "keys"),
    ("coin", "coins"),
    ("book", "books"),
    ("card", "cards"),
    ("tree", "trees"),
    ("bag", "bags"),
    ("boat", "boats"),
    ("lamp", "lamps"),
    ("desk", "desks"),
    ("chair", "chairs"),
    ("apple", "apples"),
    ("cat", "cats"),
    ("dog", "dogs"),
    ("car", "cars"),
    ("map", "maps"),
    ("rock", "rocks"),
    ("shoe", "shoes"),
    ("star", "stars"),
    ("tool", "tools"),
    ("door", "doors"),
    ("wheel", "wheels"),
    ("clock", "clocks"),
    ("plate", "plates"),
    ("stone", "stones"),
    ("flower", "flowers"),
    ("shirt", "shirts"),
    ("train", "trains"),
    ("cloud", "clouds"),
    ("bridge", "bridges"),
    ("river", "rivers"),
    ("window", "windows"),
    ("bottle", "bottles"),
]

IRREGULAR_NOUN_PAIRS: list[tuple[str, str]] = [
    ("man", "men"),
    ("woman", "women"),
    ("child", "children"),
    ("mouse", "mice"),
    ("tooth", "teeth"),
    ("foot", "feet"),
    ("goose", "geese"),
    ("person", "people"),
]

SINGULAR_S_FOIL_PAIRS: list[tuple[str, str]] = [
    ("glass", "coins"),
    ("dress", "keys"),
    ("bus", "books"),
    ("lens", "cards"),
    ("class", "doors"),
    ("boss", "trees"),
    ("cross", "bags"),
    ("grass", "plates"),
]


def build_picture_agreement_prompts(
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, Any]:
    """Build Cross-Position Picture-Label Agreement prompts (PDF 1 p. 2 + irregular & -s foils).

    Uses side-and-number-balanced 2-shot prefixes for both Template A ("Left picture / Right picture")
    and held-out Template B ("In Box A / In Box B"), with exact token indices for ONLY the line-3 test nouns.
    """
    is_id = single_token_id(tokenizer, " is")
    are_id = single_token_id(tokenizer, " are")
    assert is_id is not None and are_id is not None, "' is' and ' are' must be single tokens"

    prompts: list[PromptItem] = []

    def add_group(pairs: list[tuple[str, str]], regime: str) -> None:
        for p_idx, (sg_noun, pl_noun) in enumerate(pairs):
            fam = f"{regime}_{sg_noun}_{pl_noun}"
            split = "calibration" if p_idx < len(pairs) // 2 else "challenge"
            # Two label orders: (sg left, pl right) and (pl left, sg right)
            for ord_idx, (left_n, right_n, left_is_pl, right_is_pl) in enumerate(
                [(sg_noun, pl_noun, False, True), (pl_noun, sg_noun, True, False)]
            ):
                for tmpl_name in ("picture_lines", "box_inline"):
                    pair_id = f"pic_{regime}_{p_idx}_{ord_idx}_{tmpl_name}"
                    for side in ("left", "right"):
                        is_pl = left_is_pl if side == "left" else right_is_pl
                        tgt = " are" if is_pl else " is"
                        alt = " is" if is_pl else " are"
                        tgt_id = are_id if is_pl else is_id
                        alt_id = is_id if is_pl else are_id

                        if tmpl_name == "picture_lines":
                            demo_prefix = (
                                "Left picture: bird. Right picture: hats. In the left picture there is a bird.\n"
                                "Left picture: cup. Right picture: pens. In the right picture there are pens.\n"
                            )
                            prefix_l = "Left picture: "
                            mid = ". Right picture: "
                            q_side = "left" if side == "left" else "right"
                            tail = f". In the {q_side} picture there"
                        else:
                            demo_prefix = (
                                "In Box A: fork. In Box B: spoons. In Box B there are spoons.\n"
                                "In Box A: bell. In Box B: rings. In Box A there is a bell.\n"
                            )
                            prefix_l = "In Box A: "
                            mid = ". In Box B: "
                            q_side = "A" if side == "left" else "B"
                            tail = f". In Box {q_side} there"

                        full_text = demo_prefix + prefix_l + left_n + mid + right_n + tail
                        l_start = len(demo_prefix) + len(prefix_l)
                        l_end = l_start + len(left_n)
                        r_start = l_end + len(mid)
                        r_end = r_start + len(right_n)
                        assert full_text[l_start:l_end] == left_n
                        assert full_text[r_start:r_end] == right_n

                        ids_l, tok_l = find_token_indices_for_char_span(
                            tokenizer, full_text, l_start, l_end
                        )
                        ids_r, tok_r = find_token_indices_for_char_span(
                            tokenizer, full_text, r_start, r_end
                        )
                        assert ids_l == ids_r
                        early_pos = sorted(set(tok_l + tok_r))

                        prompts.append(
                            PromptItem(
                                prompt_id=f"{pair_id}_{side}",
                                task="picture_agreement",
                                split=split,
                                family_id=fam,
                                pair_id=pair_id,
                                subgroup=f"{regime}_{tmpl_name}_{'pl' if is_pl else 'sg'}",
                                text=full_text,
                                target_text=tgt,
                                alt_text=alt,
                                target_id=tgt_id,
                                alt_id=alt_id,
                                input_ids=ids_l,
                                early_cue_positions=early_pos,
                                metadata={
                                    "regime": regime,
                                    "template": tmpl_name,
                                    "queried_side": side,
                                    "left_noun": left_n,
                                    "right_noun": right_n,
                                    "left_tokens": tok_l,
                                    "right_tokens": tok_r,
                                    "expected_plural": is_pl,
                                    "last_noun_is_plural": right_is_pl,
                                },
                            )
                        )

    add_group(REGULAR_NOUN_PAIRS, "regular")
    add_group(IRREGULAR_NOUN_PAIRS, "irregular")
    add_group(SINGULAR_S_FOIL_PAIRS, "singular_s_foil")
    return {"prompts": prompts}


def build_verb_agreement_prompts(
    tokenizer: PreTrainedTokenizerBase,
) -> list[PromptItem]:
    """Direct subject-verb agreement (' is' vs ' are') with balanced singular/plural reversals."""
    is_id = single_token_id(tokenizer, " is")
    are_id = single_token_id(tokenizer, " are")
    assert is_id is not None and are_id is not None

    prompts: list[PromptItem] = []
    for p_idx, (sg, pl) in enumerate(REGULAR_NOUN_PAIRS[:24]):
        fam = f"verbagr_{sg}_{pl}"
        split = "calibration" if p_idx < 12 else "challenge"
        for t_idx, tmpl in enumerate(
            [
                "The {noun} on the wooden table",
                "Notice how the {noun} in the room",
            ]
        ):
            pair_id = f"va_{p_idx}_{t_idx}"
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
                        subgroup=f"tmpl{t_idx}_{num}",
                        text=txt,
                        target_text=tgt,
                        alt_text=alt,
                        target_id=tgt_id,
                        alt_id=alt_id,
                        input_ids=_tokenize_prompt(tokenizer, txt),
                    )
                )
    return prompts


def build_an_agreement_prompts(
    tokenizer: PreTrainedTokenizerBase,
) -> list[PromptItem]:
    """Article agreement (' a' vs ' an') before consonant vs vowel-initial nouns (for 217996/224838)."""
    a_id = single_token_id(tokenizer, " a")
    an_id = single_token_id(tokenizer, " an")
    assert a_id is not None and an_id is not None

    word_pairs = [
        ("book", "apple"),
        ("chair", "orange"),
        ("desk", "eagle"),
        ("lamp", "island"),
        ("boat", "ocean"),
        ("cup", "umbrella"),
        ("key", "arrow"),
        ("door", "engine"),
        ("pen", "olive"),
        ("car", "hour"),
        ("hat", "onion"),
        ("box", "anchor"),
        ("tree", "author"),
        ("map", "artist"),
        ("coin", "editor"),
        ("ring", "idea"),
    ]
    prompts: list[PromptItem] = []
    for p_idx, (c_word, v_word) in enumerate(word_pairs):
        fam = f"an_{c_word}_{v_word}"
        split = "calibration" if p_idx < len(word_pairs) // 2 else "challenge"
        for t_idx, tmpl in enumerate(
            [
                "She picked up",
                "On the shelf he noticed",
            ]
        ):
            # Reversal pair: prompt expects ' a' vs ' an' depending on whether next word starts with vowel
            # Since next-token prediction predicts the word AFTER 'a'/'an', or predicts 'a'/'an' BEFORE the word:
            # Wait: Goodfire 217996 predicts vowel-initial word AFTER 'an' / consonant-initial AFTER 'a'!
            # Build BOTH: post-article ("She picked up an" -> " apple" vs " book")
            pair_id = f"an_post_{p_idx}_{t_idx}"
            c_id = single_token_id(tokenizer, " " + c_word)
            v_id = single_token_id(tokenizer, " " + v_word)
            if c_id is None or v_id is None:
                continue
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
                        subgroup=f"article_{art}",
                        text=txt,
                        target_text=tgt,
                        alt_text=alt,
                        target_id=tgt_id,
                        alt_id=alt_id,
                        input_ids=_tokenize_prompt(tokenizer, txt),
                    )
                )
    return prompts


def _resolve_arithmetic_prompt(
    tokenizer: PreTrainedTokenizerBase,
    x: int,
    op: str,
    y: int,
    tgt: int,
    alt: int,
) -> tuple[str, str, int, str, int] | None:
    """Resolve prompt + single-token target/alt across GPT-2 (' 27'), Llama-3 ('27'), and Qwen3 digit BPE ('2')."""
    id_sp_t = single_token_id(tokenizer, " " + str(tgt))
    id_sp_a = single_token_id(tokenizer, " " + str(alt))
    if id_sp_t is not None and id_sp_a is not None:
        return f"{x} {op} {y} =", " " + str(tgt), id_sp_t, " " + str(alt), id_sp_a
    id_raw_t = single_token_id(tokenizer, str(tgt))
    id_raw_a = single_token_id(tokenizer, str(alt))
    if id_raw_t is not None and id_raw_a is not None:
        return f"{x} {op} {y} = ", str(tgt), id_raw_t, str(alt), id_raw_a
    # Digit-level BPE (e.g. Qwen3): predict leading digit when tens digits differ
    s_t, s_a = str(tgt), str(alt)
    if s_t[0] != s_a[0]:
        id_d_t = single_token_id(tokenizer, s_t[0])
        id_d_a = single_token_id(tokenizer, s_a[0])
        if id_d_t is not None and id_d_a is not None:
            return f"{x} {op} {y} = ", s_t[0], id_d_t, s_a[0], id_d_a
    return None


def build_arithmetic_prompts(
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, list[PromptItem]]:
    """Single-token verified Addition and Multiplication prompts with balanced reversals."""
    add_prompts: list[PromptItem] = []
    mul_prompts: list[PromptItem] = []

    add_cases = [
        (12, 15, 27, 37),
        (14, 13, 27, 17),
        (21, 14, 35, 25),
        (23, 16, 39, 49),
        (18, 24, 42, 32),
        (27, 15, 42, 52),
        (31, 17, 48, 38),
        (26, 22, 48, 58),
        (34, 19, 53, 43),
        (28, 25, 53, 63),
        (41, 18, 59, 49),
        (35, 24, 59, 69),
        (42, 27, 69, 59),
        (38, 31, 69, 79),
        (45, 29, 74, 64),
        (51, 23, 74, 84),
    ]
    for idx, (x, y, ans, distr) in enumerate(add_cases):
        resolved = _resolve_arithmetic_prompt(tokenizer, x, "+", y, ans, distr)
        if resolved is None:
            continue
        txt, tgt_s, ans_id, alt_s, dist_id = resolved
        split = "calibration" if idx < len(add_cases) // 2 else "challenge"
        pair_id = f"add_{idx // 2}"
        add_prompts.append(
            PromptItem(
                prompt_id=f"add_{idx}",
                task="addition",
                split=split,
                family_id=f"add_fam_{idx // 2}",
                pair_id=pair_id,
                subgroup="sum_2digit",
                text=txt,
                target_text=tgt_s,
                alt_text=alt_s,
                target_id=ans_id,
                alt_id=dist_id,
                input_ids=_tokenize_prompt(tokenizer, txt),
            )
        )

    # Multiplication pairs with distinct tens digits for digit-level BPE compatibility
    mul_pairs = [
        (3, 4, 12, 3, 7, 21),
        (4, 4, 16, 4, 6, 24),
        (5, 5, 25, 5, 7, 35),
        (6, 6, 36, 6, 7, 42),
        (7, 7, 49, 7, 8, 56),
        (8, 8, 64, 8, 9, 72),
        (6, 9, 54, 6, 6, 36),
        (9, 9, 81, 9, 5, 45),
        (4, 7, 28, 4, 9, 36),
        (5, 6, 30, 5, 9, 45),
        (7, 5, 35, 7, 6, 42),
        (8, 7, 56, 8, 6, 48),
    ]
    for p_idx, (a1, b1, res1, a2, b2, res2) in enumerate(mul_pairs):
        r1 = _resolve_arithmetic_prompt(tokenizer, a1, "*", b1, res1, res2)
        r2 = _resolve_arithmetic_prompt(tokenizer, a2, "*", b2, res2, res1)
        if r1 is None or r2 is None:
            continue
        split = "calibration" if p_idx < len(mul_pairs) // 2 else "challenge"
        pair_id = f"mul_{p_idx}"
        for k, (txt, tgt_s, tgt_id, alt_s, alt_id) in enumerate([r1, r2]):
            mul_prompts.append(
                PromptItem(
                    prompt_id=f"{pair_id}_{k}",
                    task="multiplication",
                    split=split,
                    family_id=f"mul_fam_{p_idx}",
                    pair_id=pair_id,
                    subgroup="mul_table",
                    text=txt,
                    target_text=tgt_s,
                    alt_text=alt_s,
                    target_id=tgt_id,
                    alt_id=alt_id,
                    input_ids=_tokenize_prompt(tokenizer, txt),
                )
            )

    return {"addition": add_prompts, "multiplication": mul_prompts}
