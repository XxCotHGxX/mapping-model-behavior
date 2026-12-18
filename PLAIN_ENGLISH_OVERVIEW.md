# When Two AI Edits Combine, When Does an Internal Map Predict Side Effects—and When Does Simple Math Do Just as Well?
### A Plain-Language Guide to Our 9-Test Empirical Study (No AI Background Required)

**Author:** Michael Hernandez · **Hardware Used:** 1× Desktop Graphics Card (NVIDIA RTX 5090, 32 GB) · **Models Tested:** Llama-3.1-8B, Qwen3-8B, GPT-2 Small

> **The 30-Second Summary**
>
> Engineers increasingly adjust small parts inside large AI models—turning off groups of memory cells, adding lightweight fine-tuning patches (**LoRA**), or nudging internal signals (**steering**). Normally those edits are tested one at a time. When two edits are applied together, their effects can stop simply adding up.
>
> Rather than claiming one universal forecasting tool works everywhere, we ran **9 digitally locked ("sealed-envelope") benchmark tests** spanning **603 held-out edit pairs** and **8,402 test predictions** on three open AI models to find out *when* an internal map actually beats simple mathematical shortcuts. The result is an honest mixed record (**2 clear structural wins**, **5 ties/near-additive cases**, and **2 losses**): a simple **"diminishing-returns" rule** explains much of what looked like map signal on routine edits, **testing a pair on just 4 quick sample sentences beats every map and formula**, and **bigger model scale-ups remain on hold** until these 8-billion-dial lessons settle.

---

## 1. Why Combining AI Edits Can Go Wrong (And How We Tested It Honestly)

Think of combining two AI adjustments like giving two medications together. Even if Adjustment A works cleanly alone and Adjustment B works cleanly alone, running both inside the same AI assembly line can produce a smaller effect (diminishing returns), cancel out, or spill over into an unrelated skill.

To prevent ourselves from cherry-picking flattering examples, we locked every prediction rule behind three safeguards:
1. **32 Random Decoys per Published Feature:** Every published "brain-map" cell group had to beat **32 same-sized random groups** from the same AI layers after false-alarm filtering.
2. **Digital Sealed Envelopes (SHA-256 Locking):** Across all **9 tests (8,402 predictions)**, our software wrote and cryptographically locked every forecast *before* running the combined AI edits—including recording all arms where our map failed or tied.
3. **Stronger Non-Structural Baselines:** Alongside our **Scrambled-Map Sanity Check**, we added three direct rivals requested during review:
   * **Diminishing-Returns Formula (`shrunken_sum`):** A simple curve that expects combined edits to saturate slightly based only on each edit's solo size—using **zero information** about where switches sit inside the AI.
   * **Local Slope / Calculus Estimate (`second_order_grad`):** A mathematical measure of how sensitively Edit A changes the exact moment Edit B starts nudging the model.
   * **4-Prompt Pair Check (`few_prompt_pair_cal`):** Measuring both edits together on just **4 separate sample sentences** first, then predicting how they behave on fresh sentences.

---

## 2. What All 9 Locked Tests Showed: An Honest Mixed Record (2 Wins / 5 Ties / 2 Losses)

| Test Arm | What Kind of Edits | Colliding Cases `>0.05` (Pairs) | Does the Internal Map Beat Simple Diminishing-Returns Math? |
|---|---|---:|---|
| **1. Llama Pilot (`36` pairs)** | Goodfire cell clusters | 4 rows (`3` pairs) | **Tie** — Map gains `+57.3%` over addition, but diminishing-returns math gets `+58.7%`. |
| **2. Llama Wide (`320` pairs)** | Goodfire cell clusters | 11 rows (`9` pairs) | **Map win (`+24.5%` vs `+19.6%`)**, *but* early warning bands missed 7/11 collisions (`36.4%`). |
| **3. Small GPT-2 (`24` pairs)** | Learned pathways | 6 rows (`4` pairs) | **Loss** — Small training data caused both formulas to overfit (`3.2×` worse than addition). |
| **4. Qwen3 Learned Paths (`30` pairs)** | Attention-layer pathways | 95 rows (`15` pairs) | **Map win (`+18.9%` vs `+14.4%`, scrambled `+1.2%`)** — Bleed across 32 channels needs the map. |
| **5. Qwen3 Raw Wires (`30` pairs)** | Raw layer wires | 19 rows (`10` pairs) | **Null** — Diminishing-returns math (`+21.5%`) explains why even a scrambled map got `+12.5%`. |
| **6. Qwen3 Single Cells (`30` pairs)** | Native memory cells | 16 rows (`10` pairs) | **Already additive** — Memory cells barely interfere with one another (`0.0224` error). |
| **7. Llama Colliding Tail (`5,040` tests)** | 220 Goodfire clusters | **128 rows (`94` pairs)** | **Tie overall (`+30.7%` vs `+32.1%`)**, *but* map lowers severe tail error (`0.120` vs `0.141`) & hits **`80.5%` warning-band catch**. **4 sample sentences win overall (`+45.1%`)**. |
| **8. Real Edit: LoRA Patches (`540` tests)** | Rank-4 weight patches | 144 rows (41 pairs) | **Tie (`+35.5%` vs `+36.5%`)** — Calculus slope improves (`+38.4%`), and **4 sample sentences win (`+53.2%`)**. |
| **9. Real Edit: Steering (`540` tests)** | Nudging hidden signals | 46 rows (29 pairs) | **Map loses (`-23.9%` vs addition)** — **Calculus slope (`+11.4%` vs math, `91.3%` catch)** and **4 sample sentences (`+15.9%`) win**. |

---

## 3. Four Takeaways Explained Without Jargon

1. **A Good Part of Earlier Map "Gains" Was Really Simple Diminishing Returns:**
   Earlier on Qwen3 raw wires, even a scrambled map improved predictions by `12.5%`. Adding our new **Diminishing-Returns Baseline** solved the mystery: because two strong edits naturally saturate slightly when stacked, a non-structural shrinkage rule explains `+21.5%` on Qwen3 raw wires, `+58.7%` on our 36-pair Llama pilot, and matches the overall average accuracy of the map on the new `5,040`-test Llama run (`+32.1%` vs `+30.7%`).
2. **Expanding Collisions From `11` to `128` Exposed Where Structure *and* Calculus Matter:**
   Our earlier `320`-pair test only caught **11 colliding tests** across **9 pairs**, and its fixed-width warning bands covered only **4 out of 11 (`36.4%`)**. By prioritizing pairs already active on the same skills and widening warning bands for larger solo edits, we tested **`128` colliding rows across `94` pairs**: the map lifted collision-band catch rate to **`80.5%`** and cut severe collision error lower than simple shrinkage (`0.1197` vs `0.1406`). Even more revealing: when two disjoint clusters sat in **different layers** (`59` collisions), the **calculus slope estimate beat diminishing-returns math by `+9.5%`**; when clusters overlapped in the **same layers** (`49` collisions), smooth calculus overshot badly (`-65.8%`), showing two physically distinct interaction mechanisms.
3. **Published Brain Maps Pass `90/90` on Author Examples—Far Less Elsewhere:**
   When we tested 100 Goodfire cell clusters on held-out examples from Goodfire's own text distribution, **`90/90` passed decoy checks**. When tested against tricky targeted counterexamples, only **`11/20` held up (`8` contradicted, `1` shortcut)**. And **`0/10`** narrow formula clusters generalized to broad textbook math or copying templates.
4. **Testing 4 Sample Sentences Beats Every Map and Formula on Hard Collisions:**
   Across the colliding Llama tail (**`+45.1%`** overall, **`100%` of the top 25 severe collisions spotted**), LoRA patches (**`+53.2%`**), and activation steering (**`+15.9%`**), trying both edits together on just **4 disjoint prompts** beat every $O(N)$ map, shrinkage, and gradient predictor. On steering, norm-matched random nudges also caused **`0.070`** units of off-target drift (compared to **`0.107`** for real behavioral steering vectors), echoing recent findings (`arXiv:2609.06951`) that steering side effects reflect model defaults rather than vector geometry.

---

## 4. Connecting to Current AI Research & Holding Larger Models

* **How this fits recent studies:** Our 9 tests bridge four active threads: why sparse feature edits fail additivity (`arXiv:2610.21261`), why multi-step paths inside an AI create hidden cross-layer interactions (`arXiv:2606.27510`), why steering vector angles fail to predict interference (`arXiv:2609.06951`), and how composing real interventions (`arXiv:2407.06483`) benefits from tiny 4-prompt validation probes.
* **Why 27B–70B model runs are currently on hold:** Everything above ran locally on a single 32 GB desktop GPU (`Llama-3.1-8B` takes ~16 GB just to load). Larger `27B–70B` models require `54–140+ GB` of multi-GPU server memory, and we are **holding any larger-model runs** until these 8-billion-dial questions are settled. If we later scale up, we will target models that already have public feature/community catalogs (such as `Gemma-2-27B` or `Llama-3.3-70B`) rather than uncataloged weights.

---

## 5. Quick Translation Glossary (For Reading [RESULTS.md](file:///home/michael/code/MappingAI/RESULTS.md))

| Technical Term | Plain-English Meaning |
|---|---|
| **8B / 27B / 70B Parameters** | Number of internal numerical dials inside the AI (8 billion vs. 70 billion). Larger models need more GPU memory just to load. |
| **Goodfire Clusters / ASPD Paths / LoRA / Steering** | Four ways to modify an AI: editing published memory-cell teams, editing layer-wide learned pathways, adding small weight patches (`LoRA`), or nudging signal vectors (`Steering`). |
| **Shrunken Sum (`shrunken_sum`)** | Our non-structural diminishing-returns baseline that shrinks `Edit A + Edit B` using only solo edit sizes. |
| **2nd-Order Grad (`second_order_grad`)** | Calculus cross-term measuring how each edit shifts the sensitivity of the other—accurate for smooth cross-layer cascades, fragile on overlapping switches. |
| **4-Prompt Cal (`few_prompt_pair_cal`)** | Measuring both edits together on just 4 separate sample sentences before predicting held-out tasks. |
| **Tail MAE & Tail PI95 Coverage** | Average error specifically on the harder cases where `Edit A + Edit B` misses by `>0.05` confidence units, and how often our 95% warning band catches the real outcome on those collisions. |
