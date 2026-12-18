# Empirical Results: When Does Internal Structure Predict Interactions Between AI Edits?

*A sealed, mixed-result multi-arm benchmark executed locally on an **NVIDIA GeForce RTX 5090 (32 GB VRAM)** across **Llama-3.1-8B**, **Qwen3-8B**, and **GPT-2 Small**, using ungated public weights and Goodfire's November 12, 2026 Llama-3.1-8B Neuron Communities catalog (`1,941` entries).*

---

## Master 9-Arm Sealed Pre-Reveal Scorecard (`tau = 0.05` Logits)

This study evaluates **when internal structure predicts interactions between AI edits**—and when simpler non-structural baselines match or beat it. Across all **9 sealed arms** (a **2 / 5 / 2** split: **2** static-structure wins beyond shrinkage [`Llama-3.1 320p`, `Qwen3 ASPD o_proj`], **5** nulls where marginal saturation or near-additivity explains the overall MAE [`Llama-3.1 36p`, `Qwen3 Native o_proj`, `Qwen3 Native MLP`, `Llama-3.1 128-Tail`—though structure still lowers tail MAE `0.1406 → 0.1197` with `80.5%` tail coverage—and `Llama-3.1 Rank-4 LoRA`], and **2** static-structure losses [`Llama-3.1 Steering`, where local gradients win `+11.4%` vs. shrinkage, and small-`n` `GPT-2 ASPD`]), the complete record is summarized below (`*` = post-hoc `shrunken_sum` fit on the sealed arm's training split; all other predictors sealed with SHA-256 pre-reveal).

| Sealed Arm | Test Rows | Tail Rows `>0.05` (Pairs) | `K` | `P@K = R@K` (Add → Struct) | All PI95 Cov | Tail PI95 Cov | Add MAE | Shrunken Sum MAE | Struct MAE | 2nd-Ord Grad MAE | 4-Prompt Cal MAE | Shuffled MAE | Record Outcome |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1. Llama-3.1 36p Pilot | 160 | 4 (3 pairs) | 4 | 0.0% → 50.0% | 85.0% | 0.0% | 0.0559 | 0.0231* (+58.7%) | 0.0239 (+57.3%) | — | — | 0.0661 (-18.2%) | Shrinkage matches (`+58.7%`* vs `+57.3%`) |
| 2. Llama-3.1 320p Stratified | 1600 | 11 (9 pairs) | 11 | 18.2% → 45.5% | 94.8% | 36.4% | 0.0179 | 0.0144* (+19.6%) | 0.0135 (+24.5%) | — | — | 0.0186 (-4.3%) | Struct beats add/shuf (`+24.5%` vs `-4.3%`; homosced. tail PI `36.4%`) |
| 3. GPT-2 Small ASPD 24p | 72 | 6 (4 pairs) | 6 | 16.7% → 33.3% | 79.2% | 33.3% | 0.0164 | 0.0411* (-150.7%) | 0.0518 (-216.0%) | — | — | 0.0549 (-234.9%) | Small-n overfit (`3.2×` worse than additive) |
| 4. Qwen3-8B ASPD `o_proj` | 150 | 95 (15 pairs) | 95 | 60.0% → 72.6% | 85.3% | 77.9% | 0.2621 | 0.2243* (+14.4%) | 0.2126 (+18.9%) | — | — | 0.2590 (+1.2%) | **Genuine subspace win** (`+18.9%` vs `+14.4%`* shrk, `+1.2%` shuf) |
| 5. Qwen3-8B Native `o_proj` | 150 | 19 (10 pairs) | 19 | 10.5% → 15.8% | 84.0% | 42.1% | 0.0255 | 0.0200* (+21.5%) | 0.0227 (+11.0%) | — | — | 0.0224 (+12.5%) | **Null structure** (`shrunken_sum` `+21.5%`* explains `+12.5%` shuf) |
| 6. Qwen3-8B Native MLP | 150 | 16 (10 pairs) | 16 | 12.5% → 43.8% | 78.7% | 37.5% | 0.0224 | 0.0217* (+3.2%) | 0.0220 (+1.8%) | — | — | 0.0213 (+5.1%) | Near-additive (`+1.8%` vs `+5.1%` shuf) |
| 7. Llama-3.1 Enriched Tail (`220` comm.) | 5040 | 128 (94 pairs) | 128 | 10.2% → 31.2% (Cal 45.3%) | 95.5% | 80.5% (Grad 75.8%) | 0.0229 | 0.0156 (+32.1%) | 0.0159 (+30.7%) | 0.0201 (+12.1%) | 0.0126 (+45.1%) | 0.0161 (+29.9%) | Tail cov `80.5%` / tail MAE `-15%` vs shrk; overall `shrunken_sum` ties; `4-Prompt` wins |
| 8. Llama-3.1 Rank-4 LoRA | 540 | 144 (41 pairs) | 144 | 39.6% → 68.1% (Cal 77.1%) | 96.1% | 87.5% (Grad 93.8%) | 0.0978 | 0.0621 (+36.5%) | 0.0631 (+35.5%) | 0.0603 (+38.4%) | 0.0458 (+53.2%) | 0.0700 (+28.5%) | `shrunken_sum` `+36.5%` matches `map_structural`; `2nd-Ord` `+38.4%`; `4-Prompt` `+53.2%` |
| 9. Llama-3.1 Contrastive Steering | 540 | 46 (29 pairs) | 46 | 21.7% → 17.4% (Cal 37.0%) | 93.7% | 60.9% (Grad 91.3%) | 0.0206 | 0.0224 (-8.6%) | 0.0256 (-23.9%) | 0.0199 (+3.8%) | 0.0174 (+15.9%) | 0.0276 (-33.5%) | Geometry `-23.9%` & `shrk` `-8.6%` lose; **`2nd-Ord` `+11.4%` vs shrk (`91.3%` cov)**; `4-Prompt` `+15.9%` |

> **Goodfire validation context-shift contrast (`scripts/03`, `scripts/06`):** Across the `100` stratified Phase-1 communities (`× 32` matched controls, BH-FDR), **`90/90` passed on held-out Goodfire context slices**, whereas **`0/10` narrow retrieval/formula groups generalized to broad synthetic templates**, and in the targeted **`20`-group counterexample probe**, **`11/20` were supported**, **`1/20` were orthographic shortcuts**, and **`8/20` were contradicted**.

---

## 1. Phase 1 Catalog Audit & Engineering Verification (`scripts/01_catalog_audit.py`)

* **Catalog sampled**: `1941` Goodfire communities → `100` stratified groups (`17` calibration, `17` lexical, `17` formatting, `17` grammar, `16` topic, `16` retrieval).
* **Displayed vs. full neuron sets**: `989` distinct displayed neurons vs. `2601` full neurons; **`92/100`** groups have a displayed span smaller than the full community.
* **4,950-pair coordinate overlap audit**: `1` displayed-span coordinate overlaps (`1` full-set overlaps) in the random stratified 100-group sample.
* **Example survivorship audit**: Across `6232` released example records (`6176` distinct prompt strings), ablating the group flipped the top-1 token on **`76.9%`** (equal-group average) / **`70.9%`** (catalog-weighted).
* **Tiny-Llama 2,360-mask check**: `2360` masks verified on `cuda` in `4.09s` with max weight-restoration error `0.0`.

---

## 2. GPT-2 Small + ASPD Empirical Study (`scripts/02_gpt2_aspd_study.py`)

### 2A. Model Qualification & 2×2 Role-Tracking Shortcut De-confounding

| Task / 2×2 Cell | 2-Choice Acc | Full Top-1 Acc | Both Reversals | Recency Win Rate |
|---|---:|---:|---:|---:|
| Copying | 61.5% | 60.9% | 22/96 (22.9%) | — |
| Verb agreement | 100.0% | 63.5% | 48/48 (100.0%) | — |
| Addition | 43.8% | 0.0% | 3/8 (37.5%) | — |
| `1x_completion` (IOI) | 100.0% | 79.2% | 48/48 (100.0%) | — |
| `1x_role_question` | 52.1% | 2.1% | 5/96 (5.2%) | 43.8% |
| `2x_completion` | 56.2% | 37.0% | 18/96 (18.8%) | 45.8% |
| `2x_role_question` | 49.0% | 21.9% | 3/96 (3.1%) | 50.0% |

### 2B. Cao Fig. 2 Reproduction & Cross-Head Collateral Bleed
* **Original IOI prompt (`"When Mary and John..."`)**:
  * Clean: Head 8.6 attn to 2nd John = `60.1%`, Mary lead = `2.006` logits
  * Q14 only: `20.9%`, Mary lead = `1.548`
  * K101 only: `26.0%`, Mary lead = `1.547`
  * Both (all 12 heads): `7.4%`, Mary lead = `1.371` (sub-additive vs. additive sum)
  * Both (Head 8.6 isolated): `7.4%`, Mary lead = `1.754`
* **Fresh 64 IOI prompts (`α = 1.0`)**: Extending from Head 8.6 alone to all 12 heads in Layer 8 changed the target name's lead by **`-0.456`** logits (`46` lower, `2` higher). At `α = 0.5`, extra bleed was **`-0.313`** logits.

### 2C. 24-Pair ASPD Sealed Pre-Reveal Forecast Tournament
* Scored `72` held-out `(pair, task, α)` rows (`sha256_verified=True`, `6` non-additive rows `> 0.05` logits):
  * **Additive (`ΔA + ΔB`)**: overall MAE = `0.0164`, non-additive MAE = `0.1470`
  * **ASPD Structural**: overall MAE = `0.0518`, non-additive MAE = `0.2031`, MAE reduction vs. additive = `-216.0%` (95% CI `[-552.4%, -113.5%]`)
  * **Shuffled Control**: overall MAE = `0.0549`

---

## 3. Llama-3.1-8B + Goodfire Neuron Communities Pilot (`scripts/03_llama_goodfire_study.py`)

### 3A. Reliability & Base Model Competence
* **Gate 1 Determinism**: max logit diff across repeated clean runs = `0.0`.
* **Gate 2 Base Competence (Both Reversals)**:
  * Picture-Label Agreement (regular): `81.2%` (`104/128`)
  * Picture-Label Agreement (irregular): `93.8%` (`30/32`)
  * Picture-Label Agreement (`-s` foil): `81.2%` (`26/32`)
  * Copying: `75.0%`, `2x_role_question`: `87.5%`, Multiplication: `100.0%`

### 3B. 20-Group Counterexample Validation (vs. 32 Matched Controls)
* Supported: `11`, Orthographic shortcut: `1`, Inconclusive: `0`, Contradicted: `8` (full per-group table in `results/llama_goodfire/llama_goodfire_study.json` and `results/atlas/index.html`).

### 3C. PDF 1 Flagship Cross-Position Pilot (`205874` Plural × `187321` `"there is/are"`, `α = 1.0`)
* **Mean `ΔAB` on Regular `-s` Picture Prompts**:
  * Last-token only (`"there"`): `-0.0801` logits (interaction `-0.0054`)
  * Earlier nouns + `"there"`: `-1.1816` logits (interaction `+0.0630`)
  * Global weight edit: `-1.4917` logits (interaction `+0.0581`)
* **Held-out Weight Edit Forecast MAE (unseen nouns & Box format)**:
  * Simple Sum (`ΔA + ΔB`): `0.1686`
  * Last-token Probe: `0.1790`
  * Early-nouns + `"there"` Probe: `0.1602`

### 3D. 36-Pair Llama Interaction Atlas Sealed Tournament
* Scored `160` held-out `(pair, task, α)` rows (`sha256_verified=True`, `4` non-additive rows `> 0.05` logits):
  * **Additive (`ΔA + ΔB`)**: overall MAE = `0.0559`, non-additive MAE = `1.7355`
  * **Map Structural**: overall MAE = `0.0239`, non-additive MAE = `0.4658`, MAE reduction = `57.3%` (95% CI `[2.5%, 65.6%]`)
  * **Shuffled Control**: overall MAE = `0.0661`

---

## 4. Full Phase-1 100-Group Audit & 320-Pair Llama-3.1-8B Expansion (`scripts/06_llama_full100_and_320pairs.py`)

### 4A. All 100 Sampled Goodfire Communities (× 32 Matched Controls, BH-FDR)
* **Overall support rate**: `90/100` (`90.0%` equal-group, `95.1%` catalog-weighted), `10/100` contradicted.
* **Corpus-slice vs. independent-synthetic split**: `90/90` groups evaluated on held-out Goodfire context slices passed BH-FDR against 32 matched controls (`med weight/last KL ratio = 1.06×`), whereas `0/10` narrow retrieval/formula groups tested on broad synthetic arithmetic/copying prompts generalized to those generic templates.

### 4B. 320-Pair Stratified Llama Interaction Atlas (`1600` Sealed Test Rows)
* **Additive (`ΔA + ΔB`)**: overall MAE = `0.0179`, non-additive MAE = `0.7102`, tail Recall@K = `18.2%`
* **Map Structural**: overall MAE = **`0.0135`** (**`24.5%` MAE reduction**, 95% CI `[18.2%, 31.4%]`), non-additive MAE = **`0.5092`**, tail Recall@K = **`45.5%`**, empirical 95% PI coverage = `94.8%` (width `0.0521`).
* **Shuffled Control**: overall MAE = `0.0186` (`-4.3%`).

---

## 5. Same-Model Qwen3-8B Native vs. Learned ASPD Study (`scripts/07_qwen3_native_vs_aspd.py`)

### 5A. Qwen3-8B Competence & 3-Model 2×2 Role Tracking
* Picture-label agreement: `99.5%` (`191/192` reversals); Copying: `100.0%`; Addition & Multiplication: `100.0%`; `1x_completion`: `100.0%`; `2x_role_question`: `76.0%`.

### 5B. Layer-17 Selectivity at Matched Rank (`k=16`) & Matched Frobenius Norm (`||ΔW||_F ≈ 55.76`)
| Representation | Norm Mode | Mean `|On-Target|` | Mean `|Off-Target|` | Selectivity Ratio |
|---|---|---:|---:|---:|
| Learned ASPD (`o_proj`) | Natural (`55.76`) | 2.8523 | 1.1535 | **3.55×** |
| Native `o_proj` cols | Norm-matched (`55.76`) | 2.3961 | 1.2467 | 1.85× |
| Random `o_proj` cols | Norm-matched (`55.76`) | 0.2260 | 0.2818 | 1.84× |
| Native MLP neurons (`down_proj`) | Norm-matched (`55.76`) | 2.1284 | 0.3958 | **9.77×** |
| Native MLP neurons (`down_proj`) | Natural (`6.39`) | 0.4161 | 0.0305 | **16.28×** |

* **Layer-17 Cross-Head Bleed**: Restricting rank-16 ASPD edits to the single highest-energy head (`h=28` on copying, `h=14` on role-tracking; `~3.3%` of energy) yields `-0.156` / `-0.214` logits on-target (`0.049` / `0.060` off-target), whereas editing all 32 heads produces **`-4.211` / `-3.622` logits** on-target (`2.425` / `1.645` off-target bleed).

### 5C. 90-Pair Sealed Pre-Reveal Tournament & Non-Structural Shrinkage Audit (`450` Test Rows)
* **ASPD `o_proj` (`150` rows, `95` tail `>0.05` across `15` pairs)**: Additive = `0.2621` → Subspace Structural = **`0.2126`** (**`+18.9%`**, 95% CI `[5.9%, 30.3%]`), beating both `shuffled_control` (`+1.2%`) and post-hoc `shrunken_sum` (`0.2243`, `+14.4%`).
* **Native `o_proj` (`150` rows, `19` tail across `10` pairs)**: Additive = `0.0255`, Subspace Structural = `0.0227` (`+11.0%`), Shuffled = `0.0224` (`+12.5%`). Post-hoc non-structural **`shrunken_sum` achieves `0.0200` (`+21.5%`)**, explaining the `+12.5%` shuffled gain as per-task intercept/marginal shrinkage rather than weight structure.
* **Native MLP (`150` rows, `16` tail across `10` pairs)**: Near-additive (`0.0224` additive, `0.0220` structural `+1.8%`, `0.0217` post-hoc shrunken `+3.2%`).

---

## 6. Collision-Enriched `128`-Tail Llama Study & 3 New Baselines (`scripts/09_llama_followup_tail_and_baselines.py`)

To fix the sparse tail (`11` rows / `9` pairs, `36.4%` homoscedastic tail PI coverage) in the random 320-pair run, we pooled **`220` Goodfire communities** and partitioned every task into strictly disjoint `cal_4` (`4` prompts) vs. `eval_20` (`20` prompts) splits across `6` tasks (`× 3` scales `α ∈ {0.5, 0.8, 1.0}`), pre-selecting pairs solely from `cal_4` single-community co-activity and catalog coordinates before sealing **`5040` test forecasts (`280` distinct pairs)**.

### 6A. Full Predictor Comparison (`128` Non-Additive Rows `> 0.05` Across `94` Pairs; `24` Rows `> 0.10` Across `12` Pairs)
| Predictor | Overall MAE `[95% CI]` | Tail MAE `>0.05` | `P@128` | `P@25` | `P@100` | All PI95 Cov | Tail PI95 Cov | `% vs. Additive` | `% vs. Shrunken Sum` `[95% CI]` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `additive` | 0.0229 `[0.0181, 0.0287]` | 0.3246 | 10.2% | 20.0% | 13.0% | 95.1% | 62.5% | +0.0% | -47.2% |
| `shrunken_sum` | 0.0156 `[0.0129, 0.0192]` | 0.1406 | 33.6% | 60.0% | 32.0% | 95.5% | 75.0% | **+32.1%** | +0.0% |
| `shuffled_control` | 0.0161 | 0.1403 | 34.4% | 60.0% | 33.0% | 95.1% | 74.2% | +29.9% | -3.2% |
| `map_structural` | 0.0159 `[0.0134, 0.0193]` | **0.1197** | 31.2% | 64.0% | 31.0% | 95.5% | **80.5%** | +30.7% | -2.0% `[-5.6%, +1.4%]` |
| `second_order_grad` | 0.0201 | 0.2946 | 26.6% | 68.0% | 29.0% | 95.4% | 75.8% | +12.1% | -29.3% `[-114.4%, +12.9%]` |
| `few_prompt_pair_cal` | **0.0126** | **0.0365** | **45.3%** | **100.0%** | **51.0%** | 95.4% | 78.1% | **+45.1%** | **+19.1%** `[+4.6%, +32.9%]` |

*(Sensitivity at `τ = 0.10`: `24` tail rows across `12` pairs; `map_structural` tail PI95 coverage = `70.8%`, `nonadd_mae` = `0.5397` vs `shrunken_sum` `0.6424` vs `few_prompt_pair_cal` `0.0970`.)*

### 6B. Stratum Dissociation: Overlapping vs. Cross-Layer Disjoint Pairs
* **Co-active Cross-Layer Disjoint (`1980` rows, `59` tail / `42` pairs)**: **`second_order_grad` beats `shrunken_sum` by `+9.5%`** (`0.0137` vs `0.0151` MAE; tail MAE `0.0250` vs `0.0307`) and `few_prompt_pair_cal` gets **`+17.2%` vs `shrunken_sum`** (`0.0125` MAE). Smooth cross-layer cascades follow local 2nd-order derivatives!
* **Co-active Overlapping / Same-Band (`1980` rows, `49` tail / `34` pairs)**: Quadratic Taylor extrapolation (`second_order_grad`) overshoots under hard step/saturation (`-65.8%` vs `shrunken_sum`, `na_mae=0.7310`), whereas `map_structural` narrows tail MAE (`0.2795` vs `0.3220`) and `few_prompt_pair_cal` achieves **`+31.1%` vs `shrunken_sum`** (`0.0613` tail MAE).

---

## 7. Sealed Real-Edit Composition: Rank-4 LoRA & Contrastive Steering (`scripts/10_llama_real_edits_study.py`)

Both arms use strictly disjoint `fit_20` (to construct edits) / `cal_4` / `eval_20` (for sealed scoring) splits on Llama-3.1-8B (`45` sealed test pairs × `6` tasks × `2` scales = `540` test rows each).
* **Arm 8 — Rank-4 LoRA `down_proj` Adapters (`144` tail rows across `41` pairs)**:
  * `additive` MAE = `0.0978` → `shrunken_sum` = `0.0621` (`+36.5%`) vs. `map_structural` = `0.0631` (`+35.5%`, `-1.5%` vs `shrunken_sum`), `second_order_grad` = `0.0603` (`+38.4%` vs add / `+3.0%` vs shrk; **`93.8%` tail PI coverage**, `72.9%` `P@K`), and `few_prompt_pair_cal` = **`0.0458`** (**`+53.2%` vs add / `+26.3%` vs shrk**, `77.1%` `P@K`).
* **Arm 9 — Contrastive Activation Steering + Random Controls (`46` tail rows across `29` pairs)**:
  * Vector geometry (`map_structural`: `0.0256`, **`-23.9%` vs additive**) and marginal shrinkage (`shrunken_sum`: `0.0224`, `-8.6%`) both **fail against simple addition (`0.0206`)**, while **`second_order_grad` (`0.0199`, `+11.4%` vs `shrunken_sum`, CI `[+4.5%, +18.0%]`, `91.3%` tail PI coverage, `37.0%` `P@K`)** and **`few_prompt_pair_cal` (`0.0174`, `+15.9%` vs add / `+22.5%` vs shrk)** both win cleanly!
  * **`arXiv:2609.06951` single-vector check**: Contrastive vectors shifted target tasks by `1.207` logits (`0.107` off-target), while **norm-matched random Gaussian vectors** still induced `0.070` logits of off-target shift (~65% of the contrastive off-target magnitude).

---

## 8. Literature Positioning & Holding Larger-Model Scale-Up

* **`arXiv:2610.21261` (*Behavioral Compositionality of Sparse Autoencoder Representations*)**: Documents SAE Additivity Residuals (SAR) when composing features. Across 9 sealed arms, we separate *when* structural weight/subspace overlap drives genuine predictability beyond marginal saturation (ASPD cross-head `o_proj` bleed: `+18.9%` vs `+14.4%` shrunken / `+1.2%` shuffled) from *when* marginal saturation shrinkage (`shrunken_sum`) accounts for nearly all average gain (`+32.1%` vs `+30.7%` on Goodfire neurons; `+36.5%` vs `+35.5%` on rank-4 LoRA).
* **`arXiv:2606.27510` (*The Curse of Multiple Mediators: Hidden Interaction Effects in Activation Patching*)**: Identifies non-linear cross-mediator interactions. Our Step 9 stratum split proves that $O(N)$ second-order derivatives capture smooth cross-layer cascades (`+9.5%` over `shrunken_sum` on disjoint cross-layer neuron pairs; `+11.4%` over `shrunken_sum` on steering) while failing under hard same-layer step saturation (`-65.8%`).
* **`arXiv:2609.06951` (*Steering Interference Reflects the Model's Defaults, Not the Behavior Directions*)**: Predicts steering-vector geometry fails to explain off-target interference and random norm-matched directions trigger default shifts. Arm 9 confirms both under cryptographic seals (`map_structural` `-23.9%`; random norm-matched drift `0.0696` vs `0.1065` contrastive), while showing functional Hessian (`second_order_grad`) and 4-prompt pair probes still recover pair interactions.
* **`arXiv:2407.06483` (*Composable Interventions for Language Models*)**: Evaluates multi-edit intervention composition. Benchmarking against our lightweight `few_prompt_pair_cal` baseline reveals that evaluating a pair on just 4 held-out prompts outperforms all $O(N)$ static map, shrinkage, and gradient rules across every high-interaction regime (`+19.1%` to `+26.3%` over `shrunken_sum`; `100%` `Precision@25` on the Llama tail).
* **Scale-up policy**: Larger-model (`27B–70B`) experiments remain on hold until these 8B findings are settled; any future scale-up will specifically target a model with an established public feature/community catalog (such as `Gemma-2-27B` Gemma Scope or cataloged `Llama-3.3-70B`) rather than uncataloged weights.

