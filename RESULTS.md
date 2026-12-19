# Empirical Results: Static Structural Maps vs. Marginal Saturation and Two-Stage Triage

*A **12-arm sealed empirical study** (**`1,003` held-out test pairs / `2,012` total pairs, `14,882` test rows**) executed locally on an **NVIDIA GeForce RTX 5090 (32 GB VRAM)** using public weights (`GPT-2 Small`, `Llama-3.1-8B`, `Qwen3-8B`), including **3 fresh disjoint arms (`10–12`) pre-registered publicly on GitHub prior to reveal** (`44b064313b`).*

---

## Master 12-Arm Scorecard (`tau = 0.05` Logits; Three Verification Tiers)

**Aggregate across all 12 arms:** **`1,003` held-out test pairs / `2,012` total pairs (`14,882` test rows)** on `Llama-3.1-8B`, `Qwen3-8B`, and `GPT-2 Small`.

**Three explicit verification tiers (per Tian Zhao's pre-TMLR distinction):**
1. **Local seal (Arms 1–6; `233/470` pairs, `2,282` test rows):** Locally SHA-256 sealed before first reveal; `shrunken_sum` baseline added post-hoc (marked `*`).
2. **Reproducibility check (Arms 7–9; `370/742` pairs, `6,120` test rows):** Locally SHA-256 sealed before first reveal; hashes published publicly at [`d9932bc103`](https://github.com/XxCotHGxX/mapping-model-behavior/commit/d9932bc103907527ccd562ed66857dbe103e1706) and results reproduced from a clean checkout (`d70a100`).
3. **Genuine public pre-registration (Arms 10–12; `400/800` fresh pairs, `6,480` fresh test rows):** 100% disjoint fresh prompts (`0` overlap vs `299` prior) and fresh pairs; SHA-256 hashes pushed publicly at [`44b064313b`](https://github.com/XxCotHGxX/mapping-model-behavior/commit/44b064313b00ea113836c0e58d45adc59112f853) *before* held-out `eval_20` was ever executed, revealed once.

**Central negative result on static structural maps:** Under the **uniform two-way confirmation rule** (both pair 95% CI and dyadic edit-unit 95% CI vs `shrunken_sum` must exclude zero), static structural maps are **`0 for 3`** on genuinely pre-registered fresh Arms 10–12 (including a two-way significant **`-10.2%` loss** on Arm 11 Fresh LoRA), **`0 for 3`** on Arms 7–9 reproducibility checks, and **`0 for 6` confirmed** on Arms 1–6 — **`0 for 12` confirmed overall**.

| Arm | Tier | Test / Total Pairs (Units) | Rows | Tail `>0.05` (Pairs) | Top-`K` Det (`Hits/K`) | All / Tail PI95 Cov | Add MAE | Shrunken MAE | Struct MAE | 2nd-Ord MAE | 4-Prompt Ref* | Shuf MAE | Struct vs. Shrunk (`pair` · `edit` 95% CI) | Status vs. Shrinkage |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1. Llama 36p Pilot | Local seal | 16/36 (14u) | 160 | 4 (3p) | 0/4 vs 2/4 | 85.0% / 0.0% | 0.0559 | 0.0231* (+58.7%) | 0.0239 (+57.3%) | — | — | 0.0661 (-18.2%) | -3.4% (p `[-20.5%,+2.7%]` · e `[-29.3%,+9.2%]`) | Null vs shrinkage |
| 2. Llama 320p Stratified | Local seal | 160/320 (96u) | 1600 | 11 (9p) | 2/11 vs 5/11 | 94.8% / 36.4% | 0.0179 | 0.0144* (+19.6%) | 0.0135 (+24.5%) | — | — | 0.0186 (-4.3%) | +6.1% (p `[-3.1%,+15.8%]` · e `[-5.3%,+24.5%]`) | **Unconfirmed** (`CIs cross 0`) |
| 3. GPT-2 ASPD 24p | Local seal | 12/24 (18u) | 72 | 6 (4p) | 1/6 vs 2/6 | 79.2% / 33.3% | 0.0164 | 0.0411* (-150.7%) | 0.0518 (-216.0%) | — | — | 0.0549 (-234.9%) | -26.0% (p `[-141.1%,+14.0%]` · e `[-376.1%,+31.1%]`) | Small-n overfit (`3.2×` worse) |
| 4. Qwen3 ASPD `o_proj` | Local seal | 15/30 (9u) | 150 | 95 (15p) | 57/95 vs 69/95 | 85.3% / 77.9% | 0.2621 | 0.2243* (+14.4%) | 0.2126 (+18.9%) | — | — | 0.2590 (+1.2%) | +5.2% (p `[-1.9%,+10.6%]` · e `[-7.9%,+15.9%]`) | **Unconfirmed** (`CIs cross 0`) |
| 5. Qwen3 Native `o_proj` | Local seal | 15/30 (10u) | 150 | 19 (10p) | 2/19 vs 3/19 | 84.0% / 42.1% | 0.0255 | 0.0200* (+21.5%) | 0.0227 (+11.0%) | — | — | 0.0224 (+12.5%) | -13.5% (p `[-26.2%,-0.0%]` · e `[-32.4%,+7.7%]`) | Null (shrk explains `+12.5%` shuf) |
| 6. Qwen3 Native MLP | Local seal | 15/30 (10u) | 150 | 16 (10p) | 2/16 vs 7/16 | 78.7% / 37.5% | 0.0224 | 0.0217* (+3.2%) | 0.0220 (+1.8%) | — | — | 0.0213 (+5.1%) | -1.4% (p `[-11.4%,+8.5%]` · e `[-19.4%,+17.8%]`) | Near-additive |
| 7. Llama Tail (`220` comm.) | Repro `d9932bc103` | 280/560 (175u) | 5040 | 128 (94p) | Map 40/128 · Cal 58/128 | 95.5% / 80.5% | 0.0229 | 0.0156 (+32.1%) | 0.0159 (+30.7%) | 0.0201 (+12.1%) | 0.0126 (+45.1%) | 0.0161 (+29.9%) | -2.0% (p `[-5.6%,+1.4%]` · e `[-10.7%,+3.0%]`) | Null; Shuf `44/128` > Map `40/128` |
| 8. Llama LoRA `r=4` | Repro `d9932bc103` | 45/91 (14u) | 540 | 144 (41p) | Map 98/144 · Cal 111/144 | 96.1% / 87.5% | 0.0978 | 0.0621 (+36.5%) | 0.0631 (+35.5%) | 0.0603 (+38.4%) | 0.0458 (+53.2%) | 0.0700 (+28.5%) | -1.5% (p `[-11.2%,+6.5%]` · e `[-20.1%,+12.5%]`) | Null; **4-Prompt confirmed** |
| 9. Llama Steering | Repro `d9932bc103` | 45/91 (14u) | 540 | 46 (29p) | Map 8/46 · Cal 17/46 | 93.7% / 60.9% | 0.0206 | 0.0224 (-8.6%) | 0.0256 (-23.9%) | 0.0199 (+3.8%) | 0.0174 (+15.9%) | 0.0276 (-33.5%) | -14.1% (p `[-32.2%,-1.1%]` · e `[-45.1%,+3.4%]`) | Map loses `-23.9%`; **Grad & Cal confirmed** |
| 10. Fresh Tail (`250` comm.) | Pre-reg `44b064313b` | 280/560 (155u) | 5040 | 41 (32p) | Map 9/41 · Cal 9/41 | 94.3% / 46.3% | 0.0127 | 0.0104 (+18.7%) | 0.0104 (+18.8%) | 0.0104 (+18.7%) | 0.0103 (+19.2%) | 0.0104 (+18.2%) | +0.1% (p `[-0.7%,+0.8%]` · e `[-2.0%,+1.5%]`) | Unconfirmed (`[-0.7%,+0.8%]`); **2-stage `3/280`** |
| 11. Fresh LoRA `r=4` | Pre-reg `44b064313b` | 60/120 (16u) | 720 | 112 (47p) | Map 58/112 · Cal 70/112 | 96.0% / 90.2% | 0.0506 | 0.0428 (+15.5%) | 0.0471 (+6.9%) | 0.0379 (+25.2%) | 0.0350 (+30.9%) | 0.0464 (+8.3%) | -10.2% (p `[-15.9%,-5.5%]` · e `[-26.5%,-0.7%]`) | **2-way loss (`-10.2%`)**; **4-Prompt confirmed** |
| 12. Fresh Steering | Pre-reg `44b064313b` | 60/120 (16u) | 720 | 47 (32p) | Map 21/47 · Cal 28/47 | 96.4% / 76.6% | 0.0220 | 0.0215 (+2.6%) | 0.0205 (+7.0%) | 0.0189 (+14.2%) | 0.0177 (+19.7%) | 0.0227 (-2.9%) | +4.6% (p `[-0.6%,+9.1%]` · e `[-5.4%,+12.2%]`) | Unconfirmed (`+4.6%`); **Grad & 4-Prompt confirmed** |

*`4-Prompt Ref*` probes **all `N` pairs upfront** on 4 disjoint calibration prompts before forecasting held-out `eval_20`.*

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

## 6. Neuron-Community Tail, Uniform Two-Way CI Audit & Two-Stage Triage

### 6A. Arm 7 Reproducibility Scorecard (`128` Non-Additive Rows `> 0.05` Across `94` Pairs; `175` Distinct Communities)
| Predictor | Overall MAE `[95% CI]` | Tail MAE `>0.05` | Top-128 Det (`Hits/128`) | `P@25` | `P@100` | All PI95 Cov | Tail PI95 Cov | `% vs. Add` | `% vs. Shrunk (Pair CI · Edit CI)` | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `additive` | 0.0229 `[0.0181, 0.0287]` | 0.3246 | 13/128 (10.2%) | 20.0% | 13.0% | 95.1% | 62.5% | +0.0% | -47.2% (`[-69.6%,-30.9%]` · `[-80.8%,-16.3%]`) | `loss_or_null` |
| `shrunken_sum` | 0.0156 `[0.0129, 0.0192]` | 0.1406 | 43/128 (33.6%) | 60.0% | 32.0% | 95.5% | 75.0% | **+32.1%** | +0.0% (reference) | `reference` |
| `shuffled_control` | 0.0161 | 0.1403 | 44/128 (34.4%) | 60.0% | 33.0% | 95.1% | 74.2% | +29.9% | -3.2% (`[-4.5%,-2.1%]` · `[-6.8%,-1.0%]`) | `loss_or_null` |
| `map_structural` | 0.0159 `[0.0134, 0.0193]` | 0.1197 | 40/128 (31.2%) | 64.0% | 31.0% | 95.5% | 80.5% | +30.7% | -2.0% (`[-5.6%,+1.4%]` · `[-10.7%,+3.0%]`) | `loss_or_null` |
| `second_order_grad` | 0.0201 | 0.2946 | 34/128 (26.6%) | 68.0% | 29.0% | 95.4% | 75.8% | +12.1% | -29.3% (`[-114.4%,+12.9%]` · `[-152.4%,+21.1%]`) | `loss_or_null` |
| `few_prompt_pair_cal`* | **0.0126** | **0.0365** | **58/128 (45.3%)** | **100.0%** | **51.0%** | 95.4% | 78.1% | **+45.1%** | **+19.1%** (`[+4.6%,+32.9%]` · `[-12.5%,+49.4%]`) | **`pair_only_edit_unconfirmed`** |

*Note on detection vs. coverage:* `80.5%` (`103/128`) is conformal 95% interval coverage on tail rows (intervals widen with `|ΔA|+|ΔB|`), **not** collision detection. On top-`128` collision detection, `map_structural` catches **`40/128` (`31.2%`)** while `shuffled_control` catches **`44/128` (`34.4%`)** and `few_prompt_pair_cal` catches **`58/128` (`45.3%`; `25/25` at `K=25`)**.

### 6B. Uniform Two-Way CI Table Across Key Predictors (Same Standard Applied to Every Method)
To avoid applying stricter intervals to `map_structural` than to `few_prompt_pair_cal` or `second_order_grad`, every predictor is graded by the identical rule: `two_way_confirmed` requires both **pair 95% CI > 0** AND **edit-unit 95% CI > 0** over `shrunken_sum`.

| Arm | Predictor | `% vs. Shrunk` | Pair 95% CI | Edit-Unit 95% CI | Uniform Verdict |
|---|---|---:|---|---|---|
| Arm 7 Tail | `map_structural` | -2.0% | `[-5.6%, +1.4%]` | `[-10.7%, +3.0%]` | `loss_or_null` |
| Arm 7 Tail | `few_prompt_pair_cal` | +19.1% | `[+4.6%, +32.9%]` | `[-12.5%, +49.4%]` | `pair_only_edit_unconfirmed` |
| Arm 7 Disjoint | `second_order_grad` | +9.5% | `[+3.4%, +15.5%]` | `[-1.9%, +21.8%]` | `pair_only_edit_unconfirmed` |
| Arm 8 LoRA | `map_structural` | -1.5% | `[-11.2%, +6.5%]` | `[-20.1%, +12.5%]` | `loss_or_null` |
| Arm 8 LoRA | `few_prompt_pair_cal` | +26.3% | `[+17.7%, +33.8%]` | `[+7.3%, +41.5%]` | `two_way_confirmed` |
| Arm 9 Steering | `map_structural` | -14.1% | `[-32.2%, -1.1%]` | `[-45.1%, +3.4%]` | `loss_or_null` |
| Arm 9 Steering | `second_order_grad` | +11.4% | `[+4.5%, +18.0%]` | `[+0.3%, +22.7%]` | `two_way_confirmed` |
| Arm 9 Steering | `few_prompt_pair_cal` | +22.5% | `[+16.6%, +28.7%]` | `[+13.1%, +32.0%]` | `two_way_confirmed` |
| Arm 10 Fresh Tail | `map_structural` | +0.1% | `[-0.7%, +0.8%]` | `[-2.0%, +1.5%]` | `unconfirmed` |
| Arm 10 Fresh Tail | `few_prompt_pair_cal` | +0.6% | `[+0.3%, +0.9%]` | `[-0.1%, +1.2%]` | `pair_only_edit_unconfirmed` |
| Arm 11 Fresh LoRA | `map_structural` | -10.2% | `[-15.9%, -5.5%]` | `[-26.5%, -0.7%]` | `loss_or_null` |
| Arm 11 Fresh LoRA | `second_order_grad` | +11.5% | `[+4.0%, +19.0%]` | `[-6.5%, +22.0%]` | `pair_only_edit_unconfirmed` |
| Arm 11 Fresh LoRA | `few_prompt_pair_cal` | +18.2% | `[+8.4%, +27.7%]` | `[+3.8%, +32.6%]` | `two_way_confirmed` |
| Arm 12 Fresh Steering | `map_structural` | +4.6% | `[-0.6%, +9.1%]` | `[-5.4%, +12.2%]` | `unconfirmed` |
| Arm 12 Fresh Steering | `second_order_grad` | +12.0% | `[+8.6%, +15.1%]` | `[+3.8%, +16.8%]` | `two_way_confirmed` |
| Arm 12 Fresh Steering | `few_prompt_pair_cal` | +17.6% | `[+11.8%, +22.8%]` | `[+4.1%, +28.2%]` | `two_way_confirmed` |

* **Stratum dissociation in Arm 7 (`scripts/12`):** On **Cross-Layer Disjoint (`59` tail / `42` pairs across `74` edits)**, `second_order_grad` is `+9.5%` vs `shrunken_sum` (**`pair_only_edit_unconfirmed`**; edit CI `[-1.9%, +21.8%]`). On **Overlap / Same-Band (`49` tail / `34` pairs across `97` edits)**, quadratic Taylor extrapolation overshoots badly (**`-65.8%`** vs `shrunken_sum`, `na_mae=0.7310`).

### 6C. Two-Stage Collision-Triage Pipeline: `Shrunken Sum` Orders (0 Joint Runs) → `4-Prompt` Confirms
Ranking directly by `few_prompt_pair_cal` requires having **already run all `N` pairs on 4 prompts**; it is shown strictly as a **reference measurement**, *not* as "pairs tried." The fair zero-joint-run triage comparison is **`shrunken_sum` vs. exact negative-hypergeometric `Random Order` (`m(N+1)/(K+1)`) vs. `Solo Size` (`additive`) vs. `Map Structural`**.

| Arm & Threshold | Colliding (Need ≥90%) | Random Order `E[draws]` | Solo Size (0 joint) | Shrunken Sum (0 joint) | Shuffled (0 joint) | Map Struct (0 joint) | 2nd-Ord Grad (0 joint) | **Two-Stage (`Shrunken` → `4-Prompt`)** | 4-Prompt Ref *(all `N` probed)* |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm 7 Tail (`τ=0.10`) [repro] | 12/280 (need 11) | 237.8/280 (84.9%) | 202/280 (72.1%) | 34/280 (12.1%) | 35/280 (12.5%) | 35/280 (12.5%) | 40/280 (14.3%) | **34/280** (87.9% saved) | 12/280 *(probed 280)* |
| Arm 7 Tail (`τ=0.05`) [repro] | 94/280 (need 85) | 251.4/280 (89.8%) | 227/280 (81.1%) | 215/280 (76.8%) | 208/280 (74.3%) | 198/280 (70.7%) | 216/280 (77.1%) | **215/280** (23.2% saved) | 199/280 *(probed 280)* |
| Arm 8 LoRA (`τ=0.10`) [repro] | 30/45 (need 27) | 40.1/45 (89.0%) | 33/45 (73.3%) | 35/45 (77.8%) | 32/45 (71.1%) | 35/45 (77.8%) | 28/45 (62.2%) | **35/45** (22.2% saved) | 27/45 *(probed 45)* |
| Arm 8 LoRA (`τ=0.05`) [repro] | 41/45 (need 37) | 40.5/45 (90.1%) | 38/45 (84.4%) | 40/45 (88.9%) | 40/45 (88.9%) | 41/45 (91.1%) | 40/45 (88.9%) | **40/45** (11.1% saved) | 40/45 *(probed 45)* |
| Arm 9 Steering (`τ=0.10`) [repro] | 5/45 (need 5) | 38.3/45 (85.2%) | 39/45 (86.7%) | 30/45 (66.7%) | 45/45 (100.0%) | 20/45 (44.4%) | 15/45 (33.3%) | **30/45** (33.3% saved) | 11/45 *(probed 45)* |
| Arm 9 Steering (`τ=0.05`) [repro] | 29/45 (need 27) | 41.4/45 (92.0%) | 42/45 (93.3%) | 42/45 (93.3%) | 43/45 (95.6%) | 39/45 (86.7%) | 43/45 (95.6%) | **42/45** (6.7% saved) | 39/45 *(probed 45)* |
| Arm 10 Fresh Tail (`τ=0.10`) [pre-reg] | 3/280 (need 3) | 210.8/280 (75.3%) | 130/280 (46.4%) | 3/280 (1.1%) | 3/280 (1.1%) | 3/280 (1.1%) | 5/280 (1.8%) | **3/280** (98.9% saved) | 3/280 *(probed 280)* |
| Arm 10 Fresh Tail (`τ=0.05`) [pre-reg] | 32/280 (need 29) | 246.9/280 (88.2%) | 203/280 (72.5%) | 161/280 (57.5%) | 161/280 (57.5%) | 186/280 (66.4%) | 159/280 (56.8%) | **161/280** (42.5% saved) | 136/280 *(probed 280)* |
| Arm 11 Fresh LoRA (`τ=0.10`) [pre-reg] | 36/60 (need 33) | 54.4/60 (90.7%) | 56/60 (93.3%) | 50/60 (83.3%) | 44/60 (73.3%) | 54/60 (90.0%) | 48/60 (80.0%) | **50/60** (16.7% saved) | 42/60 *(probed 60)* |
| Arm 11 Fresh LoRA (`τ=0.05`) [pre-reg] | 47/60 (need 43) | 54.6/60 (91.1%) | 56/60 (93.3%) | 50/60 (83.3%) | 50/60 (83.3%) | 54/60 (90.0%) | 50/60 (83.3%) | **50/60** (16.7% saved) | 50/60 *(probed 60)* |
| Arm 12 Fresh Steering (`τ=0.10`) [pre-reg] | 14/60 (need 13) | 52.9/60 (88.1%) | 26/60 (43.3%) | 33/60 (55.0%) | 58/60 (96.7%) | 39/60 (65.0%) | 25/60 (41.7%) | **33/60** (45.0% saved) | 17/60 *(probed 60)* |
| Arm 12 Fresh Steering (`τ=0.05`) [pre-reg] | 32/60 (need 29) | 53.6/60 (89.3%) | 49/60 (81.7%) | 51/60 (85.0%) | 55/60 (91.7%) | 48/60 (80.0%) | 48/60 (80.0%) | **51/60** (15.0% saved) | 52/60 *(probed 60)* |

* **Candid reading of the triage table:** Large savings from `shrunken_sum` ordering appear specifically in the **sparse neuron-community `τ = 0.10` rows**: **Arm 7 (`34` checks instead of `280`, vs `237.8` random and `202` solo size)** and **Arm 10 Fresh Pre-Reg (`3` checks instead of `280`, vs `210.8` random and `130` solo size; small `n = 3` positive set)**. Across denser/smaller real-edit arms (`Arm 8`: `35/45`, `Arm 11`: `50/60`, `Arm 9`: `30/45`, `Arm 12`: `33/60` where solo size is `26/60`) and at the softer `τ = 0.05` threshold (`161–215/280`, `40–51` of `45–60`), savings are modest or absent.

---

## 7. Real-Edit Composition Reproducibility Check: Arms 8–9 (`scripts/11` & `scripts/12`)

Both arms test all **`45` held-out pairs** (`540` test rows) drawn from **`14` distinct adapters** (Arm 8) or **`14` distinct vectors** (Arm 9: `10` contrastive + `4` norm-matched random controls) over disjoint `fit_20` / `cal_4` / `eval_20` splits.
* **Arm 8 — Rank-4 LoRA `down_proj` Adapters (`144` tail rows across `41` pairs, `14` adapters)**: `shrunken_sum` (`0.0621`, `+36.5%`) ties `map_structural` (`0.0631`, `-1.5%`, `loss_or_null`). **`few_prompt_pair_cal` (`0.0458`)** is `+26.3%` vs `shrunken_sum` (**`two_way_confirmed`**, edit CI `[+7.3%, +41.5%]`).
* **Arm 9 — Contrastive Activation Steering (`46` tail rows across `29` pairs, `14` vectors)**: `map_structural` (`0.0256`, **`-23.9%` vs. additive**; `-14.1%` vs `shrunken_sum`) and `shrunken_sum` (`0.0224`, **`-8.6%` vs. additive**) both lose to simple addition (`0.0206`). `second_order_grad` (`0.0199`) is **`+11.4%` vs `shrunken_sum` (`two_way_confirmed`, pair `[+4.5%, +18.0%]`, edit `[+0.3%, +22.7%]`)** only because `shrunken_sum` degraded below addition; vs. simple addition, `second_order_grad` is **`+3.8%` (pair `[-6.9%, +13.6%]`, null)**. Norm-matched random vectors induced `0.070` off-target logits vs `0.107` contrastive (~65%).

---

## 7B. Genuinely Pre-Registered Fresh Run: Arms 10–12 (`scripts/13` → Push `44b064313b` → `scripts/14`)

To earn the **pre-registered** label prospectively, Arms 10–12 used a **100% disjoint prompt bank** (`204` fresh prompt texts vs `299` prior prompt texts; `0` overlap), **0 overlap with the `890` prior Goodfire pairs** (Arm 10), fresh LoRA layer bands `[4..9], [10..15], [14..19], [20..25]` & seeds `3100+` (Arm 11), and fresh steering layers `{10, 14, 18}` (Arm 12). Stage-1 SHA-256 hashes (`results/forecasts/PREREGISTERED_FRESH_HASHES.json`) were committed and pushed to public GitHub at **`44b064313b`** *before* any held-out `eval_20` test outcome was evaluated, then revealed **once**.

* **Arm 10 — Fresh Goodfire Tail (`280/560` fresh pairs spanning `155` communities, `5,040` rows, `41` tail `>0.05` across `32` pairs; `3` colliding pairs `>0.10`)**:
  * `additive` = `0.0127` → `shrunken_sum` = `0.0104` (`+18.7%`).
  * `map_structural` = `0.0104` (`+0.1%` vs `shrunken_sum`, pair `[-0.7%, +0.8%]`, edit `[-2.0%, +1.5%]` — **`unconfirmed`**).
  * `second_order_grad` = `0.0104` (`-0.0%` vs `shrunken_sum`, null).
  * `few_prompt_pair_cal` = `0.0103` (`+0.6%` vs `shrunken_sum`, pair `[+0.3%, +0.9%]`, edit `[-0.1%, +1.2%]` — **`pair_only_edit_unconfirmed`**).
  * *Triage at `τ = 0.10` (`3/3` colliding pairs):* `shrunken_sum` places all `3` in its first **`3/280` (`1.1%`)** pairs (vs `210.8` random, `130` solo size), though `n = 3` is small so treat the percentage cautiously.
* **Arm 11 — Fresh Rank-4 LoRA (`60/120` fresh pairs across `16` adapters, `720` rows, `112` tail `>0.05` across `47` pairs)**:
  * `map_structural` (`0.0471`) **significantly loses** to `shrunken_sum` (`0.0428`): **`-10.2%`** (pair `[-15.9%, -5.5%]`, edit `[-26.5%, -0.7%]` — **`loss_or_null`**, two-way significant loss!).
  * `second_order_grad` (`0.0379`) is `+11.5%` vs `shrunken_sum` (pair `[+4.0%, +19.0%]`, edit `[-6.5%, +22.0%]` — **`pair_only_edit_unconfirmed`**; `+25.2%` vs addition).
  * `few_prompt_pair_cal` (`0.0350`) is **`+18.2%` vs `shrunken_sum`** (pair `[+8.4%, +27.7%]`, edit `[+3.8%, +32.6%]` — **`two_way_confirmed`**).
* **Arm 12 — Fresh Contrastive Steering (`60/120` fresh pairs across `16` vectors [`12` contrastive at `L10/L14/L18` + `4` random], `720` rows, `47` tail `>0.05` across `32` pairs)**:
  * `map_structural` (`0.0205`) vs `shrunken_sum` (`0.0215`): `+4.6%` (pair `[-0.6%, +9.1%]`, edit `[-5.4%, +12.2%]` — **`unconfirmed`**).
  * `second_order_grad` (`0.0189`): **`+12.0%` vs `shrunken_sum`** (pair `[+8.6%, +15.1%]`, edit `[+3.8%, +16.8%]` — **`two_way_confirmed`**; `+14.2%` vs addition, pair `[+3.4%, +23.4%]`, edit `[-5.5%, +29.2%]`).
  * `few_prompt_pair_cal` (`0.0177`): **`+17.6%` vs `shrunken_sum`** (pair `[+11.8%, +22.8%]`, edit `[+4.1%, +28.2%]` — **`two_way_confirmed`**; `+19.7%` vs addition).
  * *Random-vector drift replication:* Norm-matched random vectors induced **`0.082`** off-target logits vs `0.116` contrastive (~70% of contrastive off-target magnitude, replicating Arm 9's ~65% at fresh layers).

---

## 8. Related Work (Verified Against Full Papers) & TMLR / AI-Use Statement

* **Ma, Mei & Sala (`arXiv:2610.21261v2`, *Behavioral Compositionality of Sparse Autoencoder Representations*)**: Quantify `SAR_r` (SAE Additivity Residuals) over the top `K = 16` active SAE features per prompt using `384` sampled coalitions (`256` fit / `128` eval; `137` Walsh/Fourier pairwise coefficients vs `17` first-order, App. B.3) across 18 model/behavior settings and `1,024` sampled CorrSteer coalitions (`512` fit / `512` eval) on `1,400`-item MMLU-Pro (`0.5874 → 0.7790` rank fidelity, §4.6 Table 1). `SAR_1` is essentially uncorrelated with SAE reconstruction error `FVU_x` (Spearman `-0.114` to `+0.028`, §4.7 Table 2) and decreases with depth (§4.5). Crucially, their pairwise gains fit to *hundreds of observed joint coalition responses*—motivating our two-stage pipeline (`shrunken_sum` ordering with 0 joint runs → `4-prompt` confirmation) rather than zero-shot static wiring maps.
* **Vaidyanathan, Arbour, Niekum, Mueller & Jensen (`arXiv:2606.27510v2`, NeurIPS 2026, *The Curse of Multiple Mediators: Hidden Interaction Effects in Activation Patching*)**: Prove noising `NIE = PIE + INT` (Prop. 3.1), express `INT = δ_M^T H̄ δ_B` bounded by `||δ_M|| ||δ_B|| max_{z ∈ P} ||∇²Ψ(z)||` over the clean-corrupt parallelogram `P` (Prop. 3.2; `|INT| < 10^-5` on `99/129` Tracr programs), and show multi-component `xINT(T)` is invisible to per-head measurement (Thm. 4.1; `144`-head GPT-2 IOI knockout `3.68` vs `26`-head circuit `4.75`, `xINT = -2.52`). That explains both why non-structural `shrunken_sum` captures norm-product scaling and why clean-origin `second_order_grad` overshoots under same-layer saturation where `H(z_0) ≠ H̄`.
* **Malla, Choi & Choi (`arXiv:2609.06951v4`, *Steering Interference Reflects the Model's Defaults, Not the Behavior Directions*)**: Evaluate an LLM-judged `20`-behavior (`380` ordered pairs) interference matrix across `10` instruction-tuned (`1.5B–72B`) and `4` base models using **leave-one-behavior-out CV** (`38` pairs withheld). Geometry gives held-out `R² ≤ 0.15` across difference-of-means, linear probes, and 3D concept cones (Tables 1 & 5); `0.68` of norm (`0.46` of squared energy) is antisymmetric/one-way; orthogonalization and norm-anchoring both fail (§7). Matched random pushes reproduce the susceptibility ranking at `ρ = 0.90` on `Qwen2.5-7B` vs `0.36–0.51` on `Llama-3.1-8B-Instruct` (Fig. 4a / §8), and base models largely lack post-trained refusal/sycophancy sinks. Our base `Llama-3.1-8B` Arms 9 & 12 corroborate geometric failure and strong random-vector off-target drift (`65%–70%` of contrastive magnitude) across disjoint layers (`L12/L20` and `L10/L14/L18`).
* **Kolbeinsson et al. (`arXiv:2407.06483v2`, ICLR 2025, *Composable Interventions for Language Models*)**: Evaluate **`417` sequential compositions** across `10` methods in knowledge editing (`MEMIT`, `LoRA`, finetuning on `zsRE`), compression (`Wanda`, `SparseGPT`, `GPTQ`, `AWQ`), and unlearning (`GA`, `GD`, `RMU` on `WMDP`) on `Llama-3-8B`, `Mistral-7B-Instruct`, and `Yi-1.5-9B-Chat`, introducing Order-free Error and Order Sensitivity. They show `LoRA` composes poorly (`4` wins vs `14` for `MEMIT`, Table 2) and that aggregate MMLU masks composition failures (§4.1 & §4.4). Our 12-arm study provides the complementary micro-level baseline (`shrunken_sum` triage + `4-prompt` confirmation).
* **Scale-up policy**: Larger-model (`27B–70B`) experiments remain on hold; when multi-GPU scale-up is revisited, target models with established public catalogs (`Gemma-2-27B` Gemma Scope or cataloged `Llama-3.3-70B`) with `shrunken_sum` triage and `4-prompt` confirmation included from day one.
* **TMLR submission & AI-tool use statement**: Targeted for **TMLR** (double-blind review will use an anonymized repository export). Generative AI tools assisted with code scaffolding, automated auditing checks, literature retrieval/verification, and draft editing; all empirical results, SHA-256 hashes, tables, and plots are generated deterministically by the repository scripts from saved experiment artifacts, and all cited related-work claims were checked against full PDFs.

