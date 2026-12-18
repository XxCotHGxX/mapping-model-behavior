# Empirical Results: When Does Internal Structure Predict Interactions Between AI Edits?

*A pre-registered, sealed negative result on static structural maps across **9 sealed arms** (**`603` test pairs / `1,212` total pairs, `8,402` test rows**) executed locally on an **NVIDIA GeForce RTX 5090 (32 GB VRAM)** using public weights (`GPT-2 Small`, `Llama-3.1-8B`, `Qwen3-8B`).*

---

## Master 9-Arm Sealed Pre-Reveal Scorecard (`tau = 0.05` Logits)

* **Public pre-registration (`Arms 7–9`)**: Clean-checkout forecasts were SHA-256-sealed and pushed to GitHub (`https://github.com/XxCotHGxX/mapping-model-behavior`, commit `d9932bc103`) **before** any held-out `eval_20` test pair was executed (`603` test pairs / `1,212` total pairs, `8,402` test rows across all 9 arms).
* **Central negative result on static structural maps**: Against an explicit **pre-sealed `shrunken_sum` baseline**, `map_structural` is **`0 for 3`** on Arms 7–9. Across legacy Arms 1–6 (using post-hoc `shrunken_sum` marked `*` + pair/edit 95% CIs), **`0 of 6`** arms show a confirmed edge over `shrunken_sum` (Arms 2 and 4 both cross zero under pair and edit resampling and are marked **Unconfirmed**). By contrast, an empirical **4-prompt pair trial (`few_prompt_pair_cal`)** consistently lowers error across all interacting arms and anchors the practical reference baseline.

| Sealed Arm | Test / Total Pairs (Test Units) | Rows | Tail `>0.05` (Pairs) | Top-`K` Det (`Hits/K`) | All / Tail PI95 Cov | Add MAE | Shrunken MAE | Struct MAE | 2nd-Ord MAE | 4-Prompt MAE | Shuf MAE | Struct Margin vs. Shrunk (`pair` · `edit` 95% CI) | Status vs. Shrinkage |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1. Llama 36p Pilot | 16/36 (14u) | 160 | 4 (3p) | 0/4 vs 2/4 | 85.0% / 0.0% | 0.0559 | 0.0231* (+58.7%) | 0.0239 (+57.3%) | — | — | 0.0661 (-18.2%) | -3.4% (p `[-20.5%,+2.7%]` · e `[-29.3%,+9.2%]`) | Null vs shrinkage |
| 2. Llama 320p Stratified | 160/320 (96u) | 1600 | 11 (9p) | 2/11 vs 5/11 | 94.8% / 36.4% | 0.0179 | 0.0144* (+19.6%) | 0.0135 (+24.5%) | — | — | 0.0186 (-4.3%) | +6.1% (p `[-3.1%,+15.8%]` · e `[-5.3%,+24.5%]`) | **Unconfirmed** (`[-3.1%, +15.8%]` pair) |
| 3. GPT-2 ASPD 24p | 12/24 (18u) | 72 | 6 (4p) | 1/6 vs 2/6 | 79.2% / 33.3% | 0.0164 | 0.0411* (-150.7%) | 0.0518 (-216.0%) | — | — | 0.0549 (-234.9%) | -26.0% (p `[-141.1%,+14.0%]` · e `[-376.1%,+31.1%]`) | Small-n overfit (`3.2×` worse) |
| 4. Qwen3 ASPD `o_proj` | 15/30 (9u) | 150 | 95 (15p) | 57/95 vs 69/95 | 85.3% / 77.9% | 0.2621 | 0.2243* (+14.4%) | 0.2126 (+18.9%) | — | — | 0.2590 (+1.2%) | +5.2% (p `[-1.9%,+10.6%]` · e `[-7.9%,+15.9%]`) | **Unconfirmed** (`[-1.9%, +10.6%]` pair) |
| 5. Qwen3 Native `o_proj` | 15/30 (10u) | 150 | 19 (10p) | 2/19 vs 3/19 | 84.0% / 42.1% | 0.0255 | 0.0200* (+21.5%) | 0.0227 (+11.0%) | — | — | 0.0224 (+12.5%) | -13.5% (p `[-26.2%,-0.0%]` · e `[-32.4%,+7.7%]`) | Null (shrk explains `+12.5%` shuf) |
| 6. Qwen3 Native MLP | 15/30 (10u) | 150 | 16 (10p) | 2/16 vs 7/16 | 78.7% / 37.5% | 0.0224 | 0.0217* (+3.2%) | 0.0220 (+1.8%) | — | — | 0.0213 (+5.1%) | -1.4% (p `[-11.4%,+8.5%]` · e `[-19.4%,+17.8%]`) | Near-additive |
| 7. Llama Tail (`220` comm.) | 280/560 (175u) | 5040 | 128 (94p) | Map 40/128 · Cal 58/128 | 95.5% / 80.5% | 0.0229 | 0.0156 (+32.1%) | 0.0159 (+30.7%) | 0.0201 (+12.1%) | 0.0126 (+45.1%) | 0.0161 (+29.9%) | -2.0% (p `[-5.6%,+1.4%]` · e `[-10.7%,+3.0%]`) | Null vs `shrk`; Shuf `44/128` > Map `40/128`; **4-Prompt wins** |
| 8. Llama LoRA `r=4` | 45/91 (14u) | 540 | 144 (41p) | Map 98/144 · Cal 111/144 | 96.1% / 87.5% | 0.0978 | 0.0621 (+36.5%) | 0.0631 (+35.5%) | 0.0603 (+38.4%) | 0.0458 (+53.2%) | 0.0700 (+28.5%) | -1.5% (p `[-11.2%,+6.5%]` · e `[-20.1%,+12.5%]`) | Null vs `shrk`; **4-Prompt wins** (`+26.3%` both CIs > 0) |
| 9. Llama Steering | 45/91 (14u) | 540 | 46 (29p) | Map 8/46 · Cal 17/46 | 93.7% / 60.9% | 0.0206 | 0.0224 (-8.6%) | 0.0256 (-23.9%) | 0.0199 (+3.8%) | 0.0174 (+15.9%) | 0.0276 (-33.5%) | -14.1% (p `[-32.2%,-1.1%]` · e `[-45.1%,+3.4%]`) | Map loses `-23.9%`; Grad `+3.8%` vs add; **4-Prompt wins** |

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

## 6. Collision-Enriched `128`-Tail Llama Study, Two-Way CIs & 90%-Triage (`scripts/11` & `scripts/12`)

To replace the sparse 11-row tail of Arm 2 (`36.4%` uncalibrated tail PI coverage), we pooled **`220` Goodfire communities** across `6` tasks (`cal_4` vs. disjoint `eval_20`, `× 3` scales `α ∈ {0.5, 0.8, 1.0}`), pre-sealing **`5040` test predictions (`280` test pairs spanning `175` distinct communities)** publicly at commit `d9932bc103` before reveal.

### 6A. Full Predictor Scorecard (`128` Non-Additive Rows `> 0.05` Across `94` Pairs; `24` Rows `> 0.10` Across `12` Pairs)
| Predictor | Overall MAE `[95% CI]` | Tail MAE `>0.05` | Top-128 Det (`Hits/128`) | `P@25` | `P@100` | All PI95 Cov | Tail PI95 Cov | `% vs. Add` | `% vs. Shrunk (Pair CI · Edit CI)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `additive` | 0.0229 `[0.0181, 0.0287]` | 0.3246 | 13/128 (10.2%) | 20.0% | 13.0% | 95.1% | 62.5% | +0.0% | -47.2% (`[-69.6%,-30.9%]` · `[-80.8%,-16.3%]`) |
| `shrunken_sum` | 0.0156 `[0.0129, 0.0192]` | 0.1406 | 43/128 (33.6%) | 60.0% | 32.0% | 95.5% | 75.0% | **+32.1%** | +0.0% (reference) |
| `shuffled_control` | 0.0161 | 0.1403 | 44/128 (34.4%) | 60.0% | 33.0% | 95.1% | 74.2% | +29.9% | -3.2% (`[-4.5%,-2.1%]` · `[-6.8%,-1.0%]`) |
| `map_structural` | 0.0159 `[0.0134, 0.0193]` | 0.1197 | 40/128 (31.2%) | 64.0% | 31.0% | 95.5% | 80.5% | +30.7% | -2.0% (`[-5.6%,+1.4%]` · `[-10.7%,+3.0%]`) |
| `second_order_grad` | 0.0201 | 0.2946 | 34/128 (26.6%) | 68.0% | 29.0% | 95.4% | 75.8% | +12.1% | -29.3% (`[-114.4%,+12.9%]` · `[-152.4%,+21.1%]`) |
| `few_prompt_pair_cal` | **0.0126** | **0.0365** | **58/128 (45.3%)** | **100.0%** | **51.0%** | 95.4% | 78.1% | **+45.1%** | **+19.1%** (`[+4.6%,+32.9%]` · `[-12.5%,+49.4%]`) |

*Note on detection vs. coverage:* `80.5%` (`103/128`) is conformal 95% interval coverage on tail rows (intervals widen with `|ΔA|+|ΔB|`), **not** collision detection. On top-`128` collision detection, `map_structural` catches **`40/128` (`31.2%`)** while `shuffled_control` catches **`44/128` (`34.4%`)** and `few_prompt_pair_cal` catches **`58/128` (`45.3%`; `25/25` at `K=25`)**. Sensitivity at `τ = 0.10` (`24` tail rows across `12` pairs): `map_structural` tail PI95 coverage = `70.8%`, `nonadd_mae` = `0.5397` vs `shrunken_sum` `0.6424` vs `few_prompt_pair_cal` `0.0970`.

### 6B. Stratum Dissociation: Overlapping vs. Cross-Layer Disjoint Pairs
* **Co-active Cross-Layer Disjoint (`1980` rows, `59` tail / `42` pairs across `74` edits)**: **`second_order_grad` beats `shrunken_sum` by `+9.5%`** (pair CI `[+3.4%, +15.5%]`, edit CI `[-1.9%, +21.8%]`; tail MAE `0.0250` vs `0.0307`) and `few_prompt_pair_cal` gets **`+17.2%` vs `shrunken_sum`** (pair CI `[+9.2%, +24.5%]`, edit CI `[-8.2%, +39.8%]`).
* **Co-active Overlapping / Same-Band (`1980` rows, `49` tail / `34` pairs across `97` edits)**: Quadratic Taylor extrapolation (`second_order_grad`) overshoots under hard saturation (`-65.8%` vs `shrunken_sum`, `na_mae=0.7310`), while `few_prompt_pair_cal` reaches **`+31.1%` vs `shrunken_sum`** (`0.0613` tail MAE).

### 6C. Practical Triage Framing: How Many Pairs Must Be Tried to Catch 90% of Collisions?
Sorting held-out test pairs descending by each rule's pre-reveal interaction score `max |pred - add|` (or `|ΔA + ΔB|` for `additive`):

| Arm & Threshold | Colliding Pairs (Need ≥90%) | Additive Magnitude | Shrunken Sum | Shuffled Ctrl | Map Structural | 2nd-Ord Grad | 4-Prompt Trial |
|---|---|---:|---:|---:|---:|---:|---:|
| Arm 7 Tail (`τ=0.10`) | 12/280 (need 11) | 202/280 (72.1%) | 34/280 (12.1%) | 35/280 (12.5%) | 35/280 (12.5%) | 40/280 (14.3%) | 12/280 (4.3%) |
| Arm 7 Tail (`τ=0.05`) | 94/280 (need 85) | 227/280 (81.1%) | 215/280 (76.8%) | 208/280 (74.3%) | 198/280 (70.7%) | 216/280 (77.1%) | 199/280 (71.1%) |
| Arm 8 LoRA (`τ=0.10`) | 30/45 (need 27) | 33/45 (73.3%) | 35/45 (77.8%) | 32/45 (71.1%) | 35/45 (77.8%) | 28/45 (62.2%) | 27/45 (60.0%) |
| Arm 8 LoRA (`τ=0.05`) | 41/45 (need 37) | 38/45 (84.4%) | 40/45 (88.9%) | 40/45 (88.9%) | 41/45 (91.1%) | 40/45 (88.9%) | 40/45 (88.9%) |
| Arm 9 Steering (`τ=0.10`) | 5/45 (need 5) | 39/45 (86.7%) | 30/45 (66.7%) | 45/45 (100.0%) | 20/45 (44.4%) | 15/45 (33.3%) | 11/45 (24.4%) |
| Arm 9 Steering (`τ=0.05`) | 29/45 (need 27) | 42/45 (93.3%) | 42/45 (93.3%) | 43/45 (95.6%) | 39/45 (86.7%) | 43/45 (95.6%) | 39/45 (86.7%) |

---

## 7. Sealed Real-Edit Composition: Rank-4 LoRA & Contrastive Steering (`scripts/11` & `scripts/12`)

Both arms test all **`45` held-out pairs** (`540` test rows) drawn from **`14` distinct adapters** (Arm 8: `10` band-separated negative adapters + `4` overlapping/positive adapters) or **`14` distinct vectors** (Arm 9: `10` contrastive behavioral vectors + `4` norm-matched random controls) over strictly disjoint `fit_20` / `cal_4` / `eval_20` splits.
* **Arm 8 — Rank-4 LoRA `down_proj` Adapters (`144` tail rows across `41` pairs, `14` adapters)**:
  * `additive` MAE = `0.0978` → `shrunken_sum` = `0.0621` (`+36.5%`), tying `map_structural` = `0.0631` (`-1.5%` vs `shrunken_sum`, pair `[-11.2%, +6.5%]`, edit `[-20.1%, +12.5%]`). `second_order_grad` reaches `0.0603` (`+3.0%` vs `shrunken_sum`, pair `[-8.2%, +11.9%]`), and **`few_prompt_pair_cal` wins at `0.0458`** (`+53.2%` vs add; **`+26.3%` vs `shrunken_sum`**, pair `[+17.7%, +33.8%]`, edit `[+7.3%, +41.5%]`).
* **Arm 9 — Contrastive Activation Steering (`46` tail rows across `29` pairs, `14` vectors)**:
  * `map_structural` (`0.0256`, **`-23.9%` vs. additive**; `-14.1%` vs `shrunken_sum`, pair `[-32.2%, -1.1%]`, edit `[-45.1%, +3.4%]`) and `shrunken_sum` (`0.0224`, **`-8.6%` vs. additive**) both **lose to simple addition (`0.0206`)**.
  * Against `additive`, `second_order_grad` (`0.0199`) is only **`+3.8%` (pair `[-6.9%, +13.6%]`, null)**—its `+11.4%` (`[+4.5%, +18.0%]`) margin over `shrunken_sum` occurs only because `shrunken_sum` itself degraded below addition. Only **`few_prompt_pair_cal` (`0.0174`) beats simple addition cleanly (`+15.9%`, CI `[+7.3%, +23.0%]`; `+22.5%` vs `shrunken_sum`, pair `[+16.6%, +28.7%]`, edit `[+13.1%, +32.0%]`)**.
  * **`arXiv:2609.06951` single-vector check**: Contrastive vectors shifted target logits by `1.207` (`0.107` off-target), while **norm-matched random Gaussian vectors** induced `0.070` logits of off-target shift (~65% of contrastive vectors' off-target magnitude).

---

## 8. Literature Positioning (Verified Against Full Abstracts) & Next-Step Stance

* **Ma, Mei & Sala (`arXiv:2610.21261v2`, *Behavioral Compositionality of Sparse Autoencoder Representations*)**: Show that learned SAE coordinates exhibit lower first-order SAE Additivity Residuals (SAR) than matched rotations and that pairwise interaction models boost combination ranking (`0.587 → 0.779` on MMLU-Pro)—crucially by fitting pairwise models on **observed subset behavioral responses**, rather than predicting interactions zero-shot from static map geometry alone. Our negative result (`0/3` sealed wins for static map features over `shrunken_sum`) paired with `few_prompt_pair_cal`'s dominance directly matches this distinction.
* **Vaidyanathan et al. (`arXiv:2606.27510v2`, *The Curse of Multiple Mediators: Hidden Interaction Effects in Activation Patching*)**: Prove that activation-patching indirect effects embed interaction terms (`INT`) that vanish only in locally affine regimes and scale with activation distance, motivating empirical combinatorial search over greedy component sums. Our Step 9 stratum split (smooth cross-layer cascades vs. saturating overlaps) and our 90%-collision pair-triage curve operationalize this trade-off.
* **Malla, Choi & Choi (`arXiv:2609.06951v4`, *Steering Interference Reflects the Model's Defaults, Not the Behavior Directions*)**: Evaluate open-ended generation with an LLM judge across 24 behaviors in largely instruction-tuned models, showing vector geometry fails to predict interference and norm-matched random steers shift defaults in similar rank order. Our Arm 9 tests base `Llama-3.1-8B` next-token logit margins rather than LLM-judged instruction defaults and observes consistent results under pre-reveal seals (`map_structural` `-23.9%` vs addition; random norm-matched off-target shift `0.0696` vs `0.1065` contrastive).
* **Kolbeinsson et al. (`arXiv:2407.06483v2`, ICLR 2025, *Composable Interventions for Language Models*)**: Study macro-level sequential pipelines (Knowledge Editing, Model Compression, and Machine Unlearning across `310` compositions), showing interference and order sensitivity limit standard metrics. Our 9-arm sealed study supplies the complementary micro-level baseline (`additive` vs `shrunken_sum` vs 4-prompt empirical screening) for weight patches, steering vectors, and neuron communities.
* **Scale-up policy**: Larger-model (`27B–70B`) experiments remain on hold; when multi-GPU scale-up is revisited, it should target models with established public feature/community catalogs (e.g., `Gemma-2-27B` Gemma Scope or cataloged `Llama-3.3-70B`) and include `shrunken_sum` and 4-prompt empirical calibration from day one.

