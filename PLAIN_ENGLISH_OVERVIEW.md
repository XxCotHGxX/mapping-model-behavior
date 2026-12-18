# Why Static AI Brain Maps Failed to Beat Simple Math—and What Actually Works Instead
### A Plain-Language Guide to Our Sealed Negative-Result Study (No AI Background Required)

**Author:** Michael Hernandez · **Hardware Used:** 1× Desktop Graphics Card (NVIDIA RTX 5090, 32 GB) · **Public Pre-Registration:** [https://github.com/XxCotHGxX/mapping-model-behavior](https://github.com/XxCotHGxX/mapping-model-behavior) (pre-reveal seal `d9932bc103`)

> **The 30-Second Summary**
>
> Engineers increasingly adjust small parts inside large AI models—dialing down memory-cell clusters, adding lightweight fine-tuning patches (**LoRA**), or nudging hidden signals (**steering**). Normally edits are checked one at a time. When two edits run together, their side effects can stop adding cleanly.
>
> We ran **9 digitally sealed ("sealed-envelope") benchmark tests** spanning **`603` held-out edit pairs** (**`1,212` total pairs**, **`8,402` test predictions**) on `Llama-3.1-8B`, `Qwen3-8B`, and `GPT-2 Small`. To prevent hindsight drift, Arms 7–9 were re-run from a clean checkout after hashing and pushing our sealed forecast files publicly to GitHub first (`d9932bc103`).
>
> **The result is a sealed negative result on static structural maps:**
> * **0 for 3** against a pre-sealed *"diminishing-returns"* formula (`shrunken_sum`) on Arms 7–9, and **0 for 6 confirmed** on legacy Arms 1–6 once post-hoc shrinkage and uncertainty ranges (by pair and by shared edit unit) are checked.
> * **What actually works:** testing a combined pair on just **4 quick sample sentences** (`few_prompt_pair_cal`) is the clear reference benchmark everything else chases—catching **90% (`11/12`) of serious collisions (`>0.10`)** by flagging just **`12/280` (`4.3%`)** pairs, compared with **`34/280` (`12.1%`)** for diminishing-returns math and **`202/280` (`72.1%`)** from solo magnitude alone.
> * Larger **27B–70B multi-GPU runs remain on hold** until these 8B findings settle.

---

## 1. How We Tested Without Wishful Thinking (And Pre-Registered Publicly)

Think of stacking two AI edits like combining two medications. Even if Edit A behaves cleanly alone and Edit B behaves cleanly alone, applying both together can saturate (diminishing returns), cancel out, or disrupt an unrelated skill.

To avoid cherry-picking favorable runs, every claim passed four strict checks:
1. **32 Random Decoys per Published Feature:** Every published brain-map cluster had to beat **32 same-sized random groups** from the same AI layers after false-alarm filtering.
2. **Public Pre-Reveal GitHub Seal (`d9932bc103`):** For Arms 7–9, we wrote our SHA-256 forecast hashes (`PREREGISTERED_HASHES.json`) and pushed them to public GitHub *before* revealing the clean-checkout runs (`scripts/11_seal_arms_7_to_9.py` → `git push` → `scripts/12_reveal_arms_7_to_9.py`).
3. **Both Pair & Edit-Unit Uncertainty Ranges:** Pairs share edits (for instance, `175` clusters across `280` pairs, `14` LoRA patches across `45` pairs, and `14` steering vectors across `45` pairs). We therefore compute 95% confidence ranges clustered **both by pair and by shared edit unit**.
4. **Three Non-Map Rivals:**
   * **Diminishing-Returns Formula (`shrunken_sum`):** Expects combined edits to flatten slightly based only on solo sizes—using **zero wiring information**.
   * **Local Calculus Slope (`second_order_grad`):** Measures how sensitively Edit A changes the moment Edit B nudges the model.
   * **4-Prompt Pair Check (`few_prompt_pair_cal`):** Runs both edits together on just **4 disjoint sentences** first, then predicts fresh held-out sentences.

---

## 2. All 9 Sealed Tests vs. Diminishing-Returns Math (**0/3 Pre-Sealed; 0/6 Confirmed Legacy**)

| Sealed Test Arm | Edit Type (`Test / Total` Pairs; Shared Edits) | Collisions `>0.05` (Pairs) | Map vs. Addition | Map Margin vs. Diminishing-Returns (`shrunken_sum`) | Candid Verdict |
|---|---|---:|---:|---|---|
| **1. Llama Pilot** | 16 Goodfire clusters (`16/36`; `14` edits) | 4 (`3p`) | `+57.3%` | `-3.4%` (`pair [-20.5, +2.7]`, `edit [-29.3, +9.2]`) | **Tie** (shrinkage matches) |
| **2. Llama Wide** | 100 Goodfire clusters (`160/320`; `96` edits) | 11 (`9p`) | `+24.5%` | `+6.1%` (`pair [-3.1, +15.8]`, `edit [-5.3, +24.5]`) | **Unconfirmed** (range crosses zero; detected only `5/11`) |
| **3. Small GPT-2** | ASPD paths (`12/24`; `18` edits) | 6 (`4p`) | `-216.0%` | `-26.0%` (`pair [-141.1, +14.0]`, `edit [-376.1, +31.1]`) | **Loss** (small-sample overfit) |
| **4. Qwen3 Paths** | ASPD attention paths (`15/30`; `9` edits) | 95 (`15p`) | `+18.9%` | `+5.2%` (`pair [-1.9, +10.6]`, `edit [-7.9, +15.9]`) | **Unconfirmed** (range crosses zero) |
| **5. Qwen3 Wires** | Native raw wires (`15/30`; `10` edits) | 19 (`10p`) | `+11.0%` | `-13.5%` (`pair [-26.2, -0.0]`, `edit [-32.4, +7.7]`) | **Loss / Null** (shrinkage explained scrambled map) |
| **6. Qwen3 Cells** | Native memory cells (`15/30`; `10` edits) | 16 (`10p`) | `+1.8%` | `-1.4%` (`pair [-11.4, +8.5]`, `edit [-19.4, +17.8]`) | **Near-additive** |
| **7. Llama Tail [Pre-Sealed]** | 220 Goodfire clusters (`280/560`; `175` edits; `5,040` rows) | **128 (`94p`)** | `+30.7%` | **`-2.0%`** (`pair [-5.6, +1.4]`, `edit [-10.7, +3.0]`) | **Loss/Tie vs math**; detects `40/128` vs scrambled `44/128`; **4-Prompt wins (`+45.1%`)** |
| **8. Real LoRA [Pre-Sealed]** | Rank-4 weight patches (`45/91`; `14` adapters; `540` rows) | 144 (`41p`) | `+35.5%` | **`-1.5%`** (`pair [-11.2, +6.5]`, `edit [-20.1, +12.5]`) | **Tie**; **4-Prompt wins (`+53.2%`, `+26.3%` over math)** |
| **9. Real Steering [Pre-Sealed]** | Signal nudges (`45/91`; `14` vectors: `10` behavioral + `4` random) | 46 (`29p`) | `-23.9%` | **`-14.1%`** (`pair [-32.2, -1.1]`, `edit [-45.1, +3.4]`) | **Map loses**; calculus is only **`+3.8%` vs add** (null); **4-Prompt wins (`+15.9%`)** |

*Total across all 9 arms:* **`603` held-out test pairs** (**`1,212` total pairs**, **`8,402` test rows**). Note carefully why detection and coverage differ: in Arm 7, **`80.5%` (`103/128`)** is how often the map's 95% warning band spans the true outcome on collisions (*interval coverage*), **not** how many collisions it flags (`top-128` detection is only **`40/128` (`31.2%`)**, slightly *behind* the scrambled map's **`44/128` (`34.4%`)** and diminishing-returns math's **`43/128` (`33.6%`)**).

---

## 3. How Many Pairs Have to Be Tried Live to Catch 90% of Serious Collisions?

Rather than scoring formulas in the abstract, a practical question is **triage**: if an engineering rule sorts pairs from riskiest to safest, how many combined pairs must be run live to catch **90% of all substantive collisions**?

| Arm (Serious Collisions `>0.10`) | 4 Sample Sentences (`few_prompt`) | Diminishing-Returns (`shrunken_sum`) | Internal Map (`map_structural`) | Scrambled Map (`shuffled`) | Local Calculus (`2nd_order`) | Solo Size (`additive`) |
|---|---:|---:|---:|---:|---:|---:|
| **Arm 7: Llama Tail** (need `11/12` in `280` pairs) | **`12/280` (`4.3%`)** | `34/280` (`12.1%`) | `35/280` (`12.5%`) | `35/280` (`12.5%`) | `40/280` (`14.3%`) | `202/280` (`72.1%`) |
| **Arm 8: Rank-4 LoRA** (need `27/30` in `45` pairs) | **`27/45` (`60.0%`)** | `35/45` (`77.8%`) | `35/45` (`77.8%`) | `32/45` (`71.1%`) | `28/45` (`62.2%`) | `33/45` (`73.3%`) |
| **Arm 9: Steering** (need `5/5` in `45` pairs) | **`11/45` (`24.4%`)** | `30/45` (`66.7%`) | `20/45` (`44.4%`) | `45/45` (`100.0%`) | `15/45` (`33.3%`) | `39/45` (`86.7%`) |

*(At the softer `>0.05` threshold in Arm 7, where `94/280` pairs exceed `0.05`, all rules require `70%–81%` of pairs to reach 90% recall—showing why screening focuses on larger `>0.10` collisions first.)*

---

## 4. Four Plain-English Takeaways & Current Literature Context

1. **Diminishing Returns Explained Earlier Structural Hopes (`0/3` Pre-Sealed; `0/6` Confirmed):**
   When two strong edits run together, they saturate naturally. Once we pitted static maps against a pre-sealed curve that only knows each edit's solo size (`shrunken_sum`), the static map finished behind in all 3 new arms (`-2.0%`, `-1.5%`, `-14.1%`) and held zero statistically confirmed wins across Arms 1–6 (even the two legacy +5% to +6% margins on Llama 320p and Qwen3 Paths cross zero under both pair and edit intervals).
2. **Local Calculus Helps Only on Smooth Cross-Layer Cascades—Not Everywhere:**
   Splitting Arm 7 showed two mechanisms: when disjoint clusters sit in separate layers (`59` collisions), local calculus beat shrinking math (`+9.5%`, pair `[+3.4%, +15.5%]`, edit `[-1.9%, +21.8%]`); when they share layers (`49` collisions), local calculus blew up (`-65.8%`). On Arm 9 steering, local calculus looked good against `shrunken_sum` (`+11.4%`) only because `shrunken_sum` itself performed badly (`-8.6%` vs addition); compared cleanly against simple addition, calculus was just **`+3.8%` (`[-6.9%, +13.6%]`, null)**.
3. **Published Labels (`90/90` vs `0/10`) & Steering Off-Target Drift (`arXiv:2609.06951`):**
   Goodfire cell clusters pass `90/90` decoy tests on examples drawn from the authors' own corpus contexts, `11/20` on targeted counterexamples (`8` failed), and `0/10` on broad textbook drills. On steering, matching vector size with random directions still caused **`0.070`** off-target shift vs **`0.107`** for behavioral vectors.
4. **Positioned Directly Against Four Verified Papers & Holding Larger Models:**
   * **`arXiv:2610.21261v2` (Ma, Mei & Sala):** Improves MMLU-Pro pairwise SAE ranking (`0.587→0.779`) by fitting predictors to *observed subset responses*—conceptually matching our **4-prompt empirical trial** rather than zero-shot static wiring maps (which go `0/3` vs shrinkage).
   * **`arXiv:2606.27510v2` (Vaidyanathan, Arbour, Mueller, Niekum & Jensen):** Proves activation-patching interaction (`INT`) vanishes only in locally affine regimes and grows with activation distance—clarifying why smooth second-order slopes work on disjoint cross-layer chains (`+9.5%`) yet fail under same-layer overlap (`-65.8%`).
   * **`arXiv:2609.06951v4` (Malla, Choi & Choi):** Tests multi-behavior activation steering (`Llama-3-8B`, `Qwen2.5-7B`) with LLM-judged open-ended outputs and finds steering interferes via model defaults rather than clean vector geometry—consistent with our base-model logit finding (`-23.9%` geometric loss and `0.070` random-vector drift).
   * **`arXiv:2407.06483v2` (Kolbeinsson et al., ICLR 2025):** Benchmarks `310` macro-level model intervention compositions across benchmarks—contrasting cleanly with our micro-level baseline (`shrunken_sum` and `4-prompt` collision triage).
   * Multi-GPU **`27B–70B` scaling remains on hold** while we settle why tiny live probes outperform static wiring maps at 8B scale.

---

## 5. Quick Translation Glossary (For Reading [RESULTS.md](file:///home/michael/code/MappingAI/RESULTS.md))

| Technical Term | Plain-English Meaning |
|---|---|
| **Pre-Sealed vs. Unconfirmed** | Arms 7–9 predictions were hashed and pushed to GitHub *before* testing (`pre-sealed`). Legacy Arms 1–6 margins over `shrunken_sum` had their baseline added afterward (`post-hoc`) and overlapping confidence ranges (`unconfirmed`). |
| **Pair vs. Shared-Edit CI** | Uncertainty ranges computed both by treating each pair as a cluster *and* by resampling over the underlying `175` / `14` / `14` individual edits so popular edits do not inflate certainty. |
| **Detection (`Hits/K`) vs. Band Coverage** | **Detection (`40/128`)** counts how many of the real top-128 collisions the predictor ranks in its own top 128; **band coverage (`80.5%`)** checks whether the true outcome landed inside the predicted 95% error bar. |
| **90%-Collision Pair Triage** | How many pairs (`e.g. 12/280 = 4.3%`) must be run live in ranked order to catch at least 90% of serious (`>0.10`) collisions. |
| **4-Prompt Trial (`few_prompt_pair_cal`)** | Measuring the joint effect of Edit A + Edit B directly on 4 separate sample sentences before forecasting fresh held-out prompts. |
