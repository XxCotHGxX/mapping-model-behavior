# Empirical Research Brief: When Does Internal Structure Predict Interactions Between AI Edits?

**Prepared by:** Michael Hernandez · **Local Hardware:** 1× NVIDIA GeForce RTX 5090 (32 GB VRAM) · **Models Studied:** `Llama-3.1-8B`, `Qwen3-8B`, `GPT-2 Small`

## Executive Summary (Mixed-Result Record Across 9 Sealed Arms)

Rather than assuming structural maps universally forecast joint-edit interactions, we evaluate **when internal structure adds signal beyond non-structural baselines** across **9 SHA-256 pre-reveal sealed arms** (**603** test pairs, **8,402** test rows; **2 / 5 / 2** record: 2 static-structure wins beyond shrinkage, 5 shrinkage/near-additive nulls, and 2 static-structure losses):
1. **The 2 arms where static structure adds verified signal beyond shrinkage &amp; shuffled controls:**
   * **Qwen3-8B ASPD `o_proj`** (`150` rows, `95` non-additive `>0.05` across `15` pairs): `subspace_structural` achieves **`+18.9%`** MAE reduction vs. addition (`0.2621 → 0.2126`, CI `[5.9%, 30.3%]`), outperforming post-hoc `shrunken_sum` (`0.2243`, `+14.4%`) and `shuffled_control` (`+1.2%`) due to Layer-17 cross-head bleed across all 32 attention heads.
   * **Llama-3.1-8B 320-Pair Stratified** (`1,600` rows, `11` non-additive `>0.05` across `9` pairs): `map_structural` (`0.0135`, **`+24.5%`**) edges out post-hoc `shrunken_sum` (`0.0144`, `+19.6%`) and `shuffled_control` (`-4.3%`). *Caveat:* the original homoscedastic 95% PI (`width 0.052`) covered only **`4/11` (`36.4%`)** tail rows (`P@11 = R@11 = 45.5%`).
2. **The 5 nulls where non-structural marginal saturation (`shrunken_sum`) or near-additivity explains the overall error (`Qwen3 Native MLP` near-additive `+1.8%`, plus the 4 shrinkage-matched arms below):**
   * **Llama-3.1-8B Collision-Enriched Tail (`5,040` rows, `128` non-additive `>0.05` across `94` pairs):** `shrunken_sum` (`0.0156`, `+32.1%`) matches `map_structural` (`0.0159`, `+30.7%`) overall (`-2.0%` vs shrunken, CI `[-5.6%, +1.4%]`), though `map_structural` narrows tail MAE (`0.1197` vs `0.1406`) and achieves **`80.5%`** conformal tail PI coverage.
   * **Qwen3 Native `o_proj`** (`+11.0%` struct vs `+12.5%` shuffled): post-hoc `shrunken_sum` gets **`+21.5%`** (`0.0200`), proving a non-structural per-task offset explained the apparent shuffled gain. **Llama 36p** (`+57.3%` struct vs `+58.7%` shrunken) and **Rank-4 LoRA** (`+35.5%` struct vs `+36.5%` shrunken, `144` tail rows / `41` pairs) show the same shrinkage pattern.
3. **The 2 static-structure losses (small-`n` GPT-2 overfitting, plus steering geometry failure where local derivatives still win):**
   * **GPT-2 Small ASPD (`72` rows):** small-`n` ridge overfits (`-216.0%` vs `0.0164` additive).
   * **Contrastive Activation Steering (`540` rows, `46` tail / `29` pairs):** vector geometry (`-23.9%` vs add) and `shrunken_sum` (`-8.6%`) both lose to addition (`0.0206`), and norm-matched random vectors induce `0.070` off-target logits (~65% of contrastive vectors' `0.107`). Meanwhile, **`second_order_grad` beats `shrunken_sum` by `+11.4%`** (CI `[+4.5%, +18.0%]`, `91.3%` tail PI coverage) and also beats it by **`+9.5%`** on disjoint cross-layer neuron pairs (`59` tail rows), while breaking down on overlapping communities (`-65.8%`).
4. **Best practical interaction predictor & catalog validity boundary:**
   * Measuring a pair on just **`4` disjoint prompts (`few_prompt_pair_cal`)** outperforms every $O(N)$ rule across all high-interaction arms (`+19.1%` over `shrunken_sum` on Llama tail with **`100%` `Precision@25`**, `+26.3%` on LoRA, `+22.5%` on Steering).
   * In Goodfire community validation (`× 32` matched controls), **`90/90` passed on Goodfire's own held-out corpus slices**, versus **`11/20` on targeted counterexample probes** (`8/20` contradicted) and **`0/10` on broad synthetic transfers**.

---

## Literature Positioning & Next-Step Hardware Stance

* **`arXiv:2610.21261` (SAE Additivity Residuals):** We separate structural interaction signal (ASPD cross-head bleed) from marginal saturation (`shrunken_sum`).
* **`arXiv:2606.27510` (Multiple-Mediator Interactions):** Our disjoint (`+9.5%`) vs. overlapping (`-65.8%`) split maps directly onto smooth cascading vs. saturating multi-mediator regimes.
* **`arXiv:2609.06951` (Steering Defaults vs. Directions):** Confirmed under seals (`-23.9%` for vector geometry; norm-matched random off-target drift `0.070` vs `0.107`).
* **`arXiv:2407.06483` (Composable Interventions):** Across LoRA, steering, and unit ablations, `few_prompt_pair_cal` establishes a strong empirical benchmark (`+19%` to `+26%` over `shrunken_sum`).
* **Scale-Up Held:** `27B–70B` experiments remain **on hold** until these 8B baselines settle; any eventual scale-up will target models with established public feature catalogs (e.g., `Gemma-2-27B` Gemma Scope or cataloged `Llama-3.3-70B`).
