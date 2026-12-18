# Mapping Model Behavior (`MappingAI`)

> **Start Here — Plain-English Overview (No AI Background Required):**
> * **Plain-English Project Guide:** [PLAIN_ENGLISH_OVERVIEW.md](PLAIN_ENGLISH_OVERVIEW.md) — explains our candid 9-arm mixed-result study, anti-bias safeguards, comparison baselines, real-edit tests, literature context, and glossary without assumed AI background.
> * **2-Page Print / Email Handout (PDF):** [results/university_brief/plain_english_project_overview.pdf](results/university_brief/plain_english_project_overview.pdf) — executive non-specialist summary.
> * **Technical Reports & Explorer:** [RESULTS.md](RESULTS.md) · [UNIVERSITY_BRIEF.md](UNIVERSITY_BRIEF.md) · [preliminary_results_university_review.pdf](results/university_brief/preliminary_results_university_review.pdf) · [results/atlas/index.html](results/atlas/index.html)

A SHA-256 pre-reveal sealed study of **when internal structure predicts interactions between AI edits**—across **9 sealed test arms** (`603` held-out pairs, `8,402` test rows) on **Llama-3.1-8B**, **Qwen3-8B**, and **GPT-2 Small**, executed locally on an RTX 5090 (32 GB).

## Key Empirical Record (**2 / 5 / 2** Across 9 Sealed Arms in [RESULTS.md](RESULTS.md))

1. **2 Arms Where Static Map / Subspace Structure Beats Shrinkage & Shuffled Controls:**
   - **Qwen3-8B ASPD `o_proj` (`150` rows, `95` non-additive `>0.05` across `15` pairs):** Subspace structure cuts MAE by **`+18.9%`** (`0.2621 → 0.2126`, CI `[+5.9%, +30.3%]`), outperforming post-hoc `shrunken_sum` (`+14.4%`) and `shuffled_control` (`+1.2%`) due to Layer-17 cross-head bleed (`-4.21` vs `-0.16` head-isolated).
   - **Llama-3.1-8B 320p Stratified (`1,600` rows, `11` non-additive `>0.05` across `9` pairs):** `map_structural` (`0.0135`, **`+24.5%`**) edges post-hoc `shrunken_sum` (`0.0144`, `+19.6%`) and `shuffled_control` (`-4.3%`), though original homoscedastic bands covered only `4/11` (`36.4%`) tail rows (`P@11 = R@11 = 45.5%`).
2. **5 Null / Shrinkage-Explained Arms & Expanded `128`-Row Tail Study (`5,040` rows, `94` tail pairs):**
   - Adding explicit **`shrunken_sum`**, **`second_order_grad`**, and **`few_prompt_pair_cal`** baselines shows marginal saturation accounts for most average gain on **Llama 36p** (`+58.7%` shrunken vs `+57.3%` struct), **Qwen3 Native `o_proj`** (`+21.5%` shrunken explaining `+12.5%` shuffled), **Llama Rank-4 LoRA** (`+36.5%` vs `+35.5%`), and **Llama `128`-Tail** (`+32.1%` vs `+30.7%`), while **Qwen3 Native MLP** (`+1.8%`) is near-additive. On the `128`-row tail, conformal `map_structural` still reduces tail MAE (`0.1406 → 0.1197`) and reaches **`80.5%` tail PI95 coverage**, while `few_prompt_pair_cal` wins every high-interaction arm (`+45.1%` Llama tail with **`100%` `Precision@25`**, `+53.2%` LoRA, `+15.9%` Steering).
   - Stratum dissociation (`scripts/09`): $O(N)$ `second_order_grad` beats `shrunken_sum` by **`+9.5%`** on disjoint cross-layer neuron pairs (`59` tail rows) but fails (`-65.8%`) under same-layer overlap (`49` tail rows).
3. **2 Static-Structure Losses & Context-Shift Boundary:**
   - **Llama Contrastive Steering (`540` rows, `46` tail / `29` pairs):** Vector geometry (`-23.9%`) and shrinkage (`-8.6%`) both lose to addition (`0.0206`), and norm-matched random vectors drift `0.070` vs `0.107` contrastive (`arXiv:2609.06951`), while `second_order_grad` beats `shrunken_sum` by **`+11.4%`** (`91.3%` tail PI95 coverage). **GPT-2 Small ASPD (`72` rows):** small-`n` ridge overfits (`-216.0%`).
   - **Goodfire context shift:** `90/90` passed on Goodfire's own held-out corpus slices (`32×` matched controls, BH-FDR), vs. `11/20` on counterexample probes (`8/20` contradicted) and `0/10` narrow groups on generic synthetic drills.
   - Positioned against **`arXiv:2610.21261`**, **`arXiv:2606.27510`**, **`arXiv:2609.06951`**, and **`arXiv:2407.06483`**. Multi-GPU `27B–70B` runs remain on hold until 8B mechanisms settle.

## Repository Layout

- `src/mapping_ai/catalog/goodfire.py` — Goodfire Nov 12, 2026 catalog fetcher, stratified hash sampler, 4,950-pair coordinate overlap & example survivorship auditor.
- `src/mapping_ai/interventions/llama_mlp.py` — Reversible Llama MLP weight edits (`down_proj`/`up_proj` with deduplication), position-specific activation hooks, sufficiency/HUBS hooks, and `32×` matched controls.
- `src/mapping_ai/interventions/llama_real_edits.py` — Micro-batched 1st/2nd-order MLP scale gradients, Taylor/Hessian cross-terms, rank-`r` LoRA adapters, and contrastive + random steering vectors.
- `src/mapping_ai/interventions/gpt2_aspd.py` & `src/mapping_ai/interventions/qwen_aspd.py` — ASPD Loaders, head-isolation, native column comparisons, and cross-head bleed analyses.
- `src/mapping_ai/forecasting/tournament.py` — SHA-256 pre-reveal forecast sealing, conformal heteroscedastic ridge predictors, marginal `shrunken_sum`, and pair-cluster bootstrap scoring.
- `scripts/01_catalog_audit.py` … `scripts/10_llama_real_edits_study.py` — Full reproducible empirical & report pipeline.
- `results/atlas/index.html` — Standalone interactive Predictive Atlas HTML viewer across all 9 arms.
- `PLAIN_ENGLISH_OVERVIEW.md` & `results/university_brief/plain_english_project_overview.pdf` — Non-specialist plain-English guide & 2-page PDF.
- `RESULTS.md`, `UNIVERSITY_BRIEF.md` & `results/university_brief/preliminary_results_university_review.pdf` — Technical report & 2-page brief.

## Reproduction

```bash
uv sync --python 3.13
uv run pytest -v
uv run python scripts/01_catalog_audit.py
uv run python scripts/02_gpt2_aspd_study.py
uv run python scripts/03_llama_goodfire_study.py
uv run python scripts/06_llama_full100_and_320pairs.py
uv run python scripts/07_qwen3_native_vs_aspd.py
uv run python scripts/09_llama_followup_tail_and_baselines.py
uv run python scripts/10_llama_real_edits_study.py
uv run python scripts/04_build_atlas_and_report.py
uv run python scripts/05_build_university_brief.py
uv run python scripts/08_build_plain_english_overview.py
```
