# Mapping Model Behavior (`MappingAI`)

> **Start Here:**
> * **Plain-English Guide (No AI Background Required):** [PLAIN_ENGLISH_OVERVIEW.md](PLAIN_ENGLISH_OVERVIEW.md) & 2-Page PDF [results/university_brief/plain_english_project_overview.pdf](results/university_brief/plain_english_project_overview.pdf)
> * **Technical Report & 2-Page Technical Brief:** [RESULTS.md](RESULTS.md) · [UNIVERSITY_BRIEF.md](UNIVERSITY_BRIEF.md) · [results/university_brief/preliminary_results_university_review.pdf](results/university_brief/preliminary_results_university_review.pdf) · [results/atlas/index.html](results/atlas/index.html)
> * **Public Pre-Reveal GitHub Seal (Arms 7–9):** [`PREREGISTERED_HASHES.json`](results/forecasts/PREREGISTERED_HASHES.json) committed publicly at [`d9932bc`](https://github.com/XxCotHGxX/mapping-model-behavior/commit/d9932bc103907527ccd562ed66857dbe103e1706) before clean-checkout evaluation.

A SHA-256 pre-registered empirical study of **when internal structure predicts interactions between AI edits**—across **9 sealed test arms** (**`603` held-out test pairs**, **`1,212` total pairs**, **`8,402` test rows**) on **Llama-3.1-8B**, **Qwen3-8B**, and **GPT-2 Small**, run locally on 1× NVIDIA RTX 5090 (32 GB).

## Main Finding: Sealed Negative Result on Static Maps (`0 / 3` Pre-Sealed; `0 / 6` Confirmed Legacy)

1. **0 for 3 vs. Pre-Sealed `shrunken_sum` on Arms 7–9 (Re-Run From Clean GitHub Checkout `d9932bc`):**
   - **Arm 7 (`Llama-3.1` 220-community tail, `280/560` pairs spanning `175` communities, `5,040` rows, `128` tail `>0.05` across `94` pairs):** `map_structural` (`0.0159`) trails pre-sealed `shrunken_sum` (`0.0156`, **`-2.0%`**, pair 95% CI `[-5.6%, +1.4%]`, edit 95% CI `[-10.7%, +3.0%]`). `80.5%` (`103/128`) is tail **interval coverage**, *not* detection; on top-`128` collision detection, `map_structural` catches **`40/128` (`31.2%`)**, trailing `shuffled_control` (`44/128`, `34.4%`) and `shrunken_sum` (`43/128`, `33.6%`).
   - **Arm 8 (`Llama-3.1` Rank-4 LoRA, `45/91` pairs spanning `14` adapters, `540` rows, `144` tail across `41` pairs):** `map_structural` (`0.0631`, `+35.5%` vs add) ties `shrunken_sum` (`0.0621`, `+36.5%`; margin `-1.5%`, pair `[-11.2%, +6.5%]`, edit `[-20.1%, +12.5%]`).
   - **Arm 9 (`Llama-3.1` Contrastive Steering, `45/91` pairs spanning `14` vectors [`10` contrastive + `4` random], `540` rows, `46` tail across `29` pairs):** Vector geometry loses `-23.9%` vs addition (`0.0256` vs `0.0206`; `-14.1%` vs `shrunken_sum`, pair `[-32.2%, -1.1%]`, edit `[-45.1%, +3.4%]`), and random vectors still induce `0.070` mean off-target shift (`0.107` contrastive). Against simple addition, `second_order_grad` is `+3.8%` (`[-6.9%, +13.6%]`, null), even though it gains `+11.4%` vs `shrunken_sum` (since `shrunken_sum` lost `-8.6%` to addition).
2. **0 for 6 Confirmed on Legacy Arms 1–6 Over Post-Hoc `shrunken_sum`:**
   - **Arm 2 (`Llama 320p`, `160/320` pairs, `96` communities):** `+6.1%` vs post-hoc `shrunken_sum` (pair `[-3.1%, +15.8%]`, edit `[-5.3%, +24.5%]`) — **unconfirmed**.
   - **Arm 4 (`Qwen3 ASPD o_proj`, `15/30` pairs, `9` units):** `+5.2%` vs post-hoc `shrunken_sum` (pair `[-1.9%, +10.6%]`, edit `[-7.9%, +15.9%]`) — **unconfirmed**.
   - Arms 1 (`-3.4%`), 3 (`-26.0%`), 5 (`-13.5%`, explaining `+12.5%` shuffled control), and 6 (`-1.4%`) show shrinkage or near-additivity.
3. **What Actually Works — 4-Prompt Trial (`few_prompt_pair_cal`) & 90%-Collision Pair Triage:**
   - Measuring each pair on **4 disjoint prompts** wins every interacting follow-up arm (**`+45.1%`** Arm 7 with `58/128` tail detection and `25/25` top-25 precision; **`+53.2%`** LoRA; **`+15.9%`** Steering).
   - **90%-Collision Triage (`tau = 0.10`, `11/12` positive pairs in Arm 7):** `few_prompt_pair_cal` needs just **`12/280` (`4.3%`)** pairs checked live vs `34/280` (`12.1%`) `shrunken_sum`, `35/280` (`12.5%`) `map_structural`/`shuffled_control`, `40/280` (`14.3%`) `second_order_grad`, and `202/280` (`72.1%`) solo magnitude.
4. **Two Cross-Layer/Overlap Regimes, Context Shift & Verified Literature:**
   - In Arm 7 (`scripts/09`), $O(N)$ `second_order_grad` beats `shrunken_sum` on disjoint cross-layer neuron pairs (**`+9.5%`**, pair `[+3.4%, +15.5%]`, `59` tail) yet blows up under same-layer overlap (**`-65.8%`**, `49` tail).
   - Goodfire labels pass `90/90` on authors' corpus contexts vs `11/20` counterexamples (`8` contradicted) and `0/10` broad synthetic drills.
   - Positioned directly against verified abstracts of [`arXiv:2610.21261`](https://arxiv.org/abs/2610.21261), [`arXiv:2606.27510`](https://arxiv.org/abs/2606.27510), [`arXiv:2609.06951`](https://arxiv.org/abs/2609.06951), and [`arXiv:2407.06483`](https://arxiv.org/abs/2407.06483). Multi-GPU `27B–70B` runs remain on hold until 8B mechanisms settle.

## Repository Layout

- `src/mapping_ai/catalog/goodfire.py` — Goodfire Nov 12, 2026 catalog fetcher, stratified hash sampler, coordinate overlap & example survivorship auditor.
- `src/mapping_ai/interventions/llama_mlp.py` — Reversible Llama MLP weight edits, position-specific hooks, and `32×` matched controls.
- `src/mapping_ai/interventions/llama_real_edits.py` — Micro-batched 1st/2nd-order MLP scale gradients, Hessian cross-terms, rank-`r` LoRA adapters, and contrastive + random steering vectors.
- `src/mapping_ai/interventions/gpt2_aspd.py` & `src/mapping_ai/interventions/qwen_aspd.py` — ASPD loaders, head-isolation, and cross-head bleed analyses.
- `src/mapping_ai/forecasting/tournament.py` — SHA-256 pre-reveal forecast sealing, conformal heteroscedastic ridge predictors, marginal `shrunken_sum`, two-way (pair & dyadic edit-unit) bootstrap CIs, `tail_hits_at_k`, and `collision_triage`.
- `scripts/11_seal_arms_7_to_9.py` & `scripts/12_reveal_arms_7_to_9.py` — Strict two-stage GitHub-verified clean-checkout seal and reveal scripts for Arms 7–9.
- `scripts/04_build_atlas_and_report.py`, `scripts/05_build_university_brief.py`, `scripts/08_build_plain_english_overview.py` — Report, interactive atlas, figure, and 2-page PDF builders.

## Reproduction

```bash
uv sync --python 3.13
uv run pytest -v
uv run python scripts/01_catalog_audit.py
uv run python scripts/02_gpt2_aspd_study.py
uv run python scripts/03_llama_goodfire_study.py
uv run python scripts/06_llama_full100_and_320pairs.py
uv run python scripts/07_qwen3_native_vs_aspd.py

# Strictly separated two-stage Arms 7-9 protocol:
uv run python scripts/11_seal_arms_7_to_9.py     # Stage 1: seal & compute hashes (push PREREGISTERED_HASHES.json before Stage 2)
uv run python scripts/12_reveal_arms_7_to_9.py   # Stage 2: verify clean GitHub commit & SHA-256 seals, then reveal held-out pairs

# Build figures, atlas, Markdown reports & 2-page PDFs:
uv run python scripts/04_build_atlas_and_report.py
uv run python scripts/05_build_university_brief.py
uv run python scripts/08_build_plain_english_overview.py
```
