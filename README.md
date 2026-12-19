# Mapping Model Behavior (`MappingAI`)

> **Start Here:**
> * **Plain-English Guide (No AI Background Required):** [PLAIN_ENGLISH_OVERVIEW.md](PLAIN_ENGLISH_OVERVIEW.md) & 2-Page PDF [results/university_brief/plain_english_project_overview.pdf](results/university_brief/plain_english_project_overview.pdf)
> * **Technical Report & 2-Page Brief:** [RESULTS.md](RESULTS.md) · [UNIVERSITY_BRIEF.md](UNIVERSITY_BRIEF.md) · [results/university_brief/preliminary_results_university_review.pdf](results/university_brief/preliminary_results_university_review.pdf) · [results/atlas/index.html](results/atlas/index.html)
> * **Public Audit Trail (Three Distinct Tiers):**
>   * **Arms 1–6 (Local Seal):** Sealed locally pre-reveal; `shrunken_sum` added post-hoc.
>   * **Arms 7–9 (Reproducibility Check):** Sealed locally pre-reveal; hashes published at [`d9932bc`](https://github.com/XxCotHGxX/mapping-model-behavior/commit/d9932bc103907527ccd562ed66857dbe103e1706) and reproduced identically from a clean checkout (`d70a100`).
>   * **Arms 10–12 (Genuine Public Pre-Registration):** 100% disjoint fresh prompts (`0` overlap vs `299` prior) and fresh pairs (`0` overlap vs `890` prior Goodfire pairs, fresh LoRA layers/seeds, fresh steering layers `L10/L14/L18`). [`PREREGISTERED_FRESH_HASHES.json`](results/forecasts/PREREGISTERED_FRESH_HASHES.json) pushed publicly at [`44b0643`](https://github.com/XxCotHGxX/mapping-model-behavior/commit/44b064313b00ea113836c0e58d45adc59112f853) *before* held-out `eval_20` ran once.

A **12-arm empirical study** (**`1,003` held-out test pairs**, **`2,012` total pairs**, **`14,882` test rows**) on **Llama-3.1-8B**, **Qwen3-8B**, and **GPT-2 Small**, executed locally on 1× NVIDIA RTX 5090 (32 GB).

## Main Findings (`0 / 3` Fresh Pre-Registered; `0 / 12` Confirmed Overall)

1. **Static Structural Maps vs. `shrunken_sum` (Uniform Two-Way 95% CI Rule):**
   - **Fresh Pre-Registered Arms 10–12 (`44b0643`):** `0/3` confirmed — Arm 10 Fresh Tail (`+0.1%`, `p[-0.7,+0.8] e[-2.0,+1.5]`, `unconfirmed`); **Arm 11 Fresh LoRA (`-10.2%`, `p[-15.9,-5.5] e[-26.5,-0.7]`, two-way significant loss)**; Arm 12 Fresh Steering (`+4.6%`, `p[-0.6,+9.1] e[-5.4,+12.2]`, `unconfirmed`).
   - **Reproducibility Check Arms 7–9 (`d9932bc`):** `0/3` (`-2.0%`, `-1.5%`, `-14.1%`). Legacy **Arms 1–6:** `0/6` confirmed (`+6.1%` Arm 2 and `+5.2%` Arm 4 both cross zero).
2. **Uniform Two-Way Standard Applied to Every Predictor:**
   - `few_prompt_pair_cal` vs `shrunken_sum`: **`two_way_confirmed` on all 4 real-edit arms** (`Arm 8: +26.3%`, `Arm 9: +22.5%`, `Arm 11: +18.2%`, `Arm 12: +17.6%`), and **`pair_only_edit_unconfirmed`** on both Goodfire community arms (`Arm 7: +19.1%`, edit `[-12.5,+49.4]`; `Arm 10: +0.6%`, edit `[-0.1,+1.2]`).
   - `second_order_grad` vs `shrunken_sum`: `two_way_confirmed` on steering Arms 9 (`+11.4%`, though `+3.8%` null vs addition) and 12 (`+12.0%`, `+14.2%` vs addition pair `[+3.4,+23.4]` edit `[-5.5,+29.2]`); `pair_only_edit_unconfirmed` on Arm 7 disjoint (`+9.5%`) and Arm 11 LoRA (`+11.5%`).
3. **Two-Stage Collision-Triage Pipeline (`shrunken_sum` Orders With 0 Joint Runs → `4-Prompt` Confirms):**
   - Ranking directly by `few_prompt_pair_cal` probes **all `N` pairs upfront** and is reported strictly as a reference measurement.
   - At `τ = 0.10` in the sparse Goodfire neuron-community arms: **Arm 7 (`11/12` of `280`):** `shrunken_sum` finds them in its first **`34/280` (`12.1%`)** pairs (vs `237.8` random, `202` solo). **Arm 10 Fresh Pre-Reg (`3/3` of `280`):** **`3/280` (`1.1%`)** (vs `210.8` random, `130` solo; small `n=3`). Savings are modest or absent in denser real-edit arms (`30–50` of `45–60`) and at `τ = 0.05`.
4. **Detection vs. Coverage, Steering Drift Replication & Full-Paper Related Work:**
   - Arm 7 `80.5%` is conformal tail interval coverage; top-`128` detection is `40/128` map vs `44/128` shuffled and `58/128` 4-prompt (`25/25` `precision@25`).
   - Norm-matched random steering drift replicates across disjoint layers: `0.070` vs `0.107` (~65%, Arm 9) and `0.082` vs `0.116` (~70%, Arm 12).
   - Goodfire `×32` controls: `90/90` author corpus slices vs `11/20` counterexamples (`8` contradicted) and `0/10` synthetic drills.
   - Positioned from **full PDFs** of [`arXiv:2610.21261v2`](https://arxiv.org/abs/2610.21261v2), [`arXiv:2606.27510v2`](https://arxiv.org/abs/2606.27510v2), [`arXiv:2609.06951v4`](https://arxiv.org/abs/2609.06951v4), and [`arXiv:2407.06483v2`](https://arxiv.org/abs/2407.06483v2) (`417` sequential compositions). Targeted for **TMLR**; `27B–70B` runs remain on hold until 8B baselines settle.

## Reproduction

```bash
uv sync --python 3.13
uv run pytest -v

# Reproducibility check (Arms 7-9):
uv run python scripts/11_seal_arms_7_to_9.py
uv run python scripts/12_reveal_arms_7_to_9.py

# Fresh disjoint pre-registration (Arms 10-12):
uv run python scripts/13_seal_fresh_prereg_arms.py    # Push PREREGISTERED_FRESH_HASHES.json before Stage 2
uv run python scripts/14_reveal_fresh_prereg_arms.py  # Verify origin/main & all 10 SHA-256 seals, then reveal once

# Build figures, atlas, Markdown reports & 2-page PDFs:
uv run python scripts/04_build_atlas_and_report.py
uv run python scripts/05_build_university_brief.py
uv run python scripts/08_build_plain_english_overview.py
```
