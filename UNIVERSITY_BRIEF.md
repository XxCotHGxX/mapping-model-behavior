# Empirical Technical Brief: Static Structural Maps vs. Marginal Saturation and Two-Stage Triage (12 Sealed Arms)

**Prepared by:** Michael Hernandez · **Hardware:** 1× NVIDIA GeForce RTX 5090 (32 GB VRAM) · **Repo:** `https://github.com/XxCotHGxX/mapping-model-behavior` · **Fresh Pre-Registration:** `44b064313b` · **Repro Check:** `d9932bc103`

## Executive Summary (`0 / 3` Fresh Pre-Registered; `0 / 12` Confirmed Across All Arms)

Across **12 sealed arms** spanning **`1,003` held-out test pairs / `2,012` total pairs (`14,882` test rows)** on `Llama-3.1-8B`, `Qwen3-8B`, and `GPT-2 Small`, static structural maps do **not** beat non-structural marginal saturation (`shrunken_sum`) under a **uniform two-way CI rule** (both pair 95% CI and dyadic edit-unit 95% CI over `shrunken_sum` > 0):

1. **Three Explicit Verification Tiers:**
   * **Arms 1–6 (`233/470` pairs, `2,282` test rows) — Local Seal:** SHA-256 sealed locally before first reveal; `shrunken_sum` added post-hoc. `0/6` confirmed (Arms 2 & 4 cross zero).
   * **Arms 7–9 (`370/742` pairs, `6,120` test rows) — Reproducibility Check:** Locally sealed before first reveal; hashes published at `d9932bc103` and reproduced identically from a clean checkout (`d70a100`). `0/3` vs `shrunken_sum`.
   * **Arms 10–12 (`400/800` fresh pairs, `6,480` fresh test rows) — Genuine Public Pre-Registration (`44b064313b`):** 100% disjoint fresh prompt bank (`0` overlap vs `299` prior) and fresh pairs (`0` overlap vs `890` prior Goodfire pairs, fresh LoRA layers/seeds, fresh steering layers `L10/L14/L18`). Hashes pushed publicly to GitHub *before* held-out `eval_20` was ever executed, revealed once. **`0/3` confirmed** (Arm 10 `+0.1%` unconfirmed; **Arm 11 Fresh LoRA `-10.2%` two-way significant loss**, pair `[-15.9%, -5.5%]`, edit `[-26.5%, -0.7%]`; Arm 12 Fresh Steering `+4.6%` unconfirmed).
2. **Uniform Two-Way CI Standard Applied to Every Predictor:**
   * **`few_prompt_pair_cal` vs. `shrunken_sum`:** **`two_way_confirmed` on all 4 real-edit arms** (`Arm 8: +26.3%`, `Arm 9: +22.5%`, `Arm 11: +18.2%`, `Arm 12: +17.6%`), and **`pair_only_edit_unconfirmed`** on both Goodfire community arms (`Arm 7: +19.1%`, edit `[-12.5%, +49.4%]`; `Arm 10: +0.6%`, edit `[-0.1%, +1.2%]`).
   * **`second_order_grad` vs. `shrunken_sum`:** `two_way_confirmed` on steering Arms 9 (`+11.4%`, though `+3.8%` null vs add) & 12 (`+12.0%`, `+14.2%` vs add pair `[+3.4%, +23.4%]` edit `[-5.5%, +29.2%]`), `pair_only_edit_unconfirmed` on Arm 7 disjoint (`+9.5%`) & Arm 11 LoRA (`+11.5%`).
3. **Two-Stage Collision-Triage Pipeline (`Shrunken Sum` Orders With 0 Joint Runs → `4-Prompt` Confirms):**
   * The `4-prompt` trial requires probing **all `N` pairs upfront** and is reported strictly as a reference measurement, not "pairs tried."
   * At **`τ = 0.10`** in the sparse Goodfire neuron-community arms: **Arm 7 (`11/12` collisions of `280` pairs):** `shrunken_sum` finds them in its first **`34/280` (`12.1%`)** pairs (vs `237.8` random, `202` solo) — **`34` confirmation checks instead of `280`**. **Arm 10 Fresh Pre-Reg (`3/3` collisions of `280` pairs):** `shrunken_sum` finds them in its first **`3/280` (`1.1%`)** pairs (vs `210.8` random, `130` solo; small `n = 3` positive set). Savings are modest or absent in denser/smaller real-edit arms (`30–50` of `45–60`) and at `τ = 0.05`.
4. **Detection vs. Coverage, Context Shift & Steering Drift Replication:**
   * Arm 7 `80.5%` is tail interval coverage, *not* detection; top-`128` detection is **`40/128` map vs. `44/128` shuffled and `58/128` 4-prompt**.
   * Norm-matched random steering drift replicates across disjoint layers: **`0.070` vs `0.107` (~65%, Arm 9)** and **`0.082` vs `0.116` (~70%, Arm 12)**.
   * Goodfire `×32` controls: **`90/90`** author corpus slices vs **`11/20`** counterexamples (`8/20` contradicted) and **`0/10`** synthetic templates.
5. **Target Venue (`TMLR`) & Related Work Verified Against Full Papers:**
   * Positioned directly from full PDFs of **Ma, Mei & Sala (`arXiv:2610.21261v2`)**, **Vaidyanathan et al. (`arXiv:2606.27510v2`, NeurIPS 2026)**, **Malla, Choi & Choi (`arXiv:2609.06951v4`)**, and **Kolbeinsson et al. (`arXiv:2407.06483v2`, ICLR 2025; `417` sequential compositions)**. Targeted for **TMLR** (with double-blind anonymized repo export and AI-tool use disclosure). `27B–70B` runs remain on hold until 8B baselines settle.
