# Why Static AI Brain Maps Failed to Beat Simple Math—and the Two-Stage Check That Actually Helps
### A Plain-Language Guide to Our 12-Test Study (No AI Background Required)

**Author:** Michael Hernandez · **Hardware:** 1× Desktop GPU (RTX 5090, 32 GB) · **Repo:** [https://github.com/XxCotHGxX/mapping-model-behavior](https://github.com/XxCotHGxX/mapping-model-behavior) · **Fresh Pre-Registration:** `44b064313b` · **Repro Check:** `d9932bc103`

> **The 30-Second Summary**
>
> Engineers tweak large AI models by dialing down memory-cell clusters, adding small weight patches (**LoRA**), or nudging hidden signals (**steering**). Edits are normally checked one at a time, so combining two edits can trigger unexpected side effects.
>
> Across **12 sealed benchmark tests** (**`1,003` held-out edit pairs / `2,012` total pairs, `14,882` test cases**), we tested whether internal brain-map wiring beats a simple **"diminishing-returns" formula** (`shrunken_sum`) that only knows each edit's solo size. To earn the **pre-registered** label genuinely, our final 3 tests (**Arms 10–12**) used **brand-new sentences and brand-new edit pairs**, with locked digital fingerprints pushed publicly to GitHub (`44b064313b`) *before* running the held-out tests once.
>
> **Bottom line:**
> * **Static brain maps went `0 for 3`** on our fresh pre-registered tests (and **`0 for 12` confirmed overall**—including a clear `-10.2%` loss on fresh LoRA weight patches).
> * **What actually works (two-stage triage):** On sparse neuron-cluster collisions (`>0.10`), the diminishing-returns formula uses **zero combined runs** to sort pairs so **`34/280` (`12.1%`)** checks catch `11/12` serious collisions in Arm 7 (vs **`237.8`** random order and **`202`** solo size), and **`3/280` (`1.1%`)** catch `3/3` in fresh Arm 10 (vs **`210.8`** random and **`130`** solo size). A quick **4-sentence combined check** then confirms those top flagged pairs. (In dense real-edit arms and at softer `>0.05` thresholds, savings are modest or absent.)
> * Larger **27B–70B multi-GPU runs remain on hold** until these 8B findings settle.

---

## 1. Three Honest Evidence Tiers (Clearly Separated)

To make sure nothing is overstated, our 12 tests are grouped by exactly *when* their digital fingerprints were published:
1. **Local Seal (Arms 1–6; `233/470` pairs, `2,282` tests):** Sealed locally before first reveal; the diminishing-returns baseline was added afterward (`post-hoc`).
2. **Reproducibility Check (Arms 7–9; `370/742` pairs, `6,120` tests):** Sealed locally before first reveal; hashes were published publicly at `d9932bc103` and reproduced identically from a clean checkout (`d70a100`).
3. **Genuine Public Pre-Registration (Arms 10–12; `400/800` fresh pairs, `6,480` tests):** 100% disjoint fresh sentences (`0` overlap with `299` earlier sentences) and fresh pairs (`0` overlap with `890` earlier Goodfire pairs; fresh LoRA bands/seeds; fresh steering layers `L10/L14/L18`). Digital fingerprints pushed publicly at **`44b064313b`** *before* the held-out tests ran once.

---

## 2. All 12 Tests Under One Fair Uncertainty Rule (**`0 / 3` Fresh Pre-Reg; `0 / 12` Confirmed**)

Every method is judged by the **exact same rule**: to count as **confirmed**, *both* the pair-by-pair 95% confidence range **and** the shared-edit 95% confidence range over diminishing-returns math must stay above zero.

| Test Arm | Tier | Collisions `>0.05` (Pairs) | Map vs. Math (`pair` · `edit` CI) | Candid Outcome |
|---|---|---:|---|---|
| **1. Llama Pilot** (`16/36p`, `14u`) | Local | 4 (`3p`) | `-3.4%` (`[-20.5,+2.7]` · `[-29.3,+9.2]`) | Null (shrinkage matches) |
| **2. Llama Wide** (`160/320p`, `96u`) | Local | 11 (`9p`) | `+6.1%` (`[-3.1,+15.8]` · `[-5.3,+24.5]`) | **Unconfirmed** (crosses zero) |
| **3. Small GPT-2** (`12/24p`, `18u`) | Local | 6 (`4p`) | `-26.0%` (`[-141,+14]` · `[-376,+31]`) | Loss (small-sample overfit) |
| **4. Qwen3 Paths** (`15/30p`, `9u`) | Local | 95 (`15p`) | `+5.2%` (`[-1.9,+10.6]` · `[-7.9,+15.9]`) | **Unconfirmed** (crosses zero) |
| **5. Qwen3 Wires** (`15/30p`, `10u`) | Local | 19 (`10p`) | `-13.5%` (`[-26.2,-0.0]` · `[-32.4,+7.7]`) | Null (shrinkage explains scrambled map) |
| **6. Qwen3 Cells** (`15/30p`, `10u`) | Local | 16 (`10p`) | `-1.4%` (`[-11.4,+8.5]` · `[-19.4,+17.8]`) | Near-additive |
| **7. Llama Tail** (`280/560p`, `175u`) | Repro | 128 (`94p`) | `-2.0%` (`[-5.6,+1.4]` · `[-10.7,+3.0]`) | Null; detects `40/128` vs `44` scrambled; 4-prompt `+19.1%` *(pair-only)* |
| **8. Llama LoRA** (`45/91p`, `14u`) | Repro | 144 (`41p`) | `-1.5%` (`[-11.2,+6.5]` · `[-20.1,+12.5]`) | Null; 4-prompt **`+26.3%` confirmed** |
| **9. Steering** (`45/91p`, `14u`) | Repro | 46 (`29p`) | `-14.1%` (`[-32.2,-1.1]` · `[-45.1,+3.4]`) | Map loses (`-23.9%` vs add); Grad/4-prompt **confirmed vs math** |
| **10. Fresh Tail** (`280/560p`, `155u`) | **Pre-reg** | 41 (`32p`) | `+0.1%` (`[-0.7,+0.8]` · `[-2.0,+1.5]`) | **Unconfirmed**; 4-prompt `+0.6%` *(pair-only)*; **2-stage `3/280`** |
| **11. Fresh LoRA** (`60/120p`, `16u`) | **Pre-reg** | 112 (`47p`) | **`-10.2%` (`[-15.9,-5.5]` · `[-26.5,-0.7]`)** | **Confirmed loss**; 4-prompt **`+18.2%` confirmed** |
| **12. Fresh Steer** (`60/120p`, `16u`) | **Pre-reg** | 47 (`32p`) | `+4.6%` (`[-0.6,+9.1]` · `[-5.4,+12.2]`) | **Unconfirmed**; Grad & 4-prompt **confirmed** |

---

## 3. Why the Two-Stage Pipeline Replaces "12/280"

A subtle trap in our earlier summary was listing `12/280` next to the 4-prompt check: **sorting pairs by the 4-prompt check means you already ran all `280` pairs on 4 sentences!** So the 4-prompt check is our **reference measurement** (every pair probed), not a shortcut count.

The genuinely useful workflow uses **diminishing-returns math (`0` combined runs)** to sort pairs first, then runs **4-sentence confirmation checks** only on the riskiest pairs:

| Test & Serious Collisions (`>0.10`) | Random Order (average) | Solo Size (0 joint) | Brain Map (0 joint) | **Two-Stage (`Shrinkage` → `4-Prompt`)** | 4-Prompt Reference *(all pairs probed)* |
|---|---:|---:|---:|---:|---:|
| **Arm 7 Repro** (need `11/12` of `280`) | `237.8` (`84.9%`) | `202` (`72.1%`) | `35` (`12.5%`) | **`34/280` (`12.1%`)** | `12/280` *(all 280 probed)* |
| **Arm 10 Fresh Pre-Reg** (need `3/3` of `280`) | `210.8` (`75.3%`) | `130` (`46.4%`) | `3` (`1.1%`) | **`3/280` (`1.1%`)** *(small n=3)* | `3/280` *(all 280 probed)* |

*Where it does **not** save much:* In smaller/denser real-edit sets (Arms 8, 9, 11, 12 at `>0.10`: `30–50` of `45–60` pairs, and on Arm 12 solo size `26/60` beats shrinkage `33/60`) and at the softer `>0.05` cutoff (`161–215/280`), most pairs collide anyway, so sorting provides little reduction.

---

## 4. Plain-English Takeaways & Full-Paper Literature Context

1. **Detection (`40/128`) ≠ Warning-Band Coverage (`80.5%`):** In Arm 7, `80.5%` measures how often the widened error bar covered true collisions; ranking the top 128 predicted collisions actually caught **`40/128` (`31.2%`)** with the map vs **`44/128` (`34.4%`)** scrambled and **`58/128`** with the 4-prompt reference.
2. **Random Steering Drift Replicates at ~65%–70%:** Matching vector length with random noise still caused **`0.070`** off-target shift vs **`0.107`** real steering in Arm 9 (`L12/L20`), and **`0.082` vs `0.116`** in fresh Arm 12 (`L10/L14/L18`).
3. **Published Labels Hold Narrowly (`90/90` vs `0/10`):** Goodfire clusters pass `90/90` decoy checks on the authors' own text slices, `11/20` on tricky counterexamples (`8` failed), and `0/10` on broad textbook drills.
4. **Verified Against Four Full Papers (`TMLR` target):** **Ma, Mei & Sala (`arXiv:2610.21261v2`)** fit pairwise SAE models using *384–1,024 observed joint runs*; **Vaidyanathan et al. (`arXiv:2606.27510v2`, NeurIPS 2026)** prove interaction equals path-averaged curvature (`δ_M^T H̄ δ_B`); **Malla, Choi & Choi (`arXiv:2609.06951v4`)** show geometry explains `R² ≤ 0.15` out-of-sample across 380 behavior pairs; **Kolbeinsson et al. (`arXiv:2407.06483v2`, ICLR 2025)** test `417` sequential compositions and find LoRA fragile. Multi-GPU **`27B–70B` runs remain on hold**.
