# Vitruvian Labs Paper #1 — Independent Verification Suite

[![Independent QEC Verification](https://github.com/RHexarn/Vitruvian-paper1/actions/workflows/verify.yml/badge.svg)](https://github.com/RHexarn/Vitruvian-paper1/actions/workflows/verify.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RHexarn/Vitruvian-paper1/blob/main/Verify_C1_BB56_d7_Colab.ipynb)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25551410.svg)](https://doi.org/10.5281/zenodo.25551410)

**Breaking Self-Duality for Parallel Magic-State Escape: Non-Self-Dual Bivariate Bicycle Code `C1 [[56, 8, 7]]` vs. Yale `BB [[56, 8, 6]]` (`arXiv:2612.17257`)**

*Author:* **Roy-Helge Sæternes Olsen** (Vitruvian Labs) · *Preprint (Zenodo):* **[`10.5281/zenodo.25551410`](https://doi.org/10.5281/zenodo.25551410)** · *Built & verified with the Vitruvian workbench alongside Google Gemini, xAI Grok, and Anthropic Claude (clean-room verification).*

This repository contains a **100% self-contained, zero-cruft verification suite** using only official PyPI open-source solvers (`numpy`, `scipy` HiGHS MILP, `stim`, `ldpc`) so any researcher, referee, or cloud VM can independently verify every algebraic and circuit-level claim in minutes.

---

## Pure Mathematical Specification (8 Integer Pairs on $\mathbb{Z}_4 \times \mathbb{Z}_7$)

- **Group:** $\mathbb{Z}_4 \times \mathbb{Z}_7$ ($lm = 28$, $n = 56$ data qubits indexed $(b,x,y) \mapsto 28b + 7x + y$, partitioning into 8 contiguous 7-qubit $\mathbb{Z}_7$ Steane blocks).
- **Yale Dec 2026 Baseline (`[[56, 8, 6]]` self-dual):**
  $H_X = H_Z = [A_Y \mid A_Y^T]$ with $A_Y = [(0,0), (0,3), (1,5), (1,6)]$ and $B_Y = A_Y^T = [(-p_x \bmod 4, -p_y \bmod 7)]$.
- **Vitruvian Champion `C1 [[56, 8, 7]]` (non-self-dual):**
  $H_X = [A \mid B],\; H_Z = [B^T \mid A^T]$ with:
  ```python
  A = [(0, 0), (0, 4), (1, 5), (1, 3)]
  B = [(0, 0), (0, 6), (3, 6), (3, 2)]
  ```
- **In-place $8\times$ cyclic Steane embedding:** $g_1 = [1, 0, 1, 1, 1, 0, 0]$ on each 7-qubit block; logicals $L_X = L_Z = \mathbf{1}_7$ on each block; rank-24 (`12 X + 12 Z`) Round-0 intersection with exact `d_switch = (3, 3)`.
- **Depth-8 Commuting Schedules (`d_circ = (3, 3)` exact, zero CNOT collisions):**
  - `C1 [[56, 8, 7]]` (`sched[19]`): `tXL = [0, 7, 3, 4], tXR = [2, 1, 5, 6], tZL = [5, 6, 1, 2], tZR = [7, 0, 4, 3]`
  - Yale `[[56, 8, 6]]` (`sched_yale`): `tXL = [0, 4, 7, 3], tXR = [5, 1, 6, 2], tZL = [2, 5, 1, 6], tZR = [7, 4, 0, 3]` *(note: `sched[19]` is also collision-free and commuting on Yale `[[56, 8, 6]]`).*

---

## 1-Command Local or Cloud Verification

```bash
pip install -r requirements.txt

# 1. Exact algebraic MILP proof (d_Y=6 vs d_C1=7, rank-24 Rd-0, d_switch=3, exact d_circ=3) — ~15-30s
python verify_c1_bb56_d7.py --mode algebraic

# 2. Exact 9-qubit non-Clifford |T_L> Stage-A proof (0/761 1-fault leaks + 34/20,475 2-faults) — ~8-15s
python verify_c1_bb56_d7.py --mode stage_a

# 3. Live 100%-noisy 3Z->3X JIT head-to-head race (p=1e-3, all 24 Rd-0 dets, noisy final_M)
python verify_c1_bb56_d7.py --mode h2h --shots 200000

# 4. Fast demo of the C1 Z-basis BP+OSD trapping-set cliff (undamped ms=0.0 vs damped ms=0.625)
python verify_c1_bb56_d7.py --mode trapping_cliff --shots 500000
```

- **Google Colab / Kaggle:** Open `Verify_C1_BB56_d7_Colab.ipynb` (includes an automatic `verify_c1_bb56_d7.py` fetch guard) and click **Run all**.
- **GitHub Actions CI:** Pushing this repository runs `.github/workflows/verify.yml` automatically on an untouched `ubuntu-latest` cloud runner.

---

## 1. Verified 100,000,000-Shot 100%-Noisy Head-to-Head Summary (`p = 1e-3`, `r = 3`)

Identical circuit-level harness for both codes: noisy flagged Steane `3Z->3X` just-in-time hand-off (`A_ho = 38.16%`), all `24` (`12 X + 12 Z`) Round-0 switching detectors XORed directly against noisy Stage-A measurements (zero noiseless `MPP` in Stage B), strictly nondestructive `Open-syn wt == 0` postselection, 100% noisy single-shot terminal `final_M`, and **zero-oracle hybrid BP+OSD (`ms = 0.625`) + exact `open0`-wt$\le 3$ + HiGHS MILP fallback** (`milp_swaps = 0`):

| Metric (`p = 1e-3`, `r = 3`, 100% noisy `3Z->3X` JIT hand-off + noisy `final_M`) | Yale `BB [[56,8,6]]` (`40M` raw shots) | **Vitruvian `C1 [[56,8,7]]`** (`60M` raw shots) | Improvement / Exact Test |
|---|---:|---:|---:|
| Accepted blocks (`Stage-B P_acc_B = 10.9%`) | `1,666,186` | `2,496,969` | identical acceptance |
| Terminal `fnz` failures / `fnz`-triggered blocks | `7 / 182,475` | **`0 / 273,180`** | **Exact Fisher `p = 0.00165`** *(all accepted `1.67M` vs `2.50M`: `p = 0.00164`)* |
| Total block failures (`f0 + fnz`, Wilson 95% CI) | `11` (`3.69e-6..1.18e-5`) | **`8`** (`1.62e-6..6.32e-6`) | `2.06x` lower *(2s Fisher `p = 0.158`, shared `d_switch=3` `f0` floor)* |
| Mean marginal LER (block-boot 95% CI) | `1.95e-6` (`6.75e-7..3.53e-6`) | **`4.00e-7`** (`1.50e-7..7.01e-7`) | **`4.87x` lower** *(exact cluster-perm `p = 0.00825`; naive i.i.d. C1 CI `2.03e-7..7.90e-7`)* |
| Stage-B `|T_L>` infidelity (`T_B = 1.0*rx + 0.5*rz`) | `2.70e-6` | **`5.01e-7`** | **`5.40x` lower** |
| Realistic end-to-end `T_realA` (`+2.35e-7` Stage A) | `2.94e-6` | **`7.36e-7`** (`block-boot 95% CI: 3.85e-7..1.14e-6`) | **`3.99x` lower** *(vs Yale published `8.97e-7`)* |
| Active qubit-ticks / delivered `T` (`ST_A=700`) | `8,512` | **`8,520`** (`ST_A=500`: `6,686.5`) | **`1.60x`–`2.03x` below Yale `13,600`** |

---

## 2. Independent Clean-Room Cross-Model Confirmation (Anthropic Claude Opus 5.5, 200M Shots)

Independently implemented from scratch from **only the 8 integer pairs** with zero shared code (`Stage-B-only` clean-prep baseline, `Open-syn == 0` on all `136` open detectors, zero postselection on the `28` terminal detectors, identical `14.89%–14.90%` acceptance):

- **Algebra & Stage A:** Confirmed `d_Y = (6, 6)` vs **`d_C1 = (7, 7)`** (`mip_rel_gap = 0` on two bases), rank-24 Steane switch, `d_switch = (3, 3)`, `d_circ = 3` exact, and **`0 / 888` single-fault leaks** on Z-flagged non-Clifford `c-H_XY` (plus negative control detecting unflagged leaks).
- **200,000,000-Shot Clean-Room Head-to-Head (`100M` raw shots/code, damped `ms = 0.625, osd_order = 10` + exact wt$\le 2$ / terminal wt$\le 3$):**
  - Total block failures (`f0 + fnz`): Yale **`77 / 14,900,076`** (`5.17e-6`, `f0 = 1, fnz = 76`) vs **`C1` `13 / 14,889,632`** (`8.73e-7`, `f0 = 1, fnz = 12`) — **`5.92x` lower**, exact 2-sided Fisher **`p = 3.18e-12`** (`fnz`-only: `76/1,629,746` vs `12/1,629,672`, **`6.33x`**, `p = 1.57e-12`).
  - `T`-weighted block infidelity (`1.0*X-basis + 0.5*Z-basis`): Yale **`7.92e-6`** vs **`C1` `1.28e-6`** (**`6.21x` lower**).
- **Important Practical Finding — BP+OSD Trapping-Set Cliff (`20M` raw shots/code, undamped `ms = 0.0, osd_order = 7`):**
  - Under undamped `ms = 0.0` (and standard `product_sum`), `C1` collapses on `Z`-basis to **`84 / 1,487,629 = 5.65e-5`** (`21.0x` Z/X asymmetry vs `X = 4 / 1,488,332 = 2.69e-6`), making `C1` `2.49x` *worse* than Yale (`T_infid = 3.09e-5` vs `1.24e-5`).
  - Switching to damped `ms = 0.625` + exact low-weight fallback eliminates this **`60.1x`** `C1`-Z block LER cliff (`70.1x` `fnz`-only; `24.2x` `T_infid`), unlocking the **`5.92x`–`6.21x`** win.
- **Postselection Necessity:** Without mid-circuit postselection (`0%` abort), both codes sit at `~4%` block LER (dominated by `d_switch = 3`); strictly nondestructive `Open-syn == 0` postselection is essential to unlock `C1`'s `d = 7` terminal advantage.

---

## Transparent Scientific Disclosures

1. **Confidence intervals:** On the 100%-noisy `3Z->3X` track, the entire 95% block-bootstrap CI for `C1` mean marginal LER (`[1.50e-7, 7.01e-7]`) lies strictly below Yale's published `8.97e-7` and the identical-harness head-to-head win over `[[56,8,6]]` is `3.99x`–`5.40x`; the block-bootstrap 95% CI for `T_realA` (`[3.85e-7, 1.14e-6]`) slightly overlaps `8.97e-7` on the upper tail due to the shared `d_switch = 3` (`f0`) floor.
2. **Architecture & qubit accounting:** Realistic Stage-A accounting (`inf_A = 2.35e-7`, `ST_A = 700`) assumes an independent cultivation bank feeding 8 accepted `|T_L>` Steane blocks into the 56-qubit BB patch via reconfigurable shuttling (neutral atoms / trapped ions). The 48 temporary Stage-A flag ancillas are measured and freed before Stage B runs on `112` active BB qubits (`56` data + `56` BB ancillas).
3. **Separate hardware regime (heralded erasure):** Under dual-noise heralded erasure (`p_depol = 2e-4, p_erasure = 2e-3`, `10M`-shot/code pilot, reported strictly separately from uniform `p = 1e-3`), both `C1` (`0 / 3,231,934` blocks = `0 / 25,855,472` `T`-states, `ST_A700 = 2,240.2`) and Yale `d = 6` (`0 / 3,235,678` blocks = `0 / 25,885,424` `T`-states, `ST_A700 = 2,238.4`) achieved zero observed errors (parity at `10M` shots, `6.07x` below Yale's `13,600` uniform-noise spacetime).
