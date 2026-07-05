# DACE: Depth-Aligned Cached Execution for Diffusion Transformers

> **From verification to execution:** converting token-level verifier decisions into real sparse Diffusion Transformer computation, then identifying when spatial correction is useful—and when simple temporal prediction reuse is better.

## Status

This repository contains the implementation and experiments for **DACE (Depth-Aligned Cached Execution)** on class-conditional ImageNet-64 with a DiT-S target and DiT-Nano draft.

> **Anonymous-review note:** the current manuscript is under anonymous review. Do not upload the anonymous PDF, author-identifying metadata, or private submission links to a public repository before the review policy permits it.

---

## Overview

Speculative diffusion verifiers can identify *where* a large target model is needed, but prior verifier-style systems still evaluate both the target and draft densely and only mix their outputs afterward. As a result, the verifier signal does not translate into target-compute savings.

DACE studies the missing execution layer:

- **Hard tokens** are recomputed by the target.
- **Easy tokens** avoid current-step target computation.
- A periodic **dense anchor step** provides depth-aligned cached states.
- Intermediate steps reuse cached context or cached target predictions.

The study proceeds through a sequence of controlled experiments:

1. Naive frozen-token execution fails.
2. Dense refresh and warm-up do not repair it.
3. Depth-aligned caching fixes the execution mismatch.
4. Anchor-carried selection nearly matches an oracle selector.
5. Uniform step reduction remains a strong baseline.
6. Replacing draft outputs with cached target predictions removes the draft ceiling.
7. Token-wise correction becomes statistically inert.
8. The best low-compute regime is the degenerate \(r=0\) case: **reuse the target prediction on a fine denoising grid without token-wise correction**.

---

## Main Findings

### 1. Frozen tokens fail because of representation-depth mismatch

A token frozen at suffix entry remains a depth-\(m\) representation while deeper blocks expect states produced by all preceding blocks.

This causes severe degradation:

| Method | Setting | FID-10k | Total MACs |
|---|---:|---:|---:|
| Dense target | 50 steps | 42.31 | 1.00× |
| Frozen Sparse-MLP | \(m=L/4,\ r=0.3\) | 154.83 | 0.73× |
| DACE | \(m=L/4,\ r=0.3,\ c=5\) | 61.84 | 0.68× |

Dense refresh blocks do not solve the problem; they feed already mismatched states into deeper weights and make the Pareto frontier worse.

### 2. DACE restores depth-correct context

Every \(c\) denoising steps, a dense **anchor** forward stores each suffix block's input state. At an intermediate sparse step:

- hard-token states are current,
- easy-token context comes from the latest anchor,
- both are aligned to the same transformer depth.

With a same-state fresh cache, the cached sparse pass exactly reproduces the dense pass:

\[
\max |\Delta| = 0.
\]

Thus, the remaining approximation is temporal rather than architectural.

### 3. DACE closes the verifier mixing ceiling at lower compute

At 50 DDIM steps:

| Hard ratio \(r\) | Dense mixing ceiling | DACE oracle | DACE anchor |
|---:|---:|---:|---:|
| 0.3 | 61.70 @ 1.045× | 61.84 @ 0.68× | 63.52 @ 0.69× |
| 0.5 | 52.00 @ 1.045× | 53.83 @ 0.70× | 55.29 @ 0.79× |
| 0.7 | 46.23 @ 1.045× | 47.81 @ 0.88× | 48.70 @ 0.89× |

The anchor-carried selector is training-free and remains within roughly 1–2 FID of the oracle in the draft-output regime.

### 4. The draft is the dominant output ceiling

Using draft predictions for easy tokens limits quality. Replacing the easy-token output with the target's cached anchor prediction improves the same configuration substantially:

| Easy output | Setting | FID-10k | Total MACs |
|---|---|---:|---:|
| Draft | \(S=30,\ m=0,\ r=0.3,\ c=2\) | 52.07 | 0.45× |
| Cached target prediction | same configuration | 44.5–45.0 | 0.42–0.44× |

### 5. Token selection becomes inert under target-prediction reuse

For \(S=30,\ m=0,\ r=0.3,\ c=2\), three-seed results are statistically overlapping:

| Selector | FID-10k |
|---|---:|
| Oracle | \(44.95 \pm 0.39\) |
| Random | \(44.53 \pm 0.22\) |
| Anchor | \(44.97 \pm 0.31\) |
| Rotate | \(44.73 \pm 0.19\) |

The exact cache-aware oracle does not outperform simple controls. This is a finding, not an oracle-definition artifact.

### 6. The best correction ratio is \(r=0\)

No current-step token correction is required in this regime. Reusing the cached target prediction for all tokens is both cheaper and better than every \(r>0\) configuration tested.

| Method | Target evaluations / scheduler steps | Total MACs | FID-10k |
|---|---:|---:|---:|
| Dense 10-step | 10 / 10 | 0.20× | 48.81 |
| Anchored reuse, \(S=20,c=2,r=0\) | 10 / 20 | 0.20× | 46.06 |
| Anchored reuse, \(S=50,c=5,r=0\) | 10 / 50 | 0.20× | **45.75** |
| Dense 15-step | 15 / 15 | 0.30× | 44.10 |
| Anchored reuse, \(S=30,c=2,r=0\) | 15 / 30 | 0.30× | **43.66** |
| Anchored reuse, \(S=50,c=3,r=0\) | ~17 / 50 | 0.34× | 43.57 |

At a matched target-evaluation budget, retaining a finer scheduler grid and reusing the target prediction can outperform uniform timestep reduction.

The result is consistent with a **fine-grid integration effect**: DDIM updates depend nonlinearly on the cumulative noise schedule, so repeated small updates with a reused prediction are not equivalent to one coarse update.

---

## Why Did Spatial Selection Become Useless?

The target's temporal prediction change is highly heterogeneous across tokens:

- pooled across-token CV: **1.25**
- peak CV: **1.96**
- pooled \(p_{90}/p_{50}\): **5.01**
- peak \(p_{90}/p_{50}\): **8.48**
- top-30% token share of total change: **67.4%**
- peak top-30% share: **80.4%**
- pooled neighbor correlation: **0.39**
- peak neighbor correlation: **0.58**

However, the absolute temporal change is only about **0.5% of prediction energy**.

This yields a two-factor view:

\[
\text{value of token-wise correction}
\;\propto\;
\text{temporal sensitivity}
\times
\text{spatial concentration}.
\]

ImageNet-64 DiT-S has:

- high spatial concentration,
- very low recoverable temporal magnitude.

Therefore, the ranking signal is real, but there is little consequential error to allocate.

---

## Block-Sparse Potential

High-change tokens are spatially contiguous. At the same 30% token budget:

| Selection granularity | Captured temporal-change mass |
|---|---:|
| Token-level top-30% | 0.6738 |
| 2×2 token blocks | 0.6216 |
| 4×4 token blocks | 0.5629 |

Relative to token-level selection:

- 2×2 blocks preserve approximately **92%**
- 4×4 blocks preserve approximately **84%**

This suggests that, in harder regimes where correction is actually required, hardware-friendly blockwise execution may retain most of the useful spatial concentration while reducing gather/scatter overhead.

---

## Experimental Progression

### Stage A1 — Selection signal and naive sparse execution

- Compared Sparse-MLP and Sparse-Attn.
- Oracle selection beat random selection at every budget.
- Naive sparse execution remained far from the dense/mixing ceiling.
- Deep sparse suffixes failed catastrophically.

### Stage A2 — Refresh and warm-up controls

- Tested periodic dense suffix refresh.
- Tested dense early-timestep warm-up.
- Both controls failed to improve the Pareto frontier.
- Result isolated representation-depth mismatch rather than generic staleness.

### Stage A3 — Depth-aligned cached execution

- Added per-depth anchor caches.
- Verified exact dense equivalence with a fresh cache.
- Improved FID by 16–28 points over frozen Sparse-Attn at matched ratios.
- Established a monotonic cache-period quality/compute trade-off.

### Stage A4 — Full-network caching and anchor selection

- Extended caching to \(m=0\), with no dense prefix.
- Confirmed that full-network cached execution is viable.
- Introduced a training-free anchor-carried selector.
- Anchor selection recovered most of the oracle-over-random gain.

### Stage A5 — Honest comparison to reduced-step dense sampling

- Mapped dense DDIM from 10 to 50 steps.
- Found an unusually flat dense frontier.
- Combining draft-output DACE with step reduction did not beat dense reduced-step sampling.

### Stage A6 — Seed stability, ceiling closure, and latency reality

- Repeated headline settings across three seeds.
- Added budget-specific mixing ceilings.
- Ran bf16 forward microbenchmarks at batch sizes 1, 4, 8, and 16.
- Found that unstructured token sparsity reduces MACs but often does not reduce latency at small batch sizes.

### Stage A7 — Removing the draft from the output path

- Reused the target's anchor prediction for easy-token outputs.
- Reduced FID by roughly 7.5 at the same configuration.
- Found that oracle, random, anchor, and delta selection were nearly equivalent.
- Identified target-prediction reuse as the important mechanism.

### Stage A8 — Pure temporal reuse and heterogeneity analysis

- Added \(r=0\) controls.
- Found that all \(r>0\) correction variants are dominated by pure reuse.
- Demonstrated low-budget wins over dense timestep reduction.
- Measured temporal-change magnitude, concentration, neighborhood structure, and block capture.

---

## Compute Accounting

All reported `TOTAL` values are normalized to a 50-step dense target:

\[
\mathrm{TOTAL}
=
\frac{\text{total counted target/draft MACs over sampling}}
{\text{50-step dense-target MACs}}.
\]

Important distinctions:

- **Target evaluations**: number of expensive target-model forwards.
- **Scheduler updates**: number of denoising-grid updates.
- **Oracle selector cost**: excluded from deployable compute and reported only as an upper bound.
- **Anchor/delta/random/rotate selectors**: deployable costs are included.
- **Wall-clock latency** may differ substantially from MAC ratios because of gather, scatter, projection, and kernel-launch overhead.

---

## Wall-Clock Findings

On an RTX Pro 6000, bf16:

- Dense DiT-S forward at batch 1: approximately **1.5 ms**
- Token-sparse attention is often slower than dense execution at batch 1–8 despite lower MACs.
- Sparse-MLP begins converting MAC savings into latency savings at batch 16.
- The hard-query Sparse-Attn path remains limited by K/V projection and gather/scatter overhead.

Therefore:

- MACs are the primary algorithmic comparison axis.
- Realized speedups require larger grids, larger batches, grouped execution, or fused block-sparse kernels.
- Pure anchored prediction reuse avoids much of the token-gather machinery and is the most promising low-compute mode in the current setup.

---

## Repository Layout

Adapt the paths below to the checked-out repository.

```text
.
├── fgsi_v2/
│   ├── dit_sparse_sampler.py
│   ├── dit_sparse_bench.py
│   ├── dit_sparse_assemble.py
│   └── ...
├── run_dit_sparse_pipeline.sh
├── run_dit_sparse_stageA2.sh
├── run_dit_sparse_stageA3.sh
├── run_dit_sparse_stageA4.sh
├── run_dit_sparse_stageA5.sh
├── run_dit_sparse_stageA6.sh
├── results/
│   ├── sweep/
│   │   ├── sparse_results.csv
│   │   └── sparse_results.md
│   ├── heterogeneity_v2/
│   │   └── heterogeneity.png
│   ├── figs/
│   │   ├── pareto_total_vs_fid.png
│   │   └── ceiling_closure.png
│   └── sparse_bench_bf16.json
└── README.md
```

---

## Reproducing the Experiments

The exact command-line arguments may depend on the local repository revision and checkpoint paths. The stage scripts are the recommended entry points.

```bash
# Baseline sparse execution and controls
STAGE=A bash run_dit_sparse_pipeline.sh

# Refresh / warm-up controls
bash run_dit_sparse_stageA2.sh

# Depth-aligned cached execution
bash run_dit_sparse_stageA3.sh

# Full-network cache and anchor selector
bash run_dit_sparse_stageA4.sh

# Step reduction × sparsity study
bash run_dit_sparse_stageA5.sh

# Seed repeats, ceiling closure, and latency benchmark
bash run_dit_sparse_stageA6.sh
```

Later target-cache, \(r=0\), selector-equivalence, and heterogeneity experiments should be run with the corresponding repository revision or experiment launcher. Record at minimum:

```text
selector
suffix_mode
easy_source
steps
cache_period
split
hard_ratio
total_compute
fid
seed
```

Expected result tables are assembled under:

```text
results/dit_in64_sparse/sweep/sparse_results.csv
results/dit_in64_sparse/sweep/sparse_results.md
```

---

## Recommended Environment

The experiments were developed with:

- Python 3
- PyTorch with CUDA
- bf16 inference where supported
- NVIDIA RTX Pro 6000-class GPU
- ImageNet-64
- `clean-fid` for FID-10k evaluation

Checkpoint summary:

| Model | Parameters | Blocks | Tokens |
|---|---:|---:|---:|
| DiT-S target | 33.0M | 12 | 256 |
| DiT-Nano draft | 1.4M | compact | 256 |

Both models were trained for 300k steps in the reported study.

---

## Key Takeaways

1. **Naively freezing easy tokens is invalid** because representation depth matters.
2. **Depth-aligned temporal caching fixes the execution problem exactly under a fresh cache.**
3. **Draft-output DACE reaches the verifier mixing ceiling at much lower compute.**
4. **Cached target predictions remove the draft-quality ceiling.**
5. **In the low-drift ImageNet-64 regime, token-wise correction is unnecessary.**
6. **Pure anchored prediction reuse can outperform uniform step reduction at matched target-evaluation cost.**
7. **Spatial heterogeneity alone is insufficient; temporal-error magnitude must also be large.**
8. **Block-sparse correction is a promising systems direction for higher-drift, higher-resolution workloads.**

---

## Limitations

- Results currently focus on one target/draft pair and ImageNet-64.
- Selection inertness is a property of this low-drift operating regime, not diffusion models in general.
- The fine-grid advantage has been demonstrated with the reported DDIM setup and should be re-evaluated for other solvers.
- MAC reduction does not automatically imply wall-clock speedup.
- Higher-resolution, conditional, editing, inpainting, or super-resolution tasks may restore the value of spatial correction.
- Stronger draft models may raise the verifier mixing ceiling.

---

## Future Work

- High-resolution DiTs with larger token grids
- Conditional inpainting and super-resolution
- Block-sparse or window-sparse correction kernels
- Fused cache/gather/scatter implementations
- Solver-general temporal prediction reuse
- Adaptive anchor placement using temporal magnitude or log-SNR distance
- Stronger drafts and draft-scaling analysis
- Cross-model validation of the two-factor deployment test

---

## Citation

The manuscript is currently under anonymous review. Add the public BibTeX entry here only after the review policy permits de-anonymization and public distribution.

```bibtex
@article{dace2027,
  title   = {From Verification to Execution: Depth-Aligned Caching Turns Token-Level Verifier Decisions into Sparse Diffusion Transformer Computation},
  author  = {Anonymous},
  journal = {Under review},
  year    = {2027}
}
```

---

## License

Add the intended software license before public release. Ensure that model checkpoints, ImageNet data, and any third-party code are redistributed only under their respective licenses.
