# HDP — Hidden Diploid Process

Copy-number inference for single-cell sequencing data using a
negative-binomial Hidden Markov Model and information-criterion–based
model selection.

---

## Overview

HDP takes a matrix of read counts (cells × genomic bins) and, for each
cell, infers the best-fit negative-binomial dispersion parameter **r**
alongside the success probability **p**. Both parameters govern the
noise model of the HMM and carry biological meaning: **r** captures the
per-read (per-copy) overdispersion of sequencing counts across bins, while
**p** determines the mean-to-variance relationship.

### What HDP outputs

For each cell:

| Field | Description |
|---|---|
| `p_refined` | Estimated NegBin success probability |
| `r_ICL` / `r_BIC` / `r_AIC` | Best-fit dispersion selected by each criterion |
| `candidates` | All deduplicated candidate r values with per-criterion scores |

---

## Model

Each cell is modelled as a length-T sequence of read counts
x₁, …, x_T, where T is the number of genomic bins.

### Emission distribution

At each bin t the hidden copy number c_t ∈ {1, …, C_max} generates:

```
x_t | c_t  ~  NegBin( n = c_t · r,  p )
```

Mean of this distribution: `c_t · r · (1−p)/p`  
Variance: `c_t · r · (1−p)/p²`

### Transition distribution

Copy-number switches follow a first-order Markov chain. HDP learns both
the switch probability s and the steady-state occupancy distribution over
copy-number states from the data.

### Parameters inferred

| Symbol | Meaning | How inferred |
|---|---|---|
| r | Per-read dispersion | Moment matching + model selection |
| p | Success probability | 3-point BW refinement, then fixed |
| s | Switch probability | EM (Baum-Welch M-step) |
| occ | Copy-number occupancy | EM (Baum-Welch M-step) |

---

## Algorithm

For each cell, HDP performs five phases:

### Phase R — p refinement

A quick estimate p₀ is computed from the raw counts using a mod-K
variance-to-mean ratio. Three short Baum-Welch (BW) passes are then
run, each starting from a different r_init:

```
r_init = median(counts) / d  ×  p₀ / (1−p₀)    for d ∈ {2, 4, 8}
```

The run with the highest converged log-likelihood provides **p_refined**.
This step is cheap and runs in parallel across cells.

### Phase C — candidate generation

Forty r_init values are generated from p_refined via:

```
r_init = Σ(counts) · p_refined/(1−p_refined) / (T · θ)
```

where θ is drawn from a uniform grid [0.9, 10.0]. This spans a wide
range of biologically plausible dispersion values.

### Phase E — candidate evaluation

For each of the 40 candidates, HDP runs two BW passes — both with
**p fixed** to p_refined:

- **Phase 1** — uniform-transition BW, moment-matching r update.
- **Phase 2** — adaptive-transition BW, r fixed at the Phase-1 output.

Phase 2 converges to the optimal transition structure (s and occ) given
the fixed (r, p) pair.

### Phase S — model selection

Candidates with near-identical r values (rounded to 2 decimal places)
are deduplicated by keeping the highest-LL entry per unique r. All
remaining unique candidates are ranked by:

| Criterion | Formula |
|---|---|
| AIC | LL − k_eff |
| BIC | LL − ½ k_eff log T |
| ICL | LL − ½ C_max log T − H |

where k_eff is the maximum copy number observed in the Viterbi path,
T is the number of bins, and H is the HMM posterior entropy.

> **No local-maxima filter is applied.** Every deduplicated candidate
> is passed to the model-selection step.

---

## Installation

```bash
pip install numpy scipy
# then place hdp.py wherever you need it, or add it to your PATH
```

Python ≥ 3.8 is required. No additional build steps.

---

## Quick Start

### CLI — one command

```bash
# From a NumPy archive
python hdp.py counts.npz

# From a CSV file, choosing BIC and a custom output location
python hdp.py counts.csv --criterion BIC --out results/run1 --verbose

# Limit memory and speed up with fewer candidates
python hdp.py counts.npz --n_cand 20 --workers 16
```

### Python API — three lines

```python
import numpy as np
from hdp import infer

counts  = np.load("counts.npz")["counts"]   # shape (n_cells, n_bins)
results = infer(counts, criterion="ICL", verbose=True)

for cell in results:
    print(f"cell {cell['cell_id']:4d}  r={cell['r_ICL']:.2f}  p={cell['p_refined']:.3f}")
```

---

## Input Format

HDP accepts two input formats.

### NumPy archive (`.npz`)

```python
# Create from a numpy array:
import numpy as np
counts = ...   # integer array, shape (n_cells, n_bins)
np.savez_compressed("counts.npz", counts=counts)
```

The archive must contain a key named `"counts"`. HDP will warn and fall
back to the first available key if `"counts"` is missing.

### CSV / TSV (`.csv`, `.tsv`, `.txt`)

A plain text table where:
- rows correspond to cells
- columns correspond to genomic bins
- values are non-negative integers
- **no header row** is included

The delimiter (comma or tab) is auto-detected. Example:

```
0  5  12  3  8  0  2
1  8   9  4  5  1  3
0  0   7  6  2  0  1
```

> For large matrices (thousands of cells × thousands of bins) the `.npz`
> format is strongly recommended — it loads ~10× faster and uses less
> memory.

---

## CLI Reference

```
python hdp.py INPUT [OPTIONS]

Positional:
  INPUT           Path to count matrix (.npz, .csv, or .tsv)

Options:
  --out PREFIX    Output file prefix (default: hdp_results)
                  Creates PREFIX.tsv and PREFIX.npz
  --criterion     AIC | BIC | ICL  (default: ICL)
                  Which criterion to use for r_best
  --c_max INT     Maximum copy number considered  (default: 80)
  --n_cand INT    Number of r_init candidates per cell  (default: 40)
  --workers INT   Parallel worker processes  (default: all CPU cores)
  --verbose       Print per-phase progress
  -h, --help      Show this message and exit
```

### Examples

```bash
# Minimal run — ICL, 80 copy-number states, 40 candidates
python hdp.py data/counts.npz

# BIC, narrower state space, more candidates, explicit output dir
python hdp.py data/counts.npz --criterion BIC --c_max 60 --n_cand 60 \
    --out results/exp1 --workers 32 --verbose

# Tab-separated input
python hdp.py data/matrix.tsv --out results/from_tsv
```

---

## Python API Reference

### `infer(counts, *, c_max, n_candidates, criterion, n_workers, verbose)`

Main inference function. See docstring in `hdp.py` for full parameter
descriptions.

```python
results = infer(
    counts,                 # (n_cells, n_bins) integer array
    c_max=80,               # max copy number
    n_candidates=40,        # r_init candidates per cell
    criterion="ICL",        # default selection criterion
    n_workers=None,         # None → os.cpu_count()
    verbose=False,
)
```

**Returns**: `list` of `dict`, one per cell. See [Output Format](#output-format).

---

### `load_counts(path)`

```python
counts = load_counts("data/counts.npz")   # or .csv / .tsv
# Returns numpy int64 array of shape (n_cells, n_bins)
```

---

### `save_results(results, prefix)`

```python
save_results(results, "results/run1")
# Writes results/run1.tsv  and  results/run1.npz
```

---

## Output Format

### Summary table (`<prefix>.tsv`)

One row per cell. Columns:

| Column | Type | Description |
|---|---|---|
| `cell_id` | int | Row index in the input count matrix |
| `p_init` | float | Initial p estimate (mod-K heuristic) |
| `p_refined` | float | p after 3-point BW refinement |
| `r_AIC` | float | Best r by AIC |
| `r_BIC` | float | Best r by BIC |
| `r_ICL` | float | Best r by ICL |
| `r_best` | float | Best r by the chosen `--criterion` |
| `ll_best` | float | Log-likelihood of the winning candidate |
| `n_candidates` | int | Unique r values after deduplication |

### Full archive (`<prefix>.npz`)

Contains the same summary columns as flat arrays, plus:

| Key | Shape | Description |
|---|---|---|
| `cand_r` | (n_cells, max_cand) | r values of all candidates |
| `cand_ll` | (n_cells, max_cand) | Log-likelihoods |
| `cand_AIC` | (n_cells, max_cand) | AIC scores |
| `cand_BIC` | (n_cells, max_cand) | BIC scores |
| `cand_ICL` | (n_cells, max_cand) | ICL scores |

Cells with fewer than `max_cand` candidates are padded with `NaN`.

```python
import numpy as np

data = np.load("hdp_results.npz")
print(data["r_ICL"])          # best r per cell, shape (n_cells,)
print(data["cand_r"][0])      # all candidate r values for cell 0
print(data["cand_ICL"][0])    # ICL score for each candidate of cell 0
```

---

## Python API walkthrough

```python
import numpy as np
from hdp import infer, load_counts, save_results

# 1. Load data
counts = load_counts("data/counts.npz")   # shape (200, 5000)

# 2. Run inference
results = infer(counts, criterion="ICL", n_candidates=40,
                c_max=80, verbose=True)

# 3. Inspect results
for cell in results[:5]:
    print(
        f"cell {cell['cell_id']:3d} | "
        f"p_refined={cell['p_refined']:.3f} | "
        f"r_ICL={cell['r_ICL']:.2f}  r_BIC={cell['r_BIC']:.2f}"
    )

# 4. Examine candidate scores for a specific cell
cell = results[0]
print(f"\n{cell['n_candidates']} unique candidates for cell 0:")
for cand in cell["candidates"]:
    print(f"  r={cand['r']:7.3f}  ll={cand['ll']:9.1f}  "
          f"ICL={cand['ICL']:9.1f}  BIC={cand['BIC']:9.1f}")

# 5. Save
save_results(results, "output/run1")
```

---

## Tips

**Choosing `c_max`**  
Set `c_max` to the highest copy number you expect in your data.
Values between 40 and 100 cover most single-cell WGS applications.
Higher values increase memory and runtime linearly.

**Choosing the criterion**  
- **ICL** penalises models with high posterior entropy, favouring
  solutions where the HMM is confident about the copy-number assignment.
  Recommended for well-resolved data.  
- **BIC** provides a consistent penalty proportional to log T, suitable
  when comparing models across cells with the same bin count.  
- **AIC** gives the least penalty and will tend to select higher r values;
  useful as a liberal bound.

**Number of candidates (`--n_cand`)**  
40 candidates is a good default. Increase to 60–80 for cells where
the best-r landscape is flat or multi-modal. Decrease to 20 for very
large cohorts where runtime is a bottleneck.

**Memory usage**  
The Viterbi paths (int16) are the largest in-memory structure:
`n_cells × n_candidates × n_bins × 2 bytes`. For 500 cells × 40
candidates × 5000 bins this is ~200 MB. If memory is tight, reduce
`n_candidates` or process cells in batches:

```python
results = []
batch = 100
for start in range(0, n_cells, batch):
    results += infer(counts[start:start+batch], verbose=True)
```

**Parallelism**  
All three compute-heavy phases (refinement, candidate evaluation) are
fully parallelised with `multiprocessing`. The default is all available
CPU cores. On shared-cluster nodes set `--workers` to your job's
allocated core count.

**Very sparse cells**  
Cells where `counts.sum() == 0` or where fewer than ~100 bins have
non-zero counts may produce unreliable estimates. HDP will still return
a result (p falls back to 0.5; r to an arbitrary candidate) but such
cells should be filtered before downstream analysis.

---

## Parameter reference

| Parameter | Default | Description |
|---|---|---|
| `c_max` | 80 | Maximum copy number (HMM state space = {1, …, c_max}) |
| `n_candidates` | 40 | r_init candidates per cell |
| `criterion` | `"ICL"` | Selection criterion for `r_best` |
| `n_workers` | CPU count | Parallel worker processes |
| `EM_ITER` | 200 | Maximum BW iterations (hardcoded) |
| `EM_TOL` | 1e-4 | LL convergence threshold (hardcoded) |
| `REFINE_DIVISORS` | [2,4,8] | Median fractions for p refinement (hardcoded) |

---

## License

MIT License. See `LICENSE` for details.
