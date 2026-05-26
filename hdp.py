#!/usr/bin/env python3
"""
hdp.py — Hidden Diploid Process
================================

Infers the negative-binomial dispersion parameter *r* for each cell in a
read-count matrix using a Hidden Markov Model over copy-number states and a
three-point p-refinement strategy.

Model
-----
Each cell is modelled as an HMM in which:

  * Hidden states are integer copy numbers  c ∈ {1, …, C_max}.
  * Observed read counts at bin t follow NegBin(n = c·r, p).
  * Transitions are governed by a learned switch probability s.

The dispersion r is selected by comparing a set of candidate values under
AIC, BIC, and ICL criteria after fitting the HMM with Baum-Welch EM.

Algorithm (per cell)
--------------------
  1. p-init      Estimate p₀ via a mod-K variance-to-mean ratio on the raw
                 read counts.
  2. Refinement  Run three short BW passes with r_init chosen so that
                     r_init · (1−p₀)/p₀ = median(counts) / d
                 for d ∈ {2, 4, 8}.  The pass with the highest converged
                 log-likelihood determines *p_refined*.
  3. Candidates  Generate N_CANDIDATES r_init values from p_refined via a
                 moment-matching heuristic over a θ grid.
  4. Evaluation  For each candidate run Phase-1 (uniform-transition BW,
                 r updated by moment matching, p fixed to p_refined) then
                 Phase-2 (adaptive-transition BW, p fixed).
  5. Selection   Deduplicate r values (round to 2 dp; keep best-LL entry),
                 then rank **all** unique candidates by AIC, BIC, and ICL.
                 No local-maxima filtering is applied.

CLI quick-start
---------------
  python hdp.py counts.npz
  python hdp.py counts.csv --criterion ICL --out results/my_run --verbose

Python quick-start
------------------
  from hdp import infer
  import numpy as np

  counts  = np.load("counts.npz")["counts"]   # shape (n_cells, n_bins)
  results = infer(counts, criterion="ICL", verbose=True)
  for cell in results:
      print(cell["cell_id"], cell["r_ICL"], cell["p_refined"])
"""

import os
import sys
import csv
import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy.stats import nbinom
from scipy.special import gammaln as _gammaln
import numba


# ---------------------------------------------------------------------------
# Algorithm constants  (may be overridden via infer() keyword arguments)
# ---------------------------------------------------------------------------

REFINE_DIVISORS   = [2, 4, 8]       # median fractions for 3-point refinement
DEFAULT_C_MAX     = 80               # maximum copy number considered
DEFAULT_N_CAND    = 40               # number of r_init candidates
DEFAULT_CRITERION = "ICL"            # default model-selection criterion
THETA_MIN         = 0.9
THETA_MAX         = 10.0
EM_ITER           = 200
EM_TOL            = 1e-4
P_CLAMP_LO        = 1e-4
P_CLAMP_HI        = 1.0 - 1e-4
R_CLAMP_LO        = 1e-6
R_CLAMP_HI        = 1e8
P_INIT_K          = 100              # mod-K group size for p initialisation


# ---------------------------------------------------------------------------
# HMM helpers
# ---------------------------------------------------------------------------

def _make_A(s, occ):
    """Adaptive leave-distribution transition matrix."""
    n = len(occ)
    leave = np.tile(occ, (n, 1))
    np.fill_diagonal(leave, 0.0)
    row_sums = leave.sum(axis=1, keepdims=True)
    leave /= np.maximum(row_sums, 1e-300)
    A = s * leave
    np.fill_diagonal(A, 1.0 - s)
    return A


def _nbinom_pmf(obs, nr, p):
    """Vectorized NegBin PMF via log-space gammaln; faster than scipy.stats.nbinom.pmf.

    obs : (T,)   integer counts
    nr  : (n,)   n * r  (= state * r)
    p   : float  success probability

    Returns (T, n) array clipped to >= 1e-300.

    scipy convention: PMF(k; n, p) = C(k+n-1,k) * p^n * (1-p)^k
    so log PMF = lgamma(k+n) - lgamma(k+1) - lgamma(n) + n*log(p) + k*log(1-p)
    """
    x  = obs[:, None].astype(np.float64)   # (T, 1)
    nr = nr[None, :]                        # (1, n)
    log_pmf = (_gammaln(x + nr)
               - _gammaln(x + 1.0)
               - _gammaln(nr)
               + nr * np.log(p)
               + x  * np.log1p(-p))
    return np.maximum(np.exp(log_pmf), 1e-300)


@numba.jit(nopython=True, cache=True)
def _forward(B, A):
    """Scaled forward pass.  B: (T,n), A: (n,n).  Returns (alpha, scales)."""
    T, n = B.shape
    alpha  = np.empty((T, n))
    scales = np.empty(T)
    alpha[0] = B[0] / n
    s = alpha[0].sum()
    if s < 1e-300:
        s = 1e-300
    scales[0] = s
    alpha[0] /= s
    for t in range(1, T):
        alpha[t] = alpha[t - 1] @ A * B[t]
        s = alpha[t].sum()
        if s < 1e-300:
            s = 1e-300
        scales[t] = s
        alpha[t] /= s
    return alpha, scales


@numba.jit(nopython=True, cache=True)
def _backward(B, A, scales):
    """Scaled backward pass.  B: (T,n), A: (n,n), scales: (T,).  Returns beta."""
    T, n = B.shape
    beta = np.empty((T, n))
    beta[T - 1] = 1.0
    for t in range(T - 2, -1, -1):
        s = scales[t + 1]
        if s < 1e-300:
            s = 1e-300
        beta[t] = A @ (B[t + 1] * beta[t + 1]) / s
        b_max = beta[t].max()
        if b_max > 1e100:
            beta[t] /= b_max
    return beta


def _compute_entropy(obs, C_max, r, p, A, B=None):
    """HMM posterior entropy  H = −Σ γ_t(i) log γ_t(i).

    Pass B to reuse an already-computed emission matrix and skip nbinom_pmf.
    """
    n = C_max
    if B is None:
        states = np.arange(1, n + 1, dtype=np.float64)
        B = _nbinom_pmf(obs, states * r, p)
    alpha, scales = _forward(B, A)
    beta = _backward(B, A, scales)
    gamma = alpha * beta
    gamma /= np.maximum(gamma.sum(axis=1, keepdims=True), 1e-300)
    return float(-np.sum(gamma * np.log(np.maximum(gamma, 1e-300))))


def _viterbi(obs, C_max, r, p, A, B=None):
    """Viterbi decoding; returns copy-number path as int16 array.

    Pass B to reuse an already-computed emission matrix and skip nbinom_pmf.
    """
    n = C_max
    T = len(obs)
    if B is None:
        states = np.arange(1, n + 1, dtype=np.float64)
        B = _nbinom_pmf(obs, states * r, p)
    log_A = np.log(np.maximum(A, 1e-300))
    log_B = np.log(B)
    delta = np.empty((T, n))
    psi = np.zeros((T, n), dtype=np.int16)
    delta[0] = np.log(1.0 / n) + log_B[0]
    for t in range(1, T):
        trans = delta[t - 1][:, None] + log_A
        psi[t] = np.argmax(trans, axis=0)
        delta[t] = np.max(trans, axis=0) + log_B[t]
    path = np.empty(T, dtype=np.int16)
    path[-1] = np.argmax(delta[-1])
    for t in range(T - 2, -1, -1):
        path[t] = psi[t + 1, path[t + 1]]
    return (path + 1).astype(np.int16)


# ---------------------------------------------------------------------------
# p estimation
# ---------------------------------------------------------------------------

def _estimate_p_init(obs, K=P_INIT_K):
    """Mod-K variance-to-mean ratio estimator for p (r-free, fast)."""
    S = np.array([obs[i::K].sum() for i in range(K)], dtype=float)
    mu = S.mean()
    var = S.var(ddof=1)
    if var <= 0 or mu <= 0:
        return 0.5
    p_raw = mu / var
    p_cor = p_raw * (K - 3) / (K - 1)
    return float(np.clip(p_cor, P_CLAMP_LO, P_CLAMP_HI))


def _estimate_p_from_posteriors(obs, gamma, states):
    """Method-B posterior p estimator:  p = mean(y)/var(y) · mean(1/E[C]).

    Uses y_t = x_t / E[C_t] with E[C_t] = Σ_i γ_t(i) · i.
    Returns None when the estimate is numerically unreliable.
    """
    E_C = gamma @ states
    valid = E_C > 1e-6
    if valid.sum() < 4:
        return None
    E_C_v = E_C[valid]
    y = obs[valid].astype(float) / E_C_v
    mu = y.mean()
    var = y.var(ddof=1)
    if var <= 0 or mu <= 0:
        return None
    correction = np.mean(1.0 / E_C_v)
    return float(np.clip(mu / var * correction, P_CLAMP_LO, P_CLAMP_HI))


def _r_init_from_median(obs, p_init, divisor):
    """r_init such that  r_init · (1−p)/p = median(obs) / divisor."""
    target = float(np.median(obs)) / float(divisor)
    if p_init >= P_CLAMP_HI or target <= 0:
        return 1.0
    r_init = target * p_init / (1.0 - p_init)
    return float(np.clip(r_init, R_CLAMP_LO, R_CLAMP_HI))


# ---------------------------------------------------------------------------
# Baum-Welch variants
# ---------------------------------------------------------------------------

def _bw_rp_approx(obs, C_max, r_init, p_init, n_iter=EM_ITER, tol=EM_TOL):
    """Uniform-transition BW that updates both r (moment matching) and p (Method B).

    Used for the refinement step.  Returns (r_final, p_final, ll_final).
    """
    n = C_max
    T = len(obs)
    states = np.arange(1, n + 1, dtype=np.float64)
    r = float(max(r_init, R_CLAMP_LO))
    p = float(np.clip(p_init, P_CLAMP_LO, P_CLAMP_HI))
    s = 0.01
    obs_sum = float(obs.sum())
    A = np.full((n, n), s / (n - 1))
    np.fill_diagonal(A, 1.0 - s)
    ll_prev = ll = -np.inf

    for _ in range(n_iter):
        B = _nbinom_pmf(obs, states * r, p)
        alpha, scales = _forward(B, A)
        ll = float(np.log(scales).sum())
        if abs(ll - ll_prev) < tol:
            break
        ll_prev = ll
        beta = _backward(B, A, scales)
        gamma = alpha * beta
        gamma /= np.maximum(gamma.sum(axis=1, keepdims=True), 1e-300)
        hard = gamma.argmax(axis=1)
        s = max(float((hard[1:] != hard[:-1]).sum()) / (T - 1), 1.0 / T)
        A = np.full((n, n), s / (n - 1))
        np.fill_diagonal(A, 1.0 - s)
        p_new = _estimate_p_from_posteriors(obs, gamma, states)
        if p_new is not None:
            p = p_new
        exp_C_sum = float((gamma @ states).sum())
        if exp_C_sum > 0 and p < P_CLAMP_HI:
            r = float(np.clip(p / (1.0 - p) * obs_sum / exp_C_sum,
                              R_CLAMP_LO, R_CLAMP_HI))

    return r, p, ll


def _bw_r_fixed_p(obs, C_max, r_init, p_fixed, n_iter=EM_ITER, tol=EM_TOL):
    """Phase-1 BW: uniform transitions, r updated, p held fixed.

    Returns (r_final, ll_final).
    """
    n = C_max
    T = len(obs)
    states = np.arange(1, n + 1, dtype=np.float64)
    r = float(max(r_init, R_CLAMP_LO))
    p = float(np.clip(p_fixed, P_CLAMP_LO, P_CLAMP_HI))
    s = 0.01
    obs_sum = float(obs.sum())
    A = np.full((n, n), s / (n - 1))
    np.fill_diagonal(A, 1.0 - s)
    ll_prev = ll = -np.inf

    for _ in range(n_iter):
        B = _nbinom_pmf(obs, states * r, p)
        alpha, scales = _forward(B, A)
        ll = float(np.log(scales).sum())
        if abs(ll - ll_prev) < tol:
            break
        ll_prev = ll
        beta = _backward(B, A, scales)
        gamma = alpha * beta
        gamma /= np.maximum(gamma.sum(axis=1, keepdims=True), 1e-300)
        hard = gamma.argmax(axis=1)
        s = max(float((hard[1:] != hard[:-1]).sum()) / (T - 1), 1.0 / T)
        A = np.full((n, n), s / (n - 1))
        np.fill_diagonal(A, 1.0 - s)
        exp_C_sum = float((gamma @ states).sum())
        if exp_C_sum > 0 and p < P_CLAMP_HI:
            r = float(np.clip(p / (1.0 - p) * obs_sum / exp_C_sum,
                              R_CLAMP_LO, R_CLAMP_HI))

    return r, ll


def _bw_adaptive_fixed_p(obs, C_max, r, p_fixed, n_iter=EM_ITER, tol=EM_TOL):
    """Phase-2 BW: adaptive leave-distribution transitions, r and p fixed.

    Returns (A_final, ll_final, s_final, B_final) — B_final is the emission
    matrix from the last iteration, cached so callers can reuse it for entropy
    and Viterbi without recomputing nbinom_pmf.
    """
    n = C_max
    T = len(obs)
    states = np.arange(1, n + 1, dtype=np.float64)
    p = float(np.clip(p_fixed, P_CLAMP_LO, P_CLAMP_HI))
    occ = np.ones(n) / n
    s = 0.01
    A = _make_A(s, occ)
    ll_prev = ll = -np.inf
    B = None

    for _ in range(n_iter):
        B = _nbinom_pmf(obs, states * r, p)
        alpha, scales = _forward(B, A)
        ll = float(np.log(scales).sum())
        beta = _backward(B, A, scales)
        gamma = alpha * beta
        gamma /= np.maximum(gamma.sum(axis=1, keepdims=True), 1e-300)
        occ = gamma.mean(axis=0) + 1.0 / (T * n)
        occ /= occ.sum()
        hard = gamma.argmax(axis=1)
        s = max(float((hard[1:] != hard[:-1]).sum()) / (T - 1), 1.0 / T)
        A = _make_A(s, occ)
        if abs(ll - ll_prev) < tol:
            break
        ll_prev = ll

    return A, ll, float(s), B


# ---------------------------------------------------------------------------
# Candidate generation
# ---------------------------------------------------------------------------

def _r_candidates(obs, p, n_cand, n_bins):
    """Generate n_cand r_init values via a moment-matching heuristic.

    Returns an array of length n_cand sorted in ascending order.
    """
    theta_vals = np.linspace(THETA_MIN, THETA_MAX, n_cand)
    p_factor = p / (1.0 - p)
    R_total = float(obs.sum())
    r_vals = R_total * p_factor / (n_bins * theta_vals)
    if R_total <= 0 or not np.all(np.isfinite(r_vals)):
        r_vals = np.linspace(0.1, 10.0, n_cand)
    return r_vals[::-1].copy()   # ascending r


# ---------------------------------------------------------------------------
# Model selection (all deduplicated candidates, no local-maxima filter)
# ---------------------------------------------------------------------------

def _select_models(r_arr, ll_arr, en_arr, vit_arr, n_bins, c_max):
    """Rank deduplicated r candidates by AIC, BIC, and ICL.

    Deduplication: round r to 2 decimal places; keep the highest-LL entry
    for each unique rounded value.  All resulting unique candidates are
    ranked — no further filtering.

    Parameters
    ----------
    r_arr, ll_arr, en_arr : 1-D arrays of length n_candidates
        r values, Phase-2 log-likelihoods, and HMM posterior entropies.
    vit_arr : 2-D int array, shape (n_candidates, n_bins)
        Viterbi copy-number paths; used to count effective states (k).
    n_bins : int
        Sequence length T (used in BIC/ICL penalty).
    c_max : int
        Fixed maximum copy number (used as k in the ICL penalty term).

    Returns
    -------
    dict  with keys "AIC", "BIC", "ICL"; each value is a dict:
        ``r_best``      best r under that criterion
        ``score_best``  criterion score of the winner
        ``candidates``  list of dicts: {"r", "ll", "score"}, sorted by r
    """
    r_rounded = np.round(r_arr, 2)
    unique_vals = np.unique(r_rounded)
    dr, dll, den, dk = [], [], [], []
    for uv in unique_vals:
        idxs = np.where(r_rounded == uv)[0]
        best = idxs[int(np.argmax(ll_arr[idxs]))]
        dr.append(float(r_arr[best]))
        dll.append(float(ll_arr[best]))
        den.append(float(en_arr[best]))
        dk.append(float(vit_arr[best].max()))

    dr = np.array(dr)
    dll = np.array(dll)
    den = np.array(den)
    dk = np.array(dk)
    order = np.argsort(dr)
    dr = dr[order]; dll = dll[order]; den = den[order]; dk = dk[order]

    log_T = np.log(float(n_bins))
    aic = dll - dk
    bic = dll - 0.5 * dk * log_T
    icl = (dll - 0.5 * float(c_max) * log_T) - den

    result = {}
    for crit, score in (("AIC", aic), ("BIC", bic), ("ICL", icl)):
        best_idx = int(np.argmax(score))
        result[crit] = {
            "r_best":      float(dr[best_idx]),
            "score_best":  float(score[best_idx]),
            "candidates":  [
                {"r": float(r), "ll": float(ll_v), "score": float(sc)}
                for r, ll_v, sc in zip(dr, dll, score)
            ],
        }
    return result


# ---------------------------------------------------------------------------
# Module-level parallel workers (must be importable / picklable)
# ---------------------------------------------------------------------------

def _worker_refine(args):
    """3-point p-refinement for one cell.

    Returns (cell_idx, p_init, p_refined).
    """
    cell_idx, obs, C_max = args
    p_init = _estimate_p_init(obs)
    best_ll, best_p = -np.inf, p_init
    for d in REFINE_DIVISORS:
        r_init = _r_init_from_median(obs, p_init, d)
        _, p_f, ll_f = _bw_rp_approx(obs, C_max, r_init, p_init)
        if ll_f > best_ll:
            best_ll, best_p = ll_f, p_f
    return cell_idx, float(p_init), float(best_p)


def _worker_candidate(args):
    """Phase-1 + Phase-2 evaluation for one (cell, candidate r_init) pair.

    Returns (cell_idx, cand_idx, r_final, ll, entropy, viterbi_path).
    """
    cell_idx, cand_idx, obs, r_init, p_refined, C_max = args
    r_final, _      = _bw_r_fixed_p(obs, C_max, r_init, p_refined)
    A, ll, _s, B    = _bw_adaptive_fixed_p(obs, C_max, r_final, p_refined)
    en  = _compute_entropy(obs, C_max, r_final, p_refined, A, B=B)
    vit = _viterbi(obs, C_max, r_final, p_refined, A, B=B)
    return cell_idx, cand_idx, float(r_final), float(ll), float(en), vit


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def infer(counts, *, c_max=DEFAULT_C_MAX, n_candidates=DEFAULT_N_CAND,
          criterion=DEFAULT_CRITERION, n_workers=None, verbose=False):
    """Infer NegBin dispersion *r* for every cell in a count matrix.

    Parameters
    ----------
    counts : array-like, shape (n_cells, n_bins)
        Non-negative integer read counts.  Rows are cells; columns are
        genomic bins (or any ordered sequence positions).
    c_max : int
        Maximum copy number (HMM state space is {1, …, c_max}).
        Default: 80.
    n_candidates : int
        Number of r_init values to evaluate per cell.  More candidates
        improve model coverage at the cost of computation time.
        Default: 40.
    criterion : {"AIC", "BIC", "ICL"}
        Model-selection criterion whose winner is stored in ``r_best``.
        All three criteria are always computed and stored separately.
        Default: "ICL".
    n_workers : int or None
        Number of parallel worker processes.  None → os.cpu_count().
    verbose : bool
        Print progress updates to stdout.

    Returns
    -------
    list of dict
        One dict per cell (in input row order).  Keys:

        ``cell_id``       int — row index in *counts*.
        ``p_init``        float — initial p estimate (mod-K heuristic).
        ``p_refined``     float — p after 3-point BW refinement.
        ``r_best``        float — best r by *criterion*.
        ``r_AIC``         float — best r by AIC.
        ``r_BIC``         float — best r by BIC.
        ``r_ICL``         float — best r by ICL.
        ``ll_best``       float — log-likelihood at r_best.
        ``n_candidates``  int — number of unique r values after dedup.
        ``candidates``    list of dicts: {r, ll, AIC, BIC, ICL} — one per
                          deduplicated candidate, sorted by ascending r.

    Raises
    ------
    ValueError
        If *counts* is not 2-D, contains negative values, or *criterion*
        is not one of the accepted strings.

    Examples
    --------
    >>> import numpy as np
    >>> from hdp import infer
    >>> counts = np.random.randint(0, 30, size=(5, 2000))
    >>> results = infer(counts, criterion="ICL")
    >>> for cell in results:
    ...     print(f"cell {cell['cell_id']}: r={cell['r_ICL']:.2f}  p={cell['p_refined']:.3f}")
    """
    counts = np.asarray(counts, dtype=np.int64)
    if counts.ndim != 2:
        raise ValueError(
            f"counts must be 2-D (n_cells × n_bins), got shape {counts.shape}")
    if counts.min() < 0:
        raise ValueError("counts must be non-negative integers")
    if criterion not in ("AIC", "BIC", "ICL"):
        raise ValueError(
            f"criterion must be 'AIC', 'BIC', or 'ICL' — got {criterion!r}")

    n_cells, n_bins = counts.shape
    if n_workers is None:
        n_workers = os.cpu_count() or 1

    # ----------------------------------------------------------------
    # Phase R: 3-point p-refinement (parallelised over cells)
    # ----------------------------------------------------------------
    p_init_arr    = np.empty(n_cells, dtype=np.float64)
    p_refined_arr = np.empty(n_cells, dtype=np.float64)

    ref_jobs = [(ci, counts[ci], c_max) for ci in range(n_cells)]
    if verbose:
        print(f"[HDP] Phase R — refining p for {n_cells} cells "
              f"({n_workers} workers) …", flush=True)
    done = 0
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = {pool.submit(_worker_refine, j): j for j in ref_jobs}
        for fut in as_completed(futures):
            ci, p_i, p_ref = fut.result()
            p_init_arr[ci]    = p_i
            p_refined_arr[ci] = p_ref
            done += 1
            if verbose and (done % max(1, n_cells // 10) == 0 or done == n_cells):
                print(f"  {done}/{n_cells} cells refined", flush=True)

    # ----------------------------------------------------------------
    # Phase C: generate r_init candidates per cell from p_refined
    # ----------------------------------------------------------------
    r_init_mat = np.empty((n_cells, n_candidates), dtype=np.float64)
    for ci in range(n_cells):
        r_init_mat[ci] = _r_candidates(
            counts[ci], float(p_refined_arr[ci]), n_candidates, n_bins)

    # ----------------------------------------------------------------
    # Phase E: candidate evaluation (parallelised over cells × candidates)
    # ----------------------------------------------------------------
    cand_jobs = [
        (ci, ki, counts[ci], float(r_init_mat[ci, ki]),
         float(p_refined_arr[ci]), c_max)
        for ci in range(n_cells)
        for ki in range(n_candidates)
    ]
    total = len(cand_jobs)
    if verbose:
        print(f"[HDP] Phase E — evaluating {total} (cell, candidate) pairs …",
              flush=True)

    r_final_mat = np.empty((n_cells, n_candidates), dtype=np.float64)
    ll_mat      = np.full((n_cells, n_candidates), -np.inf, dtype=np.float64)
    en_mat      = np.zeros((n_cells, n_candidates), dtype=np.float64)
    vit_mat     = np.zeros((n_cells, n_candidates, n_bins), dtype=np.int16)
    done = 0

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = {pool.submit(_worker_candidate, j): j for j in cand_jobs}
        for fut in as_completed(futures):
            ci, ki, r_f, ll, en, vit = fut.result()
            r_final_mat[ci, ki] = r_f
            ll_mat[ci, ki]      = ll
            en_mat[ci, ki]      = en
            vit_mat[ci, ki]     = vit
            done += 1
            if verbose and (done % max(1, total // 20) == 0 or done == total):
                print(f"  {done}/{total} candidate jobs done", flush=True)

    # ----------------------------------------------------------------
    # Phase S: model selection per cell
    # ----------------------------------------------------------------
    if verbose:
        print("[HDP] Phase S — model selection …", flush=True)

    results = []
    for ci in range(n_cells):
        sel = _select_models(
            r_final_mat[ci], ll_mat[ci], en_mat[ci], vit_mat[ci],
            n_bins=n_bins, c_max=c_max,
        )
        # Build unified candidate list (same r/ll for all criteria, differ by score)
        aic_cands = sel["AIC"]["candidates"]
        bic_cands = sel["BIC"]["candidates"]
        icl_cands = sel["ICL"]["candidates"]
        cand_list = [
            {
                "r":   a["r"],
                "ll":  a["ll"],
                "AIC": a["score"],
                "BIC": b["score"],
                "ICL": c["score"],
            }
            for a, b, c in zip(aic_cands, bic_cands, icl_cands)
        ]
        results.append({
            "cell_id":      ci,
            "p_init":       float(p_init_arr[ci]),
            "p_refined":    float(p_refined_arr[ci]),
            "r_best":       sel[criterion]["r_best"],
            "r_AIC":        sel["AIC"]["r_best"],
            "r_BIC":        sel["BIC"]["r_best"],
            "r_ICL":        sel["ICL"]["r_best"],
            "ll_best":      sel[criterion]["score_best"],
            "n_candidates": len(cand_list),
            "candidates":   cand_list,
        })

    if verbose:
        print("[HDP] Done.", flush=True)
    return results


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def load_counts(path):
    """Load a count matrix from a .npz, .csv, or .tsv file.

    Parameters
    ----------
    path : str
        Path to the file.

    Returns
    -------
    numpy.ndarray, shape (n_cells, n_bins), dtype int64
        Rows are cells; columns are bins.

    Notes
    -----
    **.npz** — expects a key ``"counts"``.  If absent the first array key
    is used (with a warning).

    **.csv / .tsv / .txt** — rows = cells, columns = bins.  No header row.
    The delimiter (comma or tab) is auto-detected from the first 4 KB.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npz":
        data = np.load(path)
        if "counts" in data:
            return data["counts"].astype(np.int64)
        key = list(data.keys())[0]
        warnings.warn(
            f"Key 'counts' not found in {path!r}; using first key {key!r}.")
        return data[key].astype(np.int64)
    if ext in (".csv", ".tsv", ".txt"):
        with open(path, newline="") as fh:
            sample = fh.read(4096)
        dialect = csv.Sniffer().sniff(sample, delimiters=",\t ")
        return np.loadtxt(path, delimiter=dialect.delimiter, dtype=np.int64)
    raise ValueError(
        f"Unsupported file extension: {ext!r}. Accepted: .npz, .csv, .tsv, .txt")


def save_results(results, prefix):
    """Save inference results to ``<prefix>.tsv`` and ``<prefix>.npz``.

    Parameters
    ----------
    results : list of dict
        Output of :func:`infer`.
    prefix : str
        File-path prefix (directory must exist).

    Output files
    ------------
    ``<prefix>.tsv``
        Tab-separated summary — one row per cell.  Columns:
        cell_id, p_init, p_refined, r_AIC, r_BIC, r_ICL, r_best,
        ll_best, n_candidates.

    ``<prefix>.npz``
        Compressed NumPy archive with the same summary fields as
        individual arrays (float32 / int32), plus per-candidate arrays
        ``cand_r``, ``cand_ll``, ``cand_AIC``, ``cand_BIC``, ``cand_ICL``
        of shape (n_cells, max_candidates) padded with NaN where a cell
        has fewer candidates.
    """
    tsv_path = prefix + ".tsv"
    npz_path = prefix + ".npz"

    summary_cols = ["cell_id", "p_init", "p_refined",
                    "r_AIC", "r_BIC", "r_ICL", "r_best", "ll_best", "n_candidates"]
    with open(tsv_path, "w", newline="") as fh:
        fh.write("\t".join(summary_cols) + "\n")
        for cell in results:
            fh.write("\t".join(str(cell[k]) for k in summary_cols) + "\n")

    n = len(results)
    max_cand = max(c["n_candidates"] for c in results)

    cand_r   = np.full((n, max_cand), np.nan, dtype=np.float32)
    cand_ll  = np.full((n, max_cand), np.nan, dtype=np.float32)
    cand_aic = np.full((n, max_cand), np.nan, dtype=np.float32)
    cand_bic = np.full((n, max_cand), np.nan, dtype=np.float32)
    cand_icl = np.full((n, max_cand), np.nan, dtype=np.float32)

    for i, cell in enumerate(results):
        for j, cand in enumerate(cell["candidates"]):
            cand_r[i, j]   = cand["r"]
            cand_ll[i, j]  = cand["ll"]
            cand_aic[i, j] = cand["AIC"]
            cand_bic[i, j] = cand["BIC"]
            cand_icl[i, j] = cand["ICL"]

    np.savez_compressed(
        npz_path,
        cell_id     = np.array([c["cell_id"]       for c in results], dtype=np.int32),
        p_init      = np.array([c["p_init"]        for c in results], dtype=np.float32),
        p_refined   = np.array([c["p_refined"]     for c in results], dtype=np.float32),
        r_AIC       = np.array([c["r_AIC"]         for c in results], dtype=np.float32),
        r_BIC       = np.array([c["r_BIC"]         for c in results], dtype=np.float32),
        r_ICL       = np.array([c["r_ICL"]         for c in results], dtype=np.float32),
        r_best      = np.array([c["r_best"]        for c in results], dtype=np.float32),
        ll_best     = np.array([c["ll_best"]       for c in results], dtype=np.float32),
        n_candidates= np.array([c["n_candidates"]  for c in results], dtype=np.int32),
        cand_r=cand_r, cand_ll=cand_ll,
        cand_AIC=cand_aic, cand_BIC=cand_bic, cand_ICL=cand_icl,
    )
    print(f"Saved: {tsv_path}")
    print(f"Saved: {npz_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _cli():
    parser = argparse.ArgumentParser(
        prog="hdp",
        description="HDP — Hidden Diploid Process: NegBin HMM copy-number inference",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python hdp.py counts.npz\n"
            "  python hdp.py counts.csv --criterion BIC --out out/run1 --verbose\n"
            "  python hdp.py matrix.tsv --c_max 60 --n_cand 60 --workers 8\n"
        ),
    )
    parser.add_argument("input",
                        help="Count matrix file (.npz with key 'counts', .csv, or .tsv)")
    parser.add_argument("--out", default="hdp_results",
                        help="Output file prefix (default: hdp_results)")
    parser.add_argument("--criterion", choices=["AIC", "BIC", "ICL"], default="ICL",
                        help="Default selection criterion written to r_best (default: ICL)")
    parser.add_argument("--c_max", type=int, default=DEFAULT_C_MAX,
                        help=f"Maximum copy number / HMM state count (default: {DEFAULT_C_MAX})")
    parser.add_argument("--n_cand", type=int, default=DEFAULT_N_CAND,
                        help=f"r_init candidates per cell (default: {DEFAULT_N_CAND})")
    parser.add_argument("--workers", type=int, default=None,
                        help="Parallel worker processes (default: CPU count)")
    parser.add_argument("--verbose", action="store_true",
                        help="Print per-phase progress")
    return parser


def main():
    args = _cli().parse_args()

    out_dir = os.path.dirname(args.out)
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    print(f"[HDP] Loading {args.input} …", flush=True)
    counts = load_counts(args.input)
    n_cells, n_bins = counts.shape
    print(f"[HDP] {n_cells} cells × {n_bins} bins  |  "
          f"c_max={args.c_max}  n_cand={args.n_cand}  "
          f"criterion={args.criterion}", flush=True)

    results = infer(
        counts,
        c_max=args.c_max,
        n_candidates=args.n_cand,
        criterion=args.criterion,
        n_workers=args.workers,
        verbose=args.verbose or True,
    )

    save_results(results, args.out)


if __name__ == "__main__":
    main()
