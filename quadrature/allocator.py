"""
quadrature/allocator.py
=======================
Optimal point allocation using Lagrange multipliers.

THE OPTIMIZATION PROBLEM:
  We want to integrate f on [a,b] using a total budget of N function
  evaluations, split across k regions.  Let n_i = points in region i.

  Minimize:    E_total = sum_i  C_i * n_i^(-alpha_i)      (total error)
  Subject to:  sum_i n_i = N                               (budget constraint)

  Each E_i = C_i * n_i^(-alpha_i) is our error model from error_model.py.

THE SOLUTION (Lagrange multipliers):
  Set d/dn_i [E_total + lambda*(sum n_i - N)] = 0:

      -alpha_i * C_i * n_i^(-alpha_i - 1) + lambda = 0
      => n_i^(alpha_i + 1) = alpha_i * C_i / lambda
      => n_i* = (alpha_i * C_i / lambda)^(1/(alpha_i + 1))

  This is the key formula! It says:
  - Hard regions (large C_i) get MORE points
  - Slow-converging regions (small alpha_i) get MORE points
  - lambda is a scalar that enforces the budget constraint

  To find lambda: plug n_i*(lambda) into sum n_i = N and solve.
  This is a 1D root-finding problem (monotone in lambda).

KEY INSIGHT vs classical adaptive quadrature:
  Classical methods allocate REACTIVELY: they see a big error, then refine.
  Our method allocates PROACTIVELY: we predict C_i, alpha_i first,
  then compute the optimal allocation BEFORE spending any real computation.
"""

import numpy as np
from scipy.optimize import brentq


def optimal_allocation(C_vals, alpha_vals, N_total, n_min=2):
    """
    Compute the optimal integer point allocation across regions.

    Parameters
    ----------
    C_vals     : array of shape (k,) — difficulty constants per region
    alpha_vals : array of shape (k,) — convergence rates per region
    N_total    : int   — total point budget
    n_min      : int   — minimum points per region (default 2)

    Returns
    -------
    n_alloc : array of shape (k,) of int — points per region
    
    How it works:
      1. Compute the continuous optimum n_i*(lambda) as a function of lambda
      2. Find the lambda that makes sum(n_i*) = N_total via Brent's method
      3. Round to integers while respecting the budget
    """
    k = len(C_vals)
    C = np.asarray(C_vals, dtype=float)
    alpha = np.asarray(alpha_vals, dtype=float)

    def n_star(lam):
        """Continuous optimal allocation for a given lambda."""
        return (alpha * C / lam) ** (1.0 / (alpha + 1.0))

    def budget_residual(lam):
        """We want sum(n_star(lam)) = N_total."""
        return np.sum(n_star(lam)) - N_total

    # Find the valid range for lambda
    # As lambda -> 0:   n_i -> inf  (sum too large)
    # As lambda -> inf: n_i -> 0    (sum too small)
    lam_lo = 1e-15
    lam_hi = 1e15

    # Brent's method: fast, robust 1D root finding on a monotone function
    try:
        lam_opt = brentq(budget_residual, lam_lo, lam_hi, xtol=1e-10, maxiter=200)
        n_continuous = n_star(lam_opt)
    except ValueError:
        # Fallback: uniform allocation
        n_continuous = np.full(k, N_total / k)

    # Convert to integers:
    # 1. Give each region its minimum
    n_alloc = np.full(k, n_min, dtype=int)
    remaining = N_total - k * n_min

    # 2. Distribute the remaining budget proportionally to n_continuous
    if remaining > 0:
        extra = np.maximum(n_continuous - n_min, 0.0)
        extra_total = extra.sum()
        if extra_total > 0:
            proportions = extra / extra_total
        else:
            proportions = np.ones(k) / k

        # Largest remainder method for integer rounding
        raw = proportions * remaining
        floor_vals = np.floor(raw).astype(int)
        leftovers = raw - floor_vals
        given = floor_vals.sum()
        still_need = remaining - given
        # Give 1 extra to regions with largest fractional parts
        top_indices = np.argsort(-leftovers)[:still_need]
        floor_vals[top_indices] += 1
        n_alloc += floor_vals

    return n_alloc


def expected_total_error(C_vals, alpha_vals, n_alloc):
    """
    Compute the predicted total error given an allocation.
    
    E_total = sum_i C_i * n_i^(-alpha_i)
    """
    C = np.asarray(C_vals)
    alpha = np.asarray(alpha_vals)
    n = np.asarray(n_alloc, dtype=float)
    return np.sum(C * n ** (-alpha))


def uniform_allocation(N_total, k, n_min=2):
    """Baseline: split budget equally (what classical methods roughly do)."""
    n_each = max(n_min, N_total // k)
    n_alloc = np.full(k, n_each, dtype=int)
    # Adjust total to exactly N_total
    diff = N_total - n_alloc.sum()
    n_alloc[:diff] += 1  # give 1 extra to first few regions
    return n_alloc


# ── Quick self-test ────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 65)
    print("DEMO: Optimal allocation for a function with one hard region")
    print("=" * 65)

    # Simulate: 8 regions, region 3 is hard (high C, low alpha = near singularity)
    np.random.seed(42)
    k = 8
    C_vals = np.array([1e-3, 1e-3, 1e-3, 5e2, 1e-3, 1e-3, 1e-3, 1e-3])
    alpha_vals = np.array([8.0, 8.0, 8.0, 1.5, 8.0, 8.0, 8.0, 8.0])
    N_total = 80

    n_opt = optimal_allocation(C_vals, alpha_vals, N_total)
    n_uni = uniform_allocation(N_total, k)

    print(f"\n  Total budget: N = {N_total}")
    print(f"\n  Region:       {list(range(k))}")
    print(f"  C_i:          {[f'{c:.0e}' for c in C_vals]}")
    print(f"  alpha_i:      {list(alpha_vals)}")
    print(f"\n  Uniform alloc:  {list(n_uni)}  (total={n_uni.sum()})")
    print(f"  Optimal alloc:  {list(n_opt)}  (total={n_opt.sum()})")

    e_uni = expected_total_error(C_vals, alpha_vals, n_uni)
    e_opt = expected_total_error(C_vals, alpha_vals, n_opt)
    print(f"\n  Predicted error (uniform): {e_uni:.4e}")
    print(f"  Predicted error (optimal): {e_opt:.4e}")
    print(f"  Speedup factor: {e_uni/e_opt:.1f}x")