"""
quadrature/error_model.py
=========================
Empirically estimate the error model parameters C_i and alpha_i.

THE CORE MATH (Important — read this!):
  We assume the quadrature error on region i behaves as a power law:
  
       E_i(n) = C_i * n^(-alpha_i)
  
  where:
    n       = number of quadrature points in region i
    C_i     = "difficulty constant" — large if f is hard there
    alpha_i = "convergence rate"   — large means error drops fast with more points
  
  For Gauss-Legendre on a C^inf function:   alpha ≈ 2*p  (p = polynomial order)
  For Simpson on a smooth function:          alpha ≈ 4
  Near a singularity:                        alpha can be as small as 0.5–1
  
HOW WE ESTIMATE C_i AND alpha_i:
  1. Compute the integral at a small n (n_lo) and a large n (n_hi)
  2. Use a "high-accuracy reference" (mpmath at 50 digits) for true value
  3. E_lo = C * n_lo^(-alpha),  E_hi = C * n_hi^(-alpha)
  4. Divide: E_lo/E_hi = (n_hi/n_lo)^alpha  →  solve for alpha
  5. Plug back in to get C
"""

import numpy as np
import mpmath
from .rules import gauss_legendre


def ground_truth_integral(f_mpmath, a, b, dps=50):
    """
    Compute the ground-truth integral of f from a to b using 
    mpmath's arbitrary-precision quad at 50 decimal places.
    
    This is our "oracle" — the perfect reference value we use to
    measure errors of other methods.
    
    Parameters
    ----------
    f_mpmath : callable — function that accepts mpmath.mpf (high-precision float)
    a, b     : float   — interval endpoints
    dps      : int     — decimal places of precision (default 50)
    
    Returns
    -------
    true_val : float   — integral as a regular Python float
    """
    with mpmath.workdps(dps):
        result = mpmath.quad(f_mpmath, [mpmath.mpf(a), mpmath.mpf(b)])
    return float(result)


def estimate_error_params(f_numpy, f_mpmath, a, b,
                          n_lo=4, n_hi=32, rule=gauss_legendre):
    """
    Estimate C_i and alpha_i for region [a, b].
    
    Algorithm:
      1. Get true integral via mpmath
      2. Run rule at n_lo and n_hi points
      3. Fit E = C * n^(-alpha) to the two error measurements
    
    Parameters
    ----------
    f_numpy  : callable — numpy version of f (vectorized)
    f_mpmath : callable — mpmath version of f (high precision)
    a, b     : float   — region endpoints
    n_lo     : int     — small point count for low-accuracy estimate
    n_hi     : int     — large point count for high-accuracy estimate
    rule     : callable — which quadrature rule to use (default GL)
    
    Returns
    -------
    C     : float — difficulty constant (>0)
    alpha : float — convergence rate (>0, larger = faster convergence)
    """
    # Step 1: True integral
    true_val = ground_truth_integral(f_mpmath, a, b)
    
    # Step 2: Low- and high-accuracy estimates
    est_lo, _ = rule(f_numpy, a, b, n_lo)
    est_hi, _ = rule(f_numpy, a, b, n_hi)
    
    e_lo = abs(est_lo - true_val)
    e_hi = abs(est_hi - true_val)
    
    # Step 3: Fit power law  E = C * n^(-alpha)
    # From E_lo/E_hi = (n_hi/n_lo)^alpha:
    #   alpha = log(E_lo/E_hi) / log(n_hi/n_lo)
    
    # Guard against zero or near-zero errors (function is trivially exact)
    eps = 1e-15
    e_lo = max(e_lo, eps)
    e_hi = max(e_hi, eps)
    
    if e_lo <= e_hi:
        # error not decreasing — happens for constant functions or
        # when n_lo already converged; return conservative values
        alpha = 1.0
        C = e_lo
    else:
        log_ratio = np.log(e_lo / e_hi)
        log_n_ratio = np.log(n_hi / n_lo)
        alpha = log_ratio / log_n_ratio
        # C from E_lo = C * n_lo^(-alpha)
        C = e_lo * (n_lo ** alpha)
    
    # Clamp to physically reasonable ranges
    alpha = np.clip(alpha, 0.5, 20.0)
    C = max(C, 1e-30)
    
    return C, alpha


def partition_and_estimate(f_numpy, f_mpmath, a, b, n_regions=8,
                           n_lo=4, n_hi=32):
    """
    Divide [a,b] into n_regions equal subintervals and estimate
    C_i, alpha_i for each.
    
    This is used to build training data: we get a vector of (C_i, alpha_i)
    pairs that tells us where the function is hard and where it's easy.
    
    Returns
    -------
    regions  : list of (a_i, b_i) tuples
    C_vals   : numpy array of shape (n_regions,)
    alpha_vals : numpy array of shape (n_regions,)
    """
    breakpoints = np.linspace(a, b, n_regions + 1)
    regions = [(breakpoints[i], breakpoints[i+1]) for i in range(n_regions)]
    
    C_vals = np.zeros(n_regions)
    alpha_vals = np.zeros(n_regions)
    
    for i, (ai, bi) in enumerate(regions):
        C_vals[i], alpha_vals[i] = estimate_error_params(
            f_numpy, f_mpmath, ai, bi, n_lo=n_lo, n_hi=n_hi
        )
    
    return regions, C_vals, alpha_vals


# ── Quick self-test ────────────────────────────────────────────────────────
if __name__ == "__main__":
    import mpmath

    print("=" * 65)
    print("DEMO: Estimate C_i, alpha_i for different function types")
    print("=" * 65)

    test_cases = [
        # (name, numpy_fn, mpmath_fn, a, b, expected_alpha_comment)
        ("sin(x) smooth",
         np.sin,
         lambda x: mpmath.sin(x),
         0.0, 3.14159,
         "Expected alpha ≈ 8–14 (GL on smooth)"),

        ("1/(x-0.5)^2+0.1 near-singularity",
         lambda x: 1.0 / ((x - 0.5)**2 + 0.1),
         lambda x: 1.0 / ((x - mpmath.mpf('0.5'))**2 + mpmath.mpf('0.1')),
         0.0, 1.0,
         "Expected alpha ≈ 2–6 (slower, singular-like)"),

        ("x^2 polynomial",
         lambda x: x**2,
         lambda x: x**2,
         0.0, 1.0,
         "Expected alpha large (GL is exact for polynomials)"),
    ]

    for name, fn, fn_mp, a, b, comment in test_cases:
        C, alpha = estimate_error_params(fn, fn_mp, a, b)
        print(f"\n  {name}")
        print(f"    C = {C:.3e},  alpha = {alpha:.3f}")
        print(f"    {comment}")