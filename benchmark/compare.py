"""
benchmark/compare.py
====================
Compare NN-guided integration against classical methods.

WHAT WE MEASURE:
  For each test function, we compute:
    1. True integral (mpmath at 50 digits)
    2. All methods at the SAME budget (e.g., 200 function evaluations)
  
  Then measure:
    - Absolute error: |estimate - true|
    - Efficiency: how many evaluations to reach a given accuracy?

METHODS COMPARED:
  A. NN-Optimal    — our method (NN predicts C_i, alpha_i → Lagrange allocation)
  B. NN-Uniform    — ablation: same probe cost, but uniform allocation
  C. scipy.quad    — classical adaptive quadrature (gold standard comparison)
  D. GL-single     — single Gauss-Legendre with all N points, no subdivision
  E. Simpson       — composite Simpson with N points uniformly spread

TEST FUNCTION FAMILIES:
  1. Smooth: sin(x), polynomial
  2. Oscillatory: sin(20x), sin(50x)
  3. Near-singular: Lorentzian peaks of varying widths
  4. Composite: peak + smooth mixed
  5. Step function: near-discontinuity
"""

import numpy as np
import mpmath
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from scipy import integrate as sci_integrate
from quadrature.rules import gauss_legendre, simpson, clenshaw_curtis
from integrator import NNIntegrator, UniformIntegrator
from model.network import RegionDifficultyNet
from model.train import load_model


# ── Test functions ──────────────────────────────────────────────────────────

TEST_FUNCTIONS = [
    {
        "name": "sin(x)",
        "category": "smooth",
        "f_np":  lambda x: np.sin(x),
        "f_mp":  lambda x: mpmath.sin(x),
        "a": 0.0, "b": 3.14159265358979,
    },
    {
        "name": "x^3 - 2x + 1",
        "category": "smooth",
        "f_np":  lambda x: x**3 - 2*x + 1,
        "f_mp":  lambda x: x**3 - 2*x + 1,
        "a": 0.0, "b": 2.0,
    },
    {
        "name": "sin(15x)",
        "category": "oscillatory",
        "f_np":  lambda x: np.sin(15 * x),
        "f_mp":  lambda x: mpmath.sin(15 * x),
        "a": 0.0, "b": 1.0,
    },
    {
        "name": "sin(40x)",
        "category": "oscillatory",
        "f_np":  lambda x: np.sin(40 * x),
        "f_mp":  lambda x: mpmath.sin(40 * x),
        "a": 0.0, "b": 1.0,
    },
    {
        "name": "Peak at 0.3 (width=0.05)",
        "category": "near_singular",
        "f_np":  lambda x: 1.0 / ((x - 0.3)**2 + 0.05**2),
        "f_mp":  lambda x: 1.0 / ((x - mpmath.mpf('0.3'))**2 + mpmath.mpf('0.0025')),
        "a": 0.0, "b": 1.0,
    },
    {
        "name": "Peak at 0.7 (width=0.02)",
        "category": "near_singular",
        "f_np":  lambda x: 1.0 / ((x - 0.7)**2 + 0.02**2),
        "f_mp":  lambda x: 1.0 / ((x - mpmath.mpf('0.7'))**2 + mpmath.mpf('0.0004')),
        "a": 0.0, "b": 1.0,
    },
    {
        "name": "Step at 0.4 (sharpness=40)",
        "category": "step",
        "f_np":  lambda x: 1.0 / (1.0 + np.exp(-40 * (x - 0.4))),
        "f_mp":  lambda x: 1.0 / (1.0 + mpmath.exp(-40 * (x - mpmath.mpf('0.4')))),
        "a": 0.0, "b": 1.0,
    },
    {
        "name": "Peak + sin(5x)",
        "category": "composite",
        "f_np":  lambda x: 1.0/((x-0.5)**2+0.03**2) + np.sin(5*x),
        "f_mp":  lambda x: 1.0/((x-mpmath.mpf('0.5'))**2+mpmath.mpf('0.0009')) + mpmath.sin(5*x),
        "a": 0.0, "b": 1.0,
    },
]


def compute_true_integral(fn, dps=50):
    """Compute ground truth integral using mpmath."""
    with mpmath.workdps(dps):
        val = mpmath.quad(fn['f_mp'], [fn['a'], fn['b']])
    return float(val)


def run_scipy_quad(fn, tol=1.49e-8):
    """Run scipy.integrate.quad and count evaluations."""
    eval_count = [0]
    def f_counted(x):
        eval_count[0] += 1
        return fn['f_np'](np.array([x]))[0]

    result, _ = sci_integrate.quad(
        f_counted, fn['a'], fn['b'], limit=500,
        epsabs=tol, epsrel=tol
    )
    return result, eval_count[0]


def run_gl_single(fn, budget):
    """Single Gauss-Legendre rule using the full budget."""
    est, nev = gauss_legendre(fn['f_np'], fn['a'], fn['b'], budget)
    return est, nev


def run_simpson_uniform(fn, budget):
    """Composite Simpson spread uniformly across the domain."""
    n = budget - 1  # use all budget points
    est, nev = simpson(fn['f_np'], fn['a'], fn['b'], n)
    return est, nev


def benchmark_all(model, budget=200, tol=1e-6, verbose=True):
    """
    Run all test functions through all methods.

    Returns
    -------
    results : list of dicts, one per test function
    """
    nn_int   = NNIntegrator(model, rule='gl')
    uni_int  = UniformIntegrator(rule='gl')

    results = []

    for fn in TEST_FUNCTIONS:
        if verbose:
            print(f"\n  [{fn['category'].upper()}] {fn['name']}")
            print(f"  {'-' * 50}")

        true_val = compute_true_integral(fn)

        row = {
            "name":     fn['name'],
            "category": fn['category'],
            "true_val": true_val,
        }

        # ── A. NN-Optimal ─────────────────────────────────────────────────
        est_nn, nev_nn, bd = nn_int.integrate(fn['f_np'], fn['a'], fn['b'], budget)
        err_nn = abs(est_nn - true_val)
        row['nn_opt'] = {'est': est_nn, 'neval': nev_nn, 'error': err_nn,
                         'alloc': bd['n_alloc']}
        if verbose:
            print(f"  A. NN-Optimal  : error={err_nn:.3e}  evals={nev_nn}"
                  f"  alloc={list(bd['n_alloc'])}")

        # ── B. NN-Uniform ─────────────────────────────────────────────────
        est_uni, nev_uni, bd2 = uni_int.integrate(fn['f_np'], fn['a'], fn['b'], budget)
        err_uni = abs(est_uni - true_val)
        row['nn_uni'] = {'est': est_uni, 'neval': nev_uni, 'error': err_uni}
        if verbose:
            print(f"  B. NN-Uniform  : error={err_uni:.3e}  evals={nev_uni}"
                  f"  alloc={list(bd2['n_alloc'])}")

        # ── C. scipy.quad ─────────────────────────────────────────────────
        est_sp, nev_sp = run_scipy_quad(fn, tol=tol)
        err_sp = abs(est_sp - true_val)
        row['scipy'] = {'est': est_sp, 'neval': nev_sp, 'error': err_sp}
        if verbose:
            print(f"  C. scipy.quad  : error={err_sp:.3e}  evals={nev_sp}")

        # ── D. GL single ──────────────────────────────────────────────────
        est_gl, nev_gl = run_gl_single(fn, budget)
        err_gl = abs(est_gl - true_val)
        row['gl_single'] = {'est': est_gl, 'neval': nev_gl, 'error': err_gl}
        if verbose:
            print(f"  D. GL-single   : error={err_gl:.3e}  evals={nev_gl}")

        # ── E. Simpson uniform ────────────────────────────────────────────
        est_simp, nev_simp = run_simpson_uniform(fn, budget)
        err_simp = abs(est_simp - true_val)
        row['simpson'] = {'est': est_simp, 'neval': nev_simp, 'error': err_simp}
        if verbose:
            print(f"  E. Simpson     : error={err_simp:.3e}  evals={nev_simp}")

        results.append(row)

    return results


def print_summary_table(results):
    """Print a clean summary comparison table."""
    print("\n")
    print("=" * 90)
    print("BENCHMARK SUMMARY  (lower error = better, same budget for all except scipy)")
    print("=" * 90)
    header = f"{'Function':<30} {'NN-Optimal':>12} {'NN-Uniform':>12} {'scipy.quad':>12} {'GL-single':>12} {'Simpson':>12}"
    print(header)
    print("-" * 90)

    for r in results:
        name = r['name'][:29]
        def fmt(d):
            e = d['error']
            if e == 0: return f"{'0.0':>12}"
            return f"{e:.2e}".rjust(12)
        row = (f"{name:<30}"
               f"{fmt(r['nn_opt'])}"
               f"{fmt(r['nn_uni'])}"
               f"{fmt(r['scipy'])}"
               f"{fmt(r['gl_single'])}"
               f"{fmt(r['simpson'])}")
        print(row)

    print("=" * 90)
    print("(NN-Optimal and NN-Uniform use budget=200 evals; scipy uses adaptive stopping)")


# ── Quick self-test ────────────────────────────────────────────────────────
if __name__ == "__main__":
    model_path = "model/best_model.pt"

    if not os.path.exists(model_path):
        print(f"[!] No model at {model_path}. Using untrained model.")
        model = RegionDifficultyNet()
    else:
        model = load_model(model_path)
        print(f"Loaded trained model from {model_path}")

    results = benchmark_all(model, budget=200, verbose=True)
    print_summary_table(results)