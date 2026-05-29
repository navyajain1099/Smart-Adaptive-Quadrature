"""
integrator.py
=============
The top-level NN-guided adaptive integrator.

FULL PIPELINE (Plain English):
  Given a function f and interval [a,b] with budget N:

  Step 1 — COARSE PROBE
    Sample f at a cheap 16-point grid across each of 8 sub-regions.
    Total cost: 8 × 16 = 128 evaluations. This is our "look before leaping."

  Step 2 — FEATURE EXTRACTION
    Compute 12 statistical features per region from the probe
    (means, stds, derivatives, oscillation frequency, etc.)

  Step 3 — NN PREDICTION
    Feed the 12 features into the trained MLP.
    Output: predicted log(C_i) and log(alpha_i) for each region.
    → We now know WHERE the function is hard and HOW FAST error drops.

  Step 4 — OPTIMAL ALLOCATION
    Solve the Lagrange multiplier problem to find the optimal integer
    point counts n_1*, ..., n_k* such that sum(n_i) = N_remaining
    and the predicted total error is minimized.

  Step 5 — FINAL INTEGRATION
    Run the chosen quadrature rule on each region with its allocated
    point count. Sum the sub-integrals.

COMPARISON METHODS (for benchmarking):
  - Uniform NN:   same pipeline but uses uniform instead of optimal allocation
  - scipy.quad:   classical adaptive quadrature (reactive, not predictive)
  - Gauss n=N:    single-region GL with all N points
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from quadrature.rules import gauss_legendre, simpson, clenshaw_curtis
from quadrature.allocator import optimal_allocation, uniform_allocation
from data.dataset import build_feature_matrix, N_REGIONS, N_PROBE
from model.network import RegionDifficultyNet
from model.train import load_model


class NNIntegrator:
    """
    Neural-network-guided numerical integrator.

    Usage
    -----
    integrator = NNIntegrator(model)
    result, n_evals = integrator.integrate(f, a=0.0, b=1.0, budget=200)
    """

    def __init__(self, model, n_regions=N_REGIONS, n_probe=N_PROBE,
                 rule='gl'):
        """
        Parameters
        ----------
        model     : RegionDifficultyNet — trained neural network
        n_regions : int — how many sub-regions to partition [a,b] into
        n_probe   : int — coarse probe points per region (cheap step)
        rule      : str — 'gl' (Gauss-Legendre), 'simpson', or 'cc' (Clenshaw-Curtis)
        """
        self.model = model
        self.model.eval()
        self.n_regions = n_regions
        self.n_probe = n_probe

        # Choose quadrature rule
        rules = {'gl': gauss_legendre, 'simpson': simpson, 'cc': clenshaw_curtis}
        if rule not in rules:
            raise ValueError(f"rule must be one of {list(rules.keys())}")
        self.rule = rules[rule]
        self.rule_name = rule

    def integrate(self, f, a=0.0, b=1.0, budget=200):
        """
        Compute integral of f from a to b using NN-guided allocation.

        Parameters
        ----------
        f      : callable — function to integrate (vectorized numpy)
        a, b   : float   — interval endpoints
        budget : int     — total function evaluation budget

        Returns
        -------
        estimate : float — integral approximation
        n_evals  : int   — total function evaluations used
        breakdown: dict  — detailed per-region info
        """
        # ── Step 1 & 2: Coarse probe + feature extraction ─────────────────
        X, regions = build_feature_matrix(f, a, b, self.n_regions, self.n_probe)
        probe_evals = self.n_regions * self.n_probe   # cost of the probe

        # Remaining budget after the probe
        remaining = max(budget - probe_evals, self.n_regions * 2)

        # ── Step 3: NN predicts C_i, alpha_i ──────────────────────────────
        C_pred, alpha_pred = self.model.predict(X)

        # ── Step 4: Optimal point allocation ──────────────────────────────
        n_alloc = optimal_allocation(C_pred, alpha_pred, remaining, n_min=2)

        # ── Step 5: Final integration per region ──────────────────────────
        total_integral = 0.0
        total_evals = probe_evals

        region_details = []
        for i, (ai, bi) in enumerate(regions):
            ni = int(n_alloc[i])
            est, nev = self.rule(f, ai, bi, ni)
            total_integral += est
            total_evals += nev

            region_details.append({
                'interval': (ai, bi),
                'n_alloc': ni,
                'C_pred': C_pred[i],
                'alpha_pred': alpha_pred[i],
                'sub_integral': est,
            })

        breakdown = {
            'regions': region_details,
            'n_alloc': n_alloc,
            'C_pred': C_pred,
            'alpha_pred': alpha_pred,
            'probe_evals': probe_evals,
        }

        return total_integral, total_evals, breakdown


class UniformIntegrator:
    """
    Same as NNIntegrator but uses UNIFORM allocation (no NN).
    Used as an ablation baseline: "what if we had the NN's probe cost
    but just split points equally?"
    """

    def __init__(self, n_regions=N_REGIONS, n_probe=N_PROBE, rule='gl'):
        self.n_regions = n_regions
        self.n_probe = n_probe
        rules = {'gl': gauss_legendre, 'simpson': simpson, 'cc': clenshaw_curtis}
        self.rule = rules[rule]

    def integrate(self, f, a=0.0, b=1.0, budget=200):
        X, regions = build_feature_matrix(f, a, b, self.n_regions, self.n_probe)
        probe_evals = self.n_regions * self.n_probe
        remaining = max(budget - probe_evals, self.n_regions * 2)

        n_alloc = uniform_allocation(remaining, self.n_regions, n_min=2)

        total_integral = 0.0
        total_evals = probe_evals
        for i, (ai, bi) in enumerate(regions):
            est, nev = self.rule(f, ai, bi, int(n_alloc[i]))
            total_integral += est
            total_evals += nev

        return total_integral, total_evals, {'n_alloc': n_alloc}


def scipy_quad_integrate(f, a, b, tol=1e-6):
    """
    Wrapper around scipy.integrate.quad (classical adaptive quadrature).
    Returns (estimate, n_evals).
    Note: scipy tracks evaluations internally.
    """
    from scipy import integrate
    eval_count = [0]
    def f_counted(x):
        eval_count[0] += 1
        return f(np.array([x]))[0]

    result, _ = integrate.quad(f_counted, a, b, limit=200,
                                epsabs=tol, epsrel=tol)
    return result, eval_count[0]


# ── Quick demo ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import mpmath

    print("=" * 65)
    print("DEMO: Integrating a near-singular peak function")
    print("f(x) = 1/((x-0.3)^2 + 0.01)  on [0, 1]")
    print("=" * 65)

    # The function
    f_np = lambda x: 1.0 / ((x - 0.3)**2 + 0.01)

    with mpmath.workdps(40):
        true_val = float(mpmath.quad(
            lambda x: 1.0 / ((x - 0.3)**2 + 0.01),
            [0, 1]
        ))
    print(f"\n  True value (mpmath): {true_val:.10f}")

    # Check if a trained model exists
    model_path = "model/best_model.pt"
    if not os.path.exists(model_path):
        print(f"\n  [!] No trained model found at {model_path}")
        print("  Run model/train.py first to train the model.")
        print("\n  Running with an UNTRAINED model as a structure demo...")
        model = RegionDifficultyNet()
    else:
        model = load_model(model_path)
        print(f"\n  Loaded trained model from {model_path}")

    # NN-guided integration
    nn_int = NNIntegrator(model, rule='gl')
    est, neval, breakdown = nn_int.integrate(f_np, 0.0, 1.0, budget=200)

    print(f"\n  NN-guided (budget=200):")
    print(f"    Estimate   = {est:.10f}")
    print(f"    Error      = {abs(est - true_val):.4e}")
    print(f"    Evaluations= {neval}")
    print(f"    Allocation = {breakdown['n_alloc']}")
    print(f"    C_pred     = {[f'{c:.2e}' for c in breakdown['C_pred']]}")
    print(f"    alpha_pred = {[f'{a:.2f}' for a in breakdown['alpha_pred']]}")

    # scipy comparison
    est_sp, neval_sp = scipy_quad_integrate(f_np, 0.0, 1.0, tol=1e-6)
    print(f"\n  scipy.quad (tol=1e-6):")
    print(f"    Estimate   = {est_sp:.10f}")
    print(f"    Error      = {abs(est_sp - true_val):.4e}")
    print(f"    Evaluations= {neval_sp}")