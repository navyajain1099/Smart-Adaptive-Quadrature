"""
quadrature/rules.py
===================
Three numerical integration rules.

HOW QUADRATURE WORKS (Plain English):
  To integrate f(x) from a to b, we pick n sample points x_1,...,x_n
  inside [a,b] and compute a weighted sum:
       integral ≈  sum(w_i * f(x_i))   (weights already account for interval size)
  Different rules choose different points and weights.

THE THREE RULES:
  1. Gauss-Legendre  — best for smooth functions, points clustered near ends
  2. Simpson         — easy, equally spaced points, good all-rounder  
  3. Clenshaw-Curtis — cosine-spaced points, great for smooth & oscillatory
"""

import numpy as np


def gauss_legendre(f, a, b, n):
    """
    Gauss-Legendre quadrature with n points on [a, b].

    GL chooses n special "optimal" points derived from Legendre polynomials.
    For a smooth function, n=5 GL points can beat n=100 Simpson points.

    Returns: (estimate, n_evaluations)
    """
    nodes, weights = np.polynomial.legendre.leggauss(n)
    # Map nodes from [-1,1] to [a,b]
    x = 0.5 * (b - a) * nodes + 0.5 * (a + b)
    estimate = 0.5 * (b - a) * np.dot(weights, f(x))
    return estimate, n


def simpson(f, a, b, n):
    """
    Composite Simpson's rule with n subintervals on [a, b].
    (n is made even automatically if needed.)

    Simpson fits a parabola over each pair of subintervals.
    Error ∝ h^4 where h = (b-a)/n.

    Returns: (estimate, n_evaluations)
    """
    if n % 2 != 0:
        n += 1

    x = np.linspace(a, b, n + 1)
    y = f(x)
    h = (b - a) / n

    # Weights: 1, 4, 2, 4, 2, ..., 4, 1
    weights = np.ones(n + 1)
    weights[1:-1:2] = 4   # odd positions
    weights[2:-2:2] = 2   # even positions

    estimate = (h / 3.0) * np.dot(weights, y)
    return estimate, n + 1


def clenshaw_curtis(f, a, b, n):
    """
    Clenshaw-Curtis quadrature with n points on [a, b].

    Uses Chebyshev-Lobatto nodes: x_k = cos(k*pi/(n-1)) for k=0,...,n-1
    These cluster near the endpoints, avoiding the oscillation problems
    of equally-spaced high-order methods.

    Weights computed via Waldvogel (2006) formula.

    Returns: (estimate, n_evaluations)
    """
    if n < 2:
        n = 2

    N = n - 1
    # Chebyshev-Lobatto nodes on [-1,1]
    theta = np.pi * np.arange(N + 1) / N
    t = np.cos(theta)

    # Compute CC weights (Waldvogel 2006)
    w = np.ones(N + 1)
    for k in range(N + 1):
        s = sum(
            (1.0 if 2 * j == N else 2.0)
            * np.cos(2 * np.pi * j * k / N)
            / (4 * j ** 2 - 1)
            for j in range(1, N // 2 + 1)
        )
        w[k] = (1.0 - s) / N
    w[0] /= 2.0
    w[N] /= 2.0
    # Note: these weights sum to 1 (integral of 1 on [-1,1] scaled to 0.5)
    # so the [a,b] scaling factor is (b-a), not (b-a)/2

    # Map nodes to [a, b]
    x = 0.5 * (b - a) * t + 0.5 * (a + b)
    estimate = (b - a) * np.dot(w, f(x))
    return estimate, n


# ── Quick self-test ────────────────────────────────────────────────────────
if __name__ == "__main__":
    import math

    print("=" * 60)
    print("TEST: integrate sin(x) from 0 to pi  →  exact = 2.0")
    print("=" * 60)
    f = np.sin
    a, b, exact = 0.0, math.pi, 2.0

    for name, rule in [("Gauss-Legendre", gauss_legendre),
                       ("Simpson      ", simpson),
                       ("Clenshaw-C   ", clenshaw_curtis)]:
        est, neval = rule(f, a, b, 10)
        print(f"  {name}: estimate={est:.10f}  error={abs(est-exact):.2e}  evals={neval}")

    print()
    print("TEST: integrate x^2 from 0 to 1  →  exact = 0.33333...")
    print("=" * 60)
    g = lambda x: x ** 2
    for name, rule in [("Gauss-Legendre", gauss_legendre),
                       ("Simpson      ", simpson),
                       ("Clenshaw-C   ", clenshaw_curtis)]:
        est, neval = rule(g, 0.0, 1.0, 6)
        print(f"  {name}: estimate={est:.10f}  error={abs(est-1/3):.2e}  evals={neval}")