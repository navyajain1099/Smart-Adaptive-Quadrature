"""
data/dataset.py
===============
Build the training dataset for the neural network.

WHAT IS A "TRAINING EXAMPLE"?
  Input  (features X): things we can measure cheaply from a coarse probe
                        of the function — function values, slopes, curvatures
  Output (labels  Y):  the true C_i and alpha_i for each region

THE COARSE PROBE:
  Before spending any real computation, we sample f at n_probe equally
  spaced points on each region. From these cheap samples we extract:
    - Mean, std, min, max of |f(x)|
    - Mean, std of |f'(x)|   (finite-difference slope)
    - Mean, std of |f''(x)|  (finite-difference curvature)
    - Estimated local "roughness" (max - min)
    - Ratio of max to mean (peak detection)
    - Estimated frequency (zero-crossings per unit length)
    
  These 12 features per region characterize how "hard" the region looks
  from the outside, without knowing C_i or alpha_i directly.

THE LABELS:
  We use log(C_i) and log(alpha_i) as labels (log scale because C spans
  many orders of magnitude — from 1e-15 to 1e+10).
"""

import numpy as np
import mpmath
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from quadrature.error_model import partition_and_estimate
from data.generators import random_function


# ── Feature extraction from a coarse probe ─────────────────────────────────

N_PROBE = 16      # coarse probe points per region
N_REGIONS = 8     # number of sub-regions we divide [a,b] into
N_FEATURES = 12   # features per region (see extract_features)


def extract_features(f_np, a, b, n_probe=N_PROBE):
    """
    Probe function f on interval [a, b] with n_probe equally spaced points
    and extract a fixed-length feature vector.

    Parameters
    ----------
    f_np    : callable — numpy function
    a, b    : float   — interval endpoints
    n_probe : int     — number of probe points

    Returns
    -------
    features : numpy array of shape (N_FEATURES,)
    """
    x = np.linspace(a, b, n_probe)
    y = f_np(x)

    # Guard against NaN/Inf
    if not np.all(np.isfinite(y)):
        return np.zeros(N_FEATURES)

    abs_y = np.abs(y)

    # ── Basic statistics of |f(x)| ─────────────────────────────────────────
    f1 = np.mean(abs_y)                      # mean magnitude
    f2 = np.std(abs_y)                       # std of magnitude
    f3 = np.max(abs_y)                       # max (peak detection)
    f4 = np.min(abs_y)                       # min
    f5 = f3 - f4                             # roughness (range)
    f6 = (f3 / (f1 + 1e-10))                # peak-to-mean ratio

    # ── Finite-difference derivatives ──────────────────────────────────────
    # First derivative approximation
    dy = np.diff(y)
    dx = (b - a) / (n_probe - 1)
    fp = dy / dx          # ≈ f'(x) at midpoints

    abs_fp = np.abs(fp)
    f7 = np.mean(abs_fp)                     # mean |f'|
    f8 = np.std(abs_fp)                      # std  |f'|

    # Second derivative approximation
    dy2 = np.diff(dy) / dx
    abs_fpp = np.abs(dy2)
    f9  = np.mean(abs_fpp)                   # mean |f''|
    f10 = np.std(abs_fpp)                    # std  |f''|

    # ── Oscillation / frequency estimate ───────────────────────────────────
    sign_changes = np.sum(np.diff(np.sign(y)) != 0)
    f11 = sign_changes / (b - a)             # zero-crossings per unit length

    # ── Asymmetry (is function much larger on one side?) ───────────────────
    mid = n_probe // 2
    f12 = np.mean(abs_y[:mid]) / (np.mean(abs_y[mid:]) + 1e-10)

    features = np.array([f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12],
                        dtype=np.float32)
    # Log-transform large features to reduce dynamic range
    return np.log1p(np.abs(features)) * np.sign(features)


def build_feature_matrix(f_np, a, b, n_regions=N_REGIONS, n_probe=N_PROBE):
    """
    For the full domain [a, b] divided into n_regions sub-intervals,
    extract features for every region.

    Returns
    -------
    X : numpy array of shape (n_regions, N_FEATURES)
    regions : list of (a_i, b_i) tuples
    """
    breakpoints = np.linspace(a, b, n_regions + 1)
    regions = [(breakpoints[i], breakpoints[i+1]) for i in range(n_regions)]

    X = np.stack([
        extract_features(f_np, ai, bi, n_probe)
        for ai, bi in regions
    ])
    return X, regions


# ── Dataset generation ──────────────────────────────────────────────────────

def generate_one_sample(rng, a=0.0, b=1.0, n_regions=N_REGIONS,
                        n_probe=N_PROBE, n_lo=4, n_hi=32):
    """
    Generate one training example:
      - Sample a random function
      - Extract region features (input to NN)
      - Compute true C_i, alpha_i (output/labels for NN)

    Returns
    -------
    X      : array (n_regions, N_FEATURES) — feature matrix
    logC   : array (n_regions,)            — log(C_i) labels
    logA   : array (n_regions,)            — log(alpha_i) labels
    info   : dict                          — function metadata
    """
    max_tries = 10
    for _ in range(max_tries):
        try:
            f_np, f_mp, info = random_function(rng, a, b)

            # Feature extraction (cheap probe)
            X, regions = build_feature_matrix(f_np, a, b, n_regions, n_probe)

            # Ground-truth C_i, alpha_i (expensive — requires mpmath)
            _, C_vals, alpha_vals = partition_and_estimate(
                f_np, f_mp, a, b,
                n_regions=n_regions, n_lo=n_lo, n_hi=n_hi
            )

            # Sanity check
            if not np.all(np.isfinite(X)):
                continue
            if not (np.all(C_vals > 0) and np.all(alpha_vals > 0)):
                continue

            logC = np.log(C_vals).astype(np.float32)
            logA = np.log(alpha_vals).astype(np.float32)

            # Clip extreme values
            logC = np.clip(logC, -35, 35)
            logA = np.clip(logA, -2, 5)

            return X.astype(np.float32), logC, logA, info

        except Exception:
            continue

    return None   # failed after max_tries


def build_dataset(n_samples=2000, a=0.0, b=1.0,
                  n_regions=N_REGIONS, n_probe=N_PROBE,
                  seed=0, verbose=True):
    """
    Generate the full training dataset.

    Parameters
    ----------
    n_samples : int  — number of training examples
    a, b      : float — integration domain
    seed      : int  — random seed for reproducibility
    verbose   : bool — print progress

    Returns
    -------
    X_all    : array (n_samples, n_regions, N_FEATURES) — features
    logC_all : array (n_samples, n_regions)             — log C labels
    logA_all : array (n_samples, n_regions)             — log alpha labels
    """
    rng = np.random.default_rng(seed)

    X_list, logC_list, logA_list = [], [], []
    success = 0

    for i in range(n_samples * 2):   # generate extra in case some fail
        if success >= n_samples:
            break

        result = generate_one_sample(rng, a, b, n_regions, n_probe)
        if result is None:
            continue

        X, logC, logA, info = result
        X_list.append(X)
        logC_list.append(logC)
        logA_list.append(logA)
        success += 1

        if verbose and (success % 100 == 0):
            print(f"  Generated {success}/{n_samples} samples...")

    X_all    = np.stack(X_list)      # (n_samples, n_regions, N_FEATURES)
    logC_all = np.stack(logC_list)   # (n_samples, n_regions)
    logA_all = np.stack(logA_list)   # (n_samples, n_regions)

    if verbose:
        print(f"\n  Dataset complete: {success} samples")
        print(f"  X shape:    {X_all.shape}")
        print(f"  logC shape: {logC_all.shape}")
        print(f"  logC range: [{logC_all.min():.1f}, {logC_all.max():.1f}]")
        print(f"  logA range: [{logA_all.min():.1f}, {logA_all.max():.1f}]")

    return X_all, logC_all, logA_all


def save_dataset(path, X, logC, logA):
    """Save dataset to a .npz file."""
    np.savez(path, X=X, logC=logC, logA=logA)
    print(f"  Saved to {path}")


def load_dataset(path):
    """Load dataset from a .npz file."""
    data = np.load(path)
    return data['X'], data['logC'], data['logA']


# ── Quick self-test ────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("Generating a mini dataset (50 samples) for testing...")
    print("=" * 60)

    X, logC, logA = build_dataset(n_samples=50, verbose=True)

    print(f"\nSample 0 features (region 0): {X[0, 0, :]}")
    print(f"Sample 0 logC:  {logC[0, :]}")
    print(f"Sample 0 logA:  {logA[0, :]}")
    print(f"\nC values (exp of logC): {np.exp(logC[0, :]).round(3)}")
    print(f"alpha values:           {np.exp(logA[0, :]).round(3)}")