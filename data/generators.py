"""
data/generators.py
==================
A library of parameterized function families for generating
training data.

WHY SYNTHETIC DATA?
  We can't train on real-world integrands directly because we don't
  know their "true" C_i and alpha_i. But we CAN generate arbitrary
  functions, compute ground-truth integrals at 50-digit precision with
  mpmath, and MEASURE the true C_i, alpha_i by running the quadrature
  rules at multiple point counts.

FUNCTION FAMILIES:
  1. Smooth polynomial      — easy, fast convergence
  2. Smooth trigonometric   — easy, fast convergence
  3. High-frequency oscillatory — medium, slower convergence
  4. Near-singularity (peak)    — hard, slow convergence
  5. Step/kink               — hard (C^0 only), very slow convergence
  6. Composite               — mixed: one easy part + one hard part

Each family returns BOTH a numpy version (for fast quadrature) 
and a mpmath version (for ground-truth computation).
"""

import numpy as np
import mpmath


def polynomial(coeffs):
    """
    f(x) = sum_i coeffs[i] * x^i  on [0, 1]

    Smooth, algebraic. GL is exact for polynomials up to degree 2n-1.

    Parameters
    ----------
    coeffs : list of float — polynomial coefficients [a0, a1, a2, ...]

    Returns
    -------
    f_np   : numpy function
    f_mp   : mpmath function
    info   : dict with metadata
    """
    c = np.array(coeffs, dtype=float)
    deg = len(c) - 1

    def f_np(x):
        return np.polyval(c[::-1], x)   # numpy polyval uses descending order

    def f_mp(x):
        return sum(float(c[i]) * x**i for i in range(len(c)))

    return f_np, f_mp, {"type": "polynomial", "degree": deg, "difficulty": "easy"}


def trigonometric(freq, phase=0.0):
    """
    f(x) = sin(freq * x + phase)  on [0, 1]

    Higher freq → more oscillations → harder to integrate.

    Parameters
    ----------
    freq  : float — angular frequency
    phase : float — phase offset
    """
    def f_np(x):
        return np.sin(freq * x + phase)

    def f_mp(x):
        return mpmath.sin(freq * x + phase)

    difficulty = "easy" if freq <= 5 else ("medium" if freq <= 20 else "hard")
    return f_np, f_mp, {"type": "trig", "freq": freq, "difficulty": difficulty}


def near_singular_peak(center, width, height=1.0):
    """
    f(x) = height / ((x - center)^2 + width^2)

    A Lorentzian peak. As width → 0, this approaches a true singularity.
    The smaller the width, the harder the integral.

    Parameters
    ----------
    center : float — x location of the peak
    width  : float — half-width (small = sharper = harder)
    height : float — peak amplitude
    """
    def f_np(x):
        return height / ((x - center)**2 + width**2)

    def f_mp(x):
        cen = mpmath.mpf(str(center))
        wid = mpmath.mpf(str(width))
        hgt = mpmath.mpf(str(height))
        return hgt / ((x - cen)**2 + wid**2)

    difficulty = "easy" if width >= 0.2 else ("medium" if width >= 0.05 else "hard")
    return f_np, f_mp, {"type": "peak", "center": center, "width": width, "difficulty": difficulty}


def step_function(location, sharpness=50.0):
    """
    f(x) = sigmoid((x - location) * sharpness)
    
    A smoothed Heaviside step. Higher sharpness → nearer to true discontinuity.
    Integration rules struggle near discontinuities because derivatives blow up.
    
    Parameters
    ----------
    location  : float — x position of the step
    sharpness : float — how steep (50 = nearly discontinuous on [0,1])
    """
    def f_np(x):
        return 1.0 / (1.0 + np.exp(-sharpness * (x - location)))

    def f_mp(x):
        loc = mpmath.mpf(str(location))
        shp = mpmath.mpf(str(sharpness))
        return 1 / (1 + mpmath.exp(-shp * (x - loc)))

    difficulty = "easy" if sharpness <= 5 else ("medium" if sharpness <= 20 else "hard")
    return f_np, f_mp, {"type": "step", "location": location, "sharpness": sharpness, "difficulty": difficulty}


def composite_peak_smooth(peak_center, peak_width, smooth_freq):
    """
    f(x) = peak(x) + sin(smooth_freq * x)
    
    Mix of hard (near-singular peak) and easy (smooth trig).
    This is important for training because it tests whether the
    NN can identify WHICH region is hard and which is easy.
    
    Parameters
    ----------
    peak_center : float — center of the hard peak
    peak_width  : float — width of the hard peak
    smooth_freq : float — frequency of the easy part
    """
    peak_np, peak_mp, _ = near_singular_peak(peak_center, peak_width)
    trig_np, trig_mp, _ = trigonometric(smooth_freq)

    def f_np(x):
        return peak_np(x) + trig_np(x)

    def f_mp(x):
        return peak_mp(x) + trig_mp(x)

    return f_np, f_mp, {
        "type": "composite",
        "peak_center": peak_center,
        "peak_width": peak_width,
        "smooth_freq": smooth_freq,
        "difficulty": "mixed"
    }


def exponential_decay(rate, a=0.0, b=1.0):
    """
    f(x) = exp(-rate * x) — smooth but fast variation for large rate.
    """
    def f_np(x):
        return np.exp(-rate * x)

    def f_mp(x):
        return mpmath.exp(-mpmath.mpf(str(rate)) * x)

    return f_np, f_mp, {"type": "exp_decay", "rate": rate, "difficulty": "easy"}


# ── Random function sampler ─────────────────────────────────────────────────
def random_function(rng=None, a=0.0, b=1.0):
    """
    Sample a random function from the families above.
    Used to generate a diverse training dataset.
    
    Parameters
    ----------
    rng : numpy.random.Generator (or None for a new one)
    a, b : float — integration domain
    
    Returns
    -------
    f_np  : numpy function
    f_mp  : mpmath function
    info  : dict with metadata (type, difficulty, etc.)
    """
    if rng is None:
        rng = np.random.default_rng()

    choice = rng.integers(0, 6)

    if choice == 0:
        # Smooth polynomial, degree 2–6
        deg = rng.integers(2, 7)
        coeffs = rng.uniform(-2, 2, deg + 1)
        return polynomial(coeffs)

    elif choice == 1:
        # Trig, freq 1–30
        freq = rng.uniform(1, 30)
        phase = rng.uniform(0, 2 * np.pi)
        return trigonometric(freq, phase)

    elif choice == 2:
        # Near-singular peak, width 0.02–0.3
        center = rng.uniform(a + 0.1, b - 0.1)
        width = rng.uniform(0.02, 0.3)
        height = rng.uniform(0.5, 3.0)
        return near_singular_peak(center, width, height)

    elif choice == 3:
        # Step function, sharpness 5–60
        location = rng.uniform(a + 0.1, b - 0.1)
        sharpness = rng.uniform(5, 60)
        return step_function(location, sharpness)

    elif choice == 4:
        # Composite: peak + smooth trig
        center = rng.uniform(a + 0.1, b - 0.1)
        width = rng.uniform(0.02, 0.2)
        freq = rng.uniform(1, 10)
        return composite_peak_smooth(center, width, freq)

    else:
        # Exponential decay
        rate = rng.uniform(0.5, 10.0)
        return exponential_decay(rate, a, b)


# ── Quick self-test ────────────────────────────────────────────────────────
if __name__ == "__main__":
    import mpmath

    print("=" * 60)
    print("Sampling 5 random functions and verifying mpmath integrals")
    print("=" * 60)

    rng = np.random.default_rng(seed=42)
    for i in range(5):
        f_np, f_mp, info = random_function(rng)
        # Ground-truth integral on [0,1]
        with mpmath.workdps(30):
            true_val = float(mpmath.quad(f_mp, [0, 1]))
        # Quick check with GL
        from quadrature.rules import gauss_legendre
        est, _ = gauss_legendre(f_np, 0.0, 1.0, 30)
        print(f"\n  Function {i+1}: {info}")
        print(f"    mpmath integral = {true_val:.8f}")
        print(f"    GL n=30 estimate = {est:.8f}")
        print(f"    error = {abs(est - true_val):.2e}")