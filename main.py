"""
main.py
=======
Full pipeline:
  1. Generate synthetic training dataset
  2. Train the neural network
  3. Run benchmarks
  4. Plot results

Run with:  python3 main.py
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')  # non-interactive backend for saving figures
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, os.path.dirname(__file__))

from data.dataset import build_dataset, save_dataset, load_dataset
from model.train import train
from model.network import RegionDifficultyNet
from benchmark.compare import benchmark_all, print_summary_table, TEST_FUNCTIONS
from integrator import NNIntegrator


# ── Configuration ──────────────────────────────────────────────────────────
DATASET_PATH   = "model/dataset.npz"
MODEL_PATH     = "model/best_model.pt"
N_TRAIN        = 1500       # training examples (more = better, slower)
N_EPOCHS       = 150
BUDGET         = 200        # function evaluation budget for benchmark
RESULTS_PATH   = "results"


def step1_generate_data():
    """Generate or load the training dataset."""
    print("\n" + "=" * 65)
    print("STEP 1: Generate Training Dataset")
    print("=" * 65)

    if os.path.exists(DATASET_PATH):
        print(f"  Found existing dataset at {DATASET_PATH}. Loading...")
        X, logC, logA = load_dataset(DATASET_PATH)
        print(f"  Loaded: X={X.shape}, logC={logC.shape}")
    else:
        print(f"  Generating {N_TRAIN} training samples...")
        print("  (This takes a few minutes — we're using mpmath at 50-digit precision)")
        X, logC, logA = build_dataset(n_samples=N_TRAIN, verbose=True)
        os.makedirs(os.path.dirname(DATASET_PATH), exist_ok=True)
        save_dataset(DATASET_PATH, X, logC, logA)

    return X, logC, logA


def step2_train_model(X, logC, logA):
    """Train the neural network."""
    print("\n" + "=" * 65)
    print("STEP 2: Train Neural Network")
    print("=" * 65)

    model, train_losses, val_losses = train(
        X, logC, logA,
        n_epochs=N_EPOCHS,
        batch_size=256,
        lr=1e-3,
        patience=25,
        save_path=MODEL_PATH,
        verbose=True
    )

    return model, train_losses, val_losses


def step3_benchmark(model):
    """Run benchmark comparison."""
    print("\n" + "=" * 65)
    print("STEP 3: Benchmark")
    print("=" * 65)

    results = benchmark_all(model, budget=BUDGET, verbose=True)
    print_summary_table(results)
    return results


def step4_plot(train_losses, val_losses, results):
    """Generate all result plots."""
    print("\n" + "=" * 65)
    print("STEP 4: Plotting Results")
    print("=" * 65)

    os.makedirs(RESULTS_PATH, exist_ok=True)

    # ── Plot 1: Training curves ─────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(train_losses, label='Train loss', color='steelblue', linewidth=2)
    ax.plot(val_losses,   label='Val loss',   color='coral',     linewidth=2)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('MSE Loss (log C + log α)', fontsize=12)
    ax.set_title('Neural Network Training Curves', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    fig.tight_layout()
    p1 = os.path.join(RESULTS_PATH, 'training_curves.png')
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    print(f"  Saved: {p1}")

    # ── Plot 2: Error comparison bar chart ───────────────────────────────
    methods = ['nn_opt', 'nn_uni', 'scipy', 'gl_single', 'simpson']
    labels  = ['NN-Optimal', 'NN-Uniform', 'scipy.quad', 'GL-single', 'Simpson']
    colors  = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12', '#9b59b6']

    # Group by category
    categories = ['smooth', 'oscillatory', 'near_singular', 'step', 'composite']
    cat_results = {c: [] for c in categories}
    for r in results:
        cat_results[r['category']].append(r)

    fig, axes = plt.subplots(1, len(categories), figsize=(18, 5), sharey=False)

    for ax, cat in zip(axes, categories):
        cat_data = cat_results.get(cat, [])
        if not cat_data:
            ax.set_visible(False)
            continue

        errors = {m: [] for m in methods}
        for r in cat_data:
            for m in methods:
                if m in r:
                    e = r[m]['error']
                    errors[m].append(max(e, 1e-16))

        x = np.arange(len(methods))
        means = [np.mean(errors[m]) if errors[m] else 1 for m in methods]

        bars = ax.bar(x, means, color=colors, alpha=0.85, edgecolor='black', linewidth=0.5)
        ax.set_yscale('log')
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha='right', fontsize=8)
        ax.set_title(cat.replace('_', ' ').title(), fontsize=11, fontweight='bold')
        ax.set_ylabel('Mean Absolute Error', fontsize=9)
        ax.grid(True, axis='y', alpha=0.3)

        # Highlight best method
        best_idx = int(np.argmin(means))
        bars[best_idx].set_edgecolor('gold')
        bars[best_idx].set_linewidth(2.5)

    fig.suptitle(f'Integration Error by Method (budget = {BUDGET} evals)\n'
                 f'Gold border = best method per category',
                 fontsize=13, fontweight='bold')
    fig.tight_layout()
    p2 = os.path.join(RESULTS_PATH, 'error_comparison.png')
    fig.savefig(p2, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {p2}")

    # ── Plot 3: Allocation visualization for one hard function ───────────
    from model.train import load_model
    model = load_model(MODEL_PATH)
    nn_int = NNIntegrator(model, rule='gl')

    hard_fn = TEST_FUNCTIONS[4]   # Peak at 0.3 (near-singular)
    import mpmath
    with mpmath.workdps(40):
        true_val = float(mpmath.quad(hard_fn['f_mp'], [hard_fn['a'], hard_fn['b']]))

    est, nev, breakdown = nn_int.integrate(
        hard_fn['f_np'], hard_fn['a'], hard_fn['b'], budget=BUDGET
    )

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Function shape
    xs = np.linspace(hard_fn['a'], hard_fn['b'], 500)
    axes[0].plot(xs, hard_fn['f_np'](xs), color='steelblue', linewidth=2)
    axes[0].set_title(f"Function: {hard_fn['name']}", fontsize=11)
    axes[0].set_xlabel('x'); axes[0].set_ylabel('f(x)')
    axes[0].grid(True, alpha=0.3)

    # NN-predicted C_i per region
    C_pred = breakdown['C_pred']
    alpha_pred = breakdown['alpha_pred']
    n_reg = len(C_pred)
    region_centers = np.linspace(hard_fn['a'] + 0.5/n_reg,
                                  hard_fn['b'] - 0.5/n_reg, n_reg)
    axes[1].bar(range(n_reg), np.log10(C_pred + 1e-30),
                color='coral', alpha=0.85, edgecolor='black')
    axes[1].set_title('Predicted Difficulty log₁₀(C_i) per Region', fontsize=11)
    axes[1].set_xlabel('Region index'); axes[1].set_ylabel('log₁₀(C_i)')
    axes[1].grid(True, alpha=0.3)

    # Point allocation
    n_alloc = breakdown['n_alloc']
    axes[2].bar(range(n_reg), n_alloc,
                color='#2ecc71', alpha=0.85, edgecolor='black')
    axes[2].set_title(f'Point Allocation (budget={BUDGET})', fontsize=11)
    axes[2].set_xlabel('Region index'); axes[2].set_ylabel('Points allocated')
    axes[2].grid(True, alpha=0.3)

    fig.suptitle(f"NN-Guided Allocation  |  Error = {abs(est-true_val):.3e}  |  Evals = {nev}",
                 fontsize=12, fontweight='bold')
    fig.tight_layout()
    p3 = os.path.join(RESULTS_PATH, 'allocation_visualization.png')
    fig.savefig(p3, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {p3}")

    return [p1, p2, p3]


# -- Entry point -------------------------------------------------------------
if __name__ == "__main__":
    print("\n" + "#" * 65)
    print("  NN-GUIDED ADAPTIVE QUADRATURE  --  Full Pipeline")
    print("#" * 65)

    X, logC, logA = step1_generate_data()
    model, tr_loss, val_loss = step2_train_model(X, logC, logA)
    results = step3_benchmark(model)
    plots = step4_plot(tr_loss, val_loss, results)

    print("\n" + "=" * 65)
    print("DONE! All results saved in the 'results/' directory.")
    print("=" * 65)
    for p in plots:
        print(f"  • {p}")