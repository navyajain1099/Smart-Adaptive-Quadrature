"""
model/network.py
================
Neural network that predicts the error model parameters C_i and alpha_i
from a coarse probe feature vector.

ARCHITECTURE:
  Input:  feature vector of shape (N_FEATURES,) = (12,)
            These are the 12 cheap measurements per region (means, stds,
            curvatures, etc.) from the coarse probe.
  
  Output: 2 values per region:
            - log(C_i)     — log of the difficulty constant
            - log(alpha_i) — log of the convergence rate
  
  Why log? Because C spans 15+ orders of magnitude. Predicting log(C)
  keeps the output on a nice [-35, 35] scale instead of [1e-35, 1e+20].

DESIGN CHOICES:
  - 4-layer MLP with BatchNorm + Dropout
  - ReLU activations
  - Separate output heads for log(C) and log(alpha)
    (they have very different ranges and might benefit from independent heads)
  - BatchNorm: normalizes activations within a batch → faster, more stable training
  - Dropout(0.2): randomly zeros 20% of neurons → prevents overfitting

WHY AN MLP AND NOT A CNN/RNN?
  Each region's features are independent real numbers with no spatial ordering.
  A simple MLP is the natural choice. CNNs are for grid-structured data (images),
  RNNs are for sequences. Our 12 features are just a flat vector.
"""

import torch
import torch.nn as nn
import numpy as np

# Mirror the constants from dataset.py
N_FEATURES = 12
N_HIDDEN = 128     # neurons in each hidden layer


class RegionDifficultyNet(nn.Module):
    """
    MLP: region features → (log C, log alpha)

    Takes one region at a time (shape: batch_size × N_FEATURES).
    """

    def __init__(self, n_features=N_FEATURES, n_hidden=N_HIDDEN, dropout=0.2):
        super().__init__()

        # ── Shared trunk ──────────────────────────────────────────────────
        # Four fully-connected layers with BatchNorm and ReLU
        self.trunk = nn.Sequential(
            # Layer 1: 12 → 128
            nn.Linear(n_features, n_hidden),
            nn.BatchNorm1d(n_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),

            # Layer 2: 128 → 128
            nn.Linear(n_hidden, n_hidden),
            nn.BatchNorm1d(n_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),

            # Layer 3: 128 → 64
            nn.Linear(n_hidden, n_hidden // 2),
            nn.BatchNorm1d(n_hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),

            # Layer 4: 64 → 32
            nn.Linear(n_hidden // 2, n_hidden // 4),
            nn.BatchNorm1d(n_hidden // 4),
            nn.ReLU(),
        )

        # ── Output heads (separate for C and alpha) ───────────────────────
        self.head_logC = nn.Linear(n_hidden // 4, 1)
        self.head_logA = nn.Linear(n_hidden // 4, 1)

    def forward(self, x):
        """
        Parameters
        ----------
        x : Tensor of shape (batch_size, N_FEATURES)

        Returns
        -------
        logC  : Tensor of shape (batch_size,) — predicted log(C_i)
        logA  : Tensor of shape (batch_size,) — predicted log(alpha_i)
        """
        h = self.trunk(x)
        logC = self.head_logC(h).squeeze(-1)
        logA = self.head_logA(h).squeeze(-1)
        return logC, logA

    def predict(self, features_np):
        """
        Predict C_i and alpha_i from a numpy feature array.

        Parameters
        ----------
        features_np : numpy array of shape (n_regions, N_FEATURES)
                      OR (N_FEATURES,) for a single region

        Returns
        -------
        C_vals     : numpy array of shape (n_regions,)
        alpha_vals : numpy array of shape (n_regions,)
        """
        self.eval()
        with torch.no_grad():
            if features_np.ndim == 1:
                features_np = features_np[np.newaxis, :]   # add batch dim
            x = torch.tensor(features_np, dtype=torch.float32)
            logC, logA = self.forward(x)
            C_vals = np.exp(logC.numpy())
            alpha_vals = np.exp(logA.numpy())
        return C_vals, alpha_vals


def count_parameters(model):
    """Count trainable parameters in the model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ── Quick self-test ────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("RegionDifficultyNet architecture")
    print("=" * 60)

    net = RegionDifficultyNet()
    print(net)
    print(f"\nTotal trainable parameters: {count_parameters(net):,}")

    # Forward pass test
    batch_size = 16
    x_test = torch.randn(batch_size, N_FEATURES)
    logC, logA = net(x_test)

    print(f"\nForward pass test:")
    print(f"  Input shape:  {x_test.shape}")
    print(f"  logC shape:   {logC.shape}")
    print(f"  logA shape:   {logA.shape}")
    print(f"  logC range:   [{logC.min().item():.2f}, {logC.max().item():.2f}]")
    print(f"  logA range:   [{logA.min().item():.2f}, {logA.max().item():.2f}]")

    # predict() convenience method
    features_np = np.random.randn(8, N_FEATURES).astype(np.float32)
    C_pred, alpha_pred = net.predict(features_np)
    print(f"\npredict() on 8 regions:")
    print(f"  C_pred:     {C_pred.round(4)}")
    print(f"  alpha_pred: {alpha_pred.round(4)}")