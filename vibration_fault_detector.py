"""
Industry-Style Vibration Signal + FFT + 1D-CNN Fault Detection Module (v5.0)
NOTE: Uses synthetically simulated gearbox accelerometer signals (time-domain)
converted to frequency-domain via Fast Fourier Transform (FFT).
Detects:
  0: Healthy (clean Gear Mesh Frequency GMF = Z * f_shaft + harmonics)
  1: Chipped / Broken Tooth (1x/rev impulsive modulation -> sidebands at GMF +/- k*f_shaft)
  2: Uniform Tooth Wear (elevated 2nd/3rd GMF harmonics + broadband friction noise)
"""

import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt


def simulate_gear_vibration_signal(
    fault_type: str = "healthy",
    num_teeth: int = 18,
    rpm: float = 1200.0,
    fs: float = 4096.0,
    duration_s: float = 0.25,
    rng: np.random.Generator = None,
):
    """Simulate a synthetic time-domain gearbox vibration acceleration signal [g]."""
    if rng is None:
        rng = np.random.default_rng(42)

    n_samples = int(fs * duration_s)
    t = np.arange(n_samples) / fs
    f_shaft = rpm / 60.0            # Shaft rotational frequency [Hz]
    f_gmf = num_teeth * f_shaft     # Gear Mesh Frequency [Hz]

    phase0 = rng.uniform(0, 2 * np.pi)
    # Baseline gear mesh vibration (GMF + 2xGMF + 3xGMF)
    sig = (
        1.0 * np.sin(2 * np.pi * f_gmf * t + phase0)
        + 0.35 * np.sin(2 * np.pi * 2 * f_gmf * t + 0.5 * phase0)
        + 0.15 * np.sin(2 * np.pi * 3 * f_gmf * t)
    )

    if fault_type == "healthy":
        sig += rng.normal(0.0, 0.18, size=n_samples)
    elif fault_type == "chipped":
        # Amplitude & phase modulation at shaft frequency -> strong sidebands at f_gmf +/- k*f_shaft
        impact_env = 1.0 + 0.85 * np.cos(2 * np.pi * f_shaft * t + phase0) + 0.45 * np.cos(4 * np.pi * f_shaft * t)
        # Localized sharp impulse once per revolution
        pulse_train = np.exp(-((np.sin(np.pi * f_shaft * t + phase0 / 2.0)) ** 2) / 0.008)
        sig = sig * impact_env + 1.4 * pulse_train * np.sin(2 * np.pi * f_gmf * t)
        sig += rng.normal(0.0, 0.22, size=n_samples)
    elif fault_type == "worn":
        # Uniform flank wear amplifies higher harmonics (2xGMF, 3xGMF) and broadband friction noise
        sig = (
            0.75 * np.sin(2 * np.pi * f_gmf * t + phase0)
            + 1.05 * np.sin(2 * np.pi * 2 * f_gmf * t + 0.3)
            + 0.75 * np.sin(2 * np.pi * 3 * f_gmf * t + 0.7)
            + rng.normal(0.0, 0.55, size=n_samples)
        )
    return t, sig.astype(np.float32), f_shaft, f_gmf


def compute_fft_spectrum(sig: np.ndarray, fs: float = 4096.0):
    """Compute single-sided Hanning-windowed FFT magnitude spectrum."""
    n = len(sig)
    window = np.hanning(n)
    fft_vals = np.fft.rfft(sig * window)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    mag = (2.0 / np.sum(window)) * np.abs(fft_vals)
    return freqs, mag.astype(np.float32)


class VibrationFFTCNN(nn.Module):
    """1D-CNN operating on FFT frequency-domain vibration spectra."""

    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, padding=3),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(8),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 8, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv(x))


def generate_synthetic_fft_dataset(samples_per_class: int = 100, num_teeth: int = 18, rpm: float = 1200.0, seed: int = 42):
    rng = np.random.default_rng(seed)
    classes = ["healthy", "chipped", "worn"]
    X_list, y_list = [], []

    for label, ftype in enumerate(classes):
        for _ in range(samples_per_class):
            rpm_jitter = rpm * rng.uniform(0.97, 1.03)
            _, sig, _, _ = simulate_gear_vibration_signal(ftype, num_teeth=num_teeth, rpm=rpm_jitter, rng=rng)
            _, mag = compute_fft_spectrum(sig)
            # Normalize spectrum
            mag = mag / (np.max(mag) + 1e-8)
            X_list.append(mag)
            y_list.append(label)

    X = np.array(X_list)[:, np.newaxis, :]
    y = np.array(y_list, dtype=np.int64)
    perm = rng.permutation(len(y))
    return X[perm], y[perm], classes


def train_and_evaluate_vibration_cnn(output_dir: str = "."):
    os.makedirs(output_dir, exist_ok=True)
    X, y, class_names = generate_synthetic_fft_dataset(samples_per_class=100, num_teeth=18, rpm=1200.0)
    split = int(0.8 * len(y))
    X_train, X_test = torch.from_numpy(X[:split]), torch.from_numpy(X[split:])
    y_train, y_test = torch.from_numpy(y[:split]), torch.from_numpy(y[split:])

    torch.manual_seed(42)
    model = VibrationFFTCNN(num_classes=3)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.004)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for _ in range(80):
        optimizer.zero_grad()
        loss = criterion(model(X_train), y_train)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = model(X_test).argmax(dim=1).numpy()
        y_true = y_test.numpy()
        acc = float(np.mean(preds == y_true) * 100.0)

    print(f"Vibration FFT 1D-CNN Test Accuracy (Synthetic): {acc:.2f}%")
    cm_mat = np.zeros((3, 3), dtype=int)
    for t_lbl, p_lbl in zip(y_true, preds):
        cm_mat[t_lbl, p_lbl] += 1

    # 3-panel diagnostic visual: Time-Domain, FFT Spectrum (GMF + Sidebands), Confusion Matrix
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.8), facecolor="#0f172a")
    for ax in (ax1, ax2, ax3):
        ax.set_facecolor("#0f172a")
        ax.tick_params(colors="#94a3b8")
        for spine in ax.spines.values():
            spine.set_color("#334155")

    rng_vis = np.random.default_rng(7)
    colors = {"healthy": "#22c55e", "chipped": "#f43f5e", "worn": "#f59e0b"}
    offsets = {"healthy": 0.0, "chipped": 4.2, "worn": 8.4}

    for ftype in class_names:
        t, sig, f_sh, f_gmf = simulate_gear_vibration_signal(ftype, num_teeth=18, rpm=1200.0, rng=rng_vis)
        freqs, mag = compute_fft_spectrum(sig)
        ax1.plot(t * 1000.0, sig + offsets[ftype], color=colors[ftype], linewidth=0.9, label=ftype.capitalize(), alpha=0.9)
        ax2.plot(freqs, mag, color=colors[ftype], linewidth=1.2, label=ftype.capitalize(), alpha=0.88)

    ax1.set_xlim(0, 120)
    ax1.set_title("Synthetic Time-Domain Vibration Signals", color="white", fontsize=10.5)
    ax1.set_xlabel("Time [ms]", color="#cbd5e1")
    ax1.set_ylabel("Acceleration [g] (Offset)", color="#cbd5e1")
    ax1.grid(True, color="#1e293b", linestyle="--")
    ax1.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="white", fontsize=8.5)

    ax2.set_xlim(0, 1300)
    ax2.axvline(360, color="#38bdf8", linestyle=":", linewidth=1.1, label="GMF (360 Hz)")
    ax2.axvline(720, color="#38bdf8", linestyle=":", linewidth=0.9, alpha=0.7)
    ax2.axvline(1080, color="#38bdf8", linestyle=":", linewidth=0.9, alpha=0.7)
    ax2.set_title("FFT Magnitude Spectrum (GMF & Sidebands)", color="white", fontsize=10.5)
    ax2.set_xlabel("Frequency [Hz]", color="#cbd5e1")
    ax2.set_ylabel("Amplitude [g]", color="#cbd5e1")
    ax2.grid(True, color="#1e293b", linestyle="--")
    ax2.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="white", fontsize=8)

    ax3.imshow(cm_mat, cmap="Blues")
    ax3.set_xticks(range(3))
    ax3.set_yticks(range(3))
    ax3.set_xticklabels([c.capitalize() for c in class_names], color="#e2e8f0")
    ax3.set_yticks(range(3))
    ax3.set_yticklabels([c.capitalize() for c in class_names], color="#e2e8f0")
    ax3.set_xlabel("Predicted", color="#cbd5e1")
    ax3.set_ylabel("True", color="#cbd5e1")
    ax3.set_title(f"FFT 1D-CNN Confusion Matrix (Acc: {acc:.1f}%)", color="white", fontsize=10.5)
    for i in range(3):
        for j in range(3):
            ax3.text(j, i, str(cm_mat[i, j]), ha="center", va="center",
                     color="white" if cm_mat[i, j] > cm_mat.max() / 2 else "#94a3b8", fontsize=12, fontweight="bold")

    plt.tight_layout()
    out_path = os.path.join(output_dir, "vibration_fft_fault_eval.png")
    fig.savefig(out_path, dpi=145, facecolor="#0f172a")
    plt.close(fig)
    print(f"Saved vibration FFT fault evaluation plot to {out_path}")
    return acc


if __name__ == "__main__":
    train_and_evaluate_vibration_cnn(".")
