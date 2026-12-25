"""
Deep Learning Gear Tooth Fault Detection Module (1D-CNN on Synthetic Radial Data)
NOTE: Trained and evaluated on synthetically generated involute radial profiles
with random angular phase shifts and Gaussian sensor noise (not real industrial sensor logs).
"""
import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from gear_model import SpurGearParameters


class GearFaultCNN(nn.Module):
    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=9, padding=4),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 32, kernel_size=5, padding=2),
            nn.ReLU(),
        )
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.classifier = nn.Sequential(
            nn.Linear(32 * 2, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.conv_block(x)
        pooled = torch.cat([self.avg_pool(feat).squeeze(-1), self.max_pool(feat).squeeze(-1)], dim=1)
        return self.classifier(pooled)


def generate_synthetic_fault_dataset(gear: SpurGearParameters, samples_per_class: int = 100, n_points: int = 256, seed: int = 42):
    rng = np.random.default_rng(seed)
    theta = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    classes = ["healthy", "chipped", "worn"]
    X_list, y_list = [], []
    for label, ftype in enumerate(classes):
        base_profile = gear.generate_ground_truth_profile(theta, fault_type=ftype) / gear.outer_radius
        for _ in range(samples_per_class):
            shift = rng.integers(0, n_points)
            noise = rng.normal(0.0, 0.008, size=n_points)
            X_list.append((np.roll(base_profile, shift) + noise).astype(np.float32))
            y_list.append(label)
    X = np.array(X_list)[:, np.newaxis, :]
    y = np.array(y_list, dtype=np.int64)
    perm = rng.permutation(len(y))
    return X[perm], y[perm], classes


def train_and_evaluate_fault_detector(output_dir: str = "."):
    os.makedirs(output_dir, exist_ok=True)
    gear = SpurGearParameters(num_teeth=18, module=2.5)
    X, y, class_names = generate_synthetic_fault_dataset(gear, samples_per_class=100)
    split = int(0.8 * len(y))
    X_train, X_test = torch.from_numpy(X[:split]), torch.from_numpy(X[split:])
    y_train, y_test = torch.from_numpy(y[:split]), torch.from_numpy(y[split:])

    torch.manual_seed(42)
    model = GearFaultCNN(num_classes=3)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for _ in range(120):
        optimizer.zero_grad()
        loss = criterion(model(X_train), y_train)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = model(X_test).argmax(dim=1).numpy()
        y_true = y_test.numpy()
        acc = float(np.mean(preds == y_true) * 100.0)

    print(f"1D-CNN Synthetic Gear Fault Detector Test Accuracy: {acc:.2f}%")
    cm_mat = np.zeros((3, 3), dtype=int)
    for t, p in zip(y_true, preds):
        cm_mat[t, p] += 1

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), facecolor="#0f172a")
    for ax in (ax1, ax2):
        ax.set_facecolor("#0f172a")
        ax.tick_params(colors="#94a3b8")
        for spine in ax.spines.values():
            spine.set_color("#334155")

    theta_plot = np.linspace(0, 360, 500)
    colors = {"healthy": "#22c55e", "chipped": "#f43f5e", "worn": "#f59e0b"}
    for ftype in class_names:
        r_sig = gear.generate_ground_truth_profile(np.deg2rad(theta_plot), fault_type=ftype)
        ax1.plot(theta_plot, r_sig, label=ftype.capitalize(), color=colors[ftype], linewidth=1.6, alpha=0.9)
    ax1.set_xlim(0, 80)
    ax1.set_title("Synthetic Involute Profiles (0°–80° Zoom): Healthy vs Faulty", color="white", fontsize=10.8)
    ax1.set_xlabel("Angular Position θ [deg]", color="#cbd5e1")
    ax1.set_ylabel("Radius r(θ) [mm]", color="#cbd5e1")
    ax1.grid(True, color="#1e293b", linestyle="--")
    ax1.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="white", fontsize=9)

    ax2.imshow(cm_mat, cmap="Blues")
    ax2.set_xticks(range(3))
    ax2.set_yticks(range(3))
    ax2.set_xticklabels([c.capitalize() for c in class_names], color="#e2e8f0")
    ax2.set_yticklabels([c.capitalize() for c in class_names], color="#e2e8f0")
    ax2.set_xlabel("Predicted Class", color="#cbd5e1")
    ax2.set_ylabel("True Class", color="#cbd5e1")
    ax2.set_title(f"1D-CNN Confusion Matrix — Synthetic Test Set (Acc: {acc:.1f}%)", color="white", fontsize=10.8)
    for i in range(3):
        for j in range(3):
            ax2.text(j, i, str(cm_mat[i, j]), ha="center", va="center",
                     color="white" if cm_mat[i, j] > cm_mat.max() / 2 else "#94a3b8", fontsize=12, fontweight="bold")

    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "fault_detection_eval.png"), dpi=140, facecolor="#0f172a")
    plt.close(fig)
    return acc


if __name__ == "__main__":
    train_and_evaluate_fault_detector(".")
