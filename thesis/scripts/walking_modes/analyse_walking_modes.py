"""
Computes smoothed frame-by-frame planar ground velocities sqrt(vx^2 + vz^2)
across all sequences in the dataset to empirically locate the stationary-vs-mobile
bimodal trough invariant to trajectory curvature and heading.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


DATA_PATH = Path("thesis/data/raw/PD-GaM/3D_SMPL/PD-GaM_3D_SMPL_rot_trans_canonical.npz")
OUT_PATH = Path("thesis/visualizations/01_analyses/empirical_velocity_histogram_planar.png")
FPS = 30
SMOOTH_WINDOW = 30  # 1.0 second rolling window


def collect_smoothed_planar_velocities(data_path: Path, window_size: int = 30, fps: int = 30) -> np.ndarray:
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    kernel = np.ones(window_size) / window_size
    all_smoothed_v = []

    with np.load(data_path, allow_pickle=True) as npz:
        trans_keys = [k for k in npz.files if k.endswith("_trans")]

        for k in trans_keys:
            trans = npz[k]  # [T, 3]
            if trans.shape[0] <= window_size:
                continue

            # Instantaneous frame-to-frame horizontal planar speed (m/s)
            dx = np.diff(trans[:, 0])
            dz = np.diff(trans[:, 2])
            v_planar_inst = np.sqrt(dx**2 + dz**2) * fps

            # 1-second rolling average smoothing
            v_planar_smooth = np.convolve(v_planar_inst, kernel, mode="valid")
            all_smoothed_v.append(v_planar_smooth)

    return np.concatenate(all_smoothed_v)


def plot_velocity_distribution(velocities: np.ndarray, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Focus analysis on the 0.0 to 1.8 m/s range (locomotion band)
    v_clipped = velocities[(velocities >= 0.0) & (velocities <= 1.8)]

    # Compute histogram
    counts, bin_edges = np.histogram(v_clipped, bins=120, density=True)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    # Biomechanical transition bands
    # Band 1: Exit from standing / postural sway (0.08 - 0.18 m/s)
    # Band 2: Transition from shuffling to sustained locomotion (0.18 - 0.35 m/s)
    band1_mask = (bin_centers >= 0.08) & (bin_centers <= 0.18)
    band2_mask = (bin_centers >= 0.18) & (bin_centers <= 0.35)

    idx_cand1 = np.where(band1_mask)[0][np.argmin(counts[band1_mask])]
    idx_cand2 = np.where(band2_mask)[0][np.argmin(counts[band2_mask])]

    cand1_v = bin_centers[idx_cand1]
    cand2_v = bin_centers[idx_cand2]

    plt.figure(figsize=(11, 6))
    plt.hist(
        v_clipped,
        bins=120,
        density=True,
        color="#4a7bb0",
        alpha=0.60,
        edgecolor="none",
        label="Frame Distribution",
    )
    plt.plot(bin_centers, counts, color="#1d4e89", linewidth=2.0, alpha=0.85)

    # Plot the 2 candidates
    plt.axvline(
        cand1_v,
        color="#d9534f",
        linestyle="--",
        linewidth=2.4,
        label=f"Candidate 1 (Standing Exit): {cand1_v:.3f} m/s",
    )
    plt.axvline(
        cand2_v,
        color="#e67e22",
        linestyle="-.",
        linewidth=2.4,
        label=f"Candidate 2 (Shuffling Exit): {cand2_v:.3f} m/s",
    )

    # Visual regimes
    plt.axvspan(0.0, cand1_v, color="#d9534f", alpha=0.10, label="Definite Stationary")
    plt.axvspan(cand1_v, cand2_v, color="#f0ad4e", alpha=0.08, label="Hesitation / Shuffling Zone")
    plt.axvspan(cand2_v, 1.8, color="#5cb85c", alpha=0.08, label="Definite Mobile")

    plt.title(
        "Empirical Root Planar Ground Velocity Distribution (1s Smoothed)",
        fontsize=13,
        fontweight="bold",
    )
    plt.xlabel(
        r"Smoothed Planar Speed $\sqrt{v_x^2 + v_z^2}$ (m/s)",
        fontsize=11,
        fontweight="bold",
    )
    plt.ylabel("Probability Density", fontsize=11, fontweight="bold")
    plt.xlim(0.0, 1.8)
    plt.legend(loc="upper right", framealpha=0.92)
    plt.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

    print(f"Total frame windows analyzed: {len(velocities):,}")
    print(f"Candidate 1 (Standing Exit):  {cand1_v:.3f} m/s ({cand1_v * 3.6:.2f} km/h)")
    print(f"Candidate 2 (Shuffling Exit): {cand2_v:.3f} m/s ({cand2_v * 3.6:.2f} km/h)")
    print(f"Histogram saved to: {out_path.resolve()}")


if __name__ == "__main__":
    v_data = collect_smoothed_planar_velocities(DATA_PATH, window_size=SMOOTH_WINDOW, fps=FPS)
    plot_velocity_distribution(v_data, OUT_PATH)