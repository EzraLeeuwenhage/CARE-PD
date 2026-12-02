"""
Methodology 6.5.1 / Appendix: are straight paths between axis-angle rotations close to the shortest rotation path?

Training data, first 200 frames. For every sequence, joint and target frame (after the 15 observed frames):
  start  R0 = last observed pose (the centre of the prior), target R1 = recorded rotation
  straight-line midpoint   exp((w0 + w1) / 2)                     (what flow matching does in axis-angle space)
  geodesic midpoint        R0 exp(log(R0^T R1) / 2)               (halfway along the shortest rotation)
  deviation = angle between the two midpoints (the midpoint is where the two paths are furthest apart)
Also: the size of the rotations themselves (axis-angle wraps around at 180 degrees), body joints and root separately.

Output: printed table
Usage:  python -m thesis.experiments.analysis.rotation_flatness
"""

import numpy as np
from scipy.spatial.transform import Rotation as R

from thesis.experiments.common import DEFAULT_CONFIG, load_gt_sequences, load_protocol_config


def main():
    cfg = load_protocol_config(DEFAULT_CONFIG)
    P = cfg["windowing"]["prefix_length"]
    seqs = load_gt_sequences(cfg, "train")
    angles, dist, dev = [], [], []
    for s in seqs:
        pose = np.asarray(s["pose"], dtype=np.float64)[:200].reshape(-1, 24, 3)
        angles.append(np.linalg.norm(pose, axis=2))  # (T, 24) rotation angle per joint
        w1 = pose[P:].reshape(-1, 3)
        w0 = np.repeat(pose[P - 1][None], len(pose) - P, axis=0).reshape(-1, 3)
        r0, r1 = R.from_rotvec(w0), R.from_rotvec(w1)
        rel = r0.inv() * r1
        straight_mid = R.from_rotvec(0.5 * (w0 + w1))
        geodesic_mid = r0 * R.from_rotvec(0.5 * rel.as_rotvec())
        dist.append(rel.magnitude())
        dev.append((geodesic_mid.inv() * straight_mid).magnitude())

    a = np.degrees(np.concatenate(angles))
    body, root = a[:, 1:].ravel(), a[:, 0]
    d, e = np.degrees(np.concatenate(dist)), np.degrees(np.concatenate(dev))
    print(f"{len(seqs)} training sequences, {len(d)} joint-frame pairs")
    for name, x in (("body joints", body), ("root", root)):
        print(
            f"rotation angle, {name:11s}: median {np.median(x):6.1f}  p99 {np.percentile(x, 99):6.1f}  "
            f"p99.9 {np.percentile(x, 99.9):6.1f}  share > 150 deg {(x > 150).mean():.4%}"
        )
    print(f"start -> target angle      : median {np.median(d):6.1f}  p99 {np.percentile(d, 99):6.1f}")
    print(
        f"straight vs geodesic (mid) : median {np.median(e):8.4f}  p95 {np.percentile(e, 95):6.3f}  "
        f"p99 {np.percentile(e, 99):6.3f}"
    )


if __name__ == "__main__":
    main()
