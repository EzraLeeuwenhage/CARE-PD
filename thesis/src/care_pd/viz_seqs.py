"""Command line viewer for sequence files (.npz, .npy or a binary file), built on visualize_skel_walk_func.

Adapted from utility/viz_seqs.py of CARE-PD (Adeli et al., NeurIPS 2025,
https://github.com/TaatiTeam/CARE-PD), which is MIT licensed. The licence text is in LICENSE next to this file.
Added to the original: selecting one sequence (-k), heel strikes (-hs), severity labels (-l) and finding the files
of a run automatically (--auto, --gen, --use-hs, --use-lbl); see thesis/README.md for examples.
"""

import argparse
import json
import os
import pickle
from pathlib import Path

import numpy as np

from thesis.src.care_pd.visualize_skel_walk_func import (
    AMASS_joint_paths,
    NTU_joint_paths,
    SMPL_joint_paths,
    h36m_joint_paths,
    visualize_sequence,
)


def main():
    """Reads the command line and shows the chosen sequence."""
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--npzf")
    parser.add_argument("-b", "--binary")
    parser.add_argument("-npy", "--npypath")
    parser.add_argument("-f", "--format")
    parser.add_argument("-fps", "--fps", default=30, type=int)
    parser.add_argument("-p", "--projection", default="3d", type=str)

    # custom arguments
    parser.add_argument("-k", "--key", default=None, type=str, help="Specify a single sequence key to visualize")
    parser.add_argument("-hs", "--heelstrikes", default=None, type=str, help="Path to the heel strikes JSON file")
    parser.add_argument("-l", "--labels", default=None, type=str, help="Path to the severity labels JSON file")

    # auto path arguments
    parser.add_argument("--auto", type=str, default=None, help="Auto-resolve paths from thesis/data/processed/<AUTO>")
    parser.add_argument("--gen", action="store_true", help="Use generated files instead of ground truth")
    parser.add_argument("--use-hs", action="store_true", help="Load heel strikes automatically")
    parser.add_argument("--use-lbl", action="store_true", help="Load labels automatically")

    args = parser.parse_args()

    if args.auto:
        base_dir = Path("thesis/data/processed") / args.auto
        prefix = "gen" if args.gen else "gt"
        npz_name = "generated_3d_world.npz" if args.gen else "ground_truth_3d_world.npz"

        args.npzf = str(base_dir / npz_name)
        if args.use_hs:
            args.heelstrikes = str(base_dir / f"{prefix}_heel_strikes.json")
        if args.use_lbl:
            args.labels = str(base_dir / f"{prefix}_labels.json")

        print(f"Auto-resolved paths from {base_dir}:")
        print(f"NPZ: {args.npzf}")
        if args.use_hs:
            print(f"Heel Strikes: {args.heelstrikes}")
        if args.use_lbl:
            print(f"Labels: {args.labels}")

    print(args)

    if args.npzf:
        seqs = np.load(args.npzf)
        fname = Path(args.npzf).name
    elif args.binary:
        pickle_data = pickle.load(open(args.binary, "rb"))
        seqs = {seq_name: pickle_data["pose"][i] for i, seq_name in enumerate(pickle_data["video_name"])}
        fname = Path(args.binary).name
    elif args.npypath:
        seqs = {}
        for seq_name in os.listdir(args.npypath):
            seq = np.load(os.path.join(args.npypath, seq_name))
            seqs[seq_name] = seq
        fname = Path(args.npypath).name
    else:
        raise NotImplementedError("Must supply either -b or -n option as source file path")

    print(f"There are {len(seqs)} sequences in the loaded file.")

    hs_data = None
    if args.heelstrikes:
        with open(args.heelstrikes) as f:
            hs_data = json.load(f)
        print("Loaded heel strike tracking data.")

    labels_data = None
    if args.labels:
        with open(args.labels) as f:
            labels_data = json.load(f)["key_to_severity"]
        print("Loaded severity labels data.")

    if args.key:
        if args.key in seqs:
            print(f"\nShowing specific sequence: {args.key}")
            seqs = {args.key: seqs[args.key]}
        else:
            print(f"\nError: Sequence '{args.key}' not found in the dataset!")
            print(f"First 5 available keys: {list(seqs.keys())[:5]}")
            return
    else:
        print(f"The average number of frames per clip is {np.mean([len(seqs[x]) for x in seqs])}")

    for name in seqs.keys():
        if name.endswith("_frame_ids"):
            continue
        seq = seqs[name]

        seq_severity = None
        if labels_data:
            base_key = name.split("_down")[0] if "_down" in name else name
            base_key = base_key.replace("generated_walk_", "")
            if base_key in labels_data:
                seq_severity = labels_data[base_key]
            print(f"{name} | Severity Class: {seq_severity}")
        else:
            print(name)

        joint_paths = {
            "h36m": h36m_joint_paths,
            "SMPL": SMPL_joint_paths,
            "NTU": NTU_joint_paths,
            "AMASS": AMASS_joint_paths,
        }
        skel_format = joint_paths[args.format]
        if fname == "h36m_3d_world_30f_or_longer.npz" and args.projection == "2d":
            seq = seq[:, :, :2]
        if args.projection == "2d":
            invert = True
            minmax = [0, 1000, 0, 1000]
        else:
            invert = None
            minmax = None

        seq_hs = hs_data.get(name) if hs_data else None

        visualize_sequence(
            seq,
            name + f"\n from {fname}",
            show_joint_indexes=True,
            joint_paths=skel_format,
            projection=args.projection,
            fps=args.fps,
            invert=invert,
            minmax=minmax,
            save_gif=False,
            heel_strikes=seq_hs,
            severity=seq_severity,
        )


if __name__ == "__main__":
    main()
