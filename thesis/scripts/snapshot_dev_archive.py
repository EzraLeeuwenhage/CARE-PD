"""Stages a snapshot of ALL code in `thesis/` on the `dev-archive` branch, in a separate worktree.

The worktree is a second checkout of the `dev-archive` branch next to this repository, so the files that only
exist locally (analysis and figure scripts, the Colab runner, ...) are never at risk: this folder is not switched to another
branch. The files of `thesis/` in the worktree are replaced by the current files here, so deleted and renamed files
disappear there too, and everything is staged with `git add -f` (the .gitignore of `main` does not apply).

Included: code and text files (.py .yaml .ipynb .md .toml .bat .sh), the LICENSE of the copied CARE-PD code and the small
input files (`data/metadata`, `data/care_pd_preprocessing`).
Left out: `data/raw`, `data/processed`, results, visualizations, the presentation folder, checkpoints, videos, images and
archives.

Usage (from the repository root): python thesis/scripts/snapshot_dev_archive.py [WORKTREE] [--force]
It does not commit or push. Review `git -C WORKTREE status`, then commit and push there yourself.
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
BRANCH = "dev-archive"
DEFAULT_WORKTREE = SRC.parent / "CARE-PD-archive"

CODE_EXT = {".py", ".yaml", ".yml", ".ipynb", ".md", ".toml", ".bat", ".sh"}
SKIP_DIRS = {"results", "results_old", "visualizations", "presentation"}
SKIP_FILES = {"experiments/analysis/presentation_gifs.py"}  # made for the presentation
MAX_MB = 5  # a larger file than this is reported and skipped


def git(*args, cwd=SRC):
    """Runs a git command and returns its output."""
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def wanted(rel: Path) -> bool:
    """Whether the file (path relative to thesis/) belongs in the archive."""
    key = rel.as_posix()
    if "__pycache__" in rel.parts or rel.parts[0] in SKIP_DIRS or key in SKIP_FILES:
        return False
    if rel.parts[0] == "data":  # the small input files and code; data/raw and data/processed are data and run output
        if key.startswith("data/metadata/"):  # only the current labels; the other files are labels of earlier rules
            return key in {"data/metadata/pd_gam_labels.json", "data/metadata/walking_strata_labels_200f.json",
                           "data/metadata/load_severity_labels.py"}
        if key.startswith("data/care_pd_preprocessing/"):
            return rel.suffix in {".npy", ".pkl"}
        return key == "data/README.md"
    return rel.suffix in CODE_EXT or rel.name == "LICENSE"


def main():
    """Copies the files into the worktree and stages them."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("worktree", nargs="?", default=str(DEFAULT_WORKTREE))
    parser.add_argument("--force", action="store_true", help="continue although the worktree has uncommitted changes")
    args = parser.parse_args()
    wt = Path(args.worktree).resolve()
    if wt == SRC or SRC in wt.parents:
        sys.exit(f"The worktree must be outside this repository: {wt}")

    if not wt.exists():
        print(f"Creating a worktree of '{BRANCH}' at {wt} ...")
        git("worktree", "add", str(wt), BRANCH)
    elif git("rev-parse", "--abbrev-ref", "HEAD", cwd=wt) != BRANCH:
        sys.exit(f"{wt} exists but is not a checkout of '{BRANCH}'")
    if git("status", "--porcelain", cwd=wt) and not args.force:
        sys.exit(f"{wt} has uncommitted changes; commit or discard them first, or use --force")

    files, skipped = [], []
    for path in sorted((SRC / "thesis").rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(SRC / "thesis")
        if not wanted(rel):
            continue
        if path.stat().st_size > MAX_MB * 1e6 and rel.name != "SMPL_NEUTRAL.pkl":
            skipped.append((rel.as_posix(), path.stat().st_size / 1e6))
            continue
        files.append(rel)

    shutil.rmtree(wt / "thesis", ignore_errors=True)
    for rel in files:
        target = wt / "thesis" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SRC / "thesis" / rel, target)
    git("add", "-A", "-f", "--", "thesis", cwd=wt)

    print(f"Staged {len(files)} files ({sum((SRC / 'thesis' / r).stat().st_size for r in files) / 1e6:.1f} MB) in {wt}")
    for name, mb in skipped:
        print(f"  skipped (over {MAX_MB} MB): {name} ({mb:.1f} MB)")
    status = git("diff", "--cached", "--name-status", "--", "thesis", cwd=wt).splitlines()
    counts = {k: sum(1 for s in status if s.startswith(k)) for k in "ADMR"}
    print(f"Changes against the branch: {counts['A']} added, {counts['M']} modified, {counts['D']} deleted, {counts['R']} renamed")
    print(f"Next: review with `git -C \"{wt}\" status`, then commit and push in that folder.")


if __name__ == "__main__":
    main()
