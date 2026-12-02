"""Mirrors the published code of this repository into the standalone GitLab repository.

Only the files that `main` publishes are copied: the files tracked by git (plus new files that are not ignored) under
`thesis/`. Everything else in the GitLab folder's `thesis/` is removed, so files that are no longer published
disappear there too. The root files of the GitLab repository are made here:

  README.md       thesis/README.md, with its relative links moved one folder up
  pyproject.toml  the root pyproject.toml with the project section replaced by the lean dependency list below
  uv.lock         made by `uv lock` for that pyproject.toml, starting from the root uv.lock so that every package keeps the
                  version the code was tested with (skipped when uv is not available or --no-lock is given)
  .gitignore, .gitattributes, .python-version   copied

Usage (from the repository root): python thesis/scripts/sync_to_gitlab.py [DEST] [--no-lock]
Afterwards review and commit in DEST yourself.
"""

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
DEFAULT_DEST = Path(r"C:\Users\EzraL\Documents\GitLab-repo\human-pose-simulation")

# Packages of the root pyproject.toml that the thesis code needs. The root file also serves the original CARE-PD code of
# the fork, which uses more. `chumpy` is never imported, but SMPL_NEUTRAL.pkl cannot be loaded without it, and
# `lightning` provides `pytorch_lightning` and `torch`. `torch` and `pyyaml` are imported directly (they were only
# installed indirectly before).
KEEP = [
    "numpy",
    "joblib",
    "matplotlib",
    "pandas",
    "scikit-learn",
    "scipy",
    "seaborn",
    "setuptools",
    "smplx",
    "tqdm",
    "wandb",
    "chumpy",
    "lightning",
]
EXTRA = ["torch", "pyyaml"]

PROJECT = """[project]
name = "parkinsonian-gait-generation"
version = "0.1.0"
description = "Code of a master's thesis on generating and evaluating Parkinsonian gait with flow matching."
readme = "README.md"
requires-python = ">=3.9.13"
dependencies = [
{deps}
]

"""


def git(*args):
    return subprocess.check_output(["git", *args], cwd=SRC, text=True).splitlines()


def published_files():
    """Files under thesis/ that `main` publishes: tracked, or new and not ignored."""
    names = git("ls-files", "--cached", "--others", "--exclude-standard", "--", "thesis")
    return sorted(n for n in set(names) if (SRC / n).is_file())


def lean_pyproject():
    text = (SRC / "pyproject.toml").read_bytes().decode("utf-8").replace("\r\n", "\n")
    head, marker, tail = text.partition("[tool.uv.extra-build-dependencies]")
    assert marker, "root pyproject.toml has changed shape"
    block = head.split("dependencies = [", 1)[1].split("]", 1)[0]
    pins = {}
    for line in block.splitlines():
        m = re.match(r'\s*"([A-Za-z0-9_.\-]+)(.*)",?\s*$', line)
        if m:
            pins[m.group(1)] = m.group(1) + m.group(2)
    missing = [k for k in KEEP if k not in pins]
    assert not missing, f"not in the root pyproject.toml: {missing}"
    deps = [pins[k] for k in KEEP] + EXTRA
    body = PROJECT.format(deps="\n".join(f'    "{d}",' for d in deps))
    return body + marker + tail


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("dest", nargs="?", default=str(DEFAULT_DEST))
    parser.add_argument("--no-lock", action="store_true", help="do not run `uv lock`")
    args = parser.parse_args()
    dest = Path(args.dest).resolve()
    if dest == SRC or SRC in dest.parents:
        sys.exit(f"Refusing to write into the source repository: {dest}")
    dest.mkdir(parents=True, exist_ok=True)

    changed = git("status", "--short", "--", "thesis", "pyproject.toml", ".gitignore")
    if changed:
        print("Note: there are uncommitted changes; their current content is copied:")
        print("\n".join("  " + c for c in changed))

    files = published_files()
    shutil.rmtree(dest / "thesis", ignore_errors=True)
    for name in files:
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SRC / name, target)
    print(f"Copied {len(files)} files to {dest / 'thesis'}")

    readme = (SRC / "thesis" / "README.md").read_bytes().decode("utf-8")
    readme = re.sub(r"\]\((?!https?://|#|thesis/)([^)]+)\)", r"](thesis/\1)", readme)  # links are relative to thesis/
    (dest / "README.md").write_bytes(readme.encode("utf-8"))
    (dest / "pyproject.toml").write_bytes(lean_pyproject().encode("utf-8"))
    for name in (".gitignore", ".gitattributes", ".python-version"):
        shutil.copyfile(SRC / name, dest / name)
    print("Wrote README.md, pyproject.toml, .gitignore, .gitattributes and .python-version")

    uv = shutil.which("uv")
    if not args.no_lock and uv:
        print("Running `uv lock` (needs network access), starting from the root uv.lock ...")
        shutil.copyfile(SRC / "uv.lock", dest / "uv.lock")  # uv keeps the locked versions that still fit
        result = subprocess.run([uv, "lock"], cwd=dest)
        print("uv.lock written" if result.returncode == 0 else "WARNING: uv lock failed; no uv.lock was written")
    print(f"Done. Review and commit in {dest}")


if __name__ == "__main__":
    main()
