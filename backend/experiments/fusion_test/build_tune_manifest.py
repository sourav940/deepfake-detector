"""Build eval_data/manifest_tune.csv from eval_data/manifest.csv and split_assignment.csv.

Mirrors `build_test_manifest.py` for split == 'tune' (expected 154 videos)
and verifies that every matched video path resolves on disk.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def _resolve_backend_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _resolve_path(path_arg: Path, backend_root: Path) -> Path:
    if path_arg.exists():
        return path_arg
    candidate = backend_root / path_arg
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"File not found: {path_arg}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Filter eval_data/manifest.csv for split=='tune' into eval_data/manifest_tune.csv."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("eval_data/manifest.csv"),
        help="Input full manifest CSV (default: eval_data/manifest.csv).",
    )
    parser.add_argument(
        "--splits",
        type=Path,
        default=Path("eval_data/split_assignment.csv"),
        help="Input split assignment CSV (default: eval_data/split_assignment.csv).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("eval_data/manifest_tune.csv"),
        help="Output tune manifest CSV (default: eval_data/manifest_tune.csv).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    backend_root = _resolve_backend_root()
    manifest_path = _resolve_path(args.manifest, backend_root)
    splits_path = _resolve_path(args.splits, backend_root)

    out_path = args.out
    if not out_path.is_absolute() and not (Path.cwd() == backend_root or not (Path.cwd() / "backend").exists()):
        out_path = backend_root / out_path
    elif not out_path.is_absolute() and Path.cwd() != backend_root and not out_path.parent.exists():
        out_path = backend_root / out_path

    m = pd.read_csv(manifest_path)
    s = pd.read_csv(splits_path)

    tune_paths = set(s[s["split"] == "tune"]["filepath"])
    m_tune = m[m["path"].isin(tune_paths)].copy()

    print(f"manifest rows     : {len(m)}")
    print(f"tune split rows   : {len(tune_paths)}")
    print(f"matched tune rows : {len(m_tune)}")

    missing_files = []
    for raw_p in m_tune["path"]:
        vp = backend_root / str(raw_p).replace("\\", "/")
        if not vp.exists():
            missing_files.append(str(vp))

    if missing_files:
        raise FileNotFoundError(
            f"{len(missing_files)} tune-set videos missing on disk, e.g.: {missing_files[:5]}"
        )
    print(f"Verified all {len(m_tune)}/{len(m_tune)} tune video paths exist on disk.")

    print("Label/source breakdown:")
    print(m_tune.groupby(["label", "source"], dropna=False).size().to_string())

    out_path.parent.mkdir(parents=True, exist_ok=True)
    m_tune.to_csv(out_path, index=False)
    print(f"Saved tune manifest to: {out_path}")


if __name__ == "__main__":
    main()
