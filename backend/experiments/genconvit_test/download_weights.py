"""Download pretrained GenConViT ED and VAE inference checkpoints from Hugging Face.

Source model card: https://huggingface.co/Deressa/GenConViT
Checkpoints are saved into `experiments/genconvit_test/weight/`:
  - genconvit_ed_inference.pth
  - genconvit_vae_inference.pth
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

WEIGHT_URLS = {
    "genconvit_ed_inference.pth": (
        "https://huggingface.co/Deressa/GenConViT/resolve/main/genconvit_ed_inference.pth"
    ),
    "genconvit_vae_inference.pth": (
        "https://huggingface.co/Deressa/GenConViT/resolve/main/genconvit_vae_inference.pth"
    ),
}


def _progress_hook(filename: str):
    last_pct = [-1]

    def hook(block_num: int, block_size: int, total_size: int) -> None:
        if total_size <= 0:
            return
        downloaded = min(block_num * block_size, total_size)
        pct = int(downloaded * 100 / total_size)
        if pct >= last_pct[0] + 10 or pct == 100:
            last_pct[0] = pct
            mb_done = downloaded / (1024 * 1024)
            mb_total = total_size / (1024 * 1024)
            print(f"  {filename}: {pct:3d}% ({mb_done:.1f}/{mb_total:.1f} MB)", flush=True)

    return hook


def download_all(weight_dir: Path, force: bool = False) -> None:
    weight_dir.mkdir(parents=True, exist_ok=True)
    for filename, url in WEIGHT_URLS.items():
        dest = weight_dir / filename
        if dest.exists() and dest.stat().st_size > 0 and not force:
            mb = dest.stat().st_size / (1024 * 1024)
            print(f"[SKIP] {dest} already exists ({mb:.1f} MB). Use --force to re-download.")
            continue

        tmp = dest.with_suffix(".pth.tmp")
        print(f"Downloading {filename} from {url} ...")
        try:
            urllib.request.urlretrieve(url, str(tmp), reporthook=_progress_hook(filename))
            tmp.replace(dest)
            mb = dest.stat().st_size / (1024 * 1024)
            print(f"[OK] Saved {dest} ({mb:.1f} MB)")
        except Exception:
            if tmp.exists():
                tmp.unlink()
            raise


def parse_args() -> argparse.Namespace:
    default_dir = Path(__file__).resolve().parent / "weight"
    parser = argparse.ArgumentParser(
        description="Download pretrained GenConViT checkpoints (Deressa/GenConViT)."
    )
    parser.add_argument(
        "--weight_dir",
        type=Path,
        default=default_dir,
        help=f"Directory to store checkpoints (default: {default_dir})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if checkpoint files already exist.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    download_all(args.weight_dir, force=args.force)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nDownload interrupted.", file=sys.stderr)
        sys.exit(1)
