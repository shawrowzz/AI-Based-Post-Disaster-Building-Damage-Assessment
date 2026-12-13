"""
Standalone Label & Target Mask Audit Utility for xBD Dataset.
Validates that:
1. Target mask files exist and correspond to post-disaster images.
2. All mask pixels are strictly within valid class range {0, 1, 2, 3, 4}.
3. Reports comprehensive class pixel distribution, building coverage, and class imbalance ratios.

Usage:
    python tools/audit_labels.py
    python tools/audit_labels.py --data-dir /path/to/split
"""
import os
import sys
import argparse
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import Config

CLASS_NAMES = {
    0: "Background (non-building)",
    1: "No Damage",
    2: "Minor Damage",
    3: "Major Damage",
    4: "Destroyed"
}


def audit_directory(targets_dir: Path):
    if not targets_dir.exists() or not targets_dir.is_dir():
        print(f"Directory not found: {targets_dir}")
        return None

    # Only post-disaster damage masks (values 0..4), matching XBDDataset. The *_pre_disaster_target.png
    # masks are localization-only (0/1) and would inflate the no-damage/background counts.
    mask_files = sorted(targets_dir.glob("*_post_disaster_target.png"))
    if not mask_files:
        print(f"No '*_post_disaster_target.png' masks found in {targets_dir}")
        return None

    print(f"\nScanning {len(mask_files)} target masks in: {targets_dir} ...")

    total_counts = Counter()
    invalid_pixels = Counter()
    corrupt_files = []
    files_with_invalid_pixels = []

    for idx, f in enumerate(mask_files):
        try:
            with Image.open(f) as img:
                arr = np.array(img)
        except Exception as e:
            corrupt_files.append((f.name, str(e)))
            continue

        uniques, counts = np.unique(arr, return_counts=True)
        for u, c in zip(uniques, counts):
            if 0 <= u <= 4:
                total_counts[int(u)] += int(c)
            else:
                invalid_pixels[int(u)] += int(c)
                if f.name not in files_with_invalid_pixels:
                    files_with_invalid_pixels.append(f.name)

        if (idx + 1) % 500 == 0 or (idx + 1) == len(mask_files):
            print(f"  Processed {idx + 1}/{len(mask_files)} files...")

    total_pixels = sum(total_counts.values()) + sum(invalid_pixels.values())
    building_pixels = sum(total_counts[c] for c in range(1, 5))

    print("\n" + "=" * 75)
    print(f"  Audit Report for: {targets_dir.name}")
    print("=" * 75)
    print(f"Total Masks Scanned:    {len(mask_files)}")
    print(f"Corrupt Files:          {len(corrupt_files)}")
    print(f"Files with Bad Pixels:  {len(files_with_invalid_pixels)}")
    print(f"Total Pixels:           {total_pixels:,}")
    print(f"Building Pixels:        {building_pixels:,} ({building_pixels / max(total_pixels, 1) * 100:.2f}% of total)")
    print("-" * 75)
    print(f"{'Class ID':<10} {'Class Name':<28} {'Pixel Count':<18} {'Total %':<10} {'Building %':<10}")
    print("-" * 75)

    for c in range(5):
        cnt = total_counts[c]
        tot_pct = (cnt / max(total_pixels, 1)) * 100.0
        bld_pct = (cnt / max(building_pixels, 1)) * 100.0 if c > 0 else 0.0
        bld_str = f"{bld_pct:6.2f}%" if c > 0 else "-"
        print(f"{c:<10} {CLASS_NAMES[c]:<28} {cnt:<18,} {tot_pct:6.2f}%   {bld_str}")

    if invalid_pixels:
        print("\n" + "!" * 75)
        print("  WARNING: INVALID PIXEL VALUES DETECTED (> 4 or < 0):")
        for val, count in sorted(invalid_pixels.items()):
            print(f"    Pixel Value {val}: {count:,} occurrences")
        print("!" * 75)

    # Class imbalance ratio
    if total_counts[4] > 0:
        imbalance = total_counts[1] / total_counts[4]
        print(f"\nClass Imbalance Ratio (No Damage : Destroyed) = {imbalance:.2f} : 1")

    print("=" * 75 + "\n")
    return {
        "valid": len(invalid_pixels) == 0 and len(corrupt_files) == 0,
        "mask_count": len(mask_files),
        "corrupt_files": corrupt_files,
        "invalid_pixels": dict(invalid_pixels),
        "total_counts": dict(total_counts)
    }


def main():
    parser = argparse.ArgumentParser(description="Audit xBD mask labels and class distribution")
    parser.add_argument("--data-dir", type=str, default=None,
                        help="Specific data directory containing targets/ folder (e.g. /work/data/train)")
    parser.add_argument("--split", type=str, choices=["all", "train", "val", "test"], default="all",
                        help="Which split to audit if --data-dir not specified")
    args = parser.parse_args()

    cfg = Config()
    dirs_to_check = []

    if args.data_dir:
        target_path = Path(args.data_dir)
        if (target_path / "targets").exists():
            dirs_to_check.append(target_path / "targets")
        else:
            dirs_to_check.append(target_path)
    else:
        splits = {
            "train": Path(cfg.train_dir) / "targets",
            "val": Path(cfg.val_dir) / "targets",
            "test": Path(cfg.test_dir) / "targets"
        }
        if args.split == "all":
            dirs_to_check = [p for p in splits.values() if p.exists()]
        elif splits[args.split].exists():
            dirs_to_check = [splits[args.split]]

    if not dirs_to_check:
        print("No valid target directories found to inspect.")
        print("Ensure XBD_TRAIN_DIR, XBD_VAL_DIR, or XBD_TEST_DIR are set or pass --data-dir.")
        sys.exit(1)

    all_valid = True
    for tdir in dirs_to_check:
        res = audit_directory(tdir)
        if res and not res["valid"]:
            all_valid = False

    sys.exit(0 if all_valid else 1)


if __name__ == "__main__":
    main()
