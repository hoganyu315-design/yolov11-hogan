#!/usr/bin/env python3
# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Convert DeepPCB dataset annotations to Ultralytics YOLO detection format."""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

# DeepPCB type IDs (1-6) -> YOLO class IDs (0-5)
CLASS_MAP = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5}
CLASS_NAMES = ("open", "short", "mousebite", "spur", "spurious_copper", "pin_hole")
IMG_W, IMG_H = 640, 640


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Convert DeepPCB to YOLO format for Ultralytics training.")
    parser.add_argument(
        "--source",
        type=Path,
        default=root / "DeepPCB-master" / "PCBData",
        help="DeepPCB PCBData directory containing trainval.txt and test.txt",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "datasets" / "deeppcb",
        help="Output YOLO dataset directory",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Validation ratio split from trainval.txt (default: 0.1 -> 900 train / 100 val)",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed for train/val split")
    return parser.parse_args()


def parse_annotation_line(line: str) -> tuple[float, float, float, float, int] | None:
    """Parse one DeepPCB annotation line (space or comma separated)."""
    line = line.strip()
    if not line:
        return None
    parts = line.replace(",", " ").split()
    if len(parts) < 5:
        return None
    x1, y1, x2, y2, cls = map(float, parts[:5])
    cls = int(cls)
    if cls not in CLASS_MAP:
        return None
    return x1, y1, x2, y2, cls


def to_yolo_line(x1: float, y1: float, x2: float, y2: float, cls: int) -> str:
    """Convert axis-aligned box to normalized YOLO label line."""
    cx = (x1 + x2) / 2 / IMG_W
    cy = (y1 + y2) / 2 / IMG_H
    w = (x2 - x1) / IMG_W
    h = (y2 - y1) / IMG_H
    return f"{CLASS_MAP[cls]} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def read_split_file(split_file: Path) -> list[tuple[Path, Path]]:
    """Read DeepPCB split file and return (image_path, label_path) pairs."""
    pairs = []
    pcb_root = split_file.parent
    for line in split_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        img_rel, lbl_rel = line.split()
        pairs.append((pcb_root / img_rel, pcb_root / lbl_rel))
    return pairs


def convert_pair(img_src: Path, lbl_src: Path, img_dst: Path, lbl_dst: Path) -> tuple[bool, bool]:
    """Convert and copy one image/label pair. Returns (image_ok, label_ok)."""
    img_dst.parent.mkdir(parents=True, exist_ok=True)
    lbl_dst.parent.mkdir(parents=True, exist_ok=True)

    label_ok = False
    if lbl_src.exists():
        yolo_lines = []
        for line in lbl_src.read_text(encoding="utf-8").splitlines():
            parsed = parse_annotation_line(line)
            if parsed:
                yolo_lines.append(to_yolo_line(*parsed))
        lbl_dst.write_text("\n".join(yolo_lines), encoding="utf-8")
        label_ok = True

    image_ok = False
    if img_src.exists():
        shutil.copy2(img_src, img_dst)
        image_ok = True

    return image_ok, label_ok


def convert_split(pairs: list[tuple[Path, Path]], output: Path, split: str) -> dict[str, int]:
    """Convert one split to YOLO layout."""
    stats = {"total": len(pairs), "images": 0, "labels": 0, "missing_images": 0, "missing_labels": 0}
    for img_src, lbl_src in pairs:
        stem = img_src.stem
        img_dst = output / "images" / split / f"{stem}{img_src.suffix}"
        lbl_dst = output / "labels" / split / f"{stem}.txt"
        image_ok, label_ok = convert_pair(img_src, lbl_src, img_dst, lbl_dst)
        if image_ok:
            stats["images"] += 1
        else:
            stats["missing_images"] += 1
        if label_ok:
            stats["labels"] += 1
        else:
            stats["missing_labels"] += 1
    return stats


def main() -> None:
    """Run DeepPCB -> YOLO conversion."""
    args = parse_args()
    source = args.source.resolve()
    output = args.output.resolve()

    trainval_file = source / "trainval.txt"
    test_file = source / "test.txt"
    if not trainval_file.exists() or not test_file.exists():
        raise FileNotFoundError(f"Missing split files in {source}. Expected trainval.txt and test.txt.")

    trainval_pairs = read_split_file(trainval_file)
    test_pairs = read_split_file(test_file)

    rng = random.Random(args.seed)
    shuffled = trainval_pairs.copy()
    rng.shuffle(shuffled)
    val_count = int(len(shuffled) * args.val_ratio)
    val_pairs = shuffled[:val_count]
    train_pairs = shuffled[val_count:]

    if output.exists():
        shutil.rmtree(output)

    print(f"Source : {source}")
    print(f"Output : {output}")
    print(f"Classes: {', '.join(f'{i}:{n}' for i, n in enumerate(CLASS_NAMES))}")
    print(f"Split  : train={len(train_pairs)}, val={len(val_pairs)}, test={len(test_pairs)}")

    all_stats = {}
    for split_name, pairs in (("train", train_pairs), ("val", val_pairs), ("test", test_pairs)):
        stats = convert_split(pairs, output, split_name)
        all_stats[split_name] = stats
        print(
            f"[{split_name}] total={stats['total']}, images={stats['images']}, labels={stats['labels']}, "
            f"missing_images={stats['missing_images']}, missing_labels={stats['missing_labels']}"
        )

    missing_total = sum(s["missing_images"] for s in all_stats.values())
    if missing_total:
        print(
            f"\nWarning: {missing_total} images are missing under {source}.\n"
            "DeepPCB image files are not included in the GitHub repo.\n"
            "Please download PCBData images and place them under PCBData/groupXXXX/ before training."
        )
    else:
        print("\nConversion complete. You can start training with:")
        print("  yolo detect train model=yolo11n.pt data=ultralytics/cfg/datasets/deeppcb.yaml epochs=100 imgsz=640")


if __name__ == "__main__":
    main()
