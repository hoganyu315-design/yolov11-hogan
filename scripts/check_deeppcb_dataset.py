#!/usr/bin/env python3
"""Validate DeepPCB YOLO dataset under datasets/DeepPCB."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1] / "datasets" / "DeepPCB"
NC = 6
CLASS_NAMES = ("open", "short", "mousebite", "spur", "copper", "pin_hole")


def main() -> None:
    issues: list[str] = []
    stats = {
        "total_imgs": 0,
        "total_boxes": 0,
        "empty_labels": 0,
        "class_counts": Counter(),
        "split_counts": {},
    }
    sizes: Counter[tuple[int, int]] = Counter()
    missing_label = missing_image = corrupt_images = 0
    class_out_of_range = coord_issues = bad_format = 0

    for split in ("train", "val", "test"):
        img_dir = ROOT / "images" / split
        lbl_dir = ROOT / "labels" / split
        img_files = sorted(img_dir.glob("*.jpg"))
        lbl_files = {p.stem: p for p in lbl_dir.glob("*.txt")}
        stats["split_counts"][split] = {"images": len(img_files), "labels": len(lbl_files)}

        for img_path in img_files:
            stats["total_imgs"] += 1
            stem = img_path.stem
            lbl_path = lbl_dir / f"{stem}.txt"

            if not lbl_path.exists():
                missing_label += 1
                if missing_label <= 10:
                    issues.append(f"MISSING_LABEL: {split}/{stem}.txt")
                continue

            try:
                with Image.open(img_path) as im:
                    w, h = im.size
                    im.verify()
                sizes[(w, h)] += 1
            except Exception as e:
                corrupt_images += 1
                if corrupt_images <= 10:
                    issues.append(f"CORRUPT_IMAGE: {split}/{stem}: {e}")
                continue

            lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                stats["empty_labels"] += 1

            for i, line in enumerate(lines):
                parts = line.split()
                if len(parts) != 5:
                    bad_format += 1
                    if bad_format <= 10:
                        issues.append(f"BAD_FORMAT: {split}/{stem}.txt line {i + 1}: {line!r}")
                    continue
                cls, cx, cy, bw, bh = map(float, parts)
                cls = int(cls)
                stats["total_boxes"] += 1
                if 0 <= cls < NC:
                    stats["class_counts"][cls] += 1
                else:
                    class_out_of_range += 1
                    if class_out_of_range <= 10:
                        issues.append(f"CLASS_RANGE: {split}/{stem}.txt cls={cls}")
                for v in (cx, cy, bw, bh):
                    if v < 0 or v > 1:
                        coord_issues += 1
                        if coord_issues <= 10:
                            issues.append(f"COORD_RANGE: {split}/{stem}.txt {line}")
                if bw <= 0 or bh <= 0:
                    coord_issues += 1
                    if coord_issues <= 10:
                        issues.append(f"ZERO_BOX: {split}/{stem}.txt {line}")

        for stem in lbl_files:
            if not (img_dir / f"{stem}.jpg").exists():
                missing_image += 1
                if missing_image <= 10:
                    issues.append(f"MISSING_IMAGE: {split}/{stem}.jpg")

    yaml_path = ROOT / "data.yaml"
    yaml_ok = yaml_path.exists()
    yaml_issues = []
    if yaml_ok:
        text = yaml_path.read_text(encoding="utf-8")
        if "path:" not in text:
            yaml_issues.append("missing path field")
        if "train:" not in text or "val:" not in text:
            yaml_issues.append("missing train/val fields")
        if "nc: 6" not in text and "nc:6" not in text.replace(" ", ""):
            yaml_issues.append("nc should be 6")

    print("=== DeepPCB Dataset Validation ===")
    print(f"Root: {ROOT}")
    print(f"YAML exists: {yaml_ok}")
    for split, c in stats["split_counts"].items():
        match = "OK" if c["images"] == c["labels"] else "MISMATCH"
        print(f"  {split}: images={c['images']}, labels={c['labels']} [{match}]")
    print(f"Total images : {stats['total_imgs']}")
    print(f"Total boxes  : {stats['total_boxes']}")
    print(f"Empty labels : {stats['empty_labels']}")
    print(f"Image sizes  : {dict(sizes.most_common(5))}")
    print("Class counts :")
    for i, name in enumerate(CLASS_NAMES):
        print(f"  {i} {name}: {stats['class_counts'].get(i, 0)}")
    print(f"Missing labels     : {missing_label}")
    print(f"Missing images     : {missing_image}")
    print(f"Corrupt images     : {corrupt_images}")
    print(f"Bad label format   : {bad_format}")
    print(f"Class out of range : {class_out_of_range}")
    print(f"Coord/box issues   : {coord_issues}")
    if yaml_issues:
        print(f"YAML issues        : {yaml_issues}")

    hard_fail = any(
        [
            missing_label,
            missing_image,
            corrupt_images,
            bad_format,
            class_out_of_range,
            coord_issues,
            stats["total_imgs"] != 1500,
            stats["split_counts"]["train"]["images"] != stats["split_counts"]["train"]["labels"],
            stats["split_counts"]["val"]["images"] != stats["split_counts"]["val"]["labels"],
            stats["split_counts"]["test"]["images"] != stats["split_counts"]["test"]["labels"],
        ]
    )

    if issues:
        print(f"\nSample issues ({min(15, len(issues))}/{len(issues)}):")
        for x in issues[:15]:
            print(f"  {x}")

    if hard_fail:
        print("\nRESULT: FAIL - dataset has issues that must be fixed before training.")
    else:
        print("\nRESULT: PASS - dataset structure and labels meet YOLO training requirements.")
        if yaml_path.exists():
            path_line = [ln for ln in yaml_path.read_text().splitlines() if ln.startswith("path:")][0]
            if path_line.strip() == "path: DeepPCB":
                print("NOTE: data.yaml uses relative path 'DeepPCB'. Use absolute path or run training from datasets/ parent.")


if __name__ == "__main__":
    main()
