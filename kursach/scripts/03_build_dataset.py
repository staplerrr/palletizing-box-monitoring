"""Шаг 3: сборка датасета для YOLO из labelme-разметки.

Читает data/annot/labels/*.json и manifest.csv, раскладывает по
data/yolo/{images,labels}/{train,val,test} (картинки — жёсткими ссылками,
чтобы не дублировать ~250 МБ), пишет data/dataset.yaml и печатает статистику.

Сплит берётся из манифеста (поле split), а он — из configs/split.json,
то есть разбиение идёт по ВИДЕО, а не по кадрам.

Пересобрать после правки разметки:
    python scripts/03_build_dataset.py --clean
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", action="store_true", help="удалить data/yolo перед сборкой")
    ap.add_argument("--all-labels", action="store_true",
                    help="включить и непроверенную предразметку (по умолчанию только verified_ids.json)")
    args = ap.parse_args()

    if not common.MANIFEST.exists():
        print("нет manifest.csv — сначала 01_export_frames.py", file=sys.stderr)
        return 1
    rows = common.read_manifest()
    verified_path = common.ANNOT / "verified_ids.json"
    if verified_path.exists() and not args.all_labels:
        verified = set(json.loads(verified_path.read_text(encoding="utf-8")))
        rows = [r for r in rows if r["image_id"] in verified]
        print(f"режим: только проверенные кадры ({len(rows)})")
    if args.clean and common.YOLO_DIR.exists():
        shutil.rmtree(common.YOLO_DIR)

    stats = {s: {"images": 0, "boxes": 0, "empty": 0} for s in ("train", "val", "test")}
    missing: list[str] = []

    for split in stats:
        (common.YOLO_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (common.YOLO_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    for row in rows:
        split, image_id = row["split"], row["image_id"]
        src_img = common.IMAGES / f"{image_id}.jpg"
        src_lbl = common.LABELS / f"{image_id}.json"
        img = cv2.imread(str(src_img)) if src_img.exists() else None
        if img is None or not src_lbl.exists():
            missing.append(image_id)
            continue

        dst_img = common.YOLO_DIR / "images" / split / f"{image_id}.jpg"
        if dst_img.exists():
            dst_img.unlink()
        try:
            os.link(src_img, dst_img)       # NTFS hardlink: копия не занимает места
        except OSError:
            shutil.copy2(src_img, dst_img)  # fallback для exFAT/сетевых дисков

        height, width = img.shape[:2]
        boxes = common.load_labelme(src_lbl)
        lines = common.boxes_to_yolo(boxes, width, height)
        (common.YOLO_DIR / "labels" / split / f"{image_id}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
        stats[split]["images"] += 1
        stats[split]["boxes"] += len(lines)
        stats[split]["empty"] += 0 if lines else 1

    yaml_path = common.ROOT / "data" / "dataset.yaml"
    yaml_path.write_text(
        "# Датасет «короба в буфере паллетизации». Сгенерировано scripts/03_build_dataset.py\n"
        f"path: {common.YOLO_DIR.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        + "".join(f"  {i}: {n}\n" for i, n in enumerate(common.CLASSES)),
        encoding="utf-8",
    )

    print("=" * 64)
    ti = tb = 0
    for split, st in stats.items():
        ti += st["images"]
        tb += st["boxes"]
        per = st["boxes"] / st["images"] if st["images"] else 0
        print(f"{split:5s}: {st['images']:3d} изобр., {st['boxes']:5d} боксов, "
              f"{per:4.1f}/кадр, пустых {st['empty']}")
    print(f"ИТОГО: {ti} изобр., {tb} боксов")
    print(f"data.yaml: {yaml_path}")
    if missing:
        print(f"\nПРОПУЩЕНО (нет картинки/разметки): {len(missing)} -> {missing[:8]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

