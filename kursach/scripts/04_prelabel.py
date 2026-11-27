"""Шаг 4: предразметка кадров, которые ещё не размечены вручную.

Цикл: на уже размеченных кадрах обучается YOLOv8n, затем он предсказывает
короба на остальных кадрах, а результат пишется в labelme-JSON рядом с
картинкой — в файл, который открывает X-AnyLabeling. Кадры, размеченные
руками, НИКОГДА не перезаписываются: они определяются по наличию фигур.

Предразметка кладётся:
  data/annot/images/<id>.json      — основной набор (для сборки датасета)
  data/annot/seed/<id>.json        — если это seed-кадр и он ещё пуст
                                     (папка, в которой работает разметчик)

Порог conf низкий (0.15): пропущенный короб дороже лишнего бокса — лишний
удаляется одним кликом, а пропуск нужно ещё вспомнить.

Запуск:
    python scripts/04_prelabel.py --epochs 80 --imgsz 1280 --batch 4
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

SEED_DIR = common.ROOT / "data" / "seed"
SEED_YAML = common.ROOT / "data" / "seed_dataset.yaml"
SEED_ANNOT = common.ANNOT / "seed"


def build_seed_dataset(rows: list[dict]) -> int:
    """Собирает мини-датасет из проверенных кадров (verified_ids.json)."""
    verified_path = common.ANNOT / "verified_ids.json"
    if verified_path.exists():
        import json as _json
        verified = set(_json.loads(verified_path.read_text(encoding="utf-8")))
        rows = [r for r in rows if r["image_id"] in verified]
    img_dir, lbl_dir = SEED_DIR / "images", SEED_DIR / "labels"
    for d in (img_dir, lbl_dir):
        d.mkdir(parents=True, exist_ok=True)
        for f in d.glob("*"):
            f.unlink()

    ready = 0
    for row in rows:
        image_id = row["image_id"]
        src_img = common.IMAGES / f"{image_id}.jpg"
        lbl_json = common.IMAGES / f"{image_id}.json"
        boxes = common.load_labelme(lbl_json)
        if not src_img.exists() or not boxes:
            continue
        img = cv2.imread(str(src_img))
        if img is None:
            continue
        height, width = img.shape[:2]
        shutil.copy2(src_img, img_dir / f"{image_id}.jpg")
        lines = common.boxes_to_yolo(boxes, width, height)
        (lbl_dir / f"{image_id}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        ready += 1

    SEED_YAML.write_text(
        f"path: {SEED_DIR.as_posix()}\n"
        "train: images\nval: images\nnames:\n  0: box\n",
        encoding="utf-8",
    )
    return ready


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--name", default="prelabel")
    args = ap.parse_args()

    rows = common.read_manifest()
    n_ready = build_seed_dataset(rows)
    print(f"кадров с ручной разметкой: {n_ready}")
    if n_ready < 5:
        print("мало размеченных кадров (нужно >= 5)", file=sys.stderr)
        return 1

    from ultralytics import YOLO

    YOLO(args.model).train(
        data=str(SEED_YAML),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=0,
        amp=True,
        workers=0,
        project=str(common.ROOT / "runs"),
        name=args.name,
        exist_ok=True,
        plots=False,
        verbose=False,
    )

    weights = common.ROOT / "runs" / args.name / "weights" / "best.pt"
    model = YOLO(str(weights))

    targets = [r for r in rows if not common.load_labelme(common.IMAGES / f"{r['image_id']}.json")]
    print(f"кадров под предразметку: {len(targets)}")
    common.PRELABEL.mkdir(parents=True, exist_ok=True)

    total = 0
    for i, row in enumerate(targets, 1):
        image_id = row["image_id"]
        src_img = common.IMAGES / f"{image_id}.jpg"
        if not src_img.exists():
            continue
        img = cv2.imread(str(src_img))
        height, width = img.shape[:2]
        result = model.predict(str(src_img), imgsz=args.imgsz, conf=args.conf,
                               iou=0.5, device=0, verbose=False)[0]
        boxes = [common.Box(*[float(v) for v in xyxy]) for xyxy in result.boxes.xyxy.cpu().numpy()]

        payload_path = common.IMAGES / f"{image_id}.json"
        common.save_labelme(payload_path, src_img.name, boxes, width, height)

        seed_json = SEED_ANNOT / f"{image_id}.json"
        if seed_json.exists() and not common.load_labelme(seed_json):
            shutil.copy2(payload_path, seed_json)

        total += len(boxes)
        if i % 50 == 0:
            print(f"  {i}/{len(targets)}, боксов {total}", flush=True)

    print(f"\nпредразметка: {len(targets)} кадров, {total} боксов, "
          f"в среднем {total / max(len(targets), 1):.1f} на кадр")
    print(f"веса: {weights}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

