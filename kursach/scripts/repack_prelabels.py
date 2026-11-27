"""Перегенерация предразметки с дедупликацией «один короб = одна рамка».

Проблема: короб в стопке виден сразу с двух сторон (крышка сверху и бок с
фронта). Модель ставит на каждую грань свою рамку, и один физический короб
превращается в два-три. Обычный NMS это не лечит: грани соседние, а не
перекрывающиеся (IoU у них малый).

Решение — двухступенчатая фильтрация уже после модели:
  1) NMS по перекрытию (IoU > iou): убирает рамки «друг на друге»;
  2) склейка близких рамок: если центры ближе merge_dist * среднего размера,
     оставляем рамку с большей уверенностью (это и есть крышка + бок).

Перезаписываются только кадры БЕЗ ручной разметки (manual_ids.json).

Запуск:
    python scripts/repack_prelabels.py --weights runs/prelabel_v2/weights/best.pt --conf 0.25
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU двух рамок xyxy."""
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def dedup(boxes: np.ndarray, scores: np.ndarray, iou_thr: float, merge_dist: float) -> list[int]:
    """Оставляет по одной рамке на физический короб. Возвращает индексы."""
    order = np.argsort(-scores)
    kept: list[int] = []
    for idx in order:
        a = boxes[idx]
        ca = np.array([(a[0] + a[2]) / 2, (a[1] + a[3]) / 2])
        sa = max(a[2] - a[0], a[3] - a[1])
        duplicate = False
        for k in kept:
            b = boxes[k]
            if iou(a, b) > iou_thr:
                duplicate = True
                break
            cb = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
            sb = max(b[2] - b[0], b[3] - b[1])
            if np.linalg.norm(ca - cb) < merge_dist * 0.5 * (sa + sb):
                duplicate = True
                break
        if not duplicate:
            kept.append(int(idx))
    return kept


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(common.ROOT / "runs" / "prelabel_v2" / "weights" / "best.pt"))
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45, help="порог NMS внутри дедупликации")
    ap.add_argument("--merge-dist", type=float, default=0.55,
                    help="доля среднего размера: ближе — считаем дублем")
    ap.add_argument("--imgsz", type=int, default=1280)
    args = ap.parse_args()

    from ultralytics import YOLO

    manual = set(json.loads((common.ANNOT / "manual_ids.json").read_text(encoding="utf-8")))
    verified_path = common.ANNOT / "verified_ids.json"
    keep_out = set(json.loads(verified_path.read_text(encoding="utf-8"))) if verified_path.exists() else set()
    protected = manual | keep_out
    model = YOLO(args.weights)
    rows = [r for r in common.read_manifest() if r["image_id"] not in protected]

    before = after = 0
    for i, row in enumerate(rows, 1):
        image_id = row["image_id"]
        img_path = common.IMAGES / f"{image_id}.jpg"
        if not img_path.exists():
            continue
        img = cv2.imread(str(img_path))
        height, width = img.shape[:2]

        res = model.predict(str(img_path), imgsz=args.imgsz, conf=args.conf, iou=0.7,
                            device=0, verbose=False)[0]
        boxes = res.boxes.xyxy.cpu().numpy()
        scores = res.boxes.conf.cpu().numpy()
        before += len(boxes)

        keep = dedup(boxes, scores, args.iou, args.merge_dist) if len(boxes) else []
        kept_boxes = [common.Box(*[float(v) for v in boxes[k]]) for k in keep]
        after += len(kept_boxes)

        payload = common.IMAGES / f"{image_id}.json"
        common.save_labelme(payload, img_path.name, kept_boxes, width, height)

        seed_json = common.ANNOT / "seed" / f"{image_id}.json"
        if seed_json.exists() and not common.load_labelme(seed_json):
            shutil.copy2(payload, seed_json)

        if i % 60 == 0:
            print(f"  {i}/{len(rows)} кадров", flush=True)

    print(f"предразметка пересобрана: {len(rows)} кадров")
    print(f"рамок до дедупликации: {before}, после: {after} "
          f"(убрано {before - after}, {100 * (before - after) / max(before, 1):.0f}%)")
    print(f"в среднем на кадр: {after / max(len(rows), 1):.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

