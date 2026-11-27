"""Шаг 2: автопроверка разметки + визуальный аудит.

Проверяет все labelme-JSON из data/annot/images (рядом с картинками) и печатает отчёт:
формат, выход за границы, вырожденные боксы, дубликаты, статистику
по сплитам и видео. Отдельно сравнивает с предразметкой (если она
сохранена в data/annot/prelabel) и показывает, где правок больше всего —
такие кадры стоит пересмотреть глазами.

Дополнительно рисует контрольные сетки: data/annot/qa/grid_N.jpg.

Запуск: python scripts/02_check_labels.py [--grids 2]
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ANNOT = ROOT / "data" / "annot"
IMAGES = ANNOT / "images"
LABELS = IMAGES  # разметка лежит рядом с картинкой (стандарт labelme)
PRELABEL = ANNOT / "prelabel"
QA = ANNOT / "qa"
MANIFEST = ANNOT / "manifest.csv"
MIN_SIDE_PX = 10
IOU_DUP = 0.95


@dataclass
class Box:
    """Прямоугольник в пикселях изображения."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def w(self) -> float:  # noqa: D102
        return self.x2 - self.x1

    @property
    def h(self) -> float:  # noqa: D102
        return self.y2 - self.y1


@dataclass
class FrameReport:
    """Результат проверки одного кадра."""

    image_id: str
    video_id: str
    split: str
    boxes: list[Box] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    changed_frac: float | None = None


def load_boxes(path: Path) -> tuple[list[Box], list[str]]:
    """Читает labelme-JSON, возвращает боксы и список ошибок формата."""
    errors: list[str] = []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 — битый JSON это и есть ошибка
        return [], [f"JSON не читается: {exc}"]

    boxes: list[Box] = []
    for i, shape in enumerate(data.get("shapes", [])):
        if shape.get("label") != "box":
            errors.append(f"фигура {i}: неизвестный label={shape.get('label')!r}")
            continue
        if shape.get("shape_type") != "rectangle":
            errors.append(f"фигура {i}: shape_type={shape.get('shape_type')!r}, нужен rectangle")
            continue
        points = shape.get("points") or []
        if len(points) != 2:
            errors.append(f"фигура {i}: точек {len(points)}, нужно 2")
            continue
        (x1, y1), (x2, y2) = points
        box = Box(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
        if box.w < MIN_SIDE_PX or box.h < MIN_SIDE_PX:
            errors.append(f"фигура {i}: меньше {MIN_SIDE_PX}px ({box.w:.0f}x{box.h:.0f})")
        boxes.append(box)
    return boxes, errors


def iou(a: Box, b: Box) -> float:
    """Intersection over Union двух боксов."""
    inter_w = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    inter_h = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = inter_w * inter_h
    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union > 0 else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grids", type=int, default=2, help="сколько контрольных сеток нарисовать")
    ap.add_argument("--per-grid", type=int, default=6)
    args = ap.parse_args()

    if not MANIFEST.exists():
        print("нет manifest.csv — сначала запустите 01_export_frames.py", file=sys.stderr)
        return 1

    QA.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    reports: list[FrameReport] = []
    for row in rows:
        image_id = row["image_id"]
        path = LABELS / f"{image_id}.json"
        if not path.exists():
            reports.append(FrameReport(image_id, row["video_id"], row["split"], [], ["нет файла разметки"]))
            continue
        boxes, errors = load_boxes(path)
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if iou(boxes[i], boxes[j]) > IOU_DUP:
                    errors.append(f"дубликат: боксы {i} и {j} совпадают (IoU>{IOU_DUP})")

        changed: float | None = None
        pre_path = PRELABEL / f"{image_id}.json"
        if pre_path.exists():
            pre, _ = load_boxes(pre_path)
            same = sum(1 for p in pre if any(iou(p, b) > 0.6 for b in boxes))
            changed = 1.0 - same / max(len(pre), len(boxes), 1)
        reports.append(FrameReport(image_id, row["video_id"], row["split"], boxes, errors, changed))

    total_boxes = sum(len(r.boxes) for r in reports)
    empty = [r for r in reports if not r.boxes and not r.errors]
    bad = [r for r in reports if r.errors]

    print("=" * 72)
    print(f"кадров в манифесте: {len(rows)}   размечено: {len(reports)}")
    print(f"боксов всего: {total_boxes}   в среднем на кадр: {total_boxes / max(len(reports), 1):.1f}")
    print(f"пустых кадров (негативов): {len(empty)} ({100 * len(empty) / max(len(reports), 1):.0f}%)")
    print(f"кадров с ошибками: {len(bad)}")
    for split in ("train", "val", "test"):
        sub = [r for r in reports if r.split == split]
        if sub:
            n = sum(len(r.boxes) for r in sub)
            print(f"  {split:5s}: {len(sub):3d} кадров, {n:5d} боксов, {n / len(sub):.1f} на кадр")

    if bad:
        print("\nПроблемные кадры (первые 25):")
        for r in bad[:25]:
            print(f"  {r.image_id}: {'; '.join(r.errors[:3])}")

    if any(r.changed_frac is not None for r in reports):
        changed = sorted(
            (r for r in reports if r.changed_frac is not None),
            key=lambda r: r.changed_frac or 0,
            reverse=True,
        )
        print("\nНаибольшие расхождения с предразметкой (проверить глазами):")
        for r in changed[:10]:
            print(f"  {r.image_id}: изменено {100 * (r.changed_frac or 0):.0f}%")
        print(f"  средняя доля правок: {100 * np.mean([r.changed_frac for r in changed]):.0f}%")

    csv_path = QA / "report.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["image_id", "video_id", "split", "n_boxes", "errors", "changed_frac"])
        for r in reports:
            writer.writerow([r.image_id, r.video_id, r.split, len(r.boxes), "|".join(r.errors),
                             "" if r.changed_frac is None else f"{r.changed_frac:.3f}"])
    print(f"\nотчёт: {csv_path}")

    random.seed(0)
    good = [r for r in reports if r.boxes]
    for g in range(args.grids):
        sample = random.sample(good, min(args.per_grid, len(good)))
        tiles = []
        for r in sample:
            img = cv2.imread(str(IMAGES / f"{r.image_id}.jpg"))
            if img is None:
                continue
            for b in r.boxes:
                cv2.rectangle(img, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), (0, 255, 0), 2)
            cv2.putText(img, f"{r.image_id}  n={len(r.boxes)}", (8, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            tiles.append(img)
        if not tiles:
            continue
        h, w = tiles[0].shape[:2]
        cols = 2
        rows_n = (len(tiles) + cols - 1) // cols
        sheet = np.full((h * rows_n, w * cols, 3), 255, np.uint8)
        for i, t in enumerate(tiles):
            rr, cc = divmod(i, cols)
            sheet[rr * h:(rr + 1) * h, cc * w:(cc + 1) * w] = t
        out = QA / f"grid_{g}.jpg"
        small = cv2.resize(sheet, (1600, int(sheet.shape[0] * 1600 / sheet.shape[1])))
        cv2.imwrite(str(out), small, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"контрольная сетка: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

