"""Общие пути и конвертеры labelme <-> YOLO.

Используется скриптами 02/03/04, чтобы формат разметки был описан в одном месте.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANNOT = ROOT / "data" / "annot"
IMAGES = ANNOT / "images"
# Стандарт labelme / X-AnyLabeling: разметка лежит РЯДОМ с картинкой.
# Иначе GUI не подхватит её автоматически при открытии папки.
LABELS = IMAGES
PRELABEL = ANNOT / "prelabel"
MANIFEST = ANNOT / "manifest.csv"
YOLO_DIR = ROOT / "data" / "yolo"
CONFIGS = ROOT / "configs"
CLASSES = ["box"]
CLASSES_TXT = ANNOT / "classes.txt"


@dataclass
class Box:
    """Прямоугольник в пикселях изображения."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def w(self) -> float:
        """Ширина."""
        return self.x2 - self.x1

    @property
    def h(self) -> float:
        """Высота."""
        return self.y2 - self.y1


def read_manifest() -> list[dict]:
    """Строки манифеста экспортированных кадров."""
    with MANIFEST.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def load_labelme(path: Path) -> list[Box]:
    """Боксы из labelme-JSON.

    Принимает и `rectangle` (2 точки), и `rotation` (4 точки, повёрнутый
    прямоугольник — так X-AnyLabeling сохраняет инструмент `O`). Для обучения
    YOLO-detect всё равно нужен AABB, поэтому у повёрнутого прямоугольника
    берётся описанный прямоугольник по всем его вершинам.
    """
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    boxes: list[Box] = []
    for shape in data.get("shapes", []):
        points = shape.get("points") or []
        if shape.get("label") != "box" or len(points) < 2:
            continue
        xs = [float(p[0]) for p in points]
        ys = [float(p[1]) for p in points]
        boxes.append(Box(min(xs), min(ys), max(xs), max(ys)))
    return boxes


def save_labelme(path: Path, image_name: str, boxes: list[Box], width: int, height: int) -> None:
    """Пишет labelme-JSON в формате, который открывает X-AnyLabeling."""
    payload = {
        "version": "5.2.1",
        "flags": {},
        "shapes": [
            {
                "label": "box",
                "points": [[round(b.x1, 1), round(b.y1, 1)], [round(b.x2, 1), round(b.y2, 1)]],
                "group_id": None,
                "shape_type": "rectangle",
                "flags": {},
            }
            for b in boxes
        ],
        "imagePath": image_name,
        "imageData": None,
        "imageHeight": height,
        "imageWidth": width,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")


def boxes_to_yolo(boxes: list[Box], width: int, height: int) -> list[str]:
    """Строки YOLO (class cx cy w h, нормированные) с обрезкой по границам."""
    lines: list[str] = []
    for b in boxes:
        x1, y1 = max(0.0, b.x1), max(0.0, b.y1)
        x2, y2 = min(float(width), b.x2), min(float(height), b.y2)
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        lines.append(
            f"0 {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
            f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}"
        )
    return lines


def yolo_to_boxes(lines: list[str], width: int, height: int) -> list[Box]:
    """Обратное преобразование строк YOLO в пиксельные боксы."""
    boxes: list[Box] = []
    for line in lines:
        parts = line.split()
        if len(parts) != 5:
            continue
        _, cx, cy, w, h = (float(v) for v in parts)
        boxes.append(
            Box(
                (cx - w / 2) * width,
                (cy - h / 2) * height,
                (cx + w / 2) * width,
                (cy + h / 2) * height,
            )
        )
    return boxes


def crop_config() -> dict:
    """Конфиг окна разметки: кроп, ROI, классы."""
    return json.loads((CONFIGS / "crop.json").read_text(encoding="utf-8"))
