"""Иллюстрации для главы «Тестирование»: удачные кадры и типовые ошибки.

Скрипт прогоняет модель по проверенным кадрам тестовой выборки, сравнивает
предсказания с эталоном (по IoU) и выбирает показательные кадры:
  * много пропусков (короба закрыты роботом),
  * много ложных срабатываний (паллета, плёнка),
  * пустой буфер (коробов нет вообще).

На каждом кадре зелёным показан эталон, красным — предсказания системы,
сверху подпись с числом коробов: сколько есть, сколько найдено, сколько лишних.

Запуск:
    python scripts/make_error_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

OUT = common.ROOT / "docs" / "figures"
THRESH = 0.35


def iou_matrix(gt: list[common.Box], pred: list[common.Box]) -> np.ndarray:
    """Матрица IoU между эталонными и предсказанными рамками."""
    if not gt or not pred:
        return np.zeros((len(gt), len(pred)))
    g = np.array([[b.x1, b.y1, b.x2, b.y2] for b in gt], dtype=np.float32)
    p = np.array([[b.x1, b.y1, b.x2, b.y2] for b in pred], dtype=np.float32)
    ix1 = np.maximum(g[:, None, 0], p[None, :, 0])
    iy1 = np.maximum(g[:, None, 1], p[None, :, 1])
    ix2 = np.minimum(g[:, None, 2], p[None, :, 2])
    iy2 = np.minimum(g[:, None, 3], p[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_g = (g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1])
    area_p = (p[:, 2] - p[:, 0]) * (p[:, 3] - p[:, 1])
    union = area_g[:, None] + area_p[None, :] - inter
    return np.where(union > 0, inter / union, 0)


def draw(img: np.ndarray, gt: list[common.Box], pred: list[common.Box], title: str) -> np.ndarray:
    """Рамки эталона и предсказания с подписями."""
    vis = img.copy()
    for box in gt:
        cv2.rectangle(vis, (int(box.x1), int(box.y1)), (int(box.x2), int(box.y2)), (60, 200, 60), 2)
    for box in pred:
        cv2.rectangle(vis, (int(box.x1), int(box.y1)), (int(box.x2), int(box.y2)), (40, 40, 230), 2)
    cv2.rectangle(vis, (0, 0), (760, 46), (0, 0, 0), -1)
    cv2.putText(vis, title, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
    return vis


def main() -> int:
    from ultralytics import YOLO

    verified = set(json.loads((common.ANNOT / "verified_ids.json").read_text(encoding="utf-8")))
    rows = [r for r in common.read_manifest()
            if r["split"] == "test" and r["image_id"] in verified]
    model = YOLO(str(common.ROOT / "runs" / "final_v1" / "weights" / "best.pt"))

    cases: list[dict] = []
    for row in rows:
        image_id = row["image_id"]
        img_path = common.IMAGES / f"{image_id}.jpg"
        img = cv2.imread(str(img_path))
        gt = common.load_labelme(common.IMAGES / f"{image_id}.json")
        res = model.predict(str(img_path), imgsz=1280, conf=THRESH, iou=0.5,
                            device=0, verbose=False)[0]
        pred = [common.Box(*[float(v) for v in xy]) for xy in res.boxes.xyxy.cpu().numpy()]
        iou = iou_matrix(gt, pred)
        tp = int((iou.max(axis=1) >= 0.5).sum()) if len(pred) else 0
        fn = len(gt) - tp
        fp = len(pred) - tp
        cases.append({"id": image_id, "img": img, "gt": gt, "pred": pred,
                      "tp": tp, "fn": fn, "fp": fp, "n_gt": len(gt)})

    OUT.mkdir(parents=True, exist_ok=True)
    picks: list[tuple[str, dict, str]] = []

    dense = max((c for c in cases if c["n_gt"] > 10), key=lambda c: c["tp"] / c["n_gt"])
    picks.append(("success", dense,
                  f"Найдено {dense['tp']} из {dense['n_gt']} коробов, лишних {dense['fp']}"))

    miss = max(cases, key=lambda c: c["fn"])
    picks.append(("misses", miss,
                  f"Пропущено {miss['fn']} из {miss['n_gt']} (закрыты роботом), лишних {miss['fp']}"))

    rest = [c for c in cases if c["id"] != miss["id"]]
    false_pos = max(rest, key=lambda c: c["fp"]) if rest else miss
    picks.append(("false_positive", false_pos,
                  f"Лишних {false_pos['fp']} при {false_pos['n_gt']} настоящих"))

    sparse = min(cases, key=lambda c: c["n_gt"])
    picks.append(("sparse", sparse,
                  f"Почти пустой буфер: в кадре {sparse['n_gt']} коробов, найдено {len(sparse['pred'])}"))

    for name, case, title in picks:
        vis = draw(case["img"], case["gt"], case["pred"], title)
        vis = cv2.resize(vis, (1400, int(vis.shape[0] * 1400 / vis.shape[1])))
        path = OUT / f"case_{name}.jpg"
        cv2.imwrite(str(path), vis, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"{name:16s} {case['id']:20s} GT={case['n_gt']:3d} TP={case['tp']:3d} "
              f"FN={case['fn']:3d} FP={case['fp']:3d} -> {path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())


