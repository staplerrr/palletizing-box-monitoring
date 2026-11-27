"""Классический CV-baseline для сравнения с нейросетью (раздел 3 записки).

Идея самая простая, без обучения: короб — это компактное пятно бежевого
(картонного) цвета на сером фоне. Порог по HSV → морфология → компоненты
связности → фильтр по площади и заполненности → подсчёт центров в зонах.

Это заведомо слабее YOLO: цвет картона похож на цвет плёнки и паллет,
освещение меняется, короба слипаются в пятна. Именно поэтому baseline нужен —
он показывает, что модель даёт выигрыш не «на словах».

Запуск:
    python scripts/baseline_cv.py --split test
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import infer  # noqa: E402
from eval_counting import summarize  # noqa: E402

AREA_MIN, AREA_MAX = 800, 30000
FILL_MIN = 0.55


def detect_boxes(img: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Пятна картонного цвета, похожие на короба (эвристика, без обучения)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # бежевый картон: жёлто-оранжевый оттенок, умеренная насыщенность
    mask = cv2.inRange(hsv, (8, 25, 70), (35, 140, 235))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    n, _lab, stats, _cent = cv2.connectedComponentsWithStats(mask, 8)
    boxes: list[tuple[int, int, int, int]] = []
    for i in range(1, n):
        x, y, w, h, area = (stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP],
                            stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT],
                            stats[i, cv2.CC_STAT_AREA])
        if not (AREA_MIN <= area <= AREA_MAX):
            continue
        if area / float(w * h) < FILL_MIN:      # пятно должно быть плотным
            continue
        if w < 20 or h < 20:
            continue
        boxes.append((x, y, x + w, y + h))
    return boxes


def count_in_zones(boxes: list[tuple[int, int, int, int]], zones: dict) -> dict[str, int]:
    """Считает пятна по зонам по центру бокса."""
    counts = {z: 0 for z in zones}
    for x1, y1, x2, y2 in boxes:
        z = infer.zone_of((x1 + x2) / 2, (y1 + y2) / 2, zones)
        if z:
            counts[z] += 1
    return counts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--save-vis", type=int, default=0, help="сколько кадров сохранить с разметкой")
    args = ap.parse_args()

    zones = common.crop_config()["roi"]
    verified_path = common.ANNOT / "verified_ids.json"
    verified = set(json.loads(verified_path.read_text(encoding="utf-8"))) if verified_path.exists() else None
    rows = [r for r in common.read_manifest()
            if r["split"] == args.split
            and (verified is None or r["image_id"] in verified)
            and common.load_labelme(common.IMAGES / f"{r['image_id']}.json")]
    if not rows:
        print(f"в сплите {args.split} нет размеченных кадров", file=sys.stderr)
        return 1

    records: list[dict] = []
    vis_dir = common.ROOT / "out" / "baseline_vis"
    if args.save_vis:
        vis_dir.mkdir(parents=True, exist_ok=True)

    for idx, row in enumerate(rows):
        image_id = row["image_id"]
        img = cv2.imread(str(common.IMAGES / f"{image_id}.jpg"))
        gt_boxes = common.load_labelme(common.IMAGES / f"{image_id}.json")

        pred = detect_boxes(img)
        gt = count_in_zones([(b.x1, b.y1, b.x2, b.y2) for b in gt_boxes], zones)
        pr = count_in_zones(pred, zones)

        rec = {"image_id": image_id, "video_id": row["video_id"], "t_sec": float(row["t_sec"]),
               "n_total_gt": len(gt_boxes), "n_total_pred": len(pred)}
        for z in zones:
            rec[f"gt_{z}"] = gt[z]
            rec[f"pred_{z}"] = pr[z]
        records.append(rec)

        if args.save_vis and idx < args.save_vis:
            vis = img.copy()
            for x1, y1, x2, y2 in pred:
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(vis, f"baseline n={len(pred)}", (10, 34),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            cv2.imwrite(str(vis_dir / f"{image_id}.jpg"), cv2.resize(vis, (1280, int(vis.shape[0] * 1280 / vis.shape[1]))))

    out_dir = common.ROOT / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"baseline_counting_{args.split}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)

    summary: dict[str, dict] = {}
    for key in ("total", *zones.keys()):
        if key == "total":
            gt = np.array([r["n_total_gt"] for r in records], dtype=float)
            pr = np.array([r["n_total_pred"] for r in records], dtype=float)
        else:
            gt = np.array([r[f"gt_{key}"] for r in records], dtype=float)
            pr = np.array([r[f"pred_{key}"] for r in records], dtype=float)
        summary[key] = summarize(gt, pr)

    print(f"BASELINE (цвет + контуры), сплит {args.split}, кадров {len(records)}")
    print(f"{'зона':12s} {'MAE':>6s} {'RMSE':>7s} {'±1':>6s} {'bias':>7s}")
    for key, s in summary.items():
        print(f"{key:12s} {s['MAE']:6.2f} {s['RMSE']:7.2f} {s['acc_pm1']:6.2f} {s['bias']:7.2f}")

    json_path = out_dir / f"baseline_counting_{args.split}.json"
    json_path.write_text(json.dumps({"split": args.split, "summary": summary},
                                    ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"CSV: {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

