"""Метрики ПОДСЧЁТА: сравнение предсказанного числа коробов с эталоном по зонам.

Detection-метрики (mAP) считает Ultralytics, но заказчика интересует другое —
насколько верно система называет ЧИСЛО коробов. Здесь считаем:
  MAE   — средняя абсолютная ошибка (в коробах),
  RMSE  — корень из средней квадратичной (штрафует крупные промахи),
  ±1    — доля кадров, где ошибка не больше одного короба,
  MAPE  — средняя относительная ошибка (только по кадрам, где коробов > 0).

Считается отдельно по каждой зоне (Z1..Z4) и по всему окну.

Запуск:
    python scripts/eval_counting.py --weights runs/final_v1/weights/best.pt --split test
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
import infer  # noqa: E402  (переиспользуем zone_of)


def count_in_zones(boxes: list[common.Box], zones: dict) -> dict[str, int]:
    """Считает боксы по зонам: короб относится к зоне по центру бокса."""
    counts = {z: 0 for z in zones}
    for b in boxes:
        z = infer.zone_of((b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2, zones)
        if z:
            counts[z] += 1
    return counts


def summarize(gt: np.ndarray, pred: np.ndarray) -> dict:
    """Метрики для двух массивов чисел коробов."""
    err = pred - gt
    nz = gt > 0
    return {
        "n_frames": int(gt.size),
        "gt_mean": round(float(gt.mean()), 2) if gt.size else 0.0,
        "pred_mean": round(float(pred.mean()), 2) if pred.size else 0.0,
        "MAE": round(float(np.abs(err).mean()), 2) if gt.size else 0.0,
        "RMSE": round(float(np.sqrt((err ** 2).mean())), 2) if gt.size else 0.0,
        "acc_pm1": round(float((np.abs(err) <= 1).mean()), 3) if gt.size else 0.0,
        "MAPE_pct": round(float((np.abs(err[nz]) / gt[nz]).mean() * 100), 1) if nz.any() else None,
        "bias": round(float(err.mean()), 2) if gt.size else 0.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(common.ROOT / "runs" / "final_v1" / "weights" / "best.pt"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from ultralytics import YOLO

    zones = common.crop_config()["roi"]
    model = YOLO(args.weights)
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
    for row in rows:
        image_id = row["image_id"]
        img_path = common.IMAGES / f"{image_id}.jpg"
        img = cv2.imread(str(img_path))
        height, width = img.shape[:2]

        gt_boxes = common.load_labelme(common.IMAGES / f"{image_id}.json")
        res = model.predict(str(img_path), imgsz=args.imgsz, conf=args.conf,
                            iou=args.iou, device=0, verbose=False)[0]
        pred_boxes = [common.Box(*[float(v) for v in xy]) for xy in res.boxes.xyxy.cpu().numpy()]

        gt = count_in_zones(gt_boxes, zones)
        pr = count_in_zones(pred_boxes, zones)
        rec = {
            "image_id": image_id,
            "video_id": row["video_id"],
            "t_sec": float(row["t_sec"]),
            "n_total_gt": len(gt_boxes),
            "n_total_pred": len(pred_boxes),
        }
        for z in zones:
            rec[f"gt_{z}"] = gt[z]
            rec[f"pred_{z}"] = pr[z]
        records.append(rec)

    out_dir = common.ROOT / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.out or f"eval_counting_{args.split}"
    csv_path = out_dir / f"{tag}.csv"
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

    print(f"сплит: {args.split}, кадров: {len(records)}, conf={args.conf}")
    print(f"{'зона':12s} {'MAE':>6s} {'RMSE':>7s} {'±1':>6s} {'bias':>7s} {'GT ср':>7s} {'pred ср':>8s}")
    for key, s in summary.items():
        print(f"{key:12s} {s['MAE']:6.2f} {s['RMSE']:7.2f} {s['acc_pm1']:6.2f} "
              f"{s['bias']:7.2f} {s['gt_mean']:7.2f} {s['pred_mean']:8.2f}")

    json_path = out_dir / f"{tag}.json"
    json_path.write_text(json.dumps({"weights": args.weights, "split": args.split,
                                     "conf": args.conf, "summary": summary},
                                    ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"CSV: {csv_path}")
    print(f"JSON: {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

