"""Инференс на видео: детекция коробов, счёт по зонам, CSV и видео с разметкой.

Читает видео ПОТОКОВО (PyAV декодирует кадр за кадром, ничего не грузится в
память целиком), вырезает окно из configs/crop.json, прогоняет YOLO батчами,
считает короба по зонам (Z1..Z4) и пишет:
  out/<video>.csv   — по кадру: время, всего коробов, по зонам
  out/<video>.mp4   — окно с рамками, зонами и счётчиком (для демо)

Запуск:
    python scripts/infer.py --video "D:/kursach/dataset/....avi" --weights runs/final_v1/weights/best.pt
    python scripts/infer.py --video ... --limit-sec 600 --stride 2
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import av
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

OUT_DIR = common.ROOT / "out"
ZONE_COLORS = {
    "Z1_infeed": (0, 255, 255),
    "Z2_layer": (0, 0, 255),
    "Z3_stack": (0, 255, 0),
    "Z4_cart": (255, 0, 0),
}


def zone_of(cx: float, cy: float, zones: dict) -> str | None:
    """Возвращает имя зоны, в которую попадает центр бокса, или None."""
    for name, z in zones.items():
        if z["x"] <= cx <= z["x"] + z["w"] and z["y"] <= cy <= z["y"] + z["h"]:
            return name
    return None


def draw(frame: np.ndarray, boxes: np.ndarray, zones: dict, counts: dict[str, int], t: float) -> np.ndarray:
    """Рисует зоны, детекции и счётчик на кропе (in-place, возвращает его же)."""
    for name, z in zones.items():
        cv2.rectangle(frame, (z["x"], z["y"]), (z["x"] + z["w"], z["y"] + z["h"]),
                      ZONE_COLORS.get(name, (200, 200, 200)), 2)
        cv2.putText(frame, f"{name.split('_')[0]}: {counts.get(name, 0)}",
                    (z["x"] + 6, z["y"] + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    ZONE_COLORS.get(name, (200, 200, 200)), 2)
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (60, 255, 60), 2)
    total = len(boxes)
    cv2.rectangle(frame, (0, 0), (330, 46), (0, 0, 0), -1)
    cv2.putText(frame, f"t={t:7.1f}s  boxes={total}", (10, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    return frame


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--weights", default=str(common.ROOT / "runs" / "final_v1" / "weights" / "best.pt"))
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--stride", type=int, default=1, help="обрабатывать каждый N-й кадр")
    ap.add_argument("--limit-sec", type=float, default=0.0, help="0 = всё видео")
    ap.add_argument("--out-name", default=None)
    ap.add_argument("--show", action="store_true", help="показывать кадры в окне (живая демонстрация, Esc — выход)")
    args = ap.parse_args()

    from ultralytics import YOLO

    cfg = common.crop_config()
    crop = cfg["crop"]
    zones = cfg["roi"]
    model = YOLO(args.weights)

    src = Path(args.video)
    name = args.out_name or src.stem
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_DIR / f"{name}.csv"
    mp4_path = OUT_DIR / f"{name}.mp4"

    writer = None
    rows: list[dict] = []
    buffer: list[np.ndarray] = []
    buffer_meta: list[tuple[int, float]] = []
    t0 = time.time()
    processed = 0

    def flush() -> None:
        """Прогоняет накопленный батч и пишет кадры в видео."""
        nonlocal writer, processed
        if not buffer:
            return
        results = model.predict(buffer, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                                device=0, verbose=False)
        for img, (idx, ts), res in zip(buffer, buffer_meta, results):
            boxes = res.boxes.xyxy.cpu().numpy()
            counts: dict[str, int] = {z: 0 for z in zones}
            for x1, y1, x2, y2 in boxes:
                z = zone_of((x1 + x2) / 2, (y1 + y2) / 2, zones)
                if z:
                    counts[z] += 1
            vis = draw(img.copy(), boxes, zones, counts, ts)
            vis = cv2.resize(vis, (1280, int(vis.shape[0] * 1280 / vis.shape[1])))
            if writer is None:
                writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                         15.0, (vis.shape[1], vis.shape[0]))
            writer.write(vis)
            if args.show:
                cv2.imshow("Monitoring: boxes in zones", vis)
                if cv2.waitKey(1) & 0xFF == 27:
                    raise SystemExit(0)
            row = {"frame": idx, "t_sec": round(ts, 2), "n_total": len(boxes)}
            row.update({z: counts[z] for z in zones})
            rows.append(row)
            processed += 1
        buffer.clear()
        buffer_meta.clear()

    with av.open(str(src), metadata_errors="ignore") as container:
        stream = container.streams.video[0]
        tb = float(stream.time_base)
        for i, frame in enumerate(container.decode(stream)):
            if i % args.stride:
                continue
            ts = float(frame.pts * tb) if frame.pts is not None else i / 15.0
            if args.limit_sec and ts > args.limit_sec:
                break
            full = frame.to_ndarray(format="bgr24")
            buffer.append(full[crop["y"]:crop["y"] + crop["h"],
                               crop["x"]:crop["x"] + crop["w"]].copy())
            buffer_meta.append((i, ts))
            if len(buffer) >= args.batch:
                flush()
                if processed % 500 == 0:
                    print(f"  {processed} кадров, {time.time() - t0:.0f}s", flush=True)
    flush()
    if writer is not None:
        writer.release()

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["frame", "t_sec", "n_total", *zones.keys()])
        w.writeheader()
        w.writerows(rows)

    print(f"кадров обработано: {len(rows)} за {time.time() - t0:.0f}s "
          f"({len(rows) / max(time.time() - t0, 1):.1f} кадр/с)")
    if rows:
        last = rows[-1]
        print("последний кадр:", {k: last[k] for k in ("t_sec", "n_total", *zones.keys())})
    print(f"CSV:   {csv_path}")
    print(f"видео: {mp4_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

