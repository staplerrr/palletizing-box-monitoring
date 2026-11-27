"""Обучение финальной модели-детектора.

Собирает датасет из data/yolo (его готовит scripts/03_build_dataset.py),
учит YOLO с аугментациями, рассчитанными на малое число кадров и плотные
однотипные короба, затем считает метрики на val и test и сохраняет их в JSON.

Почему такие аугментации:
  * mosaic — склеивает 4 кадра в один, резко увеличивая разнообразие
    (для 30 кадров это главный источник «новых» данных);
  * scale/translate/degrees — камера и штабель стоят под углом, а короба
    в стопке смещаются на десятки пикселей от кадра к кадру;
  * hsv — меняется освещение (утро/вечер, включение ламп);
  * fliplr=0 — зеркалить нельзя: конвейер и робот имеют фиксированную
    геометрию, отражённый кадр физически невозможен и учит мусору.

Запуск:
    python scripts/train_final.py --epochs 150 --imgsz 1280 --batch 4
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--name", default="final_v1")
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    data_yaml = common.ROOT / "data" / "dataset.yaml"
    if not data_yaml.exists():
        print("нет data/dataset.yaml — сначала scripts/03_build_dataset.py", file=sys.stderr)
        return 1

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=0,
        amp=True,
        workers=0,
        patience=args.patience,
        # аугментации под плотные однотипные короба
        mosaic=1.0,
        close_mosaic=15,
        copy_paste=0.3,
        scale=0.5,
        translate=0.2,
        degrees=10.0,
        shear=2.0,
        perspective=0.0005,
        hsv_h=0.015,
        hsv_s=0.6,
        hsv_v=0.4,
        fliplr=0.0,
        flipud=0.0,
        project=str(common.ROOT / "runs"),
        name=args.name,
        exist_ok=True,
        plots=True,
        val=True,
        verbose=True,
    )

    weights = common.ROOT / "runs" / args.name / "weights" / "best.pt"
    best = YOLO(str(weights))

    # считаем, сколько кадров реально размечено в каждом сплите:
    # пустой сплит (например, test до разметки) пропускаем, иначе val() падает
    rows = common.read_manifest()
    counts = {"val": 0, "test": 0}
    for r in rows:
        if r["split"] in counts and common.load_labelme(common.IMAGES / f"{r['image_id']}.json"):
            counts[r["split"]] += 1
    print("размечено кадров:", counts)

    metrics: dict[str, dict] = {}
    for split in ("val", "test"):
        if counts[split] == 0:
            print(f"{split}: размеченных кадров нет — метрики не считаем")
            continue
        res = best.val(data=str(data_yaml), split=split, imgsz=args.imgsz,
                       device=0, verbose=False, plots=True)
        metrics[split] = {
            "precision": float(res.box.mp),
            "recall": float(res.box.mr),
            "mAP50": float(res.box.map50),
            "mAP50_95": float(res.box.map),
            "images": int(len(res.box.ap_class_index)) if hasattr(res.box, "ap_class_index") else None,
        }
        print(f"{split}: P={metrics[split]['precision']:.3f} "
              f"R={metrics[split]['recall']:.3f} "
              f"mAP50={metrics[split]['mAP50']:.3f} "
              f"mAP50-95={metrics[split]['mAP50_95']:.3f}")

    out = common.ROOT / "runs" / args.name / "metrics.json"
    out.write_text(json.dumps({"weights": str(weights), "args": vars(args), "metrics": metrics},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"метрики: {out}")
    print(f"веса:    {weights}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
