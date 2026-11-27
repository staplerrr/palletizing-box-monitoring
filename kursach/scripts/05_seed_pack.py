"""Шаг 5: упаковка seed-кадров и обратная сборка.

`--pack` собирает отдельную папку data/annot/seed с копиями 63 seed-кадров
и их (пока пустой) разметкой — размечать первую пачку удобнее в отдельном
небольшом наборе, а не искать нужные файлы среди 400.

Раскладка seed-папки — «плоская» (картинка и .json рядом), как требует
X-AnyLabeling: он ищет разметку в той же папке, что и изображение.

`--merge` переносит готовую разметку обратно в общий набор (только seed-кадры).

Запуск:
    python scripts/05_seed_pack.py --pack
    python scripts/05_seed_pack.py --merge
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

SEED = common.ANNOT / "seed"


def pack() -> int:
    """Копирует seed-кадры вместе с заготовками разметки в отдельную папку."""
    rows = [r for r in common.read_manifest() if r.get("seed") == "1"]
    SEED.mkdir(parents=True, exist_ok=True)
    copied = 0
    for row in rows:
        image_id = row["image_id"]
        src_img = common.IMAGES / f"{image_id}.jpg"
        src_lbl = common.IMAGES / f"{image_id}.json"
        if not src_img.exists() or not src_lbl.exists():
            continue
        shutil.copy2(src_img, SEED / f"{image_id}.jpg")
        shutil.copy2(src_lbl, SEED / f"{image_id}.json")
        copied += 1

    (SEED / "README.txt").write_text(
        "SEED-ПАЧКА — разметить вручную, с нуля.\n\n"
        "1. Открыть в X-AnyLabeling папку: data\\annot\\seed  (Ctrl+U)\n"
        "2. Загрузить классы: Upload -> Upload Label Classes File -> data\\annot\\classes.txt\n"
        "3. Разметить короба по ANNOTATION_GUIDE.md (класс box, горячая клавиша R).\n"
        "4. Разметка пишется рядом с картинкой, автосохранение включено.\n"
        f"5. Кадров: {copied}. Когда закончите — написать в чат «seed готов».\n",
        encoding="utf-8",
    )
    print(f"seed-пачка: {copied} кадров -> {SEED}")
    return 0


def merge() -> int:
    """Возвращает размеченные seed-JSON в общий набор."""
    merged = 0
    for src in sorted(SEED.glob("*.json")):
        boxes = common.load_labelme(src)
        if not boxes:
            print(f"  пропуск (нет боксов): {src.name}")
            continue
        shutil.copy2(src, common.IMAGES / src.name)
        merged += 1
    print(f"перенесено разметок: {merged}")
    print("дальше: python scripts/04_prelabel.py --epochs 60")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--pack", action="store_true")
    group.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    return pack() if args.pack else merge()


if __name__ == "__main__":
    sys.exit(main())
