"""Синхронизация проверенной разметки: seed → images и список verified.

«Проверенным» считается кадр, если:
  * он размечен вручную (data/annot/manual_ids.json), ИЛИ
  * его JSON в seed отличается от снимка предразметки
    (data/annot/prelabel_snapshot) — значит человек его открыл и поправил.

Остальные кадры остаются черновиком модели и в обучение/метрики НЕ идут:
иначе получится замкнутый круг «учили на предразметке — проверили на ней же».

Результат:
  data/annot/verified_ids.json  — список проверенных кадров
  data/annot/images/<id>.json   — обновлённые разметки

Запуск:
    python scripts/06_sync_verified.py
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

SNAPSHOT = common.ANNOT / "prelabel_snapshot"
SEED_DIR = common.ANNOT / "seed"
VERIFIED = common.ANNOT / "verified_ids.json"


def digest(path: Path) -> str:
    """Хэш содержимого файла."""
    return hashlib.md5(path.read_bytes()).hexdigest()


def main() -> int:
    manual = set(json.loads((common.ANNOT / "manual_ids.json").read_text(encoding="utf-8")))
    verified: list[str] = sorted(manual)
    changed: list[str] = []

    for seed_json in sorted(SEED_DIR.glob("*.json")):
        image_id = seed_json.stem
        if image_id in manual:
            continue
        snap = SNAPSHOT / seed_json.name
        if snap.exists() and digest(seed_json) != digest(snap):
            verified.append(image_id)
            changed.append(image_id)

    verified = sorted(set(verified))
    for image_id in verified:
        src = SEED_DIR / f"{image_id}.json"
        if src.exists() and common.load_labelme(src):
            shutil.copy2(src, common.IMAGES / f"{image_id}.json")

    VERIFIED.write_text(json.dumps(verified, ensure_ascii=False, indent=1), encoding="utf-8")

    by_split: dict[str, int] = {}
    rows = {r["image_id"]: r for r in common.read_manifest()}
    for image_id in verified:
        split = rows.get(image_id, {}).get("split", "?")
        by_split[split] = by_split.get(split, 0) + 1

    print(f"проверенных кадров: {len(verified)} (вручную {len(manual)}, правленых {len(changed)})")
    print("по сплитам:", by_split)
    print(f"список: {VERIFIED}")
    if by_split.get("test", 0) == 0:
        print("ВНИМАНИЕ: в test нет проверенных кадров — метрики на тесте не посчитать")
    return 0


if __name__ == "__main__":
    sys.exit(main())
