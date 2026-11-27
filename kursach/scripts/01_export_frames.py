"""Шаг 0: экспорт кадров для разметки.

Почему один проход, а не seek: AVI-контейнеры этих записей без индекса
(idx1) и со «сломанными» размерами чанков, поэтому случайный seek
приземляется не туда, куда просили. Единственный надёжный способ —
последовательное декодирование файла с фильтром равномерной частоты.

Для каждого видео берётся N кадров, равномерно распределённых по всей
длительности, вырезается окно разметки (configs/crop.json) и пишется:
  data/annot/images/<id>.jpg     — кроп для разметки
  data/annot/images/<id>.json    — заготовка labelme-JSON (пустая)
  data/annot/manifest.csv        — id, видео, время, сплит, seed

Запуск:  python scripts/01_export_frames.py [--workers 3] [--force]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import av

ROOT = Path(__file__).resolve().parents[1]
DATASET = Path(r"D:\kursach\dataset")
CONFIGS = ROOT / "configs"
ANNOT = ROOT / "data" / "annot"
IMAGES = ANNOT / "images"
LABELS = IMAGES  # разметка лежит рядом с картинкой (стандарт labelme)
MANIFEST = ANNOT / "manifest.csv"
FFMPEG = Path(
    r"D:\kursach\kursach\.venv\Lib\site-packages\imageio_ffmpeg\binaries"
    r"\ffmpeg-win-x86_64-v9.0.2.exe"
)
SEED_PER_VIDEO = 7
SHOWINFO_RE = re.compile(r"n:\s*(\d+).*?pts_time:([0-9.]+)")


@dataclass
class Exported:
    """Один экспортированный кадр."""

    image_id: str
    video_id: str
    source_file: str
    t_sec: float
    split: str
    seed: bool


def video_duration(path: Path) -> float:
    """Длительность по контейнеру (секунды), без декодирования всего файла.

    metadata_errors="ignore" обязателен: в AVI этой камеры метаданные
    записаны в cp1251, и PyAV иначе падает на UnicodeDecodeError.
    """
    with av.open(str(path), metadata_errors="ignore") as container:
        stream = container.streams.video[0]
        return float(stream.duration * stream.time_base)


def export_video(video_id: str, cfg: dict, crop: dict, force: bool, threads: int = 4) -> list[Exported]:
    """Декодирует видео один раз и сохраняет N равномерных кропов.

    threads ограничивает число потоков декодера: при нескольких параллельных
    процессах автовыбор (12 потоков на каждый) приводит к конкуренции и
    замедлению в разы.
    """
    src = DATASET / cfg["file"]
    if not src.exists():
        raise FileNotFoundError(src)
    n = int(cfg["frames"])
    dur = video_duration(src)
    rate = n / dur

    tmp = ANNOT / "_tmp" / video_id
    tmp.mkdir(parents=True, exist_ok=True)
    existing = sorted(tmp.glob("*.jpg"))
    if force or len(existing) != n:
        for p in existing:
            p.unlink()
        vf = (
            f"fps={rate:.8f},"
            f"crop={crop['w']}:{crop['h']}:{crop['x']}:{crop['y']},"
            f"showinfo"
        )
        cmd = [
            str(FFMPEG), "-hide_banner", "-nostdin", "-loglevel", "info",
            "-threads", str(threads),
            "-i", str(src), "-vf", vf, "-q:v", "2",
            "-y", str(tmp / "%05d.jpg"),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg упал на {video_id}:\n{proc.stderr[-2000:]}")
        times = [float(m.group(2)) for m in SHOWINFO_RE.finditer(proc.stderr)]
    else:
        times = []

    frames = sorted(tmp.glob("*.jpg"))
    if not times:
        times = [k * dur / max(len(frames), 1) for k in range(len(frames))]

    n_take = min(len(frames), n, len(times))
    picked = [round(k * (len(frames) - 1) / max(n_take - 1, 1)) for k in range(n_take)]
    seed_idx = set(
        round(k * (n_take - 1) / max(SEED_PER_VIDEO - 1, 1)) for k in range(SEED_PER_VIDEO)
    ) if n_take else set()

    out: list[Exported] = []
    for pos, k in enumerate(picked):
        src_jpg = frames[k]
        image_id = f"{video_id}_{k:05d}"
        dst = IMAGES / f"{image_id}.jpg"
        if force or not dst.exists():
            dst.write_bytes(src_jpg.read_bytes())
        write_labelme_stub(IMAGES / f"{image_id}.json", dst.name, crop["w"], crop["h"])
        out.append(
            Exported(
                image_id=image_id,
                video_id=video_id,
                source_file=cfg["file"],
                t_sec=round(times[k], 2),
                split=cfg["split"],
                seed=pos in seed_idx,
            )
        )
    return out


def write_labelme_stub(path: Path, image_name: str, width: int, height: int) -> None:
    """Пустой labelme-JSON. X-AnyLabeling открывает его и сразу даёт рисовать."""
    if path.exists():
        return
    payload = {
        "version": "5.2.1",
        "flags": {},
        "shapes": [],
        "imagePath": image_name,
        "imageData": None,
        "imageHeight": height,
        "imageWidth": width,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--force", action="store_true", help="перегенерировать существующие кадры")
    ap.add_argument("--only", nargs="*", default=None, help="только эти video_id")
    args = ap.parse_args()

    split_cfg = json.loads((CONFIGS / "split.json").read_text(encoding="utf-8"))
    crop_cfg = json.loads((CONFIGS / "crop.json").read_text(encoding="utf-8"))["crop"]
    for d in (IMAGES, LABELS):
        d.mkdir(parents=True, exist_ok=True)

    videos = list(split_cfg["videos"].items())
    if args.only:
        videos = [(vid, cfg) for vid, cfg in videos if vid in args.only]
    rows: list[Exported] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(export_video, vid, cfg, crop_cfg, args.force, args.threads): vid
            for vid, cfg in videos
        }
        for fut in as_completed(futures):
            vid = futures[fut]
            try:
                got = fut.result()
            except Exception as exc:  # noqa: BLE001 — нужен отчёт, а не падение пачки
                print(f"[FAIL] {vid}: {exc}", file=sys.stderr)
                traceback.print_exc()
                continue
            rows.extend(got)
            print(f"[ok] {vid}: {len(got)} кадров, seed={sum(r.seed for r in got)}", flush=True)

    rows.sort(key=lambda r: (r.video_id, r.t_sec))
    # при частичном прогоне (--only) сохраняем строки остальных видео
    if args.only and MANIFEST.exists():
        with MANIFEST.open(encoding="utf-8") as fh:
            old = [r for r in csv.DictReader(fh) if r["video_id"] not in args.only]
        merged: list[dict] = [
            {
                "image_id": r["image_id"],
                "video_id": r["video_id"],
                "source_file": r["source_file"],
                "t_sec": r["t_sec"],
                "split": r["split"],
                "seed": r["seed"],
                "path": r["path"],
            }
            for r in old
        ]
        rows = rows + []
        out_rows = merged + [
            {
                "image_id": r.image_id,
                "video_id": r.video_id,
                "source_file": r.source_file,
                "t_sec": r.t_sec,
                "split": r.split,
                "seed": int(r.seed),
                "path": f"images/{r.image_id}.jpg",
            }
            for r in rows
        ]
        out_rows.sort(key=lambda r: (r["video_id"], float(r["t_sec"])))
    else:
        out_rows = [
            {
                "image_id": r.image_id,
                "video_id": r.video_id,
                "source_file": r.source_file,
                "t_sec": r.t_sec,
                "split": r.split,
                "seed": int(r.seed),
                "path": f"images/{r.image_id}.jpg",
            }
            for r in rows
        ]

    with MANIFEST.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["image_id", "video_id", "source_file", "t_sec", "split", "seed", "path"]
        )
        writer.writeheader()
        writer.writerows(out_rows)
    by_split: dict[str, int] = {}
    for r in rows:
        by_split[r.split] = by_split.get(r.split, 0) + 1
    print(f"\nИТОГО {len(rows)} кадров: {by_split}, seed-кадров {sum(r.seed for r in rows)}")
    print(f"манифест: {MANIFEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())



