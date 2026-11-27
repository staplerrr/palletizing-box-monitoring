"""Окно программы «Мониторинг коробов на участке паллетизации».

Интерфейс:
  * слева — запуск: выбор видео, живая демонстрация, просмотр записи, стоп;
  * в центре — превью: как выглядит работа системы на кадре;
  * справа — результаты обучения и подсчёта;
  * снизу — журнал выполнения.

Запуск: двойной щелчок по run_panel.cmd либо
    D:\\kursach\\kursach\\.venv\\Scripts\\pythonw.exe D:\\kursach\\panel.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

try:
    from PIL import Image, ImageTk
except ImportError:  # Pillow ставится вместе с PyTorch, но подстрахуемся
    Image = None
    ImageTk = None

HERE = Path(__file__).resolve().parent
ROOT = HERE / "kursach"
PY = ROOT / ".venv" / "Scripts" / "python.exe"
DATASET = Path(r"D:\kursach\dataset")
PREVIEW = ROOT / "docs" / "figures" / "inference_example.jpg"

# ---------------------------------------------------------------- палитра ---
BG = "#FBF7FA"
CARD = "#FFFFFF"
BORDER = "#F0D9E3"
ACCENT = "#E75480"
ACCENT_HOVER = "#F27CA1"
TEXT = "#3E2C35"
MUTED = "#8A7180"
SOFT = "#FDEFF4"
GREEN = "#4CAF7D"


class App(tk.Tk):
    """Главное окно программы."""

    def __init__(self) -> None:
        super().__init__()
        self.title("Мониторинг коробов — панель управления")
        self.geometry("1240x820")
        self.minsize(1080, 700)
        self.configure(bg=BG)
        self.video_path = tk.StringVar(value=self._default_video())
        self.process: subprocess.Popen | None = None
        self._preview_image = None
        self._setup_style()
        self._build()
        self._load_metrics()

    # ------------------------------------------------------------- оформление
    def _setup_style(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure("TFrame", background=BG)
        style.configure("Card.TFrame", background=CARD)
        style.configure("Title.TLabel", background=BG, foreground=TEXT,
                        font=("Segoe UI", 19, "bold"))
        style.configure("Sub.TLabel", background=BG, foreground=MUTED,
                        font=("Segoe UI", 9))
        style.configure("CardTitle.TLabel", background=CARD, foreground=TEXT,
                        font=("Segoe UI", 11, "bold"))
        style.configure("Hint.TLabel", background=CARD, foreground=MUTED,
                        font=("Segoe UI", 8))
        style.configure("Value.TLabel", background=CARD, foreground=ACCENT,
                        font=("Segoe UI", 20, "bold"))
        style.configure("Metric.TLabel", background=CARD, foreground=TEXT,
                        font=("Segoe UI", 9))
        style.configure("Good.TLabel", background=CARD, foreground=GREEN,
                        font=("Segoe UI", 9, "bold"))

        style.configure("Primary.TButton", background=ACCENT, foreground="#FFFFFF",
                        font=("Segoe UI", 10, "bold"), borderwidth=0,
                        focusthickness=0, padding=(14, 11))
        style.map("Primary.TButton",
                  background=[("active", ACCENT_HOVER), ("pressed", "#D34772")],
                  foreground=[("active", "#FFFFFF")])
        style.configure("Secondary.TButton", background=SOFT, foreground=TEXT,
                        font=("Segoe UI", 9), borderwidth=0, padding=(10, 8))
        style.map("Secondary.TButton",
                  background=[("active", "#F9DEE8"), ("pressed", "#F4CFDE")])

    # ------------------------------------------------------------- разметка
    def _build(self) -> None:
        log_card = tk.Frame(self, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        log_card.pack(side="bottom", fill="x", padx=18, pady=(0, 14))
        ttk.Label(log_card, text="Журнал", style="CardTitle.TLabel").pack(
            anchor="w", padx=14, pady=(8, 2))
        self.log = ScrolledText(log_card, height=6, font=("Consolas", 9),
                                bg="#FFFDFE", fg=TEXT, bd=0, highlightthickness=0,
                                insertbackground=ACCENT)
        self.log.pack(fill="x", padx=12, pady=(0, 10))

        header = ttk.Frame(self)
        header.pack(side="top", fill="x", padx=18, pady=(14, 4))
        ttk.Label(header, text="📦  Мониторинг коробов на участке паллетизации",
                  style="Title.TLabel").pack(anchor="w")
        ttk.Label(header, text="детекция коробов на видео и подсчёт по зонам",
                  style="Sub.TLabel").pack(anchor="w")

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True, padx=18, pady=10)

        right = tk.Frame(body, bg=BG, width=300)
        right.pack(side="right", fill="y", padx=(14, 0))
        right.pack_propagate(False)
        self._card_metrics(right)
        self._log("Программа готова. Выберите видео и нажмите «Живая работа».")

        left = tk.Frame(body, bg=BG, width=320)
        left.pack(side="left", fill="y", padx=(0, 14))
        left.pack_propagate(False)
        self._card_run(left)

        center = tk.Frame(body, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        center.pack(side="left", fill="both", expand=True)
        ttk.Label(center, text="Как работает система", style="CardTitle.TLabel").pack(
            anchor="w", padx=14, pady=(12, 2))
        ttk.Label(center, text="кадр из демонстрационной записи: рамки коробов и зоны",
                  style="Hint.TLabel").pack(anchor="w", padx=14, pady=(0, 8))
        self.preview = tk.Label(center, bg=CARD, bd=0, anchor="center")
        self.preview.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self._show_preview(self.preview)

    def _card_run(self, parent: tk.Frame) -> None:
        """Карточка запуска."""
        card = tk.Frame(parent, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        card.pack(fill="x", pady=(0, 12))
        ttk.Label(card, text="Запуск", style="CardTitle.TLabel").pack(
            anchor="w", padx=14, pady=(12, 4))

        ttk.Button(card, text="⚡  Живая работа", style="Primary.TButton",
                   command=self._run_live).pack(fill="x", padx=14, pady=(0, 8))
        ttk.Button(card, text="▶  Запись демонстрации", style="Secondary.TButton",
                   command=self._play_video).pack(fill="x", padx=14, pady=(0, 6))
        ttk.Button(card, text="■  Остановить", style="Secondary.TButton",
                   command=self._stop).pack(fill="x", padx=14, pady=(0, 12))

        ttk.Label(card, text="Видео", style="Hint.TLabel").pack(anchor="w", padx=14)
        entry = tk.Entry(card, textvariable=self.video_path, relief="flat",
                         bg=SOFT, fg=TEXT, insertbackground=ACCENT,
                         font=("Segoe UI", 8), highlightthickness=1,
                         highlightbackground=BORDER, highlightcolor=ACCENT)
        entry.pack(fill="x", padx=14, ipady=5, pady=(2, 6))
        ttk.Button(card, text="Выбрать файл…", style="Secondary.TButton",
                   command=self._choose_video).pack(fill="x", padx=14, pady=(0, 12))

        ttk.Label(card, text="Справка", style="Hint.TLabel").pack(anchor="w", padx=14, pady=(0, 4))
        ttk.Button(card, text="📄  Пояснительная записка", style="Secondary.TButton",
                   command=self._open_report).pack(fill="x", padx=14, pady=(0, 14))

    def _card_metrics(self, parent: tk.Frame) -> None:
        """Карточка с результатами."""
        card = tk.Frame(parent, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        card.pack(fill="x")
        ttk.Label(card, text="Результаты", style="CardTitle.TLabel").pack(
            anchor="w", padx=14, pady=(12, 6))

        self.metric_labels: dict[str, ttk.Label] = {}
        rows = [
            ("map", "mAP@0,5 (тест)", "—"),
            ("mae", "Ошибка подсчёта, коробов", "—"),
            ("baseline", "Классический метод", "—"),
            ("gain", "Выигрыш", "—"),
        ]
        for key, title, default in rows:
            block = tk.Frame(card, bg=CARD)
            block.pack(fill="x", padx=14, pady=(2, 8))
            ttk.Label(block, text=title, style="Metric.TLabel").pack(anchor="w")
            value = ttk.Label(block, text=default, style="Value.TLabel")
            value.pack(anchor="w")
            self.metric_labels[key] = value

        tk.Frame(card, bg=CARD, height=6).pack()

    def _show_preview(self, container: tk.Label) -> None:
        """Показывает кадр с результатом работы и подгоняет его под размер окна."""
        if Image is None or ImageTk is None or not PREVIEW.exists():
            container.configure(text="превью недоступно", fg=MUTED)
            return
        self._preview_source = Image.open(PREVIEW)
        container.bind("<Configure>", lambda _e: self._resize_preview())

    def _resize_preview(self) -> None:
        """Масштабирует превью под текущий размер карточки."""
        if getattr(self, "_preview_source", None) is None:
            return
        width = max(self.preview.winfo_width() - 8, 240)
        height = max(self.preview.winfo_height() - 8, 160)
        if getattr(self, "_preview_size", None) == (width, height):
            return
        self._preview_size = (width, height)
        image = self._preview_source.copy()
        image.thumbnail((width, height), Image.LANCZOS)
        self._preview_image = ImageTk.PhotoImage(image)
        self.preview.configure(image=self._preview_image)

    # ------------------------------------------------------------- данные
    def _load_metrics(self) -> None:
        """Читает метрики модели и подсчёта в карточку результатов."""
        metrics_path = ROOT / "runs" / "final_v1" / "metrics.json"
        if metrics_path.exists():
            data = json.loads(metrics_path.read_text(encoding="utf-8"))
            test = data.get("metrics", {}).get("test", {})
            if test:
                self.metric_labels["map"].configure(text=f"{test['mAP50']:.3f}")

        counting = ROOT / "out" / "eval_counting_test.json"
        baseline = ROOT / "out" / "baseline_counting_test.json"
        mae = base = None
        if counting.exists():
            total = json.loads(counting.read_text(encoding="utf-8"))["summary"]["total"]
            mae = total["MAE"]
            self.metric_labels["mae"].configure(text=f"{mae}")
        if baseline.exists():
            b = json.loads(baseline.read_text(encoding="utf-8"))["summary"]["total"]
            base = b["MAE"]
            self.metric_labels["baseline"].configure(text=f"{base}")
        if mae and base:
            self.metric_labels["gain"].configure(text=f"в {base / mae:.0f} раз")

    # ------------------------------------------------------------- действия
    def _default_video(self) -> str:
        candidate = DATASET / "Камера 591 2026-10-21 13-14-03_814-008.avi"
        if candidate.exists():
            return str(candidate)
        if DATASET.exists():
            found = sorted(DATASET.glob("*.avi"))
            if found:
                return str(found[0])
        return ""

    def _choose_video(self) -> None:
        initial = DATASET if DATASET.exists() else ROOT
        chosen = filedialog.askopenfilename(
            title="Выберите видеофайл", initialdir=str(initial),
            filetypes=[("Видео", "*.avi *.mp4 *.mkv"), ("Все файлы", "*.*")])
        if chosen:
            self.video_path.set(chosen)
            self._log(f"выбрано видео: {chosen}")

    def _run_live(self) -> None:
        if self.process and self.process.poll() is None:
            self._log("программа уже запущена")
            return
        video = Path(self.video_path.get())
        if not video.exists():
            messagebox.showwarning("Нет видео", f"Видео не найдено:\n{video}")
            return
        python = PY if PY.exists() else Path(sys.executable)
        weights = ROOT / "runs" / "final_v1" / "weights" / "best.pt"
        cmd = [str(python), str(ROOT / "scripts" / "infer.py"),
               "--video", str(video), "--weights", str(weights),
               "--stride", "3", "--show"]
        self._log("запуск обработки видео…")
        self._log("окно с рамками и счётчиком откроется отдельно; выход — Esc")
        self.process = subprocess.Popen(
            cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1)
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        assert self.process and self.process.stdout
        for line in self.process.stdout:
            self._log(line.rstrip())
        self._log("обработка завершена")

    def _stop(self) -> None:
        if self.process and self.process.poll() is None:
            self.process.terminate()
            self._log("остановлено пользователем")

    def _play_video(self) -> None:
        for name in ("demo_591_008_h264.mp4", "demo_short.mp4"):
            video = ROOT / "out" / name
            if video.exists():
                os.startfile(str(video))  # noqa: S606
                self._log(f"открыта запись: {video.name}")
                return
        self._log("запись демонстрации не найдена в out/")

    def _open_report(self) -> None:
        """Открывает пояснительную записку из корня проекта или из docs."""
        for path in (Path(r"D:\kursach\Курсач_Максимчук_ИИ-25.docx"),
                     ROOT / "docs" / "Курсач_Максимчук_ИИ-25_готовый.docx"):
            if path.exists():
                os.startfile(str(path))  # noqa: S606
                self._log(f"открыта записка: {path.name}")
                return
        messagebox.showwarning("Нет файла", "Пояснительная записка не найдена")

    def _log(self, text: str) -> None:
        self.log.insert("end", text + "\n")
        self.log.see("end")


def main() -> int:
    if not ROOT.exists():
        print(f"не найден проект: {ROOT}", file=sys.stderr)
        return 1
    App().mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())



