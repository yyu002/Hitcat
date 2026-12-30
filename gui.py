"""極簡 Tkinter：現成角色模型認人後搬進糧倉。"""

from __future__ import annotations

import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

from hitcat.classify import run_pretrained_classification
from hitcat.config_load import load_series_roots


class ClassificationUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Hitcat ver2（現成模型）")
        self.root.geometry("780x560")
        self.root.minsize(720, 500)
        self.thread = None
        self.stop_flag = False

        self.source_var = tk.StringVar()
        self.roots_var = tk.StringVar()
        self.index_var = tk.StringVar(value=str(Path(__file__).resolve().parent / "datasets"))

        self._row("還沒分的來源資料夾", self.source_var, self._pick_source, is_file=False)
        self._row("series_roots.json", self.roots_var, self._pick_roots, is_file=True)
        self._row("索引目錄（datasets）", self.index_var, self._pick_index, is_file=False)

        buttons = tk.Frame(root)
        buttons.pack(fill="x", padx=16, pady=(8, 8))
        self.start_button = tk.Button(buttons, text="開始分類", command=self.start, width=14)
        self.start_button.pack(side="left")
        self.stop_button = tk.Button(buttons, text="停止", command=self.stop, width=14, state="disabled")
        self.stop_button.pack(side="left", padx=(10, 0))

        self.stats_var = tk.StringVar(value="不訓練。先建 tag_map，再選來源開始。分類成功會移動檔案。")
        tk.Label(root, textvariable=self.stats_var, anchor="w", font=("微軟正黑體", 10)).pack(fill="x", padx=16)

        self.status = tk.Text(root, height=18, wrap="word", font=("微軟正黑體", 10))
        self.status.pack(fill="both", expand=True, padx=16, pady=(8, 16))
        self.status.insert(
            "end",
            "請先執行：py -3.13 scripts\\build_tag_map.py --series-roots configs\\series_roots.json\n"
            "那一步只抽樣對照 tag 與單人夾名，不會用你的圖訓練模型。\n",
        )
        self.status.configure(state="disabled")

    def _row(self, label: str, variable: tk.StringVar, command, is_file: bool) -> None:
        tk.Label(self.root, text=label, anchor="w", font=("微軟正黑體", 11)).pack(fill="x", padx=16, pady=(10, 2))
        frame = tk.Frame(self.root)
        frame.pack(fill="x", padx=16)
        tk.Entry(frame, textvariable=variable, state="readonly", font=("微軟正黑體", 10)).pack(
            side="left", fill="x", expand=True
        )
        tk.Button(frame, text="選擇", command=command, width=10).pack(side="left", padx=(8, 0))

    def _pick_source(self) -> None:
        folder = filedialog.askdirectory(title="選擇來源資料夾")
        if folder:
            self.source_var.set(folder)

    def _pick_roots(self) -> None:
        path = filedialog.askopenfilename(title="選擇 series_roots.json", filetypes=[("JSON", "*.json")])
        if path:
            self.roots_var.set(path)

    def _pick_index(self) -> None:
        folder = filedialog.askdirectory(title="選擇 datasets 目錄")
        if folder:
            self.index_var.set(folder)

    def append(self, message: str) -> None:
        self.status.configure(state="normal")
        self.status.insert("end", message if message.endswith("\n") else message + "\n")
        self.status.see("end")
        self.status.configure(state="disabled")

    def stop(self) -> None:
        self.stop_flag = True
        self.append("已要求停止，等目前這張處理完。")

    def start(self) -> None:
        source = self.source_var.get().strip()
        roots = self.roots_var.get().strip()
        index = self.index_var.get().strip()
        if not source or not roots or not index:
            messagebox.showwarning("提醒", "請選來源、series_roots.json、索引目錄")
            return
        if not Path(source).is_dir() or not Path(index).is_dir() or not Path(roots).is_file():
            messagebox.showerror("錯誤", "路徑不正確")
            return

        self.stop_flag = False
        self.start_button.config(state="disabled")
        self.stop_button.config(state="normal")
        self.append("開始分類…")

        def work() -> None:
            try:
                processed, skipped = run_pretrained_classification(
                    Path(source),
                    load_series_roots(Path(roots)),
                    Path(index),
                    status_callback=lambda msg: self.root.after(0, self.append, msg),
                    stop_requested=lambda: self.stop_flag,
                )
                self.root.after(0, self.stats_var.set, f"已處理：{processed}  |  跳過：{skipped}")
            except Exception as exc:
                self.root.after(0, messagebox.showerror, "錯誤", str(exc))
            finally:
                self.root.after(0, self._idle)

        self.thread = threading.Thread(target=work, daemon=True)
        self.thread.start()

    def _idle(self) -> None:
        self.start_button.config(state="normal")
        self.stop_button.config(state="disabled")


def main() -> None:
    root = tk.Tk()
    ClassificationUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
