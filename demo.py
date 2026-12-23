"""IMDB 情感分类系统——独立桌面演示入口。

运行：在项目根目录执行 python demo.py。
复用 src/predict.py，不重新训练或修改任何模型。
"""
from pathlib import Path
import queue
import re
import sys
import threading
import time
import traceback
import tkinter as tk
from tkinter import ttk, messagebox

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

BG = "#EDF4FA"
WHITE = "#FFFFFF"
NAVY = "#173B58"
BLUE = "#2676A8"
MUTED = "#526C7F"
GREEN = "#177F63"
RED = "#B74444"
AMBER = "#B6751D"
FONT = "Microsoft YaHei UI"

EXAMPLES = [
    ("正面示例", "This movie is absolutely amazing. I loved it!"),
    ("负面示例", "The acting was terrible and the story was boring."),
    ("否定示例", "This movie was not good at all."),
    ("转折示例", "Although the beginning was boring, the ending was wonderful."),
]

REQUIRED = (
    "src/predict.py",
    "configs/vocab.json",
    "configs/fusion.json",
    "checkpoints/tfidf_lr.joblib",
    "checkpoints/TextCNN_word2vec.pt",
    "checkpoints/BiGRU_word2vec.pt",
)

def load_classifier():
    """仅加载现有权重和配置，CPU/GPU 由原预测模块选择。"""
    missing = [name for name in REQUIRED if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError("缺少项目文件：\n" + "\n".join(missing))
    from predict import SentimentClassifier
    return SentimentClassifier()


class DemoApp:
    def __init__(self, root):
        self.root = root
        self.classifier = None
        self.busy = False
        self.events = queue.Queue()
        self.root.title("IMDB 电影评论情感分类系统")
        self.root.geometry("1040x720")
        self.root.minsize(900, 640)
        self.root.configure(bg=BG)

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Model.Horizontal.TProgressbar",
                        troughcolor="#DFEAF3", background=BLUE,
                        bordercolor="#DFEAF3", lightcolor=BLUE,
                        darkcolor=BLUE, thickness=13)
        style.configure("Fusion.Horizontal.TProgressbar",
                        troughcolor="#DFEAF3", background=GREEN,
                        bordercolor="#DFEAF3", lightcolor=GREEN,
                        darkcolor=GREEN, thickness=13)

        header = tk.Frame(root, bg=NAVY, padx=28, pady=19)
        header.pack(fill="x")
        tk.Label(header, text="IMDB 电影评论情感分类系统",
                 font=(FONT, 23, "bold"), fg=WHITE, bg=NAVY).pack(anchor="w")
        tk.Label(header, text="TF-IDF + LR  /  TextCNN + Word2Vec  /  BiGRU + Word2Vec",
                 font=(FONT, 11), fg="#D3E8F8", bg=NAVY).pack(anchor="w", pady=(5, 0))

        main = tk.Frame(root, bg=BG, padx=24, pady=16)
        main.pack(fill="both", expand=True)
        main.grid_columnconfigure(0, weight=1, uniform="panels")
        main.grid_columnconfigure(1, weight=1, uniform="panels")
        main.grid_rowconfigure(0, weight=1)

        left = tk.Frame(main, bg=WHITE, padx=20, pady=18,
                        highlightbackground="#D5E3EE", highlightthickness=1)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 9))
        right = tk.Frame(main, bg=WHITE, padx=20, pady=18,
                         highlightbackground="#D5E3EE", highlightthickness=1)
        right.grid(row=0, column=1, sticky="nsew", padx=(9, 0))

        self.label(left, "输入英文电影评论", 16, NAVY, bold=True).pack(anchor="w")
        self.label(left, "仅针对英文文本进行正面 / 负面情感判断。", 10, MUTED).pack(anchor="w", pady=(5, 12))

        text_frame = tk.Frame(left, bg="#C9DCEB", padx=1, pady=1)
        text_frame.pack(fill="both", expand=True)
        self.input = tk.Text(text_frame, height=7, wrap="word",
                             font=("Consolas", 13), bg="#F8FBFE", fg=NAVY,
                             padx=12, pady=10, relief="flat", undo=True,
                             insertbackground=NAVY)
        scrollbar = ttk.Scrollbar(text_frame, command=self.input.yview)
        self.input.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self.input.pack(side="left", fill="both", expand=True)
        self.input.bind("<Control-Return>", self.on_shortcut)

        self.label(left, "课堂演示示例", 11, MUTED, bold=True).pack(anchor="w", pady=(13, 7))
        examples = tk.Frame(left, bg=WHITE)
        examples.pack(fill="x")
        for index, (name, sample) in enumerate(EXAMPLES):
            b = self.button(examples, name, lambda s=sample: self.set_example(s),
                            BG, NAVY, size=10)
            b.grid(row=index // 2, column=index % 2, sticky="ew", padx=3, pady=3)
        examples.grid_columnconfigure(0, weight=1)
        examples.grid_columnconfigure(1, weight=1)

        controls = tk.Frame(left, bg=WHITE)
        controls.pack(fill="x", pady=(15, 0))
        self.run_button = self.button(controls, "开始情感分析", self.start_prediction,
                                      BLUE, WHITE, size=13)
        self.run_button.pack(side="left", fill="x", expand=True)
        self.run_button.config(state="disabled")
        self.button(controls, "清空", self.clear, BG, NAVY).pack(side="left", padx=(8, 0))

        self.label(right, "模型预测结果", 16, NAVY, bold=True).pack(anchor="w")
        self.label(right, "下方数值均为模型给出的正面情感概率。", 10, MUTED).pack(anchor="w", pady=(5, 10))
        self.score_vars = {}
        self.bars = {}
        self.model_labels = {}
        for key, name in [
            ("LR", "TF-IDF + LR"),
            ("TextCNN", "TextCNN + Word2Vec"),
            ("BiGRU", "BiGRU + Word2Vec"),
            ("Fusion", "三模型加权融合"),
        ]:
            row = tk.Frame(right, bg=WHITE)
            row.pack(fill="x", pady=(5, 2))
            model_label = self.label(row, name, 11, NAVY, bold=(key == "Fusion"))
            model_label.pack(side="left")
            self.model_labels[key] = (model_label, name)
            value = tk.StringVar(value="—")
            self.score_vars[key] = value
            tk.Label(row, textvariable=value, font=(FONT, 12, "bold"),
                     bg=WHITE, fg=NAVY).pack(side="right")
            bar = ttk.Progressbar(right, maximum=100,
                                  style=("Fusion" if key == "Fusion" else "Model") + ".Horizontal.TProgressbar")
            bar.pack(fill="x", pady=(0, 6))
            self.bars[key] = bar

        self.formula = self.label(right, "融合权重：等待模型加载", 10, MUTED)
        self.formula.pack(anchor="w", pady=(8, 6))

        result = tk.Frame(right, bg=BG, padx=15, pady=12)
        result.pack(fill="x", pady=(4, 0))
        tk.Label(result, text="最终分类（阈值 0.50）",
                 font=(FONT, 10), bg=BG, fg=MUTED).pack(anchor="w")
        self.result_label = tk.Label(result, text="等待输入", font=(FONT, 24, "bold"),
                                     bg=BG, fg=NAVY)
        self.result_label.pack(anchor="w", pady=(3, 1))
        self.result_detail = tk.Label(result, text="—", font=(FONT, 11), bg=BG, fg=MUTED,
                                      wraplength=360, justify="left")
        self.result_detail.pack(anchor="w")

        self.status = tk.StringVar(value="正在加载模型，请稍候……")
        footer = tk.Frame(root, bg="#DEEAF4", padx=26, pady=9)
        footer.pack(fill="x")
        tk.Label(footer, textvariable=self.status, bg="#DEEAF4", fg=NAVY,
                 font=(FONT, 10)).pack(side="left")
        tk.Label(footer, text="综合课程设计 II · 自然语言处理", bg="#DEEAF4", fg=MUTED,
                 font=(FONT, 10)).pack(side="right")

        self.set_example(EXAMPLES[0][1])
        self.root.after(100, self.poll_events)
        threading.Thread(target=self.load_worker, daemon=True).start()

    @staticmethod
    def label(parent, text, size, color, bold=False):
        return tk.Label(parent, text=text, font=(FONT, size, "bold" if bold else "normal"),
                        bg=WHITE, fg=color)

    @staticmethod
    def button(parent, text, command, color, fg, size=11):
        return tk.Button(parent, text=text, command=command, font=(FONT, size, "bold"),
                         bg=color, fg=fg, activebackground=color, activeforeground=fg,
                         disabledforeground="#A5B4C0", cursor="hand2",
                         relief="flat", padx=12, pady=8, bd=0)

    def reset_result(self):
        for key in self.bars:
            self.bars[key]["value"] = 0
            self.score_vars[key].set("—")
        self.result_label.config(text="等待分析", fg=NAVY)
        self.result_detail.config(text="—")

    def set_example(self, sample):
        if self.busy:
            return
        self.input.delete("1.0", "end")
        self.input.insert("1.0", sample)
        self.reset_result()

    def clear(self):
        if not self.busy:
            self.input.delete("1.0", "end")
            self.reset_result()

    def on_shortcut(self, event):
        self.start_prediction()
        return "break"

    def load_worker(self):
        try:
            classifier = load_classifier()
            self.events.put(("loaded", classifier))
        except Exception as e:
            traceback.print_exc()
            self.events.put(("load_error", str(e)))

    def start_prediction(self):
        if self.classifier is None or self.busy:
            return
        text = self.input.get("1.0", "end-1c").strip()
        if not text or not re.search(r"[A-Za-z]", text):
            messagebox.showwarning("输入提示", "请输入包含英文单词的电影评论。")
            return
        self.busy = True
        self.input.config(state="disabled")
        self.run_button.config(state="disabled")
        self.reset_result()
        self.result_label.config(text="分析中……")
        self.status.set("正在计算三个模型的正面情感概率……")
        threading.Thread(target=self.predict_worker, args=(text,), daemon=True).start()

    def predict_worker(self, text):
        try:
            start = time.perf_counter()
            result = self.classifier.predict(text)
            self.events.put(("result", (result, time.perf_counter() - start)))
        except Exception as e:
            traceback.print_exc()
            self.events.put(("predict_error", str(e)))

    def show_result(self, result, elapsed):
        for key in self.bars:
            p = float(result[key])
            self.bars[key]["value"] = p * 100
            self.score_vars[key].set(f"{p:.2%}")
        positive = result["Sentiment"] == "Positive"
        self.result_label.config(text="Positive · 正面" if positive else "Negative · 负面",
                                 fg=GREEN if positive else RED)
        p = float(result["Fusion"])
        self.result_detail.config(text=f"融合正面概率 {p:.2%}  /  负面概率 {1-p:.2%}")
        self.status.set(f"推理完成 · 设备：{self.classifier.device} · 耗时 {elapsed:.3f} 秒")

    def poll_events(self):
        """后台线程只计算；主线程负责更新界面。"""
        try:
            while True:
                kind, data = self.events.get_nowait()
                if kind == "loaded":
                    self.classifier = data
                    weights = data.config["weights"]
                    for key, weight in zip(("LR", "TextCNN", "BiGRU"), weights):
                        label, name = self.model_labels[key]
                        label.config(text=f"{name}  ({weight:.2f})")
                    self.formula.config(text="融合： " + " + ".join(
                        f"{w:.2f}×{name}" for w, name in zip(weights, ("LR", "CNN", "GRU"))))
                    self.status.set(f"模型已加载 · 设备：{data.device}")
                    self.run_button.config(state="normal")
                elif kind == "load_error":
                    self.status.set("模型加载失败，请检查文件和 Python 环境。")
                    self.result_label.config(text="加载失败", fg=RED)
                    messagebox.showerror("模型加载失败", data)
                elif kind in ("result", "predict_error"):
                    self.busy = False
                    self.input.config(state="normal")
                    self.run_button.config(state="normal")
                    if kind == "result":
                        self.show_result(*data)
                    else:
                        self.reset_result()
                        self.status.set("预测失败，请查看错误信息。")
                        messagebox.showerror("预测失败", data)
        except queue.Empty:
            pass
        self.root.after(100, self.poll_events)


if __name__ == "__main__":
    root = tk.Tk()
    DemoApp(root)
    root.mainloop()
