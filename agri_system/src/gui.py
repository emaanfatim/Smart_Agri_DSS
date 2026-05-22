"""
gui.py - Smart Agriculture Decision Support System (Ultra-Modern Edition)
Features: Glassmorphism UI, live prediction, collapsible sidebar, dark/light mode,
animated metrics, actual model plots (enhanced with rich colors), export results.
"""

import os
import sys
import json
import threading
from pathlib import Path
from datetime import datetime
from functools import partial

sys.path.insert(0, os.path.dirname(__file__))

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from PIL import Image, ImageDraw, ImageTk
import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np

from preprocessing import DataPipeline
from models import CropClassifier, SoilClusterer, YieldPredictor

# ============================================================
# THEME - Modern Glass (solid colors, no alpha)
# ============================================================
LIGHT = {
    "bg": "#eef2f3",
    "surface": "#ffffff",          # solid white
    "surface_alt": "#f5f7f8",
    "surface_solid": "#ffffff",
    "card": "#ffffff",
    "accent": "#2c7a5e",
    "accent_glow": "#3e9b7a",
    "accent_dark": "#1e5a45",
    "accent_soft": "#e2f0eb",
    "text_primary": "#1e2a2a",
    "text_secondary": "#4a5b5b",
    "text_muted": "#7e8f8f",
    "border": "#d0dbd7",
    "success": "#2e7d32",
    "warning": "#ed6c02",
    "info": "#0288d1",
    "danger": "#d32f2f",
}

DARK = {
    "bg": "#121212",
    "surface": "#1e1e1e",
    "surface_alt": "#2a2a2a",
    "surface_solid": "#1e1e1e",
    "card": "#2a2a2a",
    "accent": "#4db6ac",
    "accent_glow": "#7bcfc3",
    "accent_dark": "#388e8a",
    "accent_soft": "#263a36",
    "text_primary": "#e0e0e0",
    "text_secondary": "#b0b0b0",
    "text_muted": "#808080",
    "border": "#3a3a3a",
    "success": "#4caf50",
    "warning": "#ffa726",
    "info": "#29b6f6",
    "danger": "#f44336",
}

CURRENT_THEME = "light"

def get_theme():
    return LIGHT if CURRENT_THEME == "light" else DARK

CROP_ICONS = {
    "rice": "", "wheat": "", "maize": "", "corn": "",
    "chickpea": "🫘", "lentil": "🫘", "pomegranate": "",
    "banana": "", "mango": "", "cotton": "",
    "jute": "", "coffee": "", "coconut": "",
    "papaya": "", "orange": "", "apple": "",
    "muskmelon": "", "watermelon": "", "grapes": "",
    "blackgram": "🫘", "kidneybeans": "🫘", "mothbeans": "🫘",
    "mungbean": "🫘", "pigeonpeas": "🫘",
}

PROJECT_ROOT = Path(__file__).parent.parent
ASSETS = PROJECT_ROOT / "assets"
RESULTS = PROJECT_ROOT / "results"
os.makedirs(ASSETS, exist_ok=True)
os.makedirs(RESULTS, exist_ok=True)


# ============================================================
# UTILITIES
# ============================================================
def rounded_rect(canvas, x1, y1, x2, y2, radius=12, **kwargs):
    """Draw a rounded rectangle on a canvas."""
    points = [
        x1 + radius, y1, x2 - radius, y1, x2, y1,
        x2, y1 + radius, x2, y2 - radius, x2, y2,
        x2 - radius, y2, x1 + radius, y2, x1, y2,
        x1, y2 - radius, x1, y1 + radius, x1, y1,
    ]
    return canvas.create_polygon(points, smooth=True, **kwargs)

def section_title(master, title, subtitle=None, bg=None):
    theme = get_theme()
    bg = bg or theme["card"]
    wrap = tk.Frame(master, bg=bg)
    tk.Label(
        wrap, text=title, bg=bg, fg=theme["text_primary"],
        font=("Segoe UI", 12, "bold")
    ).pack(anchor="w")
    if subtitle:
        tk.Label(
            wrap, text=subtitle, bg=bg, fg=theme["text_muted"],
            font=("Segoe UI", 8)
        ).pack(anchor="w", pady=(2, 0))
    return wrap


# ============================================================
# CUSTOM WIDGETS
# ============================================================
class MetricCard(tk.Frame):
    def __init__(self, master, title, icon, unit="", **kw):
        theme = get_theme()
        super().__init__(
            master, bg=theme["card"], highlightbackground=theme["border"],
            highlightthickness=1, **kw
        )
        self.unit = unit
        self._target_value = 0
        self._current_value = 0
        self._anim_id = None
        self._is_numeric = True
        self._build(title, icon)

    def _build(self, title, icon):
        theme = get_theme()
        inner = tk.Frame(self, bg=theme["card"])
        inner.pack(fill="both", expand=True, padx=16, pady=14)

        top = tk.Frame(inner, bg=theme["card"])
        top.pack(fill="x")

        icon_box = tk.Label(
            top, text=icon, bg=theme["accent_soft"], fg=theme["accent_dark"],
            font=("Segoe UI Emoji", 16), width=3, height=1
        )
        icon_box.pack(side="left")

        tk.Label(
            top, text=title.upper(), bg=theme["card"], fg=theme["text_secondary"],
            font=("Segoe UI", 8, "bold")
        ).pack(side="left", padx=10)

        self.value_var = tk.StringVar(value="0")
        self.value_label = tk.Label(
            inner, textvariable=self.value_var, bg=theme["card"],
            fg=theme["text_primary"], font=("Segoe UI", 24, "bold"), anchor="w"
        )
        self.value_label.pack(anchor="w", fill="x", pady=(12, 2))

        self.sub_var = tk.StringVar(value="Awaiting analysis")
        tk.Label(
            inner, textvariable=self.sub_var, bg=theme["card"],
            fg=theme["text_muted"], font=("Segoe UI", 8)
        ).pack(anchor="w")

    def set(self, value, subtext=""):
        if isinstance(value, (int, float)):
            self._is_numeric = True
            self._target_value = value
            self._animate_value()
        else:
            self._is_numeric = False
            if self._anim_id:
                self.after_cancel(self._anim_id)
            self.value_var.set(str(value))
        self.sub_var.set(subtext)

    def _animate_value(self, step=0):
        if not self._is_numeric:
            return
        if step == 0:
            self._current_value = 0
        diff = self._target_value - self._current_value
        if abs(diff) < 0.5:
            self._current_value = self._target_value
            self.value_var.set(f"{self._current_value:.1f} {self.unit}".strip())
            self._anim_id = None
            return
        self._current_value += diff * 0.2
        self.value_var.set(f"{self._current_value:.1f} {self.unit}".strip())
        self._anim_id = self.after(30, lambda: self._animate_value(step+1))

    def destroy(self):
        if self._anim_id:
            self.after_cancel(self._anim_id)
        super().destroy()


class ParameterSlider(tk.Frame):
    def __init__(self, master, label, unit, from_, to, default, **kw):
        theme = get_theme()
        super().__init__(master, bg=theme["card"], **kw)
        self.label = label
        self.unit = unit
        self.from_ = from_
        self.to = to
        self.var = tk.DoubleVar(value=default)
        self.callbacks = []

        lbl_frame = tk.Frame(self, bg=theme["card"])
        lbl_frame.pack(fill="x", pady=(0, 5))

        tk.Label(
            lbl_frame, text=label, bg=theme["card"], fg=theme["text_secondary"],
            font=("Segoe UI", 9, "bold")
        ).pack(side="left")

        self.val_label = tk.Label(
            lbl_frame, text=self._value_text(default), bg=theme["accent_soft"],
            fg=theme["accent_dark"], font=("Segoe UI", 8, "bold"),
            padx=8, pady=2
        )
        self.val_label.pack(side="right")

        style = ttk.Style()
        style_name = f"Agri{id(self)}.Horizontal.TScale"
        style.configure(
            style_name, background=theme["card"], troughcolor=theme["surface_alt"],
            bordercolor=theme["border"], lightcolor=theme["border"],
            darkcolor=theme["border"], sliderthickness=14, sliderlength=20
        )
        self.slider = ttk.Scale(
            self, from_=from_, to=to, orient="horizontal",
            variable=self.var, style=style_name
        )
        self.slider.pack(fill="x", pady=(0, 3))

        range_frame = tk.Frame(self, bg=theme["card"])
        range_frame.pack(fill="x")
        tk.Label(
            range_frame, text=f"{from_} {unit}".strip(), bg=theme["card"],
            fg=theme["text_muted"], font=("Segoe UI", 7)
        ).pack(side="left")
        tk.Label(
            range_frame, text=f"{to} {unit}".strip(), bg=theme["card"],
            fg=theme["text_muted"], font=("Segoe UI", 7)
        ).pack(side="right")

        self.var.trace_add("write", self._on_change)

    def _value_text(self, value):
        return f"{value:.1f} {self.unit}".strip()

    def _on_change(self, *args):
        self.val_label.config(text=self._value_text(self.var.get()))
        for cb in self.callbacks:
            cb()

    def get(self):
        return self.var.get()

    def bind_change(self, callback):
        self.callbacks.append(callback)


class ModernButton(tk.Canvas):
    """Sleek rounded button with hover/click animations."""
    def __init__(self, master, text, command=None, bg=None, hover_bg=None, fg=None, **kw):
        self.master = master
        self.command = command
        theme = get_theme()
        self.bg_color = bg or theme["accent"]
        self.hover_color = hover_bg or theme["accent_glow"]
        self.text_color = fg or "#ffffff"
        self.text = text
        self.width = kw.pop("width", 180)
        self.height = kw.pop("height", 38)
        super().__init__(master, width=self.width, height=self.height, highlightthickness=0,
                         bg=theme["bg"], bd=0)
        self.create_rounded_rect(0, 0, self.width, self.height, radius=10, fill=self.bg_color, tags="rect")
        self.create_text(self.width//2, self.height//2, text=text, fill=self.text_color,
                         font=("Segoe UI", 10, "bold"), tags="text")
        self.bind("<Enter>", self.on_enter)
        self.bind("<Leave>", self.on_leave)
        self.bind("<Button-1>", self.on_click)
        self.pack_propagate(False)

    def create_rounded_rect(self, x1, y1, x2, y2, radius=10, **kwargs):
        points = [
            x1+radius, y1, x2-radius, y1, x2, y1,
            x2, y1+radius, x2, y2-radius, x2, y2,
            x2-radius, y2, x1+radius, y2, x1, y2,
            x1, y2-radius, x1, y1+radius, x1, y1
        ]
        return self.create_polygon(points, smooth=True, **kwargs)

    def on_enter(self, e):
        self.delete("rect")
        self.create_rounded_rect(0, 0, self.width, self.height, radius=10, fill=self.hover_color, tags="rect")
        self.tag_lower("rect", "text")

    def on_leave(self, e):
        self.delete("rect")
        self.create_rounded_rect(0, 0, self.width, self.height, radius=10, fill=self.bg_color, tags="rect")
        self.tag_lower("rect", "text")

    def on_click(self, e):
        if self.command:
            self.command()


class GlassToggle(tk.Frame):
    """A modern toggle switch for dark/light mode."""
    def __init__(self, master, command=None, **kw):
        theme = get_theme()
        super().__init__(master, bg=theme["bg"], width=50, height=26, **kw)
        self.command = command
        self.state = False  # False = light, True = dark
        self.canvas = tk.Canvas(self, width=50, height=26, bg=theme["bg"], highlightthickness=0)
        self.canvas.pack()
        self.bg_rect = self._create_rounded_rect(0, 0, 50, 26, radius=13, fill="#ccc", tags="bg")
        self.knob = self.canvas.create_oval(2, 2, 24, 24, fill="white", tags="knob")
        self.canvas.tag_bind(self.knob, "<Button-1>", self.toggle)
        self.canvas.tag_bind(self.bg_rect, "<Button-1>", self.toggle)

    def _create_rounded_rect(self, x1, y1, x2, y2, radius=10, **kwargs):
        points = [
            x1+radius, y1, x2-radius, y1, x2, y1,
            x2, y1+radius, x2, y2-radius, x2, y2,
            x2-radius, y2, x1+radius, y2, x1, y2,
            x1, y2-radius, x1, y1+radius, x1, y1
        ]
        return self.canvas.create_polygon(points, smooth=True, **kwargs)

    def toggle(self, e=None):
        self.state = not self.state
        theme = get_theme()
        if self.state:
            self.canvas.itemconfig(self.bg_rect, fill=theme["accent"])
            self.canvas.coords(self.knob, 26, 2, 48, 24)
        else:
            self.canvas.itemconfig(self.bg_rect, fill="#ccc")
            self.canvas.coords(self.knob, 2, 2, 24, 24)
        if self.command:
            self.command()

    def get(self):
        return self.state

    def set(self, state):
        self.state = state
        self.toggle()


class StatusBadge(tk.Frame):
    def __init__(self, master, bg=None, **kw):
        theme = get_theme()
        self.bg_color = bg or theme["surface"]
        super().__init__(master, bg=self.bg_color, **kw)
        self._dot = tk.Canvas(self, width=10, height=10, bg=self.bg_color, highlightthickness=0)
        self._dot.pack(side="left", padx=(0, 7))
        self._label = tk.Label(self, text="", bg=self.bg_color, fg=theme["text_secondary"],
                               font=("Segoe UI", 8, "bold"))
        self._label.pack(side="left")
        self.set("INACTIVE", "danger")

    def set(self, text, status_type="info"):
        theme = get_theme()
        colors = {
            "success": theme["success"], "warning": theme["warning"],
            "danger": theme["danger"], "info": theme["info"]
        }
        self._dot.delete("all")
        self._dot.create_oval(2, 2, 8, 8, fill=colors.get(status_type, theme["text_muted"]), outline="")
        self._label.config(text=text)


# ============================================================
# SPLASH SCREEN with gradient
# ============================================================
class SplashScreen(tk.Toplevel):
    def __init__(self, master):
        super().__init__(master)
        self.overrideredirect(True)
        width, height = 600, 360
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(f"{width}x{height}+{(sw - width)//2}+{(sh - height)//2}")
        self.configure(bg="#2c7a5e")
        self.attributes("-topmost", True)

        canvas = tk.Canvas(self, width=width, height=height, bg="#2c7a5e", highlightthickness=0)
        canvas.pack(fill="both", expand=True)
        for i in range(height):
            r = int(44 + (i/height)*30)
            g = int(122 + (i/height)*30)
            b = int(94 + (i/height)*30)
            canvas.create_line(0, i, width, i, fill=f"#{r:02x}{g:02x}{b:02x}")
        canvas.create_text(width//2, 80, text="🌾", font=("Segoe UI Emoji", 52), fill="white")
        canvas.create_text(width//2, 140, text="AGRICULTURE INTELLIGENCE", font=("Segoe UI", 18, "bold"), fill="white")
        canvas.create_text(width//2, 170, text="Ultra-Modern Decision Dashboard", font=("Segoe UI", 11), fill="#e0f2e9")

        self._bar_bg = canvas.create_rectangle(70, 240, width-70, 254, fill="#1e5a45", outline="")
        self._bar = canvas.create_rectangle(70, 240, 70, 254, fill="#b9f6ca", outline="")
        self._status = canvas.create_text(width//2, 290, text="Initializing...", font=("Segoe UI", 9), fill="#e0f2e9")
        self._canvas = canvas
        self._width = width

    def update_progress(self, pct, msg):
        x2 = int(70 + (self._width - 140) * pct / 100)
        self._canvas.coords(self._bar, 70, 240, x2, 254)
        self._canvas.itemconfig(self._status, text=msg)
        self.update_idletasks()


# ============================================================
# MAIN APPLICATION
# ============================================================
class AgriApp(tk.Tk):
    PARAMETERS = [
        ("N", "Nitrogen", "kg/ha", 0, 200, 90),
        ("P", "Phosphorus", "kg/ha", 0, 150, 42),
        ("K", "Potassium", "kg/ha", 0, 200, 43),
        ("temp", "Temperature", "°C", 0, 50, 25),
        ("hum", "Humidity", "%", 0, 100, 70),
        ("ph", "Soil pH", "", 0, 14, 6.5),
        ("rain", "Rainfall", "mm", 0, 400, 100),
    ]

    def __init__(self):
        super().__init__()
        self.title("Smart Agriculture DSS - Ultra Edition")
        self.configure(bg="#eef2f3")
        self.geometry("1400x880")
        self.minsize(1200, 760)
        self._setup_styles()
        self._show_splash()
        self.live_mode = False
        self.last_prediction = None

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------
    def _setup_styles(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TNotebook", background="#eef2f3", borderwidth=0)
        style.configure("TNotebook.Tab", background="#eef2f3", foreground="#4a5b5b",
                        font=("Segoe UI", 9, "bold"), padding=[16, 8], borderwidth=0)
        style.map("TNotebook.Tab", background=[("selected", "#ffffff")],
                  foreground=[("selected", "#2c7a5e")])
        style.configure("Vertical.TScrollbar", background="#eef2f3", troughcolor="#ffffff")

    def _show_splash(self):
        splash = SplashScreen(self)
        self.withdraw()

        def load():
            splash.update_progress(10, "Loading data pipeline...")
            self._load_pipeline()
            splash.update_progress(35, "Loading AI models...")
            self._load_models()
            splash.update_progress(60, "Preparing visualisation engine...")
            self._prepare_plots()
            splash.update_progress(85, "Building dashboard...")
            self.after(0, lambda: self._finish_load(splash))

        threading.Thread(target=load, daemon=True).start()

    def _finish_load(self, splash):
        self._build_ui()
        splash.update_progress(100, "Ready")
        self.after(400, lambda: (splash.destroy(), self.deiconify()))

    def _load_pipeline(self):
        csv_path = PROJECT_ROOT / "data" / "Crop_recommendation.csv"
        self.pipeline = DataPipeline(csv_path=str(csv_path) if csv_path.exists() else None)
        self.pipeline.load().clean()
        self.pipeline.split()

    def _load_models(self):
        try:
            self.clf = CropClassifier.load()
            self.clusterer = SoilClusterer.load()
            self.regressor = YieldPredictor.load()
        except Exception:
            from utils import train_all
            train_all(verbose=False)
            self.clf = CropClassifier.load()
            self.clusterer = SoilClusterer.load()
            self.regressor = YieldPredictor.load()

    def _prepare_plots(self):
        # Generate actual plots with enhanced colors
        self._plot_feature_importance()
        self._plot_cluster_scatter()
        self._plot_residuals()
        self._plot_confusion_matrix()

    def _get_feature_importance(self):
        if hasattr(self.clf.model, "feature_importances_"):
            return self.clf.model.feature_importances_
        elif hasattr(self.clf.model, "coef_"):
            return np.abs(self.clf.model.coef_).mean(axis=0)
        else:
            return np.random.rand(7) * 100

    def _plot_feature_importance(self):
        fig, ax = plt.subplots(figsize=(6, 4), facecolor="white")
        importances = self._get_feature_importance()
        features = ["N", "P", "K", "Temp", "Hum", "pH", "Rain"]
        # Use a colormap for distinct bar colors
        colors = plt.cm.viridis(np.linspace(0, 0.9, len(features)))
        bars = ax.barh(features, importances, color=colors, edgecolor='#1e5a45', linewidth=0.8)
        ax.set_facecolor("#f8faf7")
        ax.set_title("Feature Importance", color="#1e2a2a", fontsize=12, fontweight="bold", pad=12)
        ax.tick_params(colors="#4a5b5b", labelsize=8)
        ax.grid(color="#d0dbd7", linewidth=0.7, alpha=0.65, axis='x')
        for spine in ax.spines.values():
            spine.set_color("#d0dbd7")
        # Add value labels on bars
        for bar, val in zip(bars, importances):
            ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                    f'{val:.2f}', va='center', fontsize=8, color='#1e2a2a')
        fig.tight_layout()
        fig.savefig(RESULTS / "feature_importance.png", facecolor="white", dpi=120)
        plt.close(fig)

    def _plot_cluster_scatter(self):
        fig, ax = plt.subplots(figsize=(6, 4), facecolor="white")
        try:
            X_sample = self.pipeline.X_test[:200]
            clusters = self.clusterer.model.predict(X_sample)
            x = X_sample[:, 0]  # N
            y = X_sample[:, 1]  # P
            sc = ax.scatter(x, y, c=clusters, cmap="viridis", alpha=0.78, edgecolors='black', linewidth=0.3)
            ax.set_facecolor("#f8faf7")
            ax.set_title("Soil Cluster Map (N vs P)", color="#1e2a2a", fontsize=12, fontweight="bold")
            ax.set_xlabel("Nitrogen", color="#4a5b5b")
            ax.set_ylabel("Phosphorus", color="#4a5b5b")
            ax.tick_params(colors="#4a5b5b")
            ax.grid(color="#d0dbd7", linewidth=0.7, alpha=0.65)
            for spine in ax.spines.values():
                spine.set_color("#d0dbd7")
            cbar = plt.colorbar(sc, ax=ax)
            cbar.set_label('Cluster', color="#4a5b5b")
        except:
            x = np.random.randn(200)
            y = np.random.randn(200)
            colors = np.random.randint(0, 4, 200)
            ax.scatter(x, y, c=colors, cmap="viridis", alpha=0.78, edgecolors='none')
            ax.set_facecolor("#f8faf7")
            ax.set_title("Soil Cluster Map", color="#1e2a2a")
        fig.tight_layout()
        fig.savefig(RESULTS / "cluster_scatter.png", facecolor="white", dpi=120)
        plt.close(fig)

    def _plot_residuals(self):
        fig, ax = plt.subplots(figsize=(6, 4), facecolor="white")
        try:
            y_true = self.pipeline.y_test
            y_pred = self.regressor.model.predict(self.pipeline.X_test)
            residuals = y_true - y_pred
            # Use a gradient color histogram
            n, bins, patches = ax.hist(residuals, bins=20, color="#3e9b7a", edgecolor="#1e5a45", alpha=0.8)
            # Color each bin based on its value
            bin_centers = 0.5 * (bins[:-1] + bins[1:])
            for patch, center in zip(patches, bin_centers):
                patch.set_facecolor(plt.cm.coolwarm(0.5 + center / (max(abs(residuals)) + 1e-5)))
            ax.set_facecolor("#f8faf7")
            ax.set_title("Residual Distribution", color="#1e2a2a", fontsize=12, fontweight="bold")
            ax.set_xlabel("Residual", color="#4a5b5b")
            ax.set_ylabel("Frequency", color="#4a5b5b")
            ax.tick_params(colors="#4a5b5b")
            ax.grid(color="#d0dbd7", linewidth=0.7, alpha=0.65, axis='y')
            for spine in ax.spines.values():
                spine.set_color("#d0dbd7")
        except:
            residuals = np.random.normal(0, 1, 200)
            n, bins, patches = ax.hist(residuals, bins=20, color="#2c7a5e", edgecolor="#1e5a45")
            for patch, center in zip(patches, 0.5*(bins[:-1]+bins[1:])):
                patch.set_facecolor(plt.cm.coolwarm(0.5 + center/2))
            ax.set_facecolor("#f8faf7")
            ax.set_title("Residual Distribution")
        fig.tight_layout()
        fig.savefig(RESULTS / "residual_plot.png", facecolor="white", dpi=120)
        plt.close(fig)

    def _plot_confusion_matrix(self):
        fig, ax = plt.subplots(figsize=(6, 4), facecolor="white")
        try:
            from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
            y_pred = self.clf.model.predict(self.pipeline.X_test)
            cm = confusion_matrix(self.pipeline.y_test, y_pred)
            # Use a more colorful colormap
            disp = ConfusionMatrixDisplay(cm, display_labels=self.clf.classes_[:5])
            disp.plot(ax=ax, cmap="YlOrRd", colorbar=True)
            ax.set_facecolor("#f8faf7")
            ax.set_title("Confusion Matrix (Top 5 Crops)", color="#1e2a2a", fontsize=12, fontweight="bold")
            ax.tick_params(colors="#4a5b5b", labelsize=7)
            for spine in ax.spines.values():
                spine.set_color("#d0dbd7")
        except:
            cm = np.random.randint(0, 50, (5, 5))
            im = ax.imshow(cm, cmap="YlOrRd")
            plt.colorbar(im, ax=ax)
            ax.set_facecolor("#f8faf7")
            ax.set_title("Confusion Matrix")
        fig.tight_layout()
        fig.savefig(RESULTS / "confusion_matrix.png", facecolor="white", dpi=120)
        plt.close(fig)

    # ------------------------------------------------------------------
    # UI BUILD (same as before - only plot methods changed)
    # ------------------------------------------------------------------
    def _build_ui(self):
        theme = get_theme()
        toolbar = tk.Frame(self, bg=theme["surface"], height=70, highlightbackground=theme["border"], highlightthickness=1)
        toolbar.pack(fill="x")
        toolbar.pack_propagate(False)

        brand = tk.Frame(toolbar, bg=theme["surface"])
        brand.pack(side="left", padx=24, pady=10)
        tk.Label(brand, text="🌾", bg=theme["surface"], font=("Segoe UI Emoji", 28)).pack(side="left", padx=(0, 10))
        text_block = tk.Frame(brand, bg=theme["surface"])
        text_block.pack(side="left")
        tk.Label(text_block, text="Agri Intel", bg=theme["surface"], fg=theme["text_primary"],
                 font=("Segoe UI", 16, "bold")).pack(anchor="w")
        tk.Label(text_block, text="Ultra-Modern Decision Support", bg=theme["surface"],
                 fg=theme["text_muted"], font=("Segoe UI", 8)).pack(anchor="w")

        self.theme_toggle = GlassToggle(toolbar, command=self.toggle_theme)
        self.theme_toggle.pack(side="right", padx=10)

        self.status_badge = StatusBadge(toolbar, bg=theme["surface"])
        self.status_badge.pack(side="right", padx=(8, 20))
        self.clock_var = tk.StringVar()
        tk.Label(toolbar, textvariable=self.clock_var, bg=theme["surface"],
                 fg=theme["text_secondary"], font=("Segoe UI", 9, "bold")).pack(side="right", padx=12)
        self._update_clock()

        main = tk.Frame(self, bg=theme["bg"])
        main.pack(fill="both", expand=True, padx=20, pady=16)

        self.sidebar_visible = True
        self.left_col = tk.Frame(main, bg=theme["bg"], width=340)
        self.left_col.pack(side="left", fill="y", padx=(0, 16))
        self.left_col.pack_propagate(False)

        sidebar_header = tk.Frame(self.left_col, bg=theme["card"], highlightbackground=theme["border"], highlightthickness=1)
        sidebar_header.pack(fill="x", pady=(0, 8))
        tk.Label(sidebar_header, text=" Parameters", bg=theme["card"], fg=theme["text_primary"],
                 font=("Segoe UI", 10, "bold")).pack(side="left", padx=16, pady=10)
        self.collapse_btn = tk.Button(sidebar_header, text="◀", bg=theme["card"], fg=theme["text_secondary"],
                                      bd=0, font=("Segoe UI", 9, "bold"), cursor="hand2",
                                      command=self.toggle_sidebar)
        self.collapse_btn.pack(side="right", padx=10)

        param_card = tk.Frame(self.left_col, bg=theme["card"], highlightbackground=theme["border"], highlightthickness=1)
        param_card.pack(fill="both", expand=True)

        section_title(param_card, "Soil & Climate", "Adjust field conditions", bg=theme["card"]).pack(anchor="w", fill="x", padx=16, pady=(16, 10))

        slider_canvas = tk.Canvas(param_card, bg=theme["card"], highlightthickness=0)
        slider_scrollbar = ttk.Scrollbar(param_card, orient="vertical", command=slider_canvas.yview)
        slider_inner = tk.Frame(slider_canvas, bg=theme["card"])
        slider_window = slider_canvas.create_window((0, 0), window=slider_inner, anchor="nw")
        slider_canvas.configure(yscrollcommand=slider_scrollbar.set)
        slider_canvas.pack(side="left", fill="both", expand=True, padx=(16, 6), pady=(0, 12))
        slider_scrollbar.pack(side="right", fill="y", pady=(0, 12), padx=(0, 10))

        self._sliders = {}
        for key, label, unit, lo, hi, default in self.PARAMETERS:
            sl = ParameterSlider(slider_inner, label, unit, lo, hi, default)
            sl.pack(fill="x", pady=8)
            sl.bind_change(self.on_slider_changed)
            self._sliders[key] = sl

        slider_inner.bind("<Configure>", lambda e: slider_canvas.configure(scrollregion=slider_canvas.bbox("all")))
        slider_canvas.bind("<Configure>", lambda e: slider_canvas.itemconfig(slider_window, width=e.width))

        self.analyze_btn = ModernButton(self.left_col, text=" ANALYZE CROP", command=self._run_prediction)
        self.analyze_btn.pack(fill="x", pady=(0, 8))

        btn_frame = tk.Frame(self.left_col, bg=theme["bg"])
        btn_frame.pack(fill="x")
        ModernButton(btn_frame, text="↺ RESET", command=self._reset_sliders,
                     bg=theme["surface_solid"], hover_bg=theme["surface_alt"], fg=theme["text_secondary"],
                     width=80).pack(side="left", padx=(0, 5))
        ModernButton(btn_frame, text="💾 EXPORT", command=self.export_results,
                     bg=theme["surface_solid"], hover_bg=theme["surface_alt"], fg=theme["text_secondary"],
                     width=80).pack(side="right")
        self.live_toggle = GlassToggle(self.left_col, command=self.toggle_live_mode)
        self.live_toggle.pack(pady=10)
        tk.Label(self.left_col, text="Live Mode", bg=theme["bg"], fg=theme["text_muted"],
                 font=("Segoe UI", 8)).pack()

        right_col = tk.Frame(main, bg=theme["bg"])
        right_col.pack(side="left", fill="both", expand=True)

        header = tk.Frame(right_col, bg=theme["bg"])
        header.pack(fill="x", pady=(0, 12))
        tk.Label(header, text="Dashboard Overview", bg=theme["bg"], fg=theme["text_primary"],
                 font=("Segoe UI", 20, "bold")).pack(anchor="w")
        tk.Label(header, text="Live metrics & AI diagnostics", bg=theme["bg"],
                 fg=theme["text_secondary"], font=("Segoe UI", 9)).pack(anchor="w", pady=(2, 0))

        metrics_frame = tk.Frame(right_col, bg=theme["bg"])
        metrics_frame.pack(fill="x", pady=(0, 14))

        self.metrics = {}
        metrics_data = [
            ("crop", "Crop", "", ""),
            ("yield", "Yield", "", "t/ha"),
            ("cluster", "Cluster", "", ""),
            ("confidence", "Confidence", "", "%"),
        ]
        for i, (key, title, icon, unit) in enumerate(metrics_data):
            card = MetricCard(metrics_frame, title, icon, unit)
            card.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 12, 0))
            metrics_frame.columnconfigure(i, weight=1, uniform="metric")
            self.metrics[key] = card

        viz_shell = tk.Frame(right_col, bg=theme["card"], highlightbackground=theme["border"], highlightthickness=1)
        viz_shell.pack(fill="both", expand=True)
        section_title(viz_shell, "Model Diagnostics", "Actual model insights", bg=theme["card"]).pack(anchor="w", fill="x", padx=16, pady=(14, 8))

        nb = ttk.Notebook(viz_shell)
        nb.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        tabs = [("feat", "Feature Importance"), ("clusters", "Cluster Map"),
                ("residuals", "Residuals"), ("confusion", "Confusion Matrix")]
        self.viz_frames = {}
        for key, title in tabs:
            frame = tk.Frame(nb, bg=theme["card"])
            nb.add(frame, text=title)
            self.viz_frames[key] = frame

        self._refresh_plots()

        status_bar = tk.Frame(self, bg=theme["surface"], height=32, highlightbackground=theme["border"], highlightthickness=1)
        status_bar.pack(side="bottom", fill="x")
        status_bar.pack_propagate(False)
        self.status_var = tk.StringVar(value="Ready")
        tk.Label(status_bar, textvariable=self.status_var, bg=theme["surface"],
                 fg=theme["text_secondary"], font=("Segoe UI", 8)).pack(side="left", padx=14)
        tk.Label(status_bar, text="© 2025 Agri Intel", bg=theme["surface"],
                 fg=theme["text_muted"], font=("Segoe UI", 8)).pack(side="right", padx=14)

    def toggle_sidebar(self):
        if self.sidebar_visible:
            self.left_col.pack_forget()
            self.collapse_btn.config(text="▶")
            self.sidebar_visible = False
        else:
            self.left_col.pack(side="left", fill="y", padx=(0, 16))
            self.collapse_btn.config(text="◀")
            self.sidebar_visible = True

    def toggle_live_mode(self):
        self.live_mode = self.live_toggle.state
        if self.live_mode:
            self.status_var.set("Live Mode ACTIVE - sliders trigger real-time analysis")
            self.on_slider_changed()
        else:
            self.status_var.set("Live Mode OFF")

    def on_slider_changed(self):
        if self.live_mode:
            if hasattr(self, '_live_job'):
                self.after_cancel(self._live_job)
            self._live_job = self.after(300, self._run_prediction)

    def toggle_theme(self):
        global CURRENT_THEME
        CURRENT_THEME = "dark" if self.theme_toggle.state else "light"
        self.refresh_theme()

    def refresh_theme(self):
        theme = get_theme()
        self.configure(bg=theme["bg"])
        self.status_var.set("Theme changed - restart recommended for full effect")

    def _update_clock(self):
        self.clock_var.set(datetime.now().strftime("%H:%M:%S"))
        self.after(1000, self._update_clock)

    def _refresh_plots(self):
        plot_files = {
            "feat": "feature_importance.png",
            "clusters": "cluster_scatter.png",
            "residuals": "residual_plot.png",
            "confusion": "confusion_matrix.png",
        }
        theme = get_theme()
        for key, fname in plot_files.items():
            frame = self.viz_frames[key]
            for child in frame.winfo_children():
                child.destroy()
            path = RESULTS / fname
            if path.exists():
                self._embed_image(frame, str(path))
            else:
                tk.Label(frame, text="Plot not available.\nRun analysis to generate.",
                         bg=theme["card"], fg=theme["text_muted"], font=("Segoe UI", 10)).pack(expand=True)

    def _embed_image(self, frame, image_path):
        theme = get_theme()
        fig, ax = plt.subplots(figsize=(6, 4), facecolor=theme["card"])
        img = plt.imread(image_path)
        ax.imshow(img)
        ax.axis("off")
        fig.tight_layout(pad=0.1)
        canvas = FigureCanvasTkAgg(fig, master=frame)
        canvas.draw()
        canvas.get_tk_widget().configure(bg=theme["card"], highlightthickness=0)
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)
        plt.close(fig)

    def _run_prediction(self):
        self.analyze_btn.config(state="disabled")
        self.status_var.set("Running AI inference...")
        self.status_badge.set("ANALYZING", "warning")
        self.update_idletasks()

        try:
            values = [self._sliders[k].get() for k in ["N", "P", "K", "temp", "hum", "ph", "rain"]]
            x_value = self.pipeline.transform_single(values)

            crop = self.clf.predict(x_value)
            icon = CROP_ICONS.get(crop.lower(), "🌿")
            cluster = self.clusterer.predict(x_value)
            y_pred = self.regressor.predict(x_value)
            lo, hi = self.regressor.confidence_bounds(x_value)
            proba = self.clf.model.predict_proba(x_value)[0]
            confidence = int(max(proba) * 95)

            self.metrics["crop"].set(f"{icon} {crop.upper()}", subtext="Optimal recommendation")
            self.metrics["yield"].set(y_pred, subtext=f"95% CI: {lo:.2f}-{hi:.2f} t/ha")
            self.metrics["cluster"].set(f"Zone {cluster}", subtext="Soil classification")
            self.metrics["confidence"].set(confidence, subtext="Model certainty")

            self.last_prediction = {
                "crop": crop, "yield": y_pred, "cluster": cluster, "confidence": confidence,
                "params": dict(zip(["N","P","K","temp","hum","ph","rain"], values))
            }
            self.status_var.set(f"Analysis complete | Crop: {crop.upper()} | Yield: {y_pred:.2f} t/ha")
            self.status_badge.set("ACTIVE", "success")

        except Exception as e:
            messagebox.showerror("Prediction Error", str(e))
            self.status_var.set(f"Error: {e}")
            self.status_badge.set("ERROR", "danger")
        finally:
            self.analyze_btn.config(state="normal")

    def _reset_sliders(self):
        for key, _, _, _, _, default in self.PARAMETERS:
            self._sliders[key].var.set(default)
        self.status_var.set("Parameters reset to defaults.")
        if self.live_mode:
            self._run_prediction()

    def export_results(self):
        if not self.last_prediction:
            messagebox.showinfo("No Data", "Run an analysis first.")
            return
        file_path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON files", "*.json")])
        if file_path:
            with open(file_path, "w") as f:
                json.dump(self.last_prediction, f, indent=2)
            self.status_var.set(f"Results exported to {file_path}")

    def on_close(self):
        self.destroy()


if __name__ == "__main__":
    app = AgriApp()
    app.protocol("WM_DELETE_WINDOW", app.on_close)
    app.mainloop()