#!/usr/bin/env python3
"""CobberHumANN — Stages 1 and 2: Manual adjustment and network training.

Run in the existing CobberHumANN Python environment:
    python CobberHumANN_Stage1.py
    python CobberHumANN_Stage1.py --headless

The eleven observations are Daniel and Ruth's fictional teaching data from
Chapter 14. All errors are MSE calculated on proportions, not percentages.
No gradient descent or held-out observations are used in this first activity.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path
import sys
import numpy as np

YEARS = np.arange(1897, 1948, 5)
X = (YEARS - 1897) / 50
Y = np.array([45, 40, 35, 20, 15, 20, 30, 50, 65, 70, 65]) / 100

BLUE = "#3E6990"
MAROON = "#6C1D45"
GREEN = "#184F35"
CHARCOAL = "#3D3D3D"
GRAY = "#777777"


@dataclass(frozen=True)
class Parameters:
    h1_weight: float = 1.0
    h1_bias: float = -0.40
    h2_weight: float = 1.0
    h2_bias: float = -0.60
    out_weight1: float = -5.0
    out_weight2: float = 10.0
    out_bias: float = -0.40

    def forward(self, x):
        """Return hidden-neuron outputs, output weighted input and prediction."""
        x = np.asarray(x, dtype=float)
        h1 = np.maximum(0, self.h1_weight * x + self.h1_bias)
        h2 = np.maximum(0, self.h2_weight * x + self.h2_bias)
        z = self.out_weight1 * h1 + self.out_weight2 * h2 + self.out_bias
        prediction = 1 / (1 + np.exp(-np.clip(z, -700, 700)))
        return h1, h2, z, prediction

    def predict(self, x):
        return self.forward(x)[-1]

    def mse(self):
        return float(np.mean((self.predict(X) - Y) ** 2))


INITIAL = Parameters()
START_INDEX = int(np.flatnonzero(YEARS == 1937)[0])
# Each tuple contains the label, parameter name, minimum and maximum.
CONTROL_GROUPS = (
    ("Hidden Neuron 1", BLUE, (
        ("Weight", "h1_weight", -5, 5),
        ("Bias", "h1_bias", -3, 3),
    )),
    ("Hidden Neuron 2", MAROON, (
        ("Weight", "h2_weight", -5, 5),
        ("Bias", "h2_bias", -3, 3),
    )),
    ("Output Neuron", CHARCOAL, (
        ("Weight 1", "out_weight1", -15, 15),
        ("Weight 2", "out_weight2", -15, 15),
        ("Bias", "out_bias", -6, 6),
    )),
)


@dataclass
class Activity:
    """Independent of the GUI, so activity state can be tested headlessly."""
    year_index: int = START_INDEX
    params: Parameters = INITIAL
    revealed: bool = False

    def select_year(self, index):
        self.year_index = int(index)
        self.reset()

    def reset(self):
        self.params = INITIAL
        self.revealed = False

    def adjust(self, name, value):
        self.params = replace(self.params, **{name: float(value)})

    @property
    def observed(self):
        return float(Y[self.year_index])

    @property
    def predicted(self):
        return float(self.params.predict(X[self.year_index]))



LEARNING_RATE = .05
PARAMETER_NAMES = tuple(Parameters.__dataclass_fields__)

def gradients(p):
    h1, h2, _, pred = p.forward(X)
    dz = 2 * (pred - Y) * pred * (1 - pred) / len(Y)
    d1 = dz * p.out_weight1 * (p.h1_weight * X + p.h1_bias > 0)
    d2 = dz * p.out_weight2 * (p.h2_weight * X + p.h2_bias > 0)
    return Parameters(float(d1 @ X), float(d1.sum()), float(d2 @ X),
                      float(d2.sum()), float(dz @ h1), float(dz @ h2), float(dz.sum()))

class Training:
    def __init__(self):
        self.reset()

    def reset(self):
        self.params = INITIAL
        self.epoch = 0
        self.history = [INITIAL.mse()]
        self.pending = None

    def backward(self):
        self.pending = gradients(self.params)

    def update(self):
        if self.pending is None:
            self.backward()
        self.params = Parameters(**{k: getattr(self.params, k) - LEARNING_RATE * getattr(self.pending, k) for k in PARAMETER_NAMES})
        self.pending = None
        self.epoch += 1
        self.history.append(self.params.mse())

    def train(self, n):
        for _ in range(n):
            self.backward()
            self.update()



COMPARISON_EPOCHS = 1000
COMPARISON_COLORS = (GRAY, MAROON, GREEN, "#A9823A", "#80558C")

def train_architecture(n):
    """Train independently using nested, deterministic starting parameters."""
    if n not in (1, 2, 3, 4, 5):
        raise ValueError("Choose one to five hidden neurons")
    w = np.ones(n)
    b = np.array([-.4, -.6, -.8, -.2, -.1])[:n].copy()
    v = np.array([-5., 10., -5., -5., -2.])[:n].copy()
    c = -.4

    if n == 1:
        w = np.array([1.0])
        b = np.array([0.0])
        v = np.array([1.0])

    for _ in range(COMPARISON_EPOCHS):
        z = X[:, None] * w + b
        h = np.maximum(0, z)
        pred = 1 / (1 + np.exp(-np.clip(h @ v + c, -700, 700)))
        dz = 2 * (pred - Y) * pred * (1 - pred) / len(Y)
        dh = dz[:, None] * v * (z > 0)
        w -= LEARNING_RATE * (X @ dh)
        b -= LEARNING_RATE * dh.sum(axis=0)
        v -= LEARNING_RATE * (dz @ h)
        c -= LEARNING_RATE * dz.sum()
    def predict(x):
        h = np.maximum(0, np.asarray(x)[..., None] * w + b)
        return 1 / (1 + np.exp(-np.clip(h @ v + c, -700, 700)))
    return predict, float(np.mean((predict(X) - Y)**2))


def draw_comparison(ax, results):
    ax.clear()
    years = np.linspace(YEARS[0], YEARS[-1], 501)
    for n, (predict, mse) in sorted(results.items()):
        ax.plot(years, 100 * predict((years-1897)/50), color=COMPARISON_COLORS[n-1],
                linestyle=('--', '-', '-.', ':', (0, (5, 2, 1, 2, 1, 2)))[n-1], lw=2.5, label=f"{n} hidden neuron{'s' if n != 1 else ''}")
    ax.scatter(YEARS, 100*Y, color=BLUE, s=38, zorder=5, label="Daniel and Ruth's observations")
    ax.set(xlim=(1895,1949), ylim=(0,100), xticks=YEARS[::2], yticks=np.arange(0,101,20))
    ax.set_xlabel("Midpoint year", weight='bold')
    ax.set_ylabel("Sarcastic references (%)", weight='bold')
    ax.grid(alpha=.24, linestyle='--')
    ax.legend(fontsize=10)







def draw_training_flow(ax, stage, params=INITIAL):
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    ax.clear()
    ax.set(xlim=(0, 10), ylim=(0, 4.4))
    ax.axis('off')
    value_color = GREEN if stage == 'Gradient descent' else CHARCOAL
    def node(x,y,w,h,title,color,fill,rows):
        ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=.045',facecolor=fill,edgecolor=color,linewidth=2,zorder=2))
        ax.text(x,y+h/2-.25,title,ha='center',va='center',color=color,weight='bold',fontsize=13,zorder=3)
        for i,(label,value) in enumerate(rows):
            yy=y+h/2-.65-i*.32
            ax.text(x-.10,yy,label,ha='right',va='center',weight='bold',fontsize=11,zorder=3)
            ax.text(x+.12,yy,f'{value:.4f}',ha='left',va='center',color=value_color,fontsize=11,zorder=3)
    node(4.2,2.95,2.65,1.4,'Hidden Neuron 1',BLUE,'#EDF3F7', [('Weight',params.h1_weight),('Bias',params.h1_bias)])
    node(4.2,1.15,2.65,1.4,'Hidden Neuron 2',MAROON,'#F7EDF2', [('Weight',params.h2_weight),('Bias',params.h2_bias)])
    node(8.0,2.05,3.0,1.8,'Output Neuron',CHARCOAL,'#F4F4F4', [('Weight 1',params.out_weight1),('Weight 2',params.out_weight2),('Bias',params.out_bias)])
    ax.add_patch(FancyBboxPatch((.25,1.6),1.65,.9,boxstyle='round,pad=.045',facecolor='#F4F4F4',edgecolor=GRAY,linewidth=2,zorder=2))
    ax.text(1.075,2.05,'All 11\nyears',ha='center',va='center',weight='bold',fontsize=12,zorder=3)
    for a,b in [((1.9,2.2),(2.875,2.95)),((1.9,1.9),(2.875,1.15)),((5.525,2.95),(6.5,2.35)),((5.525,1.15),(6.5,1.75))]:
        if stage == 'Backpropagation': a,b=b,a
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=16,color=MAROON if stage=='Backpropagation' else GRAY,linewidth=2))
    ax.text(5,4.15,stage,ha='center',va='center',weight='bold',color=MAROON,fontsize=15)


def setup_fonts():
    from matplotlib import rcParams, font_manager
    try:
        font_manager.findfont("Lato", fallback_to_default=False)
        rcParams["font.family"] = "Lato"
    except ValueError:
        rcParams["font.family"] = "DejaVu Sans"
    rcParams.update({"font.size": 12, "text.color": CHARCOAL,
                     "axes.labelcolor": CHARCOAL, "axes.edgecolor": CHARCOAL,
                     "xtick.color": CHARCOAL, "ytick.color": CHARCOAL})


def draw_network(ax, activity):
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Ellipse
    ax.clear()
    ax.set(xlim=(0, 10.65), ylim=(0, 3.8))
    ax.axis("off")
    p = activity.params
    x = X[activity.year_index]
    h1, h2, _, pred = p.forward(x)

    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", color=GRAY,
                                     mutation_scale=15, lw=1.8, zorder=1))

    def box(x0, y0, width, height, color, fill, heading, rows, activation, output=None):
        ax.add_patch(FancyBboxPatch((x0, y0), width, height,
                                    boxstyle="round,pad=0.045,rounding_size=0.15",
                                    edgecolor=color, facecolor=fill, linewidth=2, zorder=2))
        ax.text(x0 + width / 2, y0 + height - .23, heading, color=color,
                weight="bold", ha="center", va="center", fontsize=12, zorder=3)
        row_y = y0 + height - .53
        for row, row_color in rows:
            ax.text(x0 + width / 2, row_y, row, color=row_color,
                    ha="center", va="center", fontsize=11, zorder=3)
            row_y -= .25
        ax.text(x0 + width / 2, row_y, activation, color=color, weight="bold",
                ha="center", va="center", fontsize=11, zorder=3)
        if output is not None:
            ax.text(x0 + width / 2, row_y - .29, f"Output = {output:.2f}",
                    color=color, ha="center", va="center", fontsize=10, zorder=3)

    ax.add_patch(Ellipse((.91, 1.90), 1.48, 1.33, edgecolor=GRAY,
                         facecolor="#F4F4F4", linewidth=2, zorder=2))
    ax.text(.91, 2.07, "Scaled year", ha="center", va="center", weight="bold", fontsize=11)
    ax.text(.91, 1.72, f"{x:.2f}", ha="center", va="center", fontsize=13)
    arrow((1.55, 2.15), (2.36, 2.82))
    arrow((1.55, 1.65), (2.36, .95))
    arrow((4.7, 2.82), (5.43, 2.18))
    arrow((4.7, .95), (5.43, 1.48))
    arrow((7.86, 1.90), (8.48, 1.90))
    box(2.36, 2.03, 2.34, 1.62, BLUE, "#EDF3F7", "Hidden Neuron 1",
        [(f"Weight = {p.h1_weight:.2f}", CHARCOAL),
         (f"Bias = {p.h1_bias:.2f}", CHARCOAL)], "ReLU", h1)
    box(2.36, .15, 2.34, 1.62, MAROON, "#F7EDF2", "Hidden Neuron 2",
        [(f"Weight = {p.h2_weight:.2f}", CHARCOAL),
         (f"Bias = {p.h2_bias:.2f}", CHARCOAL)], "ReLU", h2)
    box(5.43, 1.06, 2.43, 1.68, CHARCOAL, "#F4F4F4", "Output Neuron",
        [(f"Weight 1 = {p.out_weight1:.2f}", BLUE),
         (f"Weight 2 = {p.out_weight2:.2f}", MAROON),
         (f"Bias = {p.out_bias:.2f}", CHARCOAL)], "Sigmoid")
    # The arrow points directly to the network prediction in the score column.
    for y, label, value, color in (
            (3.20, "Observed percentage", f"{100 * activity.observed:.1f}%", BLUE),
            (2.18, "Network prediction", f"{100 * pred:.1f}%", GREEN),
            (1.05, "Difference", f"{100 * abs(activity.observed - pred):.1f}", CHARCOAL),
    ):
        ax.text(9.50, y, label, color=color, ha="center", weight="bold", fontsize=11)
        ax.text(9.50, y - .35, value, color=color, ha="center", weight="bold", fontsize=17)
    ax.text(9.50, .40, "percentage points", ha="center", color=CHARCOAL, fontsize=10)


def draw_predictions(ax, activity):
    ax.clear()
    dense_years = np.linspace(YEARS[0], YEARS[-1], 501)
    scaled = (dense_years - 1897) / 50
    ax.plot(dense_years, 100 * INITIAL.predict(scaled), "--", color=GRAY,
            lw=2, label="Original network")
    ax.plot(dense_years, 100 * activity.params.predict(scaled), color=MAROON,
            lw=2.5, label="Adjusted network")
    ax.scatter(YEARS, 100 * Y, c=BLUE, s=38, zorder=4,
               label="Daniel and Ruth's observations")
    i = activity.year_index
    ax.scatter([YEARS[i]], [100 * Y[i]], facecolors="none", edgecolors=BLUE,
               linewidths=1.8, s=135, zorder=5)
    ax.set(xlim=(1895, 1949), ylim=(0, 100))
    ax.set_xticks(YEARS[::2])
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_xlabel("Midpoint year", weight="bold")
    ax.set_ylabel("Sarcastic references (%)", weight="bold")
    ax.tick_params(labelsize=11)
    ax.grid(alpha=.24, linestyle="--")
    ax.legend(loc="best", fontsize=10, frameon=True)


def run_headless():
    a = Activity()
    assert YEARS.tolist() == list(range(1897, 1948, 5))
    assert np.isclose(a.observed, .65)
    assert np.isclose(a.predicted, .401312339887548)
    assert np.isclose(INITIAL.predict(.6), .197816111441418)
    assert np.isclose(INITIAL.mse(), .024005, atol=1e-6)
    # The point-fitting exercise must genuinely demonstrate a trade-off.
    a.adjust("out_bias", .62)
    assert abs(a.predicted - .65) < .001
    assert a.params.mse() > INITIAL.mse()
    changed_mse = a.params.mse()
    a.revealed = True
    a.select_year(4)
    assert not a.revealed and a.params == INITIAL and a.observed == .15
    for _, _, controls in CONTROL_GROUPS:
        for _, param, lo, hi in controls:
            for val in (lo, hi):
                a.adjust(param, val)
                assert np.all(np.isfinite(a.params.predict(X)))
        a.reset()
    # Exercise actual Matplotlib drawing without Qt.
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    setup_fonts()
    for draw, size in [(draw_network, (10, 3.8)), (draw_predictions, (8, 3.8))]:
        fig = Figure(figsize=size, layout="constrained")
        FigureCanvasAgg(fig)
        draw(fig.add_subplot(), a)
        fig.canvas.draw()
    print(f"Original 1937 prediction: {100 * INITIAL.predict(.8):.2f}%")
    print(f"Original MSE: {INITIAL.mse():.6f}")
    print(f"Point-matching example MSE: {changed_mse:.6f}")
    t = Training()
    t.backward()
    assert t.params == INITIAL and t.epoch == 0
    t.update()
    assert t.epoch == 1 and t.history[-1] < t.history[0]
    t.train(999)
    assert t.epoch == 1000 and len(t.history) == 1001
    assert t.history[-1] < .004
    print(f"Trained MSE after 1000 epochs: {t.history[-1]:.6f}")
    t.reset()
    assert t.params == INITIAL and t.epoch == 0
    results = {n: train_architecture(n) for n in range(1,6)}
    for n, (predict, mse) in results.items():
        assert np.isfinite(mse) and np.all(np.isfinite(predict(X)))
        print(f"{n} hidden neurons: MSE {mse:.6f}")
    t.train(COMPARISON_EPOCHS)
    assert np.allclose(results[2][0](X), t.params.predict(X))
    fig = Figure(figsize=(8,6), layout="constrained")
    FigureCanvasAgg(fig)
    draw_comparison(fig.add_subplot(), results)
    fig.canvas.draw()



    fprint("PASS: predictions, adjustment, reset, year selection, graph rendering and training")
    return 0


def run_gui():
    from PyQt6 import QtCore, QtGui, QtWidgets
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from matplotlib.figure import Figure

    setup_fonts()

    class Canvas(FigureCanvasQTAgg):
        def __init__(self, width, height):
            fig = Figure(figsize=(width, height), dpi=100, layout="constrained")
            self.ax = fig.add_subplot()
            super().__init__(fig)
            self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding,
                               QtWidgets.QSizePolicy.Policy.Expanding)

    class ParameterControl(QtWidgets.QWidget):
        value_changed = QtCore.pyqtSignal(str, float)

        def __init__(self, label, key, lo, hi, color):
            super().__init__()
            self.key = key
            layout = QtWidgets.QVBoxLayout(self)
            layout.setContentsMargins(0, 3, 0, 3)
            top = QtWidgets.QHBoxLayout()
            parameter_label = QtWidgets.QLabel(label)
            parameter_label.setStyleSheet("font-weight: bold;")
            top.addWidget(parameter_label)
            top.addStretch()
            self.spin = QtWidgets.QDoubleSpinBox()
            self.spin.setRange(lo, hi)
            self.spin.setDecimals(2)
            self.spin.setReadOnly(True)
            self.spin.setButtonSymbols(QtWidgets.QAbstractSpinBox.ButtonSymbols.NoButtons)
            self.spin.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
            self.spin.setMinimumWidth(92)
            top.addWidget(self.spin)

            layout.addLayout(top)
            self.slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
            self.slider.setRange(round(lo * 100), round(hi * 100))
            self.slider.setSingleStep(5)
            self.slider.setPageStep(25)
            self.slider.setStyleSheet(f"""
                QSlider::groove:horizontal {{ height: 4px; background: #999999; }}
                QSlider::sub-page:horizontal {{ background: {color}; }}
                QSlider::add-page:horizontal {{ background: #999999; }}
                QSlider::handle:horizontal {{ background: {color}; border: 2px solid white;
                    width: 12px; margin: -5px 0; border-radius: 7px; }}
            """)
            layout.addWidget(self.slider)
            self.slider.valueChanged.connect(self.on_slider)
            self.spin.valueChanged.connect(self.on_spin)

        def on_slider(self, value):
            with QtCore.QSignalBlocker(self.spin):
                self.spin.setValue(value / 100)
            self.value_changed.emit(self.key, value / 100)

        def on_spin(self, value):
            with QtCore.QSignalBlocker(self.slider):
                self.slider.setValue(round(value * 100))
            self.value_changed.emit(self.key, value)

        def set_value(self, value):
            with QtCore.QSignalBlocker(self.spin), QtCore.QSignalBlocker(self.slider):
                self.spin.setValue(value)
                self.slider.setValue(round(value * 100))

    class ManualFitTab(QtWidgets.QWidget):
        def __init__(self):
            super().__init__()
            self.activity = Activity()
            root = QtWidgets.QHBoxLayout(self)
            root.setContentsMargins(16, 12, 16, 12)
            root.setSpacing(20)

            sidebar = QtWidgets.QWidget()
            sidebar.setMinimumWidth(300)
            sidebar.setMaximumWidth(365)
            left = QtWidgets.QVBoxLayout(sidebar)
            left.setContentsMargins(0, 0, 0, 0)
            left.setSpacing(10)
            instructions = QtWidgets.QLabel(
                "Choose a year. Adjust the weights and biases to match the observed percentage.")
            instructions.setWordWrap(True)
            left.addWidget(instructions)

            year_row = QtWidgets.QHBoxLayout()
            year_label = QtWidgets.QLabel("Midpoint year")
            year_label.setStyleSheet("color: #6C1D45; font-weight: bold; font-size: 13pt;")
            year_row.addWidget(year_label)
            self.year = QtWidgets.QComboBox()
            self.year.addItems([str(y) for y in YEARS])
            self.year.setCurrentIndex(START_INDEX)
            year_row.addWidget(self.year, 1)
            left.addLayout(year_row)
            self.year_note = QtWidgets.QLabel("")
            self.year_note.setWordWrap(True)
            left.addWidget(self.year_note)

            neuron_label = QtWidgets.QLabel("Neuron to adjust")
            neuron_label.setStyleSheet("color: #6C1D45; font-weight: bold; font-size: 13pt;")
            left.addWidget(neuron_label)
            self.selector = QtWidgets.QComboBox()
            for name, color, _ in CONTROL_GROUPS:
                self.selector.addItem(name)
                self.selector.setItemData(self.selector.count() - 1,
                                          QtGui.QColor(color), QtCore.Qt.ItemDataRole.ForegroundRole)
            self.selector.setCurrentIndex(2)
            left.addWidget(self.selector)
            self.stack = QtWidgets.QStackedWidget()
            self.controls = {}
            for name, color, definitions in CONTROL_GROUPS:
                group = QtWidgets.QWidget()
                group_layout = QtWidgets.QVBoxLayout(group)
                group_layout.setContentsMargins(0, 2, 0, 0)

                for definition in definitions:
                    ctrl = ParameterControl(*definition,
                                            {"out_weight1": BLUE, "out_weight2": MAROON}.get(definition[1], color))
                    self.controls[ctrl.key] = ctrl
                    ctrl.value_changed.connect(self.adjust)
                    group_layout.addWidget(ctrl)
                group_layout.addStretch()
                self.stack.addWidget(group)
            self.stack.setCurrentIndex(2)
            self.selector.currentIndexChanged.connect(self.stack.setCurrentIndex)
            left.addWidget(self.stack)

            self.reveal = QtWidgets.QPushButton("Reveal All Predictions")
            left.addWidget(self.reveal)
            self.reset = QtWidgets.QPushButton("Reset Network")
            left.addWidget(self.reset)
            self.fit_box = QtWidgets.QFrame()
            self.fit_box.setObjectName("fitBox")
            self.fit_box.setStyleSheet("QFrame#fitBox { border: 1px solid #B5B5B5; border-radius: 6px; }")
            fit = QtWidgets.QVBoxLayout(self.fit_box)
            fit.setContentsMargins(12, 10, 12, 10)
            heading = QtWidgets.QLabel("Overall Model Fit")
            heading.setStyleSheet("color: #6C1D45; font-weight: bold; font-size: 16px;")
            fit.addWidget(heading)
            for label, value, color in (("Original MSE", f"{INITIAL.mse():.5f}", GRAY),
                                        ("Adjusted MSE", "", MAROON)):
                row = QtWidgets.QHBoxLayout()
                row.addWidget(QtWidgets.QLabel(label))
                number = QtWidgets.QLabel(value)
                number.setStyleSheet(f"color: {color}; font-size: 16px; font-weight: bold;")
                row.addStretch()
                row.addWidget(number)
                fit.addLayout(row)
                if label == "Adjusted MSE":
                    self.mse = number
            note = QtWidgets.QLabel("Calculated on proportions. \n Lower MSE means a better overall fit.")
            note.setWordWrap(True)
            fit.addWidget(note)
            left.addWidget(self.fit_box)
            left.addStretch(1)
            root.addWidget(sidebar)

            right = QtWidgets.QVBoxLayout()
            right.setSpacing(7)
            self.network = Canvas(9, 3.4)
            self.network.setMinimumHeight(260)
            self.network.setMaximumHeight(355)
            right.addWidget(self.network, 0)
            self.result_stack = QtWidgets.QStackedWidget()
            blank = QtWidgets.QWidget()
            blank_layout = QtWidgets.QVBoxLayout(blank)
            blank_layout.addStretch()
            prompt = QtWidgets.QLabel(
                "Once you're satisfied with your prediction, reveal how the network fits all eleven observations.")
            prompt.setWordWrap(True)
            prompt.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            blank_layout.addWidget(prompt)
            blank_layout.addStretch()
            self.result_stack.addWidget(blank)
            result = QtWidgets.QWidget()
            result_layout = QtWidgets.QVBoxLayout(result)
            result_layout.setContentsMargins(0, 0, 0, 0)
            self.plot = Canvas(8, 3.4)
            self.plot.setMinimumHeight(225)
            result_layout.addWidget(self.plot, 1)
            self.result_stack.addWidget(result)
            right.addWidget(self.result_stack, 1)
            root.addLayout(right, 1)

            self.year.currentIndexChanged.connect(self.select_year)
            self.reset.clicked.connect(self.reset_activity)
            self.reveal.clicked.connect(self.reveal_all)
            self.sync_controls()
            self.refresh()

        def sync_controls(self):
            for key, control in self.controls.items():
                control.set_value(getattr(self.activity.params, key))

        def adjust(self, key, value):
            self.activity.adjust(key, value)
            self.refresh()

        def select_year(self, index):
            self.activity.select_year(index)
            self.sync_controls()
            self.refresh()

        def reset_activity(self):
            self.activity.reset()
            self.sync_controls()
            self.refresh()

        def reveal_all(self):
            self.activity.revealed = True
            self.refresh()

        def refresh(self):
            a = self.activity
            draw_network(self.network.ax, a)
            self.network.draw_idle()
            self.result_stack.setCurrentIndex(int(a.revealed))
            self.reveal.setEnabled(not a.revealed and a.params != INITIAL)
            self.fit_box.setVisible(a.revealed)
            if a.revealed:
                draw_predictions(self.plot.ax, a)
                self.plot.draw_idle()
                self.mse.setText(f"{a.params.mse():.5f}")

    class TrainingTab(QtWidgets.QWidget):
        def __init__(self):
            super().__init__()
            self.training = Training()
            self.phase = 0
            self.stage = "Ready"
            self.timer = QtCore.QTimer(self)
            self.timer.setInterval(2000)
            self.timer.timeout.connect(self.slow_step)
            root = QtWidgets.QHBoxLayout(self)
            root.setContentsMargins(16,12,16,12)
            root.setSpacing(20)
            sidebar = QtWidgets.QWidget()
            sidebar.setMinimumWidth(300)
            sidebar.setMaximumWidth(365)
            left = QtWidgets.QVBoxLayout(sidebar)
            left.setContentsMargins(0,0,0,0)
            left.setSpacing(8)
            def heading(text):
                label = QtWidgets.QLabel(text)
                label.setStyleSheet("color: #6C1D45; font-weight: bold; font-size: 13pt;")
                left.addWidget(label)
            heading("Train the network")
            note = QtWidgets.QLabel("Watch gradient descent adjust the same seven parameters using all eleven observations.")
            note.setWordWrap(True)
            left.addWidget(note)
            self.epoch_label = QtWidgets.QLabel()
            self.epoch_label.setStyleSheet("font-weight: bold; font-size: 13pt;")
            left.addWidget(self.epoch_label)
            self.loss = QtWidgets.QLabel()
            self.loss.setStyleSheet("color: #6C1D45; font-weight: bold; font-size: 16px;")
            self.one = QtWidgets.QPushButton("Train One Epoch")
            self.slow = QtWidgets.QPushButton("Run Slowly")
            left.addWidget(self.slow)
            left.addWidget(self.one)
            row = QtWidgets.QHBoxLayout()
            self.count = QtWidgets.QSpinBox()
            self.count.setRange(1, 500)
            self.count.setValue(10)
            self.count.setButtonSymbols(QtWidgets.QAbstractSpinBox.ButtonSymbols.NoButtons)
            self.batch = QtWidgets.QPushButton("Train More Epochs")
            row.addWidget(self.count)
            row.addWidget(self.batch,1)
            left.addLayout(row)
            self.reset = QtWidgets.QPushButton("Reset Network")
            left.addWidget(self.reset)
            left.addSpacing(12)
            self.fit_box = QtWidgets.QFrame()
            self.fit_box.setObjectName("fitBox")
            self.fit_box.setStyleSheet("QFrame#fitBox { border: 1px solid #B5B5B5; border-radius: 6px; }")
            fit = QtWidgets.QVBoxLayout(self.fit_box)
            fit.setContentsMargins(12, 10, 12, 10)

            fit_heading = QtWidgets.QLabel("Overall Model Fit")
            fit_heading.setStyleSheet("color: #6C1D45; font-weight: bold; font-size: 12pt;")
            fit.addWidget(fit_heading)

            original_row = QtWidgets.QHBoxLayout()
            original_label = QtWidgets.QLabel("Original MSE")
            original_label.setStyleSheet("font-size: 10pt;")
            self.original_loss = QtWidgets.QLabel()
            self.original_loss.setStyleSheet("color: #756D59; font-weight: bold; font-size: 12pt;")
            original_row.addWidget(original_label)
            original_row.addStretch()
            original_row.addWidget(self.original_loss)
            fit.addLayout(original_row)

            current_row = QtWidgets.QHBoxLayout()
            current_label = QtWidgets.QLabel("Current MSE")
            current_label.setStyleSheet("font-size: 10pt;")
            self.loss.setStyleSheet("color: #6C1D45; font-weight: bold; font-size: 12pt;")
            current_row.addWidget(current_label)
            current_row.addStretch()
            current_row.addWidget(self.loss)
            fit.addLayout(current_row)

            fit_note = QtWidgets.QLabel("Calculated on proportions.\nLower MSE means a better overall fit.")
            fit_note.setWordWrap(True)
            fit_note.setStyleSheet("font-size: 10pt;")
            fit.addWidget(fit_note)

            left.addWidget(self.fit_box)
            left.addSpacing(16)
            heading("Graph to display")
            self.view = QtWidgets.QComboBox()
            self.view.addItems(["Model Fit", "Training Progress"])
            left.addWidget(self.view)
            left.addStretch()
            root.addWidget(sidebar)
            right = QtWidgets.QVBoxLayout()
            self.flow = Canvas(9,3.3)
            self.flow.setMinimumHeight(260)
            self.flow.setMaximumHeight(330)
            right.addWidget(self.flow)
            self.plot = Canvas(8,3.4)
            right.addWidget(self.plot,1)
            root.addLayout(right,1)
            self.one.clicked.connect(lambda: self.fast_train(1))
            self.batch.clicked.connect(lambda: self.fast_train(self.count.value()))
            self.slow.clicked.connect(self.toggle_slow)
            self.reset.clicked.connect(self.reset_training)
            self.view.currentIndexChanged.connect(self.redraw)
            self.refresh()

        def toggle_slow(self):
            if self.timer.isActive():
                self.timer.stop()
                self.slow.setText("Resume Slowly")
            else:
                self.timer.start()
                self.slow.setText("Pause")
                self.slow_step()
            self.update_controls()

        def update_controls(self):
            ready = not self.timer.isActive() and self.phase == 0
            self.one.setEnabled(ready)
            self.batch.setEnabled(ready)
            self.count.setEnabled(ready)
            self.reset.setEnabled(self.training.epoch > 0 or self.phase != 0)

        def slow_step(self):
            if self.phase == 0:
                self.stage = "Forward pass"
                self.phase = 1
            elif self.phase == 1:
                self.training.backward()
                self.stage = "Backpropagation"
                self.phase = 2
            else:
                self.training.update()
                self.stage = "Gradient descent"
                self.phase = 0
            self.refresh()

        def fast_train(self,n):
            self.training.train(n)
            self.stage = "Training complete"
            self.refresh()

        def reset_training(self):
            self.timer.stop()
            self.training.reset()
            self.phase = 0
            self.stage = "Ready"
            self.slow.setText("Run Slowly")
            self.refresh()

        def refresh(self):
            t = self.training
            self.epoch_label.setText(f"Completed Epochs: {t.epoch}")
            self.original_loss.setText(f"{t.history[0]:.5f}")
            self.loss.setText(f"{t.history[-1]:.5f}")
            draw_training_flow(self.flow.ax,self.stage,t.params)
            self.flow.draw_idle()
            self.update_controls()
            self.redraw()

        def redraw(self,*args):
            ax = self.plot.ax
            ax.clear()
            t = self.training
            view = self.view.currentIndex()
            if view == 0:
                years = np.linspace(YEARS[0],YEARS[-1],501)
                x = (years-1897)/50
                ax.plot(years, 100 * INITIAL.predict(x), '--', color=GRAY, lw=2, label="Original network")
                ax.plot(years,100*t.params.predict(x),color=MAROON,lw=2.5,label="Current network")
                ax.scatter(YEARS,100*Y,color=BLUE,s=38,zorder=4,label="Daniel and Ruth's observations")
                ax.set(xlim=(1895,1949),ylim=(0,100),xticks=YEARS[::2],yticks=np.arange(0,101,20))
                ax.set_xlabel("Midpoint year",weight='bold')
                ax.set_ylabel("Sarcastic references (%)",weight='bold')
                ax.legend(fontsize=10)
            elif view == 1:
                ax.plot(range(len(t.history)),t.history,color=MAROON,lw=2)
                ax.scatter([t.epoch],[t.history[-1]],color=MAROON,s=30)
                ax.set(xlim=(0,max(10,t.epoch)),ylim=(0,INITIAL.mse()*1.1))
                ax.set_xlabel("Completed epochs",weight='bold')
                ax.set_ylabel("MSE",weight='bold')
            ax.grid(alpha=.24,linestyle='--')
            self.plot.draw_idle()

    class ArchitectureTab(QtWidgets.QWidget):
        def __init__(self):
            super().__init__()
            self.results = {}
            root = QtWidgets.QHBoxLayout(self)
            root.setContentsMargins(16,12,16,12)
            root.setSpacing(20)
            sidebar = QtWidgets.QWidget()
            sidebar.setMinimumWidth(300)
            sidebar.setMaximumWidth(365)
            left = QtWidgets.QVBoxLayout(sidebar)
            left.setContentsMargins(0,0,0,0)
            left.setSpacing(8)
            heading = QtWidgets.QLabel("Hidden neurons")
            heading.setStyleSheet("color: #6C1D45; font-weight: bold; font-size: 13pt;")
            left.addWidget(heading)
            self.count = QtWidgets.QComboBox()
            self.count.addItems([str(n) for n in range(1, 6)])
            left.addWidget(self.count)
            note = QtWidgets.QLabel("Train each network for 1,000 epochs using the same eleven observations. Compare the fitted curves and MSE values.")
            note.setWordWrap(True)
            left.addWidget(note)
            self.train_button = QtWidgets.QPushButton("Train Network")
            left.addWidget(self.train_button)
            self.reset = QtWidgets.QPushButton("Reset Comparison")
            left.addWidget(self.reset)
            left.addSpacing(12)
            frame = QtWidgets.QFrame()
            frame.setObjectName("comparisonBox")
            frame.setStyleSheet("QFrame#comparisonBox { border: 1px solid #B5B5B5; border-radius: 6px; }")
            fit = QtWidgets.QVBoxLayout(frame)
            fit.setContentsMargins(12,10,12,10)
            title = QtWidgets.QLabel("Overall Model Fit")
            title.setStyleSheet("color: #6C1D45; font-weight: bold; font-size: 12pt;")
            fit.addWidget(title)

            self.values = {}
            self.radios = {}
            self.values = {}
            for n in range(1, 6):
                row = QtWidgets.QHBoxLayout()
                label = QtWidgets.QLabel(f"{n} hidden neuron{'s' if n != 1 else ''}")
                label.setStyleSheet(f"color: {COMPARISON_COLORS[n-1]}; font-weight: bold; font-size: 11pt;")
                row.addWidget(label)
                row.addStretch()
                value = QtWidgets.QLabel("—")
                value.setStyleSheet(f"color: {COMPARISON_COLORS[n - 1]}; font-weight: bold; font-size: 12pt;")
                row.addWidget(value)
                fit.addLayout(row)
                self.values[n] = value


            note = QtWidgets.QLabel("Calculated on proportions.\nLower MSE means a better overall fit.")
            note.setWordWrap(True)
            fit.addWidget(note)
            left.addWidget(frame)
            left.addStretch()
            root.addWidget(sidebar)
            self.plot = Canvas(8,6)
            root.addWidget(self.plot,1)
            self.train_button.clicked.connect(self.train_selected)
            self.reset.clicked.connect(self.clear_results)
            self.count.currentIndexChanged.connect(self.refresh)

            self.refresh()

        def train_selected(self):
            n = self.count.currentIndex() + 1
            self.results[n] = train_architecture(n)
            self.refresh()

        def clear_results(self):
            self.results.clear()
            self.count.setCurrentIndex(0)
            self.refresh()

        def refresh(self, *args):
            for n, label in self.values.items():
                label.setText(f"{self.results[n][1]:.5f}" if n in self.results else "—")
            self.train_button.setEnabled(self.count.currentIndex() + 1 not in self.results)
            self.reset.setEnabled(bool(self.results))
            draw_comparison(self.plot.ax, self.results)
            self.plot.draw_idle()





    app = QtWidgets.QApplication(sys.argv)

    # Reuse the installed Cobber styling if the shared module is available.
    parent_dir = str(Path(__file__).resolve().parent.parent)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)
    try:
        from cobber_hum_branding import apply_app_stylesheet
    except ModuleNotFoundError as exc:
        if exc.name != "cobber_hum_branding":
            raise
        app.setStyleSheet("""
            QMainWindow, QWidget { background-color: #FFFFFF; color: #3D3D3D; }
            QPushButton { background-color: #F5F5F5; border: 1px solid #AAAAAA;
                border-radius: 5px; padding: 7px; }
            QPushButton:hover { background-color: #E9EDF0; }
            QPushButton:disabled { color: #888888; }
            QComboBox, QDoubleSpinBox { padding: 4px; background-color: white; }
        """)
    else:
        apply_app_stylesheet(app)

    win = QtWidgets.QMainWindow()
    win.setWindowTitle("CobberHumANN")
    tabs = QtWidgets.QTabWidget()
    tabs.addTab(ManualFitTab(), "Adjusting a Network by Hand")
    tabs.addTab(TrainingTab(), "Training the Network")
    tabs.addTab(ArchitectureTab(), "How Many Neurons?")
    win.setCentralWidget(tabs)

    win.setFont(QtGui.QFont("Lato", 10))

    tabs.tabBar().setStyleSheet("""
        QTabBar::tab {
            font-size: 11pt;
            font-weight: bold;
        }
        QTabBar::tab:selected {
            font-weight: bold;
        }
    """)

    for button in win.findChildren(QtWidgets.QPushButton):
        button.setStyleSheet("""
            QPushButton {
                background-color: #6c1d45;
                color: #ffffff;
                font: bold 12pt "Lato";
                border: 1px solid #4f1533;
                border-radius: 4px;
                padding: 6px 10px;
            }
            QPushButton:hover {
                background-color: #7d2553;
            }
            QPushButton:pressed {
                background-color: #501532;
            }
            QPushButton:disabled {
                background-color: #A0A0A0;
                color: #000000;
                border: 1px solid #999999;
            }
        """)

        font = QtGui.QFont("Lato", 12)
        font.setBold(True)
        button.setFont(font)

    win.resize(1280, 800)
    win.show()
    return app.exec()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    return run_headless() if args.headless else run_gui()


if __name__ == "__main__":
    raise SystemExit(main())
