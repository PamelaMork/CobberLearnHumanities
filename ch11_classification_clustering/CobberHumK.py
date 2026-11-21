#!/usr/bin/env python3
"""
CobberHumK -- Clustering and Classification: Countries as Points in Human
Development Space.  Companion app for Chapter 11 ("Classification and
Clustering") of *Foundations of Machine Learning in the Humanities*.

Two tabs:
  * "K-means Step-by-Step": initialize centroids, assign countries, move
    centroids, run one iteration, or run to convergence -- watching the
    algorithm work on a 2-D PCA projection of standardized indicators.
  * "KNN": treat one country as unknown, find its k nearest neighbors, and
    predict its income group or region by neighbor vote (with a leave-one-out
    accuracy check).

Stack: PyQt6 + numpy + matplotlib (Qt backend) + argparse.
Data:  wdi_human_development.csv (illustrative, synthetic; see header line).

Run the GUI:
    python CobberHumK.py
Headless self-test (no display required):
    python CobberHumK.py --headless
"""

import argparse
import csv
import os
import sys

import numpy as np
try:
    from cobber_hum_branding import apply_app_stylesheet
except ModuleNotFoundError:  # standalone run from this application folder
    import sys as _cobber_sys
    from pathlib import Path as _CobberPath
    _cobber_root = str(_CobberPath(__file__).resolve().parents[1])
    if _cobber_root not in _cobber_sys.path:
        _cobber_sys.path.insert(0, _cobber_root)
    from cobber_hum_branding import apply_app_stylesheet

DEFAULT_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "wdi_human_development.csv")

# The twelve numeric indicators in the curated dataset.
FEATURE_COLUMNS = [
    "female_adult_literacy", "female_youth_literacy", "female_primary_enrollment",
    "female_secondary_enrollment", "female_tertiary_enrollment",
    "gender_parity_prim_sec", "life_expectancy", "maternal_mortality",
    "fertility_rate", "gdp_per_capita", "internet_access",
    "female_labor_force_participation",
]


# --------------------------------------------------------------------------- #
# Data + math (no GUI dependencies, so this part is testable on its own)       #
# --------------------------------------------------------------------------- #
def load_dataset(path=DEFAULT_DATA):
    """Return (names, region, income, X, feature_names). Lines starting with
    '#' are treated as comments and skipped."""
    names, region, income, rows = [], [], [], []
    with open(path, newline="", encoding="utf-8") as f:
        lines = [ln for ln in f if not ln.lstrip().startswith("#")]
    reader = csv.DictReader(lines)
    for r in reader:
        names.append(r["country"])
        region.append(r["region"])
        income.append(r["income_group"])
        rows.append([float(r[c]) for c in FEATURE_COLUMNS])
    X = np.asarray(rows, dtype=float)
    return names, region, income, X, list(FEATURE_COLUMNS)


def standardize(X):
    """Z-score each column so no large-unit feature dominates the distance."""
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    return (X - mu) / sd


def pca_2d(Xs):
    """Project standardized data to 2-D via SVD (a simplified view of the
    higher-dimensional feature space)."""
    Xc = Xs - Xs.mean(axis=0)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ Vt[:2].T


def euclidean(a, B):
    """Distance from one point a to every row of B."""
    return np.sqrt(((B - a) ** 2).sum(axis=1))


class KMeansStepper:
    """K-means you can step through by hand."""

    def __init__(self, X, k=4, seed=0):
        self.X = X
        self.k = k
        self.seed = seed
        self.centroids = None
        self.labels = None
        self.iteration = 0

    def initialize(self):
        rng = np.random.default_rng(self.seed)
        idx = rng.choice(len(self.X), size=self.k, replace=False)
        self.centroids = self.X[idx].copy()
        self.labels = None
        self.iteration = 0
        return idx  # which rows became the initial centroids

    def assign(self):
        d = np.stack([euclidean(c, self.X) for c in self.centroids], axis=1)
        self.labels = d.argmin(axis=1)
        return self.labels

    def move(self):
        moved = 0.0
        for j in range(self.k):
            members = self.X[self.labels == j]
            if len(members):
                new = members.mean(axis=0)
                moved = max(moved, float(np.sqrt(((new - self.centroids[j]) ** 2).sum())))
                self.centroids[j] = new
        self.iteration += 1
        return moved

    def one_iteration(self):
        self.assign()
        return self.move()

    def run_to_convergence(self, tol=1e-4, max_iter=100):
        for _ in range(max_iter):
            if self.one_iteration() < tol:
                break
        self.assign()
        return self.iteration

    def inertia(self):
        if self.labels is None:
            self.assign()
        total = 0.0
        for j in range(self.k):
            members = self.X[self.labels == j]
            if len(members):
                total += float(((members - self.centroids[j]) ** 2).sum())
        return total


def knn_predict(Xs, labels, idx, k=7):
    """Leave-one-out prediction for the country at row idx."""
    labels = np.asarray(labels)
    d = euclidean(Xs[idx], Xs)
    d[idx] = np.inf  # hide the country's own row
    nn = np.argsort(d)[:k]
    vals, counts = np.unique(labels[nn], return_counts=True)
    pred = vals[counts.argmax()]
    votes = dict(zip(vals.tolist(), counts.tolist()))
    return pred, nn, votes, d


def knn_loo_accuracy(Xs, labels, k=7):
    labels = np.asarray(labels)
    correct = sum(knn_predict(Xs, labels, i, k)[0] == labels[i]
                  for i in range(len(labels)))
    return correct / len(labels)


# --------------------------------------------------------------------------- #
# Headless self-test                                                          #
# --------------------------------------------------------------------------- #
def run_headless(data, seed):
    names, region, income, X, feats = load_dataset(data)
    Xs = standardize(X)
    print(f"Loaded {len(names)} countries x {len(feats)} indicators from "
          f"{os.path.basename(data)}")
    for k in (2, 3, 4, 5, 6):
        km = KMeansStepper(Xs, k=k, seed=seed)
        km.initialize()
        iters = km.run_to_convergence()
        print(f"  K-means k={k}: inertia={km.inertia():8.2f}  iterations={iters}")
    print("KNN leave-one-out accuracy (income group):")
    for k in (1, 3, 5, 7, 11, 15):
        print(f"  k={k:2d}: {knn_loo_accuracy(Xs, income, k):.3f}")
    print("KNN leave-one-out accuracy (region), k=7: "
          f"{knn_loo_accuracy(Xs, region, 7):.3f}")
    print("Self-test OK.")


# --------------------------------------------------------------------------- #
# GUI (imports PyQt6 / matplotlib lazily so the self-test needs only numpy)    #
# --------------------------------------------------------------------------- #
def run_gui(data, seed):
    import matplotlib
    matplotlib.use("QtAgg")
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as Canvas
    from matplotlib.figure import Figure
    from PyQt6 import QtWidgets, QtCore

    names, region, income, X, feats = load_dataset(data)

    class KMeansTab(QtWidgets.QWidget):
        def __init__(self):
            super().__init__()
            self.selected = list(range(len(feats)))
            self.km = None
            lay = QtWidgets.QHBoxLayout(self)
            controls = QtWidgets.QVBoxLayout()

            controls.addWidget(QtWidgets.QLabel("<b>K-means Step-by-Step</b>"))
            row = QtWidgets.QHBoxLayout()
            row.addWidget(QtWidgets.QLabel("k:"))
            self.kspin = QtWidgets.QSpinBox(); self.kspin.setRange(2, 8); self.kspin.setValue(4)
            row.addWidget(self.kspin)
            row.addWidget(QtWidgets.QLabel("seed:"))
            self.seedspin = QtWidgets.QSpinBox(); self.seedspin.setRange(0, 9999); self.seedspin.setValue(seed)
            row.addWidget(self.seedspin)
            controls.addLayout(row)

            controls.addWidget(QtWidgets.QLabel("Features:"))
            self.checks = []
            box = QtWidgets.QVBoxLayout()
            for i, name in enumerate(feats):
                cb = QtWidgets.QCheckBox(name); cb.setChecked(True)
                cb.stateChanged.connect(self._features_changed)
                self.checks.append(cb); box.addWidget(cb)
            controls.addLayout(box)

            for label, slot in [("Initialize Centroids", self.do_init),
                                 ("Assign Countries", self.do_assign),
                                 ("Move Centroids", self.do_move),
                                 ("Run One Iteration", self.do_iter),
                                 ("Run to Convergence", self.do_converge)]:
                b = QtWidgets.QPushButton(label); b.clicked.connect(slot)
                controls.addWidget(b)

            self.status = QtWidgets.QLabel("Initialize to begin.")
            self.status.setWordWrap(True)
            controls.addWidget(self.status)
            controls.addStretch(1)
            lay.addLayout(controls, 0)

            self.fig = Figure(figsize=(6, 5)); self.canvas = Canvas(self.fig)
            self.ax = self.fig.add_subplot(111)
            lay.addWidget(self.canvas, 1)
            self._features_changed()

        def _Xs(self):
            cols = [i for i, cb in enumerate(self.checks) if cb.isChecked()]
            if len(cols) < 2:
                cols = list(range(len(feats)))
            self.selected = cols
            return standardize(X[:, cols])

        def _features_changed(self, *_):
            self.coords = pca_2d(self._Xs())
            self.km = None
            self.draw()

        def do_init(self):
            self.km = KMeansStepper(self._Xs(), k=self.kspin.value(), seed=self.seedspin.value())
            idx = self.km.initialize()
            self.status.setText("Initial centroids = " + ", ".join(names[i] for i in idx))
            self.draw()

        def _need(self):
            if self.km is None:
                self.do_init()

        def do_assign(self):
            self._need(); self.km.assign()
            self.status.setText(f"Assigned. Inertia = {self.km.inertia():.2f}")
            self.draw()

        def do_move(self):
            self._need()
            if self.km.labels is None:
                self.km.assign()
            moved = self.km.move(); self.km.assign()
            self.status.setText(f"Moved centroids (max shift {moved:.3f}). "
                                f"Iteration {self.km.iteration}, inertia {self.km.inertia():.2f}")
            self.draw()

        def do_iter(self):
            self._need(); self.km.one_iteration(); self.km.assign()
            self.status.setText(f"Iteration {self.km.iteration}. Inertia {self.km.inertia():.2f}")
            self.draw()

        def do_converge(self):
            self._need(); n = self.km.run_to_convergence()
            self.status.setText(f"Converged in {n} iterations. Inertia {self.km.inertia():.2f}")
            self.draw()

        def draw(self):
            self.ax.clear()
            P = self.coords
            if self.km is None or self.km.labels is None:
                self.ax.scatter(P[:, 0], P[:, 1], c="lightgray", edgecolor="k", s=40)
            else:
                self.ax.scatter(P[:, 0], P[:, 1], c=self.km.labels, cmap="tab10",
                                edgecolor="k", s=40)
                # centroids drawn in the same 2-D projection
                Xs = self._Xs()
                cen = self.km.centroids - Xs.mean(axis=0)
                _, _, Vt = np.linalg.svd(Xs - Xs.mean(axis=0), full_matrices=False)
                cen2 = cen @ Vt[:2].T
                self.ax.scatter(cen2[:, 0], cen2[:, 1], c="black", marker="X", s=220,
                                edgecolor="white", linewidth=1.5, label="centroids")
                self.ax.legend(loc="best", fontsize=8)
            self.ax.set_title("Countries in a 2-D projection of standardized indicators")
            self.ax.set_xlabel("PC 1"); self.ax.set_ylabel("PC 2")
            self.fig.tight_layout(); self.canvas.draw()

    class KNNTab(QtWidgets.QWidget):
        def __init__(self):
            super().__init__()
            self.Xs=standardize(X); self.coords=pca_2d(self.Xs)
            self.show_known=False; self.show_neighbors=False; self.prediction_done=False; self.nn=np.array([],dtype=int); self.pred=None; self.votes={}
            lay=QtWidgets.QHBoxLayout(self)
            controls=QtWidgets.QWidget(); controls.setMinimumWidth(300); controls.setMaximumWidth(370); cl=QtWidgets.QVBoxLayout(controls); cl.setContentsMargins(0,0,0,0)
            h=QtWidgets.QLabel('K-Nearest Neighbors'); h.setProperty('heading',True); cl.addWidget(h)
            expl=QtWidgets.QLabel(
                'Treat one country as unknown. KNN does not learn a formula: it looks at nearby known cases in the standardized feature space and lets those neighbors vote.'
            ); expl.setWordWrap(True); cl.addWidget(expl)
            form=QtWidgets.QFormLayout(); self.combo=QtWidgets.QComboBox(); self.combo.addItems(names); self.kspin=QtWidgets.QSpinBox(); self.kspin.setRange(1,25); self.kspin.setValue(7)
            self.label_combo=QtWidgets.QComboBox(); self.label_combo.addItems(['income group','region'])
            form.addRow('Country to hide:',self.combo); form.addRow('Neighbors (k):',self.kspin); form.addRow('Predict:',self.label_combo); cl.addLayout(form)
            self.place_btn=QtWidgets.QPushButton('1. Place Known Countries'); self.find_btn=QtWidgets.QPushButton('2. Find Nearest Neighbors'); self.predict_btn=QtWidgets.QPushButton('3. Predict Label'); self.full_btn=QtWidgets.QPushButton('Run Full Algorithm')
            self.find_btn.setEnabled(False); self.predict_btn.setEnabled(False)
            for b in (self.place_btn,self.find_btn,self.predict_btn,self.full_btn): cl.addWidget(b)
            self.acc_btn=QtWidgets.QPushButton('Check Leave-One-Out Accuracy'); cl.addWidget(self.acc_btn)
            self.panel=QtWidgets.QTextEdit(); self.panel.setReadOnly(True); self.panel.setMinimumHeight(220); cl.addWidget(self.panel); cl.addStretch(1)
            plotbox=QtWidgets.QGroupBox('Countries in Human-Development Feature Space'); pl=QtWidgets.QVBoxLayout(plotbox); self.fig=Figure(figsize=(7,5)); self.canvas=Canvas(self.fig); self.ax=self.fig.add_subplot(111); pl.addWidget(self.canvas)
            lay.addWidget(controls,2); lay.addWidget(plotbox,5)
            self.combo.currentIndexChanged.connect(self.reset); self.kspin.valueChanged.connect(self.reset); self.label_combo.currentIndexChanged.connect(self.reset)
            self.place_btn.clicked.connect(self.place_known); self.find_btn.clicked.connect(self.find_neighbors); self.predict_btn.clicked.connect(self.predict_label); self.full_btn.clicked.connect(self.run_full); self.acc_btn.clicked.connect(self.accuracy)
            self.reset()

        def _labels(self): return income if self.label_combo.currentText()=='income group' else region
        def reset(self,*_):
            self.show_known=False; self.show_neighbors=False; self.prediction_done=False; self.nn=np.array([],dtype=int); self.pred=None; self.votes={}
            self.find_btn.setEnabled(False); self.predict_btn.setEnabled(False)
            self.panel.setHtml(
                f'<b>{names[self.combo.currentIndex()]}</b> will be treated as unknown.<br><br>'
                'Start by placing the other countries. The hidden country is marked with an X, but its true label is not shown.'
            ); self.draw()
        def place_known(self):
            self.show_known=True; self.show_neighbors=False; self.prediction_done=False; self.find_btn.setEnabled(True); self.predict_btn.setEnabled(False)
            self.panel.setHtml('Known countries are now visible. KNN will measure distance in the <b>full standardized indicator space</b>; the 2-D plot is only a projection for us to inspect.<br><br>Next, find the nearest neighbors.')
            self.draw()
        def find_neighbors(self):
            self.show_known=True; self.show_neighbors=True; self.prediction_done=False
            idx=self.combo.currentIndex(); k=self.kspin.value(); self.pred,self.nn,self.votes,_=knn_predict(self.Xs,self._labels(),idx,k)
            self.predict_btn.setEnabled(True)
            nearest='<br>'.join(f'&nbsp;&nbsp;{names[j]}' for j in self.nn)
            self.panel.setHtml(f'<b>{k} nearest neighbors</b><br>{nearest}<br><br>Look at the neighbors before asking them to vote. What label do you expect?')
            self.draw()
        def predict_label(self):
            if not self.show_neighbors:self.find_neighbors()
            self.prediction_done=True; idx=self.combo.currentIndex(); actual=self._labels()[idx]
            votes=', '.join(f'{v}: {c}' for v,c in sorted(self.votes.items(),key=lambda kv:-kv[1]))
            match='yes' if self.pred==actual else 'no'
            self.panel.setHtml(
                f'<b>Prediction for {names[idx]}:</b> {self.pred}<br>'
                f'Neighbor votes: {votes}<br><br>'
                f'True label (now revealed): <b>{actual}</b><br>Prediction correct? <b>{match}</b><br><br>'
                'If the vote surprised you, change k and repeat. Ask whether the disagreement reflects the method, the feature space, or the category itself.'
            ); self.draw()
        def run_full(self): self.place_known(); self.find_neighbors(); self.predict_label()
        def accuracy(self):
            k=self.kspin.value(); score=knn_loo_accuracy(self.Xs,self._labels(),k)
            self.panel.append(f'<br><b>Leave-one-out accuracy for k={k}: {score:.3f}</b><br>This evaluates repeated prediction, not whether the category is humanistically meaningful.')
        def draw(self):
            self.ax.clear(); P=self.coords; idx=self.combo.currentIndex(); known=np.arange(len(names))!=idx
            if self.show_known:
                labels=np.asarray(self._labels()); unique=sorted(set(labels)); cmap={lab:i for i,lab in enumerate(unique)}; vals=[cmap[labels[i]] for i in range(len(labels)) if known[i]]
                self.ax.scatter(P[known,0],P[known,1],c=vals,cmap='tab10',edgecolor='k',s=42,alpha=.8,label='known countries')
            else:
                self.ax.text(.5,.53,'Known countries are hidden',ha='center',va='center',transform=self.ax.transAxes,fontsize=12)
            self.ax.scatter([P[idx,0]],[P[idx,1]],c='black',marker='X',s=180,label='unknown country',zorder=6)
            if self.show_neighbors and len(self.nn):
                self.ax.scatter(P[self.nn,0],P[self.nn,1],facecolors='none',edgecolors='#3E6990',s=210,linewidth=2,label='nearest neighbors',zorder=7)
            if self.prediction_done:
                self.ax.annotate(f'predicted: {self.pred}',(P[idx,0],P[idx,1]),xytext=(10,12),textcoords='offset points',fontsize=9,bbox=dict(facecolor='white',alpha=.85,edgecolor='#6C1D45'))
            self.ax.set_title('A 2-D view of a higher-dimensional distance calculation'); self.ax.set_xlabel('PC 1'); self.ax.set_ylabel('PC 2'); self.ax.grid(alpha=.25); self.ax.legend(loc='best',fontsize=8)
            self.fig.tight_layout(); self.canvas.draw()

    app = QtWidgets.QApplication(sys.argv)
    apply_app_stylesheet(app)
    win = QtWidgets.QMainWindow()
    win.setWindowTitle("CobberHumK -- Clustering and Classification")
    tabs = QtWidgets.QTabWidget()
    tabs.addTab(KMeansTab(), "K-means Step-by-Step")
    tabs.addTab(KNNTab(), "KNN")
    win.setCentralWidget(tabs); win.resize(1040, 680); win.show()
    sys.exit(app.exec())


def main():
    p = argparse.ArgumentParser(description="CobberHumK: K-means and KNN on human-development data.")
    p.add_argument("--data", default=DEFAULT_DATA, help="path to the WDI-style CSV")
    p.add_argument("--seed", type=int, default=0, help="random seed for K-means initialization")
    p.add_argument("--headless", action="store_true", help="run a self-test without opening the GUI")
    args = p.parse_args()
    if args.headless:
        run_headless(args.data, args.seed)
    else:
        run_gui(args.data, args.seed)


if __name__ == "__main__":
    main()
