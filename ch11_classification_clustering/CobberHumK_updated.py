# CobberHumKPottery: pottery-data adaptation of CobberEcoK.
# Keep pottery32_teaching_data.csv and the numbered illustrations beside the script.
# Original type photographs are optional fallbacks; Unknown01–03 images are separate.
# pip install PyQt6 numpy matplotlib
# python CobberHumKPottery.py

from __future__ import annotations

import sys
import math
import random
import copy
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
from collections import Counter, defaultdict
from pathlib import Path
from html import escape

import numpy as np

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QFrame, QTabWidget, QPushButton, QSpinBox, QAbstractSpinBox, QFormLayout,
    QMessageBox, QTextEdit, QTextBrowser, QComboBox, QGroupBox
)
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QFont, QColor, QPixmap

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from matplotlib.lines import Line2D

# ---------------------------------------------------------------------
# Application/root helpers
# ---------------------------------------------------------------------
def app_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


APP_ROOT = app_root()


# ---------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------
TRAIT_INFO = {
    "max_width": {"label": "Widest part of the body", "short": "Widest part of the body", "description": "Maximum body width on the teaching scale."},
    "lower_25": {"label": "Lower-body width", "short": "Lower-body width", "description": "Width one-quarter of the way up from the base."},
    "middle_45": {"label": "Middle-body width", "short": "Middle-body width", "description": "Width at 45 percent of height."},
    "shoulder_65": {"label": "Shoulder width", "short": "Shoulder width", "description": "Width at 65 percent of height."},
    "upper_85": {"label": "Upper-body width", "short": "Upper-body width", "description": "Width at 85 percent of height."},
}
TRAIT_KEYS = list(TRAIT_INFO.keys())
IMAGE_ALIASES = {
    "Hydria": ["Hydria.jpg"],
    "Neck amphora": ["NeckAmphora.jpg"],
    "Alabastron": ["Alabastron.jpg"],
    "Loutrophoros": ["Loutrophoros.jpg"],
    "Little-master cup": ["LittleMasterCup.jpg"],
    "Kyathos": ["Kyathos.jpg"],
    "Lekanis": ["Lekanis.jpg"],
    "Pyxis": ["Pyxis.jpg"],
}

@dataclass
class PotteryVessel:
    name: str
    short_label: str
    group: str
    archetype: str
    traits: Dict[str, float]
    notes: str
    cluster: int = -1
    coords_original: Tuple[float, float] = field(default=(0.0, 0.0))
    coords_scaled: Tuple[float, float] = field(default=(0.0, 0.0))

# The 32 teaching measurements are informed by published pottery outlines.
# Numbered images are AI-generated illustrations; original type photographs
# are optional fallbacks. Neither is the source of the teaching measurements.
MACRO_DATASET: List[PotteryVessel] = []
def load_pottery_data() -> List[PotteryVessel]:
    import csv
    data_file = APP_ROOT / "pottery32_teaching_data.csv"
    if not data_file.exists():
        raise FileNotFoundError(f"Place pottery32_teaching_data.csv next to this application: {data_file}")
    pottery = []
    with data_file.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            tp = row["type"]
            pottery.append(PotteryVessel(
                name=f"Vessel {row['vessel_id']}",
                short_label=row["vessel_id"],
                group=tp,
                archetype=tp,
                traits={k: float(row[k]) for k in TRAIT_KEYS},
                notes="Measurements are informed by published Greek pottery outlines and are not extracted from the displayed image.",
            ))
    if len(pottery) != 32 or len({v.name for v in pottery}) != 32:
        raise ValueError("Pottery dataset must have 32 uniquely named vessels.")
    return pottery

MACRO_DATASET = load_pottery_data()

# Fictional unidentified acquisitions, not held-out known cases.
# Their measurements are deliberately constructed to investigate ambiguous
# neighborhoods, not measured from the AI illustrations. Never assign labels.
def make_unknowns(reference: List[PotteryVessel]) -> List[PotteryVessel]:
    def midpoint(first: str, second: str, fraction: float) -> Dict[str, float]:
        a = next(v for v in reference if v.short_label == first)
        b = next(v for v in reference if v.short_label == second)
        return {key: (1 - fraction) * a.traits[key] + fraction * b.traits[key]
                for key in TRAIT_KEYS}

    by_type = defaultdict(list)
    for v in reference:
        by_type[v.group].append(v)

    def between_types(t1: str, t2: str, frac: float) -> Dict[str, float]:
        return {key: (1 - frac) * float(np.mean([v.traits[key] for v in by_type[t1]]))
                + frac * float(np.mean([v.traits[key] for v in by_type[t2]]))
                for key in TRAIT_KEYS}

    descriptions = [
        (
            "Unknown01",
            midpoint("003", "007", 0.50),
            "Amara sees characteristics reminiscent of both a hydria and a neck amphora."
        ),
        (
            "Unknown02",
            {
                "max_width": 2.90,
                "lower_25": 2.65,
                "middle_45": 2.80,
                "shoulder_65": 2.55,
                "upper_85": 2.05,
            },
            "A lidded vessel with a broad body and rounded lower portion."
        ),
        (
            "Unknown03",
            {
                "max_width": 2.95,
                "lower_25": 1.90,
                "middle_45": 2.35,
                "shoulder_65": 2.70,
                "upper_85": 2.88,
            },
            "A cup-like vessel with a deep, rounded bowl and a distinctive high handle."
        ),
    ]
    return [PotteryVessel(name=name, short_label=name, group="Unknown",
                          archetype=name, traits=traits,
                          notes=note )
            for name, traits, note in descriptions]


# ---------------------------------------------------------------------
# Core methods
# ---------------------------------------------------------------------
def trait_label(key: str) -> str:
    return TRAIT_INFO[key]["label"]


def trait_short(key: str) -> str:
    return TRAIT_INFO[key]["short"]


def candidate_image_dirs() -> List[Path]:
    """
    Return directories to search for pottery image files.

    This is intentionally redundant because PyInstaller can be run in several
    ways, and users may place the PNG files beside the .exe, beside the .py
    file, in the working directory, or in a Figures/ subfolder.

    For a PyInstaller one-file executable, sys.executable points to the .exe,
    while __file__ may point inside PyInstaller's temporary extraction folder.
    The directory beside the .exe is therefore the most important location.
    """
    dirs: List[Path] = []

    def add(path_like):
        try:
            p = Path(path_like).resolve()
            if p not in dirs:
                dirs.append(p)
        except Exception:
            pass

    # 1. Folder containing the executable when frozen, or script folder when not frozen.
    add(APP_ROOT)

    # 2. Current working directory. This helps if the app is launched from a terminal
    #    or shortcut with a different working directory.
    add(Path.cwd())

    # 3. Script/source folder when running as a .py file.
    try:
        add(Path(__file__).resolve().parent)
    except Exception:
        pass

    # 4. PyInstaller temporary extraction folder, useful if images are bundled later.
    if hasattr(sys, "_MEIPASS"):
        add(Path(sys._MEIPASS))  # type: ignore[attr-defined]

    # 5. Also check common image subfolders under each base directory.
    bases = list(dirs)
    for base in bases:
        add(base / "Figures")
        add(base / "figures")
        add(base / "Images")
        add(base / "images")
        add(base / "Vessels")
        add(base / "pottery")

    return dirs


def image_path_for_archetype(archetype: str) -> Optional[Path]:
    """
    Find the image file for a pottery type.

    The lookup is case-insensitive as a fallback, which helps on Windows if a
    filename differs by capitalization.
    """
    filenames = IMAGE_ALIASES.get(archetype, [])

    for directory in candidate_image_dirs():
        for filename in filenames:
            path = directory / filename
            if path.exists():
                return path

    # Case-insensitive fallback for Windows/macOS/path typo resilience.
    lowered = {name.lower() for name in filenames}
    for directory in candidate_image_dirs():
        if not directory.exists() or not directory.is_dir():
            continue
        try:
            for child in directory.iterdir():
                if child.name.lower() in lowered:
                    return child
        except Exception:
            pass

    return None


def vessel_image_filenames(vessel: PotteryVessel) -> List[str]:
    """Return preferred numbered images followed by representative fallbacks."""
    if vessel.name.startswith("Unknown"):
        return [f"{vessel.name}.png", f"{vessel.name}.jpg"]

    stem = vessel.group.replace(" ", "").replace("-", "")
    sequence = 1
    if vessel.short_label.isdigit():
        members = [v for v in MACRO_DATASET if v.group == vessel.group]
        members.sort(key=lambda v: v.short_label)
        sequence = next((i for i, v in enumerate(members, 1)
                         if v.short_label == vessel.short_label), 1)
    return [f"{stem}{sequence:02d}.jpg", f"{stem}{sequence:02d}.png"] + IMAGE_ALIASES.get(vessel.group, [])


def image_path_for_vessel(vessel: PotteryVessel) -> Optional[Path]:
    """Prefer a numbered illustration in any folder over a type photograph."""
    dirs = candidate_image_dirs()
    for filename in vessel_image_filenames(vessel):
        for directory in dirs:
            candidate = directory / filename
            if candidate.is_file():
                return candidate
        # Match filenames case-insensitively on platforms that require it.
        for directory in dirs:
            try:
                for child in directory.iterdir():
                    if child.name.casefold() == filename.casefold() and child.is_file():
                        return child
            except OSError:
                pass
    return None


def image_provenance(vessel: PotteryVessel, path: Optional[Path]) -> str:
    if path is None:
        return "No image is available. The numerical investigation can still be completed."
    fallback_names = {name.casefold() for name in IMAGE_ALIASES.get(vessel.group, [])}
    if path.name.casefold() in fallback_names:
        return "Representative photograph of this pottery type, not the particular numbered vessel."
    return "AI-generated teaching illustration, not a photograph of an actual artifact. The measurements were not extracted from this illustration."


def image_search_report(archetype: str) -> str:
    filenames = ", ".join(IMAGE_ALIASES.get(archetype, []))
    dirs = "\n".join(str(d) for d in candidate_image_dirs())
    return f"Expected filenames:\n{filenames}\n\nSearched folders:\n{dirs}"


def normalize_dataset_for_traits(dataset: List[PotteryVessel], x_trait: str, y_trait: str):
    # Retain the original teaching scale, rather than independently min-max
    # scaling each axis; the distances then match the chapter calculation.
    for vessel in dataset:
        x, y = vessel.traits[x_trait], vessel.traits[y_trait]
        vessel.coords_original = (x, y)
        vessel.coords_scaled = (x, y)


def calculate_distance(p1, p2) -> float:
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def assign_to_clusters(organisms, centroids):
    for org in organisms:
        if not centroids:
            org.cluster = -1
            continue
        org.cluster = min(
            centroids.keys(),
            key=lambda cid: calculate_distance(org.coords_scaled, centroids[cid])
        )


def update_centroids(organisms, k):
    clusters = {i: [] for i in range(k)}
    for org in organisms:
        if org.cluster != -1:
            clusters[org.cluster].append(org.coords_scaled)

    new_centroids = {}
    for i, points in clusters.items():
        if points:
            new_centroids[i] = (
                float(np.mean([p[0] for p in points])),
                float(np.mean([p[1] for p in points])),
            )
    return new_centroids


def calculate_inertia(organisms, centroids):
    return sum(
        calculate_distance(org.coords_scaled, centroids[org.cluster]) ** 2
        for org in organisms
        if org.cluster != -1 and org.cluster in centroids
    )


# Automatic K-means uses 20 reproducible starts and keeps the lowest-inertia
# solution. The manual Initialize/Update buttons remain deliberately random
# so students can watch ONE run develop from its actual starting centroids.
KMEANS_AUTOMATIC_STARTS = 20
KMEANS_AUTOMATIC_SEED = 42
KMEANS_MAX_ITERATIONS = 100
KMEANS_TOLERANCE = 1e-9


def converge_kmeans(dataset, starting_centroids):
    """Finish Lloyd's algorithm from the supplied centers, without reinitializing.

    Return final centers, assignments, inertia, and number of update rounds.
    The dataset is not modified until the caller accepts the solution.
    """
    vessels = copy.deepcopy(dataset)
    centroids = dict(starting_centroids)
    if not centroids:
        raise ValueError("K-means needs starting centroids.")

    rounds = 0
    for rounds in range(1, KMEANS_MAX_ITERATIONS + 1):
        assign_to_clusters(vessels, centroids)
        updated = centroids.copy()
        # update_centroids deliberately leaves empty clusters unchanged,
        # preserving the same convention as the step-by-step controls.
        updated.update(update_centroids(vessels, len(centroids)))
        movement = max(calculate_distance(centroids[i], updated[i]) for i in centroids)
        centroids = updated
        if movement <= KMEANS_TOLERANCE:
            break

    # Always assign once more at the final center positions before scoring.
    assign_to_clusters(vessels, centroids)
    inertia = calculate_inertia(vessels, centroids)
    return centroids, [v.cluster for v in vessels], inertia, rounds


def best_reproducible_kmeans(dataset, k, n_starts=KMEANS_AUTOMATIC_STARTS):
    """Choose the lowest-inertia solution among repeatable random starts."""
    if not 1 <= k <= len(dataset):
        raise ValueError("k must be between 1 and the number of vessels.")
    rng = random.Random(KMEANS_AUTOMATIC_SEED)  # local RNG: repeatable, no global side effects
    best = None
    for _ in range(n_starts):
        indices = rng.sample(range(len(dataset)), k)
        start = {i: dataset[index].coords_scaled for i, index in enumerate(indices)}
        result = converge_kmeans(dataset, start)
        if best is None or result[2] < best[2] - 1e-12:
            best = result
    return best


def find_k_neighbors(training_data, unknown, k):
    distances = sorted(
        [(calculate_distance(unknown.coords_scaled, org.coords_scaled), org) for org in training_data],
        key=lambda pair: (pair[0], pair[1].name),
    )
    return [org for dist, org in distances[:k]]


def knn_vote_summary(neighbors):
    """Count votes; ties go to the closest representative of a tied type.

    Neighbors are already sorted by distance (then vessel name for equal
    distances). This preserves the original Counter.most_common behavior.
    """
    if not neighbors:
        raise ValueError("KNN needs at least one neighbor.")
    counts = Counter(n.group for n in neighbors)
    top_count = max(counts.values())
    tied_types = [group for group, count in counts.items() if count == top_count]
    winner = next(n.group for n in neighbors if n.group in tied_types)
    return winner, counts, tied_types


def predict_class(neighbors):
    return knn_vote_summary(neighbors)[0]


def knn_neighbors_html(neighbors, unknown):
    """Distance-ranked, clickable evidence; no prediction or hidden label."""
    rows = []
    for rank, neighbor in enumerate(neighbors, 1):
        distance = calculate_distance(unknown.coords_scaled, neighbor.coords_scaled)
        rows.append(
            f'<tr><td>{rank}</td>'
            f'<td><a href="neighbor:{rank}">{escape(neighbor.short_label)}</a></td>'
            f'<td>{escape(neighbor.group)}</td>'
            f'<td align="right">{distance:.4f}</td></tr>'
        )
    return (
        '<p><b>NEAREST NEIGHBORS</b><br>Click a vessel ID to inspect its illustration and measurements.</p>'
        '<table width="100%" border="1" cellspacing="0" cellpadding="3">'
        '<tr bgcolor="#eeeeee"><th>#</th><th>Vessel</th><th>Known type</th><th>Distance</th></tr>'
        + "".join(rows) + '</table>'

    )


def knn_votes_html(neighbors, unknown):
    prediction, counts, tied_types = knn_vote_summary(neighbors)
    k = len(neighbors)
    votes = "<br>".join(f"{escape(group)}: {count}" for group, count in counts.most_common())
    html = f"<p><b>NEIGHBOR VOTES (k = {k})</b><br>{votes}</p>"
    if len(tied_types) > 1:
        tied = ", ".join(escape(group) for group in tied_types)
        representative = next(n for n in neighbors if n.group == prediction)
        distance = calculate_distance(unknown.coords_scaled, representative.coords_scaled)
        html += (f"<p><b>TIE IN VOTES</b><br>{tied} each received {counts[prediction]} "
                 f"vote(s). The app chooses the tied type with the closest representative: "
                 f"{escape(representative.name)} ({escape(prediction)}, distance {distance:.4f}). "
                 "If distances are exactly equal, vessel ID determines their order.</p>")
    return html



# ---------------------------------------------------------------------
# Canvas and selection panel
# ---------------------------------------------------------------------
class MplCanvas(FigureCanvas):
    def __init__(self, parent=None, width=5, height=4, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.axes = self.fig.add_subplot(111)
        super().__init__(self.fig)


class VesselInfoPanel(QGroupBox):
    def __init__(self, title="Selected vessel"):
        super().__init__(title)

        layout = QVBoxLayout(self)

        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumHeight(210)
        self.image_label.setStyleSheet(
            "background-color: #f5f5f5; border: 1px solid #bbbbbb; padding: 4px;"
        )

        self.name_label = QLabel("<b>Click a point to inspect a vessel.</b>")
        self.name_label.setWordWrap(True)

        self.info_text = QTextEdit()
        self.info_text.setReadOnly(True)
        self.info_text.setMinimumHeight(230)

        layout.addWidget(self.image_label)
        layout.addWidget(self.name_label)
        layout.addWidget(self.info_text, 1)

        self.show_empty()

    def show_empty(self):
        # QLabel displays either text or a pixmap. Clear the old pixmap first,
        # then set the instruction so the text remains visible.
        self.image_label.setPixmap(QPixmap())
        self.image_label.setText(
            "Click a vessel in the graph\n"
            "to see its image."
        )
        self.name_label.setText("<b>No vessel selected.</b>")
        self.info_text.clear()

    def show_organism(self, org: PotteryVessel, x_trait: str, y_trait: str):
        self.name_label.setText(f"<b>{escape(org.name)}</b>")

        path = image_path_for_vessel(org)
        if path:
            pix = QPixmap(str(path))
            if not pix.isNull():
                pix = pix.scaled(230, 230, Qt.AspectRatioMode.KeepAspectRatio,
                                 Qt.TransformationMode.SmoothTransformation)
                self.image_label.setText("")
                self.image_label.setPixmap(pix)
            else:
                self.image_label.setPixmap(QPixmap())
                self.image_label.setText(f"Could not load image:\n{path.name}")
                path = None
        else:
            self.image_label.setPixmap(QPixmap())
            self.image_label.setText("Image not found.\nSee details below.")

        measures = "<br>".join(
            f"{escape(TRAIT_INFO[key]['label'])}: {org.traits[key]:.3f}"
            for key in TRAIT_KEYS
        )
        image_details = escape(image_provenance(org, path))
        if path is None:
            image_details += "<br>Expected files: " + escape(", ".join(vessel_image_filenames(org)))

        self.info_text.setHtml(
            f"<p><b>KNOWN POTTERY TYPE</b><br>{escape(org.group)}</p>"
            f"<p><b>SHAPE MEASUREMENTS</b><br>{measures}</p>"
            f"<p><b>DATA NOTE</b><br>{escape(org.notes)}</p>"
            f"<p><b>IMAGE NOTE</b><br>{image_details}</p>"
        )


    def show_unidentified(self, org: PotteryVessel):
        """Reveal an illustration and dimensions without claiming a true label."""
        self.name_label.setText(f"<b>{org.name}: unidentified vessel</b>")
        path = image_path_for_vessel(org)
        if path:
            pix = QPixmap(str(path))
            if not pix.isNull():
                pix = pix.scaled(230, 230, Qt.AspectRatioMode.KeepAspectRatio,
                                 Qt.TransformationMode.SmoothTransformation)
                self.image_label.setText("")
                self.image_label.setPixmap(pix)
            else:
                self.image_label.setPixmap(QPixmap())
                self.image_label.setText("Image could not be loaded.")
        else:
            self.image_label.setPixmap(QPixmap())
            self.image_label.setText(f"Image not found: {org.name}.png")
        measures = "<br>".join(f"{TRAIT_INFO[key]['label']}: {org.traits[key]:.3f}"
                                  for key in TRAIT_KEYS)
        self.info_text.setHtml(
            f"<p><b>POTTERY TYPE</b><br>Not established</p>"
            f"<p><b>MEASUREMENTS</b><br>{measures}</p>"
            f"<p><b>NOTE</b><br>{org.notes}</p>"
            "<p>The illustration is AI-generated; these are fictional teaching data.</p>"
        )


# ---------------------------------------------------------------------
# Shared plot click utility
# ---------------------------------------------------------------------
def nearest_organism_from_click(event, organisms: List[PotteryVessel], max_pixels: float = 18.0):
    if event.inaxes is None or event.x is None or event.y is None:
        return None

    best_org = None
    best_dist = float("inf")

    for org in organisms:
        x, y = org.coords_scaled
        px, py = event.inaxes.transData.transform((x, y))
        dist = math.sqrt((event.x - px) ** 2 + (event.y - py) ** 2)
        if dist < best_dist:
            best_dist = dist
            best_org = org

    if best_dist <= max_pixels:
        return best_org
    return None


# ---------------------------------------------------------------------
# K-Means tab
# ---------------------------------------------------------------------
class KMeansTab(QWidget):
    def __init__(self, dataset, main_window):
        super().__init__()

        self.main_window = main_window
        self.dataset = copy.deepcopy(dataset)
        self.centroids = {}
        self.selected_org = None
        self.step_count = 0
        self.show_labels = True

        self.cluster_colors = [
            "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
            "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"
        ]

        main_layout = QHBoxLayout(self)

        controls_layout = QVBoxLayout()
        form_layout = QFormLayout()

        self.x_trait_combo = QComboBox()
        self.y_trait_combo = QComboBox()
        for key in TRAIT_KEYS:
            self.x_trait_combo.addItem(trait_label(key), key)
            self.y_trait_combo.addItem(trait_label(key), key)

        self.x_trait_combo.setCurrentIndex(0)
        self.y_trait_combo.setCurrentIndex(1)

        self.k_spinner = QSpinBox()
        self.k_spinner.setRange(2, 8)
        self.k_spinner.setValue(3)
        self.k_spinner.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)

        x_trait_label = QLabel("x measurement:")
        x_trait_label.setStyleSheet("font-weight: bold;")

        y_trait_label = QLabel("y measurement:")
        y_trait_label.setStyleSheet("font-weight: bold;")

        clusters_label = QLabel("Number of clusters (k):")
        clusters_label.setStyleSheet("font-weight: bold;")

        form_layout.addRow(x_trait_label, self.x_trait_combo)
        form_layout.addRow(y_trait_label, self.y_trait_combo)
        form_layout.addRow(clusters_label, self.k_spinner)

        maroon_button_style = """
            QPushButton {
                background-color: #6c1d45;
                color: #ffffff;
                font-weight: bold;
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
                background-color: #808080;
                color: #ffffff;
                border: 1px solid #999999;
            }
        """

        self.init_button = QPushButton("Initialize Centroids")
        self.run_step_button = QPushButton("Update Centroids")
        self.run_full_button = QPushButton("Run Full Algorithm")
        self.toggle_labels_button = QPushButton("Hide Vessel Labels")

        self.init_button.setStyleSheet(maroon_button_style)
        self.run_step_button.setStyleSheet(maroon_button_style)
        self.run_full_button.setStyleSheet(maroon_button_style)
        self.toggle_labels_button.setStyleSheet(maroon_button_style)

        self.inertia_label = QLabel(
            '<span style="color:#6c1d45; font-weight:bold;">Total Inertia:</span> '
            '<span style="color:#111111;">N/A</span>'
        )

        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMinimumHeight(170)

        kmeans_header = QLabel("<b>K-Means Controls</b>")
        kmeans_header.setStyleSheet("color: #6c1d45; font-weight: bold; font-size: 11pt;")

        log_header = QLabel("<b>Log:</b>")
        log_header.setStyleSheet("color: #6c1d45; font-weight: bold;")

        controls_layout.addWidget(kmeans_header)
        controls_layout.addLayout(form_layout)
        controls_layout.addWidget(self.init_button)
        controls_layout.addWidget(self.run_step_button)
        controls_layout.addWidget(self.run_full_button)
        controls_layout.addWidget(self.toggle_labels_button)
        controls_layout.addWidget(self.inertia_label)
        controls_layout.addWidget(log_header)
        controls_layout.addWidget(self.log_text, 1)

        self.canvas = MplCanvas(self, width=8, height=6, dpi=100)
        self.info_panel = VesselInfoPanel()

        main_layout.addLayout(controls_layout, 1)
        main_layout.addWidget(self.canvas, 3)
        main_layout.addWidget(self.info_panel, 1)

        self.init_button.clicked.connect(self.initialize_centroids)
        self.run_step_button.clicked.connect(self.run_one_step)
        self.run_full_button.clicked.connect(self.run_full_algorithm)
        self.toggle_labels_button.clicked.connect(self.toggle_labels)
        self.x_trait_combo.currentIndexChanged.connect(self.feature_space_changed)
        self.y_trait_combo.currentIndexChanged.connect(self.feature_space_changed)
        self.k_spinner.valueChanged.connect(self.k_changed)

        self.canvas.mpl_connect("button_press_event", self.handle_plot_click)

        self.run_step_button.setEnabled(False)
        self.feature_space_changed()

    def x_trait(self):
        return self.x_trait_combo.currentData()

    def y_trait(self):
        return self.y_trait_combo.currentData()

    def feature_space_changed(self):
        self.log_text.clear()  # Previous results no longer apply to these features.
        if self.x_trait() == self.y_trait():
            self.log_text.append("Choose two different measurements for a useful feature-space plot.")
        normalize_dataset_for_traits(self.dataset, self.x_trait(), self.y_trait())
        self.centroids = {}
        self.step_count = 0
        for org in self.dataset:
            org.cluster = -1
        self.selected_org = None
        self.run_step_button.setEnabled(False)
        self.inertia_label.setText(
            '<span style="color:#6c1d45; font-weight:bold;">Total Inertia:</span> '
            '<span style="color:#111111;">N/A</span>'
        )
        self.info_panel.show_empty()
        self.redraw_plot()

    def k_changed(self):
        self.log_text.clear()  # Avoid showing the previous k's inertia/clusters.
        self.centroids = {}
        self.step_count = 0
        for org in self.dataset:
            org.cluster = -1
        self.run_step_button.setEnabled(False)
        self.inertia_label.setText(
            '<span style="color:#6c1d45; font-weight:bold;">Total Inertia:</span> '
            '<span style="color:#111111;">N/A</span>'
        )
        self.redraw_plot()

    def toggle_labels(self):
        self.show_labels = not self.show_labels

        if self.show_labels:
            self.toggle_labels_button.setText("Hide Vessel Labels")
        else:
            self.toggle_labels_button.setText("Show Vessel Labels")

        self.redraw_plot()

    def initialize_centroids(self):
        if self.x_trait() == self.y_trait():
            QMessageBox.warning(self, "Same Measurement", "Please choose two different measurements.")
            return

        for org in self.dataset:
            org.cluster = -1

        k = self.k_spinner.value()
        initial_points = random.sample(self.dataset, k)
        self.centroids = {i: pt.coords_scaled for i, pt in enumerate(initial_points)}
        self.run_step_button.setEnabled(True)
        self.update_clusters_and_inertia(assign_only=True)
        self.step_count = 0
        self.log_text.clear()
        self.log_text.append("<b>Starting centroids initialized.</b>")
        self.log_text.append("Vessels have been assigned to the nearest starting centroid.")
        self.log_text.append("Update Centroids to move them, or Run Full Algorithm to finish this same run.")

    def run_one_step(self):
        if not self.centroids:
            self.initialize_centroids()

        if not self.centroids:
            return

        self.step_count += 1

        new_centroids = update_centroids(self.dataset, self.k_spinner.value())

        if new_centroids and all(
            i in self.centroids
            and i in new_centroids
            and calculate_distance(self.centroids[i], new_centroids[i]) < 1e-6
            for i in new_centroids
        ):
            QMessageBox.information(self, "Converged!", "The centroids did not move significantly.")

        self.centroids.update(new_centroids)
        self.update_clusters_and_inertia(assign_only=True)

        inertia = calculate_inertia(self.dataset, self.centroids)

        self.log_text.clear()
        self.log_text.append(f"<b>Centroid update step {self.step_count}</b>")
        self.log_text.append(f"Current Inertia = {inertia:.4f}")
        self.log_cluster_summary()

    def run_full_algorithm(self):
        if self.x_trait() == self.y_trait():
            QMessageBox.warning(self, "Same Measurement", "Please choose two different measurements.")
            return

        k = self.k_spinner.value()
        if self.centroids:
            # Continue the centers the student has already initialized/updated.
            # Do NOT throw away the on-screen work and choose new random centers.
            solution = converge_kmeans(self.dataset, self.centroids)
            run_description = "Continued the existing centroids to convergence."
        else:
            # Direct Run Full Algorithm: use a fixed set of 20 random starts
            # and retain the best solution. Repeated runs with the same
            # features and k therefore give the same inertia and grouping.
            solution = best_reproducible_kmeans(self.dataset, k)
            run_description = (
                f"Automatic run: best of {KMEANS_AUTOMATIC_STARTS} "
                f"reproducible starting positions."
            )

        self.centroids, assignments, inertia, rounds = solution
        for vessel, cluster_id in zip(self.dataset, assignments):
            vessel.cluster = cluster_id
        self.step_count += rounds
        self.run_step_button.setEnabled(True)

        self.log_text.clear()
        self.log_text.append(f"<b>Completed K-means for k = {k}</b>")
        self.log_text.append(run_description)
        self.log_text.append(f"Final Inertia = {inertia:.4f}")
        self.log_cluster_summary()
        self.inertia_label.setText(
            f'<span style="color:#6c1d45; font-weight:bold;">Total Inertia:</span> '
            f'<span style="color:#111111;">{inertia:.4f}</span>'
        )
        self.redraw_plot()

    def update_clusters_and_inertia(self, assign_only=False):
        if not assign_only:
            self.centroids.update(update_centroids(self.dataset, self.k_spinner.value()))

        assign_to_clusters(self.dataset, self.centroids)
        inertia = calculate_inertia(self.dataset, self.centroids)
        self.inertia_label.setText(
            f'<span style="color:#6c1d45; font-weight:bold;">Total Inertia:</span> '
            f'<span style="color:#111111;">{inertia:.4f}</span>'
        )
        self.redraw_plot()



    def log_cluster_summary(self):
        clusters = defaultdict(list)
        for org in self.dataset:
            if org.cluster != -1:
                clusters[org.cluster].append(org)

        for cluster_id in sorted(clusters):
            organisms = clusters[cluster_id]
            group_counts = Counter(org.group for org in organisms)
            display_cluster_number = cluster_id + 1
            cluster_color = self.cluster_colors[cluster_id % len(self.cluster_colors)]

            group_summary = ", ".join(
                f"{group} = {count}"
                for group, count in group_counts.most_common()
            )

            self.log_text.append("")
            self.log_text.append(
                f'<b><span style="color:{cluster_color};">'
                f"Cluster {display_cluster_number}"
                f"</span></b>"
            )
            self.log_text.append(f"  {len(organisms)} vessels")
            self.log_text.append(f"  Known pottery types: {group_summary}")

    def handle_plot_click(self, event):
        org = nearest_organism_from_click(event, self.dataset)
        if org:
            self.selected_org = org
            self.info_panel.show_organism(org, self.x_trait(), self.y_trait())
            self.redraw_plot()

    def redraw_plot(self):
        if getattr(self, "_drawing", False):
            return
        self._drawing = True
        try:
            ax = self.canvas.axes
            ax.clear()

            for org in self.dataset:
                x, y = org.coords_scaled
                color = self.cluster_colors[org.cluster % len(self.cluster_colors)] if org.cluster != -1 else "grey"
                size = 70 if org is self.selected_org else 42
                edge = "black" if org is self.selected_org else "none"
                lw = 1.8 if org is self.selected_org else 0
                ax.scatter(x, y, c=color, s=size, alpha=0.85, zorder=2, edgecolors=edge, linewidths=lw)
                if self.show_labels:
                    ax.text(x + 0.01, y + 0.006, org.short_label, fontsize=8, zorder=3)

            for i, coords in self.centroids.items():
                ax.scatter(
                    coords[0], coords[1],
                    c=self.cluster_colors[i % len(self.cluster_colors)],
                    marker="X", s=250, edgecolor="black", linewidth=1.3, zorder=5
                )

            ax.set_title("Pottery in Feature Space", fontweight="bold")
            ax.set_xlabel(trait_short(self.x_trait()), fontweight="bold")
            ax.set_ylabel(trait_short(self.y_trait()), fontweight="bold")
            ax.set_xlim(0.5, 3.35)
            ax.set_ylim(0.2, 3.2)
            ax.grid(True, linestyle="--", alpha=0.55)
            ax.text(
                0.02, 0.02,
                "K-Means ignores known pottery types. It uses only the selected measurements.",
                transform=ax.transAxes,
                fontsize=8,
                va="bottom",
                bbox=dict(facecolor="white", alpha=0.75, edgecolor="none")
            )
            self.canvas.fig.tight_layout()
            self.canvas.draw_idle()
        finally:
            self._drawing = False


# ---------------------------------------------------------------------
# KNN tab
# ---------------------------------------------------------------------
class KNNTab(QWidget):
    def __init__(self, dataset, main_window):
        super().__init__()

        self.main_window = main_window
        self.dataset = copy.deepcopy(dataset)
        self.unknown_org = None
        self.selected_org = None
        self.neighbors = []

        self.show_known_organisms = False
        self.show_nearest_neighbors = False
        self.prediction_done = False

        self._drawing = False
        self._redraw_scheduled = False

        self._redraw_timer = QTimer(self)
        self._redraw_timer.setSingleShot(True)
        self._redraw_timer.timeout.connect(self._perform_redraw)

        self.group_colors = {
            "Hydria": "#3E6990", "Neck amphora": "#6C1D45",
            "Alabastron": "#184F35", "Loutrophoros": "#A9823A",
            "Little-master cup": "#756D59", "Kyathos": "#7C6695",
            "Lekanis": "#C17A53", "Pyxis": "#398D96",
        }

        main_layout = QHBoxLayout(self)

        controls_layout = QVBoxLayout()
        form_layout = QFormLayout()

        self.x_trait_combo = QComboBox()
        self.y_trait_combo = QComboBox()
        for key in TRAIT_KEYS:
            self.x_trait_combo.addItem(trait_label(key), key)
            self.y_trait_combo.addItem(trait_label(key), key)

        self.x_trait_combo.setCurrentIndex(0)
        self.y_trait_combo.setCurrentIndex(1)

        self.investigation_selector = QComboBox()
        self.investigation_selector.addItem("Test a known reference vessel", "held_out")
        self.investigation_selector.addItem("Investigate Amara's unidentified vessels", "unidentified")
        self.unidentified = make_unknowns(self.dataset)
        self.unknown_selector = QComboBox()
        self.populate_unknown_selector()

        self.k_spinner = QSpinBox()
        self.k_spinner.setRange(1, 15)
        self.k_spinner.setValue(3)
        self.k_spinner.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)

        x_trait_label = QLabel("x measurement:")
        x_trait_label.setStyleSheet("font-weight: bold;")

        y_trait_label = QLabel("y measurement:")
        y_trait_label.setStyleSheet("font-weight: bold;")

        unknown_label = QLabel("Choose unknown vessel:")
        unknown_label.setStyleSheet("font-weight: bold;")

        neighbors_label = QLabel("Number of neighbors (k):")
        neighbors_label.setStyleSheet("font-weight: bold;")

        form_layout.addRow(x_trait_label, self.x_trait_combo)
        form_layout.addRow(y_trait_label, self.y_trait_combo)
        investigation_label = QLabel("Investigation:")
        investigation_label.setStyleSheet("font-weight: bold;")
        form_layout.addRow(investigation_label, self.investigation_selector)
        form_layout.addRow(unknown_label, self.unknown_selector)
        form_layout.addRow(neighbors_label, self.k_spinner)

        maroon_button_style = """
            QPushButton {
                background-color: #6c1d45;
                color: #ffffff;
                font-weight: bold;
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
                background-color: #808080;
                color: #ffffff;
                border: 1px solid #999999;
            }
        """

        self.place_known_button = QPushButton("Place Known Vessels")
        self.find_neighbors_button = QPushButton("Find Nearest Neighbors")
        self.predict_label_button = QPushButton("Predict Pottery Type")
        self.run_full_button = QPushButton("Run KNN")
        self.show_unknown_button = QPushButton("Show Test Vessel")

        self.place_known_button.setStyleSheet(maroon_button_style)
        self.find_neighbors_button.setStyleSheet(maroon_button_style)
        self.predict_label_button.setStyleSheet(maroon_button_style)
        self.run_full_button.setStyleSheet(maroon_button_style)
        self.show_unknown_button.setStyleSheet(maroon_button_style)

        self.prediction_text = QTextBrowser()
        self.prediction_text.setReadOnly(True)
        self.prediction_text.setOpenLinks(False)
        self.prediction_text.setOpenExternalLinks(False)
        self.prediction_text.setMinimumHeight(230)
        self.prediction_text.setMinimumWidth(325)
        self.prediction_text.setStyleSheet("font-size: 10pt;")

        knn_header = QLabel("<b>KNN Controls</b>")
        knn_header.setStyleSheet("color: #6c1d45; font-weight: bold; font-size: 11pt;")

        prediction_header = QLabel("<b>Prediction details:</b>")
        prediction_header.setStyleSheet("color: #6c1d45; font-weight: bold;")

        controls_layout.addWidget(knn_header)
        controls_layout.addLayout(form_layout)
        controls_layout.addWidget(self.place_known_button)
        controls_layout.addWidget(self.find_neighbors_button)
        controls_layout.addWidget(self.predict_label_button)
        controls_layout.addWidget(self.run_full_button)
        controls_layout.addWidget(self.show_unknown_button)
        controls_layout.addWidget(prediction_header)
        controls_layout.addWidget(self.prediction_text, 1)

        self.canvas = MplCanvas(self, width=8, height=6, dpi=100)
        self.info_panel = VesselInfoPanel()

        main_layout.addLayout(controls_layout, 1)
        main_layout.addWidget(self.canvas, 3)
        main_layout.addWidget(self.info_panel, 1)

        self.x_trait_combo.currentIndexChanged.connect(self.feature_space_changed)
        self.y_trait_combo.currentIndexChanged.connect(self.feature_space_changed)
        self.unknown_selector.currentTextChanged.connect(self.set_unknown)
        self.investigation_selector.currentIndexChanged.connect(self.investigation_changed)
        self.k_spinner.valueChanged.connect(self.k_changed)

        self.place_known_button.clicked.connect(self.place_known_organisms)
        self.find_neighbors_button.clicked.connect(self.find_nearest_neighbors)
        self.predict_label_button.clicked.connect(self.predict_pottery_type)
        self.run_full_button.clicked.connect(self.run_full_algorithm)
        self.show_unknown_button.clicked.connect(self.show_current_vessel)
        self.prediction_text.anchorClicked.connect(self.inspect_neighbor_link)

        self.canvas.mpl_connect("button_press_event", self.handle_plot_click)

        normalize_dataset_for_traits(self.dataset, self.x_trait(), self.y_trait())
        normalize_dataset_for_traits(self.unidentified, self.x_trait(), self.y_trait())
        self.prediction_text.setPlainText(
            "Neighbor details will appear after you click Find Nearest Neighbors. Predict Pottery Type will reveal the result."
        )
        self.update_button_states()
        self.redraw_plot()

    def is_unidentified(self):
        return self.investigation_selector.currentData() == "unidentified"

    def populate_unknown_selector(self):
        self.unknown_selector.blockSignals(True)
        self.unknown_selector.clear()
        self.unknown_selector.addItem("Choose an unidentified vessel..." if self.is_unidentified()
                                      else "Choose a vessel...")
        entries = self.unidentified if self.is_unidentified() else self.dataset
        for vessel in sorted(entries, key=lambda v: v.name):
            self.unknown_selector.addItem(vessel.name)
        self.unknown_selector.blockSignals(False)

    def investigation_changed(self):
        self.populate_unknown_selector()
        self.unknown_org = None
        self.selected_org = None
        self.info_panel.show_empty()
        self.reset_knn_workflow(keep_unknown=False)

    def training_vessels(self):
        if self.is_unidentified():
            return list(self.dataset)
        return [v for v in self.dataset
                if not self.unknown_org or v.name != self.unknown_org.name]

    def x_trait(self):
        return self.x_trait_combo.currentData()

    def y_trait(self):
        return self.y_trait_combo.currentData()

    def request_redraw(self):
        self._redraw_scheduled = True
        self._redraw_timer.stop()
        self._redraw_timer.start(400)

    def _perform_redraw(self):
        if not self._redraw_scheduled:
            return
        if self._drawing:
            self._redraw_timer.start(150)
            return
        self._redraw_scheduled = False
        QTimer.singleShot(0, self.redraw_plot)





    def reset_knn_workflow(self, keep_unknown=True):
        self.show_known_organisms = False
        self.show_nearest_neighbors = False
        self.prediction_done = False
        self.neighbors = []

        if not keep_unknown:
            self.unknown_org = None
            self.selected_org = None
            self.info_panel.show_empty()
        else:
            self.conceal_test_vessel_if_needed()

        self.prediction_text.setPlainText(
            "Neighbor details will appear after you click Find Nearest Neighbors. Predict Pottery Type will reveal the result."
        )
        self.update_button_states()
        self.request_redraw()

    def update_button_states(self):
        has_unknown = self.unknown_org is not None and self.x_trait() != self.y_trait()
        has_known = has_unknown and self.show_known_organisms
        has_neighbors = has_unknown and self.show_nearest_neighbors

        self.place_known_button.setEnabled(has_unknown)
        self.find_neighbors_button.setEnabled(has_known)
        self.predict_label_button.setEnabled(has_neighbors)
        self.run_full_button.setEnabled(has_unknown)
        # Lab D: the unidentified vessel can be inspected immediately.
        # Lab C: reveal a held-out reference only after a prediction.
        self.show_unknown_button.setText(
            "Show Unidentified Vessel" if self.is_unidentified() else "Show Test Vessel"
        )
        self.show_unknown_button.setEnabled(self.can_inspect_current_vessel())

    def can_inspect_current_vessel(self):
        return self.unknown_org is not None and (
            self.is_unidentified() or self.prediction_done
        )

    def conceal_test_vessel_if_needed(self):
        """Keep a test vessel hidden when its prediction is reset."""
        if (not self.is_unidentified() and self.unknown_org is not None
                and self.selected_org is self.unknown_org and not self.prediction_done):
            self.selected_org = None
            self.info_panel.show_empty()

    def feature_space_changed(self):
        normalize_dataset_for_traits(self.dataset, self.x_trait(), self.y_trait())
        normalize_dataset_for_traits(self.unidentified, self.x_trait(), self.y_trait())

        # Changing axes rebuilds trait space. Reset the KNN workflow completely.
        self.unknown_selector.blockSignals(True)
        self.unknown_selector.setCurrentIndex(0)
        self.unknown_selector.blockSignals(False)

        self.unknown_org = None
        self.selected_org = None
        self.show_known_organisms = False
        self.show_nearest_neighbors = False
        self.prediction_done = False
        self.neighbors = []

        self.info_panel.show_empty()

        if self.x_trait() == self.y_trait():
            self.prediction_text.setPlainText("Choose two different measurements for a useful KNN test.")
        else:
            self.prediction_text.setPlainText(
                "Neighbor details will appear after you click Find Nearest Neighbors. Predict Pottery Type will reveal the result."
            )

        self.update_button_states()
        self.request_redraw()

    def k_changed(self):
        self.show_nearest_neighbors = False
        self.prediction_done = False
        self.neighbors = []
        self.conceal_test_vessel_if_needed()

        self.prediction_text.setPlainText(
            "Neighbor details will appear after you click Find Nearest Neighbors. Predict Pottery Type will reveal the result."
        )

        self.update_button_states()
        self.request_redraw()

    def set_unknown(self, name):
        # Reset KNN state. Held-out reference vessels remain hidden until
        # prediction; genuine unidentified acquisitions appear immediately.
        self.show_known_organisms = False
        self.show_nearest_neighbors = False
        self.prediction_done = False
        self.neighbors = []

        if name.startswith("Choose "):
            self.unknown_org = None
            self.selected_org = None
            self.info_panel.show_empty()
        else:
            choices = self.unidentified if self.is_unidentified() else self.dataset
            self.unknown_org = next((org for org in choices if org.name == name), None)
            self.selected_org = None
            if self.is_unidentified() and self.unknown_org is not None:
                self.show_current_vessel()
            else:
                self.info_panel.show_empty()

        self.prediction_text.setPlainText(
            "Neighbor details will appear after you click Find Nearest Neighbors. Predict Pottery Type will reveal the result."
        )

        self.update_button_states()
        self.request_redraw()

    def place_known_organisms(self):
        if not self.unknown_org:
            return

        if self.x_trait() == self.y_trait():
            QMessageBox.warning(self, "Same Measurement", "Please choose two different measurements.")
            return

        self.show_known_organisms = True
        self.show_nearest_neighbors = False
        self.prediction_done = False
        self.neighbors = []
        self.conceal_test_vessel_if_needed()

        self.prediction_text.setPlainText(
            "Known vessels have been placed. Click Find Nearest Neighbors next."
        )

        self.update_button_states()
        self.request_redraw()

    def find_nearest_neighbors(self):
        if not self.unknown_org or self.x_trait() == self.y_trait():
            return

        if not self.show_known_organisms:
            self.place_known_organisms()

        training_data = self.training_vessels()
        k = min(self.k_spinner.value(), len(training_data))

        self.neighbors = find_k_neighbors(training_data, self.unknown_org, k)
        self.show_nearest_neighbors = True
        self.prediction_done = False
        self.conceal_test_vessel_if_needed()

        self.prediction_text.setHtml(
            knn_neighbors_html(self.neighbors, self.unknown_org)
            + "<p>Click <b>Predict Pottery Type</b> to reveal the prediction and vote totals.</p>"
        )

        self.update_button_states()
        self.request_redraw()

    def predict_pottery_type(self):
        if not self.unknown_org or self.x_trait() == self.y_trait():
            return

        if not self.show_nearest_neighbors:
            self.find_nearest_neighbors()

        if not self.neighbors:
            return

        prediction = predict_class(self.neighbors)
        k = len(self.neighbors)
        matching_neighbors = sum(1 for n in self.neighbors if n.group == prediction)

        if matching_neighbors == k:
            evidence_sentence = (
                f"Using k = {k}, all {k} nearest known vessels are labeled {prediction}."
            )
        else:
            evidence_sentence = (
                f"Using k = {k}, {matching_neighbors} of {k} nearest known vessels "
                f"are labeled {prediction}."
            )

        if self.is_unidentified():
            verification = ""
        else:
            correct = prediction == self.unknown_org.group
            result_sentence = ("The prediction matches the known pottery type." if correct
                               else "The prediction does not match the known pottery type.")
            result_word = "Correct" if correct else "Incorrect"
            verification = (f"<p><b>CHECK AGAINST ACTUAL LABEL</b><br>"
                            f"Known type: {self.unknown_org.group}<br>"
                            f"Result: {result_word}<br>{result_sentence}</p>")

        self.prediction_text.setHtml(
            f"""
            <p><b>PREDICTED POTTERY TYPE</b></p>
            <p style="font-size: 14pt; font-weight: bold; color: #6c1d45;">
            {prediction}
            </p>

            <p><b>EVIDENCE FROM NEAREST NEIGHBORS</b><br>
            {escape(evidence_sentence)}</p>
            {knn_votes_html(self.neighbors, self.unknown_org)}
            {verification}
            {knn_neighbors_html(self.neighbors, self.unknown_org)}
            """
        )

        self.prediction_done = True
        # Reveal the test vessel's actual type and illustration in Lab C;
        # in Lab D, return to the unidentified vessel without assigning a label.
        self.show_current_vessel()

        self.update_button_states()
        self.request_redraw()

    def run_full_algorithm(self):
        if not self.unknown_org:
            return

        if self.x_trait() == self.y_trait():
            QMessageBox.warning(self, "Same Measurement", "Please choose two different measurements.")
            return

        self.show_known_organisms = True

        training_data = self.training_vessels()
        k = min(self.k_spinner.value(), len(training_data))
        self.neighbors = find_k_neighbors(training_data, self.unknown_org, k)

        self.show_nearest_neighbors = True
        self.predict_pottery_type()

    def show_current_vessel(self):
        """Return to the selected vessel, respecting each lab's reveal rule."""
        if not self.can_inspect_current_vessel():
            return
        self.selected_org = self.unknown_org
        if self.is_unidentified():
            self.info_panel.show_unidentified(self.unknown_org)
        else:
            self.info_panel.show_organism(self.unknown_org, self.x_trait(), self.y_trait())
        self.request_redraw()

    def inspect_neighbor_link(self, url):
        """Inspect a ranked neighbor directly, even when plot points overlap."""
        if not self.show_nearest_neighbors or url.scheme() != "neighbor":
            return
        try:
            rank = int(url.path())
        except (TypeError, ValueError):
            return
        if not 1 <= rank <= len(self.neighbors):
            return
        org = self.neighbors[rank - 1]
        self.selected_org = org
        self.info_panel.show_organism(org, self.x_trait(), self.y_trait())
        self.request_redraw()

    def handle_plot_click(self, event):
        # Only training vessels are opened by clicking plotted points.
        # The dedicated return button opens the selected target when allowed,
        # avoiding ambiguity when plot points overlap.
        visible_organisms = self.training_vessels() if self.show_known_organisms else []
        org = nearest_organism_from_click(event, visible_organisms)
        if org:
            self.selected_org = org
            self.info_panel.show_organism(org, self.x_trait(), self.y_trait())
            self.request_redraw()

    def add_stage_legend(self, ax):
        handles = []
        labels = []

        if self.show_known_organisms:
            for group in self.group_colors:
                handles.append(
                    Line2D(
                        [0], [0],
                        marker="o",
                        linestyle="None",
                        markerfacecolor=self.group_colors[group],
                        markeredgecolor=self.group_colors[group],
                        markersize=6,
                    )
                )
                labels.append(group)

        if self.unknown_org:
            handles.append(
                Line2D(
                    [0], [0],
                    marker="X",
                    linestyle="None",
                    markerfacecolor="black",
                    markeredgecolor="black",
                    markersize=6,
                )
            )
            labels.append("Unknown")

        if self.show_nearest_neighbors:
            handles.append(
                Line2D(
                    [0], [0],
                    marker="o",
                    linestyle="None",
                    markerfacecolor="none",
                    markeredgecolor="gold",
                    markeredgewidth=2,
                    markersize=8,
                )
            )
            labels.append("Nearest neighbors")

        if handles:
            ax.legend(
                handles,
                labels,
                loc="upper left",
                frameon=True,
                facecolor="white",
                edgecolor="#bbbbbb",
                fontsize=8,
            )

    def redraw_plot(self):
        if self._drawing:
            self.request_redraw()
            return

        self._drawing = True
        try:
            ax = self.canvas.axes
            ax.clear()

            if self.show_known_organisms:
                training_data = self.training_vessels()

                for org in training_data:
                    x, y = org.coords_scaled
                    color = self.group_colors.get(org.group, "grey")

                    size = 70 if org is self.selected_org else 42
                    edge = "black" if org is self.selected_org else "none"
                    lw = 1.8 if org is self.selected_org else 0

                    ax.scatter(
                        x, y,
                        c=color,
                        s=size,
                        alpha=0.85,
                        edgecolors=edge,
                        linewidths=lw,
                        zorder=2,
                    )

            if self.unknown_org:
                ux, uy = self.unknown_org.coords_scaled
                edge = "white" if self.unknown_org is self.selected_org else "none"
                lw = 1.0 if self.unknown_org is self.selected_org else 0

                ax.scatter(
                    ux,
                    uy,
                    c="black",
                    marker="X",
                    s=135,
                    edgecolors=edge,
                    linewidths=lw,
                    zorder=6,
                )

                if self.show_nearest_neighbors and self.neighbors:
                    for n in self.neighbors:
                        ax.scatter(
                            n.coords_scaled[0], n.coords_scaled[1],
                            s=165,
                            facecolors="none",
                            edgecolors="gold",
                            linewidth=2.4,
                            zorder=5,
                        )

            if not self.unknown_org:
                ax.set_title("Choose an Unknown Vessel", fontweight="bold")
            elif self.prediction_done:
                ax.set_title("Predicted Pottery Type", fontweight="bold")
            elif self.show_nearest_neighbors:
                ax.set_title("Nearest Neighbors Identified", fontweight="bold")
            elif self.show_known_organisms:
                ax.set_title("Known Vessels Added", fontweight="bold")
            else:
                ax.set_title("Unknown Vessel in Feature Space", fontweight="bold")

            ax.set_xlabel(trait_short(self.x_trait()), fontweight="bold")
            ax.set_ylabel(trait_short(self.y_trait()), fontweight="bold")
            ax.set_xlim(0.5, 3.35)
            ax.set_ylim(0.2, 3.2)
            ax.grid(True, linestyle="--", alpha=0.55)

            self.add_stage_legend(ax)

            self.canvas.fig.subplots_adjust(left=0.12, right=0.96, bottom=0.12, top=0.90)
            try:
                self.canvas.draw()
            except Exception:
                pass
        finally:
            self._drawing = False


# ---------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------
class CobberHumKPotteryApp(QMainWindow):
    def __init__(self):
        super().__init__()

        self.cobber_maroon = QColor(108, 29, 69)
        self.cobber_gold = QColor(234, 170, 0)
        self.lato_font = QFont("Lato")

        self.setWindowTitle("CobberHumKPottery")
        self.setGeometry(100, 100, 1320, 760)
        self.setFont(self.lato_font)

        tabs = QTabWidget()
        self.setCentralWidget(tabs)

        tabs.addTab(KMeansTab(MACRO_DATASET, self), "K-Means Clustering")
        tabs.addTab(KNNTab(MACRO_DATASET, self), "K-Nearest Neighbors (KNN)")


def apply_app_stylesheet(app: QApplication):
    app.setStyleSheet(
        """
        QWidget { color: #222222; background-color: #ffffff; }
        QMainWindow, QDialog { background-color: #ffffff; }
        QLabel { color: #222222; background-color: transparent; }
        QComboBox, QSpinBox, QTextEdit, QTextBrowser {
            background-color: #ffffff;
            color: #111111;
            border: 1px solid #a0a0a0;
            border-radius: 3px;
            padding: 3px 6px;
            selection-background-color: #6c1d45;
            selection-color: #ffffff;
        }
        QPushButton {
            background-color: #f7f7f7;
            color: #111111;
            border: 1px solid #9a9a9a;
            border-radius: 4px;
            padding: 6px 10px;
        }
        QPushButton:hover { background-color: #eeeeee; }
        QPushButton:pressed { background-color: #dddddd; }
        QGroupBox {
            border: 1px solid #bbbbbb;
            border-radius: 5px;
            margin-top: 8px;
            padding-top: 10px;
            font-weight: bold;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            subcontrol-position: top left;
            padding: 0px 5px;
            color: #6c1d45;
        }
        QTabWidget::pane { border: 1px solid #cccccc; }

        QTabBar::tab {
            min-width: 150px;
            padding: 8px 16px;
            font-size: 11pt;
            font-weight: normal;
            background: #8a8a8a;
            color: #ffffff;
            border: 1px solid #cccccc;
            border-bottom: 1px solid #cccccc;
            border-top-left-radius: 6px;
            border-top-right-radius: 6px;
            border-bottom-left-radius: 0px;
            border-bottom-right-radius: 0px;
            margin-right: 3px;
            margin-bottom: 0px;
        }

        QTabBar::tab:selected {
            background: #6c1d45;
            color: #ffffff;
            font-weight: bold;
            border-bottom: 0px solid #ffffff;
        }
        """
    )


if __name__ == "__main__":
    app = QApplication(sys.argv)
    apply_app_stylesheet(app)
    window = CobberHumKPotteryApp()
    window.show()
    sys.exit(app.exec())
