"""CobberHumGeometry — theater neighborhood and two-corpus comparison (October 2026).

Standalone classroom version; original Sandbox and Theater Map retained.

Expected project structure (the preview may live in any subfolder):
    CobberLearnHumanities/
        corpora/
            CobberHumGeometry_Section5_Theater_Corpus_v1.txt
            CobberHumGeometry_Section5_Target_Vocabulary_v1.txt
            CobberHumGeometry_Comparison_Public_Institutional.txt
            CobberHumGeometry_Comparison_Firsthand.txt

Run in PyCharm. To check file discovery without launching Qt, run:
    python CobberHumGeometry_Section5_Similarity_Aligned.py --check-data
    python CobberHumGeometry_Section5_Similarity_Aligned.py --self-test

The Sandbox uses an attraction-and-repulsion teaching analogy; the Theater Map
actually computes co-occurrence counts, PPMI and TruncatedSVD embeddings.
The full-space overview is a simplified 2D SVD view. The target-centered
neighborhood diagram depicts exact target-to-neighbor cosine distances, using
unit-normalized vectors; its angles and neighbor-to-neighbor distances are not
meaningful. Neighbor rankings use the complete 12D word embeddings.
"""

from __future__ import annotations

import html
import math
import random
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


CORPUS_FILENAME = "CobberHumGeometry_Section5_Distinct_Archive_Final_v7.txt"
PUBLIC_CORPUS_FILENAME = "CobberHumGeometry_Comparison_Public_Institutional.txt"
FIRSTHAND_CORPUS_FILENAME = "CobberHumGeometry_Comparison_Firsthand.txt"
THEATER_CORPUS_FILENAME = "CobberHumGeometry_Section5_Distinct_Archive_Final_v7.txt"
PUBLIC_CORPUS_FILENAME = "CobberHumGeometry_Comparison_Public_Institutional.txt"
FIRSTHAND_CORPUS_FILENAME = "CobberHumGeometry_Comparison_Firsthand.txt"
# Context words removed from counts, while their positions in the window remain unchanged.
CONTEXT_STOP_WORDS = set("a an and are as at be been being but by for from had has have he her hers him his i in into is it its me my nor not of on or our ours she so than that the their them there these they this those to was we were what when where which who whom why will with would you your".split())
VOCAB_FILENAME = "CobberHumGeometry_Section5_Target_Vocabulary_v1.txt"
CONTEXT_WINDOW = 4
SVD_DIMENSIONS = 12  # An exploratory choice for only 27 target words.
MIN_CONTEXT_FREQUENCY = 2  # Drop singleton context dimensions in this tiny corpus.
MAP_SEED = 2026  # Reproducible initial Sandbox scatter and SVD computation.


def locate_data(corpus_name: str = CORPUS_FILENAME) -> tuple[Path, Path]:
    """Find /CobberLearnHumanities/corpora even when this .py is in an app folder."""
    base = Path(__file__).resolve().parent
    checked = []
    for parent in (base, *base.parents):
        folder = parent / "corpora"
        checked.append(str(folder))
        corpus_file = folder / corpus_name
        vocab_file = folder / VOCAB_FILENAME
        if corpus_file.is_file() and vocab_file.is_file():
            return corpus_file, vocab_file
    raise FileNotFoundError(
        "I couldn't find both theater corpus files. Please place them in "
        "CobberLearnHumanities/corpora, keeping their exact filenames.\n"
        "I checked:\n  " + "\n  ".join(checked)
    )


WORD_RE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n\s*\n")


@dataclass(frozen=True)
class EvidencePair:
    left: str
    right: str
    sentence_id: int


@dataclass
class TheaterData:
    text: str
    vocabulary: list[str]
    sentences: list[str]
    tokens: list[list[str]]
    pairs: list[EvidencePair]
    frequencies: Counter

    @classmethod
    def load(cls, corpus_name: str = CORPUS_FILENAME) -> "TheaterData":
        corpus_file, vocab_file = locate_data(corpus_name)
        text = corpus_file.read_text(encoding="utf-8-sig").strip()
        vocabulary = [s.strip().lower() for s in vocab_file.read_text(encoding="utf-8-sig").splitlines()
                      if s.strip() and not s.lstrip().startswith("#")]
        if not text or not vocabulary:
            raise ValueError("The theater corpus and target vocabulary must not be empty.")
        if len(vocabulary) != len(set(vocabulary)):
            raise ValueError("The target-vocabulary file contains duplicate words.")
        if any(not WORD_RE.fullmatch(word) for word in vocabulary):
            raise ValueError("Vocabulary entries must each be one alphabetic word.")

        sentences = [piece.strip() for piece in SENTENCE_RE.split(text) if piece.strip()]
        tokens = [[w.group(0).lower() for w in WORD_RE.finditer(s)] for s in sentences]
        vocabulary_set = set(vocabulary)
        frequencies = Counter(w for sentence in tokens for w in sentence if w in vocabulary_set)
        missing = [w for w in vocabulary if frequencies[w] == 0]
        if missing:
            raise ValueError("These vocabulary words do not occur in the corpus: " + ", ".join(missing))

        pairs: list[EvidencePair] = []
        for sentence_id, words in enumerate(tokens):
            for i, left in enumerate(words):
                if left not in vocabulary_set:
                    continue
                # Count distance in the ORIGINAL sentence, including ordinary words.
                # Do not join words across sentence or paragraph boundaries.
                for j in range(i + 1, min(len(words), i + CONTEXT_WINDOW + 1)):
                    right = words[j]
                    if right in vocabulary_set and left != right:
                        pairs.append(EvidencePair(left, right, sentence_id))
        if not pairs:
            raise ValueError("No target-word pairs were found within the context window.")
        return cls(text, vocabulary, sentences, tokens, pairs, frequencies)

    def source_examples(self, word: str, other: str | None = None, maximum: int = 4) -> list[str]:
        result = []
        for sentence, words in zip(self.sentences, self.tokens):
            if word in words and (other is None or other in words):
                result.append(sentence)
            if len(result) >= maximum:
                break
        return result


def color_sentence(sentence: str, active_words: set[str]) -> str:
    """Safely highlight a pair in the original sentence, leaving the source intact."""
    cursor = 0
    output = []
    for match in WORD_RE.finditer(sentence):
        output.append(html.escape(sentence[cursor:match.start()]))
        part = html.escape(match.group(0))
        if match.group(0).lower() in active_words:
            part = f'<b style="color:#6C1D45;">{part}</b>'
        output.append(part)
        cursor = match.end()
    output.append(html.escape(sentence[cursor:]))
    return "".join(output)


# The full corpus model deliberately uses *all* sufficiently repeated words as
# potential context dimensions, not only the 27 words drawn on the map.
# Relative positions are based on the actual PPMI/SVD vectors; display uses SVD.
from typing import Any
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class EmbeddingResult:
    targets: list[str]
    contexts: list[str]
    counts: np.ndarray
    ppmi: np.ndarray
    embeddings: np.ndarray
    coordinates_2d: np.ndarray
    similarity: np.ndarray
    dimensions: int
    variance_ratio: float

    def top_neighbors(self, word: str, n: int = 5) -> list[tuple[str, float]]:
        i = self.targets.index(word)
        order = sorted((j for j in range(len(self.targets)) if j != i),
                       key=lambda j: (-self.similarity[i, j], self.targets[j]))
        return [(self.targets[j], float(self.similarity[i, j])) for j in order[:n]]

    def strongest_contexts(self, word: str, n: int = 6) -> list[tuple[str, float]]:
        i = self.targets.index(word)
        order = np.argsort(-self.ppmi[i], kind="stable")
        return [(self.contexts[j], float(self.ppmi[i, j]))
                for j in order if self.ppmi[i, j] > 0][:n]


def build_embeddings(data: TheaterData, window: int = CONTEXT_WINDOW,
                     min_context_frequency: int = MIN_CONTEXT_FREQUENCY,
                     dimensions: int = SVD_DIMENSIONS) -> EmbeddingResult:
    """Actual word-by-context count matrix -> PPMI -> truncated SVD -> 2D view.

    Sentence boundaries are honored and ordinary tokens still occupy window
    positions. Repeated occurrences, not unique sentence membership, count.
    PPMI uses log base 2, as in the book's Section 4 example.
    """
    targets = list(data.vocabulary)
    target_positions = {w: i for i, w in enumerate(targets)}
    corpus_frequencies = Counter(w for sentence in data.tokens for w in sentence)
    contexts = sorted(w for w, f in corpus_frequencies.items()
                      if f >= min_context_frequency and w not in CONTEXT_STOP_WORDS)
    if len(contexts) < 3 or len(targets) < 3:
        raise ValueError("Too few words remain to build the PPMI/SVD model.")
    context_positions = {w: j for j, w in enumerate(contexts)}
    counts = np.zeros((len(targets), len(contexts)), dtype=np.float64)
    for sentence in data.tokens:
        for i, target in enumerate(sentence):
            if target not in target_positions:
                continue
            row = target_positions[target]
            for j in range(max(0, i - window), min(len(sentence), i + window + 1)):
                if i != j:
                    col = context_positions.get(sentence[j])
                    if col is not None:
                        counts[row, col] += 1.0

    # Remove context dimensions that happen never to appear near any target.
    active = counts.sum(axis=0) > 0
    counts = counts[:, active]
    contexts = [w for w, keep in zip(contexts, active) if keep]
    totals = counts.sum(axis=1)
    if np.any(totals == 0):
        absent = [targets[i] for i in np.flatnonzero(totals == 0)]
        raise ValueError("No usable contexts for: " + ", ".join(absent))
    total = counts.sum()
    expected = totals[:, None] * counts.sum(axis=0)[None, :] / total
    ppmi = np.zeros_like(counts)
    observed = counts > 0
    ppmi[observed] = np.maximum(0.0, np.log2(counts[observed] / expected[observed]))
    if not np.any(ppmi):
        raise ValueError("PPMI matrix is zero; try a larger or more diverse corpus.")

    dimensions = min(dimensions, len(targets) - 1, len(contexts) - 1)
    if dimensions < 2:
        raise ValueError("Not enough matrix dimensions to compute the embedding.")
    svd = TruncatedSVD(n_components=dimensions, n_iter=12, random_state=MAP_SEED)
    vectors = svd.fit_transform(ppmi)
    if np.any(np.linalg.norm(vectors, axis=1) < 1e-10):
        raise ValueError("At least one word has a zero-length embedding.")
    similarities = cosine_similarity(vectors)
    # The same SVD idea supplies a 2D DISPLAY of the full word vectors.
    # Center the 12D embeddings and use SVD to find two display dimensions.
    # This changes only the picture, not the 12D embeddings or neighbor ranking.
    centered = vectors - vectors.mean(axis=0, keepdims=True)
    _, _, display_axes = np.linalg.svd(centered, full_matrices=False)
    projected = centered @ display_axes[:2].T
    return EmbeddingResult(targets, contexts, counts, ppmi, vectors, projected,
                           similarities, dimensions,
                           float(svd.explained_variance_ratio_.sum()))


def self_test() -> None:
    """Small numerical checks, and a real corpus end-to-end model check."""
    sandbox = TheaterData.load()
    assert len(sandbox.vocabulary) == 27
    data = TheaterData.load(THEATER_CORPUS_FILENAME)
    result = build_embeddings(data)
    assert result.counts.shape == (len(data.vocabulary), len(result.contexts))
    assert result.ppmi.shape == result.counts.shape
    assert result.embeddings.shape == (len(data.vocabulary), result.dimensions)
    assert result.coordinates_2d.shape == (len(data.vocabulary), 2)
    assert np.isfinite(result.coordinates_2d).all()
    # The screen coordinates are a view, not the similarity calculation.
    assert np.allclose(result.coordinates_2d.mean(axis=0), 0, atol=1e-9)
    assert np.isfinite(result.embeddings).all()
    assert (result.ppmi >= 0).all()
    assert (result.ppmi[result.counts == 0] == 0).all()
    assert np.allclose(result.similarity, result.similarity.T)
    assert np.allclose(np.diag(result.similarity), 1.0)
    assert len(result.top_neighbors("actor", 5)) == 5
    # The radial diagram accurately orders cosine similarity as distance from
    # a unit-normalized target vector. Bigger cosine = strictly smaller radius.
    ranked = result.top_neighbors('actor', 5)
    radii = [math.sqrt(max(0.0, 2.0 * (1.0 - score))) for _, score in ranked]
    assert all(a <= b + 1e-12 for a, b in zip(radii, radii[1:]))
    # Manually verify a source count in the original ±4-word window.
    r, c = result.targets.index("actor"), result.contexts.index("rehearsal")
    direct = sum(sum(1 for i, w in enumerate(s) if w == "actor"
                     for j in range(max(0, i - CONTEXT_WINDOW),
                                    min(len(s), i + CONTEXT_WINDOW + 1))
                     if j != i and s[j] == "rehearsal") for s in data.tokens)
    assert result.counts[r, c] == direct
    assert np.allclose(result.ppmi, np.maximum(0.0,
                       np.where(result.counts > 0,
                                np.log2(np.maximum(result.counts, 1) /
                                (result.counts.sum(axis=1, keepdims=True) *
                                 result.counts.sum(axis=0, keepdims=True) /
                                 result.counts.sum())), 0)))
    assert not any(w in CONTEXT_STOP_WORDS for w in result.contexts)
    print("SELF-TEST PASSED: large corpus -> window counts -> PPMI -> SVD -> cosine -> 2D SVD view")
    print(f"Matrix: {result.counts.shape}; SVD dimensions: {result.dimensions}; "
          f"2D projection: {result.coordinates_2d.shape}")
    for word in ("actor", "performer", "director", "crew", "applause", "critic"):
        neighbors = ", ".join(f"{w} ({score:.2f})" for w, score in result.top_neighbors(word, 3))
        print(f"{word}: {neighbors}")


if __name__ == "__main__" and "--self-test" in sys.argv:
    try:
        self_test()
    except Exception as exc:
        print(f"SELF-TEST FAILED: {exc}", file=sys.stderr)
        raise
    sys.exit(0)


if __name__ == "__main__" and "--check-data" in sys.argv:
    try:
        data = TheaterData.load()
        print(f"Data files found. {len(data.sentences)} sentences; "
              f"{len(data.vocabulary)} target words; "
              f"{len(data.pairs)} original-text context pairs "
              f"(window = {CONTEXT_WINDOW}).")
        print("Most frequent pairings:")
        for pair, number in Counter(tuple(sorted((p.left, p.right))) for p in data.pairs).most_common(8):
            print(f"  {pair[0]} / {pair[1]}: {number}")
    except Exception as exc:
        print(f"DATA CHECK FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
    sys.exit(0)


from PyQt6.QtCore import Qt, QTimer, QPointF, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPen, QPainter, QBrush
from PyQt6.QtWidgets import (
    QApplication, QComboBox, QGraphicsScene, QGraphicsTextItem, QGraphicsView,
    QGroupBox, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton,
    QTextEdit, QTabWidget, QVBoxLayout, QWidget, QTableWidget, QTableWidgetItem, QHeaderView, QFrame, QScrollArea,
)


def style_app(app: QApplication) -> None:
    """Reuse the project's branding when available; work standalone otherwise."""
    for parent in (Path(__file__).resolve().parent, *Path(__file__).resolve().parents):
        branding_file = parent / "cobber_hum_branding.py"
        if branding_file.exists():
            sys.path.insert(0, str(parent))
            try:
                from cobber_hum_branding import apply_app_stylesheet
                apply_app_stylesheet(app)
                return
            except Exception as exc:
                print(f"Branding not applied: {exc}", file=sys.stderr)
    app.setStyleSheet("QWidget { font-family: Lato, Arial, sans-serif; font-size: 11pt; } "
                      "QPushButton { padding: 6px 10px; } "
                      "QGroupBox { font-weight: bold; padding-top: 8px; }")


class SemanticMap(QGraphicsView):
    word_clicked = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.scene_map = QGraphicsScene(self)
        self.setScene(self.scene_map)
        self.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.nodes: dict[str, QGraphicsTextItem] = {}
        self.setMinimumSize(460, 340)

    def new_map(self, words: list[str], seed: int = MAP_SEED) -> None:
        self.scene_map.clear()
        self.nodes.clear()
        rng = random.Random(seed)
        for word in words:
            item = self.scene_map.addText(word, QFont("Lato", 16, QFont.Weight.Bold))
            item.setDefaultTextColor(QColor("#6C1D45"))
            item.setData(0, word)
            bounds = item.boundingRect()
            x = rng.uniform(-230, 230)
            y = rng.uniform(-180, 180)
            item.setPos(x - bounds.width() / 2, y - bounds.height() / 2)
            self.nodes[word] = item
        self.autofit()

    def center(self, word: str) -> QPointF:
        item = self.nodes[word]
        return item.pos() + QPointF(item.boundingRect().width() / 2,
                                    item.boundingRect().height() / 2)

    def move(self, word: str, delta: QPointF) -> None:
        item = self.nodes[word]
        item.setPos(item.pos() + delta)

    def set_active(self, active: set[str]) -> None:
        for word, item in self.nodes.items():
            item.setDefaultTextColor(QColor("#168152" if word in active else "#6C1D45"))

    def apply_attraction_repulsion(self, left: str, right: str,
                                   attraction: float = 0.08,
                                   repulsion: float = 1.2) -> None:
        p1, p2 = self.center(left), self.center(right)
        delta = (p2 - p1) * attraction
        self.move(left, delta)
        self.move(right, -delta)
        mid = (p1 + p2) / 2
        for word in self.nodes:
            if word == left or word == right:
                continue
            p = self.center(word)
            dx, dy = p.x() - mid.x(), p.y() - mid.y()
            distance = max(math.hypot(dx, dy), 1.0)
            self.move(word, QPointF(dx / distance * repulsion, dy / distance * repulsion))

    def neighbors(self, word: str, count: int = 5) -> list[str]:
        origin = self.center(word)
        distances = [(math.hypot((self.center(w) - origin).x(),
                                 (self.center(w) - origin).y()), w)
                     for w in self.nodes if w != word]
        return [w for _, w in sorted(distances)[:count]]

    def autofit(self) -> None:
        items = list(self.nodes.values())
        if not items:
            return
        rect = items[0].sceneBoundingRect()
        for item in items[1:]:
            rect = rect.united(item.sceneBoundingRect())
        rect.adjust(-45, -45, 45, 45)
        self.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)

    def mousePressEvent(self, event) -> None:
        item = self.itemAt(event.pos())
        if isinstance(item, QGraphicsTextItem) and item.data(0):
            self.word_clicked.emit(item.data(0))
        super().mousePressEvent(event)

    def wheelEvent(self, event) -> None:
        self.scale(1.15 if event.angleDelta().y() > 0 else 1 / 1.15,
                   1.15 if event.angleDelta().y() > 0 else 1 / 1.15)


    def show_embeddings(self, words: list[str], projected: np.ndarray) -> None:
        """Display a two-dimensional SVD view of the full word embeddings."""
        self.scene_map.clear()
        self.nodes.clear()
        max_extent = max(float(np.max(np.abs(projected))), 1e-9)
        scale = 250.0 / max_extent
        for word, (x, y) in zip(words, projected):
            item = self.scene_map.addText(word, QFont("Lato", 14, QFont.Weight.Bold))
            item.setDefaultTextColor(QColor("#6C1D45"))
            item.setData(0, word)
            bounds = item.boundingRect()
            item.setPos(float(x) * scale - bounds.width() / 2,
                        -float(y) * scale - bounds.height() / 2)
            self.nodes[word] = item
        self.autofit()

    def show_cosine_neighborhood(self, selected: str,
                                 neighbors: list[tuple[str, float]]) -> None:
        """Show *only* target-to-neighbor relationships with faithful radii.

        Cosine similarity is converted to Euclidean distance between unit-length
        embedding vectors: distance = sqrt(2 * (1 - cosine_similarity)).
        Five angles are assigned for readability. Thus target-to-neighbor
        distances are truthful, while angular orientation and distances between
        the displayed neighbors have no semantic interpretation. This is NOT
        a single global 2D projection of the original high-dimensional space.
        """
        self.scene_map.clear()
        self.nodes.clear()
        radius_scale = 190.0
        start_angle = -math.pi / 2
        directions = [start_angle + i * 2 * math.pi / max(1, len(neighbors))
                      for i in range(len(neighbors))]
        locations = []
        for (word, score), angle in zip(neighbors, directions):
            cosine_score = max(-1.0, min(1.0, float(score)))
            # Exact distance between normalized vectors, scaled for the screen.
            radius = radius_scale * math.sqrt(2.0 * (1.0 - cosine_score))
            x, y = radius * math.cos(angle), radius * math.sin(angle)
            locations.append((word, x, y))
            line = self.scene_map.addLine(
                0.0, 0.0, x, y,
                QPen(QColor(62, 105, 144, 115), 1.6, Qt.PenStyle.SolidLine)
            )
            line.setZValue(-2)

        def add_centered_label(word: str, x: float, y: float,
                               color: str, font_size: int,
                               display_text: str | None = None) -> None:
            item = self.scene_map.addText(display_text or word,
                                          QFont('Lato', font_size, QFont.Weight.Bold))
            item.setDefaultTextColor(QColor(color))
            item.setData(0, word)
            bounds = item.boundingRect()
            item.setPos(x - bounds.width() / 2, y - bounds.height() / 2)
            item.setZValue(15)
            self.nodes[word] = item

        for rank, (word, x, y) in enumerate(locations, 1):
            add_centered_label(word, x, y, '#3E6990', 16,
                               display_text=f'{rank}. {word}')
        add_centered_label(selected, 0.0, 0.0, '#6C1D45', 22)
        self.autofit()

    def highlight_embedding_words(self, selected: str, neighbors: list[str],
                                  neighborhood_only: bool = False) -> None:
        """Change emphasis and visibility without changing mathematical positions.

        Cobbermaroon = selected target; infoblue = its nearest neighbors;
        light gray = unrelated words, which may be hidden in neighborhood view.
        """
        neighbor_set = set(neighbors)
        for word, item in self.nodes.items():
            center = self.center(word)  # Preserve the exact center when font changes.
            if word == selected:
                item.setDefaultTextColor(QColor("#6C1D45"))
                item.setFont(QFont("Lato", 17, QFont.Weight.Bold))
                item.setZValue(30)
            elif word in neighbor_set:
                item.setDefaultTextColor(QColor("#3E6990"))
                item.setFont(QFont("Lato", 14, QFont.Weight.Bold))
                item.setZValue(20)
            else:
                item.setDefaultTextColor(QColor("#B3B3B3"))
                item.setFont(QFont("Lato", 13, QFont.Weight.Normal))
                item.setZValue(0)
            rect = item.boundingRect()
            item.setPos(center.x() - rect.width() / 2,
                        center.y() - rect.height() / 2)
            item.setVisible(not neighborhood_only or
                            word == selected or word in neighbor_set)

    def focus_embedding_words(self, selected: str, neighbors: list[str]) -> None:
        """Zoom to selected word plus ranked neighbors; don't move any word."""
        items = [self.nodes[w] for w in [selected] + neighbors if w in self.nodes]
        if not items:
            return
        rect = items[0].sceneBoundingRect()
        for item in items[1:]:
            rect = rect.united(item.sceneBoundingRect())
        rect.adjust(-65, -65, 65, 65)
        self.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)


class TabSandbox(QWidget):
    """Slow, inspectable teaching animation based on *actual* theater source pairs."""

    DESIRED_PAIRS = [
        ("actor", "performer"), ("actor", "rehearsal"),
        ("director", "cast"), ("director", "rehearsal"),
        ("stage", "cue"), ("cue", "lighting"),
        ("crew", "backstage"), ("costume", "crew"),
        ("props", "set"), ("opening", "audience"),
        ("audience", "applause"), ("review", "critic"),
        ("understudy", "director"), ("stage", "crew"),
        ("company", "rehearsal"),
    ]

    def __init__(self, data: TheaterData):
        super().__init__()
        self.data = data
        chosen = []
        self.pair_variants = []
        for first, second in self.DESIRED_PAIRS:
            pair = next((p for p in data.pairs if {p.left, p.right} == {first, second}), None)
            if pair:
                chosen.append(pair)
                variants = list(dict.fromkeys(p.sentence_id for p in data.pairs
                    if {p.left, p.right} == {first, second}))
                self.pair_variants.append(variants)
        if len(chosen) < 8:
            raise ValueError("The theater corpus no longer supplies enough Sandbox pairings.")
        self.examples = chosen
        self.words = list(dict.fromkeys(word for pair in self.examples for word in (pair.left, pair.right)))
        self.index = 0
        self.current_pair: EvidencePair | None = None
        self.frame = 0

        layout = QVBoxLayout(self)
        intro = QLabel("The original positions are arbitrary. Each click shows one observed "
                       "contextual pairing and animates a simple attraction-and-repulsion metaphor.")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        controls = QHBoxLayout()
        self.next_btn = QPushButton("Apply next contextual pair")
        self.next_btn.clicked.connect(self.start_step)
        self.full_pass_btn = QPushButton("Animate one full pass")
        self.full_pass_btn.setEnabled(False)
        self.full_pass_btn.setToolTip("Unlocks after you manually work through every pairing once.")
        self.full_pass_btn.clicked.connect(self.start_full_pass)
        reset_btn = QPushButton("Start over")
        reset_btn.clicked.connect(self.reset)
        controls.addWidget(self.next_btn)
        controls.addWidget(self.full_pass_btn)
        controls.addWidget(reset_btn)
        controls.addStretch()
        layout.addLayout(controls)
        self.pair_status = QLabel("")
        self.pair_status.setWordWrap(True)
        self.sentence_lbl = QLabel("")
        self.sentence_lbl.setWordWrap(True)
        self.sentence_lbl.setTextFormat(Qt.TextFormat.RichText)
        layout.addWidget(self.pair_status)
        layout.addWidget(self.sentence_lbl)
        self.map_view = SemanticMap()
        layout.addWidget(self.map_view)
        self.note = QLabel("Teaching model only: these movements do not implement PPMI or SVD.")
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self.timer = QTimer(self)
        self.timer.setInterval(25)
        self.timer.timeout.connect(self.animate_frame)
        self.tie_line = None
        self.automatic_remaining = 0
        self.manual_steps_completed = 0
        self.reset()

    def reset(self) -> None:
        self.timer.stop()
        self.current_pair = None
        self.index = 0
        self.automatic_remaining = 0
        self.manual_steps_completed = 0
        self.tie_line = None
        self.full_pass_btn.setEnabled(False)
        self.next_btn.setEnabled(True)
        self.map_view.new_map(self.words)
        self.update_labels()
        QTimer.singleShot(0, self.map_view.autofit)

    def update_labels(self) -> None:
        pair = self.examples[self.index % len(self.examples)]
        pass_no = self.index // len(self.examples) + 1
        self.pair_status.setText(f"Pass {pass_no} • Pair {(self.index % len(self.examples)) + 1} "
                                 f"of {len(self.examples)}: {pair.left} + {pair.right}")
        variants = self.pair_variants[self.index % len(self.examples)]
        sid = variants[(self.index // len(self.examples)) % len(variants)]
        self.sentence_lbl.setText(color_sentence(self.data.sentences[sid],
                                                {pair.left, pair.right}))

    def start_step(self) -> None:
        if self.current_pair is not None or self.automatic_remaining:
            return
        self.begin_pair()

    def start_full_pass(self) -> None:
        if (self.current_pair is not None or self.automatic_remaining or
                self.manual_steps_completed < len(self.examples)):
            return
        self.automatic_remaining = len(self.examples)
        self.begin_pair()

    def begin_pair(self) -> None:
        base_index = self.index % len(self.examples)
        base = self.examples[base_index]
        variants = self.pair_variants[base_index]
        sentence_id = variants[(self.index // len(self.examples)) % len(variants)]
        self.current_pair = EvidencePair(base.left, base.right, sentence_id)
        self.frame = 0
        self.map_view.set_active({self.current_pair.left, self.current_pair.right})
        self.next_btn.setEnabled(False)
        self.full_pass_btn.setEnabled(False)
        first = self.map_view.center(self.current_pair.left)
        second = self.map_view.center(self.current_pair.right)
        self.tie_line = self.map_view.scene_map.addLine(
            first.x(), first.y(), second.x(), second.y(),
            QPen(QColor("#3E6990"), 2, Qt.PenStyle.DashLine))
        self.tie_line.setZValue(-1)
        # Manual stepping stays at 25ms per frame; automated passes are faster.
        self.timer.start(10 if self.automatic_remaining else 25)

    def continue_full_pass(self) -> None:
        if self.current_pair is None and self.automatic_remaining:
            self.begin_pair()

    def animate_frame(self) -> None:
        if self.current_pair is None:
            self.timer.stop()
            return
        self.map_view.apply_attraction_repulsion(self.current_pair.left,
                                                  self.current_pair.right,
                                                  attraction=0.025,
                                                  repulsion=0.15)
        if self.tie_line is not None:
            first = self.map_view.center(self.current_pair.left)
            second = self.map_view.center(self.current_pair.right)
            self.tie_line.setLine(first.x(), first.y(), second.x(), second.y())
        self.frame += 1
        if self.frame >= 20:
            self.timer.stop()
            if self.tie_line is not None:
                self.map_view.scene_map.removeItem(self.tie_line)
                self.tie_line = None
            self.map_view.set_active(set())
            self.current_pair = None
            self.index += 1
            if self.automatic_remaining:
                self.automatic_remaining -= 1
            else:
                self.manual_steps_completed += 1
            self.map_view.autofit()
            self.update_labels()
            if self.automatic_remaining:
                # Wait until the next event-loop turn before animating next pair.
                QTimer.singleShot(0, self.continue_full_pass)
            else:
                self.next_btn.setEnabled(True)
                self.full_pass_btn.setEnabled(
                    self.manual_steps_completed >= len(self.examples))


class SimilarityBars(QWidget):
    """Clickable cosine bars. Use 0..1 unless a displayed neighbor is negative."""
    selected = pyqtSignal(str)

    def __init__(self, color="#3E6990", parent=None):
        super().__init__(parent)
        self.entries = []
        self.color = QColor(color)
        self.selected_word = None
        self.setMinimumHeight(245)  # Preserve the original bar-chart height.
        self.setMinimumWidth(290)

    def set_entries(self, entries):
        self.entries = list(entries)
        self.update()

    def set_selected(self, word):
        self.selected_word = word
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        width = self.width()
        left, right = 112, 62
        chart_width = max(60, width - left - right)
        signed = any(score < 0 for _, score in self.entries)
        zero = left + (chart_width / 2 if signed else 0)
        painter.setPen(QPen(QColor("#A0A0A0"), 1))
        painter.drawLine(int(zero), 26, int(zero), 218)
        painter.setFont(QFont("Lato", 10))
        painter.setPen(QColor("#666666"))
        if signed:
            painter.drawText(left - 5, 18, "−1")
            painter.drawText(int(zero) - 4, 18, "0")
        else:
            painter.drawText(left - 3, 18, "0")
        painter.drawText(int(left + chart_width) - 14, 18, "+1")
        for i, (word, score) in enumerate(self.entries):
            y = 42 + i * 35
            painter.setFont(QFont("Lato", 11, QFont.Weight.Bold))
            painter.setPen(QColor("#6C1D45") if word == self.selected_word else QColor("#3D3D3D"))
            painter.drawText(4, y + 15, word)
            if not word:
                continue
            length = score * chart_width / (2 if signed else 1)
            x = zero if length >= 0 else zero + length
            painter.fillRect(int(x), y, max(1, int(abs(length))), 20, self.color)
            painter.setFont(QFont("Lato", 10))
            painter.setPen(QColor("#3D3D3D"))
            painter.drawText(int(left + chart_width + 5), y + 15, f"{score:+.3f}")
        painter.end()

    def mousePressEvent(self, event):
        i = int((event.position().y() - 42) // 35)
        if 0 <= i < len(self.entries) and 42 + i * 35 <= event.position().y() <= 42 + i * 35 + 25:
            self.selected.emit(self.entries[i][0])
        super().mousePressEvent(event)


def wide_picker(items=None, width=185):
    picker = QComboBox()
    picker.setMinimumWidth(width)
    picker.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    picker.setMinimumContentsLength(19)
    if items:
        picker.addItems(items)
    picker.view().setMinimumWidth(width + 40)
    return picker


def compact_table(headers, rows, minimum_height=260):
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
    table.verticalHeader().hide()
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    table.setMinimumHeight(minimum_height)
    table.setAlternatingRowColors(True)
    fill_table(table, rows)
    return table


def fill_table(table, rows):
    table.setRowCount(len(rows))
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            item = QTableWidgetItem(str(value))
            table.setItem(i, j, item)


class TabExploreEmbeddings(QWidget):
    """Counts, PPMI, 12D SVD coordinates, and full-space cosine rankings."""
    def __init__(self, data):
        super().__init__()
        self.data, self.model = data, None
        main = QVBoxLayout(self)
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Explore word:"))
        self.word_picker = wide_picker(sorted(data.vocabulary))
        self.word_picker.setCurrentText("actor")
        self.word_picker.setEnabled(False)
        self.word_picker.currentTextChanged.connect(self.refresh)
        controls.addWidget(self.word_picker)
        self.build_btn = QPushButton("Build embeddings")
        self.build_btn.clicked.connect(self.build)
        controls.addWidget(self.build_btn)
        controls.addStretch()
        main.addLayout(controls)
        self.prompt = QLabel("Build the embeddings to see how one word becomes a numerical vector and acquires neighbors.")
        self.prompt.setWordWrap(True)
        main.addWidget(self.prompt)
        self.results = QWidget()
        body = QVBoxLayout(self.results)
        stats = QLabel("")
        self.stats = stats
        body.addWidget(stats)
        tables = QHBoxLayout()
        self.count_table = compact_table(["Context", "Count", "PPMI"], [["", "", ""] for _ in range(12)], 300)
        group_counts = QGroupBox("Context counts → PPMI")
        group_counts_layout = QVBoxLayout(group_counts)
        group_counts_layout.addWidget(self.count_table)
        group_counts_layout.addWidget(QLabel("The same context words appear in both numerical columns."))
        self.svd_table = compact_table(["Dimension", "SVD coordinate"], [["", ""] for _ in range(12)], 300)
        group_svd = QGroupBox("SVD embedding")
        group_svd_layout = QVBoxLayout(group_svd)
        group_svd_layout.addWidget(QLabel("New dimensions derived from the full matrix"))
        group_svd_layout.addWidget(self.svd_table)
        tables.addWidget(group_counts, 3)
        tables.addWidget(group_svd, 2)
        body.addLayout(tables)
        chart_section = QGroupBox("Five closest words: cosine similarity in all 12 dimensions")
        chart_layout = QVBoxLayout(chart_section)
        self.chart = SimilarityBars()
        self.chart.set_entries([("", 0.0) for _ in range(5)])
        self.chart.selected.connect(self.show_neighbor)
        chart_layout.addWidget(self.chart)
        self.selected_neighbor = QLabel("Click a bar to inspect the relationship.")
        self.selected_neighbor.setWordWrap(True)
        chart_layout.addWidget(self.selected_neighbor)
        body.addWidget(chart_section)
        main.addWidget(self.results, 1)

    def build(self):
        self.build_btn.setEnabled(False)
        try:
            self.model = build_embeddings(self.data)
        except Exception as exc:
            QMessageBox.critical(self, "Embedding calculation failed", str(exc))
            self.build_btn.setEnabled(True)
            return
        self.word_picker.setEnabled(True)
        self.build_btn.hide()
        self.prompt.hide()
        self.refresh(self.word_picker.currentText())

    def refresh(self, word):
        if self.model is None or word not in self.model.targets:
            return
        m = self.model
        index = m.targets.index(word)
        self.stats.setText(f"{len(m.contexts):,} context dimensions → {m.dimensions} SVD dimensions. "
            "All cosine similarities use the complete SVD embeddings; the 12D space cannot be fully graphed in 2D.")
        # Display the same 12 context columns for both Count and PPMI.
        # Choose substantial co-occurrence counts, with alphabetical ties.
        order = sorted(range(len(m.contexts)), key=lambda j: (-m.counts[index, j], m.contexts[j]))[:12]
        fill_table(self.count_table, [(m.contexts[j], int(m.counts[index,j]), f"{m.ppmi[index,j]:.3f}") for j in order])
        fill_table(self.svd_table, [(f"SVD {j+1}", f"{float(v):+.4f}") for j,v in enumerate(m.embeddings[index])])
        self.chart.set_entries(m.top_neighbors(word, 5))
        self.selected_neighbor.setText("Click a bar to inspect the relationship.")

    def show_neighbor(self, neighbor):
        word = self.word_picker.currentText()
        model = self.model
        score = float(model.similarity[model.targets.index(word), model.targets.index(neighbor)])
        self.selected_neighbor.setText(f"{word} ↔ {neighbor}: cosine similarity {score:.3f}, calculated from all 12 SVD coordinates.")


class TabCompareCorpora(QWidget):
    def __init__(self):
        super().__init__()
        self.models = self.datasets = None
        main = QVBoxLayout(self)
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Compare word:"))
        self.word_picker = wide_picker(["director"], 200)
        self.word_picker.setEnabled(False)
        self.word_picker.currentTextChanged.connect(self.refresh)
        controls.addWidget(self.word_picker)
        controls.addSpacing(16)
        controls.addWidget(QLabel("Compare relationship:"))
        self.neighbor_picker = wide_picker([], 200)
        self.neighbor_picker.setEnabled(False)
        self.neighbor_picker.currentTextChanged.connect(self.refresh_relationship)
        controls.addWidget(self.neighbor_picker)
        self.build_btn = QPushButton("Build both collections")
        self.build_btn.clicked.connect(self.build)
        controls.addWidget(self.build_btn)
        controls.addStretch()
        main.addLayout(controls)
        self.prompt = QLabel("What changes when the same word is learned from two different collections?")
        self.prompt.setWordWrap(True)
        main.addWidget(self.prompt)
        self.results = QWidget()
        results = QVBoxLayout(self.results)
        columns = QHBoxLayout()
        self.charts = []
        for i, title in enumerate(("Theater reviews and public records", "Firsthand experiences")):
            group = QGroupBox(title)
            inner = QVBoxLayout(group)
            chart = SimilarityBars("#3E6990" if i == 0 else "#6C1D45")
            chart.set_entries([("", 0.0) for _ in range(5)])
            chart.selected.connect(self.choose_neighbor)
            inner.addWidget(chart)
            self.charts.append(chart)
            columns.addWidget(group)
        results.addLayout(columns)
        self.overlap = QLabel("")
        results.addWidget(self.overlap)
        # Give the selected relationship a clearly aligned two-column display.
        self.relationship_heading = QLabel("")
        self.relationship_heading.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.relationship_heading.setStyleSheet("font-size: 17pt; font-weight: bold; color: #6C1D45;")
        results.addWidget(self.relationship_heading)

        comparison_row = QHBoxLayout()
        comparison_row.addStretch(1)
        self.relationship_scores = []
        for label_text, color in (("Theater reviews/public records", "#3E6990"),
                                  ("Firsthand", "#6C1D45")):
            panel = QWidget()
            panel.setMinimumWidth(230)
            panel_layout = QVBoxLayout(panel)
            panel_layout.setSpacing(1)
            name_label = QLabel(label_text)
            name_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            score_label = QLabel("")
            score_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            score_label.setStyleSheet(f"font-size: 22pt; font-weight: bold; color: {color};")
            panel_layout.addWidget(name_label)
            panel_layout.addWidget(score_label)
            comparison_row.addWidget(panel)
            self.relationship_scores.append(score_label)
        comparison_row.addStretch(1)
        results.addLayout(comparison_row)
        self.show_evidence_btn = QPushButton("Show source evidence")
        self.show_evidence_btn.setCheckable(True)
        self.show_evidence_btn.toggled.connect(self.toggle_evidence)
        results.addWidget(self.show_evidence_btn)
        self.evidence_row = QWidget()
        ev_layout = QHBoxLayout(self.evidence_row)
        self.evidence_boxes = []
        for title in ("Theater reviews and public records", "Firsthand source"):
            group = QGroupBox(title)
            lay = QVBoxLayout(group)
            editor = QTextEdit()
            editor.setReadOnly(True)
            editor.setMinimumHeight(155)
            lay.addWidget(editor)
            self.evidence_boxes.append(editor)
            ev_layout.addWidget(group)
        self.evidence_row.hide()
        results.addWidget(self.evidence_row)
        results.addStretch()
        main.addWidget(self.results, 1)

    def build(self):
        self.build_btn.setEnabled(False)
        try:
            data_a, data_b = TheaterData.load(PUBLIC_CORPUS_FILENAME), TheaterData.load(FIRSTHAND_CORPUS_FILENAME)
            if data_a.vocabulary != data_b.vocabulary:
                raise ValueError("The collections do not have the same target vocabulary.")
            self.datasets = (data_a, data_b)
            self.models = (build_embeddings(data_a), build_embeddings(data_b))
        except Exception as exc:
            QMessageBox.critical(self, "Comparison failed", str(exc))
            self.build_btn.setEnabled(True)
            return
        self.word_picker.blockSignals(True)
        self.word_picker.clear()
        self.word_picker.addItems(sorted(data_a.vocabulary))
        self.word_picker.setCurrentText("director")
        self.word_picker.blockSignals(False)
        self.word_picker.setEnabled(True)
        self.build_btn.hide()
        self.prompt.hide()
        self.refresh(self.word_picker.currentText())

    def refresh(self, word):
        if not self.models or word not in self.models[0].targets:
            return
        top = [m.top_neighbors(word, 5) for m in self.models]
        for chart, entries in zip(self.charts, top):
            chart.set_entries(entries)
        overlap = set(dict(top[0])) & set(dict(top[1]))
        self.overlap.setText(f"{len(overlap)} shared {'word' if len(overlap) == 1 else 'words'} among the five closest neighbors. Click a bar to investigate a relationship.")
        neighbors = list(dict.fromkeys([w for entries in top for w, _ in entries]))
        # Provide all 26 comparison targets, even ones that are not top-five.
        neighbors += [w for w in sorted(self.models[0].targets) if w != word and w not in neighbors]
        previous = self.neighbor_picker.currentText()
        self.neighbor_picker.blockSignals(True)
        self.neighbor_picker.clear()
        self.neighbor_picker.addItems(neighbors)
        self.neighbor_picker.setCurrentText(previous if previous in neighbors else neighbors[0])
        self.neighbor_picker.setEnabled(True)
        self.neighbor_picker.blockSignals(False)
        self.refresh_relationship(self.neighbor_picker.currentText())

    def choose_neighbor(self, neighbor):
        self.neighbor_picker.setCurrentText(neighbor)
        self.refresh_relationship(neighbor)

    def toggle_evidence(self, visible):
        self.evidence_row.setVisible(visible)
        self.show_evidence_btn.setText("Hide source evidence" if visible else "Show source evidence")
        if visible:
            self.refresh_evidence(self.neighbor_picker.currentText())

    def refresh_relationship(self, neighbor):
        if not self.models or not neighbor:
            return
        word = self.word_picker.currentText()
        scores = [float(m.similarity[m.targets.index(word), m.targets.index(neighbor)]) for m in self.models]
        self.relationship_heading.setText(f"{word} ↔ {neighbor}")
        for label, score in zip(self.relationship_scores, scores):
            label.setText(f"{score:+.3f}")
        for chart in self.charts:
            chart.set_selected(neighbor)
        if self.evidence_row.isVisible():
            self.refresh_evidence(neighbor)

    def refresh_evidence(self, neighbor):
        if not self.models or not neighbor or not self.evidence_row.isVisible():
            return
        word = self.word_picker.currentText()
        for data, model, editor in zip(self.datasets, self.models, self.evidence_boxes):
            score = model.similarity[model.targets.index(word), model.targets.index(neighbor)]
            # Direct co-occurrence is only one kind of evidence; show independent
            # word examples to avoid implying every similarity is direct.
            a = data.source_examples(word, maximum=2)
            b = data.source_examples(neighbor, maximum=2)
            chunks = [f"<b>{html.escape(word)} ↔ {html.escape(neighbor)}</b> · cosine {score:.3f}",
                "<p>These excerpts illustrate usage, not the complete contexts underlying the embedding.</p>",
                f"<b>{html.escape(word)}</b>"]
            chunks.extend(f"<p>{color_sentence(s, {word, neighbor})}</p>" for s in a)
            chunks.append(f"<b>{html.escape(neighbor)}</b>")
            chunks.extend(f"<p>{color_sentence(s, {word, neighbor})}</p>" for s in b)
            editor.setHtml("".join(chunks))


class MainWindow(QMainWindow):
    def __init__(self, data: TheaterData, full_data: TheaterData):
        super().__init__()
        self.setWindowTitle("CobberHumGeometry — Geometry of Language")
        self.resize(1170, 790)
        tabs = QTabWidget()
        self.setCentralWidget(tabs)
        tabs.addTab(TabSandbox(data), "Sandbox")
        tabs.addTab(TabExploreEmbeddings(full_data), "Explore Embeddings")
        tabs.addTab(TabCompareCorpora(), "Compare Collections")


def main() -> int:
    app = QApplication(sys.argv)
    style_app(app)
    try:
        data = TheaterData.load()
        full_data = TheaterData.load(THEATER_CORPUS_FILENAME)
    except Exception as exc:
        QMessageBox.critical(None, "Theater corpus unavailable", str(exc))
        return 1
    window = MainWindow(data, full_data)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())

