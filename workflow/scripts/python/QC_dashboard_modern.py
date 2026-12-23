import os
import math
import json
import hashlib
from pathlib import Path
import sys
import csv
import re
import shutil
import faulthandler
import traceback
from datetime import datetime

import numpy as np
import nibabel as nib

# -----------------------------------------------------------------------------
# Qt + VTK
# -----------------------------------------------------------------------------
try:
    from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal, QSettings
    from PyQt5.QtGui import QColor, QKeySequence, QPixmap, QImage, QPalette, QPen
    from PyQt5.QtWidgets import (
        QApplication,
        QMainWindow,
        QWidget,
        QFileDialog,
        QMessageBox,
        QLabel,
        QPushButton,
        QListWidget,
        QListWidgetItem,
        QHBoxLayout,
        QVBoxLayout,
        QStackedWidget,
        QShortcut,
        QSizePolicy,
        QComboBox,
        QSlider,
        QScrollArea,
        QDialog,
        QDialogButtonBox,
        QColorDialog,
        QSplitter, QTabWidget, QPlainTextEdit, QTableWidget, QTableWidgetItem, QHeaderView,
        QLineEdit, QProgressBar, QStyledItemDelegate, QStyle,
    )
except ImportError as e:
    raise SystemExit(
        "PyQt5 is not installed. Install it with:\n"
        "python -m pip install PyQt5\n\n"
        f"Details: {e}"
    )

try:
    import vtk
    from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
    from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy
except ImportError as e:
    raise SystemExit(
        "VTK is not available in this environment.\n"
        "Install it with: python -m pip install vtk\n\n"
        f"Details: {e}"
    )


class QCFileDelegate(QStyledItemDelegate):
    """Keep classification colors independent of Qt theme/selection rules."""
    COLOR_ROLE = Qt.UserRole + 17

    def paint(self, painter, option, index):
        color = index.data(self.COLOR_ROLE)
        if not color:
            super().paint(painter, option, index)
            return
        background = QColor(color)
        if not background.isValid():
            super().paint(painter, option, index)
            return
        # WCAG luminance: select black or white for maximum contrast.
        def linear(c):
            return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
        luminance = sum(w * linear(c) for w, c in zip(
            (0.2126, 0.7152, 0.0722), background.getRgbF()[:3]))
        foreground = QColor("black" if luminance > 0.179 else "white")
        painter.save()
        painter.setClipRect(option.rect)
        painter.fillRect(option.rect, background)
        rect = option.rect.adjusted(8, 0, -8, 0)
        painter.setFont(option.font)
        painter.setPen(foreground)
        text = option.fontMetrics.elidedText(str(index.data(Qt.DisplayRole) or ""), Qt.ElideRight, max(0, rect.width()))
        painter.drawText(rect, Qt.AlignVCenter | Qt.AlignLeft, text)
        if option.state & (QStyle.State_Selected | QStyle.State_MouseOver):
            pen = QPen(foreground)
            pen.setWidth(2 if option.state & QStyle.State_Selected else 1)
            painter.setPen(pen)
            painter.drawRect(option.rect.adjusted(1, 1, -2, -2))
        painter.restore()


class ZoomableImageView(QScrollArea):
    """A small 2D image viewer with fit-to-window and mouse-wheel zoom."""

    def __init__(self, placeholder="", parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setWidgetResizable(False)
        self.setMinimumSize(240, 200)
        self.setFrameShape(QScrollArea.NoFrame)
        self.setStyleSheet("background: black;")

        self.label = QLabel(placeholder)
        self.label.setAlignment(Qt.AlignCenter)
        self.label.setWordWrap(True)
        self.label.setMinimumSize(320, 220)
        self.label.setStyleSheet("background: black; color: white; padding: 18px;")
        self.setWidget(self.label)

        self._pixmap = None
        self._smooth = True
        self.zoom_factor = 1.0

    def set_image(self, pixmap, smooth=True, reset_zoom=False):
        self._pixmap = pixmap
        self._smooth = bool(smooth)
        if reset_zoom:
            self.zoom_factor = 1.0
        self.refresh_image()

    def clear_image(self, text=""):
        self._pixmap = None
        self.label.setPixmap(QPixmap())
        self.label.setText(text)
        self.label.setMinimumSize(max(self.viewport().width(), 320), max(self.viewport().height(), 220))
        self.label.adjustSize()

    def zoom_by(self, factor):
        if self._pixmap is None or self._pixmap.isNull():
            return
        self.zoom_factor = float(np.clip(self.zoom_factor * factor, 0.20, 10.0))
        self.refresh_image()

    def zoom_in(self):
        self.zoom_by(1.25)

    def zoom_out(self):
        self.zoom_by(0.80)

    def reset_zoom(self):
        self.zoom_factor = 1.0
        self.refresh_image()

    def refresh_image(self):
        if self._pixmap is None or self._pixmap.isNull():
            return

        viewport_size = self.viewport().size()
        pw = max(self._pixmap.width(), 1)
        ph = max(self._pixmap.height(), 1)
        vw = max(viewport_size.width() - 16, 50)
        vh = max(viewport_size.height() - 16, 50)

        fit_scale = min(vw / pw, vh / ph)
        scale = max(fit_scale * self.zoom_factor, 0.01)
        target_w = max(int(round(pw * scale)), 1)
        target_h = max(int(round(ph * scale)), 1)

        transform = Qt.SmoothTransformation if self._smooth else Qt.FastTransformation
        scaled = self._pixmap.scaled(
            target_w,
            target_h,
            Qt.KeepAspectRatio,
            transform,
        )
        self.label.setText("")
        self.label.setMinimumSize(0, 0)
        self.label.setPixmap(scaled)
        self.label.resize(scaled.size())

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if delta > 0:
            self.zoom_in()
        elif delta < 0:
            self.zoom_out()
        event.accept()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.refresh_image()


# Embedded mesh quality engine (from mesh_quality_analysis_metrics.py).
def clean_array(x) -> np.ndarray:
    """Flatten an array and keep only finite values."""
    arr = np.ravel(np.asarray(x, dtype=float))
    return arr[np.isfinite(arr)]


def safe_cbrt(x: float) -> float:
    """Safe cubic root."""
    if not np.isfinite(x):
        return np.nan
    return np.sign(x) * (abs(x) ** (1.0 / 3.0))


def get_vertices(mesh) -> np.ndarray:
    """Return vertices from the mesh object."""
    return np.asarray(mesh.vertices, dtype=float)


def get_faces(mesh) -> np.ndarray:
    """Return faces from the mesh object."""
    return np.asarray(mesh.faces, dtype=np.int64)


def compute_euler_number_from_arrays(vertices: np.ndarray, faces: np.ndarray) -> int:
    """Fallback Euler characteristic computation: V - E + F."""
    if len(faces) == 0:
        return int(len(vertices))

    edges = np.vstack([
        faces[:, [0, 1]],
        faces[:, [1, 2]],
        faces[:, [2, 0]],
    ])

    edges = np.sort(edges, axis=1)
    n_edges = len(np.unique(edges, axis=0))

    return int(len(vertices) - n_edges + len(faces))


# =============================================================================
# Custom metrics not directly provided by Trimesh
# =============================================================================

def triangle_angles_degrees(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute the three internal angles of each triangular face in degrees."""
    tri = vertices[faces]

    a = tri[:, 0, :]
    b = tri[:, 1, :]
    c = tri[:, 2, :]

    def angle_at(p, q, r):
        u = q - p
        v = r - p

        norm_u = np.linalg.norm(u, axis=1)
        norm_v = np.linalg.norm(v, axis=1)

        denom = norm_u * norm_v
        valid = denom > 0

        cosang = np.full(len(p), np.nan)
        cosang[valid] = np.sum(u[valid] * v[valid], axis=1) / denom[valid]
        cosang = np.clip(cosang, -1.0, 1.0)

        return np.degrees(np.arccos(cosang))

    angles = np.vstack([
        angle_at(a, b, c),
        angle_at(b, a, c),
        angle_at(c, a, b),
    ]).T

    return angles


def cotangent(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Compute cotangent of the angle between two vectors."""
    dot = np.sum(u * v, axis=1)
    cross_norm = np.linalg.norm(np.cross(u, v), axis=1)

    out = np.full(len(dot), np.nan)
    valid = cross_norm > 0
    out[valid] = dot[valid] / cross_norm[valid]

    return out


def vertex_mixed_voronoi_areas(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> np.ndarray:
    """
    Compute mixed Voronoi area per vertex.

    For non-obtuse triangles, the mixed Voronoi formula is used.
    For obtuse triangles, the triangle area is distributed as:
        - obtuse vertex: area / 2
        - other vertices: area / 4
    """
    n_vertices = len(vertices)
    vertex_area = np.zeros(n_vertices, dtype=float)

    if len(faces) == 0:
        return vertex_area

    tri = vertices[faces]

    v0 = tri[:, 0, :]
    v1 = tri[:, 1, :]
    v2 = tri[:, 2, :]

    e01 = v1 - v0
    e02 = v2 - v0
    e10 = v0 - v1
    e12 = v2 - v1
    e20 = v0 - v2
    e21 = v1 - v2

    face_area = 0.5 * np.linalg.norm(np.cross(e01, e02), axis=1)

    angles = triangle_angles_degrees(vertices, faces)
    obtuse = angles > 90.0
    has_obtuse = np.any(obtuse, axis=1)

    # Non-obtuse triangles
    non_obtuse_idx = np.where(~has_obtuse)[0]

    if len(non_obtuse_idx) > 0:
        idx = non_obtuse_idx

        cot0 = cotangent(e01[idx], e02[idx])
        cot1 = cotangent(e10[idx], e12[idx])
        cot2 = cotangent(e20[idx], e21[idx])

        l01_2 = np.sum(e01[idx] ** 2, axis=1)
        l02_2 = np.sum(e02[idx] ** 2, axis=1)
        l12_2 = np.sum(e12[idx] ** 2, axis=1)

        area0 = (l01_2 * cot2 + l02_2 * cot1) / 8.0
        area1 = (l01_2 * cot2 + l12_2 * cot0) / 8.0
        area2 = (l02_2 * cot1 + l12_2 * cot0) / 8.0

        np.add.at(vertex_area, faces[idx, 0], area0)
        np.add.at(vertex_area, faces[idx, 1], area1)
        np.add.at(vertex_area, faces[idx, 2], area2)

    # Obtuse triangles
    obtuse_idx = np.where(has_obtuse)[0]

    for fi in obtuse_idx:
        f = faces[fi]
        area = face_area[fi]
        obtuse_vertices = np.where(obtuse[fi])[0]

        if len(obtuse_vertices) == 0:
            continue

        obtuse_local = int(obtuse_vertices[0])

        for local_id, vertex_id in enumerate(f):
            if local_id == obtuse_local:
                vertex_area[vertex_id] += area / 2.0
            else:
                vertex_area[vertex_id] += area / 4.0

    return vertex_area


def compute_gi_proxy_from_slam_mesh(mesh, mesh_area: float) -> float:
    """
    Compute a simple GI proxy as mesh area divided by convex hull area.

    The convex hull is taken from the mesh object when available.
    """
    try:
        hull_area = float(mesh.convex_hull.area)
    except Exception:
        return np.nan

    if not np.isfinite(mesh_area) or not np.isfinite(hull_area) or hull_area <= 0:
        return np.nan

    return float(mesh_area / hull_area)


# =============================================================================
# Metric computation
# =============================================================================

def compute_loaded_mesh_metrics(mesh, mesh_path: Path, pipeline: str):
    mesh_path = Path(mesh_path)

    # -------------------------------------------------------------------------
    # Mesh arrays
    # -------------------------------------------------------------------------
    vertices = get_vertices(mesh)
    faces = get_faces(mesh)

    if vertices.size == 0 or faces.size == 0:
        raise ValueError(f"Empty mesh: {mesh_path}")

    # -------------------------------------------------------------------------
    # Trimesh-based metrics
    # -------------------------------------------------------------------------
    n_vertices = int(len(vertices))
    n_faces = int(len(faces))

    mesh_area = float(mesh.area)

    face_areas = clean_array(mesh.area_faces)
    face_area_mean = float(np.mean(face_areas)) if face_areas.size else np.nan

    edge_lengths = clean_array(mesh.edges_unique_length)
    edge_length_mean = float(np.mean(edge_lengths)) if edge_lengths.size else np.nan

    watertight = bool(getattr(mesh, "is_watertight", False))

    if watertight:
        volume = abs(float(mesh.volume))
        cbrt_volume = safe_cbrt(volume)
    else:
        volume = np.nan
        cbrt_volume = np.nan

    if hasattr(mesh, "euler_number"):
        euler_number = int(mesh.euler_number)
    else:
        euler_number = compute_euler_number_from_arrays(vertices, faces)

    GI = compute_gi_proxy_from_slam_mesh(mesh, mesh_area)

    # -------------------------------------------------------------------------
    # Metrics derived from mesh vertices / area
    # -------------------------------------------------------------------------
    bbox_min = np.min(vertices, axis=0)
    bbox_max = np.max(vertices, axis=0)
    diag_bbox = float(np.linalg.norm(bbox_max - bbox_min))

    sqrt_area = math.sqrt(mesh_area) if mesh_area > 0 else np.nan

    mean_edge_length_over_sqrt_area = (
        float(edge_length_mean / sqrt_area)
        if np.isfinite(edge_length_mean)
        and np.isfinite(sqrt_area)
        and sqrt_area > 0
        else np.nan
    )

    # -------------------------------------------------------------------------
    # Additional quality metrics not directly provided by Trimesh
    # -------------------------------------------------------------------------
    angles = triangle_angles_degrees(vertices, faces)
    valid_angles = clean_array(angles)

    percent_obtuse_angles = (
        float(100.0 * np.mean(valid_angles > 90.0))
        if valid_angles.size
        else np.nan
    )

    vertex_voronoi = clean_array(vertex_mixed_voronoi_areas(vertices, faces))
    vertex_voronoi_mean = (
        float(np.mean(vertex_voronoi))
        if vertex_voronoi.size
        else np.nan
    )

    return {
        "pipeline": pipeline,
        "mesh": mesh_path.name,
        "path": str(mesh_path),

        # Mesh quality metrics
        "percent_obtuse_angles": percent_obtuse_angles,
        "n_vertices": n_vertices,
        "n_faces": n_faces,
        "mesh_area": mesh_area,
        "GI": GI,
        "euler_number": euler_number,
        "watertight": watertight,

        # Sampling metrics
        "edge_length_mean": edge_length_mean,
        "face_area_mean": face_area_mean,
        "vertex_voronoi_mean": vertex_voronoi_mean,

        # Global size metrics
        "diag_bbox": diag_bbox,
        "sqrt_area": sqrt_area,
        "volume": volume,
        "cbrt_volume": cbrt_volume,

        # Compatibility aliases from previous metric scripts
        "mean_face_area": face_area_mean,
        "mean_edge_length_over_sqrt_area": mean_edge_length_over_sqrt_area,
    }



class MeshMetricsWorker(QThread):
    result = pyqtSignal(object, object, str)

    def __init__(self, key, path, arrays, parent=None):
        super().__init__(parent)
        self.key, self.path, self.arrays = key, path, arrays

    def run(self):
        try:
            # Use the exact geometry already loaded by the viewer, without
            # merging vertices or repairing topology before quality assessment.
            import trimesh
            mesh = trimesh.Trimesh(vertices=self.arrays[0], faces=self.arrays[1], process=False)
            row = compute_loaded_mesh_metrics(mesh, Path(self.path), "QC")
            self.result.emit(self.key, row, "")
        except Exception as exc:
            self.result.emit(self.key, None, str(exc))


BASIN_ROOT = ("/envau/work/meca/users/2025_laffite.z/code/these/"
              "benchmark/res/test_dce/derivatives/bdd")
TSV_COLUMNS = ["test", "sujet", "hemisphere", "bassin", "endpoints"]
ENDPOINT_CHOICES = [str(i) for i in range(1, 11)] + [">10", "ambigu"]


def scan_basins(root):
    """<root>/<test>/<hemisphere>/<sujet>/..._basin-<n>.png"""
    found = {}
    for path in Path(root).glob("*/*/*/*.png"):
        match = re.search(r"_basin-(\d+)\.png$", path.name)
        if match:
            test, side, subject = path.parts[-4:-1]
            found[(test, subject, side, match.group(1))] = path
    return found


def read_tsv(path):
    with open(path, newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if not set(TSV_COLUMNS) <= set(reader.fieldnames or []):
            raise ValueError("Colonnes inattendues dans {}".format(path))
        return {tuple(r[c] for c in TSV_COLUMNS[:4]): r["endpoints"] for r in reader}


def basin_selection(folder, available, tests, subjects, sides, n, seed):
    """
    ### REVIEW DES BASSINS - SÉLECTION COMMUNE À TOUS LES UTILISATEURS

    Tirage déterministe de n bassins indépendants pour chaque triplet
    (test, sujet, hémisphère). Le tirage dépend uniquement de la graine et
    du triplet : deux utilisateurs ayant accès au même dossier partagé
    obtiennent donc exactement les mêmes bassins, quel que soit leur nom
    ou l'ordre dans lequel ils ouvrent la revue.

    Le fichier selection_shared...tsv est partagé et figé après sa création.
    Le dossier de sortie doit donc être commun à tous les utilisateurs.
    """
    # IMPORTANT : ne pas inclure l'utilisateur, ni les filtres courants
    # (tests/sujets/hémisphères) dans l'identifiant du tirage.
    # Ainsi, sélectionner un sous-ensemble ne crée pas un nouveau tirage.
    params = json.dumps(["shared-per-test-subject-hemisphere", int(n), int(seed)])
    ident = hashlib.sha256(params.encode("utf-8")).hexdigest()[:8]
    path = Path(folder) / "selection_shared_n{}_seed{}_{}.tsv".format(n, seed, ident)

    if not path.exists():
        # Chaque test/sujet/hémisphère constitue son propre groupe.
        # Pseudo-tirage reproductible :
        # même seed + même groupe = mêmes n bassins pour tous les utilisateurs.
        groups = {}
        for test, subject, side, basin in available:
            groups.setdefault((test, subject, side), set()).add(str(basin))

        keys = []
        for (test, subject, side), basins in sorted(groups.items()):
            chosen = sorted(
                basins,
                key=lambda basin: hashlib.sha256(
                    "|".join((str(seed), test, subject, side, basin)).encode("utf-8")
                ).hexdigest(),
            )[:n]
            keys.extend((test, subject, side, basin) for basin in chosen)

        if not keys:
            raise ValueError("No basins are available for the selected filters.")

        try:
            with open(path, "x", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream, delimiter="\t")
                writer.writerow(TSV_COLUMNS)
                writer.writerows(list(k) + [""] for k in keys)
        except FileExistsError:
            # Un autre utilisateur a pu créer le fichier simultanément.
            pass

    # Les filtres de la boîte de dialogue servent uniquement à afficher
    # le sous-ensemble demandé, ils ne modifient jamais le tirage commun.
    selected = set(read_tsv(path))
    filtered = [
        key for key in sorted(selected)
        if key[0] in tests and key[1] in subjects and key[2] in sides
    ]
    if not filtered:
        raise ValueError("No basins are available for the selected filters.")
    return ident, filtered



class BasinDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Basin review")
        self.resize(820, 620)
        self.available = {}
        layout = QVBoxLayout(self)
        self.root_edit = QLineEdit(BASIN_ROOT)
        self.out_edit = QLineEdit(str(Path(BASIN_ROOT).parent / "review"))
        # ### REVIEW DES BASSINS : identifiant réservé au fichier d'annotations
        # (endpoints_<utilisateur>.tsv), jamais utilisé pour choisir les images.
        self.user_edit = QLineEdit(os.environ.get("USER") or os.environ.get("USERNAME", ""))
        self.n_edit = QLineEdit("10")
        for text, edit in (("Image folder", self.root_edit),
                           ("Shared review folder", self.out_edit),
                           ("User ID", self.user_edit),
                           ("Basins per test, subject and hemisphere", self.n_edit)):
            row = QHBoxLayout()
            label = QLabel(text)
            label.setMinimumWidth(210)
            row.addWidget(label)
            row.addWidget(edit, 1)
            if edit in (self.root_edit, self.out_edit):
                browse = QPushButton("Browse…")
                browse.clicked.connect(lambda _=False, e=edit: self.browse(e))
                row.addWidget(browse)
            layout.addLayout(row)
        self.root_edit.editingFinished.connect(self.load_root)

        columns = QHBoxLayout()
        layout.addLayout(columns, 1)
        self.lists = []
        for title in ("Tests", "Subjects", "Hemispheres"):
            column = QVBoxLayout()
            column.addWidget(QLabel(title))
            widget = QListWidget()
            column.addWidget(widget)
            toggle = QPushButton("Select all / none")
            toggle.clicked.connect(lambda _=False, w=widget: self.toggle_all(w))
            column.addWidget(toggle)
            columns.addLayout(column)
            self.lists.append(widget)

        box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        layout.addWidget(box)
        self.loaded_root = None
        self.load_root()

    def browse(self, edit):
        folder = QFileDialog.getExistingDirectory(self, "Select folder", edit.text())
        if folder:
            edit.setText(folder)
            self.load_root()

    def load_root(self):
        root = self.root_edit.text()
        if root == self.loaded_root:
            return
        self.loaded_root = root
        self.available = scan_basins(root) if os.path.isdir(root) else {}
        for position, widget in enumerate(self.lists):
            widget.clear()
            for value in sorted({k[position] for k in self.available}):
                item = QListWidgetItem(value)
                item.setCheckState(Qt.Checked)
                widget.addItem(item)

    @staticmethod
    def toggle_all(widget):
        items = [widget.item(i) for i in range(widget.count())]
        state = Qt.Unchecked if all(i.checkState() == Qt.Checked for i in items) else Qt.Checked
        for item in items:
            item.setCheckState(state)

    def checked(self):
        return [{w.item(i).text() for i in range(w.count())
                 if w.item(i).checkState() == Qt.Checked} for w in self.lists]


class QCViewer(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("QC dashboard")
        self.resize(1550, 950)

        self.folder = None
        self.mesh_reference_folder = None
        self.mesh_index = {}

        self.files = []
        self.current_index = 0
        self.ratings = {}
        self.orientations = {}
        self.qc_mode = "scores"

        self.current_actor = None
        self.scalar_bar = None
        self.wireframe = False

        # Current display state
        self.current_subject_key = None
        self.current_mesh = None
        self.current_mesh_path = None
        self.current_info_base = ""

        # Current texture state
        self.current_texture_path = None
        self.current_texture_component_index = None
        self.current_texture_arrays = []
        self.current_texture_labels = []

        # In-memory cache of textures already opened in the session.
        # key: (sub, ses, side) -> list of texture paths opened for this subject/session/side
        self.texture_cache = {}
        # path -> metadata / arrays kept in memory for quick switching
        self.texture_cache_entries = {}

        # Current NIfTI state
        self.current_nifti_path = None
        self.current_nifti_data = None
        self.current_nifti_spacing = (1.0, 1.0, 1.0)
        self.current_nifti_view = "axial"
        self.current_nifti_is_segmentation = False
        self.current_nifti_labels = []
        self._current_nifti_pixmap = None

        # Segmentation palette state
        self.segmentation_palette_name = "High contrast"
        self.custom_segmentation_colors = {}

        self.rating_colors = {
            1: "#e74c3c",  # Red
            2: "#f39c12",  # Orange
            3: "#f1c40f",  # Yellow
            4: "#3498db",  # Blue
            5: "#2ecc71",  # Green
        }

        self.output_root_name = "QC_dashboard"
        self.rating_folders = {
            1: "1",
            2: "2",
            3: "3",
            4: "4",
            5: "5",
        }
        self.orientation_folders = {name: name for name in ("axial", "coronal", "sagittal")}
        self.orientation_colors = {
            "sagittal": "#8e44ad", "axial": "#2980b9", "coronal": "#16a085"
        }
        self.screenshots_folder_name = "screenshots"
        self.endpoints = {}      # displayed file -> answer
        self.tsv_rows = {}       # (test, sujet, hemisphere, bassin) -> answer
        self.basin_keys = {}     # displayed file -> key
        self.basin_out = None
        self.endpoint_colors = {c: "#2563b8" for c in ENDPOINT_CHOICES}
        self.endpoint_colors[">10"] = "#7952a0"
        self.endpoint_colors["ambigu"] = "#b9770e"

        self._pending_rating_navigation = False
        self._build_ui()
        self._init_mesh_qc()
        self._build_vtk()
        self._build_shortcuts()
        saved = QSettings("SurfaceStudio", "QC Dashboard").value("appearance/theme", "Dark", type=str)
        index = self.theme_combo.findText(saved)
        self.theme_combo.blockSignals(True)
        self.theme_combo.setCurrentIndex(max(0, index))
        self.theme_combo.blockSignals(False)
        self.apply_theme(self.theme_combo.currentText())

    # =========================================================================
    # UI
    # =========================================================================

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(12, 10, 12, 8)
        root_layout.setSpacing(8)

        top_layout = QHBoxLayout()
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.setSpacing(8)
        root_layout.addLayout(top_layout)

        brand_label = QLabel("QC  /  Surface Studio")
        brand_label.setObjectName("brand")
        top_layout.addWidget(brand_label)

        self.open_button = QPushButton("Open QC folder")
        self.open_button.setMinimumWidth(138)
        self.open_button.clicked.connect(self.open_folder)
        top_layout.addWidget(self.open_button)

        self.mesh_folder_button = QPushButton("Choose reference mesh folder")
        self.mesh_folder_button.setMinimumWidth(210)
        self.mesh_folder_button.clicked.connect(self.choose_mesh_reference_folder)
        top_layout.addWidget(self.mesh_folder_button)

        # =========================================================================
        # ### REVIEW DES BASSINS - FONCTIONNALITÉ AJOUTÉE
        # Accès direct à l'annotation des endpoints des bassins sélectionnés.
        # =========================================================================
        basin_button = QPushButton("Basin review…")
        basin_button.clicked.connect(self.open_basin_review)
        top_layout.addWidget(basin_button)

        self.folder_label = QLabel("No folder selected")
        self.folder_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.folder_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        top_layout.addWidget(self.folder_label, 1)
        self.theme_combo = QComboBox()
        self.theme_combo.setMinimumWidth(150)
        self.theme_combo.addItems(["Dark", "Light", "Midnight Blue", "Graphite", "Nord", "Emerald", "Sunset Rose"])
        self.theme_combo.currentTextChanged.connect(self.apply_theme)
        top_layout.addWidget(self.theme_combo)
        focus = QPushButton("Focus view")
        focus.setCheckable(True)
        focus.toggled.connect(self.toggle_focus_view)
        top_layout.addWidget(focus)
        fullscreen = QPushButton("Full screen · F11")
        fullscreen.clicked.connect(self.toggle_full_screen)
        top_layout.addWidget(fullscreen)
        self.open_button.setObjectName("primary")

        self.main_splitter = QSplitter(Qt.Horizontal)
        self.main_splitter.setChildrenCollapsible(False)
        root_layout.addWidget(self.main_splitter, 1)

        left_widget = QWidget()
        left_widget.setMinimumWidth(150)
        left_layout = QVBoxLayout(left_widget)
        self.files_panel = left_widget
        left_widget.setObjectName("panel")
        self.main_splitter.addWidget(left_widget)

        title = QLabel("Files to review")
        title.setStyleSheet("font-size: 16px; font-weight: bold;")
        left_layout.addWidget(title)
        self.file_search = QLineEdit()
        self.file_search.setPlaceholderText("Search subjects or files…")
        self.file_search.setClearButtonEnabled(True)
        self.file_search.textChanged.connect(self.filter_review_files)
        left_layout.addWidget(self.file_search)
        self.review_progress = QProgressBar()
        self.review_progress.setRange(0, 100)
        self.review_progress.setFormat("%p% reviewed")
        left_layout.addWidget(self.review_progress)

        self.list_widget = QListWidget()
        self.list_widget.setItemDelegate(QCFileDelegate(self.list_widget))
        self.list_widget.currentRowChanged.connect(self.select_from_list)
        left_layout.addWidget(self.list_widget, 1)

        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_widget.setObjectName("panel")
        self.main_splitter.addWidget(right_widget)

        self.filename_label = QLabel("")
        self.filename_label.setAlignment(Qt.AlignCenter)
        self.filename_label.setWordWrap(True)
        self.filename_label.setStyleSheet("font-size: 14px; font-weight: bold;")
        right_layout.addWidget(self.filename_label)

        self.info_label = QLabel("")
        self.info_label.setAlignment(Qt.AlignCenter)
        self.info_label.setWordWrap(True)
        self.info_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.info_label.setStyleSheet("color: #8795a8;")
        right_layout.addWidget(self.info_label)

        # Viewer area + vertical slice slider (shown only for NIfTI 2D views)
        viewer_area = QWidget()
        viewer_area_layout = QHBoxLayout(viewer_area)
        viewer_area_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.addWidget(viewer_area, 1)

        self.viewer_stack = QStackedWidget()
        self.viewer_stack.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        viewer_area_layout.addWidget(self.viewer_stack, 1)

        self.slice_slider = QSlider(Qt.Vertical)
        self.slice_slider.setMinimum(0)
        self.slice_slider.setMaximum(0)
        self.slice_slider.setValue(0)
        self.slice_slider.setTickPosition(QSlider.TicksRight)
        self.slice_slider.setTickInterval(10)
        self.slice_slider.setMinimumWidth(34)
        self.slice_slider.valueChanged.connect(self.update_nifti_slice)
        self.slice_slider.hide()
        viewer_area_layout.addWidget(self.slice_slider)

        self.png_view = ZoomableImageView("Open a QC folder to begin\n\nLoad a review folder to start browsing images, segmentations and meshes.")
        self.png_label = self.png_view.label
        self.viewer_stack.addWidget(self.png_view)

        self.nifti_view_2d = ZoomableImageView("NIfTI viewer")
        self.nifti_label = self.nifti_view_2d.label
        self.viewer_stack.addWidget(self.nifti_view_2d)

        self.vtk_container = QWidget()
        self.vtk_layout = QVBoxLayout(self.vtk_container)
        self.vtk_layout.setContentsMargins(0, 0, 0, 0)
        self.viewer_stack.addWidget(self.vtk_container)

        # Anatomist-style NIfTI view selector
        self.nifti_controls_widget = QWidget()
        nifti_controls = QHBoxLayout(self.nifti_controls_widget)
        nifti_controls.setContentsMargins(0, 0, 0, 0)
        self.nifti_view_buttons = {}
        for label, view in [
            ("Axial", "axial"),
            ("Coronal", "coronal"),
            ("Sagittal", "sagittal"),
            ("3D", "3d"),
        ]:
            button = QPushButton(label)
            button.setCheckable(True)
            button.clicked.connect(lambda _checked=False, v=view: self.set_nifti_view(v))
            self.nifti_view_buttons[view] = button
            nifti_controls.addWidget(button)

        self.nifti_slice_label = QLabel("")
        self.nifti_slice_label.setAlignment(Qt.AlignCenter)
        nifti_controls.addWidget(self.nifti_slice_label, 1)
        self.nifti_controls_widget.hide()
        right_layout.addWidget(self.nifti_controls_widget)

        # Segmentation color palette controls
        self.palette_controls_widget = QWidget()
        palette_controls = QHBoxLayout(self.palette_controls_widget)
        palette_controls.setContentsMargins(0, 0, 0, 0)
        palette_controls.addWidget(QLabel("Segmentation palette:"))

        self.palette_combo = QComboBox()
        self.palette_combo.addItems([
            "High contrast",
            "Anatomist-like",
            "Colorblind-safe",
            "Pastel",
            "Custom",
        ])
        self.palette_combo.setCurrentText(self.segmentation_palette_name)
        self.palette_combo.currentTextChanged.connect(self.change_segmentation_palette)
        palette_controls.addWidget(self.palette_combo)

        self.edit_palette_button = QPushButton("Edit custom palette…")
        self.edit_palette_button.clicked.connect(self.edit_custom_segmentation_palette)
        palette_controls.addWidget(self.edit_palette_button)
        palette_controls.addStretch(1)
        self.palette_controls_widget.hide()
        right_layout.addWidget(self.palette_controls_widget)

        mesh_controls = QHBoxLayout()
        right_layout.addLayout(mesh_controls)

        self.reset_button = QPushButton("Reset view (R)")
        self.reset_button.clicked.connect(self.reset_3d_view)
        self.reset_button.setEnabled(False)
        mesh_controls.addWidget(self.reset_button)

        self.wireframe_button = QPushButton("Wireframe (W)")
        self.wireframe_button.clicked.connect(self.toggle_wireframe)
        self.wireframe_button.setEnabled(False)
        mesh_controls.addWidget(self.wireframe_button)

        self.screenshot_button = QPushButton("Screenshot (S)")
        self.screenshot_button.clicked.connect(self.take_screenshot)
        mesh_controls.addWidget(self.screenshot_button)

        self.zoom_in_button = QPushButton("Zoom +")
        self.zoom_in_button.setToolTip("Zoom in on PNG/JPEG images or 2D NIfTI slices (mouse wheel also works).")
        self.zoom_in_button.clicked.connect(lambda: self.zoom_2d_view(1.25))
        mesh_controls.addWidget(self.zoom_in_button)

        self.zoom_out_button = QPushButton("Zoom −")
        self.zoom_out_button.setToolTip("Zoom out on PNG/JPEG images or 2D NIfTI slices.")
        self.zoom_out_button.clicked.connect(lambda: self.zoom_2d_view(0.80))
        mesh_controls.addWidget(self.zoom_out_button)

        self.zoom_fit_button = QPushButton("Fit")
        self.zoom_fit_button.setToolTip("Fit the current PNG/JPEG image or 2D NIfTI slice to the window.")
        self.zoom_fit_button.clicked.connect(self.reset_2d_zoom)
        mesh_controls.addWidget(self.zoom_fit_button)

        texture_controls = QHBoxLayout()
        right_layout.addLayout(texture_controls)
        self.texture_array_label = QLabel("Mesh / texture view:")
        self.texture_array_label.setEnabled(False)
        texture_controls.addWidget(self.texture_array_label)

        self.texture_array_combo = QComboBox()
        self.texture_array_combo.setMinimumWidth(130)
        self.texture_array_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.texture_array_combo.setEnabled(False)
        self.texture_array_combo.setToolTip(
            "Switch between mesh only and any compatible texture already opened in this session."
        )
        self.texture_array_combo.currentIndexChanged.connect(self.change_texture_array)
        texture_controls.addWidget(self.texture_array_combo, 1)

        help_label = QLabel(
            "3D: left-drag = rotate | wheel = zoom | middle-drag = pan"
        )
        help_label.setStyleSheet("color: #8795a8;")
        help_label.setWordWrap(True)
        right_layout.addWidget(help_label)

        texture_controls.addWidget(QLabel("3D background:"))
        self.background_combo = QComboBox()
        for name, color in [("Black", "#0d0d12"), ("White", "#ffffff"),
                            ("Gray", "#808080"), ("Blue", "#3465a4"),
                            ("Red", "#c0392b"), ("Green", "#27864b"),
                            ("Yellow", "#f1d54a"), ("Pink", "#e99aba"),
                            ("Orange", "#eb9138"), ("Brown", "#795548"),
                            ("Purple", "#7952a0"), ("Cyan", "#55cbd5")]:
            self.background_combo.addItem(name, color)
            swatch = QPixmap(16, 16)
            swatch.fill(QColor(color))
            from PyQt5.QtGui import QIcon
            self.background_combo.setItemIcon(self.background_combo.count()-1, QIcon(swatch))
        self.background_combo.addItem("Custom…", None)
        self.background_combo.activated.connect(self.change_view_background)
        texture_controls.addWidget(self.background_combo)

        nav_layout = QHBoxLayout()
        right_layout.addLayout(nav_layout)

        prev_button = QPushButton("← Previous")
        prev_button.clicked.connect(self.previous_file)
        nav_layout.addWidget(prev_button)

        self.position_label = QLabel("0 / 0")
        self.position_label.setAlignment(Qt.AlignCenter)
        nav_layout.addWidget(self.position_label, 1)

        next_button = QPushButton("Next →")
        next_button.clicked.connect(self.next_file)
        nav_layout.addWidget(next_button)

        mode_layout = QHBoxLayout()
        mode_layout.addWidget(QLabel("QC mode:"))
        self.qc_mode_combo = QComboBox()
        self.qc_mode_combo.addItem("Scores (1–5)", "scores")
        self.qc_mode_combo.addItem("Orientation (Axial / Coronal / Sagittal)", "orientation")
        mode_layout.addWidget(self.qc_mode_combo)
        mode_layout.addStretch(1)
        right_layout.addLayout(mode_layout)

        self.qc_buttons_stack = QStackedWidget()
        right_layout.addWidget(self.qc_buttons_stack)
        score_widget = QWidget()
        rating_layout = QHBoxLayout(score_widget)
        rating_layout.setContentsMargins(0, 0, 0, 0)
        self.qc_buttons_stack.addWidget(score_widget)

        for rating, text in [(i, str(i)) for i in range(1, 6)]:
            button = QPushButton(text)
            button.setStyleSheet(
                "QPushButton {"
                f"background-color: {self.active_colors()[rating]};"
                "color: white; font-size: 14px; font-weight: bold;"
                "padding: 8px;"
                "}"
            )
            button.clicked.connect(lambda _checked=False, r=rating: self.rate_current(r))
            rating_layout.addWidget(button)

        orientation_widget = QWidget()
        orientation_layout = QHBoxLayout(orientation_widget)
        orientation_layout.setContentsMargins(0, 0, 0, 0)
        for orientation in self.orientation_folders:
            button = QPushButton(orientation.capitalize())
            button.setStyleSheet(
                "QPushButton { background-color: " + self.orientation_colors[orientation]
                + "; color: white; font-size: 14px; font-weight: bold; padding: 8px; }"
            )
            button.setToolTip("Copy the file to QC_dashboard/{} and advance.".format(orientation))
            button.clicked.connect(lambda _checked=False, o=orientation: self.classify_orientation(o))
            orientation_layout.addWidget(button)
        self.qc_buttons_stack.addWidget(orientation_widget)
        endpoint_widget = QWidget()
        endpoint_layout = QHBoxLayout(endpoint_widget)
        endpoint_layout.setContentsMargins(0, 0, 0, 0)
        for choice in ENDPOINT_CHOICES:
            button = QPushButton("Ambigu" if choice == "ambigu" else choice)
            button.setStyleSheet(
                "QPushButton { background-color: " + self.endpoint_colors[choice]
                + "; color: white; font-size: 14px; font-weight: bold; padding: 8px 2px; }")
            button.clicked.connect(lambda _checked=False, c=choice: self.annotate_endpoint(c))
            endpoint_layout.addWidget(button)
        self.qc_buttons_stack.addWidget(endpoint_widget)
        self.qc_mode_combo.currentIndexChanged.connect(self.change_qc_mode)

        self.stats_label = QLabel("")
        self.stats_label.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(self.stats_label)

        footer = QLabel(
            "Supported: PNG/JPEG images (.png, .jpg, .jpeg) • NIfTI volumes/segmentations (.nii, .nii.gz) • "
            "GIFTI meshes/textures (.gii) • legacy VTK meshes (.vtk) • "
            "2D mouse wheel = zoom"
        )
        footer.setAlignment(Qt.AlignCenter)
        footer.setStyleSheet("color: #8795a8; font-size: 11px; padding-top: 4px;")
        root_layout.addWidget(footer)

    def filter_review_files(self, text):
        query = text.strip().casefold()
        for i in range(self.list_widget.count()):
            item = self.list_widget.item(i)
            item.setHidden(bool(query) and query not in item.text().casefold())

    def toggle_focus_view(self, enabled):
        if enabled:
            self._focus_visibility = (self.files_panel.isVisible(), self.mesh_qc_panel.isVisible())
            self.files_panel.hide()
            self.mesh_qc_panel.hide()
        else:
            left, right = getattr(self, "_focus_visibility", (True, True))
            self.files_panel.setVisible(left)
            self.mesh_qc_panel.setVisible(right)

    def apply_theme(self, name):
        themes = {
            "Dark": {
                "bg": "#10141c", "panel": "#181f2a", "field": "#111823", "text": "#e5eaf2",
                "muted": "#a5b2c5", "border": "#303b4b", "hover": "#29384b", "selection": "#244d70",
                "accent": "#4298ed", "primary": "#2563b8", "primary_hover": "#3479ce",
            },
            "Light": {
                "bg": "#edf1f6", "panel": "#ffffff", "field": "#f5f7fa", "text": "#243247",
                "muted": "#64748b", "border": "#d3dce7", "hover": "#e4edf7", "selection": "#c8def5",
                "accent": "#3b82f6", "primary": "#2563b8", "primary_hover": "#3479ce",
            },
            "Midnight Blue": {
                "bg": "#0b1220", "panel": "#111b2e", "field": "#0f1727", "text": "#e8eef9",
                "muted": "#9db0cc", "border": "#23324f", "hover": "#182742", "selection": "#193b69",
                "accent": "#60a5fa", "primary": "#1d4ed8", "primary_hover": "#2563eb",
            },
            "Graphite": {
                "bg": "#141414", "panel": "#1d1d1f", "field": "#111111", "text": "#f2f2f2",
                "muted": "#b3b3b8", "border": "#34343a", "hover": "#25252b", "selection": "#3a3a44",
                "accent": "#8ab4f8", "primary": "#4b5563", "primary_hover": "#5f6a7a",
            },
            "Nord": {
                "bg": "#2e3440", "panel": "#3b4252", "field": "#2a303b", "text": "#eceff4",
                "muted": "#d8dee9", "border": "#4c566a", "hover": "#434c5e", "selection": "#5e81ac",
                "accent": "#88c0d0", "primary": "#5e81ac", "primary_hover": "#6c92bf",
            },
            "Emerald": {
                "bg": "#0d1512", "panel": "#13201b", "field": "#101915", "text": "#ebfff7",
                "muted": "#a5cdbd", "border": "#234136", "hover": "#183126", "selection": "#1f5f49",
                "accent": "#34d399", "primary": "#059669", "primary_hover": "#10b981",
            },
            "Sunset Rose": {
                "bg": "#191117", "panel": "#231722", "field": "#170f16", "text": "#f9edf3",
                "muted": "#d3adbd", "border": "#4a2a3d", "hover": "#341f31", "selection": "#6b3158",
                "accent": "#f472b6", "primary": "#db2777", "primary_hover": "#ec4899",
            },
        }
        if name not in themes:
            name = "Dark"
        self.current_theme_name = name
        t = themes[name]
        bg, panel, field, text, muted, border, hover, selection, accent, primary, primary_hover = (
            t["bg"], t["panel"], t["field"], t["text"], t["muted"], t["border"], t["hover"], t["selection"], t["accent"], t["primary"], t["primary_hover"])
        QSettings("SurfaceStudio", "QC Dashboard").setValue("appearance/theme", name)
        app = QApplication.instance()
        palette = QPalette()
        for role, value in ((QPalette.Window, bg), (QPalette.WindowText, text),
                            (QPalette.Base, field), (QPalette.AlternateBase, panel),
                            (QPalette.Text, text), (QPalette.Button, panel),
                            (QPalette.ButtonText, text), (QPalette.Highlight, selection),
                            (QPalette.HighlightedText, text), (QPalette.ToolTipBase, panel),
                            (QPalette.ToolTipText, text), (QPalette.Link, accent),
                            (QPalette.PlaceholderText, muted)):
            palette.setColor(role, QColor(value))
        for role in (QPalette.Text, QPalette.WindowText, QPalette.ButtonText):
            palette.setColor(QPalette.Disabled, role, QColor(muted))
        app.setPalette(palette)
        app.setStyleSheet(f"""
            QMainWindow, QWidget {{ color: {text}; font-family: 'Segoe UI', 'DejaVu Sans'; font-size: 12px; }}
            QMainWindow, QMainWindow > QWidget, QDialog, QFileDialog {{ background: {bg}; }}
            QTreeView, QListView, QTableView {{ background: {field}; alternate-background-color: {panel}; color: {text}; border: 1px solid {border}; selection-background-color: {selection}; selection-color: {text}; }}
            QTreeView::item:hover, QListView::item:hover {{ background: {hover}; }}
            QScrollBar:vertical {{ background: {field}; width: 12px; }}
            QScrollBar:horizontal {{ background: {field}; height: 12px; }}
            QScrollBar::handle {{ background: {border}; border-radius: 5px; min-height: 20px; min-width: 20px; }}
            QScrollBar::add-line, QScrollBar::sub-line {{ width: 0px; height: 0px; }}
            QScrollBar::add-page, QScrollBar::sub-page {{ background: {field}; }}
            QWidget#panel {{ background: {panel}; border: 1px solid {border}; border-radius: 12px; }}
            QLabel#brand {{ font-size: 22px; font-weight: 800; color: {accent}; padding: 4px 6px; }}
            QPushButton, QComboBox, QLineEdit {{ background: {field}; border: 1px solid {border}; border-radius: 8px; padding: 7px 10px; min-height: 18px; }}
            QPushButton:hover, QComboBox:hover {{ background: {hover}; border-color: {accent}; }}
            QPushButton:pressed, QPushButton:checked {{ background: {selection}; }}
            QPushButton:disabled, QComboBox:disabled {{ color: {muted}; border-color: {border}; }}
            QPushButton#primary {{ background: {primary}; color: white; font-weight: 700; border: 1px solid {accent}; }}
            QPushButton#primary:hover {{ background: {primary_hover}; }}
            QLineEdit:focus, QComboBox:focus {{ border-color: {accent}; }}
            QComboBox QAbstractItemView, QMenu {{ background: {panel}; color: {text}; selection-background-color: {selection}; border: 1px solid {border}; }}
            QMenuBar {{ background: {bg}; color: {text}; }}
            QMenuBar::item:selected {{ background: {hover}; }}
            QListWidget, QTableWidget, QPlainTextEdit {{ background: {field}; alternate-background-color: {panel}; border: 1px solid {border}; border-radius: 8px; selection-background-color: {selection}; selection-color: {text}; gridline-color: {border}; }}
            QListWidget::item {{ padding: 7px 5px; border-bottom: 1px solid {border}; }}
            QListWidget::item:hover {{ background: {hover}; }}
            QListWidget::item:selected {{ background: {selection}; color: {text}; border-left: 3px solid {accent}; }}
            QHeaderView {{ background: {panel}; }}
            QHeaderView::section {{ background: {panel}; color: {muted}; padding: 7px; border: 0; border-bottom: 1px solid {border}; font-weight: 700; }}
            QTableCornerButton::section {{ background: {panel}; border: 0; border-bottom: 1px solid {border}; border-right: 1px solid {border}; }}
            QTabWidget::pane {{ border: 1px solid {border}; border-radius: 8px; top: -1px; }}
            QTabBar::tab {{ background: {field}; padding: 9px 12px; color: {muted}; border-top-left-radius: 8px; border-top-right-radius: 8px; }}
            QTabBar::tab:selected {{ color: {text}; background: {panel}; border-bottom: 2px solid {accent}; }}
            QSplitter::handle {{ background: {bg}; width: 6px; }}
            QSplitter::handle:hover {{ background: {accent}; }}
            QProgressBar {{ background: {field}; border: 1px solid {border}; border-radius: 6px; text-align: center; min-height: 18px; }}
            QProgressBar::chunk {{ background: {accent}; border-radius: 5px; }}
            QToolTip {{ color: {text}; background: {panel}; border: 1px solid {border}; }}
        """)

    def _init_mesh_qc(self):
        self.qc_cache = {}
        self.qc_worker = None
        self.qc_key = None
        self.qc_row = None
        self.qc_metadata = None
        self.qc_reference = []
        panel = QWidget()
        panel.setObjectName("panel")
        panel.setMinimumWidth(230)
        self.mesh_qc_panel = panel
        layout = QVBoxLayout(panel)
        heading = QLabel("Mesh QC | Quantitative analysis")
        heading.setWordWrap(True)
        heading.setStyleSheet("font-size: 16px; font-weight: bold;")
        layout.addWidget(heading)
        self.mesh_qc_status = QLabel("Select a surface or texture")
        self.mesh_qc_status.setWordWrap(True)
        layout.addWidget(self.mesh_qc_status)
        self.mesh_qc_tabs = QTabWidget()
        layout.addWidget(self.mesh_qc_tabs)
        self.mesh_qc_table = QTableWidget(0, 3)
        self.mesh_qc_table.setHorizontalHeaderLabels(["Metric", "Value", "Reference QC"])
        self.mesh_qc_table.setCornerButtonEnabled(False)
        header = self.mesh_qc_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.Stretch)
        header.setStretchLastSection(True)
        self.mesh_qc_table.setColumnHidden(2, True)
        self.mesh_qc_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.mesh_qc_table.setAlternatingRowColors(True)
        self.mesh_qc_table.verticalHeader().hide()
        self.mesh_qc_table.setShowGrid(False)
        self.mesh_qc_table.verticalHeader().setDefaultSectionSize(32)
        self.mesh_qc_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.mesh_qc_tabs.addTab(self.mesh_qc_table, "Metrics")
        self.mesh_qc_params = QPlainTextEdit()
        self.mesh_qc_params.setReadOnly(True)
        self.mesh_qc_tabs.addTab(self.mesh_qc_params, "Generation")
        for label, callback in [("Compute / refresh metrics", self.refresh_mesh_qc),
                                ("Load reference per-mesh CSV", self.load_qc_reference),
                                ("Export current QC report", self.export_mesh_qc)]:
            button = QPushButton(label)
            button.clicked.connect(lambda checked=False, cb=callback: cb())
            layout.addWidget(button)
        self.mesh_qc_ref_label = QLabel("No reference cohort selected")
        self.mesh_qc_ref_label.setWordWrap(True)
        layout.addWidget(self.mesh_qc_ref_label)
        self.main_splitter.addWidget(panel)
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setStretchFactor(2, 0)
        self.main_splitter.setSizes([260, 850, 400])
        view_menu = self.menuBar().addMenu("View")
        action = view_menu.addAction("Show mesh metrics")
        action.setCheckable(True)
        action.setChecked(True)
        action.toggled.connect(panel.setVisible)
        full = view_menu.addAction("Toggle full screen")
        full.setShortcut(QKeySequence("F11"))
        full.triggered.connect(self.toggle_full_screen)

    def refresh_mesh_qc(self):
        self.qc_key = self.qc_row = self.qc_metadata = None
        self.mesh_qc_table.setRowCount(0)
        self.mesh_qc_params.clear()
        if not self.current_mesh_path or self.current_mesh is None:
            self.mesh_qc_status.setText("No file-backed mesh selected")
            return
        path = str(Path(self.current_mesh_path).resolve())
        try:
            stat = Path(path).stat()
            self.qc_key = (path, stat.st_mtime_ns, stat.st_size)
            sidecar = Path(path + ".json")
            if sidecar.exists():
                try:
                    meta = json.loads(sidecar.read_text(encoding="utf-8"))
                    if meta.get("mesh_sha256") != hashlib.sha256(Path(path).read_bytes()).hexdigest():
                        raise ValueError("Mesh fingerprint does not match metadata")
                    self.qc_metadata = meta
                    self.mesh_qc_params.setPlainText(json.dumps(meta, indent=2))
                except Exception as exc:
                    self.mesh_qc_params.setPlainText("Unverified metadata: " + str(exc))
            else:
                self.mesh_qc_params.setPlainText("Generation parameters unknown: no JSON sidecar. Defaults are not evidence of actual settings.")
            if self.qc_key in self.qc_cache:
                self._show_mesh_qc(self.qc_cache[self.qc_key])
                return
            self.mesh_qc_status.setText(Path(path).name + " | Computing metrics...")
            if self.qc_worker is None:
                self.qc_worker = MeshMetricsWorker(self.qc_key, path, self.current_mesh, self)
                self.qc_worker.result.connect(self._mesh_qc_result)
                self.qc_worker.finished.connect(self._mesh_qc_finished)
                self.qc_worker.start()
        except Exception as exc:
            self.mesh_qc_status.setText(str(exc))

    def _mesh_qc_result(self, key, row, error):
        if row is not None:
            self.qc_cache[key] = row
        if key == self.qc_key:
            if error:
                self.mesh_qc_status.setText("Metric calculation failed: " + error)
            else:
                self._show_mesh_qc(row)

    def _mesh_qc_finished(self):
        worker = self.qc_worker
        self.qc_worker = None
        if worker is not None:
            key = worker.key
            worker.deleteLater()
            if self.qc_key is not None and key != self.qc_key:
                self.refresh_mesh_qc()

    def _show_mesh_qc(self, row):
        self.qc_row = row
        self.mesh_qc_status.setText(row["mesh"] + " | Metrics available")
        keys = [k for k in row if k not in ("mesh", "path", "pipeline")]
        self.mesh_qc_table.setRowCount(len(keys))
        for i, key in enumerate(keys):
            value = row[key]
            flag = self._qc_reference_flag(key, value)
            shown = ("Yes" if value else "No") if isinstance(value, bool) else (f"{value:.6g}" if np.isfinite(value) else "N/A")
            for j, text in enumerate((key, shown, flag)):
                item = QTableWidgetItem(str(text))
                if j == 1:
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                if j == 2:
                    if flag.startswith(("Outlier", "Open:")):
                        item.setForeground(QColor("#e78b45"))
                    elif flag.startswith(("Closed", "Within")):
                        item.setForeground(QColor("#2da77c"))
                self.mesh_qc_table.setItem(i, j, item)

    def _qc_reference_flag(self, key, value):
        if key == "watertight":
            return "Closed" if value else "Open: inspect"
        if not np.isfinite(value):
            return "Not available"
        values = []
        for row in self.qc_reference:
            try:
                v = float(row[key])
                if np.isfinite(v):
                    values.append(v)
            except (KeyError, ValueError, TypeError):
                pass
        if len(values) < 4:
            return "No reference (n<4)"
        q1, q3 = np.percentile(values, [25, 75])
        iqr = q3 - q1
        if value < q1 - 1.5 * iqr or value > q3 + 1.5 * iqr:
            return f"Outlier (n={len(values)})"
        return f"Within IQR fences (n={len(values)})"

    def load_qc_reference(self):
        path, _ = QFileDialog.getOpenFileName(self, "Reference per-mesh CSV", "", "CSV (*.csv)")
        if not path:
            return
        try:
            with open(path, newline="", encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            if not rows or "n_vertices" not in rows[0]:
                raise ValueError("Select a per-mesh metrics CSV, not a summary CSV")
            pipelines = sorted(set(r.get("pipeline", "") for r in rows))
            if len(pipelines) > 1:
                from PyQt5.QtWidgets import QInputDialog
                pipeline, ok = QInputDialog.getItem(self, "Reference pipeline", "Pipeline:", pipelines, 0, False)
                if not ok:
                    return
                rows = [r for r in rows if r.get("pipeline", "") == pipeline]
            self.qc_reference = rows
            self.mesh_qc_table.setColumnHidden(2, not bool(rows))
            self.mesh_qc_ref_label.setText(f"{Path(path).name} | n={len(rows)} | 1.5 IQR fences (exploratory)")
            if self.qc_row is not None:
                self._show_mesh_qc(self.qc_row)
        except Exception as exc:
            QMessageBox.warning(self, "Reference error", str(exc))

    def export_mesh_qc(self):
        if self.qc_row is None:
            QMessageBox.information(self, "Mesh QC", "Compute metrics first")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export mesh QC", self.qc_row["mesh"] + ".qc.json", "JSON (*.json)")
        if not path:
            return
        try:
            metrics = {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in self.qc_row.items()}
            filename = self.files[self.current_index]
            report = {"review_file": filename, "manual_score": self.ratings.get(filename),
                      "orientation": self.orientations.get(filename), "metrics": metrics,
                      "generation": self.qc_metadata, "reference": self.mesh_qc_ref_label.text(),
                      "flags": {k: self._qc_reference_flag(k, v) for k, v in metrics.items() if isinstance(v, (int, float))}}
            Path(path).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        except Exception as exc:
            QMessageBox.warning(self, "Export error", str(exc))

    def toggle_full_screen(self):
        if self.isFullScreen():
            if getattr(self, "_was_maximized", False):
                self.showMaximized()
            else:
                self.showNormal()
        else:
            self._was_maximized = self.isMaximized()
            self.showFullScreen()

    def change_view_background(self, index):
        previous = getattr(self, "_background_index", 0)
        value = self.background_combo.itemData(index)
        if value is None:
            color = QColorDialog.getColor(QColor.fromRgbF(*self.renderer.GetBackground()), self, "3D background")
            if not color.isValid():
                self.background_combo.setCurrentIndex(previous)
                return
        else:
            color = QColor(value)
        self._background_index = index
        self.renderer.SetBackground(color.redF(), color.greenF(), color.blueF())
        self.update_scalar_bar_contrast()
        self.render_window.Render()

    def update_scalar_bar_contrast(self):
        if self.scalar_bar is None:
            return
        r, g, b = self.renderer.GetBackground()
        luminance = 0.2126*r + 0.7152*g + 0.0722*b
        foreground = 0.0 if luminance > 0.55 else 1.0
        for method in ("GetTitleTextProperty", "GetLabelTextProperty", "GetAnnotationTextProperty"):
            getter = getattr(self.scalar_bar, method, None)
            if getter is not None:
                getter().SetColor(foreground, foreground, foreground)

    def _build_vtk(self):
        try:
            self.vtk_widget = QVTKRenderWindowInteractor(self.vtk_container)
            self.vtk_layout.addWidget(self.vtk_widget)

            self.render_window = self.vtk_widget.GetRenderWindow()
            self.renderer = vtk.vtkRenderer()
            self.renderer.SetBackground(13/255, 13/255, 18/255)
            self.render_window.AddRenderer(self.renderer)

            self.interactor = self.render_window.GetInteractor()
            self.interactor.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())
            self.interactor.Initialize()
        except Exception as e:
            QMessageBox.critical(
                self,
                "VTK/Qt error",
                "Unable to initialize VTK with Qt.\n\n{}".format(e),
            )
            raise

    def _build_shortcuts(self):
        shortcuts = [
            ("Left", self.previous_file),
            ("Right", self.next_file),
            ("1", lambda: self.classify_shortcut(1)),
            ("2", lambda: self.classify_shortcut(2)),
            ("3", lambda: self.classify_shortcut(3)),
            ("4", lambda: self.classify_shortcut(4)),
            ("5", lambda: self.classify_shortcut(5)),
            ("6", lambda: self.classify_shortcut(6)),
            ("7", lambda: self.classify_shortcut(7)),
            ("8", lambda: self.classify_shortcut(8)),
            ("9", lambda: self.classify_shortcut(9)),
            ("P", lambda: self.annotate_endpoint(">10")),
            ("A", lambda: self.annotate_endpoint("ambigu")),
            ("R", self.reset_3d_view),
            ("W", self.toggle_wireframe),
            ("S", self.take_screenshot),
            ("+", lambda: self.zoom_2d_view(1.25)),
            ("-", lambda: self.zoom_2d_view(0.80)),
            ("0", lambda: self.classify_shortcut(10)
             if self.qc_mode == "endpoints" else self.reset_2d_zoom()),
        ]

        self.shortcuts = []
        for key, callback in shortcuts:
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.ApplicationShortcut)
            shortcut.activated.connect(callback)
            self.shortcuts.append(shortcut)

    # =========================================================================
    # File helpers
    # =========================================================================

    @staticmethod
    def is_png(filename):
        return filename.lower().endswith(".png")

    @staticmethod
    def is_image(filename):
        return filename.lower().endswith((".png", ".jpg", ".jpeg"))

    @staticmethod
    def image_file_type(filename):
        return "PNG" if filename.lower().endswith(".png") else "JPEG"

    @staticmethod
    def is_gifti(filename):
        return filename.lower().endswith(".gii")

    @staticmethod
    def is_nifti(filename):
        lower = filename.lower()
        return lower.endswith(".nii") or lower.endswith(".nii.gz")

    @staticmethod
    def is_vtk(filename):
        return filename.lower().endswith(".vtk")

    @classmethod
    def is_supported_file(cls, filename):
        return (
            cls.is_image(filename)
            or cls.is_gifti(filename)
            or cls.is_nifti(filename)
            or cls.is_vtk(filename)
        )

    @staticmethod
    def extract_subject_session_side(filename):
        sub_match = re.search(r"sub-([^_]+)", filename, flags=re.IGNORECASE)
        ses_match = re.search(r"ses-([^_]+)", filename, flags=re.IGNORECASE)
        side_match = re.search(
            r"(?:^|_)(left|right)(?:\.|_|$)", filename, flags=re.IGNORECASE
        )
        if not sub_match or not ses_match or not side_match:
            return None
        return (
            sub_match.group(1),
            ses_match.group(1),
            side_match.group(1).lower(),
        )

    @staticmethod
    def gifti_kind(path):
        img = nib.load(path)
        has_points = False
        has_triangles = False
        for darray in img.darrays:
            intent = int(darray.intent)
            data = np.asarray(darray.data)
            if intent == 1008:
                has_points = True
            elif intent == 1009:
                has_triangles = True
            else:
                if data.ndim == 2 and data.shape[1] == 3:
                    if data.dtype.kind in "fc":
                        has_points = True
                    elif data.dtype.kind in "iu":
                        has_triangles = True
        return "surface" if (has_points and has_triangles) else "texture"

    # =========================================================================
    # Folder / mesh index / CSV
    # =========================================================================

    def output_root_path(self):
        if self.qc_mode == "endpoints":
            return self.basin_out
        if not self.folder:
            return None
        return os.path.join(self.folder, self.output_root_name)

    def choose_visible_folder(self, title, start_directory=""):
        """Show filenames while selecting a directory (Qt's native picker may hide them)."""
        dialog = QFileDialog(self, title, start_directory or os.path.expanduser("~"))
        dialog.setOption(QFileDialog.DontUseNativeDialog, True)
        dialog.setOption(QFileDialog.ShowDirsOnly, False)
        dialog.setFileMode(QFileDialog.Directory)
        dialog.setViewMode(QFileDialog.Detail)
        if dialog.exec_() == QDialog.Accepted:
            selected = dialog.selectedFiles()
            return selected[0] if selected else None
        return None

    def open_folder(self):
        folder = self.choose_visible_folder(
            "Choose a folder containing QC files", self.folder
        )
        if not folder:
            return

        files = sorted(
            f
            for f in os.listdir(folder)
            if os.path.isfile(os.path.join(folder, f)) and self.is_supported_file(f)
        )

        if not files:
            QMessageBox.warning(
                self,
                "No supported files",
                "No PNG/JPEG, NIfTI (.nii/.nii.gz), GIFTI (.gii), or VTK (.vtk) files were found in this folder.",
            )
            return

        self.leave_basin_review()
        self.folder = folder
        self.files = files
        self.current_index = 0
        self.load_ratings()
        self.load_orientations()
        self.folder_label.setText("QC folder: {}".format(folder))
        self.refresh_file_list()
        self.update_stats()
        self.show_current_file()

    def choose_mesh_reference_folder(self):
        folder = self.choose_visible_folder(
            "Choose the folder containing reference .surf.gii or .vtk meshes",
            self.mesh_reference_folder or self.folder or "",
        )
        if not folder:
            return

        self.mesh_reference_folder = folder
        self.build_mesh_index()

        QMessageBox.information(
            self,
            "Reference meshes indexed",
            "{} subject/session/side combinations found in:\n{}".format(
                len(self.mesh_index), folder
            ),
        )

        if self.files and (
            self.is_gifti(self.files[self.current_index])
            or self.is_vtk(self.files[self.current_index])
        ):
            self.show_current_file()

    def build_mesh_index(self):
        self.mesh_index = {}
        if not self.mesh_reference_folder:
            return

        for root, _dirs, files in os.walk(self.mesh_reference_folder):
            for filename in files:
                lower = filename.lower()
                is_surface_gifti = lower.endswith(".gii") and ".surf.gii" in lower
                is_legacy_vtk = lower.endswith(".vtk")
                if not (is_surface_gifti or is_legacy_vtk):
                    continue

                key = self.extract_subject_session_side(filename)
                if key is None:
                    continue

                path = os.path.join(root, filename)
                self.mesh_index.setdefault(key, []).append(path)

    # =========================================================================
    # ### REVIEW DES BASSINS - OUVERTURE ET CHARGEMENT
    # Les images sont filtrées avec le tirage commun (test, sujet, hémisphère).
    # Les annotations restent séparées par utilisateur dans endpoints_<user>.tsv.
    # =========================================================================
    def open_basin_review(self):
        dialog = BasinDialog(self)
        if dialog.exec_() != QDialog.Accepted:
            return
        try:
            user = re.sub(r"[^\w.-]+", "_", dialog.user_edit.text().strip())
            n = int(dialog.n_edit.text())
            seed = 42  # Fixed shared seed: do not expose this technical setting in the UI.
            if not user or n < 1:
                raise ValueError("Enter a user ID and a positive basin count.")
            out = Path(dialog.out_edit.text())
            out.mkdir(parents=True, exist_ok=True)
            ident, keys = basin_selection(out, dialog.available, *dialog.checked(), n, seed)
            tsv = out / "endpoints_{}.tsv".format(user)
            rows = read_tsv(tsv) if tsv.exists() else {}
            root = dialog.root_edit.text()
            present = [k for k in keys if k in dialog.available]
            if not present:
                raise ValueError("None of the selected basin images are available.")
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Basin review", str(exc))
            return

        self.folder, self.basin_out, self.tsv_path, self.tsv_rows = root, str(out), tsv, rows
        self.basin_user = user
        self.basin_keys = {os.path.relpath(dialog.available[k], root): k for k in present}
        self.files = list(self.basin_keys)
        self.endpoints = {f: rows[k] for f, k in self.basin_keys.items() if k in rows}
        self.current_index = next(
            (i for i, f in enumerate(self.files) if f not in self.endpoints), 0)
        if self.qc_mode_combo.findData("endpoints") < 0:
            self.qc_mode_combo.addItem("Basin endpoints", "endpoints")
        self.qc_mode_combo.setCurrentIndex(self.qc_mode_combo.findData("endpoints"))
        self.qc_mode_combo.setEnabled(False)
        self.folder_label.setText("{} | {} | selection {}".format(root, user, ident))
        self.refresh_file_list()
        self.update_stats()
        self.show_current_file()

        counts = {}
        for test, subject, side, _basin in keys:
            counts[(test, subject, side)] = counts.get((test, subject, side), 0) + 1
        short = sum(count < n for count in counts.values())
        if short or len(present) < len(keys):
            QMessageBox.information(
                self, "Selection", "{} test/subject/hemisphere group(s) have fewer than {} basins.\n"
                "{} image(s) missing.".format(short, n, len(keys) - len(present)))

    def leave_basin_review(self):
        self.qc_mode_combo.setEnabled(True)
        index = self.qc_mode_combo.findData("endpoints")
        if index >= 0:
            self.qc_mode_combo.setCurrentIndex(0)
            self.qc_mode_combo.removeItem(index)

    # =========================================================================
    # ### REVIEW DES BASSINS - ENREGISTREMENT DES ANNOTATIONS
    # Chaque utilisateur conserve ses propres réponses d'endpoints, seule la
    # sélection des images à revoir est commune à tous les utilisateurs.
    # =========================================================================
    def annotate_endpoint(self, choice):
        if (self.qc_mode != "endpoints" or self._pending_rating_navigation
                or self.viewer_stack.currentWidget() is not self.png_view
                or self.png_view._pixmap is None):
            return
        filename = self.files[self.current_index]
        rows = dict(self.tsv_rows)
        rows[self.basin_keys[filename]] = choice
        try:
            tmp = self.tsv_path.with_suffix(".tmp")
            with open(tmp, "w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream, delimiter="\t")
                writer.writerow(TSV_COLUMNS + ["userID"])
                writer.writerows(list(k) + [v, self.basin_user] for k, v in rows.items())
            os.replace(tmp, self.tsv_path)
        except OSError as exc:
            QMessageBox.critical(self, "TSV non enregistré", str(exc))
            return
        self.tsv_rows = rows
        self.endpoints[filename] = choice
        self.update_rated_list_item(self.current_index)
        self.update_stats()
        self.update_header(filename, "PNG")
        self._pending_rating_navigation = True
        QTimer.singleShot(250, self._finish_rating_navigation)

    def active_classifications(self):
        if self.qc_mode == "endpoints":
            return self.endpoints
        return self.ratings if self.qc_mode == "scores" else self.orientations

    def active_colors(self):
        if self.qc_mode == "endpoints":
            return self.endpoint_colors
        return self.rating_colors if self.qc_mode == "scores" else self.orientation_colors

    def change_qc_mode(self, index):
        self.qc_mode = self.qc_mode_combo.itemData(index)
        self.qc_buttons_stack.setCurrentIndex(index)
        for row in range(len(self.files)):
            self.update_rated_list_item(row)
        self.update_stats()
        if self.files:
            self.update_header(self.files[self.current_index], "QC file")

    def classify_shortcut(self, number):
        if self.qc_mode == "endpoints":
            self.annotate_endpoint(str(number))
        elif self.qc_mode == "scores":
            self.rate_current(number)
        elif 1 <= number <= 3:
            self.classify_orientation(tuple(self.orientation_folders)[number - 1])

    def load_orientations(self):
        self.orientations = {}
        if not self.folder:
            return
        path = os.path.join(self.output_root_path(), "qc_orientations.csv")
        if not os.path.exists(path):
            return
        try:
            with open(path, newline="", encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    filename, orientation = row.get("filename"), row.get("orientation")
                    if filename in self.files and orientation in self.orientation_folders:
                        self.orientations[filename] = orientation
        except Exception as exc:
            QMessageBox.warning(self, "Orientation file error", str(exc))

    def save_orientations(self):
        root = self.output_root_path()
        os.makedirs(root, exist_ok=True)
        path = os.path.join(root, "qc_orientations.csv")
        # Replace the CSV only after all rows have been written successfully.
        with open(path + ".tmp", "w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["filename", "orientation"])
            for filename in self.files:
                if filename in self.orientations:
                    writer.writerow([filename, self.orientations[filename]])
        os.replace(path + ".tmp", path)

    def ratings_csv_path(self):
        root = self.output_root_path()
        if root is None:
            return None
        return os.path.join(root, "qc_ratings.csv")

    def load_ratings(self):
        self.ratings = {}
        if not self.folder:
            return

        new_path = self.ratings_csv_path()
        legacy_path = os.path.join(self.folder, "qc_ratings.csv")

        path = None
        if new_path and os.path.exists(new_path):
            path = new_path
        elif os.path.exists(legacy_path):
            path = legacy_path

        if path is None:
            return

        try:
            with open(path, "r", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    filename = row.get("filename", "")
                    try:
                        rating = int(row.get("rating", ""))
                    except (TypeError, ValueError):
                        continue
                    if filename in self.files and rating in (1, 2, 3, 4, 5):
                        self.ratings[filename] = rating
        except Exception as e:
            QMessageBox.warning(
                self,
                "Ratings file error",
                "Unable to read qc_ratings.csv:\n{}".format(e),
            )

    def save_ratings(self):
        root = self.output_root_path()
        if root is None:
            return
        os.makedirs(root, exist_ok=True)

        path = self.ratings_csv_path()
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["filename", "rating", "file_type"])
            for filename in self.files:
                if filename not in self.ratings:
                    continue

                if self.is_image(filename):
                    file_type = self.image_file_type(filename)
                elif self.is_nifti(filename):
                    file_type = "NIFTI"
                elif self.is_vtk(filename):
                    file_type = "VTK_MESH"
                else:
                    full_path = os.path.join(self.folder, filename)
                    try:
                        file_type = "GIFTI_{}".format(self.gifti_kind(full_path).upper())
                    except Exception:
                        file_type = "GIFTI"

                writer.writerow([filename, self.ratings[filename], file_type])

    # =========================================================================
    # Display dispatcher
    # =========================================================================

    def reset_current_display_state(self):
        self.current_subject_key = None
        self.current_mesh = None
        self.current_mesh_path = None
        self.current_info_base = ""

        self.current_texture_path = None
        self.current_texture_component_index = None
        self.current_texture_arrays = []
        self.current_texture_labels = []

        self.texture_array_combo.blockSignals(True)
        self.texture_array_combo.clear()
        self.texture_array_combo.blockSignals(False)
        self.texture_array_combo.setEnabled(False)
        self.texture_array_label.setEnabled(False)

        self.current_nifti_path = None
        self.current_nifti_data = None
        self.current_nifti_view = "axial"
        self.current_nifti_is_segmentation = False
        self.current_nifti_labels = []
        self._current_nifti_pixmap = None
        self.slice_slider.hide()
        self.nifti_controls_widget.hide()
        self.palette_controls_widget.hide()

    def show_current_file(self):
        if not self.files:
            return

        filename = self.files[self.current_index]
        path = os.path.join(self.folder, filename)

        self.reset_current_display_state()

        if self.is_image(filename):
            file_type = self.image_file_type(filename)
            self.show_image(path)
        elif self.is_nifti(filename):
            file_type = "NIFTI"
            try:
                self.show_nifti(path)
                if self.current_nifti_is_segmentation:
                    file_type = "NIFTI SEGMENTATION"
                else:
                    file_type = "NIFTI VOLUME"
            except Exception as e:
                file_type = "NIFTI ERROR"
                QMessageBox.warning(
                    self,
                    "NIfTI cannot be displayed",
                    "Unable to open this NIfTI file.\n\n{}".format(e),
                )
        elif self.is_vtk(filename):
            file_type = "VTK MESH"
            try:
                self.show_vtk_surface(path)
            except Exception as e:
                file_type = "VTK ERROR"
                self.clear_3d_scene()
                QMessageBox.warning(
                    self,
                    "VTK mesh cannot be displayed",
                    "Unable to open this VTK mesh.\n\n{}".format(e),
                )
        else:
            try:
                kind = self.gifti_kind(path)
                if kind == "surface":
                    file_type = "GIFTI MESH"
                    self.show_gifti_surface(path)
                else:
                    file_type = "GIFTI TEXTURE"
                    self.show_gifti_texture(path)
            except Exception as e:
                file_type = "GIFTI ERROR"
                self.clear_3d_scene()
                QMessageBox.warning(
                    self,
                    "GIFTI cannot be displayed",
                    "Unable to open this GIFTI file.\n\n{}".format(e),
                )

        self.refresh_mesh_qc()
        self.update_header(filename, file_type)
        self.position_label.setText("{} / {}".format(self.current_index + 1, len(self.files)))

        self.list_widget.blockSignals(True)
        self.list_widget.setCurrentRow(self.current_index)
        current_item = self.list_widget.currentItem()
        if current_item is not None:
            self.list_widget.scrollToItem(current_item)
        self.list_widget.blockSignals(False)

    def update_header(self, filename, file_type):
        rating = self.active_classifications().get(filename)
        text = "{}   [{}]".format(filename, file_type)

        if rating:
            text += "   [{} {}]".format({"scores": "RATING", "orientation": "ORIENTATION"}.get(self.qc_mode, "ENDPOINTS"), rating)
            self.filename_label.setStyleSheet(
                "font-size: 14px; font-weight: bold; color: white; "
                "background-color: {}; padding: 5px;".format(self.active_colors()[rating])
            )
        else:
            self.filename_label.setStyleSheet("font-size: 14px; font-weight: bold; padding: 5px;")

        self.filename_label.setText(text)

    # =========================================================================
    # PNG
    # =========================================================================

    def show_image(self, path):
        self.viewer_stack.setCurrentWidget(self.png_view)
        self.reset_button.setEnabled(False)
        self.wireframe_button.setEnabled(False)
        self.info_label.setText(self.image_file_type(path) + " image | mouse wheel or Zoom +/- to zoom")

        pixmap = QPixmap(path)
        if pixmap.isNull():
            self.png_view.clear_image("Unable to open this image")
            return

        self._current_pixmap = pixmap
        self.png_view.set_image(pixmap, smooth=True, reset_zoom=True)

    def _refresh_png_scale(self):
        self.png_view.refresh_image()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "png_view"):
            self.png_view.refresh_image()
        if hasattr(self, "nifti_view_2d"):
            self.nifti_view_2d.refresh_image()

    def zoom_2d_view(self, factor):
        current = self.viewer_stack.currentWidget()
        if current is self.png_view:
            self.png_view.zoom_by(factor)
        elif current is self.nifti_view_2d:
            self.nifti_view_2d.zoom_by(factor)

    def reset_2d_zoom(self):
        current = self.viewer_stack.currentWidget()
        if current is self.png_view:
            self.png_view.reset_zoom()
        elif current is self.nifti_view_2d:
            self.nifti_view_2d.reset_zoom()

    # =========================================================================
    # NIfTI volume / segmentation
    # =========================================================================

    def show_nifti(self, path):
        img = nib.load(path)
        img = nib.as_closest_canonical(img)
        data = np.asanyarray(img.dataobj)

        # QC dashboard is intentionally a 3D viewer. If a 4D file is supplied,
        # use the first volume rather than silently flattening it.
        data = np.squeeze(data)
        if data.ndim == 4:
            data = data[..., 0]
        if data.ndim != 3:
            raise ValueError("Expected a 3D NIfTI volume, got shape {}.".format(data.shape))

        self.current_nifti_path = path
        self.current_nifti_data = np.asarray(data)
        try:
            self.current_nifti_spacing = tuple(float(x) for x in img.header.get_zooms()[:3])
        except Exception:
            self.current_nifti_spacing = (1.0, 1.0, 1.0)

        finite = self.current_nifti_data[np.isfinite(self.current_nifti_data)]
        if finite.size == 0:
            raise ValueError("The NIfTI volume contains no finite values.")

        self.current_nifti_is_segmentation = self._looks_like_segmentation(self.current_nifti_data)
        if self.current_nifti_is_segmentation:
            labels = np.unique(finite)
            self.current_nifti_labels = [int(round(float(x))) for x in labels if not np.isclose(x, 0)]
        else:
            self.current_nifti_labels = []

        self.nifti_controls_widget.show()
        self.palette_controls_widget.setVisible(self.current_nifti_is_segmentation)
        self.nifti_view_2d.reset_zoom()
        self.set_nifti_view("axial", reset_to_middle=True)

    @staticmethod
    def _looks_like_segmentation(data):
        arr = np.asarray(data)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return False
        if arr.dtype.kind in "biu":
            return True
        # Sample very large volumes before counting uniques.
        if finite.size > 500000:
            step = max(1, finite.size // 500000)
            finite = finite[::step]
        unique = np.unique(finite)
        return len(unique) <= 128 and np.allclose(unique, np.round(unique), atol=1e-5)

    def set_nifti_view(self, view, reset_to_middle=True):
        if self.current_nifti_data is None:
            return

        self.current_nifti_view = view
        for name, button in self.nifti_view_buttons.items():
            button.setChecked(name == view)

        if view == "3d":
            self.slice_slider.hide()
            self.nifti_slice_label.setText("3D segmentation surface")
            self.viewer_stack.setCurrentWidget(self.vtk_container)
            self.reset_button.setEnabled(True)
            self.wireframe_button.setEnabled(True)
            self.render_nifti_3d()
            return

        self.viewer_stack.setCurrentWidget(self.nifti_view_2d)
        self.slice_slider.show()
        self.reset_button.setEnabled(False)
        self.wireframe_button.setEnabled(False)

        axis = {"sagittal": 0, "coronal": 1, "axial": 2}[view]
        n_slices = int(self.current_nifti_data.shape[axis])

        self.slice_slider.blockSignals(True)
        self.slice_slider.setMinimum(0)
        self.slice_slider.setMaximum(max(n_slices - 1, 0))
        self.slice_slider.setTickInterval(max(1, n_slices // 10))
        if reset_to_middle:
            self.slice_slider.setValue(n_slices // 2)
        self.slice_slider.blockSignals(False)
        self.update_nifti_slice(self.slice_slider.value())

    def update_nifti_slice(self, index):
        if self.current_nifti_data is None or self.current_nifti_view == "3d":
            return

        data = self.current_nifti_data
        view = self.current_nifti_view

        if view == "axial":
            sl = data[:, :, index]
            n_slices = data.shape[2]
        elif view == "coronal":
            sl = data[:, index, :]
            n_slices = data.shape[1]
        else:
            sl = data[index, :, :]
            n_slices = data.shape[0]

        # Canonical NIfTI + 90-degree rotation gives a familiar neurological display.
        sl = np.rot90(np.asarray(sl))
        rgb = self._nifti_slice_to_rgb(sl)
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        h, w, _ = rgb.shape
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        self._current_nifti_pixmap = QPixmap.fromImage(qimg)
        self.nifti_view_2d.set_image(
            self._current_nifti_pixmap,
            smooth=not self.current_nifti_is_segmentation,
            reset_zoom=False,
        )

        self.nifti_slice_label.setText(
            "{} view   |   slice {} / {}".format(view.capitalize(), index + 1, n_slices)
        )
        shape = " × ".join(str(x) for x in data.shape)
        if self.current_nifti_is_segmentation:
            self.info_label.setText(
                "NIfTI segmentation | shape {} | {} non-zero label(s)".format(
                    shape, len(self.current_nifti_labels)
                )
            )
        else:
            self.info_label.setText("NIfTI volume | shape {} | grayscale".format(shape))

    def _nifti_slice_to_rgb(self, sl):
        arr = np.asarray(sl)
        if self.current_nifti_is_segmentation:
            rgb = np.zeros(arr.shape + (3,), dtype=np.uint8)
            labels = np.unique(arr[np.isfinite(arr)])
            for label in labels:
                if np.isclose(label, 0):
                    continue
                label_int = int(round(float(label)))
                r, g, b = self._label_rgb(label_int)
                mask = np.isclose(arr, label)
                rgb[mask, 0] = r
                rgb[mask, 1] = g
                rgb[mask, 2] = b
            return rgb

        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return np.zeros(arr.shape + (3,), dtype=np.uint8)
        lo = float(np.nanpercentile(finite, 1.0))
        hi = float(np.nanpercentile(finite, 99.0))
        if not np.isfinite(lo) or not np.isfinite(hi) or np.isclose(lo, hi):
            lo, hi = float(np.nanmin(finite)), float(np.nanmax(finite))
        if np.isclose(lo, hi):
            hi = lo + 1.0
        norm = np.clip((arr.astype(np.float64) - lo) / (hi - lo), 0.0, 1.0)
        gray = (norm * 255.0).astype(np.uint8)
        return np.repeat(gray[..., None], 3, axis=2)

    def _palette_colors(self, palette_name):
        palettes = {
            "High contrast": [
                (230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48),
                (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60),
                (250, 190, 190), (0, 128, 128), (230, 190, 255), (170, 110, 40),
                (255, 250, 200), (128, 0, 0), (170, 255, 195), (0, 0, 128),
            ],
            "Anatomist-like": [
                (255, 50, 50), (50, 220, 70), (40, 100, 255), (255, 220, 40),
                (255, 60, 220), (40, 220, 230), (255, 145, 30), (155, 80, 230),
                (120, 230, 120), (255, 120, 160), (120, 170, 255), (220, 180, 80),
            ],
            "Colorblind-safe": [
                (230, 159, 0), (86, 180, 233), (0, 158, 115), (240, 228, 66),
                (0, 114, 178), (213, 94, 0), (204, 121, 167), (120, 120, 120),
            ],
            "Pastel": [
                (141, 211, 199), (255, 255, 179), (190, 186, 218), (251, 128, 114),
                (128, 177, 211), (253, 180, 98), (179, 222, 105), (252, 205, 229),
                (217, 217, 217), (188, 128, 189), (204, 235, 197), (255, 237, 111),
            ],
        }
        return palettes.get(palette_name, palettes["High contrast"])

    def _label_rgb_for_palette(self, label, palette_name):
        label = int(label)
        if palette_name == "Custom" and label in self.custom_segmentation_colors:
            return self.custom_segmentation_colors[label]
        colors = self._palette_colors(
            "High contrast" if palette_name == "Custom" else palette_name
        )
        return colors[(abs(label) - 1) % len(colors)]

    def _label_rgb(self, label):
        return self._label_rgb_for_palette(label, self.segmentation_palette_name)

    def change_segmentation_palette(self, palette_name):
        self.segmentation_palette_name = str(palette_name)
        if (
            self.segmentation_palette_name == "Custom"
            and self.current_nifti_is_segmentation
            and not self.custom_segmentation_colors
        ):
            for label in self.current_nifti_labels:
                self.custom_segmentation_colors[int(label)] = self._label_rgb_for_palette(
                    int(label), "High contrast"
                )
        self.refresh_segmentation_palette()

    def refresh_segmentation_palette(self):
        if not self.current_nifti_is_segmentation or self.current_nifti_data is None:
            return
        if self.current_nifti_view == "3d":
            self.render_nifti_3d(reset_camera=False)
        else:
            self.update_nifti_slice(self.slice_slider.value())

    def edit_custom_segmentation_palette(self):
        if not self.current_nifti_is_segmentation or not self.current_nifti_labels:
            QMessageBox.information(
                self,
                "Custom palette",
                "Open a discrete NIfTI segmentation before editing a custom palette.",
            )
            return

        labels = [int(x) for x in self.current_nifti_labels]
        temp = {}
        for label in labels:
            temp[label] = self.custom_segmentation_colors.get(
                label,
                self._label_rgb_for_palette(label, self.segmentation_palette_name),
            )

        dialog = QDialog(self)
        dialog.setWindowTitle("Custom segmentation palette")
        dialog.resize(430, 600)
        layout = QVBoxLayout(dialog)
        intro = QLabel(
            "Choose a color for each segmentation label. "
            "The custom palette is kept for the current application session."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        content_layout = QVBoxLayout(content)
        scroll.setWidget(content)
        layout.addWidget(scroll, 1)

        buttons = {}

        def style_button(button, rgb):
            r, g, b = rgb
            fg = "black" if (r + g + b) > 430 else "white"
            button.setStyleSheet(
                "background-color: rgb({},{},{}); color: {}; padding: 5px;".format(
                    r, g, b, fg
                )
            )

        def choose_for_label(label):
            r, g, b = temp[label]
            color = QColorDialog.getColor(QColor(r, g, b), dialog, "Label {}".format(label))
            if color.isValid():
                temp[label] = (color.red(), color.green(), color.blue())
                style_button(buttons[label], temp[label])

        for label in labels:
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 2, 0, 2)
            row_layout.addWidget(QLabel("Label {}".format(label)))
            button = QPushButton("Choose color…")
            buttons[label] = button
            style_button(button, temp[label])
            button.clicked.connect(lambda _checked=False, lab=label: choose_for_label(lab))
            row_layout.addWidget(button, 1)
            content_layout.addWidget(row)
        content_layout.addStretch(1)

        box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        box.accepted.connect(dialog.accept)
        box.rejected.connect(dialog.reject)
        layout.addWidget(box)

        if dialog.exec_() == QDialog.Accepted:
            self.custom_segmentation_colors.update(temp)
            self.palette_combo.blockSignals(True)
            self.palette_combo.setCurrentText("Custom")
            self.palette_combo.blockSignals(False)
            self.segmentation_palette_name = "Custom"
            self.refresh_segmentation_palette()

    def _refresh_nifti_scale(self):
        self.nifti_view_2d.refresh_image()

    def render_nifti_3d(self, reset_camera=True):
        if self.current_nifti_data is None:
            return
        if not self.current_nifti_is_segmentation:
            QMessageBox.information(
                self,
                "3D view",
                "The 3D mode is designed for discrete segmentation NIfTI files. "
                "Use Axial, Coronal, or Sagittal for continuous volumes.",
            )
            self.set_nifti_view("axial", reset_to_middle=False)
            return

        data = np.asarray(self.current_nifti_data)
        labels = [x for x in self.current_nifti_labels if x != 0]
        if not labels:
            raise ValueError("No non-zero segmentation labels were found.")

        # vtkDiscreteMarchingCubes expects point scalars in x-fastest order.
        image = vtk.vtkImageData()
        image.SetDimensions(int(data.shape[0]), int(data.shape[1]), int(data.shape[2]))
        image.SetSpacing(*self.current_nifti_spacing)
        scalar_data = np.asarray(np.rint(data), dtype=np.float32)
        vtk_scalars = numpy_to_vtk(scalar_data.ravel(order="F"), deep=True)
        vtk_scalars.SetName("segmentation")
        image.GetPointData().SetScalars(vtk_scalars)

        contour = vtk.vtkDiscreteMarchingCubes()
        contour.SetInputData(image)
        for i, label in enumerate(labels):
            contour.SetValue(i, float(label))
        contour.ComputeNormalsOn()
        contour.Update()

        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(contour.GetOutputPort())
        mapper.SetScalarModeToUseCellData()
        mapper.ScalarVisibilityOn()
        mapper.SetScalarRange(min(labels), max(labels))

        min_label, max_label = int(min(labels)), int(max(labels))
        span = max_label - min_label + 1
        lut = vtk.vtkLookupTable()
        lut.SetNumberOfTableValues(max(span, 1))
        lut.SetTableRange(min_label, max_label if max_label > min_label else min_label + 1)
        lut.Build()
        for i in range(max(span, 1)):
            label = min_label + i
            r, g, b = self._label_rgb(label)
            lut.SetTableValue(i, r / 255.0, g / 255.0, b / 255.0, 1.0)
        mapper.SetLookupTable(lut)

        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetAmbient(0.25)
        actor.GetProperty().SetDiffuse(0.75)
        actor.GetProperty().SetSpecular(0.08)

        self.renderer.RemoveAllViewProps()
        self.renderer.AddActor(actor)
        self.current_actor = actor
        self.scalar_bar = None
        self.wireframe = False
        self.wireframe_button.setText("Wireframe (W)")
        if reset_camera:
            self.renderer.ResetCamera()
        self.renderer.ResetCameraClippingRange()
        self.render_window.Render()

        shape = " × ".join(str(x) for x in data.shape)
        self.info_label.setText(
            "NIfTI segmentation | shape {} | {} label(s) | 3D surface".format(
                shape, len(labels)
            )
        )

    # =========================================================================
    # Legacy VTK mesh (.vtk)
    # =========================================================================

    @staticmethod
    def load_vtk_surface(path):
        reader = vtk.vtkDataSetReader()
        reader.SetFileName(path)
        reader.ReadAllScalarsOn()
        reader.ReadAllVectorsOn()
        reader.Update()
        dataset = reader.GetOutput()
        if dataset is None or dataset.GetNumberOfPoints() == 0:
            raise ValueError("The VTK file contains no mesh points.")

        geometry = vtk.vtkGeometryFilter()
        geometry.SetInputData(dataset)
        geometry.Update()

        triangles = vtk.vtkTriangleFilter()
        triangles.SetInputConnection(geometry.GetOutputPort())
        triangles.Update()
        polydata = triangles.GetOutput()

        if polydata.GetNumberOfPoints() == 0 or polydata.GetNumberOfPolys() == 0:
            raise ValueError("The VTK file does not contain a polygonal surface.")

        vertices = vtk_to_numpy(polydata.GetPoints().GetData()).astype(np.float32, copy=False)
        faces = []
        ids = vtk.vtkIdList()
        polys = polydata.GetPolys()
        polys.InitTraversal()
        while polys.GetNextCell(ids):
            if ids.GetNumberOfIds() == 3:
                faces.append([ids.GetId(0), ids.GetId(1), ids.GetId(2)])

        if not faces:
            raise ValueError("No triangular faces could be extracted from the VTK mesh.")
        return vertices, np.asarray(faces, dtype=np.int64)

    @classmethod
    def load_surface(cls, path):
        if str(path).lower().endswith(".vtk"):
            return cls.load_vtk_surface(path)
        return cls.load_gifti_surface(path)

    def show_vtk_surface(self, path):
        self.viewer_stack.setCurrentWidget(self.vtk_container)
        self.reset_button.setEnabled(True)
        self.wireframe_button.setEnabled(True)

        vertices, faces = self.load_vtk_surface(path)
        self.current_mesh = (vertices, faces)
        self.current_mesh_path = path
        self.current_subject_key = self.extract_subject_session_side(os.path.basename(path))
        self.current_info_base = "VTK mesh: {:,} vertices | {:,} triangles".format(
            len(vertices), len(faces)
        )
        self.info_label.setText(self.current_info_base)
        self.render_mesh(vertices, faces)
        self.populate_texture_selector(selected_mode="none")

    # =========================================================================
    # GIFTI surface
    # =========================================================================

    def show_gifti_surface(self, path):
        self.viewer_stack.setCurrentWidget(self.vtk_container)
        self.reset_button.setEnabled(True)
        self.wireframe_button.setEnabled(True)

        vertices, faces = self.load_gifti_surface(path)
        self.current_mesh = (vertices, faces)
        self.current_mesh_path = path
        self.current_subject_key = self.extract_subject_session_side(os.path.basename(path))
        self.current_info_base = "Mesh: {:,} vertices | {:,} triangles".format(len(vertices), len(faces))
        self.info_label.setText(self.current_info_base)
        self.render_mesh(vertices, faces)
        self.populate_texture_selector(selected_mode="none")

    @staticmethod
    def load_gifti_surface(path):
        img = nib.load(path)
        vertices = None
        faces = None

        for darray in img.darrays:
            data = np.asarray(darray.data)
            intent = int(darray.intent)
            if intent == 1008:
                vertices = data
            elif intent == 1009:
                faces = data

        if vertices is None or faces is None:
            for darray in img.darrays:
                data = np.asarray(darray.data)
                if data.ndim != 2 or data.shape[1] != 3:
                    continue
                if vertices is None and data.dtype.kind in "fc":
                    vertices = data
                elif faces is None and data.dtype.kind in "iu":
                    faces = data

        if vertices is None or faces is None:
            raise ValueError("POINTSET and TRIANGLE arrays were not found in the GIFTI file.")

        vertices = np.asarray(vertices, dtype=np.float32)
        faces = np.asarray(faces, dtype=np.int64)

        if len(vertices) == 0 or len(faces) == 0:
            raise ValueError("Empty mesh.")
        if faces.min() < 0 or faces.max() >= len(vertices):
            raise ValueError("Invalid triangle indices.")

        return vertices, faces

    # =========================================================================
    # GIFTI texture
    # =========================================================================

    def show_gifti_texture(self, texture_path):
        self.viewer_stack.setCurrentWidget(self.vtk_container)
        self.reset_button.setEnabled(True)
        self.wireframe_button.setEnabled(True)

        filename = os.path.basename(texture_path)
        key = self.extract_subject_session_side(filename)
        if key is None:
            raise ValueError("Unable to extract sub / ses / side from the texture filename.")

        candidate_meshes = []
        for f in os.listdir(self.folder):
            lower = f.lower()
            is_surface = lower.endswith(".surf.gii") or lower.endswith(".vtk")
            if not is_surface:
                continue
            if self.extract_subject_session_side(f) == key:
                candidate_meshes.append(os.path.join(self.folder, f))

        if self.mesh_reference_folder and not self.mesh_index:
            self.build_mesh_index()
        candidate_meshes.extend(self.mesh_index.get(key, []))

        seen = set()
        candidate_meshes = [p for p in candidate_meshes if not (p in seen or seen.add(p))]

        if not candidate_meshes:
            raise ValueError(
                "This file is a GIFTI texture, but no matching mesh was found for:\n"
                "sub-{} / ses-{} / {}\n\n"
                "Click 'Choose reference mesh folder' and select the folder containing "
                "the corresponding .surf.gii files.".format(*key)
            )

        chosen = None
        chosen_vertices = None
        chosen_faces = None
        compatible_arrays = None
        compatible_labels = None

        texture_shapes = self.texture_data_shapes(texture_path)

        for mesh_path in candidate_meshes:
            try:
                vertices, faces = self.load_surface(mesh_path)
            except Exception:
                continue

            arrays, labels = self.load_texture_arrays(texture_path, n_vertices=len(vertices))
            if arrays:
                chosen = mesh_path
                chosen_vertices = vertices
                chosen_faces = faces
                compatible_arrays = arrays
                compatible_labels = labels
                break

        if chosen is None:
            raise ValueError(
                "Matching mesh file(s) were found, but none of the texture arrays/components "
                "match the mesh vertex count.\n\n"
                "Texture array shapes: {}".format(texture_shapes)
            )

        self.current_subject_key = key
        self.current_mesh = (chosen_vertices, chosen_faces)
        self.current_mesh_path = chosen
        self.current_info_base = "Texture mapped to: {} | {:,} vertices".format(
            os.path.basename(chosen), len(chosen_vertices)
        )

        self.current_texture_path = texture_path
        self.current_texture_component_index = 0
        self.current_texture_arrays = compatible_arrays
        self.current_texture_labels = compatible_labels

        self.cache_texture(texture_path, key, compatible_arrays, compatible_labels)
        self.populate_texture_selector(
            selected_mode="texture",
            selected_texture_path=texture_path,
            selected_component_index=0,
        )

        self.render_texture_on_mesh(
            chosen_vertices,
            chosen_faces,
            compatible_arrays[0],
            compatible_labels[0],
        )

    @staticmethod
    def texture_data_shapes(path):
        img = nib.load(path)
        shapes = []
        for darray in img.darrays:
            if int(darray.intent) in (1008, 1009):
                continue
            data = np.asarray(darray.data)
            if data.size and data.dtype.kind in "biufc":
                shapes.append(tuple(int(x) for x in data.shape))
        return shapes

    @staticmethod
    def infer_texture_name_from_filename(path):
        name = os.path.basename(path).lower()
        if "dpf" in name:
            return "DPF"
        curvature_tokens = (
            "mean_curv", "mean-curv", "meancurv", "mean curvature",
            "curvature", "courbure", "filt_mean"
        )
        if any(token in name for token in curvature_tokens):
            return "Mean curvature"
        if "spangy" in name and ("dom_band" in name or "dominant" in name):
            return "Spangy dominant band"
        return "Texture"

    @classmethod
    def load_texture_arrays(cls, path, n_vertices=None):
        img = nib.load(path)
        arrays = []
        labels = []
        inferred_name = cls.infer_texture_name_from_filename(path)

        for i, darray in enumerate(img.darrays):
            data = np.asarray(darray.data)
            if data.size == 0 or data.dtype.kind not in "biufc":
                continue
            if int(darray.intent) in (1008, 1009):
                continue

            if np.iscomplexobj(data):
                data = np.abs(data)

            metadata_label = None
            try:
                metadata_label = darray.meta.get("Name") or darray.meta.get("name")
            except Exception:
                metadata_label = None

            base_label = str(metadata_label).strip() if metadata_label else inferred_name
            if not base_label or base_label.lower().startswith("array "):
                base_label = inferred_name

            def add_component(component, suffix=None):
                arr = np.asarray(component, dtype=np.float64).reshape(-1)
                if n_vertices is not None and arr.size != int(n_vertices):
                    return
                label = base_label
                if suffix is not None:
                    label = "{} — {}".format(base_label, suffix)
                elif len(img.darrays) > 1:
                    label = "{} — array {}".format(base_label, i + 1)
                arrays.append(arr)
                labels.append(label)

            if data.ndim == 1:
                add_component(data)
                continue

            if data.ndim == 2:
                if n_vertices is not None and data.shape[0] == n_vertices:
                    if data.shape[1] == 1:
                        add_component(data[:, 0])
                    else:
                        for j in range(data.shape[1]):
                            add_component(data[:, j], "component {}".format(j + 1))
                    continue

                if n_vertices is not None and data.shape[1] == n_vertices:
                    if data.shape[0] == 1:
                        add_component(data[0, :])
                    else:
                        for j in range(data.shape[0]):
                            add_component(data[j, :], "component {}".format(j + 1))
                    continue

                if 1 in data.shape:
                    add_component(data.reshape(-1))
                    continue

                if n_vertices is None:
                    for j in range(data.shape[0]):
                        add_component(data[j, :], "component {}".format(j + 1))

        counts = {}
        unique_labels = []
        for label in labels:
            counts[label] = counts.get(label, 0) + 1
            if counts[label] == 1:
                unique_labels.append(label)
            else:
                unique_labels.append("{} ({})".format(label, counts[label]))

        return arrays, unique_labels

    def cache_texture(self, texture_path, key, arrays, labels):
        entry = {
            "path": texture_path,
            "key": key,
            "arrays": [np.asarray(a, dtype=np.float64) for a in arrays],
            "labels": list(labels),
            "name": self.infer_texture_name_from_filename(texture_path),
            "basename": os.path.basename(texture_path),
            "n_vertices": int(len(arrays[0])) if arrays else None,
        }
        self.texture_cache_entries[texture_path] = entry
        path_list = self.texture_cache.setdefault(key, [])
        if texture_path not in path_list:
            path_list.append(texture_path)

    def format_combo_label(self, texture_path, component_label, n_components):
        base_name = self.infer_texture_name_from_filename(texture_path)
        clean_component = str(component_label or "").strip()
        if not clean_component:
            return base_name

        if n_components == 1:
            if clean_component.lower().startswith(base_name.lower()):
                return clean_component
            return base_name

        return clean_component

    def populate_texture_selector(
        self,
        selected_mode="none",
        selected_texture_path=None,
        selected_component_index=0,
    ):
        self.texture_array_combo.blockSignals(True)
        self.texture_array_combo.clear()

        # Always offer the mesh-only mode on 3D items.
        self.texture_array_combo.addItem("None (mesh only)")
        self.texture_array_combo.setItemData(0, {"mode": "none"}, Qt.UserRole)
        target_index = 0

        if self.current_mesh is not None and self.current_subject_key is not None:
            n_vertices = len(self.current_mesh[0])
            cached_paths = self.texture_cache.get(self.current_subject_key, [])

            for texture_path in cached_paths:
                entry = self.texture_cache_entries.get(texture_path)
                if not entry:
                    continue
                if entry.get("n_vertices") != n_vertices:
                    continue

                labels = entry.get("labels", [])
                for comp_idx, comp_label in enumerate(labels):
                    display_label = self.format_combo_label(
                        texture_path,
                        comp_label,
                        len(labels),
                    )
                    item_data = {
                        "mode": "texture",
                        "texture_path": texture_path,
                        "component_index": comp_idx,
                    }
                    self.texture_array_combo.addItem(display_label)
                    combo_index = self.texture_array_combo.count() - 1
                    self.texture_array_combo.setItemData(combo_index, item_data, Qt.UserRole)

                    if (
                        selected_mode == "texture"
                        and texture_path == selected_texture_path
                        and comp_idx == selected_component_index
                    ):
                        target_index = combo_index

        self.texture_array_combo.setCurrentIndex(target_index)
        enabled = self.current_mesh is not None and self.texture_array_combo.count() > 0
        self.texture_array_combo.setEnabled(enabled)
        self.texture_array_label.setEnabled(enabled)
        self.texture_array_combo.blockSignals(False)

    def change_texture_array(self, index):
        if self.current_mesh is None or index < 0:
            return

        item_data = self.texture_array_combo.itemData(index, Qt.UserRole)
        if not isinstance(item_data, dict):
            return

        vertices, faces = self.current_mesh

        if item_data.get("mode") == "none":
            self.current_texture_path = None
            self.current_texture_component_index = None
            self.render_mesh(vertices, faces, reset_camera=False)
            self.info_label.setText(self.current_info_base + " | mesh only")
            return

        if item_data.get("mode") == "texture":
            texture_path = item_data.get("texture_path")
            comp_idx = int(item_data.get("component_index", 0))
            entry = self.texture_cache_entries.get(texture_path)
            if not entry:
                return
            arrays = entry.get("arrays", [])
            labels = entry.get("labels", [])
            if comp_idx < 0 or comp_idx >= len(arrays):
                return

            self.current_texture_path = texture_path
            self.current_texture_component_index = comp_idx
            self.current_texture_arrays = arrays
            self.current_texture_labels = labels
            self.render_texture_on_mesh(
                vertices,
                faces,
                arrays[comp_idx],
                labels[comp_idx],
                reset_camera=False,
            )

    # =========================================================================
    # VTK rendering
    # =========================================================================

    @staticmethod
    def build_polydata(vertices, faces):
        points = vtk.vtkPoints()
        vtk_vertices = numpy_to_vtk(vertices, deep=True)
        points.SetData(vtk_vertices)

        n_faces = faces.shape[0]
        packed = np.empty((n_faces, 4), dtype=np.int64)
        packed[:, 0] = 3
        packed[:, 1:] = faces

        vtk_faces = numpy_to_vtkIdTypeArray(packed.ravel(), deep=True)
        cells = vtk.vtkCellArray()
        cells.SetCells(n_faces, vtk_faces)

        polydata = vtk.vtkPolyData()
        polydata.SetPoints(points)
        polydata.SetPolys(cells)
        polydata.Modified()
        return polydata

    def clear_3d_scene(self):
        self.renderer.RemoveAllViewProps()
        self.current_actor = None
        self.scalar_bar = None
        self.render_window.Render()

    def render_mesh(self, vertices, faces, reset_camera=True):
        polydata = self.build_polydata(vertices, faces)

        normals = vtk.vtkPolyDataNormals()
        normals.SetInputData(polydata)
        normals.ConsistencyOn()
        normals.SplittingOff()
        normals.AutoOrientNormalsOn()
        normals.ComputePointNormalsOn()
        normals.Update()

        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(normals.GetOutputPort())
        mapper.ScalarVisibilityOff()

        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(0.82, 0.82, 0.86)
        actor.GetProperty().SetAmbient(0.20)
        actor.GetProperty().SetDiffuse(0.75)
        actor.GetProperty().SetSpecular(0.15)
        actor.GetProperty().SetSpecularPower(18.0)

        self.renderer.RemoveAllViewProps()
        self.renderer.AddActor(actor)
        self.current_actor = actor
        self.scalar_bar = None
        self.wireframe = False
        self.wireframe_button.setText("Wireframe (W)")

        if reset_camera:
            self.renderer.ResetCamera()
        self.renderer.ResetCameraClippingRange()
        self.render_window.Render()

    def render_texture_on_mesh(self, vertices, faces, values, texture_name="Texture", reset_camera=True):
        values = np.asarray(values, dtype=np.float64).reshape(-1)
        if len(values) != len(vertices):
            raise ValueError(
                "Texture = {} values, mesh = {} vertices.".format(len(values), len(vertices))
            )

        finite = np.isfinite(values)
        if not finite.any():
            raise ValueError("The texture contains no finite values.")

        finite_values = values[finite]
        data_min = float(np.min(finite_values))
        data_max = float(np.max(finite_values))

        kind, display_min, display_max = self.texture_display_config(finite_values, texture_name)

        polydata = self.build_polydata(vertices, faces)

        vtk_values_np = values.copy()
        vtk_values_np[~finite] = display_min
        vtk_values = numpy_to_vtk(vtk_values_np, deep=True)
        vtk_values.SetName("texture")
        polydata.GetPointData().SetScalars(vtk_values)

        normals = vtk.vtkPolyDataNormals()
        normals.SetInputData(polydata)
        normals.ConsistencyOn()
        normals.SplittingOff()
        normals.AutoOrientNormalsOn()
        normals.ComputePointNormalsOn()
        normals.Update()

        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(normals.GetOutputPort())
        mapper.SetScalarModeToUsePointData()
        mapper.ScalarVisibilityOn()
        mapper.SetScalarRange(display_min, display_max)

        lut = self.make_lookup_table(finite_values, display_min, display_max, kind)
        mapper.SetLookupTable(lut)
        if kind == "spangy negative bands" and hasattr(mapper, "UseLookupTableScalarRangeOn"):
            mapper.UseLookupTableScalarRangeOn()

        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetAmbient(0.35)
        actor.GetProperty().SetDiffuse(0.70)
        actor.GetProperty().SetSpecular(0.03)
        actor.GetProperty().SetSpecularPower(10.0)

        scalar_bar = vtk.vtkScalarBarActor()
        scalar_bar.SetLookupTable(lut)
        scalar_bar.SetTitle(self.colorbar_title(kind, texture_name)[:35])
        scalar_bar.SetNumberOfLabels(5)
        if kind == "spangy negative bands":
            # For indexed Spangy labels, show only the three annotated bands.
            scalar_bar.SetNumberOfLabels(0)
            if hasattr(scalar_bar, "DrawAnnotationsOn"):
                scalar_bar.DrawAnnotationsOn()
            if hasattr(scalar_bar, "SetMaximumNumberOfColors"):
                scalar_bar.SetMaximumNumberOfColors(3)
        scalar_bar.SetWidth(0.10)
        scalar_bar.SetHeight(0.55)
        scalar_bar.SetPosition(0.87, 0.20)
        try:
            scalar_bar.GetTitleTextProperty().SetColor(1.0, 1.0, 1.0)
            scalar_bar.GetLabelTextProperty().SetColor(1.0, 1.0, 1.0)
        except Exception:
            pass

        self.renderer.RemoveAllViewProps()
        self.renderer.AddActor(actor)
        if hasattr(self.renderer, "AddActor2D"):
            self.renderer.AddActor2D(scalar_bar)
        else:
            self.renderer.AddViewProp(scalar_bar)

        self.current_actor = actor
        self.scalar_bar = scalar_bar
        self.update_scalar_bar_contrast()
        self.wireframe = False
        self.wireframe_button.setText("Wireframe (W)")

        clipped = np.mean((finite_values < display_min) | (finite_values > display_max)) * 100.0
        self.info_label.setText(
            self.current_info_base
            + " | {} | data [{:.4g}, {:.4g}] | display [{:.4g}, {:.4g}] | clipping {:.1f}%".format(
                kind, data_min, data_max, display_min, display_max, clipped
            )
        )

        if reset_camera:
            self.renderer.ResetCamera()
        self.renderer.ResetCameraClippingRange()
        self.render_window.Render()

    def colorbar_title(self, kind, texture_name):
        source = os.path.basename(self.current_texture_path or "").lower()
        if kind == "DPF":
            return "DPF"
        if kind == "mean curvature":
            return "Mean curvature"
        if kind == "spangy negative bands":
            return "Negative bands"
        if kind == "discrete labels":
            if "spangy" in source and ("dom_band" in source or "dominant" in source):
                return "Spangy dominant band"
            clean = str(texture_name or "Labels").strip()
            return clean if clean and not clean.lower().startswith("array ") else "Labels"
        clean = str(texture_name or "Texture").strip()
        if not clean or clean.lower().startswith("array "):
            clean = self.infer_texture_name_from_filename(self.current_texture_path or "")
        return clean

    def texture_display_config(self, finite_values, texture_name):
        data = np.asarray(finite_values, dtype=np.float64)
        vmin = float(np.min(data))
        vmax = float(np.max(data))
        unique = np.unique(data)

        source_name = " ".join([
            os.path.basename(self.current_texture_path or ""),
            str(texture_name or ""),
        ]).lower()

        # IMPORTANT: detect Spangy BEFORE the generic discrete-label branch.
        # Otherwise a Spangy texture (integer labels) is consumed by the generic
        # categorical palette and every band receives a random color.
        if "spangy" in source_name and ("dom_band" in source_name or "dominant" in source_name):
            return "spangy negative bands", -6.0, -4.0

        if self.looks_discrete(unique, vmin, vmax):
            if np.isclose(vmin, vmax):
                vmax = vmin + 1.0
            return "discrete labels", vmin, vmax

        if "dpf" in source_name:
            return "DPF", -0.01, 0.01

        curvature_tokens = (
            "mean_curv", "mean-curv", "meancurv", "mean curvature",
            "courbure", "curvature", "filt_mean", "mean_"
        )
        if any(token in source_name for token in curvature_tokens):
            return "mean curvature", -0.6, 0.6

        if vmin < 0.0 < vmax:
            abs_values = np.abs(data)
            robust = float(np.nanpercentile(abs_values, 98.0))
            if robust <= 0 or not np.isfinite(robust):
                robust = max(abs(vmin), abs(vmax))
            if robust <= 0:
                robust = 1.0
            return "signed continuous", -robust, robust

        lo = float(np.nanpercentile(data, 2.0))
        hi = float(np.nanpercentile(data, 98.0))
        if not np.isfinite(lo) or not np.isfinite(hi) or np.isclose(lo, hi):
            lo, hi = vmin, vmax
        if np.isclose(lo, hi):
            hi = lo + 1.0
        return "continuous", lo, hi

    @staticmethod
    def looks_discrete(unique_values, vmin, vmax):
        if len(unique_values) > 32:
            return False
        if len(unique_values) == 0:
            return False
        return np.allclose(unique_values, np.round(unique_values), atol=1e-6)

    def make_lookup_table(self, finite_values, vmin, vmax, kind):
        unique = np.unique(finite_values)

        if kind == "spangy negative bands":
            # Exact indexed mapping for the three negative Spangy bands only.
            # Any other value is rendered with the pale cortical background color.
            lut = vtk.vtkLookupTable()
            lut.SetNumberOfTableValues(3)
            lut.Build()
            lut.SetTableValue(0, 1.00, 0.05, 0.02, 1.0)  # -6 / B-6 = red
            lut.SetTableValue(1, 0.15, 0.85, 0.20, 1.0)  # -5 / B-5 = green
            lut.SetTableValue(2, 0.02, 0.25, 0.90, 1.0)  # -4 / B-4 = blue
            lut.SetNanColor(0.93, 0.87, 0.84, 1.0)
            lut.SetAnnotation(-6.0, "B-6")
            lut.SetAnnotation(-5.0, "B-5")
            lut.SetAnnotation(-4.0, "B-4")
            if hasattr(lut, "IndexedLookupOn"):
                lut.IndexedLookupOn()
            return lut

        if kind == "discrete labels":
            min_int = int(round(float(np.min(unique))))
            max_int = int(round(float(np.max(unique))))
            span = max_int - min_int + 1
            lut = vtk.vtkLookupTable()
            if 1 <= span <= 256:
                lut.SetNumberOfTableValues(span)
                lut.SetTableRange(min_int, max_int)
                lut.Build()

                # Generic categorical palette for other discrete textures.
                for i in range(span):
                    hue = (0.07 + i * 0.61803398875) % 1.0
                    r, g, b = self.hsv_to_rgb(hue, 0.70, 0.95)
                    lut.SetTableValue(i, r, g, b, 1.0)
                return lut

        if kind == "DPF":
            stops = [
                (0.00, (0.02, 0.05, 0.28)),
                (0.20, (0.06, 0.22, 0.55)),
                (0.40, (0.08, 0.50, 0.72)),
                (0.58, (0.28, 0.70, 0.70)),
                (0.76, (0.65, 0.84, 0.62)),
                (1.00, (1.00, 0.99, 0.82)),
            ]
        elif kind == "mean curvature":
            stops = [
                (0.00, (0.20, 0.05, 0.28)),
                (0.12, (0.18, 0.24, 0.68)),
                (0.28, (0.08, 0.58, 0.86)),
                (0.42, (0.00, 0.82, 0.64)),
                (0.50, (0.38, 0.95, 0.28)),
                (0.62, (0.90, 0.92, 0.12)),
                (0.76, (1.00, 0.55, 0.05)),
                (0.90, (0.88, 0.15, 0.02)),
                (1.00, (0.45, 0.00, 0.00)),
            ]
        elif kind == "signed continuous":
            stops = [
                (0.00, (0.10, 0.25, 0.75)),
                (0.50, (0.97, 0.97, 0.97)),
                (1.00, (0.75, 0.10, 0.10)),
            ]
        else:
            stops = [
                (0.00, (0.18, 0.05, 0.40)),
                (0.25, (0.16, 0.35, 0.62)),
                (0.50, (0.10, 0.62, 0.55)),
                (0.75, (0.55, 0.82, 0.30)),
                (1.00, (0.98, 0.90, 0.15)),
            ]

        lut = vtk.vtkLookupTable()
        lut.SetNumberOfTableValues(256)
        lut.SetTableRange(vmin, vmax)
        lut.Build()

        def interp_color(x):
            if x <= stops[0][0]:
                return stops[0][1]
            if x >= stops[-1][0]:
                return stops[-1][1]
            for (x0, c0), (x1, c1) in zip(stops[:-1], stops[1:]):
                if x0 <= x <= x1:
                    t = (x - x0) / (x1 - x0)
                    return tuple(c0[k] * (1.0 - t) + c1[k] * t for k in range(3))
            return stops[-1][1]

        for i in range(256):
            x = i / 255.0
            r, g, b = interp_color(x)
            lut.SetTableValue(i, r, g, b, 1.0)

        return lut

    @staticmethod
    def hsv_to_rgb(h, s, v):
        i = int(h * 6.0)
        f = h * 6.0 - i
        p = v * (1.0 - s)
        q = v * (1.0 - f * s)
        t = v * (1.0 - (1.0 - f) * s)
        i %= 6
        if i == 0:
            return v, t, p
        if i == 1:
            return q, v, p
        if i == 2:
            return p, v, t
        if i == 3:
            return p, q, v
        if i == 4:
            return t, p, v
        return v, p, q

    # =========================================================================
    # 3D controls
    # =========================================================================

    def reset_3d_view(self):
        if self.current_actor is None:
            return
        self.renderer.ResetCamera()
        self.renderer.ResetCameraClippingRange()
        self.render_window.Render()

    def toggle_wireframe(self):
        if self.current_actor is None:
            return

        self.wireframe = not self.wireframe
        if self.wireframe:
            self.current_actor.GetProperty().SetRepresentationToWireframe()
            self.wireframe_button.setText("Surface (W)")
        else:
            self.current_actor.GetProperty().SetRepresentationToSurface()
            self.wireframe_button.setText("Wireframe (W)")
        self.render_window.Render()

    # =========================================================================
    # Navigation / rating
    # =========================================================================

    def next_file(self):
        if self.files and self.current_index < len(self.files) - 1:
            self.current_index += 1
            self.show_current_file()

    def previous_file(self):
        if self.files and self.current_index > 0:
            self.current_index -= 1
            self.show_current_file()

    def select_from_list(self, row):
        if row < 0 or row >= len(self.files):
            return
        self.current_index = row
        self.show_current_file()

    def rate_current(self, rating):
        if self.qc_mode == "scores" and rating in self.rating_folders:
            self.classify_current(rating)

    def classify_orientation(self, orientation):
        if self.qc_mode == "orientation" and orientation in self.orientation_folders:
            self.classify_current(orientation)

    def classify_current(self, rating):
        if not self.files or self._pending_rating_navigation:
            return

        filename = self.files[self.current_index]
        classifications = self.active_classifications()
        folders = self.rating_folders if self.qc_mode == "scores" else self.orientation_folders
        previous_rating = classifications.get(filename)
        output_root = self.output_root_path()
        if output_root is None:
            return

        try:
            os.makedirs(output_root, exist_ok=True)
            destination_folder = os.path.join(output_root, folders[rating])
            os.makedirs(destination_folder, exist_ok=True)
            source = os.path.join(self.folder, filename)
            destination = os.path.join(destination_folder, filename)

            # Copy first; do not discard an existing classified copy if copying fails.
            shutil.copy2(source, destination)
            if os.path.isfile(source + ".json"):
                shutil.copy2(source + ".json", destination + ".json")
            elif os.path.isfile(destination + ".json"):
                os.remove(destination + ".json")
            if previous_rating is not None and previous_rating != rating:
                old_copy = os.path.join(output_root, folders[previous_rating], filename)
                if os.path.exists(old_copy):
                    try:
                        os.remove(old_copy)
                        if os.path.isfile(old_copy + ".json"):
                            os.remove(old_copy + ".json")
                    except OSError:
                        pass

            classifications[filename] = rating
            try:
                if self.qc_mode == "scores":
                    self.save_ratings()
                else:
                    self.save_orientations()
            except Exception:
                if previous_rating is None:
                    classifications.pop(filename, None)
                else:
                    classifications[filename] = previous_rating
                raise
            # Update only the rated row. Rebuilding the entire list rereads EVERY
            # GIFTI file from disk, causing long GUI freezes on mesh datasets.
            self.update_rated_list_item(self.current_index)
            self.update_stats()
            self.statusBar().showMessage("Classified {}: {}".format(filename, rating), 4000)
        except Exception as exc:
            traceback.print_exc()
            QMessageBox.critical(self, "Rating error", "Unable to rate {}:\n{}".format(filename, exc))
            return

        # Rating the final file does not need a costly VTK scene rebuild.
        if self.current_index >= len(self.files) - 1:
            self.update_header(filename, "QC file")
            return

        # Keep the VTK native renderer out of the originating Qt button event.
        # Releasing an old scene and rebuilding a new one within the same event
        # can trigger native crashes on some Qt/VTK driver combinations.
        self._pending_rating_navigation = True
        QTimer.singleShot(150, self._finish_rating_navigation)

    def _finish_rating_navigation(self):
        try:
            if self.files and self.current_index < len(self.files) - 1:
                self.current_index += 1
                self.show_current_file()
        except Exception:
            traceback.print_exc()
            QMessageBox.critical(self, "Navigation error", traceback.format_exc())
        finally:
            self._pending_rating_navigation = False

    def take_screenshot(self):
        if not self.files or not self.folder:
            QMessageBox.information(self, "Screenshot", "Open a QC folder before taking a screenshot.")
            return

        output_root = self.output_root_path()
        screenshot_dir = os.path.join(output_root, self.screenshots_folder_name)
        os.makedirs(screenshot_dir, exist_ok=True)

        filename = self.files[self.current_index]
        base = re.sub(r"(?i)(\.surf)?\.gii$|\.nii\.gz$|\.nii$|\.vtk$|\.(?:png|jpe?g)$", "", filename)
        base = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("_") or "view"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output_path = os.path.join(screenshot_dir, "{}__{}.png".format(base, timestamp))

        try:
            if self.viewer_stack.currentWidget() is self.vtk_container:
                self.render_window.Render()
                capture = vtk.vtkWindowToImageFilter()
                capture.SetInput(self.render_window)
                # Save an opaque screenshot: RGB keeps the VTK renderer background
                # instead of exporting it as a transparent alpha channel.
                capture.SetInputBufferTypeToRGB()
                capture.ReadFrontBufferOff()
                capture.Update()

                writer = vtk.vtkPNGWriter()
                writer.SetFileName(output_path)
                writer.SetInputConnection(capture.GetOutputPort())
                writer.Write()
            elif self.viewer_stack.currentWidget() is self.nifti_view_2d:
                pixmap = self.nifti_view_2d.viewport().grab()
                if pixmap.isNull() or not pixmap.save(output_path, "PNG"):
                    raise RuntimeError("Qt could not save the NIfTI screenshot.")
            else:
                pixmap = self.png_view.viewport().grab()
                if pixmap.isNull() or not pixmap.save(output_path, "PNG"):
                    raise RuntimeError("Qt could not save the PNG screenshot.")
        except Exception as e:
            QMessageBox.critical(self, "Screenshot error", "Unable to save the screenshot:\n{}".format(e))
            return

        self.statusBar().showMessage("Screenshot saved: {}".format(output_path), 7000)

    # =========================================================================
    # List / stats
    # =========================================================================

    def update_rated_list_item(self, index):
        """Refresh a single rating without reloading any GIFTI or VTK files."""
        if index < 0 or index >= len(self.files):
            return
        item = self.list_widget.item(index)
        if item is None:
            return
        filename = self.files[index]
        rating = self.active_classifications().get(filename)
        # Keep the existing file-type marker and filename as displayed.
        old_text = item.text()
        marker_end = old_text.find("]")
        suffix = old_text[marker_end + 1:] if marker_end >= 0 else " " + filename
        item.setText("[{}]{}".format(rating if rating else " ", suffix))
        item.setData(QCFileDelegate.COLOR_ROLE, self.active_colors().get(rating))
        item.setData(Qt.BackgroundRole, None)
        item.setData(Qt.ForegroundRole, None)

    def refresh_file_list(self):
        selected = self.current_index
        self.list_widget.blockSignals(True)
        self.list_widget.clear()

        for filename in self.files:
            rating = self.active_classifications().get(filename)

            if self.is_image(filename):
                file_type = self.image_file_type(filename)
            elif self.is_nifti(filename):
                file_type = "NII"
            elif self.is_vtk(filename):
                file_type = "VTK"
            else:
                path = os.path.join(self.folder, filename)
                try:
                    file_type = "MESH" if self.gifti_kind(path) == "surface" else "TEX"
                except Exception:
                    file_type = "GII"

            prefix = "[{}]".format(rating) if rating else "[ ]"
            item = QListWidgetItem("{}[{}] {}".format(prefix, file_type, filename))

            item.setData(QCFileDelegate.COLOR_ROLE, self.active_colors().get(rating))

            self.list_widget.addItem(item)

        if self.files:
            self.list_widget.setCurrentRow(min(selected, len(self.files) - 1))

        self.list_widget.blockSignals(False)
        self.filter_review_files(self.file_search.text())

    def update_stats(self):
        values = self.active_classifications()
        categories = {"scores": self.rating_folders, "orientation": self.orientation_folders,
                      "endpoints": ENDPOINT_CHOICES}[self.qc_mode]
        counts = {key: sum(value == key for value in values.values()) for key in categories}
        classified = sum(counts.values())
        self.review_progress.setValue(round(100 * classified / len(self.files)) if self.files else 0)
        self.stats_label.setText(
            "Total: {}   |   {}: {}   |   Remaining: {}   |   ".format(
                len(self.files), "Rated" if self.qc_mode == "scores" else "Classified",
                classified, len(self.files) - classified
            ) + "   |   ".join("{}: {}".format(key, counts[key]) for key in categories)
        )

    def closeEvent(self, event):
        if self.qc_worker is not None and self.qc_worker.isRunning():
            self.qc_worker.wait()
        try:
            self.vtk_widget.close()
        except Exception:
            pass
        event.accept()


if __name__ == "__main__":
    # Fatal native VTK / OpenGL faults normally bypass Python exceptions.
    # faulthandler prints a Python stack to the terminal when possible.
    faulthandler.enable(all_threads=True)
    QApplication.setAttribute(Qt.AA_DontUseNativeDialogs, True)
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    viewer = QCViewer()
    viewer.showMaximized()
    sys.exit(app.exec_())