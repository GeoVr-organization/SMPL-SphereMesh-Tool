import csv
import importlib.util
import json
from datetime import datetime
import random
import tempfile
import os
from pathlib import Path
import numpy as np
import pyvista as pv
import vtk
from PyQt6.QtWidgets import QApplication, QMainWindow, QWidget, QVBoxLayout, QStackedLayout, QHBoxLayout, QSlider, QLabel, QPushButton, QCheckBox, QComboBox, QMenuBar, QMenu, QGroupBox, QDoubleSpinBox, QSpinBox, QFileDialog, QMessageBox, QDialog, QDialogButtonBox, QFormLayout, QScrollArea, QListWidget, QLineEdit, QPlainTextEdit, QButtonGroup, QGridLayout
from PyQt6.QtCore import QEvent, QObject, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QKeyEvent, QShortcut, QKeySequence
from pyvistaqt import QtInteractor
import torch as tc

from src.app_paths import data_file, resource_path, user_data_dir
from src.sphere_fit import MAX_PROTRUSION_WEIGHT
from src.sphere_manager import (
    LBS_MAX_JOINTS,
    MIRROR_TWIN_TOLERANCE,
    ConnectionCandidate,
    SphereManager,
    describe_sphere_indices,
)
from src.triple_view import TripleView
from smpl_pytorch.smpl import JOINT_INDEX_TO_LABEL
from src.export_smpl_fbx import export_smpl_to_fbx
from src.smpl_forward_compat import my_function_forward
from src.smpl_models import (
    GENDER_TO_DISPLAY_NAME,
    GENDERS,
    MALE,
    beta_offsets_directory,
    load_smpl_model,
    startup_spheremesh_template_path,
)

from src.utils import measure_time

# Initial SMPL shape coefficients (10). Used as-is (no clipping). Edit to change startup shape.
DEFAULT_BETA: tuple[float, ...] = (
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0
    )
# SMPL joint indices of the hips (left_hip sits at +X, the body's left).
LEFT_HIP_JOINT = 1
RIGHT_HIP_JOINT = 2
# Startup pose: each hip turned this much about Z (rad), left +, right -, legs apart. It is the
# star pose of SMFitting/examples/SMPL_starpose.obj, which the male startup template is fitted
# to (measured: every OBJ vertex within 0.001 mm of the posed body).
STAR_POSE_HIP_ABDUCTION = 0.3
# Slider internal value I represents beta = I/10. Wide range avoids clipping loaded defaults/text betas;
# +-3.0 covers every row of data/random_shapes.csv.
BETA_SLIDER_INT_MIN = -30
BETA_SLIDER_INT_MAX = 30

SPHEREMESH_TXT_TITLE = "Sphere Mesh 2.0"

# A left press and release closer than this (pixels) is a click, not a camera drag.
CONNECTION_CLICK_MAX_MOVEMENT_PIXELS = 5
# vtkCellPicker tolerance as a fraction of the window diagonal; connector tubes are thin.
CONNECTION_PICK_TOLERANCE = 0.005

# Heatmap in the style of SMFitting's DistanceHeatmapSurface (SMFitting/ObjMesh.py): flat
# bands symmetric about 0, cool where the body is inside the sphere-mesh (the spheres stick
# out through it) and warm outside, meeting at 0 with a hard break so even a tiny d shows
# its sign.
HEATMAP_DISTANCE_LIMIT_MM = 20.0   # mm; the colour scale spans +-this
HEATMAP_BAND_WIDTH_MM = 5.0        # mm; each band is one flat colour this wide
HEATMAP_INSIDE_COLOR_ANCHORS = ("#8ee8f2", "#2fa4e7", "#1f5fd0", "#0d2a85")   # cyan near 0 -> dark blue
HEATMAP_OUTSIDE_COLOR_ANCHORS = ("#ffe45c", "#ffa63d", "#e8492e", "#8c1010")  # yellow near 0 -> dark red
# Above +limit a vertex is out of tolerance; below -limit it stays in the deepest blue.
HEATMAP_CUTOFF_COLOR = "#4a4a4a"
# Nearly flat lighting while the heatmap shows, so a band reads as one colour all round.
HEATMAP_AMBIENT = 0.85
HEATMAP_DIFFUSE = 0.2
HEATMAP_SCALARS_NAME = "heatmap"
HEATMAP_CUTOFF_TEXT_NAME = "heatmap_cutoff_text"

_RANDOM_POSE_CSV = data_file("random_pose.csv")
_RANDOM_SHAPE_CSV = data_file("random_shapes.csv")


def _random_pose_csv_column_order():
    """Header column order for ``data/random_pose.csv`` (72 SMPL pose axes)."""
    cols = []
    for i in range(24):
        jn = JOINT_INDEX_TO_LABEL[i]
        for d in range(3):
            cols.append(f"theta_{jn}_{d}")
    return cols


def _load_random_pose_rows() -> list[tc.Tensor]:
    """The valid 72-value rows of ``data/random_pose.csv`` in file order; [] if it is missing."""
    if not _RANDOM_POSE_CSV.is_file():
        return []
    pose_columns = _random_pose_csv_column_order()
    pose_rows = []
    with _RANDOM_POSE_CSV.open(newline="", encoding="utf-8") as pose_file:
        for csv_row in csv.DictReader(pose_file):
            try:
                pose_values = [float(csv_row[column]) for column in pose_columns]
            except (KeyError, TypeError, ValueError):
                continue
            pose_rows.append(tc.tensor(pose_values, dtype=tc.float64))
    return pose_rows


def _load_random_shape_rows() -> list[tc.Tensor]:
    """The 10-beta rows of ``data/random_shapes.csv`` (no header) in file order; [] if it is missing."""
    if not _RANDOM_SHAPE_CSV.is_file():
        return []
    shape_rows = []
    with _RANDOM_SHAPE_CSV.open(newline="", encoding="utf-8") as shape_file:
        for csv_row in csv.reader(shape_file):
            try:
                beta_values = [float(value) for value in csv_row]
            except ValueError:
                continue  # a header line, should the file ever get one
            if len(beta_values) != 10:
                continue
            shape_rows.append(tc.tensor(beta_values, dtype=tc.float64))
    return shape_rows


def _sample_color_ramp(anchors, count):
    """count float RGB colours evenly spaced along the hex anchors (SMFitting's sampleColorRamp)."""
    anchor_rgb = np.array([pv.Color(anchor).float_rgb for anchor in anchors])
    positions = np.linspace(0.0, len(anchors) - 1, count)
    colors = []
    for position in positions:
        lower = min(int(position), len(anchors) - 2)
        fraction = position - lower
        colors.append(tuple((1 - fraction) * anchor_rgb[lower] + fraction * anchor_rgb[lower + 1]))
    return colors


def _build_heatmap_lookup_table() -> pv.LookupTable:
    """The heatmap's banded lookup table over +-HEATMAP_DISTANCE_LIMIT_MM.

    One table entry per band, deepest blue ... cyan | yellow ... dark red, so VTK's linear
    mapping puts each band edge on a multiple of HEATMAP_BAND_WIDTH_MM and 0 on the break
    between cool and warm. Above the range is the cutoff grey. Below it VTK clamps to the
    first entry, so it stays deepest blue without a below-range swatch in the legend,
    as in SMFitting's colour bar.
    """
    band_count = max(1, int(round(HEATMAP_DISTANCE_LIMIT_MM / HEATMAP_BAND_WIDTH_MM)))
    inside_bands = _sample_color_ramp(HEATMAP_INSIDE_COLOR_ANCHORS, band_count)
    outside_bands = _sample_color_ramp(HEATMAP_OUTSIDE_COLOR_ANCHORS, band_count)
    band_colors = inside_bands[::-1] + outside_bands
    band_rgba = np.array([[*band_color, 1.0] for band_color in band_colors]) * 255.0
    return pv.LookupTable(
        values=np.round(band_rgba).astype(np.uint8),
        scalar_range=(-HEATMAP_DISTANCE_LIMIT_MM, HEATMAP_DISTANCE_LIMIT_MM),
        above_range_color=HEATMAP_CUTOFF_COLOR,
    )


def _style_heatmap_actor(actor) -> None:
    """Make actor draw its HEATMAP_SCALARS_NAME point data as the banded, flat-lit heatmap."""
    actor_property = actor.GetProperty()
    actor_property.SetAmbient(HEATMAP_AMBIENT)
    actor_property.SetDiffuse(HEATMAP_DIFFUSE)
    actor_property.SetSpecular(0.0)
    mapper = actor.GetMapper()
    mapper.SetLookupTable(_build_heatmap_lookup_table())
    mapper.SetScalarRange(-HEATMAP_DISTANCE_LIMIT_MM, HEATMAP_DISTANCE_LIMIT_MM)
    mapper.SetScalarModeToUsePointFieldData()
    mapper.SelectColorArray(HEATMAP_SCALARS_NAME)
    # Interpolating the distance, not the colour, keeps every band edge sharp
    # across a triangle instead of blending the two bands.
    mapper.SetInterpolateScalarsBeforeMapping(True)
    mapper.ScalarVisibilityOn()


def _slider_int_for_beta(v: float) -> int:
    """Map beta to slider integer, clamped only to Qt-safe slider range (not shape clipping)."""
    x = int(round(float(v) * 10))
    return max(BETA_SLIDER_INT_MIN, min(BETA_SLIDER_INT_MAX, x))


def _format_beta_label(v: float) -> str:
    if v == 0.0:
        return "0"
    av = abs(v)
    if av >= 1000 or av < 1e-3:
        return f"{v:.6g}"
    return f"{v:.6f}".rstrip("0").rstrip(".")


_NON_INTERACTIVE = os.environ.get("SPHEREMESH_NON_INTERACTIVE", "") not in ("", "0", "false", "False")


def set_non_interactive(enabled: bool) -> None:
    """Run without blocking on modal dialogs, for headless and automated runs.

    Qt modals block the event loop until a human dismisses them, which stalls a scripted run
    indefinitely and, worse, does so silently: the script simply appears to hang. In this
    mode the confirmations that would block answer themselves with the non-destructive
    choice (unsaved changes are discarded, since a script that wanted them kept would have
    saved), and informational reports print to stdout instead of opening a box.

    Defaults from the SPHEREMESH_NON_INTERACTIVE environment variable so a runner can set it
    without importing this module.
    """
    global _NON_INTERACTIVE
    _NON_INTERACTIVE = bool(enabled)


def is_non_interactive() -> bool:
    """True when modal dialogs are being suppressed; see set_non_interactive."""
    return _NON_INTERACTIVE


def default_beta_tensor() -> tc.Tensor:
    """Return ``DEFAULT_BETA`` as a float64 tensor (exact values, no clipping)."""
    if len(DEFAULT_BETA) != 10:
        raise ValueError("DEFAULT_BETA must have length 10")
    return tc.tensor([float(x) for x in DEFAULT_BETA], dtype=tc.float64)


def short_joint_label(joint_index: int) -> str:
    """SMPL joint name with left_/right_ shortened to L/R, for narrow widgets: "L shoulder"."""
    return JOINT_INDEX_TO_LABEL[joint_index].replace("left_", "L ").replace("right_", "R ")


def default_theta_tensor() -> tc.Tensor:
    """Return the startup pose as a float64 tensor: the star pose, every other joint at 0."""
    theta = tc.zeros(72, dtype=tc.float64)
    theta[3 * LEFT_HIP_JOINT + 2] = STAR_POSE_HIP_ABDUCTION
    theta[3 * RIGHT_HIP_JOINT + 2] = -STAR_POSE_HIP_ABDUCTION
    return theta


class Skeleton:
    """Simple skeleton class to store joint and kinematic tree information"""

    def __init__(self, joints, kintree, Rs, *, rs_are_global: bool = True, world_transforms=None):
        """
        Args:
            joints: Joint positions in world space (J, 3).
            kintree: Parent index per joint.
            Rs: Global (J, 3, 3) world rotations per joint, or per-bone locals if
                ``rs_are_global=False`` (then composed along ``kintree`` as in classic SMPL).
            world_transforms: SMPL's FK world transforms (J, 4, 4), or None. LBS posing
                needs them: ``joints`` are regressed from the posed mesh and sit up to a
                few millimetres from the FK joint translations once posed.
        """
        self.joints = joints  # Joint positions (already in world space)
        self.kintree = np.asarray(kintree, dtype=np.int64).reshape(-1)
        self.Rs = np.asarray(Rs, dtype=np.float64)
        self.world_transforms = (
            np.asarray(world_transforms, dtype=np.float64) if world_transforms is not None else None
        )
        if rs_are_global:
            self.global_Rs = self.Rs
        else:
            self.global_Rs = self._compute_global_rotations(self.Rs, self.kintree)

    def _compute_global_rotations(self, Rs, kintree):
        """Compute global rotation matrices by accumulating along the kinematic chain."""
        global_Rs = np.zeros_like(Rs)
        global_Rs[0] = Rs[0]

        for i in range(1, len(kintree)):
            parent_idx = int(kintree[i])
            if parent_idx < 0:
                global_Rs[i] = Rs[i]
                continue
            global_Rs[i] = np.dot(global_Rs[parent_idx], Rs[i])

        return global_Rs
    
    def get_joint_rotation(self, joint_idx):
        """Get global rotation matrix for a specific joint"""
        return self.global_Rs[joint_idx]
    
    def transform_point(self, local_point, joint_idx):
        """Transform a point from joint local space to world space"""
        R = self.global_Rs[joint_idx]
        joint_pos = self.joints[joint_idx]
        return np.dot(R, local_point) + joint_pos


class AddConnectionDialog(QDialog):
    """Pick 2 or 3 sphere indices (distinct) to form a connection."""

    def __init__(self, parent, num_spheres: int):
        super().__init__(parent)
        self.setWindowTitle("Add connection")
        self._num_spheres = num_spheres
        layout = QFormLayout(self)
        self._count_combo = QComboBox()
        self._count_combo.addItem("2 spheres", 2)
        if num_spheres >= 3:
            self._count_combo.addItem("3 spheres", 3)
        layout.addRow("Connection:", self._count_combo)
        self._index_combos = []
        for k in range(3):
            cb = QComboBox()
            for j in range(num_spheres):
                cb.addItem(str(j), j)
            self._index_combos.append(cb)
            layout.addRow(f"Sphere index {k + 1}:", cb)
            cb.setVisible(k < 2)
        self._count_combo.currentIndexChanged.connect(self._sync_visibility)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)
        self._sync_visibility()

    def _sync_visibility(self):
        n = self._count_combo.currentData()
        if n is None:
            n = 2
        for k in range(3):
            self._index_combos[k].setVisible(k < n)

    def get_indices(self):
        n = self._count_combo.currentData()
        if n is None:
            n = 2
        return [self._index_combos[k].currentData() for k in range(n)]


class CreateConnectionDialog(QDialog):
    """Ask whether to create the cone or triangle on the Ctrl+clicked spheres, or discard them.

    Enter presses Create (the default button), Esc discards. A blocked candidate (already
    covered, or no geometry) leaves only Discard. The mirror checkbox appears when the
    X-mirrored connection can be built; on_mirror_toggled(bool) shows or hides its preview.
    """

    def __init__(self, parent, candidate: ConnectionCandidate, mirror_checked: bool, on_mirror_toggled=None):
        super().__init__(parent)
        self.setWindowTitle("Create connection")
        self.candidate = candidate
        sphere_indices = candidate.sphere_indices
        kind = "cone" if len(sphere_indices) == 2 else "triangle"
        sphere_list = ", ".join(str(i) for i in sphere_indices[:-1]) + f" and {sphere_indices[-1]}"
        layout = QVBoxLayout(self)
        self.question_label = QLabel(f"Create a {kind} between spheres {sphere_list}?")
        layout.addWidget(self.question_label)

        self.blocking_label = None
        blocking_reason = candidate.blocking_reason()
        if blocking_reason is not None:
            self.blocking_label = QLabel(blocking_reason)
            self.blocking_label.setStyleSheet("color: #c0392b;")
            layout.addWidget(self.blocking_label)

        self.removal_label = None
        if candidate.connections_to_remove:
            self.removal_label = QLabel(
                "It replaces the redundant "
                + ", ".join(
                    SphereManager.describe_connection(redundant_connection)
                    for redundant_connection in candidate.connections_to_remove
                )
                + " on its edges."
            )
            layout.addWidget(self.removal_label)

        self.mirror_checkbox = None
        self.mirror_note_label = None
        if candidate.mirror_connection is not None:
            mirror_text = f"Also create the mirrored {describe_sphere_indices(candidate.mirror_sphere_indices)}"
            if candidate.mirror_connections_to_remove:
                mirror_text += " (replacing the redundant " + ", ".join(
                    SphereManager.describe_connection(redundant_connection)
                    for redundant_connection in candidate.mirror_connections_to_remove
                ) + ")"
            self.mirror_checkbox = QCheckBox(mirror_text)
            self.mirror_checkbox.setChecked(bool(mirror_checked))
            if on_mirror_toggled is not None:
                self.mirror_checkbox.toggled.connect(on_mirror_toggled)
            layout.addWidget(self.mirror_checkbox)
        elif candidate.mirror_covering_connection is not None:
            mirror_description = describe_sphere_indices(candidate.mirror_sphere_indices)
            covering_indices = candidate.mirror_covering_connection.sphere_indices
            if len(covering_indices) == len(candidate.mirror_sphere_indices):
                note = f"The mirrored {mirror_description} already exists."
            else:
                note = f"The mirrored {mirror_description} is already an edge of {describe_sphere_indices(covering_indices)}."
            self.mirror_note_label = QLabel(note)
            layout.addWidget(self.mirror_note_label)
        elif candidate.spheres_without_mirror_twin:
            lone_spheres = candidate.spheres_without_mirror_twin
            if len(lone_spheres) == 1:
                subject = f"sphere {lone_spheres[0]} has"
            else:
                subject = "spheres " + ", ".join(str(i) for i in lone_spheres[:-1]) + f" and {lone_spheres[-1]} have"
            self.mirror_note_label = QLabel(
                f"No mirror: {subject} no X twin within {MIRROR_TWIN_TOLERANCE * 1000:.0f} mm."
            )
            layout.addWidget(self.mirror_note_label)

        buttons = QDialogButtonBox()
        self.create_button = buttons.addButton(
            f"Create {describe_sphere_indices(sphere_indices)}", QDialogButtonBox.ButtonRole.AcceptRole
        )
        self.discard_button = buttons.addButton("Discard", QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        can_create = candidate.connection is not None
        self.create_button.setEnabled(can_create)
        self.create_button.setDefault(can_create)
        self.discard_button.setDefault(not can_create)
        layout.addWidget(buttons)

    def include_mirror(self) -> bool:
        """Whether Create should also add the mirrored connection."""
        return self.mirror_checkbox is not None and self.mirror_checkbox.isChecked()


class _ControlReleaseFilter(QObject):
    """Application-wide watcher that tells MainWindow when Ctrl goes up or the window deactivates.

    It sits on QApplication because the focused QtInteractor consumes key events without
    passing them to MainWindow, while after a click MainWindow has focus and VTK sees none.
    One release reaches the filter once per widget on the propagation chain; MainWindow acts
    on the first and ignores the rest. Events are never swallowed.
    """

    def __init__(self, main_window):
        super().__init__(main_window)
        self._main_window = main_window

    def eventFilter(self, watched, event):
        event_type = event.type()
        if (
            event_type == QEvent.Type.KeyRelease
            and event.key() == Qt.Key.Key_Control
            and not event.isAutoRepeat()
            and isinstance(watched, QWidget)
        ):
            self._main_window._on_control_released()
        elif event_type == QEvent.Type.WindowDeactivate and watched is self._main_window:
            self._main_window._abort_ctrl_sphere_selection()
        return False


class RemoveConnectionDialog(QDialog):
    """Pick an existing connection to remove, with optional sphere-index filter."""

    def __init__(self, parent, connections):
        super().__init__(parent)
        self.setWindowTitle("Remove connection")
        self._connections = [tuple(int(i) for i in conn) for conn in connections]
        self._filtered_map = []

        layout = QVBoxLayout(self)

        filter_row = QHBoxLayout()
        filter_row.addWidget(QLabel("Filter by sphere index:"))
        self._filter_edit = QLineEdit()
        self._filter_edit.setPlaceholderText("e.g. 0")
        filter_row.addWidget(self._filter_edit)
        self._filter_btn = QPushButton("Apply")
        self._filter_btn.clicked.connect(self._refresh_list)
        filter_row.addWidget(self._filter_btn)
        layout.addLayout(filter_row)

        self._list = QListWidget()
        layout.addWidget(self._list)

        self._filter_edit.returnPressed.connect(self._refresh_list)
        self._list.itemDoubleClicked.connect(lambda *_: self.accept())

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._refresh_list()

    def _refresh_list(self):
        text = self._filter_edit.text().strip()
        filter_index = None
        if text:
            try:
                filter_index = int(text)
            except ValueError:
                filter_index = None

        self._list.clear()
        self._filtered_map = []
        for conn in self._connections:
            if filter_index is not None and filter_index not in conn:
                continue
            self._filtered_map.append(conn)
            self._list.addItem(str(list(conn)))

        if self._list.count() > 0:
            self._list.setCurrentRow(0)

    def get_selected_connection(self):
        row = self._list.currentRow()
        if row < 0 or row >= len(self._filtered_map):
            return None
        return self._filtered_map[row]


class ImportObjDialog(QDialog):
    """Pick an OBJ file and how it should be placed in the scene."""

    _COLORS = (
        ("Tan", "tan"),
        ("Light gray", "lightgray"),
        ("Sky blue", "skyblue"),
        ("Salmon", "salmon"),
        ("Pale green", "palegreen"),
        ("White", "white"),
    )

    def __init__(self, parent, start_dir=""):
        super().__init__(parent)
        self.setWindowTitle("Import OBJ")
        self._start_dir = start_dir
        layout = QFormLayout(self)

        path_row = QHBoxLayout()
        self._path_edit = QLineEdit()
        self._path_edit.setPlaceholderText("Select an .obj file…")
        path_row.addWidget(self._path_edit)
        self._browse_btn = QPushButton("Browse…")
        self._browse_btn.clicked.connect(self._browse)
        path_row.addWidget(self._browse_btn)
        layout.addRow("File:", path_row)

        self._scale_spin = QDoubleSpinBox()
        self._scale_spin.setDecimals(4)
        self._scale_spin.setRange(0.0001, 10000.0)
        self._scale_spin.setSingleStep(0.1)
        self._scale_spin.setValue(1.0)
        self._scale_spin.setToolTip(
            "Uniform scale applied on import. The SMPL body is roughly 1.8 units tall, "
            "so a mesh authored in centimetres needs 0.01."
        )
        layout.addRow("Scale:", self._scale_spin)

        self._color_combo = QComboBox()
        for label, value in self._COLORS:
            self._color_combo.addItem(label, value)
        layout.addRow("Color:", self._color_combo)

        self._center_check = QCheckBox("Center on origin")
        self._center_check.setToolTip(
            "Translate the mesh so its bounding-box center sits at (0, 0, 0)."
        )
        layout.addRow(self._center_check)

        self._buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self._buttons.accepted.connect(self.accept)
        self._buttons.rejected.connect(self.reject)
        layout.addRow(self._buttons)

        self._path_edit.textChanged.connect(self._sync_ok_enabled)
        self._sync_ok_enabled()

    def _browse(self):
        filepath, _ = QFileDialog.getOpenFileName(
            self,
            "Select OBJ file",
            self._path_edit.text().strip() or self._start_dir,
            "OBJ (*.obj);;All files (*)",
        )
        if filepath:
            self._path_edit.setText(filepath)

    def _sync_ok_enabled(self):
        ok_button = self._buttons.button(QDialogButtonBox.StandardButton.Ok)
        ok_button.setEnabled(bool(self._path_edit.text().strip()))

    def get_options(self):
        return {
            "path": self._path_edit.text().strip(),
            "scale": float(self._scale_spin.value()),
            "color": self._color_combo.currentData(),
            "center": self._center_check.isChecked(),
        }


class FitSpheresDialog(QDialog):
    """Options for the geometric least-squares sphere fit.

    The centre displacement cap is the only real knob: it trades surface accuracy against
    how far the spheres drift off the medial axis, and on flat regions it is what stops the
    fit running away to the plane limit. See src/sphere_fit.py for why.
    """

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Fit Spheres to Body")
        layout = QFormLayout(self)

        self._offset_spin = QDoubleSpinBox()
        self._offset_spin.setDecimals(1)
        self._offset_spin.setRange(0.0, 200.0)
        self._offset_spin.setSingleStep(1.0)
        self._offset_spin.setValue(10.0)
        self._offset_spin.setSuffix(" mm")
        self._offset_spin.setToolTip(
            "Hard cap on how far each sphere centre may move from where it is now. "
            "0 fits radii only and leaves every centre exactly in place."
        )
        layout.addRow("Max centre offset:", self._offset_spin)

        self._band_spin = QDoubleSpinBox()
        self._band_spin.setDecimals(1)
        self._band_spin.setRange(1.0, 500.0)
        self._band_spin.setSingleStep(5.0)
        self._band_spin.setValue(50.0)
        self._band_spin.setSuffix(" mm")
        self._band_spin.setToolTip(
            "Only body vertices already within this distance of the sphere mesh are fitted. "
            "Hands, feet and the skull cap are covered by no sphere; leaving them in drags "
            "the nearest spheres toward them and wrecks the torso."
        )
        layout.addRow("Band half-width:", self._band_spin)

        self._protrusion_spin = QDoubleSpinBox()
        self._protrusion_spin.setDecimals(1)
        self._protrusion_spin.setRange(1.0, MAX_PROTRUSION_WEIGHT)
        self._protrusion_spin.setSingleStep(1.0)
        self._protrusion_spin.setValue(10.0)
        self._protrusion_spin.setToolTip(
            "How much harder a sphere poking through the surface is penalised than a gap. "
            "At 1 the fit is a plain surface fit, whose best radius is the mean distance to "
            "the assigned vertices rather than the smallest, so every sphere inflates until "
            "it protrudes. Larger values approach the inscribed sphere. Expect the reported "
            "RMS to rise as this goes up; that is the point."
        )
        layout.addRow("Protrusion penalty:", self._protrusion_spin)

        self._assign_scale_spin = QDoubleSpinBox()
        self._assign_scale_spin.setDecimals(2)
        self._assign_scale_spin.setRange(1.0, 20.0)
        self._assign_scale_spin.setSingleStep(0.25)
        self._assign_scale_spin.setValue(1.75)
        self._assign_scale_spin.setToolTip(
            "A vertex is only fitted to a sphere when it lies within this multiple of that "
            "sphere's radius. Bounds the cells of spheres at the end of a chain, whose "
            "Voronoi region is otherwise unbounded outwards."
        )
        layout.addRow("Assign radius scale:", self._assign_scale_spin)

        self._min_radius_spin = QDoubleSpinBox()
        self._min_radius_spin.setDecimals(1)
        self._min_radius_spin.setRange(0.1, 100.0)
        self._min_radius_spin.setSingleStep(1.0)
        self._min_radius_spin.setValue(1.0)
        self._min_radius_spin.setSuffix(" mm")
        self._min_radius_spin.setToolTip("Lower bound on every fitted radius.")
        layout.addRow("Min radius:", self._min_radius_spin)

        self._outer_spin = QSpinBox()
        self._outer_spin.setRange(1, 200)
        self._outer_spin.setValue(60)
        self._outer_spin.setToolTip(
            "Maximum reassign-and-fit rounds. The run also stops on its own once the "
            "objective stops decreasing."
        )
        layout.addRow("Max iterations:", self._outer_spin)

        self._locks_check = QCheckBox("Keep locked spheres fixed")
        self._locks_check.setChecked(True)
        self._locks_check.setToolTip(
            "Locked spheres are held at their current centre and radius. They still take "
            "part in the assignment, so they keep covering their region of the surface."
        )
        layout.addRow(self._locks_check)

        self._buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self._buttons.accepted.connect(self.accept)
        self._buttons.rejected.connect(self.reject)
        layout.addRow(self._buttons)

    def get_options(self) -> dict:
        return {
            "max_offset": self._offset_spin.value() / 1000.0,
            "band_max": self._band_spin.value() / 1000.0,
            "min_radius": self._min_radius_spin.value() / 1000.0,
            "max_outer": int(self._outer_spin.value()),
            "protrusion_weight": self._protrusion_spin.value(),
            "assign_radius_scale": self._assign_scale_spin.value(),
            "respect_locks": self._locks_check.isChecked(),
        }


class GenderSelector(QGroupBox):
    """Two exclusive buttons selecting which gendered SMPL body model is displayed."""

    genderChanged = pyqtSignal(str)  # emits MALE or FEMALE when the selection changes

    def __init__(self, initial_gender: str = MALE, parent=None):
        super().__init__("Body Model", parent)

        self.gender = initial_gender
        self.gender_buttons = {}

        self._setup_ui()

    def _setup_ui(self):
        """Setup the UI components"""
        layout = QHBoxLayout()
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)

        self.button_group = QButtonGroup(self)
        self.button_group.setExclusive(True)

        for gender in GENDERS:
            button = QPushButton(GENDER_TO_DISPLAY_NAME[gender])
            button.setCheckable(True)
            button.setChecked(gender == self.gender)
            button.setToolTip(
                f"Use the {GENDER_TO_DISPLAY_NAME[gender].lower()} SMPL body model "
                "(spheres and current beta/theta values are kept)."
            )
            button.setStyleSheet("""
                QPushButton { background-color: #e0e0e0; color: #333333; border: none;
                    border-radius: 4px; padding: 6px; }
                QPushButton:hover { background-color: #d0d0d0; }
                QPushButton:checked { background-color: #3498db; color: white; font-weight: bold; }
            """)
            button.clicked.connect(lambda _checked, g=gender: self._on_gender_clicked(g))
            self.button_group.addButton(button)
            layout.addWidget(button)
            self.gender_buttons[gender] = button

        self.setLayout(layout)

    def _on_gender_clicked(self, gender: str):
        """Emit the change only when the clicked button is not the active one."""
        if gender == self.gender:
            return
        self.gender = gender
        self.genderChanged.emit(gender)

    def set_gender(self, gender: str):
        """Select *gender* without emitting genderChanged (e.g. to revert a failed switch)."""
        if gender not in self.gender_buttons:
            return
        self.gender = gender
        for candidate_gender, button in self.gender_buttons.items():
            button.setChecked(candidate_gender == gender)

    def get_gender(self) -> str:
        """Currently selected gender"""
        return self.gender


class CsvRowSlider(QWidget):
    """A label and a slider stepping through the rows of a CSV; position 0 means no row.

    The slider emits on every value change, not only on release, so dragging it applies each
    row it passes over.
    """

    rowSelected = pyqtSignal(int)  # 1-based row number, or 0 for none

    def __init__(self, row_noun: str, none_description: str, row_count: int, parent=None):
        super().__init__(parent)
        self.row_noun = row_noun
        self.none_description = none_description
        self.row_count = row_count
        # True once the values were changed by hand after the shown row was applied.
        self.edited = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.label = QLabel()
        layout.addWidget(self.label)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setMinimum(0)
        self.slider.setMaximum(row_count)
        self.slider.setSingleStep(1)
        self.slider.setPageStep(1)
        self.slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.slider.setTickInterval(1)
        self.slider.setEnabled(row_count > 0)
        self.slider.valueChanged.connect(self._on_value_changed)
        layout.addWidget(self.slider)
        self._update_label()

    def select_random_row(self):
        """Move to a random row other than the one shown and emit rowSelected for it."""
        current_row = self.slider.value()
        candidate_rows = [row for row in range(1, self.row_count + 1) if row != current_row]
        chosen_row = random.choice(candidate_rows or [current_row])
        # Setting the value the slider already holds emits nothing, so emit by hand.
        self.slider.blockSignals(True)
        self.slider.setValue(chosen_row)
        self.slider.blockSignals(False)
        self._on_value_changed(chosen_row)

    def clear(self):
        """Move to position 0 without emitting, for a Reset that applied the zeros itself."""
        self.slider.blockSignals(True)
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self.edited = False
        self._update_label()

    def mark_edited(self):
        """Record that the values were changed by hand since the shown row was applied."""
        self.edited = True
        self._update_label()

    def _on_value_changed(self, row):
        """Show the new row and emit it."""
        self.edited = False
        self._update_label()
        self.rowSelected.emit(row)

    def _update_label(self):
        """Show the row number out of the count, or none, and whether it was edited since."""
        row = self.slider.value()
        if self.row_count == 0:
            text = f"{self.row_noun}: no CSV rows found"
        elif row == 0:
            text = f"{self.row_noun}: none ({'edited' if self.edited else self.none_description})"
        else:
            text = f"{self.row_noun} {row} / {self.row_count}" + (" (edited)" if self.edited else "")
        self.label.setText(text)


class BetaSliderGroup(QGroupBox):
    """Group box containing 10 beta sliders, a CSV shape picker and a reset button"""

    valuesChanged = pyqtSignal(tc.Tensor)  # Signal emitted when any slider changes

    def __init__(self, parent=None):
        super().__init__("▶ Beta Controls", parent)

        self.beta = default_beta_tensor().clone()
        self.sliders_list = []
        self.slider_labels = []
        self.random_shape_rows = _load_random_shape_rows()

        self.setCheckable(True)
        self.setChecked(False)
        self.toggled.connect(self._toggle_and_update_arrow)

        self._setup_ui()
        # A non-zero DEFAULT_BETA is neither "all betas 0" nor a CSV row.
        if bool((self.beta != 0).any()):
            self.random_shape_slider.mark_edited()

        # Hide all widgets initially since we start collapsed
        self._toggle_visibility(False)
    
    def _setup_ui(self):
        """Setup the UI components"""
        layout = QVBoxLayout()
        
        # Create 10 horizontal sliders
        for i in range(10):
            dec = float(self.beta[i].item())
            iv = _slider_int_for_beta(dec)
            # Create label for each slider
            label = QLabel(f"Beta {i+1}: {_format_beta_label(dec)}")
            self.slider_labels.append(label)

            # Create slider (scaled by 10 to allow 0.1 steps)
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setMinimum(BETA_SLIDER_INT_MIN)
            slider.setMaximum(BETA_SLIDER_INT_MAX)
            slider.setSingleStep(1)
            slider.setPageStep(10)
            slider.valueChanged.connect(lambda value, idx=i: self._on_slider_changed(idx, value))
            self.sliders_list.append(slider)
            slider.blockSignals(True)
            slider.setValue(iv)
            slider.blockSignals(False)

            # Add label and slider to layout
            layout.addWidget(label)
            layout.addWidget(slider)

        load_row = QHBoxLayout()
        self.beta_line_edit = QLineEdit()
        self.beta_line_edit.setPlaceholderText(
            "10 betas, comma-separated (e.g. 0, 0.5, -1.2, …)"
        )
        load_row.addWidget(self.beta_line_edit, stretch=1)
        load_betas_button = QPushButton("Load betas")
        load_betas_button.clicked.connect(self.load_betas_from_text)
        load_row.addWidget(load_betas_button)
        layout.addLayout(load_row)

        # Create horizontal layout for buttons
        button_layout = QHBoxLayout()

        self.random_shape_button = QPushButton("Random shape (CSV)")
        self.random_shape_button.clicked.connect(self.apply_random_shape_from_csv)
        button_layout.addWidget(self.random_shape_button)

        reset_button = QPushButton("Reset")
        reset_button.clicked.connect(self.reset)
        button_layout.addWidget(reset_button)

        layout.addLayout(button_layout)

        self.random_shape_slider = CsvRowSlider("Shape", "all betas 0", len(self.random_shape_rows))
        self.random_shape_slider.rowSelected.connect(self._apply_random_shape_row)
        layout.addWidget(self.random_shape_slider)

        self.setLayout(layout)

    def _on_slider_changed(self, idx, value):
        """Handle slider value changes"""
        decimal_value = value / 10.0
        self.slider_labels[idx].setText(
            f"Beta {idx+1}: {_format_beta_label(decimal_value)}"
        )
        self.beta[idx] = decimal_value
        self.random_shape_slider.mark_edited()
        self.valuesChanged.emit(self.beta)

    def apply_random_shape_from_csv(self):
        """Apply a random shape row of ``data/random_shapes.csv`` other than the one shown."""
        if not self.random_shape_rows:
            if not _RANDOM_SHAPE_CSV.is_file():
                QMessageBox.warning(self, "Random shape", f"Shape file not found:\n{_RANDOM_SHAPE_CSV}")
            else:
                QMessageBox.warning(self, "Random shape", "No valid rows of 10 betas in CSV.")
            return
        self.random_shape_slider.select_random_row()

    def _apply_random_shape_row(self, row):
        """Apply CSV shape ``row`` (1-based), or all betas 0 for row 0."""
        if row == 0:
            self._set_beta_values([0.0] * 10)
        else:
            self._set_beta_values(self.random_shape_rows[row - 1].tolist())
        self.valuesChanged.emit(self.beta)

    def _set_beta_values(self, beta_values):
        """Write beta_values into self.beta and move the sliders and labels to match, without emitting."""
        for beta_index, beta_value in enumerate(beta_values):
            beta_value = float(beta_value)
            self.beta[beta_index] = beta_value
            self.sliders_list[beta_index].blockSignals(True)
            self.sliders_list[beta_index].setValue(_slider_int_for_beta(beta_value))
            self.sliders_list[beta_index].blockSignals(False)
            self.slider_labels[beta_index].setText(f"Beta {beta_index+1}: {_format_beta_label(beta_value)}")

    def load_betas_from_text(self):
        """Parse 10 comma-separated floats from the line edit and apply as betas."""
        text = self.beta_line_edit.text().strip()
        if not text:
            QMessageBox.warning(self, "Beta", "Enter 10 comma-separated numbers.")
            return
        parts = [p.strip() for p in text.split(",") if p.strip() != ""]
        if len(parts) != 10:
            QMessageBox.warning(
                self,
                "Beta",
                f"Expected exactly 10 values, got {len(parts)}.",
            )
            return
        try:
            raw = [float(p) for p in parts]
        except ValueError:
            QMessageBox.warning(
                self, "Beta", "Could not parse one or more values as numbers."
            )
            return
        self._set_beta_values(raw)
        self.beta_line_edit.clear()
        self.random_shape_slider.mark_edited()
        self.valuesChanged.emit(self.beta)

    def reset(self):
        """Reset all slider values to 0"""
        for idx, slider in enumerate(self.sliders_list):
            slider.blockSignals(True)
            slider.setValue(0)
            slider.blockSignals(False)
            self.beta[idx] = 0.0
            self.slider_labels[idx].setText(f"Beta {idx+1}: 0.0")
        self.random_shape_slider.clear()
        self.valuesChanged.emit(self.beta)
    
    def _toggle_and_update_arrow(self, checked):
        """Toggle visibility and update arrow direction"""
        if checked:
            self.setTitle("▼ Beta Controls")
        else:
            self.setTitle("▶ Beta Controls")
        self._toggle_visibility(checked)
    
    def _toggle_visibility(self, checked):
        """Toggle visibility of group contents"""
        for i in range(self.layout().count()):
            item = self.layout().itemAt(i)
            if item.widget():
                item.widget().setVisible(checked)
            elif item.layout():
                for j in range(item.layout().count()):
                    widget = item.layout().itemAt(j).widget()
                    if widget:
                        widget.setVisible(checked)
    
    def get_beta(self):
        """Get current beta values"""
        return self.beta

class ThetaSliderGroup(QGroupBox):
    """Group box containing a joint selector dropdown and slider with reset button"""
    
    valuesChanged = pyqtSignal(tc.Tensor)  # Signal emitted when slider changes
    lbsBindingToggled = pyqtSignal(bool)  # LBS binding checkbox: True = LBS, False = rigid

    def __init__(self, parent=None):
        super().__init__("▶ Theta Controls", parent)

        self.theta = default_theta_tensor()
        self.current_joint_idx = 0
        self.current_dimension = 0  # 0=X, 1=Y, 2=Z
        self.random_pose_rows = _load_random_pose_rows()

        self.setCheckable(True)
        self.setChecked(False)
        self.toggled.connect(self._toggle_and_update_arrow)

        self._setup_ui()
        # The star pose is neither the rest pose of position 0 nor a CSV row.
        if bool((self.theta != 0).any()):
            self.random_pose_slider.mark_edited()

        # Hide all widgets initially since we start collapsed
        self._toggle_visibility(False)
    
    def _setup_ui(self):
        """Setup the UI components"""
        layout = QVBoxLayout()
        
        # Create horizontal layout for joint selector
        joint_layout = QHBoxLayout()
        
        # Create joint selector dropdown
        joint_label = QLabel("Joint:")
        self.joint_selector = QComboBox()
        # Add 24 joints with their names
        for i in range(24):
            joint_name = JOINT_INDEX_TO_LABEL.get(i, f"Joint {i}")
            self.joint_selector.addItem(f"{i}: {joint_name}")
        self.joint_selector.currentIndexChanged.connect(self._on_selection_changed)
        
        joint_layout.addWidget(joint_label)
        joint_layout.addWidget(self.joint_selector)
        layout.addLayout(joint_layout)
        
        # Create horizontal layout for dimension selector
        dim_layout = QHBoxLayout()
        
        # Create dimension selector dropdown
        dim_label = QLabel("Axis:")
        self.dimension_selector = QComboBox()
        self.dimension_selector.addItem("X")
        self.dimension_selector.addItem("Y")
        self.dimension_selector.addItem("Z")
        self.dimension_selector.currentIndexChanged.connect(self._on_selection_changed)
        
        dim_layout.addWidget(dim_label)
        dim_layout.addWidget(self.dimension_selector)
        layout.addLayout(dim_layout)
        
        # Create slider with label
        self.slider_label = QLabel("Theta 0: 0.0")
        layout.addWidget(self.slider_label)
        
        # Create slider (scaled by 10 to allow 0.1 steps)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setMinimum(-31)  # -π ≈ -3.14
        self.slider.setMaximum(31)   # π ≈ 3.14
        self.slider.setValue(0)
        self.slider.setSingleStep(1)
        self.slider.setPageStep(10)
        self.slider.valueChanged.connect(self._on_slider_changed)
        layout.addWidget(self.slider)
        
        # Create reset button
        reset_button = QPushButton("Reset")
        reset_button.clicked.connect(self.reset)
        layout.addWidget(reset_button)

        self.random_pose_button = QPushButton("Random pose (CSV)")
        self.random_pose_button.clicked.connect(self.apply_random_pose_from_csv)
        layout.addWidget(self.random_pose_button)

        self.random_pose_slider = CsvRowSlider("Pose", "rest pose", len(self.random_pose_rows))
        self.random_pose_slider.rowSelected.connect(self._apply_random_pose_row)
        layout.addWidget(self.random_pose_slider)

        self.lbs_binding_checkbox = QCheckBox("LBS binding (blend joints)")
        self.lbs_binding_checkbox.setChecked(True)
        self.lbs_binding_checkbox.setToolTip(
            "Each sphere follows a weighted blend of up to 4 joints, averaged from the SMPL skin "
            "weights at its 20 nearest body vertices: the body's own deformation model.\n"
            "Off = rigid single-joint binding (parent joint only)."
        )
        self.lbs_binding_checkbox.toggled.connect(self.lbsBindingToggled.emit)
        layout.addWidget(self.lbs_binding_checkbox)

        self.setLayout(layout)
    
    def _get_current_theta_idx(self):
        """Calculate the current theta index based on joint and dimension"""
        return self.current_joint_idx * 3 + self.current_dimension
    
    def _on_selection_changed(self):
        """Handle joint or dimension selector changes"""
        self.current_joint_idx = self.joint_selector.currentIndex()
        self.current_dimension = self.dimension_selector.currentIndex()
        
        # Update slider to show current theta value for this joint and dimension
        theta_idx = self._get_current_theta_idx()
        current_value = int(self.theta[theta_idx].item() * 10)
        self.slider.blockSignals(True)
        self.slider.setValue(current_value)
        self.slider.blockSignals(False)
        decimal_value = current_value / 10.0
        
        joint_name = JOINT_INDEX_TO_LABEL.get(self.current_joint_idx, f"Joint {self.current_joint_idx}")
        axis_name = ['X', 'Y', 'Z'][self.current_dimension]
        self.slider_label.setText(f"{joint_name} {axis_name} (θ{theta_idx}): {decimal_value:.1f}")
    
    def _on_slider_changed(self, value):
        """Handle slider value changes"""
        decimal_value = value / 10.0
        theta_idx = self._get_current_theta_idx()
        
        joint_name = JOINT_INDEX_TO_LABEL.get(self.current_joint_idx, f"Joint {self.current_joint_idx}")
        axis_name = ['X', 'Y', 'Z'][self.current_dimension]
        self.slider_label.setText(f"{joint_name} {axis_name} (θ{theta_idx}): {decimal_value:.1f}")
        
        self.theta[theta_idx] = decimal_value
        self.random_pose_slider.mark_edited()
        self.valuesChanged.emit(self.theta)

    def reset(self):
        """Reset all theta values to 0"""
        self.theta = tc.zeros(72, dtype=tc.float64)
        self.slider.blockSignals(True)
        self.slider.setValue(0)
        self.slider.blockSignals(False)

        theta_idx = self._get_current_theta_idx()
        joint_name = JOINT_INDEX_TO_LABEL.get(self.current_joint_idx, f"Joint {self.current_joint_idx}")
        axis_name = ['X', 'Y', 'Z'][self.current_dimension]
        self.slider_label.setText(f"{joint_name} {axis_name} (θ{theta_idx}): 0.0")

        self.random_pose_slider.clear()
        self.valuesChanged.emit(self.theta)

    def apply_random_pose_from_csv(self):
        """Apply a random pose row of ``data/random_pose.csv`` other than the one shown."""
        if not self.random_pose_rows:
            if not _RANDOM_POSE_CSV.is_file():
                QMessageBox.warning(self, "Random pose", f"Pose file not found:\n{_RANDOM_POSE_CSV}")
            else:
                QMessageBox.warning(self, "Random pose", "No valid pose rows in CSV.")
            return
        self.random_pose_slider.select_random_row()

    def _apply_random_pose_row(self, row):
        """Apply CSV pose ``row`` (1-based), or the rest pose for row 0."""
        if row == 0:
            self.theta = tc.zeros(72, dtype=tc.float64)
        else:
            # A copy, because the joint slider edits self.theta in place and must not alter the stored row.
            self.theta = self.random_pose_rows[row - 1].clone()
        self._on_selection_changed()
        self.valuesChanged.emit(self.theta)
    
    def _toggle_and_update_arrow(self, checked):
        """Toggle visibility and update arrow direction"""
        if checked:
            self.setTitle("▼ Theta Controls")
        else:
            self.setTitle("▶ Theta Controls")
        self._toggle_visibility(checked)
    
    def _toggle_visibility(self, checked):
        """Toggle visibility of group contents"""
        for i in range(self.layout().count()):
            item = self.layout().itemAt(i)
            if item.widget():
                item.widget().setVisible(checked)
            elif item.layout():
                for j in range(item.layout().count()):
                    widget = item.layout().itemAt(j).widget()
                    if widget:
                        widget.setVisible(checked)
    
    def get_theta(self):
        """Get current theta values"""
        return self.theta

class InfoPanel(QGroupBox):
    """Group box containing information about the current state"""
    
    def __init__(self, parent):
        super().__init__("Info Panel", parent)
        self.grow_click_callback = None  # set by MainWindow to pass mesh when Grow is clicked
        self.toggle_clip_planes_panel_callback = None  # set by MainWindow to show/hide clip planes panel
        self._setup_ui()

    def sizeHint(self):
        """The narrowest width the contents allow (404 px), at the height they need there.

        The centre spinboxes alone ask for 476 px. The panel used to stay narrower only
        because its layout kept a stale hint; showing or hiding the weight rows refreshes it
        and widened the overlay by 130 px, past the right edge until the next window resize.
        """
        width = self.minimumSizeHint().width()
        layout = self.layout()
        if layout is not None and layout.hasHeightForWidth():
            return QSize(width, layout.totalHeightForWidth(width))
        return QSize(width, super().sizeHint().height())
    
    def _setup_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(10)

        # Top section: Selected Spheremesh ID and buttons
        top_section = QHBoxLayout()
        top_section.setSpacing(8)
        
        # Left side: Selected info
        info_layout = QVBoxLayout()
        info_layout.setSpacing(2)
        self.spheremesh_id_label = QLabel("Spheremesh: None")
        self.spheremesh_id_label.setStyleSheet("font-weight: bold; font-size: 11pt;")
        self.selected_sphere_label = QLabel("Selected: None")
        self.selected_sphere_label.setStyleSheet("font-size: 10pt;")
        info_layout.addWidget(self.spheremesh_id_label)
        info_layout.addWidget(self.selected_sphere_label)
        self.connections_header_label = QLabel("Connections:")
        self.connections_header_label.setStyleSheet("font-size: 9pt; color: #555555;")
        info_layout.addWidget(self.connections_header_label)
        self.connections_text = QPlainTextEdit()
        self.connections_text.setReadOnly(True)
        self.connections_text.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.connections_text.setFixedHeight(88)
        self.connections_text.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.connections_text.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.connections_text.setPlaceholderText("(none)")
        self.connections_text.setStyleSheet(
            "font-size: 10pt; color: #333333; background-color: rgba(255,255,255,160);"
        )
        info_layout.addWidget(self.connections_text)
        
        top_section.addLayout(info_layout, stretch=1)
        
        # Right side: Buttons
        button_layout = QVBoxLayout()
        button_layout.setSpacing(4)
        self.delete_button = QPushButton("Delete")
        self.delete_button.setFixedSize(70, 28)
        self.delete_button.setStyleSheet("""
            QPushButton {
                background-color: #ff6b6b;
                color: white;
                border: none;
                border-radius: 4px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #ff5252;
            }
            QPushButton:disabled {
                background-color: #cccccc;
                color: #888888;
            }
        """)
        self.delete_button.clicked.connect(self._on_delete_clicked)
        
        button_layout.addWidget(self.delete_button)

        
        # Initially disable buttons
        self.delete_button.setEnabled(False)
        
        top_section.addLayout(button_layout)
        main_layout.addLayout(top_section)
        
        # Separator line
        separator = QLabel()
        separator.setStyleSheet("background-color: rgba(100, 100, 100, 180); min-height: 1px; max-height: 1px;")
        main_layout.addWidget(separator)
        
        # Sphere 1 Info Box
        sphere1_box = QGroupBox("Selected sphere")
        sphere1_box.setStyleSheet("""
            QGroupBox {
            background-color: rgba(230, 245, 255, 200);
            border: 1px solid rgba(100, 150, 200, 150);
            border-radius: 6px;
            margin-top: 8px;
            padding-top: 8px;
            font-weight: bold;
            color: #000000;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            left: 8px;
            padding: 0 4px;
            color: #000000;
        }
        QLabel {
            color: #333333;
        }
        """)
        sphere1_layout = QVBoxLayout()
        sphere1_layout.setSpacing(4)
        sphere1_layout.setContentsMargins(8, 8, 8, 8)
        
        center1_row = QHBoxLayout()
        center1_row.addWidget(QLabel("Center:"))
        self.sphere1_center_x = QDoubleSpinBox()
        self.sphere1_center_y = QDoubleSpinBox()
        self.sphere1_center_z = QDoubleSpinBox()

        self.sphere1_center_x.setRange(-100.0, 100.0)
        self.sphere1_center_x.setDecimals(3)
        self.sphere1_center_x.setSingleStep(0.001)
        self.sphere1_center_x.setStyleSheet("font-size: 9pt; min-width: 78px; border: 2px solid #c00; border-radius: 4px;")

        self.sphere1_center_y.setRange(-100.0, 100.0)
        self.sphere1_center_y.setDecimals(3)
        self.sphere1_center_y.setSingleStep(0.001)
        self.sphere1_center_y.setStyleSheet("font-size: 9pt; min-width: 78px; border: 2px solid #0a0; border-radius: 4px;")
        
        self.sphere1_center_z.setRange(-100.0, 100.0)
        self.sphere1_center_z.setDecimals(3)
        self.sphere1_center_z.setSingleStep(0.001)
        self.sphere1_center_z.setStyleSheet("font-size: 9pt; min-width: 78px; border: 2px solid #00a; border-radius: 4px;")

        center1_row.addWidget(self.sphere1_center_x)
        center1_row.addWidget(self.sphere1_center_y)
        center1_row.addWidget(self.sphere1_center_z)

        sphere1_layout.addLayout(center1_row)

        center2_row = QHBoxLayout()
        center2_row.addWidget(QLabel("Radius:"))
        self.sphere1_radius = QDoubleSpinBox()
        self.sphere1_radius.setRange(0.001, 100.0)
        self.sphere1_radius.setDecimals(4)
        self.sphere1_radius.setSingleStep(0.001)
        self.sphere1_radius.setStyleSheet("font-size: 9pt; min-width: 78px; border: 2px solid #666; border-radius: 4px;")
        center2_row.addWidget(self.sphere1_radius)

        self.sphere1_grow_button = QPushButton("Grow")
        self.sphere1_grow_button.setFixedSize(70, 28)
        self.sphere1_grow_button.setStyleSheet("""
            QPushButton { background-color: #7bc96f; color: white; border: none; border-radius: 4px; font-weight: bold; }
            QPushButton:hover { background-color: #6ab85f; }
            QPushButton:disabled { background-color: #cccccc; color: #888888; }
        """)
        self.sphere1_grow_button.clicked.connect(lambda: self._on_grow_clicked(0))

        center2_row.addWidget(self.sphere1_grow_button)

        self.sphere1_to_joint_btn = QPushButton("To joint")
        self.sphere1_to_joint_btn.setFixedSize(70, 28)
        self.sphere1_to_joint_btn.setStyleSheet("""
            QPushButton { background-color: #9b59b6; color: white; border: none; border-radius: 4px; font-weight: bold; }
            QPushButton:hover { background-color: #8e44ad; }
            QPushButton:disabled { background-color: #cccccc; color: #888888; }
        """)
        self.sphere1_to_joint_btn.setToolTip("Move this sphere to the closest SMPL joint")
        self.sphere1_to_joint_btn.clicked.connect(lambda: self._on_move_to_joint_clicked(0))
        center2_row.addWidget(self.sphere1_to_joint_btn)

        self.sphere1_to_bone_btn = QPushButton("To bone")
        self.sphere1_to_bone_btn.setFixedSize(70, 28)
        self.sphere1_to_bone_btn.setStyleSheet("""
            QPushButton { background-color: #3498db; color: white; border: none; border-radius: 4px; font-weight: bold; }
            QPushButton:hover { background-color: #2980b9; }
            QPushButton:disabled { background-color: #cccccc; color: #888888; }
        """)
        self.sphere1_to_bone_btn.setToolTip("Move this sphere to the closest point on a SMPL bone (segment between two joints)")
        self.sphere1_to_bone_btn.clicked.connect(lambda: self._on_move_to_bone_clicked(0))
        center2_row.addWidget(self.sphere1_to_bone_btn)

        sphere1_layout.addLayout(center2_row)

        self.sphere1_lock_btn = QPushButton("Lock")
        self.sphere1_lock_btn.setFixedSize(70, 28)
        self.sphere1_lock_btn.setStyleSheet("""
            QPushButton {
                background-color: #4ecdc4;
                color: white;
                border: none;
                border-radius: 4px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #45b7b0;
            }
            QPushButton:disabled {
                background-color: #cccccc;
                color: #888888;
            }
        """)
        self.sphere1_lock_btn.clicked.connect(lambda: self._on_sphere_lock_clicked(0))
        sphere1_layout.addWidget(self.sphere1_lock_btn)
        self.sphere1_lock_btn.setEnabled(False)

        self._setup_lbs_weight_editor(sphere1_layout)

        


        
        sphere1_box.setLayout(sphere1_layout)
        self.sphere1_box = sphere1_box
        main_layout.addWidget(sphere1_box)
        
        # Sphere 2 Info Box
        sphere2_box = QGroupBox("Sphere 2")
        sphere2_box.setStyleSheet("""
            QGroupBox {
                background-color: rgba(230, 245, 255, 200);
                border: 1px solid rgba(100, 150, 200, 150);
                border-radius: 6px;
                margin-top: 8px;
                padding-top: 8px;
                font-weight: bold;
                color: #000000;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 8px;
                padding: 0 4px;
                color: #000000;
            }
            QLabel {
                color: #333333;
            }
        """)
        sphere2_layout = QVBoxLayout()
        sphere2_layout.setSpacing(4)
        sphere2_layout.setContentsMargins(8, 8, 8, 8)
        
        center2_row = QHBoxLayout()
        center2_row.addWidget(QLabel("Center:"))
        self.sphere2_center_x = QDoubleSpinBox()
        self.sphere2_center_y = QDoubleSpinBox()
        self.sphere2_center_z = QDoubleSpinBox()
        self.sphere2_center_x.setRange(-100.0, 100.0)
        self.sphere2_center_x.setDecimals(3)
        self.sphere2_center_x.setSingleStep(0.001)
        self.sphere2_center_x.setStyleSheet("font-size: 9pt; min-width: 60px; border: 2px solid #c00; border-radius: 4px;")
        self.sphere2_center_y.setRange(-100.0, 100.0)
        self.sphere2_center_y.setDecimals(3)
        self.sphere2_center_y.setSingleStep(0.001)
        self.sphere2_center_y.setStyleSheet("font-size: 9pt; min-width: 60px; border: 2px solid #0a0; border-radius: 4px;")
        self.sphere2_center_z.setRange(-100.0, 100.0)
        self.sphere2_center_z.setDecimals(3)
        self.sphere2_center_z.setSingleStep(0.001)
        self.sphere2_center_z.setStyleSheet("font-size: 9pt; min-width: 60px; border: 2px solid #00a; border-radius: 4px;")
        center2_row.addWidget(self.sphere2_center_x)
        center2_row.addWidget(self.sphere2_center_y)
        center2_row.addWidget(self.sphere2_center_z)
        sphere2_layout.addLayout(center2_row)


        

        center2_row = QHBoxLayout()
        center2_row.addWidget(QLabel("Radius:"))
        self.sphere2_radius = QDoubleSpinBox()
        self.sphere2_radius.setRange(0.001, 100.0)
        self.sphere2_radius.setDecimals(4)
        self.sphere2_radius.setSingleStep(0.01)
        self.sphere2_radius.setStyleSheet("font-size: 9pt; min-width: 60px; border: 2px solid #666; border-radius: 4px;")
        center2_row.addWidget(self.sphere2_radius)
        self.sphere2_grow_button = QPushButton("Grow")
        self.sphere2_grow_button.setFixedSize(70, 28)
        self.sphere2_grow_button.setStyleSheet("""
            QPushButton { background-color: #7bc96f; color: white; border: none; border-radius: 4px; font-weight: bold; }
            QPushButton:hover { background-color: #6ab85f; }
            QPushButton:disabled { background-color: #cccccc; color: #888888; }
        """)
        self.sphere2_grow_button.clicked.connect(lambda: self._on_grow_clicked(1))
        
        center2_row.addWidget(self.sphere2_grow_button)

        self.sphere2_to_joint_btn = QPushButton("To joint")
        self.sphere2_to_joint_btn.setFixedSize(70, 28)
        self.sphere2_to_joint_btn.setStyleSheet("""
            QPushButton { background-color: #9b59b6; color: white; border: none; border-radius: 4px; font-weight: bold; }
            QPushButton:hover { background-color: #8e44ad; }
            QPushButton:disabled { background-color: #cccccc; color: #888888; }
        """)
        self.sphere2_to_joint_btn.setToolTip("Move this sphere to the closest SMPL joint")
        self.sphere2_to_joint_btn.clicked.connect(lambda: self._on_move_to_joint_clicked(1))
        center2_row.addWidget(self.sphere2_to_joint_btn)

        self.sphere2_to_bone_btn = QPushButton("To bone")
        self.sphere2_to_bone_btn.setFixedSize(70, 28)
        self.sphere2_to_bone_btn.setStyleSheet("""
            QPushButton { background-color: #3498db; color: white; border: none; border-radius: 4px; font-weight: bold; }
            QPushButton:hover { background-color: #2980b9; }
            QPushButton:disabled { background-color: #cccccc; color: #888888; }
        """)
        self.sphere2_to_bone_btn.setToolTip("Move this sphere to the closest point on a SMPL bone (segment between two joints)")
        self.sphere2_to_bone_btn.clicked.connect(lambda: self._on_move_to_bone_clicked(1))
        center2_row.addWidget(self.sphere2_to_bone_btn)

        sphere2_layout.addLayout(center2_row)

        self.sphere2_lock_btn = QPushButton("Lock")
        self.sphere2_lock_btn.setFixedSize(70, 28)
        self.sphere2_lock_btn.setStyleSheet("""
            QPushButton {
                background-color: #4ecdc4;
                color: white;
                border: none;
                border-radius: 4px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #45b7b0;
            }
            QPushButton:disabled {
                background-color: #cccccc;
                color: #888888;
            }
        """)
        self.sphere2_lock_btn.clicked.connect(lambda: self._on_sphere_lock_clicked(1))
        sphere2_layout.addWidget(self.sphere2_lock_btn)
        self.sphere2_lock_btn.setEnabled(False)




        sphere2_box.setLayout(sphere2_layout)
        self.sphere2_box = sphere2_box
        main_layout.addWidget(sphere2_box)
        
        # Sphere 3 Info Box
        self.sphere3_box = QGroupBox("Sphere 3")
        self.sphere3_box.setStyleSheet("""
            QGroupBox {
                background-color: rgba(230, 245, 255, 200);
                border: 1px solid rgba(100, 150, 200, 150);
                border-radius: 6px;
                margin-top: 8px;
                padding-top: 8px;
                font-weight: bold;
                color: #000000;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 8px;
                padding: 0 4px;
                color: #000000;
            }
            QLabel {
                color: #333333;
            }
        """)
        sphere3_layout = QVBoxLayout()
        sphere3_layout.setSpacing(4)
        sphere3_layout.setContentsMargins(8, 8, 8, 8)
        
        center3_row = QHBoxLayout()
        center3_row.addWidget(QLabel("Center:"))
        self.sphere3_center_x = QDoubleSpinBox()
        self.sphere3_center_y = QDoubleSpinBox()
        self.sphere3_center_z = QDoubleSpinBox()
        self.sphere3_center_x.setRange(-100.0, 100.0)
        self.sphere3_center_x.setDecimals(3)
        self.sphere3_center_x.setSingleStep(0.001)
        self.sphere3_center_x.setStyleSheet("font-size: 9pt; min-width: 60px; border: 2px solid #c00; border-radius: 4px;")
        self.sphere3_center_y.setRange(-100.0, 100.0)
        self.sphere3_center_y.setDecimals(3)
        self.sphere3_center_y.setSingleStep(0.001)
        self.sphere3_center_y.setStyleSheet("font-size: 9pt; min-width: 60px; border: 2px solid #0a0; border-radius: 4px;")
        self.sphere3_center_z.setRange(-100.0, 100.0)
        self.sphere3_center_z.setDecimals(3)
        self.sphere3_center_z.setSingleStep(0.001)
        self.sphere3_center_z.setStyleSheet("font-size: 9pt; min-width: 60px; border: 2px solid #00a; border-radius: 4px;")
        center3_row.addWidget(self.sphere3_center_x)
        center3_row.addWidget(self.sphere3_center_y)
        center3_row.addWidget(self.sphere3_center_z)
        sphere3_layout.addLayout(center3_row)


        center3_row = QHBoxLayout()
        center3_row.addWidget(QLabel("Radius:"))
        self.sphere3_radius = QDoubleSpinBox()
        self.sphere3_radius.setRange(0.001, 100.0)
        self.sphere3_radius.setDecimals(4)
        self.sphere3_radius.setSingleStep(0.01)
        self.sphere3_radius.setStyleSheet("font-size: 9pt; min-width: 60px; border: 2px solid #666; border-radius: 4px;")
        center3_row.addWidget(self.sphere3_radius)
        self.sphere3_grow_button = QPushButton("Grow")
        self.sphere3_grow_button.setFixedSize(70, 28)
        self.sphere3_grow_button.setStyleSheet("""
            QPushButton { background-color: #7bc96f; color: white; border: none; border-radius: 4px; font-weight: bold; }
            QPushButton:hover { background-color: #6ab85f; }
            QPushButton:disabled { background-color: #cccccc; color: #888888; }
        """)
        self.sphere3_grow_button.clicked.connect(lambda: self._on_grow_clicked(2))
        center3_row.addWidget(self.sphere3_grow_button)

        self.sphere3_to_joint_btn = QPushButton("To joint")
        self.sphere3_to_joint_btn.setFixedSize(70, 28)
        self.sphere3_to_joint_btn.setStyleSheet("""
            QPushButton { background-color: #9b59b6; color: white; border: none; border-radius: 4px; font-weight: bold; }
            QPushButton:hover { background-color: #8e44ad; }
            QPushButton:disabled { background-color: #cccccc; color: #888888; }
        """)
        self.sphere3_to_joint_btn.setToolTip("Move this sphere to the closest SMPL joint")
        self.sphere3_to_joint_btn.clicked.connect(lambda: self._on_move_to_joint_clicked(2))
        center3_row.addWidget(self.sphere3_to_joint_btn)

        self.sphere3_to_bone_btn = QPushButton("To bone")
        self.sphere3_to_bone_btn.setFixedSize(70, 28)
        self.sphere3_to_bone_btn.setStyleSheet("""
            QPushButton { background-color: #3498db; color: white; border: none; border-radius: 4px; font-weight: bold; }
            QPushButton:hover { background-color: #2980b9; }
            QPushButton:disabled { background-color: #cccccc; color: #888888; }
        """)
        self.sphere3_to_bone_btn.setToolTip("Move this sphere to the closest point on a SMPL bone (segment between two joints)")
        self.sphere3_to_bone_btn.clicked.connect(lambda: self._on_move_to_bone_clicked(2))
        center3_row.addWidget(self.sphere3_to_bone_btn)

        sphere3_layout.addLayout(center3_row)

        self.sphere3_lock_btn = QPushButton("Lock")
        self.sphere3_lock_btn.setFixedSize(70, 28)
        self.sphere3_lock_btn.setStyleSheet("""
            QPushButton {
                background-color: #4ecdc4;
                color: white;
                border: none;
                border-radius: 4px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #45b7b0;
            }
            QPushButton:disabled {
                background-color: #cccccc;
                color: #888888;
            }
        """)
        self.sphere3_lock_btn.clicked.connect(lambda: self._on_sphere_lock_clicked(2))
        sphere3_layout.addWidget(self.sphere3_lock_btn)
        self.sphere3_lock_btn.setEnabled(False)


        self.sphere3_box.setLayout(sphere3_layout)
        main_layout.addWidget(self.sphere3_box)
        
        self.sphere1_grow_button.setEnabled(False)
        self.sphere2_grow_button.setEnabled(False)
        self.sphere3_grow_button.setEnabled(False)
        self.sphere1_to_joint_btn.setEnabled(False)
        self.sphere2_to_joint_btn.setEnabled(False)
        self.sphere3_to_joint_btn.setEnabled(False)
        # Hide sphere 3 box by default (shown only for triples)
        self.sphere3_box.setVisible(False)
        
        self._block_center_signals = False
        self._block_radius_signals = False
        self.sphere1_center_x.valueChanged.connect(lambda: self._on_center_spinbox_changed(0))
        self.sphere1_center_y.valueChanged.connect(lambda: self._on_center_spinbox_changed(0))
        self.sphere1_center_z.valueChanged.connect(lambda: self._on_center_spinbox_changed(0))
        self.sphere2_center_x.valueChanged.connect(lambda: self._on_center_spinbox_changed(1))
        self.sphere2_center_y.valueChanged.connect(lambda: self._on_center_spinbox_changed(1))
        self.sphere2_center_z.valueChanged.connect(lambda: self._on_center_spinbox_changed(1))
        self.sphere3_center_x.valueChanged.connect(lambda: self._on_center_spinbox_changed(2))
        self.sphere3_center_y.valueChanged.connect(lambda: self._on_center_spinbox_changed(2))
        self.sphere3_center_z.valueChanged.connect(lambda: self._on_center_spinbox_changed(2))
        self.sphere1_radius.valueChanged.connect(lambda v: self._on_radius_spinbox_changed(0, v))
        self.sphere2_radius.valueChanged.connect(lambda v: self._on_radius_spinbox_changed(1, v))
        self.sphere3_radius.valueChanged.connect(lambda v: self._on_radius_spinbox_changed(2, v))
        
        main_layout.addStretch()
        self.setLayout(main_layout)
        self.adjustSize()
        
        self.spheremesh_id_label.setStyleSheet("font-weight: bold; font-size: 11pt; color: #000000;")
        self.selected_sphere_label.setStyleSheet("font-size: 10pt; color: #333333;")

    
    def _setup_lbs_weight_editor(self, sphere_layout):
        """Add the LBS joint weight rows (joint, weight) with Apply and Auto under the selected sphere."""
        self.lbs_weights_widget = QWidget()
        weights_layout = QVBoxLayout(self.lbs_weights_widget)
        weights_layout.setContentsMargins(0, 4, 0, 0)
        weights_layout.setSpacing(3)
        self.lbs_weights_status_label = QLabel()
        self.lbs_weights_status_label.setWordWrap(True)
        self.lbs_weights_status_label.setStyleSheet("font-size: 9pt; font-weight: normal;")
        weights_layout.addWidget(self.lbs_weights_status_label)

        # Two (joint, weight) pairs per row: LBS_MAX_JOINTS rows would make the overlay tall.
        rows_layout = QGridLayout()
        rows_layout.setHorizontalSpacing(4)
        rows_layout.setVerticalSpacing(3)
        self.lbs_weight_joint_combos = []
        self.lbs_weight_edits = []
        for row_index in range(LBS_MAX_JOINTS):
            joint_combo = QComboBox()
            joint_combo.addItem("-", -1)
            for joint_index in range(len(JOINT_INDEX_TO_LABEL)):
                joint_combo.addItem(f"{joint_index} {short_joint_label(joint_index)}", joint_index)
            joint_combo.setStyleSheet("font-size: 9pt; font-weight: normal;")
            # Fixed widths: two (joint, weight) pairs fit the overlay's 404 px; the combo's own
            # size hint (158 px) would widen it by 130 px.
            joint_combo.setFixedWidth(116)
            weight_edit = QLineEdit()
            weight_edit.setFixedWidth(46)
            weight_edit.setStyleSheet("font-size: 9pt; font-weight: normal;")
            weight_edit.setToolTip("Weight of this joint; Enter applies. The weights are normalised to sum 1.")
            weight_edit.returnPressed.connect(self._on_apply_lbs_weights_clicked)
            # "-" drops the row, so its weight goes with it.
            joint_combo.currentIndexChanged.connect(
                lambda _, combo=joint_combo, edit=weight_edit: edit.clear() if combo.currentData() == -1 else None
            )
            grid_row, grid_column = divmod(row_index, 2)
            rows_layout.addWidget(joint_combo, grid_row, 2 * grid_column)
            rows_layout.addWidget(weight_edit, grid_row, 2 * grid_column + 1)
            self.lbs_weight_joint_combos.append(joint_combo)
            self.lbs_weight_edits.append(weight_edit)
        weights_layout.addLayout(rows_layout)

        buttons_row = QHBoxLayout()
        self.lbs_weights_apply_button = QPushButton("Apply")
        self.lbs_weights_apply_button.setFixedSize(70, 28)
        self.lbs_weights_apply_button.setToolTip(
            "Use these joint weights for this sphere (and its twin with Mirror edits on). "
            "The sphere keeps its rest position; only how it follows a pose changes."
        )
        self.lbs_weights_apply_button.clicked.connect(self._on_apply_lbs_weights_clicked)
        self.lbs_weights_auto_button = QPushButton("Auto")
        self.lbs_weights_auto_button.setFixedSize(70, 28)
        self.lbs_weights_auto_button.setToolTip("Drop the hand-set weights: derive them from the skin again.")
        self.lbs_weights_auto_button.clicked.connect(self._on_auto_lbs_weights_clicked)
        for button, color, hover_color in (
            (self.lbs_weights_apply_button, "#e67e22", "#d35400"),
            (self.lbs_weights_auto_button, "#7f8c8d", "#6c7a7d"),
        ):
            button.setStyleSheet(f"""
                QPushButton {{ background-color: {color}; color: white; border: none; border-radius: 4px; font-weight: bold; }}
                QPushButton:hover {{ background-color: {hover_color}; }}
                QPushButton:disabled {{ background-color: #cccccc; color: #888888; }}
            """)
            buttons_row.addWidget(button)
        buttons_row.addStretch()
        weights_layout.addLayout(buttons_row)
        sphere_layout.addWidget(self.lbs_weights_widget)
        # (sphere index, weights, hand-set, LBS on, locked, twin) last written into the fields; a refresh that would
        # write the same leaves them alone, so a pose tick keeps what is being typed.
        self._shown_lbs_weights_key = None
        self.lbs_weights_widget.setVisible(False)

    def _show_lbs_weights(self, sphere_index, locked):
        """Fill the weight rows with sphere_index's LBS joint weights, strongest first."""
        self.lbs_weights_widget.setVisible(True)
        shown = self.sphere_manager.get_lbs_joint_weights_for_display(sphere_index)
        editable = shown is not None and not locked
        for widget in (*self.lbs_weight_joint_combos, *self.lbs_weight_edits,
                       self.lbs_weights_apply_button, self.lbs_weights_auto_button):
            widget.setEnabled(editable)
        if shown is None:
            self._shown_lbs_weights_key = None
            self.lbs_weights_status_label.setStyleSheet("font-size: 9pt; font-weight: normal; color: #555555;")
            self.lbs_weights_status_label.setText("Joint weights: none (sphere not bound to the skeleton)")
            for joint_combo, weight_edit in zip(self.lbs_weight_joint_combos, self.lbs_weight_edits):
                joint_combo.setCurrentIndex(0)
                weight_edit.clear()
            return
        joint_weights, is_manual = shown
        self.lbs_weights_auto_button.setEnabled(is_manual and not locked)
        twin_index = self.sphere_manager.lbs_weight_twin_index(sphere_index)
        key = (sphere_index, tuple(np.round(joint_weights, 6)), is_manual,
               self.sphere_manager.lbs_binding_enabled, locked, twin_index)
        if key == self._shown_lbs_weights_key:
            return
        self._shown_lbs_weights_key = key
        source = "set by hand" if is_manual else "auto, from the skin"
        if locked:
            source += "; locked, unlock to edit"
        elif twin_index is not None:
            source += f"; Apply also sets twin #{twin_index}, left/right swapped"
        if not self.sphere_manager.lbs_binding_enabled:
            source += "; LBS binding is off, so poses ignore them"
        self.lbs_weights_status_label.setStyleSheet("font-size: 9pt; font-weight: normal; color: #333333;")
        self.lbs_weights_status_label.setText(f"Joint weights ({source}):")
        strongest_joints = [int(joint) for joint in np.argsort(-joint_weights) if joint_weights[joint] > 0]
        for row_index, (joint_combo, weight_edit) in enumerate(zip(self.lbs_weight_joint_combos, self.lbs_weight_edits)):
            if row_index < len(strongest_joints):
                joint = strongest_joints[row_index]
                joint_combo.setCurrentIndex(joint_combo.findData(joint))
                weight_edit.setText(self.locale().toString(float(joint_weights[joint]), "f", 3))
            else:
                joint_combo.setCurrentIndex(0)
                weight_edit.clear()

    def _report_lbs_weights_error(self, message):
        """Show why typed weights were not applied, in the weights' status line."""
        self.lbs_weights_status_label.setStyleSheet("font-size: 9pt; font-weight: normal; color: #c00000;")
        self.lbs_weights_status_label.setText(f"Not applied: {message}")
        # The fields keep the user's input, and refreshes leave it, until the weights change.

    def _on_apply_lbs_weights_clicked(self):
        """Read the (joint, weight) rows and give them to the selected sphere as hand-set weights."""
        data = self.sphere_manager.get_selected_sphere_display_data() if getattr(self, "sphere_manager", None) else None
        if data is None or data.get("sphere_index") is None:
            return
        weight_by_joint = {}
        for row_number, (joint_combo, weight_edit) in enumerate(
            zip(self.lbs_weight_joint_combos, self.lbs_weight_edits), start=1
        ):
            joint = joint_combo.currentData()
            weight_text = weight_edit.text().strip()
            if joint is None or joint < 0:
                if weight_text:
                    self._report_lbs_weights_error(f"row {row_number} has a weight but no joint")
                    return
                continue
            if not weight_text:
                self._report_lbs_weights_error(
                    f"row {row_number}: type a weight for {short_joint_label(joint)} (0 drops it)"
                )
                return
            try:
                weight = float(weight_text.replace(",", "."))
            except ValueError:
                self._report_lbs_weights_error(f"'{weight_text}' is not a number")
                return
            weight_by_joint[joint] = weight_by_joint.get(joint, 0.0) + weight
        try:
            self.sphere_manager.set_manual_lbs_joint_weights(data["sphere_index"], weight_by_joint)
        except ValueError as error:
            self._report_lbs_weights_error(str(error))
            return
        self._after_lbs_weights_edit()

    def _on_auto_lbs_weights_clicked(self):
        """Give the selected sphere back to derived weights."""
        data = self.sphere_manager.get_selected_sphere_display_data() if getattr(self, "sphere_manager", None) else None
        if data is None or data.get("sphere_index") is None:
            return
        try:
            self.sphere_manager.set_manual_lbs_joint_weights(data["sphere_index"], None)
        except ValueError as error:
            self._report_lbs_weights_error(str(error))
            return
        self._after_lbs_weights_edit()

    def _after_lbs_weights_edit(self):
        """Show the stored weights, draw, and hand the keyboard back so Q/E step spheres again."""
        self._shown_lbs_weights_key = None
        self.update_selected_info()
        self.sphere_manager.plotter.render()
        if self.sphere_manager.refocus_callback is not None:
            self.sphere_manager.refocus_callback()

    def update_selected_info(self):
        """Update the selected sphere information"""
        if not hasattr(self, 'sphere_manager') or self.sphere_manager is None:
            return

        data = self.sphere_manager.get_selected_sphere_display_data()
        if data is not None and data.get("connection") is not None:
            # Joint weights are shown for a single sphere only, to keep the overlay short.
            self.lbs_weights_widget.setVisible(False)
            self._shown_lbs_weights_key = None
            self._show_connection_info(data)
            self.adjustSize()
            return

        # A sphere or nothing is selected: undo what _show_connection_info changes.
        self.sphere1_box.setTitle("Selected sphere")
        self.selected_sphere_label.setVisible(True)
        self.connections_header_label.setVisible(True)
        self.connections_text.setVisible(True)
        if data is not None:
            gidx = data["sphere_index"]
            self.spheremesh_id_label.setText(f"Sphere #{gidx}")
            twin = data.get("twin_index")
            inc = data.get("incident_connections") or []
            twin_text = f"Twin: {twin}" if twin is not None else "Twin: None"
            self.selected_sphere_label.setText(twin_text)
            if inc:
                self.connections_text.setPlainText("\n".join(str(p) for p in inc))
            else:
                self.connections_text.setPlainText("No connection (orphan)")

            centers = data["centers"]
            radii = data["radii"]
            self._block_center_signals = True
            self.sphere1_center_x.setValue(centers[0][0])
            self.sphere1_center_y.setValue(centers[0][1])
            self.sphere1_center_z.setValue(centers[0][2])
            self.sphere1_box.setVisible(True)
            self.sphere2_box.setVisible(False)
            self.sphere3_box.setVisible(False)
            self._block_center_signals = False
            self._block_radius_signals = True
            self.sphere1_radius.setValue(radii[0])
            self._block_radius_signals = False

            self.delete_button.setEnabled(True)
            self.sphere1_grow_button.setEnabled(True)
            self.sphere2_grow_button.setEnabled(False)
            self.sphere3_grow_button.setEnabled(False)
            self.sphere1_to_joint_btn.setEnabled(True)
            self.sphere2_to_joint_btn.setEnabled(False)
            self.sphere3_to_joint_btn.setEnabled(False)
            self.sphere1_radius.setEnabled(True)
            self.sphere2_radius.setEnabled(False)
            self.sphere3_radius.setEnabled(False)
            locked_per_sphere = data.get("locked_per_sphere", [False, False, False])
            self.update_lock_buttons(locked_per_sphere, 1)
            self._show_lbs_weights(gidx, bool(locked_per_sphere[0]))
        else:
            self.lbs_weights_widget.setVisible(False)
            self._shown_lbs_weights_key = None
            self.spheremesh_id_label.setText("Spheremesh: None")
            self.selected_sphere_label.setText("Selected: None")
            self.connections_text.clear()
            self._block_center_signals = True
            for sb in (self.sphere1_center_x, self.sphere1_center_y, self.sphere1_center_z,
                      self.sphere2_center_x, self.sphere2_center_y, self.sphere2_center_z,
                      self.sphere3_center_x, self.sphere3_center_y, self.sphere3_center_z):
                sb.setValue(0.0)
            self._block_center_signals = False
            self._block_radius_signals = True
            self.sphere1_radius.setValue(0.0)
            self.sphere2_radius.setValue(0.0)
            self.sphere3_radius.setValue(0.0)
            self._block_radius_signals = False
            self.sphere1_radius.setEnabled(False)
            self.sphere2_radius.setEnabled(False)
            self.sphere3_radius.setEnabled(False)
            self.sphere1_box.setVisible(True)
            self.sphere2_box.setVisible(False)
            self.sphere3_box.setVisible(False)
            self.delete_button.setEnabled(False)
            self.update_lock_buttons([False, False, False], 0)
            self.sphere1_grow_button.setEnabled(False)
            self.sphere2_grow_button.setEnabled(False)
            self.sphere3_grow_button.setEnabled(False)
            self.sphere1_to_joint_btn.setEnabled(False)
            self.sphere2_to_joint_btn.setEnabled(False)
            self.sphere3_to_joint_btn.setEnabled(False)

        self.adjustSize()

    def _show_connection_info(self, data):
        """A cone/triangle is selected: name it and give each of its spheres its own box."""
        endpoint_indices = data["endpoint_indices"]
        num_slots = data["num_slots"]
        kind = "Cone" if num_slots == 2 else "Triangle"
        self.spheremesh_id_label.setText(f"{kind} ({', '.join(str(i) for i in endpoint_indices)})")
        self.selected_sphere_label.setVisible(False)
        self.connections_header_label.setVisible(False)
        self.connections_text.setVisible(False)

        sphere_boxes = (self.sphere1_box, self.sphere2_box, self.sphere3_box)
        center_spinboxes = (
            (self.sphere1_center_x, self.sphere1_center_y, self.sphere1_center_z),
            (self.sphere2_center_x, self.sphere2_center_y, self.sphere2_center_z),
            (self.sphere3_center_x, self.sphere3_center_y, self.sphere3_center_z),
        )
        radius_spinboxes = (self.sphere1_radius, self.sphere2_radius, self.sphere3_radius)
        grow_buttons = (self.sphere1_grow_button, self.sphere2_grow_button, self.sphere3_grow_button)
        to_joint_buttons = (self.sphere1_to_joint_btn, self.sphere2_to_joint_btn, self.sphere3_to_joint_btn)

        self._block_center_signals = True
        self._block_radius_signals = True
        for slot, sphere_box in enumerate(sphere_boxes):
            slot_in_use = slot < num_slots
            sphere_box.setVisible(slot_in_use)
            radius_spinboxes[slot].setEnabled(slot_in_use)
            grow_buttons[slot].setEnabled(slot_in_use)
            to_joint_buttons[slot].setEnabled(slot_in_use)
            if not slot_in_use:
                continue
            sphere_box.setTitle(f"Sphere #{endpoint_indices[slot]}")
            for center_spinbox, coordinate in zip(center_spinboxes[slot], data["centers"][slot]):
                center_spinbox.setValue(coordinate)
            radius_spinboxes[slot].setValue(data["radii"][slot])
        self._block_center_signals = False
        self._block_radius_signals = False

        # Delete removes the connection itself, never its spheres.
        self.delete_button.setEnabled(True)
        self.update_lock_buttons(data["locked_per_sphere"], num_slots)

    def _on_radius_spinbox_changed(self, sphere_index, value):
        """Apply numeric radius change to the selected group's sphere."""
        if getattr(self, '_block_radius_signals', True):
            return
        if not hasattr(self, 'sphere_manager') or self.sphere_manager is None:
            return
        data = self.sphere_manager.get_selected_sphere_display_data()
        if data is None or sphere_index >= data["num_slots"]:
            return
        g = data["endpoint_indices"][sphere_index]
        self.sphere_manager.set_sphere_radius_global(g, value)

    def _on_center_spinbox_changed(self, sphere_index):
        """Apply numeric center change to the selected group's sphere."""
        if getattr(self, '_block_center_signals', True):
            return
        if not hasattr(self, 'sphere_manager') or self.sphere_manager is None:
            return
        data = self.sphere_manager.get_selected_sphere_display_data()
        if data is None or sphere_index >= data["num_slots"]:
            return
        if sphere_index == 0:
            x, y, z = self.sphere1_center_x.value(), self.sphere1_center_y.value(), self.sphere1_center_z.value()
        elif sphere_index == 1:
            x, y, z = self.sphere2_center_x.value(), self.sphere2_center_y.value(), self.sphere2_center_z.value()
        else:
            x, y, z = self.sphere3_center_x.value(), self.sphere3_center_y.value(), self.sphere3_center_z.value()
        g = data["endpoint_indices"][sphere_index]
        self.sphere_manager.set_sphere_center_global(g, [x, y, z])

    def _on_delete_clicked(self):
        """Delete the selected cone/triangle if there is one, otherwise the selected sphere."""
        if hasattr(self, 'sphere_manager') and self.sphere_manager is not None:
            selected_connection = self.sphere_manager.get_selected_connection()
            if selected_connection is not None:
                description = self.sphere_manager.describe_connection(selected_connection)
                if self.sphere_manager.delete_connection(selected_connection):
                    print(f"Deleted {description}")
                    self.update_selected_info()
                return
            if self.sphere_manager.delete_selected_sphere():
                self.update_selected_info()

    def _on_sphere_lock_clicked(self, sphere_index):
        """Handle per-sphere lock button click (locks/unlocks that sphere in the selected group)."""
        if hasattr(self, 'sphere_manager') and self.sphere_manager is not None:
            self.sphere_manager.toggle_lock_sphere_at_display_slot(sphere_index)
            self.update_selected_info()

    def _on_grow_clicked(self, sphere_index):
        """Handle grow button click for the given sphere; delegates to grow_click_callback (set by MainWindow) so mesh can be passed."""
        if self.grow_click_callback is not None:
            self.grow_click_callback(sphere_index)
        elif hasattr(self, 'sphere_manager') and self.sphere_manager is not None:
            self.sphere_manager.grow_sphere(mesh=None, sphere_index=sphere_index)

    def _on_move_to_joint_clicked(self, sphere_index):
        """Handle 'To joint' button: move this sphere to the closest SMPL joint (callback set by MainWindow)."""
        if getattr(self, 'move_to_joint_callback', None) is not None:
            self.move_to_joint_callback(sphere_index)

    def _on_move_to_bone_clicked(self, sphere_index):
        """Handle 'To bone' button: move this sphere to the closest point on a SMPL bone (callback set by MainWindow)."""
        if getattr(self, 'move_to_bone_callback', None) is not None:
            self.move_to_bone_callback(sphere_index)

    def update_lock_buttons(self, locked_per_sphere, num_spheres):
        """Update per-sphere lock button text and style. locked_per_sphere: list of 3 bools; num_spheres: 0, 1, 2, or 3."""
        locked_style = """
            QPushButton {
                background-color: #ffa07a;
                color: white;
                border: none;
                border-radius: 4px;
                font-weight: bold;
            }
            QPushButton:hover { background-color: #ff8c61; }
            QPushButton:disabled { background-color: #cccccc; color: #888888; }
        """
        unlocked_style = """
            QPushButton {
                background-color: #4ecdc4;
                color: white;
                border: none;
                border-radius: 4px;
                font-weight: bold;
            }
            QPushButton:hover { background-color: #45b7b0; }
            QPushButton:disabled { background-color: #cccccc; color: #888888; }
        """
        for i, btn in enumerate([self.sphere1_lock_btn, self.sphere2_lock_btn, self.sphere3_lock_btn]):
            enabled = (i + 1) <= num_spheres
            btn.setEnabled(enabled)
            is_locked = bool(locked_per_sphere[i]) if i < len(locked_per_sphere) else False
            btn.setText("Unlock" if is_locked else "Lock")
            btn.setStyleSheet(locked_style if is_locked else unlocked_style)


class ClipPlanesPanel(QGroupBox):
    """Panel for clip planes: add X/Y/Z plane pairs, reset, and set depth (position) per plane."""

    def __init__(self, parent):
        super().__init__("Clip Planes", parent)
        self._main_window = None  # set by MainWindow after creation
        self._axis_widgets = {}  # axis -> (row_widget, spin_lo, spin_hi)
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        btn_layout = QHBoxLayout()
        self.btn_x = QPushButton("Add X Planes")
        self.btn_y = QPushButton("Add Y Planes")
        self.btn_z = QPushButton("Add Z Planes")
        self.btn_x.clicked.connect(self._on_add_x)
        self.btn_y.clicked.connect(self._on_add_y)
        self.btn_z.clicked.connect(self._on_add_z)
        btn_layout.addWidget(self.btn_x)
        btn_layout.addWidget(self.btn_y)
        btn_layout.addWidget(self.btn_z)
        layout.addLayout(btn_layout)

        self.reset_btn = QPushButton("Reset (remove all clip planes)")
        self.reset_btn.clicked.connect(self._on_reset)
        layout.addWidget(self.reset_btn)

        for axis in ('x', 'y', 'z'):
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 4, 0, 4)
            row_layout.addWidget(QLabel(f"{axis.upper()} low:"))
            spin_lo = QDoubleSpinBox()
            spin_lo.setDecimals(4)
            spin_lo.setRange(-1e6, 1e6)
            spin_lo.setSingleStep(0.01)
            spin_lo.valueChanged.connect(lambda v, a=axis, i=0: self._on_depth_changed(a, i, v))
            row_layout.addWidget(spin_lo)
            row_layout.addWidget(QLabel(f"high:"))
            spin_hi = QDoubleSpinBox()
            spin_hi.setDecimals(4)
            spin_hi.setRange(-1e6, 1e6)
            spin_hi.setSingleStep(0.01)
            spin_hi.valueChanged.connect(lambda v, a=axis, i=1: self._on_depth_changed(a, i, v))
            row_layout.addWidget(spin_hi)
            row.setVisible(False)
            self._axis_widgets[axis] = (row, spin_lo, spin_hi)
            layout.addWidget(row)

        layout.addStretch()

    def set_main_window(self, main_window):
        self._main_window = main_window

    def _on_add_x(self):
        if self._main_window:
            self._main_window._add_clip_planes_axis('x')

    def _on_add_y(self):
        if self._main_window:
            self._main_window._add_clip_planes_axis('y')

    def _on_add_z(self):
        if self._main_window:
            self._main_window._add_clip_planes_axis('z')

    def _on_reset(self):
        if self._main_window:
            self._main_window._reset_clip_planes()

    def _on_depth_changed(self, axis, plane_index, value):
        if self._main_window:
            self._main_window._set_clip_plane_depth(axis, plane_index, value)

    def set_axis_active(self, axis, pos_lo, pos_hi, bounds_lo, bounds_hi):
        """Show depth inputs for this axis and set their range and values."""
        if axis not in self._axis_widgets:
            return
        row, spin_lo, spin_hi = self._axis_widgets[axis]
        spin_lo.blockSignals(True)
        spin_hi.blockSignals(True)
        spin_lo.setRange(bounds_lo, bounds_hi)
        spin_hi.setRange(bounds_lo, bounds_hi)
        spin_lo.setValue(pos_lo)
        spin_hi.setValue(pos_hi)
        spin_lo.blockSignals(False)
        spin_hi.blockSignals(False)
        row.setVisible(True)

    def set_axis_inactive(self, axis):
        if axis in self._axis_widgets:
            self._axis_widgets[axis][0].setVisible(False)

    def set_all_axes_inactive(self):
        for axis in ('x', 'y', 'z'):
            self.set_axis_inactive(axis)

    def update_depth_value(self, axis, plane_index, value):
        """Update spinbox value from widget drag (no signal)."""
        if axis not in self._axis_widgets:
            return
        spin = self._axis_widgets[axis][1 + plane_index]  # spin_lo or spin_hi
        spin.blockSignals(True)
        spin.setValue(value)
        spin.blockSignals(False)


class MainWindow(QMainWindow):

    smpl_model = None
    theta = tc.zeros(72, dtype=tc.float64)
    sphere_manager = None
    mesh_actor = None

    def __init__(self, smpl_model, gender: str = MALE):
        super().__init__()

        self.smpl_model = smpl_model
        self.gender = gender
        self.beta = default_beta_tensor()

        # Ortho axis views: repeat same letter (X/Y/Z) flips viewing direction
        self._camera_align_axis = None
        self._camera_align_flip = False

        self.setWindowTitle("PyQt6 + PyVista (Interactive)")
        self.resize(1000, 600)

        menubar = self.menuBar()

        file_menu = menubar.addMenu("File")
        load_topology_action = file_menu.addAction("Load Topology…")
        load_topology_action.setShortcut("Ctrl+O")
        load_topology_action.triggered.connect(self.load_topology_from_file)
        import_spheremesh_action = file_menu.addAction("Import SphereMesh…")
        import_spheremesh_action.triggered.connect(self.import_spheremesh_from_file)
        import_spheres_only_action = file_menu.addAction("Import SphereMesh (no connections)…")
        import_spheres_only_action.triggered.connect(self.import_spheres_only_from_file)

        # External OBJ meshes, shown as reference geometry next to the SMPL body.
        self._imported_mesh_actors = []
        self.import_menu = file_menu.addMenu("Import")
        self.import_menu.setToolTipsVisible(True)
        self.import_obj_action = self.import_menu.addAction("Import OBJ…")
        self.import_obj_action.setToolTip(
            "Load an external .obj mesh into the scene as reference geometry. "
            "Scale and color are chosen on import; opacity follows the Model Opacity slider."
        )
        self.import_obj_action.triggered.connect(self.import_obj_clicked)
        self.clear_imported_action = self.import_menu.addAction("Clear Imported Meshes")
        self.clear_imported_action.setEnabled(False)
        self.clear_imported_action.triggered.connect(self.clear_imported_meshes_clicked)

        self.export_menu = file_menu.addMenu("Export")
        self.export_fbx_action = self.export_menu.addAction("Export FBX…")
        self.export_fbx_action.triggered.connect(self.export_smpl_fbx)
        self.export_obj_action = self.export_menu.addAction("Export OBJ…")
        self.export_obj_action.triggered.connect(self.export_smpl_obj)

        edit_menu = menubar.addMenu("Edit")
        edit_menu.addAction("Undo")
        edit_menu.addAction("Redo")

        view_menu = menubar.addMenu("View")
        self.triple_view_action = view_menu.addAction("Triple View")
        self.triple_view_action.setCheckable(True)
        self.triple_view_action.setShortcut("T")
        self.triple_view_action.setShortcutContext(Qt.ShortcutContext.ApplicationShortcut)
        self.triple_view_action.setAutoRepeat(False)
        self.triple_view_action.toggled.connect(self._on_triple_view_toggled)
        self.show_imported_action = view_menu.addAction("Show Imported Meshes")
        self.show_imported_action.setCheckable(True)
        self.show_imported_action.setChecked(True)
        self.show_imported_action.toggled.connect(self.toggle_imported_meshes)

        # Create the main frame
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.layout = QHBoxLayout(self.central_widget)

        # --- LEFT PANEL: UI Controls ---
        self.ui_scroll = QScrollArea()
        self.ui_scroll.setWidgetResizable(True)
        self.ui_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.ui_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.ui_scroll.setStyleSheet("QScrollArea { border: none; }")
        self.ui_scroll.setFixedWidth(220)

        self.ui_panel = QWidget()
        self.ui_layout = QVBoxLayout(self.ui_panel)
        self.ui_panel.setMinimumWidth(200)
        self.ui_scroll.setWidget(self.ui_panel)
        
        # Checkbox to show/hide SMPL model
        self.checkbox_show_model = QCheckBox("Show SMPL Model")
        self.checkbox_show_model.setChecked(True)
        self.checkbox_show_model.stateChanged.connect(self.toggle_smpl_model)
        
        # Checkbox to render/destroy spheremeshes
        self.checkbox_show_spheremeshes = QCheckBox("Show Spheremeshes")
        self.checkbox_show_spheremeshes.setChecked(True)
        self.checkbox_show_spheremeshes.stateChanged.connect(self.toggle_spheremeshes)

        # Checkbox to show per-vertex heatmap on SMPL mesh (with legend)
        self.checkbox_show_heatmap = QCheckBox("Show heatmap")
        self.checkbox_show_heatmap.setChecked(False)
        self.checkbox_show_heatmap.stateChanged.connect(self.toggle_heatmap)

        # Checkbox to show/hide sphere widgets (draggable spheres)
        self.checkbox_show_sphere_widgets = QCheckBox("Show sphere widgets")
        self.checkbox_show_sphere_widgets.setChecked(True)
        self.checkbox_show_sphere_widgets.stateChanged.connect(self.toggle_sphere_widgets)

        # Checkbox to mirror manual sphere edits to X-axis twin.
        self.checkbox_mirror_edits = QCheckBox("Mirror edits")
        self.checkbox_mirror_edits.setChecked(True)
        self.checkbox_mirror_edits.setToolTip(
            "When enabled, manual edits on a sphere are mirrored to its X-axis twin."
        )

        # Checkbox to show/hide SMPL skeleton (bones + joints)
        self.checkbox_show_skeleton = QCheckBox("Show skeleton")
        self.checkbox_show_skeleton.setChecked(False)
        self.checkbox_show_skeleton.stateChanged.connect(self.toggle_skeleton)

        # Inflate preview: scale every sphere radius by a factor.
        self.checkbox_inflate = QCheckBox("Inflate")
        self.checkbox_inflate.setChecked(False)
        self.checkbox_inflate.setToolTip(
            "Temporarily scales all sphere radii by the inflate factor. Uncheck to restore each sphere's radius."
        )
        self.checkbox_uniform_radius_preview = QCheckBox("Uniform radius 0.2 (preview)")
        self.checkbox_uniform_radius_preview.setChecked(False)
        self.checkbox_uniform_radius_preview.setToolTip(
            "Temporarily sets all sphere radii to 0.2 for layout/preview. Uncheck to restore each sphere's radius."
        )
        self.inflate_label = QLabel("Inflate scale: 1.10x")
        self.inflate_label.setStyleSheet("color: black;")
        self.inflate_slider = QSlider(Qt.Orientation.Horizontal)
        self.inflate_slider.setMinimum(10)   # 0.10x
        self.inflate_slider.setMaximum(300)  # 3.00x
        self.inflate_slider.setValue(110)    # 1.10x
        self.inflate_slider.valueChanged.connect(self._on_inflate_value_changed)
        
        # Opacity slider for spheremeshes
        self.opacity_label = QLabel("Spheremesh Opacity: 1.00")
        self.opacity_label.setStyleSheet("color: black;")
        self.opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.opacity_slider.setMinimum(1)
        self.opacity_slider.setMaximum(100)
        self.opacity_slider.setValue(100)
        self.opacity_slider.valueChanged.connect(self._on_opacity_changed)
        
        # Opacity slider for model
        self.model_opacity_label = QLabel("Model Opacity: 1.00")
        self.model_opacity_label.setStyleSheet("color: black;")
        self.model_opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.model_opacity_slider.setMinimum(1)
        self.model_opacity_slider.setMaximum(100)
        self.model_opacity_slider.setValue(100)
        self.model_opacity_slider.valueChanged.connect(self._on_model_opacity_changed)
        
        self.ui_layout.addWidget(self.checkbox_show_model)
        self.ui_layout.addWidget(self.checkbox_show_spheremeshes)
        self.ui_layout.addWidget(self.checkbox_show_heatmap)
        self.ui_layout.addWidget(self.checkbox_show_sphere_widgets)
        self.ui_layout.addWidget(self.checkbox_mirror_edits)
        self.ui_layout.addWidget(self.checkbox_show_skeleton)
        self.ui_layout.addWidget(self.checkbox_inflate)
        self.ui_layout.addWidget(self.checkbox_uniform_radius_preview)
        self.ui_layout.addWidget(self.inflate_label)
        self.ui_layout.addWidget(self.inflate_slider)
        self.ui_layout.addWidget(self.opacity_label)
        self.ui_layout.addWidget(self.opacity_slider)
        self.ui_layout.addWidget(self.model_opacity_label)
        self.ui_layout.addWidget(self.model_opacity_slider)
        
        self.add_sphere_button = QPushButton("Add Sphere")
        self.add_sphere_button.clicked.connect(self.add_sphere_clicked)
        self.ui_layout.addWidget(self.add_sphere_button)

        self.add_connection_button = QPushButton("Add Connection…")
        self.add_connection_button.setToolTip(
            "Join 2 or 3 spheres by index. In the 3D view you can also Ctrl+click 2 or 3 spheres "
            "and release Ctrl.\nA connection that already exists, or a cone that is an edge of a "
            "triangle, is refused; a new triangle replaces the cones on its edges."
        )
        self.add_connection_button.clicked.connect(self.add_connection_clicked)
        self.ui_layout.addWidget(self.add_connection_button)
        self.remove_connection_button = QPushButton("Remove Connection…")
        self.remove_connection_button.clicked.connect(self.remove_connection_clicked)
        self.ui_layout.addWidget(self.remove_connection_button)

        self.reassign_parents_button = QPushButton("Reassign all parents")
        self.reassign_parents_button.setToolTip(
            "Recalculate primary and secondary parent joints, rest offsets, and LBS weights for every sphere."
        )
        self.reassign_parents_button.clicked.connect(self.reassign_all_parent_joints_clicked)
        self.ui_layout.addWidget(self.reassign_parents_button)

        self.random_colors_button = QPushButton("Random Colors")
        self.random_colors_button.setToolTip(
            "Give every sphere, cone and plane of the spheremesh its own random color. "
            "Click again for a new set of colors."
        )
        self.random_colors_button.setStyleSheet("""
            QPushButton { background-color: #e67e22; color: white; border: none; border-radius: 4px;
                font-weight: bold; padding: 6px; }
            QPushButton:hover { background-color: #d35400; }
            QPushButton:disabled { background-color: #cccccc; color: #888888; }
        """)
        self.random_colors_button.clicked.connect(self.randomize_colors_clicked)
        self.ui_layout.addWidget(self.random_colors_button)

        self.class_colors_button = QPushButton("Class Colors")
        self.class_colors_button.setToolTip(
            "Color the spheremesh by primitive: spheres red, capsuloids (cones) blue, "
            "prysmoids (triangles) violet. Turn on \"Show Spheremeshes\" to see the full shapes."
        )
        self.class_colors_button.setStyleSheet("""
            QPushButton { background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #ec191b, stop:0.5 #357db9, stop:1 #9449d1);
                color: white; border: none; border-radius: 4px; font-weight: bold; padding: 6px; }
            QPushButton:hover { background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #c41416, stop:0.5 #2b6699, stop:1 #7a3ab0); }
            QPushButton:disabled { background-color: #cccccc; color: #888888; }
        """)
        self.class_colors_button.clicked.connect(self.class_colors_clicked)
        self.ui_layout.addWidget(self.class_colors_button)

        self.check_symmetry_button = QPushButton("Check X Symmetry")
        self.check_symmetry_button.setToolTip(
            "Validate mirrored sphere pairs across X axis (center, radius, and mirrored connections)."
        )
        self.check_symmetry_button.clicked.connect(self.check_x_symmetry_clicked)
        self.ui_layout.addWidget(self.check_symmetry_button)

        self.fit_spheres_button = QPushButton("Fit Spheres to Body…")
        self.fit_spheres_button.setToolTip(
            "Least-squares fit every sphere centre and radius to the body surface, "
            "capped by a maximum centre displacement. Topology is untouched."
        )
        self.fit_spheres_button.clicked.connect(self.fit_spheres_clicked)
        self.ui_layout.addWidget(self.fit_spheres_button)

        # Add save button
        self.save_button = QPushButton("Save")
        self.save_button.clicked.connect(self.save_file)
        self.ui_layout.addWidget(self.save_button)

        # Load beta offset CSVs (beta*.csv) from fixed offsets directory.
        self.load_beta_offsets_button = QPushButton("Load Beta Offsets")
        self.load_beta_offsets_button.setToolTip(
            "Reload the beta*.csv files (sphere_id, dx, dy, dz, dr) that drive sphere positions/radii: "
            "data/offsets for the male body model, data/offsets_female for the female one. "
            "Loaded automatically at startup, on a body model switch and on Load Topology."
        )
        self.load_beta_offsets_button.clicked.connect(self.load_beta_offsets_clicked)
        self.ui_layout.addWidget(self.load_beta_offsets_button)

        # Gender switch, sitting right above the beta controls
        self.gender_selector = GenderSelector(self.gender)
        self.gender_selector.genderChanged.connect(self._on_gender_changed)
        self.ui_layout.addWidget(self.gender_selector)

        # Add beta slider group
        self.beta_slider_group = BetaSliderGroup()
        self.beta_slider_group.valuesChanged.connect(self._on_beta_changed)
        self.ui_layout.addWidget(self.beta_slider_group)
        
        # Add theta slider group
        self.theta_slider_group = ThetaSliderGroup()
        # One tensor from the start, as after the first slider change: the joint slider edits
        # it in place, so a separate zero copy here would snap the legs shut on the first edit.
        self.theta = self.theta_slider_group.get_theta()
        self.theta_slider_group.valuesChanged.connect(self._on_theta_changed)
        self.theta_slider_group.lbsBindingToggled.connect(self._on_lbs_binding_toggled)
        self.ui_layout.addWidget(self.theta_slider_group)
        
        self.ui_layout.addStretch()  # Push items to top

        # --- CENTER + RIGHT PANEL ---
        center_right_container = QWidget()
        center_right_layout = QVBoxLayout(center_right_container)
        center_right_layout.setContentsMargins(0, 0, 0, 0)

        # --- PyVista Plotter ---
        self.plotter = QtInteractor(center_right_container)
        self.plotter.add_axes()
        self.plotter.camera_position = 'xy'

        center_right_layout.addWidget(self.plotter.interactor)

        # --- Info Panel (OVERLAY) ---
        self.info_panel = InfoPanel(center_right_container)
        self.info_panel.setMinimumSize(280, 390)
        self.info_panel.raise_()

        self.info_panel.setStyleSheet("""
            InfoPanel {
                background-color: rgba(255, 255, 255, 245);
                border: 2px solid rgba(80, 80, 80, 200);
                border-radius: 10px;
                padding: 8px;
            }
            InfoPanel > QLabel {
                background-color: transparent;
            }
        """)

        # Clip plane state (must exist before ClipPlanesPanel so reset works)
        self._clip_planes_vtk = {}
        self._clip_plane_actors = {}  # axis -> [actor_lo, actor_hi] (visible plane meshes, no widgets)
        self._saved_interactor_style = None  # restore when clip planes are reset

        # Heatmap state. The fingerprint is what the drawn colours were computed from (sphere
        # geometry + body vertices); the lighting is the body's, restored when it turns off.
        self._heatmap_visible = False
        self._heatmap_fingerprint = None
        self._body_lighting_before_heatmap = None

        # --- Clip Planes Panel (OVERLAY, bottom-left of 3D view) ---
        self.clip_planes_panel = ClipPlanesPanel(center_right_container)
        self.clip_planes_panel.setMinimumSize(320, 100)
        self.clip_planes_panel.setStyleSheet("""
            ClipPlanesPanel, QGroupBox {
                background-color: rgba(255, 255, 255, 245);
                border: 2px solid rgba(80, 80, 80, 200);
                border-radius: 10px;
                padding: 8px;
            }
        """)
        self.clip_planes_panel.set_main_window(self)

        # --- Add to main layout ---
        self.layout.addWidget(self.ui_scroll)
        self.layout.addWidget(center_right_container)

        def _on_sphere_manager_ui_refresh():
            self.info_panel.update_selected_info()
            self._refresh_heatmap_if_stale()

        # Initialize sphere manager with callback
        self.sphere_manager = SphereManager(self.plotter, _on_sphere_manager_ui_refresh)
        self.sphere_manager.actor_created_callback = self._apply_clip_planes_to_actor

        # Pass SMPL LBS weights once; they are pose/shape independent.
        if hasattr(self.smpl_model, "weights") and self.smpl_model.weights is not None:
            self.sphere_manager.set_skinning_weights(
                self.smpl_model.weights.detach().cpu().numpy()
            )

        self.checkbox_inflate.stateChanged.connect(self.toggle_inflate)
        self.checkbox_uniform_radius_preview.stateChanged.connect(self.toggle_uniform_radius_preview)
        self.checkbox_mirror_edits.stateChanged.connect(self.toggle_mirror_edits)
        self.sphere_manager.set_mirror_edits_enabled(self.checkbox_mirror_edits.isChecked())
        self.sphere_manager.set_spheremesh_visibility(self.checkbox_show_spheremeshes.isChecked())
        self.sphere_manager.set_spheremesh_opacity(self.opacity_slider.value() / 100.0)
        self.sphere_manager.set_lbs_binding_enabled(
            self.theta_slider_group.lbs_binding_checkbox.isChecked()
        )

        self.triple_view = TripleView(
            self.plotter,
            self.sphere_manager,
            lambda: self.mesh_actor,
            _style_heatmap_actor,
            HEATMAP_SCALARS_NAME,
        )
        # While the view is split: (setter, getter, value before, value it set) per control.
        self._controls_before_triple_view = []
        self._info_panel_hidden_before_triple_view = False

        # Link sphere manager to info panel
        self.info_panel.sphere_manager = self.sphere_manager
        
        # Set lock button callback
        self.sphere_manager.set_lock_button_callback(self.info_panel.update_lock_buttons)
        
        # Set refocus callback to restore keyboard focus
        self.sphere_manager.set_refocus_callback(self.setFocus)

        verts, joints, Rs, T = my_function_forward(self.smpl_model, self.beta, self.theta)
        _smpl_rs_are_global = T is not None
        if Rs.shape[-1] == 4:
            Rs = Rs[..., :3, :3]

        # Convert vertices to numpy and create PyVista mesh
        verts_np = verts.detach().cpu().numpy()
        faces_np = self.smpl_model.faces
        
        # Create PyVista mesh from vertices and faces
        faces_pv = np.hstack([np.full((faces_np.shape[0], 1), 3), faces_np]).flatten()
        mesh = pv.PolyData(verts_np, faces_pv)
        
        self.mesh_actor = self.plotter.add_mesh(mesh, show_edges=False, color='lightgray')
        self.mesh_actor.GetProperty().SetOpacity(self.model_opacity_slider.value() / 100.0)
        self.heatmap_scalar_bar_actor = None  # legend in top left when show heatmap is on
        self._skeleton_bone_actors = []
        self._skeleton_joint_actors = []
        self._skeleton_visible = False

        # InfoPanel Grow button: use MainWindow handler so we can pass the SMPL mesh
        self.info_panel.grow_click_callback = self._handle_grow_clicked
        self.info_panel.move_to_joint_callback = self._move_sphere_to_closest_joint
        self.info_panel.move_to_bone_callback = self._move_sphere_to_closest_bone
        self.info_panel.toggle_clip_planes_panel_callback = self._toggle_clip_planes_panel_visibility

        # Register heatmap callback so sphere_manager can trigger mesh/legend update
      
        
        # Initialize skeleton information in sphere manager
        self._update_skeleton(verts, joints, Rs, rs_are_global=_smpl_rs_are_global, world_transforms=T)
        
        # Position info panel (top-right) and clip planes panel (bottom-left)
        def on_resize(event):
            self._position_info_panel(event, center_right_container)
            self._position_clip_planes_panel(center_right_container)
        center_right_container.resizeEvent = on_resize

        load_path = startup_spheremesh_template_path(self.gender)
        try:
            self._load_spheremesh_file(load_path)
            # A template saved with rest offsets sits where it was saved, usually the rest
            # pose; this poses it like the body. A template bound on load (no rest offsets,
            # the male .txt) stays where the file puts it.
            self.sphere_manager.update_sphere_positions()
            self.sphere_manager.initialize_radius_scaling_from_mesh(mesh)
            self.sphere_manager.report_lbs_binding_status()
            self._load_matching_beta_offsets()
        except (ValueError, OSError, json.JSONDecodeError) as e:
            print(f"Could not load {load_path}: {e}")

        for key_str, axis_name in (("X", "x"), ("Y", "y"), ("Z", "z")):
            sc = QShortcut(QKeySequence(key_str), self)
            sc.setContext(Qt.ShortcutContext.ApplicationShortcut)
            sc.setAutoRepeat(False)
            sc.activated.connect(lambda a=axis_name: self._on_camera_axis_shortcut(a))

        divide_shortcut = QShortcut(QKeySequence("D"), self)
        divide_shortcut.setContext(Qt.ShortcutContext.ApplicationShortcut)
        divide_shortcut.setAutoRepeat(False)
        divide_shortcut.activated.connect(self.divide_connection_clicked)

        self._install_connection_picking()

    def _scene_focal_center_and_span(self):
        """Center and max extent of scene for camera positioning."""
        b = self._get_scene_bounds()
        cx = 0.5 * (b[0] + b[1])
        cy = 0.5 * (b[2] + b[3])
        cz = 0.5 * (b[4] + b[5])
        span = max(b[1] - b[0], b[3] - b[2], b[5] - b[4], 0.5)
        return (cx, cy, cz), float(span)

    def _on_camera_axis_shortcut(self, axis: str):
        if self._camera_align_axis == axis:
            self._camera_align_flip = not self._camera_align_flip
        else:
            self._camera_align_axis = axis
            self._camera_align_flip = False
        self._apply_axis_aligned_camera()

    def _apply_axis_aligned_camera(self):
        if self._camera_align_axis is None or not hasattr(self, "plotter"):
            return
        c, span = self._scene_focal_center_and_span()
        dist = max(span * 1.5, 1.0)
        flip = self._camera_align_flip
        cx, cy, cz = c
        focal = (cx, cy, cz)
        if self._camera_align_axis == "x":
            if not flip:
                pos = (cx - dist, cy, cz)
            else:
                pos = (cx + dist, cy, cz)
            up = (0.0, 0.0, 1.0)
        elif self._camera_align_axis == "y":
            if not flip:
                pos = (cx, cy - dist, cz)
            else:
                pos = (cx, cy + dist, cz)
            up = (0.0, 0.0, 1.0)
        else:
            if not flip:
                pos = (cx, cy, cz - dist)
            else:
                pos = (cx, cy, cz + dist)
            up = (0.0, 1.0, 0.0)
        self.plotter.camera_position = (pos, focal, up)
        self.plotter.reset_camera_clipping_range()
        # The preset distance suits the full window, not a third of it.
        self.triple_view.refit()
        self.plotter.render()

    def _get_scene_bounds(self):
        """Return (xmin, xmax, ymin, ymax, zmin, zmax) from plotter or main mesh."""
        try:
            b = self.plotter.bounds
            if b is not None and len(b) == 6:
                return b
        except Exception:
            pass
        if hasattr(self, 'mesh_actor') and self.mesh_actor is not None:
            mesh = self.mesh_actor.GetMapper().GetInput()
            if mesh is not None:
                return mesh.GetBounds()
        return (-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)

    def _clip_plane_collection(self):
        """The active clip planes as one vtkPlaneCollection (empty when none are set)."""
        collection = vtk.vtkPlaneCollection()
        for axis in ('x', 'y', 'z'):
            if axis in self._clip_planes_vtk:
                plow, phigh = self._clip_planes_vtk[axis]
                collection.AddItem(plow)
                collection.AddItem(phigh)
        return collection

    def _apply_clip_planes_to_actor(self, actor):
        """Give an actor created after the clip planes were set the same planes as the rest.

        The planes are shared vtkPlane objects, so later moves of a plane reach it as well.
        """
        if not self._clip_planes_vtk:
            return
        mapper = actor.GetMapper() if hasattr(actor, 'GetMapper') else None
        if mapper is not None and hasattr(mapper, 'SetClippingPlanes'):
            mapper.SetClippingPlanes(self._clip_plane_collection())

    def _apply_clip_planes_to_all_actors(self):
        """Build a vtkPlaneCollection from all active clip planes and set it on every mesh mapper."""
        collection = self._clip_plane_collection()
        for name, actor in self.plotter.actors.items():
            mapper = actor.GetMapper() if hasattr(actor, 'GetMapper') else None
            if mapper is not None and hasattr(mapper, 'SetClippingPlanes'):
                if collection.GetNumberOfItems() > 0:
                    mapper.SetClippingPlanes(collection)
                else:
                    mapper.RemoveAllClippingPlanes()
        self.plotter.render()

    def _add_clip_planes_axis(self, axis):
        """Add two visible (non-interactive) clip planes for the given axis. Position only via panel."""
        if axis in self._clip_plane_actors:
            return  # already added
        bounds = self._get_scene_bounds()
        axis_idx = {'x': 0, 'y': 1, 'z': 2}[axis]
        lo, hi = bounds[axis_idx * 2], bounds[axis_idx * 2 + 1]
        span = max(hi - lo, 0.1)
        pos_lo = lo + span * 0.25
        pos_hi = hi - span * 0.25
        normals = {'x': ((1, 0, 0), (-1, 0, 0)), 'y': ((0, 1, 0), (0, -1, 0)), 'z': ((0, 0, 1), (0, 0, -1))}[axis]
        origin_lo = [bounds[0], bounds[2], bounds[4]]
        origin_lo[axis_idx] = pos_lo
        origin_hi = [bounds[0], bounds[2], bounds[4]]
        origin_hi[axis_idx] = pos_hi
        plane_lo = vtk.vtkPlane()
        plane_lo.SetNormal(normals[0])
        plane_lo.SetOrigin(origin_lo)
        plane_hi = vtk.vtkPlane()
        plane_hi.SetNormal(normals[1])
        plane_hi.SetOrigin(origin_hi)
        self._clip_planes_vtk[axis] = (plane_lo, plane_hi)

        # Visible plane meshes (no widgets — position only via panel)
        def plane_size(b, ax):
            if ax == 0:
                return max(b[3] - b[2], 0.1), max(b[5] - b[4], 0.1)
            if ax == 1:
                return max(b[1] - b[0], 0.1), max(b[5] - b[4], 0.1)
            return max(b[1] - b[0], 0.1), max(b[3] - b[2], 0.1)
        size_lo = plane_size(bounds, axis_idx)
        plo_mesh = pv.Plane(center=origin_lo, direction=normals[0], i_size=size_lo[0], j_size=size_lo[1])
        phi_mesh = pv.Plane(center=origin_hi, direction=normals[1], i_size=size_lo[0], j_size=size_lo[1])
        actor_lo = self.plotter.add_mesh(plo_mesh,opacity=0.0, edge_color='cyan', show_edges=True)
        actor_hi = self.plotter.add_mesh(phi_mesh,opacity=0.0, edge_color='cyan', show_edges=True)
        self._clip_plane_actors[axis] = [actor_lo, actor_hi]

        self._apply_clip_planes_to_all_actors()
        if hasattr(self, 'clip_planes_panel'):
            self.clip_planes_panel.set_axis_active(axis, pos_lo, pos_hi, lo, hi)
            self._fit_clip_planes_panel()

    def _set_clip_plane_depth(self, axis, plane_index, value):
        """Set the position (depth) of one clip plane and update the visible plane mesh."""
        if axis not in self._clip_planes_vtk or axis not in self._clip_plane_actors:
            return
        axis_idx = {'x': 0, 'y': 1, 'z': 2}[axis]
        plane = self._clip_planes_vtk[axis][plane_index]
        origin = list(plane.GetOrigin())
        origin[axis_idx] = value
        plane.SetOrigin(origin)
        bounds = self._get_scene_bounds()
        normals = {'x': ((1, 0, 0), (-1, 0, 0)), 'y': ((0, 1, 0), (0, -1, 0)), 'z': ((0, 0, 1), (0, 0, -1))}[axis]
        def plane_size(b, ax):
            if ax == 0:
                return max(b[3] - b[2], 0.1), max(b[5] - b[4], 0.1)
            if ax == 1:
                return max(b[1] - b[0], 0.1), max(b[5] - b[4], 0.1)
            return max(b[1] - b[0], 0.1), max(b[3] - b[2], 0.1)
        size = plane_size(bounds, axis_idx)
        new_plane = pv.Plane(center=origin, direction=normals[plane_index], i_size=size[0], j_size=size[1])
        actor = self._clip_plane_actors[axis][plane_index]
        mapper = actor.GetMapper()
        if mapper and mapper.GetInput():
            vtk_data = getattr(new_plane, '_vtk_obj', getattr(new_plane, 'VTKObject', new_plane))
            mapper.GetInput().ShallowCopy(vtk_data)
        self._apply_clip_planes_to_all_actors()

    def _reset_clip_planes(self):
        """Remove all clip planes and visible plane meshes (reset to starting state)."""
        for axis in list(self._clip_plane_actors.keys()):
            for actor in self._clip_plane_actors[axis]:
                self.plotter.remove_actor(actor)
        self._clip_planes_vtk.clear()
        self._clip_plane_actors.clear()
        if hasattr(self, 'clip_planes_panel'):
            self.clip_planes_panel.set_all_axes_inactive()
            self._fit_clip_planes_panel()
        self._apply_clip_planes_to_all_actors()
    
    def _position_info_panel(self, event, container):
        """Position the info panel in the top-right corner"""
        container_width = container.width()
        panel_width = self.info_panel.width()
        margin = 10
        self.info_panel.move(container_width - panel_width - margin, margin)
        self.info_panel.raise_()

    def _position_clip_planes_panel(self, container):
        """Position the clip planes panel in the bottom-left corner of the 3D view."""
        margin = 10
        self.clip_planes_panel.move(container.width() - self.clip_planes_panel.width() - margin, container.height() - self.clip_planes_panel.height() - margin)
        self.clip_planes_panel.raise_()

    def _fit_clip_planes_panel(self):
        """Size the clip planes panel to the rows it shows and put it back in its corner.

        Only the panel: adjustSize() on the window un-maximizes it and shrinks it.
        """
        self.clip_planes_panel.adjustSize()
        self._position_clip_planes_panel(self.clip_planes_panel.parentWidget())

    def _toggle_clip_planes_panel_visibility(self):
        """Toggle Clip Planes panel visibility. Returns True if panel is now visible."""
        vis = not self.clip_planes_panel.isVisible()
        self.clip_planes_panel.setVisible(vis)
        return vis

    def _update_skeleton(self, verts, joints, Rs, *, rs_are_global: bool = True, world_transforms=None):
        """Update skeleton information in sphere manager"""
        joints_np = joints.detach().cpu().numpy()
        Rs_np = Rs.detach().cpu().numpy()
        if Rs_np.shape[-1] == 4:
            Rs_np = Rs_np[..., :3, :3]
        kintree = self.smpl_model.parents
        world_transforms_np = (
            world_transforms.detach().cpu().numpy() if world_transforms is not None else None
        )

        # Create current skeleton
        self.sphere_manager.skeleton = Skeleton(
            joints_np, kintree, Rs_np, rs_are_global=rs_are_global, world_transforms=world_transforms_np
        )

        # Initialize rest skeleton if not already set (must match self.beta so FK rest_offset matches the mesh).
        if self.sphere_manager.rest_skeleton is None:
            # Reference pose: same shape as the loaded mesh (self.beta), zero pose (theta).
            theta_rest = tc.zeros(72, dtype=tc.float64)
            verts_rest, joints_rest, Rs_rest, T_rest = my_function_forward(
                self.smpl_model, self.beta, theta_rest
            )
            rest_rs_global = T_rest is not None
            if Rs_rest.shape[-1] == 4:
                Rs_rest = Rs_rest[..., :3, :3]

            joints_rest_np = joints_rest.detach().cpu().numpy()
            Rs_rest_np = Rs_rest.detach().cpu().numpy()

            self.sphere_manager.rest_skeleton = Skeleton(
                joints_rest_np, kintree, Rs_rest_np, rs_are_global=rest_rs_global
            )
            self._rest_skeleton_beta = self.beta.clone()
            # Store rest-pose vertex positions so assign_parent_joint can look up skin weights.
            self.sphere_manager.set_rest_mesh_points(
                verts_rest.detach().cpu().numpy()
            )
            # Preserve existing parent/rest_offset bindings so spheres follow the updated
            # skeleton after beta changes. Only auto-assign bindings when missing.
            for i in range(self.sphere_manager.get_sphere_count()):
                sp = self.sphere_manager.spheres[i]
                if (
                    sp.get_parent_joint() is None
                    or sp.get_rest_offset() is None
                    or sp.get_secondary_joint() is None
                ):
                    self.sphere_manager.assign_parent_joint(i)
        if self._skeleton_visible:
            self._update_skeleton_actors()

    def _clear_skeleton_actors(self):
        for actor in self._skeleton_bone_actors:
            self.plotter.remove_actor(actor)
        for actor in self._skeleton_joint_actors:
            self.plotter.remove_actor(actor)
        self._skeleton_bone_actors.clear()
        self._skeleton_joint_actors.clear()

    def _rebuild_skeleton_actors(self):
        self._clear_skeleton_actors()
        if not self.sphere_manager or self.sphere_manager.skeleton is None:
            return
        joints = np.asarray(self.sphere_manager.skeleton.joints)
        kintree = np.asarray(self.sphere_manager.skeleton.kintree)
        if joints.size == 0 or kintree.size == 0:
            return

        # Render bones as black tubes between parent-child joints.
        for i in range(1, len(kintree)):
            parent_idx = int(kintree[i])
            if parent_idx < 0 or parent_idx >= len(joints):
                continue
            c0 = joints[parent_idx]
            c1 = joints[i]
            line = pv.Line(c0, c1)
            tube = line.tube(radius=0.001, n_sides=4)
            actor = self.plotter.add_mesh(
                tube, color="black", opacity=1.0, smooth_shading=True
            )
            self._skeleton_bone_actors.append(actor)

        # Render each joint as a blue low-resolution sphere.
        for center in joints:
            sphere = pv.Sphere(
                radius=0.005,
                center=center,
                theta_resolution=6,
                phi_resolution=6,
            )
            actor = self.plotter.add_mesh(
                sphere, color="blue", opacity=1.0, smooth_shading=True
            )
            self._skeleton_joint_actors.append(actor)

        self._set_skeleton_visibility(self._skeleton_visible)

    def _update_skeleton_actors(self):
        """Fast path: keep actors, only update mesh data."""
        if not self.sphere_manager or self.sphere_manager.skeleton is None:
            return
        joints = np.asarray(self.sphere_manager.skeleton.joints)
        kintree = np.asarray(self.sphere_manager.skeleton.kintree)
        if joints.size == 0 or kintree.size == 0:
            return

        expected_bones = max(len(kintree) - 1, 0)
        expected_joints = len(joints)
        if (
            len(self._skeleton_bone_actors) != expected_bones
            or len(self._skeleton_joint_actors) != expected_joints
        ):
            self._rebuild_skeleton_actors()
            return

        for i in range(1, len(kintree)):
            parent_idx = int(kintree[i])
            if parent_idx < 0 or parent_idx >= len(joints):
                continue
            c0 = joints[parent_idx]
            c1 = joints[i]
            line = pv.Line(c0, c1)
            tube = line.tube(radius=0.001, n_sides=4)
            actor = self._skeleton_bone_actors[i - 1]
            actor.GetMapper().SetInputData(
                getattr(tube, "_vtk_obj", getattr(tube, "VTKObject", tube))
            )

        for i, center in enumerate(joints):
            sphere = pv.Sphere(
                radius=0.005,
                center=center,
                theta_resolution=6,
                phi_resolution=6,
            )
            actor = self._skeleton_joint_actors[i]
            actor.GetMapper().SetInputData(
                getattr(sphere, "_vtk_obj", getattr(sphere, "VTKObject", sphere))
            )

    def _set_skeleton_visibility(self, visible):
        self._skeleton_visible = bool(visible)
        for actor in self._skeleton_bone_actors:
            actor.SetVisibility(1 if self._skeleton_visible else 0)
        for actor in self._skeleton_joint_actors:
            actor.SetVisibility(1 if self._skeleton_visible else 0)
    
    def _report(self, title: str, text: str, icon=QMessageBox.Icon.Information) -> None:
        """Show an informational box, or print it when running non-interactively."""
        if is_non_interactive():
            print(f"[{title}] {text}")
            return
        message_box = QMessageBox(self)
        message_box.setIcon(icon)
        message_box.setWindowTitle(title)
        message_box.setText(text)
        message_box.exec()

    def _confirm_discarding_unsaved_changes(self, title: str, consequence: str) -> bool:
        """Ask what to do with unsaved sphere edits. Returns True to go ahead."""
        if self.sphere_manager is None or not self.sphere_manager.has_unsaved_changes:
            return True
        if is_non_interactive():
            print(f"[{title}] discarding unsaved sphere changes (non-interactive mode)")
            return True

        message_box = QMessageBox(self)
        message_box.setIcon(QMessageBox.Icon.Warning)
        message_box.setWindowTitle(title)
        message_box.setText("The sphere configuration has unsaved changes.")
        message_box.setInformativeText(
            f"{consequence}\n\n"
            "Saving asks where to put the .txt and archives a timestamped JSON in "
            f"{self._save_data_dir()}."
        )
        message_box.setStandardButtons(
            QMessageBox.StandardButton.Save
            | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel
        )
        message_box.setDefaultButton(QMessageBox.StandardButton.Save)
        choice = message_box.exec()

        if choice == QMessageBox.StandardButton.Discard:
            return True
        if choice != QMessageBox.StandardButton.Save:
            return False

        # save_file reports its own failures; a False here also covers the user
        # backing out of the Save As dialog.
        return self.save_file()

    def closeEvent(self, event):
        """Give the user a chance to save sphere edits before the window goes away."""
        if self._confirm_discarding_unsaved_changes(
            "Quit", "Closing the window will discard them."
        ):
            self._uninstall_control_release_filter()
            event.accept()
        else:
            event.ignore()

    def _uninstall_control_release_filter(self):
        """Take the application-wide Ctrl watcher off once the window is closing.

        Left installed, it outlives the window into interpreter shutdown, where Qt's teardown
        events would call back into a half-finalized Python.
        """
        control_release_filter = getattr(self, "_control_release_filter", None)
        if control_release_filter is None:
            return
        self._control_release_filter = None
        application = QApplication.instance()
        if application is None:
            return
        application.removeEventFilter(control_release_filter)
        try:
            application.applicationStateChanged.disconnect(self._on_application_state_changed)
        except TypeError:
            pass  # never connected

    def _load_spheremesh_template_for_gender(self, gender: str):
        """Replace the sphere configuration with the template shipped for *gender*."""
        template_path = startup_spheremesh_template_path(gender)
        try:
            self._load_spheremesh_file(template_path)
        except (ValueError, OSError, json.JSONDecodeError) as e:
            QMessageBox.warning(
                self,
                "Body model",
                f"Switched to the {GENDER_TO_DISPLAY_NAME.get(gender, gender)} body model, "
                f"but its sphere template could not be loaded:\n{template_path}\n{e}",
            )

    def _on_gender_changed(self, gender: str):
        """Swap the SMPL body model and load that gender's sphere template.

        Current betas and pose are kept; sphere edits are replaced by the template,
        so the user is asked what to do with them first.
        """
        previous_gender = self.gender
        if not self._confirm_discarding_unsaved_changes(
            "Body model",
            f"Switching to the {GENDER_TO_DISPLAY_NAME.get(gender, gender)} body model "
            "loads its sphere template and will discard them.",
        ):
            self.gender_selector.set_gender(previous_gender)
            return

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            smpl_model = load_smpl_model(gender)
        except (FileNotFoundError, ValueError, OSError) as e:
            QApplication.restoreOverrideCursor()
            self.gender_selector.set_gender(previous_gender)
            QMessageBox.warning(
                self,
                "Body model",
                f"Could not load the {GENDER_TO_DISPLAY_NAME.get(gender, gender)} SMPL model:\n{e}",
            )
            return

        self.gender = gender
        self.smpl_model = smpl_model

        # Skinning weights and the rest skeleton belong to the old model; rebuild both.
        if getattr(smpl_model, "weights", None) is not None:
            self.sphere_manager.set_skinning_weights(
                smpl_model.weights.detach().cpu().numpy()
            )
        self.sphere_manager.rest_skeleton = None

        try:
            # Template first: update_smplmodel then rebuilds the rest skeleton, binds the
            # spheres that just came in where they are shown and runs FK. A template without
            # rest offsets (the male .txt) is only right in the pose and shape it was made in,
            # so it is bound there, and the user's pose and betas come back afterwards.
            user_theta, user_beta = self.theta, self.beta
            fit_beta = default_beta_tensor()
            self.theta, self.beta = default_theta_tensor(), fit_beta
            # The offsets belong to the old template; the new gender's are loaded once
            # its template is bound, at the betas it was fitted at.
            self.sphere_manager.clear_beta_offsets()
            self._load_spheremesh_template_for_gender(gender)
            self.update_smplmodel(update_radius=True, update_pose=True)
            self._load_matching_beta_offsets()
            self.theta, self.beta = user_theta, user_beta
            if tc.equal(user_beta, fit_beta):
                self.update_smplmodel(update_radius=True, update_pose=True)
            else:
                self._apply_current_beta()
            self._post_load_refresh()
        finally:
            QApplication.restoreOverrideCursor()

    def _on_beta_changed(self, beta):
        """Handle beta value changes from slider group"""
        self.beta = beta
        self._apply_current_beta()

    def _apply_current_beta(self):
        """Reshape the body and the spheres to self.beta.

        The beta offsets were fitted in the star pose, so under another pose the spheres are
        taken there, reshaped, and posed again.
        """
        user_theta, new_beta = self.theta, self.beta
        fit_theta = default_theta_tensor()
        if self.sphere_manager.has_beta_offsets_loaded() and not tc.equal(user_theta, fit_theta):
            # Unbound spheres (Add Sphere) are bound where they are shown, in the user's pose.
            for sphere_index, sphere in enumerate(self.sphere_manager.spheres):
                if sphere.get_parent_joint() is None:
                    self.sphere_manager.assign_parent_joint(sphere_index)
            # First to the star pose in the shape the spheres still have, then reshape. Rebuild
            # the rest skeleton only if it is another shape's: that re-derives the LBS weights.
            self.theta, self.beta = fit_theta, tc.tensor(self.sphere_manager.applied_beta)
            if not tc.equal(self.beta, self._rest_skeleton_beta):
                self.sphere_manager.rest_skeleton = None
            self.update_smplmodel(render=False)
            self.beta = new_beta
            self.sphere_manager.rest_skeleton = None
            self.update_smplmodel(render=False)
            self.theta = user_theta
        else:
            self.sphere_manager.rest_skeleton = None
        self.update_smplmodel()

    def _load_matching_beta_offsets(self):
        """Load the body model's beta offsets, unless they were made for another sphere count."""
        self.sphere_manager.load_beta_offsets_from_dir(
            str(beta_offsets_directory(self.gender)), require_every_sphere=True
        )

    def _on_theta_changed(self, theta):
        """Handle theta value changes from slider group"""
        self.theta = theta
        self.update_smplmodel(update_radius=False,update_pose=True)

    def _on_lbs_binding_toggled(self, enabled: bool):
        """Switch sphere FK between the rigid single-joint bind and LBS, and re-pose at once.

        The same call as a theta change with the same theta, so beta offsets, the heatmap,
        the InfoPanel and the render follow. Not an edit: the unsaved flag stays as it is.
        """
        self.sphere_manager.set_lbs_binding_enabled(enabled)
        self.sphere_manager.report_lbs_binding_status()
        self.update_smplmodel(update_radius=False, update_pose=True)

    def _on_opacity_changed(self, value):
        """Handle opacity slider changes"""
        opacity = value / 100.0
        self.opacity_label.setText(f"Spheremesh Opacity: {opacity:.2f}")
        if self.sphere_manager:
            self.sphere_manager.set_spheremesh_opacity(opacity)
            self.plotter.render()
    
    def _on_model_opacity_changed(self, value):
        """Handle model opacity slider changes (drives the SMPL mesh and every imported OBJ)"""
        opacity = value / 100.0
        self.model_opacity_label.setText(f"Model Opacity: {opacity:.2f}")
        if hasattr(self, 'mesh_actor') and self.mesh_actor is not None:
            self.mesh_actor.GetProperty().SetOpacity(opacity)
        for actor in getattr(self, '_imported_mesh_actors', []):
            actor.GetProperty().SetOpacity(opacity)
        self.plotter.render()

    def update_smplmodel(self, update_radius=True,update_pose=True, render=True):
        verts, joints, Rs, T = my_function_forward(self.smpl_model, self.beta, self.theta)
        rs_are_global = T is not None
        if Rs.shape[-1] == 4:
            Rs = Rs[..., :3, :3]
        # Update the mesh in the plotter
        verts_np = verts.detach().cpu().numpy()
        
        # Update mesh points in-place instead of recreating
        if hasattr(self, 'mesh_actor') and self.mesh_actor is not None:
            # Get the current mesh from the actor
            mesh = self.mesh_actor.GetMapper().GetInput()
            # Update the points
            mesh.points = verts_np
            # Mark as modified to trigger render update
            mesh.Modified()
            
            # Update skeleton in sphere manager
            self._update_skeleton(verts, joints, Rs, rs_are_global=rs_are_global, world_transforms=T)

            # CSV blendshapes when loaded (a no-op unless the betas changed), then FK.
            self.sphere_manager.apply_beta_offsets(self.beta, redraw=False)
            self.sphere_manager.update_sphere_positions(redraw=render)
            if update_radius:
                mesh_wrapped = pv.wrap(mesh)
                #self.sphere_manager.update_sphere_radius(mesh_wrapped)

            if render:
                self._refresh_heatmap_if_stale()
                self.plotter.render()

    def _load_conversion_script(self, module_name: str):
        """Import one of the scripts/ JSON-text converters by file path."""
        script_path = resource_path("scripts", f"{module_name}.py")
        spec = importlib.util.spec_from_file_location(module_name, script_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def _get_json_load_path_from_dialog(self, title: str):
        """Return a JSON file path ready for sphere_manager loading (supports .txt via conversion)."""
        data_dir = str(user_data_dir())
        filepath, _ = QFileDialog.getOpenFileName(
            self,
            title,
            data_dir,
            "SphereMesh files (*.json *.txt);;JSON files (*.json);;Text files (*.txt);;All files (*)",
        )
        if not filepath:
            return None, None
        return self._json_load_path_for(Path(filepath))

    def _json_load_path_for(self, path: Path):
        """(path for sphere_manager loading, temporary file to delete or None) for a .json or .txt."""
        if path.suffix.lower() == ".txt":
            txt2json_mod = self._load_conversion_script("txt2json")

            text = path.read_text(encoding="utf-8")
            payload = txt2json_mod.convert_text_to_json_payload(text)

            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".json", delete=False, encoding="utf-8"
            ) as tmp:
                json.dump(payload, tmp)
                tmp_path = tmp.name

            return tmp_path, tmp_path
        return str(path), None

    def _load_spheremesh_file(self, path) -> None:
        """Replace the sphere configuration with a tool .json or an engine .txt file."""
        load_path, temporary_path = self._json_load_path_for(Path(path))
        try:
            self.sphere_manager.load_from_json(load_path)
        finally:
            if temporary_path is not None:
                try:
                    os.unlink(temporary_path)
                except OSError:
                    pass

    def _post_load_refresh(self):
        mesh = None
        if hasattr(self, "mesh_actor") and self.mesh_actor is not None:
            mesh_vtk = self.mesh_actor.GetMapper().GetInput()
            if mesh_vtk is not None:
                mesh = pv.wrap(mesh_vtk)
        if mesh is not None:
            self.sphere_manager.initialize_radius_scaling_from_mesh(mesh)
        self.sphere_manager.report_lbs_binding_status()

    def load_topology_from_file(self):
        """Load topology from file and replace existing spheres/connections."""
        tmp_path = None
        try:
            load_path, tmp_path = self._get_json_load_path_from_dialog("Load Topology")
            if not load_path:
                return
            user_beta = self.beta
            try:
                # A file without bindings is bound where shown, against the betas 0 body.
                self.beta = default_beta_tensor()
                self._apply_current_beta()
                self.sphere_manager.load_from_json(load_path)
                self._post_load_refresh()
                # Pose the spheres in the shape the file has; the offsets start from there.
                self.beta = tc.tensor(self.sphere_manager.loaded_file_beta)
                self.sphere_manager.rest_skeleton = None
                self.update_smplmodel(render=False)
                self._load_matching_beta_offsets()
                if not self.sphere_manager.has_beta_offsets_loaded():
                    self._report(
                        "Load Topology",
                        "Beta offsets not loaded: they are for another sphere count.\n"
                        "The beta sliders will not reshape these spheres.",
                    )
            finally:
                self.beta = user_beta
                self._apply_current_beta()
        except Exception as e:
            QMessageBox.critical(self, "Load Topology", f"Failed to load file:\n{e}")
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def import_spheremesh_from_file(self):
        """Import another SphereMesh from file and append it to the current one."""
        tmp_path = None
        try:
            load_path, tmp_path = self._get_json_load_path_from_dialog("Import SphereMesh")
            if not load_path:
                return
            self.sphere_manager.append_from_json(load_path)
            self._post_load_refresh()

        except Exception as e:
            QMessageBox.critical(self, "Import SphereMesh", f"Failed to import file:\n{e}")
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def import_spheres_only_from_file(self):
        """Import spheres from file without importing any connections."""
        tmp_path = None
        try:
            load_path, tmp_path = self._get_json_load_path_from_dialog(
                "Import SphereMesh (no connections)"
            )
            if not load_path:
                return
            self.sphere_manager.append_spheres_only_from_json(load_path)
            self._post_load_refresh()
        except Exception as e:
            QMessageBox.critical(
                self,
                "Import SphereMesh (no connections)",
                f"Failed to import file:\n{e}",
            )
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def _save_data_dir(self) -> Path:
        """Directory holding the timestamped JSON archive of every save."""
        return user_data_dir()

    def _timestamped_save_stem(self) -> str:
        """Base name for this save that is not taken yet, e.g. ``save_01092026_1022``.

        Two saves within the same minute get a ``_2``, ``_3``… suffix, so an
        earlier archive is never overwritten.
        """
        data_dir = self._save_data_dir()
        base_stem = datetime.now().strftime("save_%d%m%Y_%H%M")
        stem = base_stem
        duplicate_index = 2
        while (data_dir / f"{stem}.json").exists():
            stem = f"{base_stem}_{duplicate_index}"
            duplicate_index += 1
        return stem

    def save_file(self) -> bool:
        """Archive the spheres as timestamped JSON and write a .txt the user names.

        Returns False when the user cancels the Save As dialog or the JSON could
        not be written, so callers know nothing was saved.
        """
        data_dir = self._save_data_dir()
        stem = self._timestamped_save_stem()

        # getSaveFileName asks for confirmation itself when an existing .txt is picked.
        selected_txt_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save SphereMesh As",
            str(data_dir / f"{stem}.txt"),
            "SphereMesh text files (*.txt);;All files (*)",
        )
        if not selected_txt_path:
            print("Save cancelled")
            return False

        txt_path = Path(selected_txt_path)
        if txt_path.suffix.lower() != ".txt":
            txt_path = txt_path.with_suffix(".txt")

        json_path = data_dir / f"{stem}.json"
        try:
            data_dir.mkdir(parents=True, exist_ok=True)
            self.sphere_manager.save_to_json(str(json_path))
        except (OSError, ValueError, TypeError) as e:
            QMessageBox.critical(
                self,
                "Save",
                f"Could not write the sphere configuration to:\n{json_path}\n{e}",
            )
            return False

        # The JSON is safely on disk from here on: a failing .txt is reported but
        # does not turn the save into a failure.
        try:
            json2txt_mod = self._load_conversion_script("json2txt")
            text = json2txt_mod.convert_json_to_text(
                input_path=json_path, title=SPHEREMESH_TXT_TITLE
            )
            txt_path.write_text(text, encoding="utf-8")
        except (OSError, ValueError, KeyError) as e:
            QMessageBox.warning(
                self,
                "Save",
                f"Saved {json_path.name}, but the text file could not be written:"
                f"\n{txt_path}\n{e}",
            )
            return True

        print(f"SphereMesh saved to {json_path} and {txt_path}")
        return True

    def load_beta_offsets_clicked(self):
        """Load all beta*.csv files from the offsets directory of the current body model."""
        data_dir = beta_offsets_directory(self.gender)
        if self.sphere_manager.get_sphere_count() == 0:
            QMessageBox.warning(
                self,
                "Load Beta Offsets",
                "No spheres are loaded yet.\n"
                "Place and save spheres first, then load beta offsets.",
            )
            return
        if not data_dir.is_dir():
            QMessageBox.warning(
                self,
                "Load Beta Offsets",
                f"Offsets directory not found:\n{data_dir}",
            )
            return

        self.sphere_manager.load_beta_offsets_from_dir(str(data_dir))
        if not np.array_equal(self.beta.numpy(), self.sphere_manager.applied_beta):
            self._apply_current_beta()
        loaded = self.sphere_manager.offsets_pos  # Dict[int, ndarray]
        if loaded:
            indices = sorted(loaded.keys())
            QMessageBox.information(
                self,
                "Load Beta Offsets",
                f"Loaded {len(indices)} beta offset mode(s): {indices}\n"
                f"for {self.sphere_manager.get_sphere_count()} spheres.\n\n"
                "Use the Beta Controls sliders to deform the sphere configuration.",
            )
        else:
            QMessageBox.warning(
                self,
                "Load Beta Offsets",
                f"No valid beta*.csv files found in:\n{str(data_dir)}",
            )

    def export_smpl_fbx(self):
        """Export current SMPL model to FBX with skeleton and vertex weights."""
        if not hasattr(self, "smpl_model") or self.smpl_model is None:
            QMessageBox.warning(self, "Export FBX", "No SMPL model loaded.")
            return
        verts, joints, Rs, _ = my_function_forward(self.smpl_model, self.beta, self.theta)
        Rs = Rs[..., :3, :3]
        verts_np = verts.detach().cpu().numpy()
        joints_np = joints.detach().cpu().numpy()
        faces = np.asarray(self.smpl_model.faces, dtype=np.int32)
        parents = np.asarray(self.smpl_model.parents, dtype=np.int32)
        joint_names = [JOINT_INDEX_TO_LABEL[i] for i in range(24)]
        weights_np = self.smpl_model.weights.cpu().numpy()

        filepath, _ = QFileDialog.getSaveFileName(
            self, "Export SMPL as FBX", "", "FBX (*.fbx)"
        )
        if not filepath:
            return
        success, message = export_smpl_to_fbx(
            filepath,
            verts_np,
            faces,
            joints_np,
            parents,
            joint_names,
            weights_np,
        )
        if success:
            QMessageBox.information(self, "Export FBX", message)
        else:
            QMessageBox.critical(self, "Export FBX", message)

    def export_smpl_obj(self):
        """Export current SMPL model mesh as OBJ (vertices and faces only)."""
        if not hasattr(self, "smpl_model") or self.smpl_model is None:
            QMessageBox.warning(self, "Export OBJ", "No SMPL model loaded.")
            return
        verts, _, Rs, _ = my_function_forward(self.smpl_model, self.beta, self.theta)
        Rs = Rs[..., :3, :3]
        verts_np = verts.detach().cpu().numpy()
        faces = np.asarray(self.smpl_model.faces, dtype=np.int32)

        filepath, _ = QFileDialog.getSaveFileName(
            self, "Export SMPL as OBJ", "", "OBJ (*.obj)"
        )
        if not filepath:
            return
        try:
            with open(filepath, "w") as f:
                for v in verts_np:
                    f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
                for face in faces:
                    # OBJ uses 1-based indices
                    f.write(f"f {face[0] + 1} {face[1] + 1} {face[2] + 1}\n")
            QMessageBox.information(
                self, "Export OBJ", f"Saved SMPL mesh to:\n{filepath}"
            )
        except OSError as e:
            QMessageBox.critical(
                self, "Export OBJ", f"Failed to write file:\n{e}"
            )

    def import_obj_clicked(self):
        """Pick an OBJ file in a modal dialog and render it in the scene."""
        default_dir = str(user_data_dir())
        dlg = ImportObjDialog(self, default_dir)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        options = dlg.get_options()
        if not options["path"]:
            return
        self._load_obj_into_scene(options)

    def _load_obj_into_scene(self, options):
        """Read an OBJ from disk and add it to the plotter, keeping the actor for toggling/removal."""
        path = options["path"]
        try:
            mesh = pv.read(path)
        except Exception as e:
            QMessageBox.critical(self, "Import OBJ", f"Failed to read OBJ file:\n{e}")
            return

        # An OBJ holding several named objects comes back as a MultiBlock.
        if isinstance(mesh, pv.MultiBlock):
            mesh = mesh.combine()
        if mesh is None or mesh.n_points == 0:
            QMessageBox.warning(self, "Import OBJ", f"No geometry found in:\n{path}")
            return

        # Center before scaling: scale() is about the origin, so the order keeps a centered mesh centered.
        if options["center"]:
            mesh.translate(-np.asarray(mesh.center, dtype=float), inplace=True)
        if options["scale"] != 1.0:
            mesh.scale(options["scale"], inplace=True)

        # Opacity is owned by the Model Opacity slider, so a new import matches what is on screen.
        actor = self.plotter.add_mesh(
            mesh,
            color=options["color"],
            opacity=self.model_opacity_slider.value() / 100.0,
            name=f"imported_obj_{len(self._imported_mesh_actors)}_{Path(path).stem}",
            reset_camera=False,
        )
        actor.SetVisibility(self.show_imported_action.isChecked())
        self._imported_mesh_actors.append(actor)
        self.clear_imported_action.setEnabled(True)

        # A newly added actor must honour clip planes that are already active.
        if self._clip_planes_vtk:
            self._apply_clip_planes_to_all_actors()
        self.plotter.render()

    def toggle_imported_meshes(self, visible: bool):
        """Toggle visibility of every OBJ brought in through the import dialog."""
        for actor in self._imported_mesh_actors:
            actor.SetVisibility(visible)
        self.plotter.render()

    def clear_imported_meshes_clicked(self):
        """Remove every imported OBJ from the scene."""
        count = len(self._imported_mesh_actors)
        if count == 0:
            return
        if not is_non_interactive():
            reply = QMessageBox.question(
                self,
                "Clear Imported Meshes",
                f"Remove {count} imported mesh{'es' if count != 1 else ''} from the scene?",
            )
            if reply != QMessageBox.StandardButton.Yes:
                return
        for actor in self._imported_mesh_actors:
            self.plotter.remove_actor(actor, reset_camera=False)
        self._imported_mesh_actors.clear()
        self.clear_imported_action.setEnabled(False)
        self.plotter.render()

    def add_sphere_clicked(self):
        if self.sphere_manager:
            self.sphere_manager.add_sphere()
            # The full refresh, not just the InfoPanel: a sphere in no connection counts in
            # the heatmap's distances.
            self.sphere_manager.update_sphere_information_callback()
            self.plotter.render()

    def reassign_all_parent_joints_clicked(self):
        """Toolbar: recompute parent joints/rest offsets for all spheres."""
        if not self.sphere_manager:
            return
        self.sphere_manager.reassign_parent_joints_all()
        self.sphere_manager.report_lbs_binding_status()
        self.info_panel.update_selected_info()
        self.plotter.render()

    def randomize_colors_clicked(self):
        """Toolbar: assign a random color to every sphere, cone and plane."""
        if not self.sphere_manager:
            return
        self.sphere_manager.randomize_colors()
        self.plotter.render()

    def class_colors_clicked(self):
        """Toolbar: spheres red, capsuloids blue, prysmoids violet."""
        if not self.sphere_manager:
            return
        self.sphere_manager.apply_class_colors()
        self.plotter.render()

    def check_x_symmetry_clicked(self):
        """Validate sphere/connectivity symmetry across X axis and show a report."""
        if not self.sphere_manager:
            return
        result = self.sphere_manager.check_x_symmetry(pos_tol=0.02, radius_tol=1e-4)
        issues = result["issues"]
        if result["ok"]:
            QMessageBox.information(
                self,
                "X Symmetry Check",
                "Configuration is symmetric across X axis within tolerance.",
            )
            return

        max_lines = 20
        shown = issues[:max_lines]
        extra = len(issues) - len(shown)
        text = "\n".join(f"- {line}" for line in shown)
        if extra > 0:
            text += f"\n- ... and {extra} more issue(s)"
        QMessageBox.warning(
            self,
            "X Symmetry Check",
            f"Found {len(issues)} symmetry issue(s):\n\n{text}",
        )

    def fit_spheres_clicked(self):
        """Run the geometric least-squares sphere fit against the current body surface."""
        if not self.sphere_manager or self.sphere_manager.get_sphere_count() == 0:
            self._report("Fit Spheres", "Load a sphere configuration first.")
            return
        mesh = None
        if getattr(self, "mesh_actor", None) is not None:
            mesh_vtk = self.mesh_actor.GetMapper().GetInput()
            if mesh_vtk is not None:
                mesh = pv.wrap(mesh_vtk)
        if mesh is None:
            self._report(
                "Fit Spheres", "No body mesh in the scene to fit against.",
                QMessageBox.Icon.Warning,
            )
            return

        dialog = FitSpheresDialog(self)
        if is_non_interactive():
            options = dialog.get_options()
        else:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            options = dialog.get_options()

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            info = self.sphere_manager.fit_spheres_to_mesh(mesh, **options)
        except RuntimeError as error:
            self._report("Fit Spheres", str(error), QMessageBox.Icon.Warning)
            return
        finally:
            QApplication.restoreOverrideCursor()

        if info is None:
            self._report(
                "Fit Spheres",
                "Nothing to fit: no body vertices fell inside the band. Try a larger band "
                "half-width.",
                QMessageBox.Icon.Warning,
            )
            return

        self.plotter.render()
        self._report("Fit Spheres", self._format_fit_report(info))

    @staticmethod
    def _format_fit_report(info: dict) -> str:
        """Fit report as plain text, led by the protrusion figure rather than by RMS.

        The negative-residual fraction comes first because it, not RMS, is what the fit is
        steered by. RMS is the symmetric squared error, and the protrusion penalty
        deliberately declines to minimise it: a sphere that stops poking through the surface
        scores worse on RMS than one that splits the difference. Both RMS columns are still
        shown, and they can move in opposite directions to each other as well, since the
        full metric also counts the tapered segments that already cover much of the body.
        """
        spheres_before = info["rms_spheres_before"] * 1000.0
        spheres_after = info["rms_spheres_after"] * 1000.0
        full_before = info["rms_full_before"] * 1000.0
        full_after = info["rms_full_after"] * 1000.0
        lines = [
            f"Fitted against {info['band_size'] - info['unassigned']} of "
            f"{info['mesh_size']} body vertices in {len(info['iterations'])} iteration(s).",
            "",
            f"Vertices the spheres poke through:  "
            f"{info['negative_fraction_before'] * 100:.1f}% -> "
            f"{info['negative_fraction_after'] * 100:.1f}%",
            f"Median gap to the surface        :  "
            f"{np.nanmedian(info['per_sphere']['median_residual']) * 1000:.2f} mm",
            "",
            f"RMS, spheres only :  {spheres_before:7.3f} -> {spheres_after:7.3f} mm",
            f"RMS, full metric  :  {full_before:7.3f} -> {full_after:7.3f} mm"
            + ("   (worse)" if full_after > full_before else ""),
            "",
            f"Centre displacement:  max {info['max_displacement'] * 1000:.2f} mm, "
            f"mean {info['mean_displacement'] * 1000:.2f} mm",
            f"Radius change      :  max |dr| {info['max_radius_change'] * 1000:.2f} mm, "
            f"mean dr {info['mean_radius_change'] * 1000:.2f} mm",
            f"Spheres at the offset cap: {info['iterations'][-1]['at_max_offset']}",
            f"Vertices outside every sphere's assign radius: {info['unassigned']}",
        ]
        if info["locked_skipped"]:
            lines.append(f"Locked spheres held fixed: {info['locked_skipped']}")
        if info["frozen_empty"]:
            lines.append(
                f"Spheres no vertex selected ({len(info['frozen_empty'])}): "
                f"{info['frozen_empty']}"
            )
        if info["frozen_sparse"]:
            lines.append(
                f"Spheres with fewer than 4 vertices ({len(info['frozen_sparse'])}): "
                f"{info['frozen_sparse']}"
            )
        if info["degenerate_points"]:
            lines.append(f"Degenerate vertices guarded: {info['degenerate_points']}")
        if info["rolled_back"]:
            lines.append(
                "\nStopped when the next reassignment would have raised the objective; "
                "that round was rolled back, so the result above is the best one found. "
                "A smaller maximum centre offset usually avoids it."
            )
        if not info["converged"] and not info["rolled_back"]:
            lines.append(
                "\nStopped at the iteration limit before the fit settled. Raise "
                "Max iterations for a tighter result."
            )
        if spheres_after > spheres_before and info["protrusion_weight"] > 1.0:
            lines.append(
                "\nSpheres-only RMS rose. That is expected with a protrusion penalty above "
                "1: RMS is the symmetric error, and it scores a sphere that splits the "
                "difference better than one that stays inside the surface. Read the "
                "protrusion percentage instead."
            )
        if full_after > full_before:
            lines.append(
                "\nThe full metric got worse. The spheres now protrude through regions the "
                "tapered segments covered; fitting the segments too is the next step."
            )
        return "\n".join(lines)

    def add_connection_clicked(self):
        if not self.sphere_manager:
            return
        n = self.sphere_manager.get_sphere_count()
        if n < 2:
            QMessageBox.information(self, "Connection", "Add at least two spheres first.")
            return
        dlg = AddConnectionDialog(self, n)
        if not dlg.exec():
            return
        indices = dlg.get_indices()
        self._add_connection_from_indices(indices)

    def _add_connection_from_indices(self, indices) -> None:
        """Add Connection… after its dialog: refuse distinctness or redundancy problems, else add."""
        if len(set(indices)) != len(indices):
            self._report("Connection", "Sphere indices must be distinct.", QMessageBox.Icon.Warning)
            return
        new_connection, refusal_reason = self.sphere_manager.add_connection_checked(tuple(indices))
        if new_connection is None:
            self._report(
                "Connection",
                f"Did not add {describe_sphere_indices(indices)}. {refusal_reason}",
                QMessageBox.Icon.Warning,
            )
            return
        if self._clip_planes_vtk:
            self._apply_clip_planes_to_all_actors()
        self.info_panel.update_selected_info()
        self.plotter.render()

    def remove_connection_clicked(self):
        if not self.sphere_manager:
            return
        if not self.sphere_manager.connections:
            QMessageBox.information(self, "Remove Connection", "No connections to remove.")
            return
        conns = [tuple(c.sphere_indices) for c in self.sphere_manager.connections]
        dlg = RemoveConnectionDialog(self, conns)
        if not dlg.exec():
            return
        selected = dlg.get_selected_connection()
        if selected is None:
            QMessageBox.information(self, "Remove Connection", "No connection selected.")
            return
        conn_obj = None
        for c in self.sphere_manager.connections:
            if tuple(c.sphere_indices) == tuple(selected):
                conn_obj = c
                break
        if conn_obj is None or not self.sphere_manager.delete_connection(conn_obj):
            QMessageBox.warning(self, "Remove Connection", "Could not remove selected connection.")
            return
        self.info_panel.update_selected_info()
        self.plotter.render()

    def divide_connection_clicked(self):
        """D key: split the picked cone or triangle with a new sphere."""
        if not self.sphere_manager:
            return
        selected_connection = self.sphere_manager.get_selected_connection()
        if selected_connection is None:
            return
        body_mesh = None
        if getattr(self, "mesh_actor", None) is not None:
            body_mesh_vtk = self.mesh_actor.GetMapper().GetInput()
            if body_mesh_vtk is not None:
                body_mesh = pv.wrap(body_mesh_vtk)
        description = self.sphere_manager.describe_connection(selected_connection)
        new_index = self.sphere_manager.divide_connection(selected_connection, body_mesh)
        if new_index is None:
            self._report(
                "Divide",
                f"Could not divide {description}: a new piece would be degenerate. "
                "Nothing was changed.",
                QMessageBox.Icon.Warning,
            )
            return
        if self._clip_planes_vtk:
            self._apply_clip_planes_to_all_actors()
        self.info_panel.update_selected_info()
        self.plotter.render()

    # --- Connection picking -------------------------------------------------
    # Sphere widgets claim (abort) every left press that lands on their sphere, at
    # priority 0.5. A press observer below them therefore only sees presses on empty
    # space or connections. Shift+click and Ctrl+click pause the widgets for one click:
    # Shift+click reaches cones and triangles hidden behind spheres, Ctrl+click collects
    # spheres for a new connection (and never selects a cone or triangle).
    # Every widget picks only its own sphere, and widgets of equal priority run in the
    # order they were added, so a plain press (left: move, right: scale) would go to the
    # lowest-index sphere anywhere along the ray. The press observer pauses every widget
    # but the frontmost sphere's for that one press.

    def _install_connection_picking(self):
        """Select a cone/triangle with a left click (no drag) in the 3D view."""
        self._connection_click_press_position = None
        self._connection_click_with_control = False
        self._suspended_sphere_widget_renderers = []
        # True from any Ctrl+press in the 3D view until Ctrl goes up; the release is seen
        # several times (once per widget on the propagation chain) and acts once.
        self._ctrl_sphere_selection_active = False
        self._create_connection_dialog_waits_for_mouse_release = False
        self._control_release_filter = _ControlReleaseFilter(self)
        application = QApplication.instance()
        application.installEventFilter(self._control_release_filter)
        # Switching to another program while Ctrl is held: Qt never delivers the release.
        application.applicationStateChanged.connect(self._on_application_state_changed)
        if self.plotter.iren is None:
            return
        self._connection_picker = vtk.vtkCellPicker()
        self._connection_picker.SetTolerance(CONNECTION_PICK_TOLERANCE)
        self._connection_picker.PickFromListOn()
        # Tolerance 0 picks exactly the drawn facets; it honours the clip planes, which the
        # sphere widgets' actors carry like every other actor.
        self._sphere_picker = vtk.vtkCellPicker()
        self._sphere_picker.SetTolerance(0.0)
        self._sphere_picker.PickFromListOn()
        render_window_interactor = self.plotter.iren.interactor
        render_window_interactor.AddObserver(
            "LeftButtonPressEvent", self._on_left_press_before_widgets, 1.0
        )
        render_window_interactor.AddObserver(
            "LeftButtonPressEvent", self._on_left_press_unclaimed, -1.0
        )
        render_window_interactor.AddObserver(
            "RightButtonPressEvent", self._on_right_press_before_widgets, 1.0
        )
        # No widget took the press: the style has it and will grab the release too.
        render_window_interactor.AddObserver(
            "RightButtonPressEvent", self._on_right_press_unclaimed, -1.0
        )
        # The interactor style grabs focus on press, so the release only reaches an
        # observer registered on the style; pyvista's add_observer does exactly that.
        # (Never for the right button: a style observer replaces the style's own handler,
        # and pyvista only re-calls it for the left button.)
        self.plotter.iren.add_observer(
            "LeftButtonReleaseEvent", self._on_left_release_after_unclaimed_press
        )
        # A press a widget took never reaches the style, so its release comes to the
        # interactor; the paused widgets are past this press and ignore the release.
        for release_event in ("LeftButtonReleaseEvent", "RightButtonReleaseEvent"):
            render_window_interactor.AddObserver(
                release_event, self._on_release_claimed_by_sphere_widget, 1.0
            )

    def _suspend_sphere_widgets(self, listening_sphere_index=None):
        """Stop the sphere widgets from claiming clicks, except listening_sphere_index's; they keep rendering."""
        self._restore_sphere_widgets()
        for sphere_index, sphere in enumerate(self.sphere_manager.spheres if self.sphere_manager else []):
            sphere_widget = sphere.widget
            if sphere_index == listening_sphere_index or sphere_widget is None or not sphere_widget.GetEnabled():
                continue
            self._suspended_sphere_widget_renderers.append(
                (sphere_widget, sphere_widget.GetCurrentRenderer())
            )
            sphere_widget.SetCurrentRenderer(None)

    def _restore_sphere_widgets(self):
        for sphere_widget, sphere_widget_renderer in self._suspended_sphere_widget_renderers:
            sphere_widget.SetCurrentRenderer(sphere_widget_renderer)
        self._suspended_sphere_widget_renderers = []

    def _on_left_press_before_widgets(self, render_window_interactor, _event):
        # Also recovers from a release that never arrived (e.g. focus lost mid-click).
        self._restore_sphere_widgets()
        self._connection_click_press_position = None
        # Ctrl wins over Shift, so Ctrl+Shift+click collects spheres too.
        self._connection_click_with_control = bool(render_window_interactor.GetControlKey())
        if self._connection_click_with_control:
            # Set at the press, so Ctrl going up before this button does still ends the set.
            self._ctrl_sphere_selection_active = True
        if self._connection_click_with_control or render_window_interactor.GetShiftKey():
            self._suspend_sphere_widgets()
        else:
            self._leave_only_frontmost_sphere_widget(render_window_interactor)

    def _on_right_press_before_widgets(self, render_window_interactor, _event):
        """A right press (drag scales a sphere): only the frontmost sphere under the cursor may take it."""
        self._restore_sphere_widgets()
        self._leave_only_frontmost_sphere_widget(render_window_interactor)

    def _leave_only_frontmost_sphere_widget(self, render_window_interactor):
        """Pause every sphere widget but the frontmost one under the press; all of them on empty pixels."""
        if self.sphere_manager is None:
            return
        display_x, display_y = render_window_interactor.GetEventPosition()
        frontmost_sphere_index = self._sphere_index_at_display_position(display_x, display_y)
        self._suspend_sphere_widgets(listening_sphere_index=frontmost_sphere_index)

    def _on_right_press_unclaimed(self, _render_window_interactor, _event):
        """No sphere took the right press (camera zoom): let every widget listen again."""
        self._restore_sphere_widgets()

    def _on_release_claimed_by_sphere_widget(self, _render_window_interactor, _event):
        """A sphere widget took the press and now the release: let every widget listen again."""
        self._restore_sphere_widgets()

    def _on_left_press_unclaimed(self, render_window_interactor, _event):
        self._connection_click_press_position = render_window_interactor.GetEventPosition()

    def _on_left_release_after_unclaimed_press(self, _interactor_style, _event):
        self._handle_unclaimed_click_release()
        # Ctrl went up while this button was down: the dialog would have taken the mouse
        # release and left the interactor style stuck mid-interaction, so it opens now.
        if self._create_connection_dialog_waits_for_mouse_release:
            self._create_connection_dialog_waits_for_mouse_release = False
            QTimer.singleShot(0, self._finish_ctrl_sphere_selection)

    def _handle_unclaimed_click_release(self):
        """A left click (no drag) that no sphere widget claimed: pick a sphere (Ctrl) or a connection."""
        self._restore_sphere_widgets()
        press_position = self._connection_click_press_position
        self._connection_click_press_position = None
        if press_position is None or self.sphere_manager is None:
            return
        release_x, release_y = self.plotter.iren.interactor.GetEventPosition()
        movement_x = release_x - press_position[0]
        movement_y = release_y - press_position[1]
        if movement_x * movement_x + movement_y * movement_y > CONNECTION_CLICK_MAX_MOVEMENT_PIXELS ** 2:
            return  # a camera drag, not a click
        if not self.plotter.renderer.IsInViewport(release_x, release_y):
            return  # a pane of Triple View that only shows
        if self._connection_click_with_control:
            self._toggle_sphere_at_display_position(release_x, release_y)
        else:
            self._select_connection_at_display_position(release_x, release_y)

    def _sphere_index_at_display_position(self, display_x, display_y) -> "int | None":
        """Index of the frontmost visible sphere under a display position, or None.

        vtkSphereWidget does not expose its actor; it is the renderer actor whose property
        is the widget's sphere property.
        """
        if not self.plotter.renderer.IsInViewport(display_x, display_y):
            return None  # a pane of Triple View that only shows
        sphere_index_by_property_address = {
            sphere.widget.GetSphereProperty().GetAddressAsString(""): sphere_index
            for sphere_index, sphere in enumerate(self.sphere_manager.spheres)
            if sphere.widget is not None and sphere.widget.GetEnabled()
        }
        sphere_index_by_actor_address = {}
        self._sphere_picker.InitializePickList()
        renderer_actors = self.plotter.renderer.GetActors()
        renderer_actors.InitTraversal()
        for _ in range(renderer_actors.GetNumberOfItems()):
            renderer_actor = renderer_actors.GetNextActor()
            sphere_index = sphere_index_by_property_address.get(
                renderer_actor.GetProperty().GetAddressAsString("")
            )
            if sphere_index is None or not renderer_actor.GetVisibility():
                continue
            sphere_index_by_actor_address[renderer_actor.GetAddressAsString("")] = sphere_index
            self._sphere_picker.AddPickList(renderer_actor)
        if not sphere_index_by_actor_address:
            return None
        if not self._sphere_picker.Pick(display_x, display_y, 0, self.plotter.renderer):
            return None
        return sphere_index_by_actor_address.get(self._sphere_picker.GetActor().GetAddressAsString(""))

    def _toggle_sphere_at_display_position(self, display_x, display_y):
        """Ctrl+click: add the sphere under the cursor to the new-connection set, or take it out."""
        sphere_index = self._sphere_index_at_display_position(display_x, display_y)
        if sphere_index is None:
            return  # Ctrl+click on empty space or a connection does nothing
        self.sphere_manager.toggle_pending_connection_sphere(sphere_index)
        self.info_panel.update_selected_info()
        self.setFocus()
        self.plotter.render()

    def _on_control_released(self):
        """Ctrl went up: ask about the collected spheres (deferred, outside the key event)."""
        if not self._ctrl_sphere_selection_active:
            return
        self._ctrl_sphere_selection_active = False
        if self._connection_click_press_position is not None:
            self._create_connection_dialog_waits_for_mouse_release = True
            return
        # Opening the modal inside the event filter would hold the key release back from
        # VTK until the dialog closes.
        QTimer.singleShot(0, self._finish_ctrl_sphere_selection)

    def _on_application_state_changed(self, application_state):
        """Another program took focus: a Ctrl or mouse release in progress will not arrive."""
        if application_state != Qt.ApplicationState.ApplicationActive:
            self._abort_ctrl_sphere_selection()

    def _abort_ctrl_sphere_selection(self):
        """The window lost focus during a Ctrl+click set; its release will never arrive. Drop the set.

        That covers Ctrl still held, and Ctrl already up with the dialog waiting for a mouse
        release. The press in progress is forgotten too: the interactor style keeps the mouse
        focus until some release arrives, so the next press only reaches the style and its
        release would otherwise be taken as the end of the old Ctrl+click.
        """
        if not (self._ctrl_sphere_selection_active or self._create_connection_dialog_waits_for_mouse_release):
            return
        self._ctrl_sphere_selection_active = False
        self._create_connection_dialog_waits_for_mouse_release = False
        self._connection_click_press_position = None
        self._restore_sphere_widgets()
        if self.sphere_manager is None:
            return
        self.sphere_manager.clear_pending_connection_spheres()
        self.info_panel.update_selected_info()
        self.plotter.render()

    def _finish_ctrl_sphere_selection(self):
        """After Ctrl went up: with 2 or 3 spheres collected, preview the connection and ask."""
        sphere_manager = self.sphere_manager
        if sphere_manager is None:
            return
        pending_indices = sphere_manager.get_pending_connection_sphere_indices()
        if len(pending_indices) < 2:
            sphere_manager.clear_pending_connection_spheres()
            self.info_panel.update_selected_info()
            self.plotter.render()
            return
        candidate = sphere_manager.prepare_connection_candidate(pending_indices, with_mirror=True, show_preview=True)

        def _on_mirror_toggled(mirror_visible):
            sphere_manager.set_candidate_mirror_preview_visible(candidate, mirror_visible)
            self.plotter.render()

        dialog = CreateConnectionDialog(
            self,
            candidate,
            mirror_checked=self.checkbox_mirror_edits.isChecked(),
            on_mirror_toggled=_on_mirror_toggled,
        )
        sphere_manager.set_candidate_mirror_preview_visible(candidate, dialog.include_mirror())
        self.plotter.render()
        if self._exec_create_connection_dialog(dialog):
            sphere_manager.commit_connection_candidate(candidate, include_mirror=dialog.include_mirror())
        else:
            sphere_manager.discard_connection_candidate(candidate)
        # A child of the window: without this every dialog, its candidate and closure live on.
        dialog.deleteLater()
        if self._clip_planes_vtk:
            self._apply_clip_planes_to_all_actors()
        self.info_panel.update_selected_info()
        self.setFocus()
        self.plotter.render()

    def _exec_create_connection_dialog(self, dialog: CreateConnectionDialog) -> bool:
        """Run the create-connection dialog; True means Create. Non-interactive runs take Create when enabled."""
        if is_non_interactive():
            print(f"[Create connection] {dialog.question_label.text()} (non-interactive: default button)")
            return dialog.create_button.isEnabled()
        return dialog.exec() == QDialog.DialogCode.Accepted

    def _select_connection_at_display_position(self, display_x, display_y):
        """Select the connection under a display position; a miss clears a selected one."""
        pick_targets = self.sphere_manager.get_connection_pick_targets()
        picked_connection = None
        if pick_targets:
            self._connection_picker.InitializePickList()
            for pickable_actor, _ in pick_targets:
                self._connection_picker.AddPickList(pickable_actor)
            if self._connection_picker.Pick(display_x, display_y, 0, self.plotter.renderer):
                picked_actor = self._connection_picker.GetActor()
                for pickable_actor, connection in pick_targets:
                    if pickable_actor is picked_actor:
                        picked_connection = connection
                        break
        if picked_connection is None:
            if self.sphere_manager.get_selected_connection() is None:
                return  # an empty click keeps the sphere selection, as before
            self.sphere_manager.clear_connection_selection()
        else:
            self.sphere_manager.select_connection(picked_connection)
        self.setFocus()
        self.plotter.render()

    def _handle_grow_clicked(self, sphere_index):
        """Called when InfoPanel Grow button is clicked for a sphere; passes SMPL mesh and sphere index to manager."""
        if not self.sphere_manager:
            return
        mesh = None
        if hasattr(self, 'mesh_actor') and self.mesh_actor is not None:
            mesh_vtk = self.mesh_actor.GetMapper().GetInput()
            if mesh_vtk is not None:
                mesh = pv.wrap(mesh_vtk)
        self.sphere_manager.grow_sphere(mesh, sphere_index)
        self.plotter.render()

    def _move_sphere_to_closest_joint(self, sphere_index):
        """Move the given sphere in the selected group to the closest SMPL joint position."""
        if not self.sphere_manager or not hasattr(self, "smpl_model") or self.smpl_model is None:
            return
        data = self.sphere_manager.get_selected_sphere_display_data()
        if not data or sphere_index >= data["num_slots"]:
            return
        _, joints, Rs, _ = my_function_forward(self.smpl_model, self.beta, self.theta)
        Rs = Rs[..., :3, :3]
        joints_np = joints.detach().cpu().numpy()
        gidx = data["endpoint_indices"][sphere_index]
        center = np.array(data["centers"][sphere_index], dtype=np.float64)
        distances = np.linalg.norm(joints_np - center, axis=1)
        j = int(np.argmin(distances))
        joint_pos = joints_np[j].tolist()
        self.sphere_manager.set_sphere_center_global(gidx, joint_pos)
        self.info_panel.update_selected_info()
        self.plotter.render()

    def _move_sphere_to_closest_bone(self, sphere_index):
        """Move the given sphere in the selected group to the closest point on a SMPL bone.

        A bone is the segment between a joint and its parent joint. The sphere center is
        snapped to the nearest point along any such segment (clamped to the endpoints), so
        it lands on the skeleton's tube/line rather than only on a joint.
        """
        if not self.sphere_manager or not hasattr(self, "smpl_model") or self.smpl_model is None:
            return
        data = self.sphere_manager.get_selected_sphere_display_data()
        if not data or sphere_index >= data["num_slots"]:
            return
        _, joints, _, _ = my_function_forward(self.smpl_model, self.beta, self.theta)
        joints_np = joints.detach().cpu().numpy()
        kintree = np.asarray(self.smpl_model.parents, dtype=np.int64).reshape(-1)
        gidx = data["endpoint_indices"][sphere_index]
        center = np.array(data["centers"][sphere_index], dtype=np.float64)

        closest_point = None
        closest_distance = None
        for child_index in range(1, len(kintree)):
            parent_index = int(kintree[child_index])
            if parent_index < 0 or parent_index >= len(joints_np) or child_index >= len(joints_np):
                continue
            parent_pos = joints_np[parent_index].astype(np.float64)
            child_pos = joints_np[child_index].astype(np.float64)
            bone_vector = child_pos - parent_pos
            bone_length_sq = float(np.dot(bone_vector, bone_vector))
            if bone_length_sq == 0.0:
                point_on_bone = parent_pos
            else:
                projection_fraction = float(np.dot(center - parent_pos, bone_vector) / bone_length_sq)
                projection_fraction = min(1.0, max(0.0, projection_fraction))
                point_on_bone = parent_pos + projection_fraction * bone_vector
            distance = float(np.linalg.norm(point_on_bone - center))
            if closest_distance is None or distance < closest_distance:
                closest_distance = distance
                closest_point = point_on_bone

        if closest_point is None:
            return
        self.sphere_manager.set_sphere_center_global(gidx, closest_point.tolist())
        self.info_panel.update_selected_info()
        self.plotter.render()

    def toggle_smpl_model(self, state):
        """Toggle SMPL model visibility"""
        if hasattr(self, 'mesh_actor') and self.mesh_actor is not None:
            if state == Qt.CheckState.Checked.value:
                # Show the mesh
                self.mesh_actor.SetVisibility(True)
            else:
                # Hide the mesh
                self.mesh_actor.SetVisibility(False)
            
            self.plotter.render()
    
    def _on_triple_view_toggled(self, enabled: bool):
        """View > Triple View: the same body three times (overlay, sphere mesh, heatmap).

        Switching on shows the sphere mesh opaque over the body in the left pane; switching
        off puts those controls back, except any the user has changed in the meantime.
        """
        if enabled:
            controls = (
                (self.checkbox_show_model.setChecked, self.checkbox_show_model.isChecked, True),
                (self.checkbox_show_spheremeshes.setChecked, self.checkbox_show_spheremeshes.isChecked, True),
                (self.checkbox_show_sphere_widgets.setChecked, self.checkbox_show_sphere_widgets.isChecked, True),
                (self.checkbox_show_heatmap.setChecked, self.checkbox_show_heatmap.isChecked, False),
                (self.opacity_slider.setValue, self.opacity_slider.value, self.opacity_slider.maximum()),
            )
            self._controls_before_triple_view = [
                (setter, getter, getter(), value) for setter, getter, value in controls
            ]
            for setter, _getter, value in controls:
                setter(value)
            # The panel would cover the heatmap pane.
            self._info_panel_hidden_before_triple_view = self.info_panel.isHidden()
            self.info_panel.hide()
            self.triple_view.enable()
        else:
            self.triple_view.disable()
            for setter, getter, value_before, value_set in self._controls_before_triple_view:
                if getter() == value_set:
                    setter(value_before)
            self._controls_before_triple_view = []
            self.info_panel.setHidden(self._info_panel_hidden_before_triple_view)
        self.plotter.render()

    def toggle_spheremeshes(self, state):
        """Toggle spheremesh rendering"""
        if not self.sphere_manager:
            return
        visible = state == Qt.CheckState.Checked.value
        self.sphere_manager.set_spheremesh_visibility(visible)
        self.plotter.render()

    def toggle_heatmap(self, state):
        """Toggle per-vertex heatmap on SMPL mesh (triggers sphere_manager)."""
        if not self.sphere_manager:
            return
        visible = state == Qt.CheckState.Checked.value
        self._on_show_heatmap(visible)
        self.plotter.render()

    def toggle_sphere_widgets(self, state):
        """Toggle visibility of sphere widgets (draggable spheres)."""
        if not self.sphere_manager:
            return
        visible = state == Qt.CheckState.Checked.value
        self.sphere_manager.set_sphere_widget_visibility(visible)
        self.plotter.render()

    def toggle_mirror_edits(self, state):
        """Toggle mirroring of manual sphere edits to X-axis twin."""
        if not self.sphere_manager:
            return
        enabled = state == Qt.CheckState.Checked.value
        self.sphere_manager.set_mirror_edits_enabled(enabled)

    def toggle_skeleton(self, state):
        """Toggle SMPL skeleton visibility (bones + joints)."""
        visible = state == Qt.CheckState.Checked.value
        if visible:
            self._skeleton_visible = True
            self._rebuild_skeleton_actors()
        else:
            self._set_skeleton_visibility(False)
        self.plotter.render()

    def _inflate_radius_value(self):
        return self.inflate_slider.value() / 100.0

    def _on_inflate_value_changed(self, value):
        scale = value / 100.0
        self.inflate_label.setText(f"Inflate scale: {scale:.2f}x")
        if not self.sphere_manager:
            return
        if self.checkbox_inflate.isChecked():
            self.sphere_manager.set_uniform_radius_override(True, scale, mode="scale")
            self.plotter.render()

    def toggle_inflate(self, state):
        """Temporarily scale all sphere radii by inflate factor; restore on uncheck."""
        if not self.sphere_manager:
            return
        active = state == Qt.CheckState.Checked.value
        if active and self.checkbox_uniform_radius_preview.isChecked():
            self.checkbox_uniform_radius_preview.blockSignals(True)
            self.checkbox_uniform_radius_preview.setChecked(False)
            self.checkbox_uniform_radius_preview.blockSignals(False)
        self.sphere_manager.set_uniform_radius_override(
            active, self._inflate_radius_value(), mode="scale"
        )
        self.plotter.render()

    def toggle_uniform_radius_preview(self, state):
        """Temporarily force all sphere radii to 0.01; restore on uncheck."""
        if not self.sphere_manager:
            return
        active = state == Qt.CheckState.Checked.value
        if active and self.checkbox_inflate.isChecked():
            self.checkbox_inflate.blockSignals(True)
            self.checkbox_inflate.setChecked(False)
            self.checkbox_inflate.blockSignals(False)
        self.sphere_manager.set_uniform_radius_override(active, 0.01, mode="absolute")
        self.plotter.render()

    def _on_show_heatmap(self, visible):
        """Colour the SMPL mesh by its signed distance to the sphere-mesh, or restore it.

        Styled like SMFitting's DistanceHeatmapSurface: flat 5 mm bands over +-20 mm, cool
        inside and warm outside, dark grey above +20 mm, with a "d [mm]" legend and a count
        of the grey vertices. The colours stay current through _refresh_heatmap_if_stale.
        """
        if not hasattr(self, 'mesh_actor') or self.mesh_actor is None:
            return
        mapper = self.mesh_actor.GetMapper()
        body_property = self.mesh_actor.GetProperty()
        heatmap_title = "d [mm]"
        self._heatmap_visible = bool(visible)
        if visible:
            if self._body_lighting_before_heatmap is None:
                self._body_lighting_before_heatmap = (
                    body_property.GetAmbient(), body_property.GetDiffuse(), body_property.GetSpecular()
                )
            self._heatmap_fingerprint = None
            self._refresh_heatmap_if_stale()
            _style_heatmap_actor(self.mesh_actor)

            # Use plotter's remove_scalar_bar so internal state is cleared (fixes re-add on 3rd click)
            if heatmap_title in self.plotter.scalar_bars:
                self.plotter.remove_scalar_bar(title=heatmap_title, render=False)
            band_edge_count = 2 * int(round(HEATMAP_DISTANCE_LIMIT_MM / HEATMAP_BAND_WIDTH_MM)) + 1
            self.heatmap_scalar_bar_actor = self.plotter.add_scalar_bar(
                title=heatmap_title,
                mapper=mapper,
                position_x=0.02,
                position_y=0.5,
                height=0.45,
                # The grey swatch alone, like SMFitting's grey cap; the count line below
                # says what it means, and a label here would be cut by the window edge.
                above_label="",
                vertical=True,
                n_labels=band_edge_count,
                fmt="%+.0f",
            )
        else:
            if heatmap_title in self.plotter.scalar_bars:
                self.plotter.remove_scalar_bar(title=heatmap_title, render=False)
            self.plotter.remove_actor(HEATMAP_CUTOFF_TEXT_NAME, render=False)
            self.heatmap_scalar_bar_actor = None
            self._heatmap_fingerprint = None
            mapper.ScalarVisibilityOff()
            if self._body_lighting_before_heatmap is not None:
                ambient, diffuse, specular = self._body_lighting_before_heatmap
                body_property.SetAmbient(ambient)
                body_property.SetDiffuse(diffuse)
                body_property.SetSpecular(specular)
                self._body_lighting_before_heatmap = None
        self.plotter.render()

    def _refresh_heatmap_if_stale(self):
        """Recompute the heatmap colours when the spheres, connections or body changed since.

        Runs after every sphere-manager refresh and every pose/shape change; a selection
        click changes nothing the distances depend on, so it costs only the fingerprint.
        """
        if not self._heatmap_visible or getattr(self, 'mesh_actor', None) is None:
            return
        body_mesh = pv.wrap(self.mesh_actor.GetMapper().GetInput())
        fingerprint = (
            self.sphere_manager.geometry_fingerprint(),
            hash(np.asarray(body_mesh.points).tobytes()),
        )
        if fingerprint == self._heatmap_fingerprint:
            return
        self._heatmap_fingerprint = fingerprint

        distances_mm = 1000.0 * self.sphere_manager.get_heatmap(body_mesh)
        body_mesh.point_data[HEATMAP_SCALARS_NAME] = distances_mm
        body_mesh.Modified()
        cutoff_count = int(np.count_nonzero(distances_mm > HEATMAP_DISTANCE_LIMIT_MM))
        self.plotter.add_text(
            f"dark grey: {cutoff_count} of {len(distances_mm)} vertices "
            f"with d > +{HEATMAP_DISTANCE_LIMIT_MM:.0f} mm",
            position=(0.02, 0.46),
            viewport=True,
            font_size=9,
            name=HEATMAP_CUTOFF_TEXT_NAME,
            render=False,
        )

    def toggle_grid(self):
        # Toggle grid visibility
        pass

    def keyPressEvent(self, event: QKeyEvent):
        """Handle keyboard events for sphere navigation"""
        if event.key() == Qt.Key.Key_Q:
            self.select_previous_sphere()
        elif event.key() == Qt.Key.Key_E:
            self.select_next_sphere()
        else:
            super().keyPressEvent(event)
    
    def select_previous_sphere(self):
        if not self.sphere_manager or self.sphere_manager.get_sphere_count() == 0:
            return
        self.sphere_manager.select_previous_sphere()
        self.info_panel.update_selected_info()
        self.plotter.render()

    def select_next_sphere(self):
        if not self.sphere_manager or self.sphere_manager.get_sphere_count() == 0:
            return
        self.sphere_manager.select_next_sphere()
        self.info_panel.update_selected_info()
        self.plotter.render()

