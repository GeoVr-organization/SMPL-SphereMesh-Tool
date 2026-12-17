"""
SphereManager: flat list of ManagedSphere + SphereConnection objects.

SphereManager: spheres, connections, selection, load/save, FK.
ManagedSphere: per-sphere widget and kinematic data.
SphereConnection: connectors + capsuloid / prysmoid actors (src/sphere_mesh.py).
"""
from __future__ import annotations

import colorsys
import csv
import glob
import itertools
import json
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.managed_sphere import ManagedSphere
from src.sphere_connection import SphereConnection
from src.sphere_fit import optimize_spheres, select_band

from src.utils import measure_time

JSON_VERSION = 2

# "Class Colors" scheme: one color per primitive kind, the primitiveColors of SMFitting's
# views (PlotlyView.py, SphereMeshView.py). The tool starts in this scheme.
SPHERE_CLASS_COLOR = "#ee380a"      # red: spheres
CAPSULOID_CLASS_COLOR = "#2f76b9"   # blue: capsuloids (cones between 2 spheres)
PRYSMOID_CLASS_COLOR = "#9545d6"    # violet: prysmoids (slabs between 3 spheres)

# LBS binding: each sphere follows a blend of up to 4 joints, averaged from the SMPL skin
# weights of its nearest rest-pose vertices (spheremesh_lbs_binding_brief.md). Same values as
# the ClothSimulator26 engine, so the tool previews what the engine does.
LBS_NEIGHBOUR_COUNT = 20          # rest vertices averaged per sphere
LBS_DISTANCE_SOFTEN = 0.1         # inverse-distance softening, as a fraction of the sphere's base radius
LBS_MAX_JOINTS = 4                # joints kept per sphere, as SMPL keeps per vertex
LBS_MIN_BLEND_DETERMINANT = 0.05  # |det of the blended rotation| floor; below it the sphere stays rigid
LBS_INVERSE_ITERATIONS = 8        # posed-edit rounds of solve-rest-centre / re-derive-weights
# Each SMPL joint's X-mirror image: left and right swap, the midline joints map to themselves.
MIRRORED_SMPL_JOINT = (0, 2, 1, 3, 5, 4, 6, 8, 7, 9, 11, 10, 12, 14, 13, 15, 17, 16, 19, 18, 21, 20, 23, 22)
# Joint positions (m) and rotation entries closer than this to the rest skeleton's count as
# the rest pose, where binding keeps its original rest-frame code path.
REST_POSE_TOLERANCE = 1e-9

# ---------------------------------------------------------------------------
# Beta-offset constants
# ---------------------------------------------------------------------------
_MIN_RADIUS_BETA: float = 1e-4
_BETA_CSV_REQUIRED: set = {"sphere_id", "dx", "dy", "dz", "dr"}

# Largest sphere set a Ctrl+click selection collects: a triangle has 3 spheres.
MAX_CONNECTION_SPHERES = 3
# Metres between a sphere's X-mirror image and its twin's centre; the same default as the
# mirror edits and check_x_symmetry.
MIRROR_TWIN_TOLERANCE = 0.02


def describe_sphere_indices(sphere_indices) -> str:
    """Short label such as 'cone (3, 7)' or 'triangle (1, 3, 4)'."""
    kind = "cone" if len(sphere_indices) == 2 else "triangle"
    return f"{kind} ({', '.join(str(int(i)) for i in sphere_indices)})"


@dataclass
class ConnectionCandidate:
    """A cone or triangle checked and built but not yet registered (see prepare_connection_candidate).

    `connection` is None when the candidate is blocked: an existing connection already covers
    it, or its geometry cannot be built. The mirror fields describe the X-mirrored connection
    on the twin spheres, when there is one.
    """
    sphere_indices: Tuple[int, ...]
    connection: Optional[SphereConnection] = None
    covering_connection: Optional[SphereConnection] = None
    invalid_indices: bool = False
    build_failed: bool = False
    connections_to_remove: List[SphereConnection] = field(default_factory=list)
    mirror_sphere_indices: Optional[Tuple[int, ...]] = None
    mirror_connection: Optional[SphereConnection] = None
    mirror_covering_connection: Optional[SphereConnection] = None
    mirror_connections_to_remove: List[SphereConnection] = field(default_factory=list)
    # Spheres with no X twin within MIRROR_TWIN_TOLERANCE, when that is why there is no mirror
    # (often an asymmetric pose: twins are looked up at the posed centres).
    spheres_without_mirror_twin: List[int] = field(default_factory=list)

    def blocking_reason(self) -> Optional[str]:
        """Why the connection cannot be created, or None when it can."""
        if self.invalid_indices:
            return "A connection needs 2 or 3 different spheres that exist."
        if self.covering_connection is not None:
            covering_indices = self.covering_connection.sphere_indices
            if len(covering_indices) == len(self.sphere_indices):
                return f"It already exists: {describe_sphere_indices(covering_indices)}."
            return (
                f"{describe_sphere_indices(covering_indices).capitalize()} already contains "
                "this cone as an edge."
            )
        if self.build_failed:
            return "Two of these spheres have the same centre, so no shape can be built."
        return None


def _trim_center_xyz_3decimals(center) -> list[float]:
    """Round sphere center x,y,z to three digits after the decimal when loading saves."""
    c = center
    return [round(float(c[0]), 3), round(float(c[1]), 3), round(float(c[2]), 3)]


class SphereManager:
    def __init__(self, plotter, sphere_information_callback):
        self.plotter = plotter
        self.spheres: List[ManagedSphere] = []
        self.connections: List[SphereConnection] = []
        self.selected_sphere_index: Optional[int] = None
        # Cone or triangle picked in the 3D view. Exclusive with selected_sphere_index.
        # Stored as the object, not its indices: duplicate connections exist.
        self.selected_connection: Optional[SphereConnection] = None
        # Spheres collected with Ctrl+click for a new connection, in click order. Stored as
        # objects so a deletion or a load can't leave the set pointing at other spheres.
        self._pending_connection_spheres: List[ManagedSphere] = []

        self.update_sphere_information_callback = sphere_information_callback
        self.spheremesh_visible = False
        self.sphere_widgets_visible = True
        self.spheremesh_opacity = 0.5
        self.spheremesh_toggle_callback = None
        # Called with every VTK actor a connection creates after load (lazy spheremesh
        # actors, re-indexed connectors), so MainWindow can give it the active clip planes.
        self.actor_created_callback = None
        self.skeleton = None
        self.rest_skeleton = None
        self.skinning_weights = None   # (N_verts, N_joints) float array from SMPL model
        self.rest_mesh_points = None   # (N_verts, 3) float array at rest pose
        self._dominant_joint_per_vertex: Optional[np.ndarray] = None  # (N_verts,) argmax of skinning_weights
        # Rigid single-joint FK when False. MainWindow syncs it from the Theta Controls
        # checkbox (on by default); a bare manager, as headless scripts build it, stays rigid.
        self.lbs_binding_enabled = False
        self._lbs_missing_transforms_reported = False
        self.lock_button_callback = None
        self.refocus_callback = None

        # True when spheres/connections were edited since the last save or load.
        # Pose/shape driven updates (FK, beta offsets, previews) do not set this.
        self.has_unsaved_changes = False

        self.normal_color = "lightblue"
        self.selected_color = "cyan"
        self.locked_color = "yellow"
        self.locked_selected_color = "orange"
        # "default", "random" or "class". Spheres and connections created later follow it.
        self.color_scheme = "class"

        self._uniform_radius_override_active = False
        self._uniform_radius_value = 1.0
        self._uniform_radius_mode = "scale"
        self._pre_uniform_radius_by_index: Dict[int, float] = {}
        self._mirror_edits_enabled = True
        self._is_mirroring_update = False

        # ---------------------------------------------------------------------------
        # Beta-offset state (populated by load_beta_offsets_from_dir)
        #
        # offsets_pos : Dict[int, np.ndarray]  beta_index -> (N, 3)
        # offsets_r   : Dict[int, np.ndarray]  beta_index -> (N,)
        #
        # The key is the numeric index parsed from the filename (e.g. beta3.csv -> 3),
        # so each CSV maps exactly to the SMPL beta slider with the same index.
        # _applied_offset_* is what the offsets currently add to each sphere, applied_beta the
        # betas that amount belongs to.
        # ---------------------------------------------------------------------------
        self.offsets_pos: Dict[int, np.ndarray] = {}   # beta_index -> (N, 3)
        self.offsets_r:   Dict[int, np.ndarray] = {}   # beta_index -> (N,)
        self._applied_offset_pos: Optional[np.ndarray] = None  # (N, 3)
        self._applied_offset_r:   Optional[np.ndarray] = None  # (N,)
        self.applied_beta = np.zeros(10, dtype=np.float64)
        # The betas the loaded file's spheres were saved with (0 if it does not say).
        self.loaded_file_beta = np.zeros(10, dtype=np.float64)

    def _compute_touch_radius_and_nearest_vertex(self, sphere: ManagedSphere, mesh_points):
        """Compute touch radius from the globally closest SMPL vertex."""
        if mesh_points is None or len(mesh_points) == 0:
            return None, None
        center = sphere.get_center()
        deltas = mesh_points - center
        distances = np.linalg.norm(deltas, axis=1)
        nearest_idx = int(np.argmin(distances))
        radius = float(distances[nearest_idx])
        return radius, nearest_idx

    def initialize_radius_scaling_from_mesh(self, mesh):
        """Initialize missing rest_radius/nearest_vertex_index for loaded or new spheres."""
        if mesh is None:
            return
        mesh_points = np.asarray(mesh.points)
        if mesh_points.size == 0:
            return
        for sp in self.spheres:
            touch_radius, nearest_idx = self._compute_touch_radius_and_nearest_vertex(sp, mesh_points)
            if touch_radius is None:
                continue
            if sp.get_nearest_vertex_index() is None:
                sp.set_nearest_vertex_index(nearest_idx)
            if sp.get_rest_radius() is None and touch_radius > 1e-12:
                sp.set_rest_radius(float(sp.get_radius()) / touch_radius)

    def update_sphere_radius(self, mesh):
        """Update all sphere radii based on current SMPL mesh and each sphere rest_radius factor."""
        if mesh is None:
            return
        if self._uniform_radius_override_active:
            return
        mesh_points = np.asarray(mesh.points)
        if mesh_points.size == 0:
            return

        changed = False
        for sp in self.spheres:
            touch_radius, nearest_idx = self._compute_touch_radius_and_nearest_vertex(sp, mesh_points)
            if touch_radius is None or touch_radius <= 1e-12:
                continue
            sp.set_nearest_vertex_index(nearest_idx)
            rest_radius = sp.get_rest_radius()
            if rest_radius is None:
                rest_radius = float(sp.get_radius()) / touch_radius
                sp.set_rest_radius(rest_radius)
            sp.set_radius_force(rest_radius * touch_radius)
            changed = True

        if changed:
            for c in self.connections:
                c.update_mesh()
            self.update_sphere_information_callback()

    def mark_unsaved_changes(self) -> None:
        """Record that the sphere configuration diverged from the last saved/loaded file."""
        self.has_unsaved_changes = True

    def clear_unsaved_changes(self) -> None:
        """Record that the sphere configuration matches the last saved/loaded file."""
        self.has_unsaved_changes = False

    def set_spheremesh_toggle_callback(self, callback):
        self.spheremesh_toggle_callback = callback

    def notify_actor_created(self, actor) -> None:
        """Pass an actor a connection just added to the plotter on to actor_created_callback."""
        if self.actor_created_callback is not None:
            self.actor_created_callback(actor)

    def set_lock_button_callback(self, callback):
        self.lock_button_callback = callback

    def set_refocus_callback(self, callback):
        self.refocus_callback = callback

    def set_skinning_weights(self, weights) -> None:
        """Store SMPL LBS weights (N_verts × N_joints float64 array)."""
        self.skinning_weights = np.asarray(weights, dtype=np.float64)
        self._dominant_joint_per_vertex = np.argmax(self.skinning_weights, axis=1)
        self.invalidate_lbs_joint_weights()

    def set_rest_mesh_points(self, points) -> None:
        """Store SMPL rest-pose vertex positions (N_verts × 3 float64 array).

        Called whenever the rest skeleton is rebuilt (every beta change, a gender switch,
        startup), so it also drops every sphere's LBS joint weights: they are derived from
        these points and are re-derived at the new shape on the next LBS pose.
        """
        self.rest_mesh_points = np.asarray(points, dtype=np.float64)
        self.invalidate_lbs_joint_weights()

    def set_lbs_binding_enabled(self, enabled: bool) -> None:
        """Pose spheres with LBS (True) or with the rigid single-joint FK (False)."""
        self.lbs_binding_enabled = bool(enabled)
        mode_description = "LBS, up to 4 joints per sphere" if self.lbs_binding_enabled else "rigid, parent joint only"
        print(f"[lbs] sphere binding: {mode_description}")

    def invalidate_lbs_joint_weights(self) -> None:
        """Drop every sphere's derived LBS joint weights so the next LBS pose derives them again.

        Hand-set weights stay (ManagedSphere.set_lbs_joint_weights ignores them).
        """
        for sphere in self.spheres:
            sphere.set_lbs_joint_weights(None)

    def set_spheremesh_opacity(self, opacity):
        self.spheremesh_opacity = opacity
        for s in self.spheres:
            s.set_opacity(opacity)
        for c in self.connections:
            c.set_opacity(opacity)

    def set_spheremesh_visibility(self, visible):
        self.spheremesh_visible = visible
        for c in self.connections:
            c.set_visibility(visible)

    def set_sphere_widget_visibility(self, visible):
        self.sphere_widgets_visible = visible
        for s in self.spheres:
            if s.widget is not None:
                s.widget.On() if visible else s.widget.Off()
        for c in self.connections:
            c.set_connector_visibility(visible)

    def _incident_connections(self, sphere_index: int):
        return [c for c in self.connections if sphere_index in c.sphere_indices]

    def set_mirror_edits_enabled(self, enabled: bool):
        self._mirror_edits_enabled = bool(enabled)

    def _find_mirror_sphere_index(self, sphere_index: int, pos_tol: float = 0.02) -> Optional[int]:
        """Find closest sphere mirrored across X axis for the given index."""
        if sphere_index < 0 or sphere_index >= len(self.spheres):
            return None
        c = np.asarray(self.spheres[sphere_index].get_center(), dtype=np.float64)
        target = np.array([-c[0], c[1], c[2]], dtype=np.float64)
        best_j = None
        best_d = np.inf
        for j, sp in enumerate(self.spheres):
            if j == sphere_index:
                continue
            cj = np.asarray(sp.get_center(), dtype=np.float64)
            d = float(np.linalg.norm(cj - target))
            if d <= pos_tol and d < best_d:
                best_d = d
                best_j = j
        return best_j

    def get_mirror_sphere_index(self, sphere_index: int, pos_tol: float = 0.02) -> Optional[int]:
        """Public accessor for mirrored twin index across X axis."""
        return self._find_mirror_sphere_index(sphere_index, pos_tol=pos_tol)

    def _apply_mirror_to_twin(self, sphere_index: int, mirror_center: bool, mirror_radius: bool):
        """Propagate edits to mirrored twin (X axis), if found."""
        if not self._mirror_edits_enabled:
            return
        if self._is_mirroring_update:
            return
        twin = self._find_mirror_sphere_index(sphere_index)
        if twin is None:
            return
        self._is_mirroring_update = True
        try:
            src = self.spheres[sphere_index]
            dst = self.spheres[twin]
            if mirror_center:
                c = np.asarray(src.get_center(), dtype=np.float64)
                mirrored_center = np.array([-c[0], c[1], c[2]], dtype=np.float64)
                dst.set_center_force(mirrored_center)
                #self.assign_parent_joint(twin)
                for cobj in self._incident_connections(twin):
                    cobj.update_mesh()
            if mirror_radius:
                src_radius = float(src.get_radius())
                if self._uniform_radius_override_active:
                    # Keep the real/base radius in sync while override is active.
                    if self._uniform_radius_mode == "scale" and self._uniform_radius_value != 0:
                        base_radius = src_radius / float(self._uniform_radius_value)
                    else:
                        base_radius = src_radius
                    self._pre_uniform_radius_by_index[twin] = float(base_radius)
                    if self._uniform_radius_mode == "scale":
                        dst.set_radius_force(float(base_radius) * float(self._uniform_radius_value))
                    else:
                        dst.set_radius_force(float(self._uniform_radius_value))
                else:
                    dst.set_radius_force(src_radius)
                for cobj in self._incident_connections(twin):
                    cobj.update_mesh()
        finally:
            self._is_mirroring_update = False

    def _apply_lock_to_twin(self, sphere_index: int):
        """Propagate lock state to mirrored twin (X axis), if found."""
        if not self._mirror_edits_enabled:
            return
        twin = self._find_mirror_sphere_index(sphere_index)
        if twin is None:
            return
        state = bool(self.spheres[sphere_index].locked)
        self.spheres[twin].set_locked(state)

    def _refresh_all_connection_meshes(self):
        for c in self.connections:
            c.update_mesh()

    def is_uniform_radius_override_active(self) -> bool:
        return bool(self._uniform_radius_override_active)

    def set_uniform_radius_override(self, active: bool, radius: float = 0.2, mode: str = "absolute"):
        """Temporarily override sphere radii; restore originals when disabled.

        mode:
        - "absolute": force all radii to `radius`
        - "scale": set each radius to `base_radius * radius`
        """
        active = bool(active)
        value = float(radius)
        mode = str(mode)
        if mode not in ("absolute", "scale"):
            mode = "absolute"
        if active == self._uniform_radius_override_active and active:
            self._uniform_radius_mode = mode
            self._uniform_radius_value = value
            self._apply_uniform_radius_preview()
            self.update_sphere_information_callback()
            return
        if active:
            self._uniform_radius_override_active = True
            self._uniform_radius_mode = mode
            self._uniform_radius_value = value
            self._pre_uniform_radius_by_index.clear()
            for i, sp in enumerate(self.spheres):
                self._pre_uniform_radius_by_index[i] = float(sp.get_radius())
                if self._uniform_radius_mode == "scale":
                    sp.set_radius_force(self._pre_uniform_radius_by_index[i] * self._uniform_radius_value)
                else:
                    sp.set_radius_force(self._uniform_radius_value)
            self._refresh_all_connection_meshes()
        else:
            self._uniform_radius_override_active = False
            for i, sp in enumerate(self.spheres):
                stored = self._pre_uniform_radius_by_index.get(i)
                if stored is not None:
                    sp.set_radius_force(stored)
            self._pre_uniform_radius_by_index.clear()
            self._refresh_all_connection_meshes()
        self.update_sphere_information_callback()

    def _apply_uniform_radius_preview(self):
        if not self._uniform_radius_override_active:
            return
        for i, sp in enumerate(self.spheres):
            base = self._pre_uniform_radius_by_index.get(i)
            if base is None:
                base = float(sp.get_radius())
                self._pre_uniform_radius_by_index[i] = base
            if self._uniform_radius_mode == "scale":
                sp.set_radius_force(base * self._uniform_radius_value)
            else:
                sp.set_radius_force(self._uniform_radius_value)
        self._refresh_all_connection_meshes()

    def add_sphere(
        self,
        center=None,
        radius=None,
    ):
        c = np.array(center if center is not None else [1.0, -1, 0], dtype=np.float64)
        r = float(radius if radius is not None else 0.1)

        callback_ref = {"sphere": None}

        def _cb(pos):
            sphere_ref = callback_ref["sphere"]
            if sphere_ref is None:
                return
            try:
                i = self.spheres.index(sphere_ref)
            except ValueError:
                return
            self._on_sphere_interaction(i, pos)

        self._unhighlight_all()
        sphere = ManagedSphere(
            self.plotter,
            c,
            r,
            interaction_callback=_cb,
            normal_color=self.normal_color,
            selected_color=self.selected_color,
            locked_color=self.locked_color,
            locked_selected_color=self.locked_selected_color,
            opacity=self.spheremesh_opacity,
        )
        callback_ref["sphere"] = sphere
        self.spheres.append(sphere)
        sphere.set_random_color(self._scheme_color_for_sphere())
        new_i = len(self.spheres) - 1
        if self._uniform_radius_override_active:
            self._pre_uniform_radius_by_index[new_i] = float(r)
            if self._uniform_radius_mode == "scale":
                sphere.set_radius_force(float(r) * self._uniform_radius_value)
            else:
                sphere.set_radius_force(self._uniform_radius_value)
        #self.assign_parent_joint(new_i)
        self.selected_sphere_index = new_i
        self.selected_connection = None
        self._pending_connection_spheres = []
        self._highlight_selection()

        if self.spheremesh_visible:
            for conn in self._incident_connections(self.selected_sphere_index):
                conn.set_visibility(True)
        sphere.set_opacity(self.spheremesh_opacity)
        self.set_sphere_widget_visibility(self.sphere_widgets_visible)

        if self.lock_button_callback:
            self._call_lock_button_callback()
        if self._uniform_radius_override_active:
            self._refresh_all_connection_meshes()
        self.mark_unsaved_changes()
        print(f"Added sphere #{self.selected_sphere_index}")
        return self.selected_sphere_index

    def try_add_connection(self, indices: Tuple[int, ...]) -> bool:
        """Return True if connection was created. indices length 2 or 3, distinct, in range."""
        idxs = tuple(int(i) for i in indices)
        if len(idxs) not in (2, 3) or len(set(idxs)) != len(idxs):
            print("Invalid connection: need 2 or 3 distinct sphere indices")
            return False
        n = len(self.spheres)
        for i in idxs:
            if i < 0 or i >= n:
                print("Invalid connection: index out of range")
                return False
        conn = self._build_connection(idxs)
        if conn is None:
            return False

        self.connections.append(conn)
        self._show_connection_like_others(conn)
        self._highlight_selection()
        self.update_sphere_information_callback()
        self.mark_unsaved_changes()
        print(f"Added connection {conn.sphere_indices}")
        return True

    def _build_connection(self, sphere_indices: Tuple[int, ...]) -> Optional[SphereConnection]:
        """Create a connection with its geometry, not yet registered; None on bad geometry."""
        try:
            connection = SphereConnection(
                self.plotter,
                sphere_indices,
                self,
                normal_color=self.normal_color,
                selected_color=self.selected_color,
                locked_color=self.locked_color,
                locked_selected_color=self.locked_selected_color,
                opacity=self.spheremesh_opacity,
            )
        except ValueError as e:
            print(f"Could not create connection: {e}")
            return None
        connection.set_random_color(self._scheme_color_for_connection(connection))
        connection._build_and_update_meshes()
        if connection.spheremesh is None:
            connection.delete()
            print("Could not build mesh for connection (geometry error)")
            return None
        return connection

    def _show_connection_like_others(self, connection: SphereConnection) -> None:
        """Apply the current spheremesh and connector visibility to a new connection."""
        if self.spheremesh_visible:
            connection.set_visibility(True)
        connection.set_connector_visibility(self.sphere_widgets_visible)

    # --- New connections: Ctrl+click set, redundancy, mirror ------------------

    def get_pending_connection_sphere_indices(self) -> List[int]:
        """Indices of the spheres collected with Ctrl+click, in click order."""
        return [
            self.spheres.index(pending_sphere)
            for pending_sphere in self._pending_connection_spheres
            if pending_sphere in self.spheres
        ]

    def toggle_pending_connection_sphere(self, sphere_index: int) -> str:
        """Add a Ctrl+clicked sphere to the set, or take it out if it is already in.

        The first Ctrl+click starts from the sphere already selected, so a click on sphere 0
        and a Ctrl+click on sphere 1 give (0, 1); a selected cone or triangle is dropped. The
        last sphere added is the selected one the InfoPanel shows. Returns "added", "removed"
        or "full" (a fourth sphere, which is ignored).
        """
        pending_indices = self.get_pending_connection_sphere_indices()
        if not pending_indices and self.get_selected_connection() is None:
            selected_index = self.selected_sphere_index
            if selected_index is not None and 0 <= selected_index < len(self.spheres):
                pending_indices = [selected_index]
        if sphere_index in pending_indices:
            pending_indices.remove(sphere_index)
            outcome = "removed"
        elif len(pending_indices) >= MAX_CONNECTION_SPHERES:
            print(
                f"A connection joins at most {MAX_CONNECTION_SPHERES} spheres; "
                f"sphere {sphere_index} not added"
            )
            return "full"
        else:
            pending_indices.append(sphere_index)
            outcome = "added"
        self._pending_connection_spheres = [self.spheres[i] for i in pending_indices]
        self.selected_connection = None
        self.selected_sphere_index = pending_indices[-1] if pending_indices else None
        self._highlight_selection()
        self.update_sphere_information_callback()
        return outcome

    def clear_pending_connection_spheres(self) -> None:
        """Forget the Ctrl+click set; the selected sphere stays selected."""
        self._pending_connection_spheres = []
        self._highlight_selection()

    def find_connection_covering(self, sphere_indices) -> Optional[SphereConnection]:
        """An existing connection that already contains this one, or None.

        That is a connection on the same spheres in any order, or, for a cone, a triangle
        with that cone as an edge: a triangle draws and measures its three edge cones itself
        (SphereMesh.Prysmoid.edgeCapsuloids).
        """
        candidate_sphere_set = {int(i) for i in sphere_indices}
        covering_triangle = None
        for connection in self.connections:
            connection_sphere_set = set(connection.sphere_indices)
            if connection_sphere_set == candidate_sphere_set:
                return connection
            if covering_triangle is None and candidate_sphere_set < connection_sphere_set:
                covering_triangle = connection
        return covering_triangle

    def find_connections_made_redundant_by(self, sphere_indices) -> List[SphereConnection]:
        """Existing cones that a triangle on these spheres would contain: those on its edges."""
        candidate_sphere_set = {int(i) for i in sphere_indices}
        if len(candidate_sphere_set) != 3:
            return []
        return [
            connection
            for connection in self.connections
            if len(connection.sphere_indices) == 2 and set(connection.sphere_indices) < candidate_sphere_set
        ]

    def _mirror_twin_for_connection(self, sphere_index: int) -> Optional[int]:
        """The sphere closest to this one's X-mirror image, itself included, or None.

        Unlike _find_mirror_sphere_index, a sphere on the midline is its own twin, as in
        check_x_symmetry, so a midline sphere doesn't pick up a nearby midline neighbour and
        the mirror of a cone that touches the midline keeps its midline sphere.
        """
        center = np.asarray(self.spheres[sphere_index].get_center(), dtype=np.float64)
        mirrored_center = np.array([-center[0], center[1], center[2]], dtype=np.float64)
        all_centers = np.array([sphere.get_center() for sphere in self.spheres], dtype=np.float64)
        distances_to_mirror = np.linalg.norm(all_centers - mirrored_center, axis=1)
        nearest_index = int(np.argmin(distances_to_mirror))
        if distances_to_mirror[nearest_index] > MIRROR_TWIN_TOLERANCE:
            return None
        return nearest_index

    def mirrored_connection_indices(self, sphere_indices) -> Optional[Tuple[int, ...]]:
        """The twins of these spheres, in the same order, or None when there is no mirror.

        None when a sphere has no twin, when two spheres share one, or when the mirror is the
        connection itself (a cone across the midline between twins, or a midline triangle).
        """
        twin_indices = []
        for sphere_index in sphere_indices:
            twin_index = self._mirror_twin_for_connection(int(sphere_index))
            if twin_index is None:
                return None
            twin_indices.append(twin_index)
        if len(set(twin_indices)) != len(twin_indices):
            return None
        if set(twin_indices) == {int(i) for i in sphere_indices}:
            return None
        return tuple(twin_indices)

    def prepare_connection_candidate(
        self, sphere_indices, with_mirror: bool = True, show_preview: bool = True
    ) -> ConnectionCandidate:
        """Check a would-be cone or triangle and build it unregistered, ready to commit or discard.

        Nothing changes in the template until commit_connection_candidate. With show_preview,
        the built connection (and its mirror) is drawn selected-cyan even when "Show
        Spheremeshes" is off, so the dialog can show what Create would add.
        """
        sphere_indices = tuple(int(i) for i in sphere_indices)
        candidate = ConnectionCandidate(sphere_indices=sphere_indices)
        if (
            len(sphere_indices) not in (2, MAX_CONNECTION_SPHERES)
            or len(set(sphere_indices)) != len(sphere_indices)
            or not all(0 <= i < len(self.spheres) for i in sphere_indices)
        ):
            candidate.invalid_indices = True
            return candidate
        candidate.covering_connection = self.find_connection_covering(sphere_indices)
        if candidate.covering_connection is not None:
            return candidate
        candidate.connection = self._build_connection(sphere_indices)
        if candidate.connection is None:
            candidate.build_failed = True
            return candidate
        candidate.connections_to_remove = self.find_connections_made_redundant_by(sphere_indices)

        if with_mirror:
            candidate.mirror_sphere_indices = self.mirrored_connection_indices(sphere_indices)
            if candidate.mirror_sphere_indices is None:
                candidate.spheres_without_mirror_twin = [
                    sphere_index for sphere_index in sphere_indices
                    if self._mirror_twin_for_connection(sphere_index) is None
                ]
        if candidate.mirror_sphere_indices is not None:
            candidate.mirror_covering_connection = self.find_connection_covering(
                candidate.mirror_sphere_indices
            )
            if candidate.mirror_covering_connection is None:
                candidate.mirror_connection = self._build_connection(candidate.mirror_sphere_indices)
                candidate.mirror_connections_to_remove = self.find_connections_made_redundant_by(
                    candidate.mirror_sphere_indices
                )

        if show_preview:
            for preview_connection in (candidate.connection, candidate.mirror_connection):
                if preview_connection is not None:
                    preview_connection.set_selected(True)
                    preview_connection.set_visibility(True)
                    preview_connection.set_connector_visibility(True)
        return candidate

    def set_candidate_mirror_preview_visible(self, candidate: ConnectionCandidate, visible: bool) -> None:
        """Show or hide the mirrored connection's preview (the dialog's mirror checkbox)."""
        if candidate.mirror_connection is None:
            return
        candidate.mirror_connection.set_visibility(bool(visible))
        candidate.mirror_connection.set_connector_visibility(bool(visible))

    def commit_connection_candidate(
        self, candidate: ConnectionCandidate, include_mirror: bool, select_new: bool = True
    ) -> Optional[SphereConnection]:
        """Register a prepared connection, and its mirror if asked, and remove what they make redundant.

        A new triangle removes the cones on its edges, duplicates included; each removal is
        printed. With select_new the new connection becomes the selection. Returns it, or None
        for a blocked candidate.
        """
        if candidate.connection is None:
            self.discard_connection_candidate(candidate, clear_selection=False)
            return None
        new_connections = [candidate.connection]
        redundant_connections = list(candidate.connections_to_remove)
        if include_mirror and candidate.mirror_connection is not None:
            new_connections.append(candidate.mirror_connection)
            redundant_connections += [
                connection
                for connection in candidate.mirror_connections_to_remove
                if connection not in redundant_connections
            ]
        elif candidate.mirror_connection is not None:
            candidate.mirror_connection.delete()
            candidate.mirror_connection = None

        for new_connection in new_connections:
            self.connections.append(new_connection)
            new_connection.set_selected(False)
            new_connection.set_visibility(self.spheremesh_visible)
            new_connection.set_connector_visibility(self.sphere_widgets_visible)
            print(f"Added {self.describe_connection(new_connection)}")
        for redundant_connection in redundant_connections:
            if redundant_connection not in self.connections:
                continue
            covering_connection = next(
                new_connection
                for new_connection in new_connections
                if set(redundant_connection.sphere_indices) < set(new_connection.sphere_indices)
            )
            redundant_connection.delete()
            self.connections.remove(redundant_connection)
            print(
                f"Removed redundant {self.describe_connection(redundant_connection)}: "
                f"an edge of the new {self.describe_connection(covering_connection)}"
            )

        self._pending_connection_spheres = []
        if select_new:
            self.selected_sphere_index = None
            self.selected_connection = candidate.connection
        self._highlight_selection()
        self.update_sphere_information_callback()
        self.mark_unsaved_changes()
        return candidate.connection

    def discard_connection_candidate(self, candidate: ConnectionCandidate, clear_selection: bool = True) -> None:
        """Delete a candidate's preview actors and forget the Ctrl+click set.

        Nothing was registered, so the template is unchanged. With clear_selection nothing is
        selected afterwards.
        """
        for preview_connection in (candidate.connection, candidate.mirror_connection):
            if preview_connection is not None and preview_connection not in self.connections:
                preview_connection.delete()
        candidate.connection = None
        candidate.mirror_connection = None
        self._pending_connection_spheres = []
        if clear_selection:
            self.selected_sphere_index = None
            self.selected_connection = None
        self._highlight_selection()
        self.update_sphere_information_callback()

    def add_connection_checked(self, sphere_indices) -> Tuple[Optional[SphereConnection], Optional[str]]:
        """The Add Connection… path: refuse a connection something already covers, else add it.

        Adding it removes the cones it makes redundant, as the Ctrl+click dialog does; the
        selection is left alone. Returns (new connection, None) or (None, reason refused).
        try_add_connection stays the unchecked primitive.
        """
        candidate = self.prepare_connection_candidate(sphere_indices, with_mirror=False, show_preview=False)
        refusal_reason = candidate.blocking_reason()
        if refusal_reason is not None:
            self.discard_connection_candidate(candidate, clear_selection=False)
            print(f"Not added {describe_sphere_indices(candidate.sphere_indices)}: {refusal_reason}")
            return None, refusal_reason
        return self.commit_connection_candidate(candidate, include_mirror=False, select_new=False), None

    def delete_selected_sphere(self) -> bool:
        si = self.selected_sphere_index
        if si is None or si < 0 or si >= len(self.spheres):
            print("No valid sphere selected for deletion")
            return False
        self._delete_sphere_at_index(si)
        self.update_sphere_information_callback()
        self.mark_unsaved_changes()
        print("Deleted sphere")
        return True

    def _delete_sphere_at_index(self, i: int):
        """Remove sphere i, drop every connection that includes i, reindex other connections."""
        surviving_connections: List[SphereConnection] = []
        for c in self.connections:
            if i in c.sphere_indices:
                c.delete()
                continue
            surviving_connections.append(c)
        self.connections = surviving_connections

        self.spheres[i].delete_widget()
        del self.spheres[i]
        if self._applied_offset_r is not None and i < len(self._applied_offset_r):
            self._applied_offset_pos = np.delete(self._applied_offset_pos, i, axis=0)
            self._applied_offset_r = np.delete(self._applied_offset_r, i)
            for beta_index in self.offsets_pos:
                self.offsets_pos[beta_index] = np.delete(self.offsets_pos[beta_index], i, axis=0)
                self.offsets_r[beta_index] = np.delete(self.offsets_r[beta_index], i)

        # Only now: set_sphere_indices rebuilds the geometry from self.spheres, which must
        # already be the shortened list the new indices point into.
        for connection in surviving_connections:
            connection.set_sphere_indices(
                tuple(j if j < i else j - 1 for j in connection.sphere_indices)
            )

        if self._uniform_radius_override_active:
            remapped: Dict[int, float] = {}
            for old_idx, rad in self._pre_uniform_radius_by_index.items():
                if old_idx == i:
                    continue
                new_idx = old_idx if old_idx < i else old_idx - 1
                remapped[new_idx] = rad
            self._pre_uniform_radius_by_index = remapped

        if self.selected_sphere_index == i:
            self.selected_sphere_index = None
        elif self.selected_sphere_index is not None and self.selected_sphere_index > i:
            self.selected_sphere_index -= 1

        self._highlight_selection()

    def delete_connection(self, conn: SphereConnection) -> bool:
        if conn not in self.connections:
            return False
        conn.delete()
        self.connections.remove(conn)
        self._highlight_selection()
        self.update_sphere_information_callback()
        self.mark_unsaved_changes()
        return True

    def _base_radius(self, sphere_index: int) -> float:
        """Radius without the Inflate / uniform-radius preview applied."""
        if self._uniform_radius_override_active:
            stored_radius = self._pre_uniform_radius_by_index.get(sphere_index)
            if stored_radius is not None:
                return float(stored_radius)
        return float(self.spheres[sphere_index].get_radius())

    def _plan_division(
        self, connection: SphereConnection, new_index: int
    ) -> List[Tuple[SphereConnection, List[Tuple[int, ...]]]]:
        """Pair every connection the divide replaces with the index tuples replacing it.

        Cone (a, b): every connection holding both a and b (the cone, its duplicates and
        each triangle on edge a-b) becomes one copy with b -> m and one with a -> m, which
        keeps the cyclic order: (a, b, c) -> (a, m, c) + (m, b, c).
        Triangle (a, b, c): the triangle and its duplicates become (a, b, m), (b, c, m),
        (c, a, m) in the selected triangle's order.
        Each sphere set is created once, so duplicates collapse into one set of pieces.
        """
        endpoint_indices = connection.sphere_indices
        endpoint_set = set(endpoint_indices)
        replacement_plan = []
        planned_sphere_sets = set()
        for existing_connection in self.connections:
            existing_indices = existing_connection.sphere_indices
            if len(endpoint_indices) == 2:
                if not endpoint_set.issubset(existing_indices):
                    continue
                first_endpoint, second_endpoint = endpoint_indices
                candidate_tuples = [
                    tuple(new_index if i == second_endpoint else i for i in existing_indices),
                    tuple(new_index if i == first_endpoint else i for i in existing_indices),
                ]
            else:
                if set(existing_indices) != endpoint_set:
                    continue
                first_corner, second_corner, third_corner = endpoint_indices
                candidate_tuples = [
                    (first_corner, second_corner, new_index),
                    (second_corner, third_corner, new_index),
                    (third_corner, first_corner, new_index),
                ]
            replacement_tuples = []
            for candidate_tuple in candidate_tuples:
                sphere_set = frozenset(candidate_tuple)
                if sphere_set in planned_sphere_sets:
                    continue
                planned_sphere_sets.add(sphere_set)
                replacement_tuples.append(candidate_tuple)
            replacement_plan.append((existing_connection, replacement_tuples))
        return replacement_plan

    def _bind_divided_sphere(self, new_index: int, endpoint_indices: Tuple[int, ...]) -> None:
        """Bind the new sphere at the rest-pose mean of its endpoints, to one of their joints.

        Like assign_parent_joint, the binding lives in the rest skeleton, evaluated at the
        mean of the endpoints' rest positions. Restricting the parent to the endpoints' own
        joints keeps the rigid single-joint rule: a shared joint is reused, which makes the
        new rest offset the mean of the endpoints' offsets (so under the rigid binding the
        sphere stays at their midpoint in every pose), and mixed endpoints never pull in a
        third joint. With LBS on, the new sphere's own joint weights (derived on the next
        pose) differ from its endpoints', so posed it sits close to, not exactly at, their
        midpoint.
        """
        if self.rest_skeleton is None:
            return
        new_sphere = self.spheres[new_index]
        endpoint_spheres = [self.spheres[i] for i in endpoint_indices]
        endpoint_parent_joints = {
            int(endpoint_sphere.get_parent_joint())
            for endpoint_sphere in endpoint_spheres
            if endpoint_sphere.get_parent_joint() is not None
        }

        endpoint_rest_positions = []
        for endpoint_sphere in endpoint_spheres:
            endpoint_parent = endpoint_sphere.get_parent_joint()
            endpoint_rest_offset = endpoint_sphere.get_rest_offset()
            if endpoint_parent is None or endpoint_rest_offset is None:
                endpoint_rest_positions = []
                break
            endpoint_rest_positions.append(
                self.rest_skeleton.transform_point(endpoint_rest_offset, endpoint_parent)
            )
        if endpoint_rest_positions:
            rest_point = np.mean(endpoint_rest_positions, axis=0)
        else:
            # Unbound endpoint: fall back to the current center, as assign_parent_joint does.
            rest_point = new_sphere.get_center()

        allowed_parent_joints = endpoint_parent_joints if endpoint_parent_joints else None
        parent_joint, child_joint = self._closest_bone(rest_point, allowed_parent_joints)
        if parent_joint is None:
            if allowed_parent_joints is None:
                return
            # Every endpoint joint is a leaf (hand, foot, head): bind to the nearest one.
            parent_joint = min(
                allowed_parent_joints,
                key=lambda joint: float(np.linalg.norm(self.rest_skeleton.joints[joint] - rest_point)),
            )

        parent_rest_rotation = self.rest_skeleton.get_joint_rotation(parent_joint)
        rest_offset = np.dot(
            parent_rest_rotation.T, rest_point - self.rest_skeleton.joints[parent_joint]
        )
        new_sphere.set_parent_joint(int(parent_joint), rest_offset)

        if child_joint is None:
            new_sphere.set_secondary_joint(None, None, 1.0)
            return
        lbs_weight = self._primary_lbs_weight_on_bone(rest_point, parent_joint, child_joint)
        child_rest_rotation = self.rest_skeleton.get_joint_rotation(child_joint)
        secondary_rest_offset = np.dot(
            child_rest_rotation.T, rest_point - self.rest_skeleton.joints[child_joint]
        )
        new_sphere.set_secondary_joint(int(child_joint), secondary_rest_offset, lbs_weight)

    def _extend_beta_offsets_for_divided_sphere(
        self, new_index: int, endpoint_indices: Tuple[int, ...]
    ) -> None:
        """Give the new sphere the mean of its endpoints' beta rows (exact: the model is linear)."""
        if self._applied_offset_pos is None or self._applied_offset_r is None:
            return
        if self._applied_offset_pos.shape[0] != new_index:
            print(
                f"[warn] Divide: beta offsets cover {self._applied_offset_pos.shape[0]} spheres, "
                f"not {new_index}; the new sphere will not follow the beta sliders"
            )
            return
        endpoint_rows = list(endpoint_indices)
        self._applied_offset_pos = np.vstack(
            [self._applied_offset_pos, self._applied_offset_pos[endpoint_rows].mean(axis=0)]
        )
        self._applied_offset_r = np.append(
            self._applied_offset_r, self._applied_offset_r[endpoint_rows].mean()
        )
        for beta_index in self.offsets_pos:
            self.offsets_pos[beta_index] = np.vstack(
                [self.offsets_pos[beta_index], self.offsets_pos[beta_index][endpoint_rows].mean(axis=0)]
            )
            self.offsets_r[beta_index] = np.append(
                self.offsets_r[beta_index], self.offsets_r[beta_index][endpoint_rows].mean()
            )

    def divide_connection(self, connection: SphereConnection, body_mesh=None) -> Optional[int]:
        """Split a cone at its midpoint or a triangle at its centroid with a new sphere.

        The new sphere m gets the mean center and the mean (base) radius of the endpoints
        and is appended, so no existing index changes. A cone (a, b) becomes (a, m) + (m, b),
        and every triangle on edge a-b is split along with it; a triangle (a, b, c) becomes
        (a, b, m) + (b, c, m) + (c, a, m). The union of the pieces equals the original
        volume exactly. Nothing changes if any new piece cannot be built.

        Returns the new sphere's index, or None on failure.
        """
        if connection not in self.connections:
            print("Divide: the connection is not part of the current topology")
            return None
        endpoint_indices = connection.sphere_indices
        new_index = len(self.spheres)
        new_center = np.mean([self.spheres[i].get_center() for i in endpoint_indices], axis=0)
        new_base_radius = float(np.mean([self._base_radius(i) for i in endpoint_indices]))

        replacement_plan = self._plan_division(connection, new_index)

        def _center_of(sphere_index: int):
            if sphere_index == new_index:
                return new_center
            return self.spheres[sphere_index].get_center()

        for _, replacement_tuples in replacement_plan:
            for replacement_tuple in replacement_tuples:
                for first_index, second_index in itertools.combinations(replacement_tuple, 2):
                    if np.linalg.norm(_center_of(first_index) - _center_of(second_index)) <= 1e-9:
                        print(f"Divide: spheres {first_index} and {second_index} coincide, nothing changed")
                        return None

        previous_selected_sphere_index = self.selected_sphere_index
        had_unsaved_changes = self.has_unsaved_changes
        self.add_sphere(new_center, new_base_radius)  # colored by the active scheme
        new_sphere = self.spheres[new_index]

        built_replacements: List[Tuple[SphereConnection, List[SphereConnection]]] = []
        built_connections: List[SphereConnection] = []
        for replaced_connection, replacement_tuples in replacement_plan:
            replacement_connections = []
            for replacement_tuple in replacement_tuples:
                replacement_connection = self._build_connection(replacement_tuple)
                if replacement_connection is None:
                    for built_connection in built_connections:
                        built_connection.delete()
                    self.spheres.pop().delete_widget()
                    self._pre_uniform_radius_by_index.pop(new_index, None)
                    self.selected_sphere_index = previous_selected_sphere_index
                    self.selected_connection = connection
                    self.has_unsaved_changes = had_unsaved_changes
                    self._highlight_selection()
                    self.update_sphere_information_callback()
                    print(f"Divide: could not build {replacement_tuple}, nothing changed")
                    return None
                replacement_connections.append(replacement_connection)
                built_connections.append(replacement_connection)
            built_replacements.append((replaced_connection, replacement_connections))

        # Swap in place so the saved connection order stays stable.
        replacements_by_connection_id = {
            id(replaced_connection): replacement_connections
            for replaced_connection, replacement_connections in built_replacements
        }
        updated_connections: List[SphereConnection] = []
        for existing_connection in self.connections:
            replacement_connections = replacements_by_connection_id.get(id(existing_connection))
            if replacement_connections is None:
                updated_connections.append(existing_connection)
                continue
            inherited_random_color = existing_connection.get_random_color()
            existing_connection.delete()
            for replacement_connection in replacement_connections:
                if inherited_random_color is not None:
                    replacement_connection.set_random_color(inherited_random_color)
                updated_connections.append(replacement_connection)
        self.connections = updated_connections
        for built_connection in built_connections:
            self._show_connection_like_others(built_connection)

        self._bind_divided_sphere(new_index, endpoint_indices)
        if body_mesh is not None:
            touch_radius, nearest_vertex_index = self._compute_touch_radius_and_nearest_vertex(
                new_sphere, np.asarray(body_mesh.points)
            )
            if touch_radius is not None:
                new_sphere.set_nearest_vertex_index(nearest_vertex_index)
                if touch_radius > 1e-12:
                    new_sphere.set_rest_radius(new_base_radius / touch_radius)
        self._extend_beta_offsets_for_divided_sphere(new_index, endpoint_indices)

        self.selected_connection = None
        self._highlight_selection()
        self.update_sphere_information_callback()
        self.mark_unsaved_changes()
        replaced_descriptions = ", ".join(
            str(list(replaced_connection.sphere_indices)) for replaced_connection, _ in built_replacements
        )
        new_descriptions = ", ".join(str(list(c.sphere_indices)) for c in built_connections)
        print(f"Divided {replaced_descriptions} with sphere #{new_index} into {new_descriptions}")
        return new_index

    def _on_sphere_interaction(self, sphere_index: int, center):
        if self._is_mirroring_update:
            return
        center = np.array(center, dtype=np.float64)
        print(f"Interacted with sphere {sphere_index}")

        if (
            self.selected_sphere_index != sphere_index
            or self.selected_connection is not None
            or self._pending_connection_spheres
        ):
            self._unhighlight_all()
            self.selected_sphere_index = sphere_index
            self.selected_connection = None
            self._pending_connection_spheres = []
            self._highlight_selection()

        if self.lock_button_callback:
            self._call_lock_button_callback()
        if self.refocus_callback:
            self.refocus_callback()

        sp = self.spheres[sphere_index]
        if sp.locked:
            sp.sync_widget_to_stored()
            self.update_sphere_information_callback()
            return

        sp.set_center(center)
        if not self._uniform_radius_override_active:
            sp.sync_radius_from_widget()
        else:
            sp.sync_widget_to_stored()
        #self.assign_parent_joint(sphere_index)
        for c in self._incident_connections(sphere_index):
            c.update_mesh()
        self._apply_mirror_to_twin(sphere_index, mirror_center=True, mirror_radius=True)
        self.update_sphere_information_callback()
        self.mark_unsaved_changes()

    def toggle_lock_selected_pair(self):
        """Legacy: lock all spheres in first incident connection; if orphan, toggle that sphere."""
        if self.selected_sphere_index is None:
            return False
        conns = self._incident_connections(self.selected_sphere_index)
        if conns:
            idxs = list(conns[0].sphere_indices)
            all_locked = all(self.spheres[j].locked for j in idxs)
            new_state = not all_locked
            for j in idxs:
                self.spheres[j].set_locked(new_state)
                self._apply_lock_to_twin(j)
        else:
            s = self.spheres[self.selected_sphere_index]
            s.set_locked(not s.locked)
            self._apply_lock_to_twin(self.selected_sphere_index)
        self._highlight_selection()
        for c in self.connections:
            c.refresh_style()
        if self.lock_button_callback:
            self._call_lock_button_callback()
        self.mark_unsaved_changes()
        return True

    def toggle_lock_selected_sphere(self):
        if self.selected_sphere_index is None:
            return False
        s = self.spheres[self.selected_sphere_index]
        s.set_locked(not s.locked)
        self._apply_lock_to_twin(self.selected_sphere_index)
        self._highlight_selection()
        for c in self.connections:
            c.refresh_style()
        if self.lock_button_callback:
            self._call_lock_button_callback()
        self.mark_unsaved_changes()
        return True

    def toggle_lock_sphere_at_display_slot(self, local_slot: int) -> bool:
        data = self.get_selected_sphere_display_data()
        if data is None:
            return False
        ep = data["endpoint_indices"]
        if local_slot < 0 or local_slot >= len(ep):
            return False
        gidx = ep[local_slot]
        s = self.spheres[gidx]
        s.set_locked(not s.locked)
        self._apply_lock_to_twin(gidx)
        self._highlight_selection()
        for c in self.connections:
            c.refresh_style()
        if self.lock_button_callback:
            self._call_lock_button_callback()
        self.mark_unsaved_changes()
        return True

    def _call_lock_button_callback(self):
        if self.lock_button_callback is None:
            return
        data = self.get_selected_sphere_display_data()
        if data is None:
            return
        n = data["num_slots"]
        locked = [self.spheres[data["endpoint_indices"][k]].locked for k in range(n)]
        while len(locked) < 3:
            locked.append(False)
        self.lock_button_callback(locked, n)

    def set_sphere_center_global(self, global_index: int, new_center):
        if global_index < 0 or global_index >= len(self.spheres):
            return
        if self.spheres[global_index].locked:
            return
        sp = self.spheres[global_index]
        sp.set_center(np.asarray(new_center, dtype=np.float64))
        parent = sp.get_parent_joint()
        rest_offset = sp.get_rest_offset()
        if self.skeleton is not None and parent is not None and rest_offset is not None:
            new_rest_offset = self._rest_offset_from_posed_center(global_index, sp.get_center())
            sp.set_parent_joint(parent, new_rest_offset)
        #self.assign_parent_joint(global_index)
        for c in self._incident_connections(global_index):
            c.update_mesh()
        self._apply_mirror_to_twin(global_index, mirror_center=True, mirror_radius=False)
        self.update_sphere_information_callback()
        self.mark_unsaved_changes()

    def set_sphere_radius_global(self, global_index: int, new_radius):
        if global_index < 0 or global_index >= len(self.spheres):
            return
        if self.spheres[global_index].locked:
            return
        if self._uniform_radius_override_active:
            self._pre_uniform_radius_by_index[global_index] = float(new_radius)
            if self._uniform_radius_mode == "scale":
                self.spheres[global_index].set_radius_force(
                    float(new_radius) * self._uniform_radius_value
                )
            else:
                self.spheres[global_index].set_radius_force(self._uniform_radius_value)
        else:
            self.spheres[global_index].set_radius(float(new_radius))
        for c in self._incident_connections(global_index):
            c.update_mesh()
        self._apply_mirror_to_twin(global_index, mirror_center=False, mirror_radius=True)
        self.update_sphere_information_callback()
        self.mark_unsaved_changes()

    def grow_sphere(self, mesh, sphere_index):
        """sphere_index is UI local slot; resolved via current display endpoints."""
        data = self.get_selected_sphere_display_data()
        if data is None:
            return
        ep = data["endpoint_indices"]
        if sphere_index < 0 or sphere_index >= len(ep):
            return
        gidx = ep[sphere_index]
        if self._uniform_radius_override_active:
            if mesh is None:
                return
            min_distance = np.inf
            for point in mesh.points:
                d = np.linalg.norm(point - self.spheres[gidx].center)
                if d < min_distance:
                    min_distance = d
            self._pre_uniform_radius_by_index[gidx] = float(min_distance)
            if self._uniform_radius_mode == "scale":
                self.spheres[gidx].set_radius_force(
                    float(min_distance) * self._uniform_radius_value
                )
            else:
                self.spheres[gidx].set_radius_force(self._uniform_radius_value)
        else:
            self.spheres[gidx].grow_from_mesh(mesh)
        for c in self._incident_connections(gidx):
            c.update_mesh()
        self._apply_mirror_to_twin(gidx, mirror_center=False, mirror_radius=True)
        self.update_sphere_information_callback()
        self.mark_unsaved_changes()

    def _unhighlight_all(self):
        for s in self.spheres:
            s.set_highlighted(False)
        for c in self.connections:
            c.set_selected(False)

    def _highlight_selection(self):
        si = self.selected_sphere_index
        highlighted = set()
        # Never auto-highlight connected spheres/connections: only the current sphere,
        # or the connection picked in the 3D view.
        selected_connection = self.get_selected_connection()
        self.selected_connection = selected_connection
        for c in self.connections:
            c.set_selected(c is selected_connection)
        if si is not None and 0 <= si < len(self.spheres):
            highlighted.add(si)
        highlighted.update(self.get_pending_connection_sphere_indices())
        for i, s in enumerate(self.spheres):
            s.set_highlighted(i in highlighted)
        if self.lock_button_callback and si is not None:
            self._call_lock_button_callback()

    def get_selected_connection(self) -> Optional[SphereConnection]:
        """The picked cone/triangle, or None (also when it has been deleted since)."""
        if self.selected_connection is None or self.selected_connection not in self.connections:
            return None
        return self.selected_connection

    def select_connection(self, connection: SphereConnection) -> bool:
        """Select a cone/triangle; this deselects the sphere so sphere edits can't hit it unseen."""
        if connection not in self.connections:
            return False
        self.selected_sphere_index = None
        self.selected_connection = connection
        self._pending_connection_spheres = []
        self._highlight_selection()
        self.update_sphere_information_callback()
        return True

    def clear_connection_selection(self) -> None:
        self.selected_connection = None
        self._highlight_selection()
        self.update_sphere_information_callback()

    def get_connection_pick_targets(self) -> List[Tuple[object, SphereConnection]]:
        """(actor, connection) for every visible actor a click can select a connection by."""
        return [
            (pickable_actor, connection)
            for connection in self.connections
            for pickable_actor in connection.get_pickable_actors()
        ]

    @staticmethod
    def describe_connection(connection: SphereConnection) -> str:
        """Short label such as 'cone (3, 7)' or 'triangle (1, 3, 4)'."""
        return describe_sphere_indices(connection.sphere_indices)

    @staticmethod
    def _random_vivid_color():
        """Random, well-saturated RGB color that stays readable against the model."""
        hue = random.random()
        saturation = random.uniform(0.55, 0.95)
        value = random.uniform(0.65, 1.0)
        red, green, blue = colorsys.hsv_to_rgb(hue, saturation, value)
        return (red, green, blue)

    def _scheme_color_for_sphere(self):
        """Override color a sphere gets under the active color scheme; None keeps the default."""
        if self.color_scheme == "class":
            return SPHERE_CLASS_COLOR
        if self.color_scheme == "random":
            return self._random_vivid_color()
        return None

    def _scheme_color_for_connection(self, connection: SphereConnection):
        """Override color a cone/triangle gets under the active color scheme; None keeps the default."""
        if self.color_scheme == "class":
            if len(connection.sphere_indices) == 2:
                return CAPSULOID_CLASS_COLOR
            return PRYSMOID_CLASS_COLOR
        if self.color_scheme == "random":
            return self._random_vivid_color()
        return None

    def _apply_color_scheme(self):
        """Recolor every sphere and connection from the active scheme."""
        for sphere in self.spheres:
            sphere.set_random_color(self._scheme_color_for_sphere())
        for connection in self.connections:
            connection.set_random_color(self._scheme_color_for_connection(connection))
        # Selection/lock colors take precedence, so re-apply them on top.
        self._highlight_selection()

    def randomize_colors(self):
        """Give every sphere, cone (2-sphere) and plane (3-sphere) its own random color."""
        self.color_scheme = "random"
        self._apply_color_scheme()
        return len(self.spheres) + len(self.connections)

    def apply_class_colors(self):
        """Color by primitive: spheres red, capsuloids (cones) blue, prysmoids (triangles) violet."""
        self.color_scheme = "class"
        self._apply_color_scheme()

    def reset_colors(self):
        """Drop color overrides and restore the default sphere/connection colors."""
        self.color_scheme = "default"
        self._apply_color_scheme()

    def toggle_spheremeshes(self, state):
        self.spheremesh_visible = bool(state)
        self.set_spheremesh_visibility(self.spheremesh_visible)

    def point_segment_distance(self, P, A, B):
        P = np.asarray(P)
        A = np.asarray(A)
        B = np.asarray(B)
        AB = B - A
        AP = P - A
        denom = np.dot(AB, AB)
        if denom < 1e-12:
            return np.linalg.norm(AP)
        t = np.dot(AP, AB) / denom
        t = np.clip(t, 0.0, 1.0)
        closest = A + t * AB
        return np.linalg.norm(P - closest)

    def _closest_bone(
        self, point, allowed_parent_joints=None, skeleton=None
    ) -> Tuple[Optional[int], Optional[int]]:
        """(parent, child) of the bone closest to point; (None, None) if none.

        The bones are the rest skeleton's unless another skeleton is given (the posed one,
        for a point where the sphere is shown). allowed_parent_joints, when given, restricts
        the search to bones whose parent end is one of those joints.
        """
        if skeleton is None:
            skeleton = self.rest_skeleton
        min_dist = np.inf
        best_parent = None
        best_child = None
        kintree = skeleton.kintree
        for i in range(1, len(kintree)):
            p = kintree[i]
            c = i
            if allowed_parent_joints is not None and int(p) not in allowed_parent_joints:
                continue
            p_pos = skeleton.joints[p]
            c_pos = skeleton.joints[c]
            dist = self.point_segment_distance(point, p_pos, c_pos)
            if dist < min_dist:
                min_dist = dist
                best_parent = p
                best_child = c
        return best_parent, best_child

    def _primary_lbs_weight_on_bone(self, point, parent_joint: int, child_joint: int) -> float:
        """Weight of the parent end: 1 at the parent joint, 0 at the child joint (rest pose)."""
        p_pos = self.rest_skeleton.joints[parent_joint]
        c_pos = self.rest_skeleton.joints[child_joint]
        seg = c_pos - p_pos
        seg_len_sq = float(np.dot(seg, seg))
        if seg_len_sq > 1e-12:
            t = float(np.dot(point - p_pos, seg) / seg_len_sq)
            t = max(0.0, min(1.0, t))
        else:
            t = 0.0
        return 1.0 - t

    def _is_posed(self) -> bool:
        """True when the shown skeleton is not the rest skeleton, i.e. some joint is rotated."""
        if self.skeleton is None or self.rest_skeleton is None:
            return False
        return not (
            np.allclose(self.skeleton.global_Rs, self.rest_skeleton.global_Rs, rtol=0.0, atol=REST_POSE_TOLERANCE)
            and np.allclose(self.skeleton.joints, self.rest_skeleton.joints, rtol=0.0, atol=REST_POSE_TOLERANCE)
        )

    def assign_parent_joint(self, sphere_index: int):
        """Bind the sphere where it is shown: closest bone, rest offset, secondary joint.

        The binding lives in the rest frame. Under a pose the shown centre is first carried
        back through its closest posed bone, and the stored rest offset is the active mode's
        inverse, so the next FK puts the sphere back where it is; treating a posed centre as
        a rest one would pose it a second time (the star-pose legs spread twice).
        """
        if self.rest_skeleton is None:
            return
        if sphere_index < 0 or sphere_index >= len(self.spheres):
            return
        sp = self.spheres[sphere_index]
        posed_center = sp.get_center()
        is_posed = self._is_posed()
        best_parent, best_child = self._closest_bone(
            posed_center, skeleton=self.skeleton if is_posed else None
        )
        center = posed_center
        if is_posed and best_parent is not None:
            center = self.rest_skeleton.transform_point(
                self.skeleton.get_joint_rotation(best_parent).T
                @ (posed_center - self.skeleton.joints[best_parent]),
                best_parent,
            )

        rest_offset = None
        if best_parent is not None:
            rest_joint_pos = self.rest_skeleton.joints[best_parent]
            R_parent_rest = self.rest_skeleton.get_joint_rotation(best_parent)
            world_offset = center - rest_joint_pos
            rest_offset = np.dot(R_parent_rest.T, world_offset)
        sp.set_parent_joint(best_parent, rest_offset)
        # The weights belong to the binding; the next LBS pose derives them for the new one.
        sp.set_lbs_joint_weights(None)
        if is_posed and best_parent is not None:
            # The rigid carry-back above is exact for rigid FK only; in LBS mode this solves
            # the blend's inverse and stores the weights it used. The secondary fields below
            # then describe the same rest centre.
            rest_offset = self._rest_offset_from_posed_center(sphere_index, posed_center)
            sp.set_parent_joint(best_parent, rest_offset)
            center = self.rest_skeleton.transform_point(rest_offset, best_parent)

        # --- secondary joint = child of the best parent-child segment ---
        # _closest_bone already picked the kintree segment (best_parent -> best_child)
        # closest to the sphere center.  Re-use its child end as the secondary joint
        # and derive the LBS blend weight from the projection of the sphere center
        # onto that segment: t = 0 at the parent end (all weight on primary),
        # t = 1 at the child end (all weight on secondary).
        secondary_joint = None
        secondary_rest_offset = None
        lbs_weight = 1.0

        if best_parent is not None and best_child is not None:
            secondary_joint = int(best_child)
            c_pos = self.rest_skeleton.joints[secondary_joint]
            lbs_weight = self._primary_lbs_weight_on_bone(center, best_parent, secondary_joint)

            R_secondary_rest = self.rest_skeleton.get_joint_rotation(secondary_joint)
            world_offset_2 = center - c_pos
            secondary_rest_offset = np.dot(R_secondary_rest.T, world_offset_2)

        # --- previous logic: secondary joint via SMPL skinning weights ---
        # Find the closest rest-pose vertex; read its per-joint skin weights.
        # The joint with the highest weight that differs from best_parent becomes
        # the secondary joint.  The two skin weights (primary, secondary), after
        # normalization, are used as LBS blend weights.
        # If skinning data is unavailable, the sphere keeps a single joint.
        # secondary_joint = None
        # secondary_rest_offset = None
        # lbs_weight = 1.0
        #
        # if (
        #     best_parent is not None
        #     and self.skinning_weights is not None
        #     and self.rest_mesh_points is not None
        # ):
        #     # Closest rest-pose vertex to the sphere center.
        #     deltas = self.rest_mesh_points - center
        #     vertex_idx = int(np.argmin(np.linalg.norm(deltas, axis=1)))
        #
        #     skin_w = self.skinning_weights[vertex_idx]  # shape: (N_joints,)
        #
        #     # Highest-weight joint that is NOT best_parent.
        #     sorted_joints = np.argsort(skin_w)[::-1]  # descending weight
        #     for j in sorted_joints:
        #         if int(j) != best_parent:
        #             secondary_joint = int(j)
        #             break
        #
        #     if secondary_joint is not None:
        #         w_primary   = float(skin_w[best_parent])
        #         w_secondary = float(skin_w[secondary_joint])
        #         total = w_primary + w_secondary
        #         lbs_weight = w_primary / total if total > 1e-12 else 1.0
        #
        #         rest_joint_pos_2  = self.rest_skeleton.joints[secondary_joint]
        #         R_secondary_rest  = self.rest_skeleton.get_joint_rotation(secondary_joint)
        #         world_offset_2    = center - rest_joint_pos_2
        #         secondary_rest_offset = np.dot(R_secondary_rest.T, world_offset_2)

        sp.set_secondary_joint(secondary_joint, secondary_rest_offset, lbs_weight)

    def reassign_parent_joints_all(self):
        """Recompute parent joint and rest offset for every sphere."""
        if self.rest_skeleton is None:
            return
        for i in range(len(self.spheres)):
            self.assign_parent_joint(i)
        self.mark_unsaved_changes()
        #self.update_sphere_positions()

    # ---------------------------------------------------------------------------
    # LBS binding (spheremesh_lbs_binding_brief.md)
    # ---------------------------------------------------------------------------

    def _lbs_binding_usable(self) -> bool:
        """True when LBS is on and the skin weights and rest-pose data it derives from exist."""
        return (
            self.lbs_binding_enabled
            and self.skinning_weights is not None
            and self._dominant_joint_per_vertex is not None
            and self.rest_mesh_points is not None
            and self.rest_skeleton is not None
        )

    def _lbs_gate_joints(self, parent_joint: int) -> set:
        """Joints whose vertices may lend the sphere their skin weights: one hop from parent_joint.

        Blending must cross a joint, which is one hop in the kintree: the joint itself, its
        parent and every child, as in the engine. The vertex test uses each vertex's dominant
        joint, so a vertex is admitted or rejected as a whole.
        """
        kintree = self.rest_skeleton.kintree
        gate_joints = {int(parent_joint)}
        if kintree[parent_joint] >= 0:
            gate_joints.add(int(kintree[parent_joint]))
        gate_joints.update(int(child_joint) for child_joint in np.flatnonzero(kintree == parent_joint))
        return gate_joints

    def _derive_lbs_joint_weights(
        self, sphere_index: int, rest_center: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Optional[float]]:
        """(joint weights (24,), mean neighbour distance in radii) from the nearest rest vertices.

        Averages the SMPL skin weights of the LBS_NEIGHBOUR_COUNT rest-pose vertices nearest
        to the sphere's rest centre (its bound one unless rest_center is given),
        inverse-distance weighted, among the vertices that pass the limb gate; keeps the
        LBS_MAX_JOINTS strongest joints and renormalises. All-zero weights (and None for the
        distance) mean no vertex passed the gate, so the sphere stays rigid. One sphere at a
        time: measured faster than one (spheres x vertices) distance matrix, whose broadcast
        costs more than the loop.
        """
        sphere = self.spheres[sphere_index]
        parent_joint = int(sphere.get_parent_joint())
        if rest_center is None:
            rest_center = self.rest_skeleton.transform_point(sphere.get_rest_offset(), parent_joint)
        no_weights = np.zeros(self.skinning_weights.shape[1], dtype=np.float64)

        # Gate first, then take the nearest survivors: nearest-then-gate would leave a
        # crotch sphere with a handful of usable neighbours instead of the nearest valid ones.
        gate_joints = self._lbs_gate_joints(parent_joint)
        candidate_vertices = np.flatnonzero(np.isin(self._dominant_joint_per_vertex, list(gate_joints)))
        if candidate_vertices.size == 0:
            return no_weights, None
        distances = np.linalg.norm(self.rest_mesh_points[candidate_vertices] - rest_center, axis=1)
        neighbour_count = min(LBS_NEIGHBOUR_COUNT, candidate_vertices.size)
        nearest_candidate_slots = np.argpartition(distances, neighbour_count - 1)[:neighbour_count]
        base_radius = self._base_radius(sphere_index)
        vertex_weights = 1.0 / (distances[nearest_candidate_slots] + LBS_DISTANCE_SOFTEN * base_radius)
        joint_weights = vertex_weights @ self.skinning_weights[candidate_vertices[nearest_candidate_slots]]
        joint_weights[np.argsort(joint_weights)[:-LBS_MAX_JOINTS]] = 0.0
        weight_sum = float(joint_weights.sum())
        if weight_sum <= 1e-8:
            return no_weights, None
        mean_distance_in_radii = float(distances[nearest_candidate_slots].mean()) / max(base_radius, 1e-12)
        return joint_weights / weight_sum, mean_distance_in_radii

    def _lbs_joint_weights_for(self, sphere_index: int) -> np.ndarray:
        """The sphere's LBS joint weights, derived now if it has none yet."""
        sphere = self.spheres[sphere_index]
        joint_weights = sphere.get_lbs_joint_weights()
        if joint_weights is None:
            joint_weights, _ = self._derive_lbs_joint_weights(sphere_index)
            sphere.set_lbs_joint_weights(joint_weights)
        return joint_weights

    def _skinning_transforms(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """(R_k (24,3,3), t_k (24,3)) of the current pose's skinning transforms, or (None, None).

        A_k = T_k · inverse_bind_k with identity bind rotations, so R_k = T_k[:3,:3] and
        t_k = T_k[:3,3] - R_k · J_rest_k: what smpl_pytorch blends for the body's vertices.
        (None, None) unless LBS is on and the current skeleton carries SMPL's FK transforms.
        """
        if not self._lbs_binding_usable() or self.skeleton is None:
            return None, None
        world_transforms = getattr(self.skeleton, "world_transforms", None)
        if world_transforms is None:
            if not self._lbs_missing_transforms_reported:
                print("[lbs] the skeleton has no FK world transforms; spheres stay rigid")
                self._lbs_missing_transforms_reported = True
            return None, None
        skin_rotations = world_transforms[:, :3, :3]
        skin_translations = world_transforms[:, :3, 3] - np.einsum(
            "kij,kj->ki", skin_rotations, np.asarray(self.rest_skeleton.joints, dtype=np.float64)
        )
        return skin_rotations, skin_translations

    @staticmethod
    def _blend_of_joint_weights(
        joint_weights: np.ndarray, skin_rotations: np.ndarray, skin_translations: np.ndarray
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """(Σ w·R, Σ w·t) for these joint weights, or None when the sphere stays rigid this pose."""
        if not joint_weights.any():
            return None
        blend_rotation = np.einsum("k,kij->ij", joint_weights, skin_rotations)
        # A blend of joints rotated far apart can cancel towards a singular map. The posed
        # centre would still be finite, but its inverse (_rest_offset_from_posed_center)
        # would not; the engine applies the same floor.
        if abs(float(np.linalg.det(blend_rotation))) < LBS_MIN_BLEND_DETERMINANT:
            return None
        return blend_rotation, joint_weights @ skin_translations

    def _lbs_blend(
        self, sphere_index: int, skin_rotations: np.ndarray, skin_translations: np.ndarray
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """(Σ w·R, Σ w·t) of the sphere's joint weights, or None when it stays rigid this pose."""
        return self._blend_of_joint_weights(
            self._lbs_joint_weights_for(sphere_index), skin_rotations, skin_translations
        )

    def _rest_offset_from_posed_center(self, sphere_index: int, posed_center) -> np.ndarray:
        """The rest_offset that the active binding mode maps to posed_center under the current pose.

        In LBS mode the weights depend on the rest centre being solved for, so this iterates:
        solve the rest centre with the current weights, re-derive the weights there, repeat
        until they stop changing. The weights it ends on are stored on the sphere and the
        rest centre is solved with exactly them, so posing again lands on posed_center; and
        because they match that rest centre, the next re-derivation (a beta tick, toggling)
        does not move the sphere. Keeping the old weights instead measured jumps of up to
        19 mm on the next beta tick after a posed Fit. Hand-set weights (InfoPanel) are the
        exception: the rest centre is solved with them alone and they are never re-derived.
        The rigid inverse is the expression the editor always used.
        """
        sphere = self.spheres[sphere_index]
        parent = sphere.get_parent_joint()
        posed_center = np.asarray(posed_center, dtype=np.float64)
        skin_rotations, skin_translations = self._skinning_transforms()
        if skin_rotations is not None and sphere.has_manual_lbs_joint_weights():
            # Hand-set weights are never re-derived: solve the rest centre with them alone.
            blend = self._blend_of_joint_weights(
                self._lbs_joint_weights_for(sphere_index), skin_rotations, skin_translations
            )
            if blend is not None:
                blend_rotation, blend_translation = blend
                rest_center = np.linalg.solve(blend_rotation, posed_center - blend_translation)
                return np.dot(
                    self.rest_skeleton.get_joint_rotation(parent).T,
                    rest_center - self.rest_skeleton.joints[parent],
                )
        elif skin_rotations is not None:
            joint_weights = self._lbs_joint_weights_for(sphere_index)
            # Every (weights, rest centre) pair solved together lands exactly on posed_center.
            # Keep the one whose re-derivation would move the sphere least: 0 at a fixed point,
            # and the smaller jump where none exists. Measured: the crotch spheres flip between
            # two weight sets (pelvis-heavy and split between the hips) whose rest centres
            # each derive the other.
            best_solution = None
            best_rederivation_jump = np.inf
            for _ in range(LBS_INVERSE_ITERATIONS):
                blend = self._blend_of_joint_weights(joint_weights, skin_rotations, skin_translations)
                if blend is None:
                    break
                blend_rotation, blend_translation = blend
                rest_center = np.linalg.solve(blend_rotation, posed_center - blend_translation)
                rederived_weights, _ = self._derive_lbs_joint_weights(sphere_index, rest_center)
                rederived_blend = self._blend_of_joint_weights(rederived_weights, skin_rotations, skin_translations)
                rederivation_jump = (
                    np.inf if rederived_blend is None
                    else float(np.linalg.norm(rederived_blend[0] @ rest_center + rederived_blend[1] - posed_center))
                )
                if rederivation_jump < best_rederivation_jump:
                    best_solution = (joint_weights, rest_center)
                    best_rederivation_jump = rederivation_jump
                if np.allclose(rederived_weights, joint_weights, rtol=0.0, atol=1e-12):
                    break
                joint_weights = rederived_weights
            if best_solution is not None:
                solved_weights, rest_center = best_solution
                sphere.set_lbs_joint_weights(solved_weights)
                return np.dot(
                    self.rest_skeleton.get_joint_rotation(parent).T,
                    rest_center - self.rest_skeleton.joints[parent],
                )
        current_joint_pos = self.skeleton.joints[parent]
        R_current = self.skeleton.get_joint_rotation(parent)
        return np.dot(R_current.T, posed_center - current_joint_pos)

    def report_lbs_binding_status(self) -> None:
        """Print one status line about every bound sphere's LBS joint weights.

        Derives the weights of spheres that have none and stores them; weights a sphere
        already has are kept, so a report never moves a sphere edited while posed. Called on
        switching LBS on, a load and Reassign all parents, never per slider tick. A mean
        neighbour distance far above one radius points at a stale binding (rest offsets
        taken while posed).
        """
        if not self._lbs_binding_usable():
            return
        skin_rotations, skin_translations = self._skinning_transforms()
        bound_sphere_count = 0
        no_neighbour_count = 0
        singular_blend_count = 0
        distance_in_radii_by_sphere: Dict[int, float] = {}
        for sphere_index, sphere in enumerate(self.spheres):
            if sphere.get_parent_joint() is None or sphere.get_rest_offset() is None:
                continue
            bound_sphere_count += 1
            joint_weights, mean_distance_in_radii = self._derive_lbs_joint_weights(sphere_index)
            if sphere.get_lbs_joint_weights() is None:
                sphere.set_lbs_joint_weights(joint_weights)
            if mean_distance_in_radii is None:
                no_neighbour_count += 1
                continue
            distance_in_radii_by_sphere[sphere_index] = mean_distance_in_radii
            if skin_rotations is not None and self._lbs_blend(sphere_index, skin_rotations, skin_translations) is None:
                singular_blend_count += 1
        if not distance_in_radii_by_sphere:
            print(f"[lbs] no joint weights derived for {bound_sphere_count} bound spheres")
            return
        worst_sphere_index = max(distance_in_radii_by_sphere, key=distance_in_radii_by_sphere.get)
        mean_distance = float(np.mean(list(distance_in_radii_by_sphere.values())))
        print(
            f"[lbs] joint weights for {bound_sphere_count} spheres: neighbour distance mean "
            f"{mean_distance:.2f} radii, worst {distance_in_radii_by_sphere[worst_sphere_index]:.2f} "
            f"(sphere {worst_sphere_index}); {no_neighbour_count} with no neighbour, "
            f"{singular_blend_count} singular under the current pose"
        )

    def get_lbs_joint_weights_for_display(self, sphere_index: int) -> Optional[Tuple[np.ndarray, bool]]:
        """(joint weights (24,), hand-set?) of a bound sphere, or None when there are none to show.

        Weights not derived yet are derived for the answer but not stored, so showing them
        changes nothing; it works with LBS binding off too, where FK ignores them.
        """
        if sphere_index < 0 or sphere_index >= len(self.spheres):
            return None
        sphere = self.spheres[sphere_index]
        if sphere.get_parent_joint() is None or sphere.get_rest_offset() is None:
            return None
        joint_weights = sphere.get_lbs_joint_weights()
        if joint_weights is None:
            if (
                self.skinning_weights is None
                or self._dominant_joint_per_vertex is None
                or self.rest_mesh_points is None
                or self.rest_skeleton is None
            ):
                return None
            joint_weights, _ = self._derive_lbs_joint_weights(sphere_index)
        return joint_weights, sphere.has_manual_lbs_joint_weights()

    def _rest_center(self, sphere_index: int) -> Optional[np.ndarray]:
        """The sphere's bound centre at the rest pose, or None when it is not bound."""
        sphere = self.spheres[sphere_index]
        if self.rest_skeleton is None or sphere.get_parent_joint() is None or sphere.get_rest_offset() is None:
            return None
        return self.rest_skeleton.transform_point(sphere.get_rest_offset(), sphere.get_parent_joint())

    def _mirror_twin_at_rest(self, sphere_index: int) -> Optional[int]:
        """The X twin found by rest centres, so under any pose; None for a midline sphere.

        Weights are edited while looking at a pose, and the shown centres of an asymmetric
        pose (a walk) are not mirror images, so _find_mirror_sphere_index misses the twin
        there. As in _mirror_twin_for_connection the sphere itself competes, so a midline
        sphere is its own twin and never hands its weights to a midline neighbour.
        """
        own_rest_center = self._rest_center(sphere_index)
        if own_rest_center is None:
            return None
        mirrored_rest_center = np.array([-own_rest_center[0], own_rest_center[1], own_rest_center[2]])
        best_index, best_distance = None, MIRROR_TWIN_TOLERANCE
        for other_index in range(len(self.spheres)):
            other_rest_center = self._rest_center(other_index)
            if other_rest_center is None:
                continue
            distance = float(np.linalg.norm(other_rest_center - mirrored_rest_center))
            if distance <= best_distance:
                best_index, best_distance = other_index, distance
        return None if best_index == sphere_index else best_index

    def lbs_weight_twin_index(self, sphere_index: int) -> Optional[int]:
        """The sphere set_manual_lbs_joint_weights also writes to: the unlocked rest twin, with Mirror edits on."""
        if not self._mirror_edits_enabled:
            return None
        twin_index = self._mirror_twin_at_rest(sphere_index)
        if twin_index is None or self.spheres[twin_index].locked:
            return None
        return twin_index

    def set_manual_lbs_joint_weights(self, sphere_index: int, weight_by_joint: Optional[Dict[int, float]]) -> None:
        """Give a sphere hand-set LBS weights {joint: weight}, normalised to sum 1; None derives them again.

        The rest centre stays: the weights change only how the sphere follows a pose, so at
        the rest pose nothing moves. With Mirror edits on, the twin (lbs_weight_twin_index)
        gets the same weights with left and right joints swapped. Only those spheres are
        posed again, so a dragged sphere elsewhere stays where it was left. Raises ValueError
        for a locked sphere, an unknown joint, a negative or non-finite weight, more than
        LBS_MAX_JOINTS joints, or weights that add up to 0.
        """
        if sphere_index < 0 or sphere_index >= len(self.spheres):
            return
        if self.spheres[sphere_index].locked:
            raise ValueError(f"sphere {sphere_index} is locked: unlock it to change its weights")
        joint_weights = None
        if weight_by_joint is not None:
            joint_count = len(MIRRORED_SMPL_JOINT)
            if self.skinning_weights is not None:
                joint_count = self.skinning_weights.shape[1]
            joint_weights = np.zeros(joint_count, dtype=np.float64)
            for joint, weight in weight_by_joint.items():
                if not 0 <= int(joint) < joint_count:
                    raise ValueError(f"joint {joint} does not exist (0 to {joint_count - 1})")
                if not np.isfinite(weight) or weight < 0:
                    raise ValueError(f"weight {weight} of joint {joint} must be a number >= 0")
                joint_weights[int(joint)] += float(weight)
            if np.count_nonzero(joint_weights) > LBS_MAX_JOINTS:
                raise ValueError(f"at most {LBS_MAX_JOINTS} joints per sphere, as the engine keeps")
            weight_sum = float(joint_weights.sum())
            if weight_sum <= 0.0:
                raise ValueError("the weights add up to 0: give at least one joint a weight above 0")
            joint_weights /= weight_sum

        edited_sphere_indices = [sphere_index]
        self.spheres[sphere_index].set_manual_lbs_joint_weights(joint_weights)
        twin_index = self.lbs_weight_twin_index(sphere_index)
        if twin_index is not None:
            mirrored_weights = None if joint_weights is None else joint_weights[list(MIRRORED_SMPL_JOINT)]
            self.spheres[twin_index].set_manual_lbs_joint_weights(mirrored_weights)
            edited_sphere_indices.append(twin_index)

        # Spheres without weights (Auto) derive them again here, at their unchanged rest centre.
        self.update_sphere_positions(redraw=False, sphere_indices=edited_sphere_indices)
        for connection in {
            connection for edited_index in edited_sphere_indices
            for connection in self._incident_connections(edited_index)
        }:
            connection.update_mesh()
        self.update_sphere_information_callback()
        self.mark_unsaved_changes()

    def update_sphere_positions(self, redraw: bool = True, sphere_indices=None):
        """Pose every bound sphere: rigid on its parent joint, or LBS when lbs_binding_enabled.

        redraw=False moves the spheres only, for a state that another call will draw.
        sphere_indices limits the posing to those spheres.
        """
        if self.skeleton is None or self.rest_skeleton is None:
            return
        posed_sphere_indices = None if sphere_indices is None else set(sphere_indices)
        skin_rotations, skin_translations = self._skinning_transforms()
        for i, sp in enumerate(self.spheres):
            if posed_sphere_indices is not None and i not in posed_sphere_indices:
                continue
            parent = sp.get_parent_joint()
            rest_offset = sp.get_rest_offset()
            if parent is None or rest_offset is None:
                continue

            current_joint_pos = self.skeleton.joints[parent]
            current_R = self.skeleton.get_joint_rotation(parent)
            p1 = current_joint_pos + np.dot(current_R, rest_offset)

            
            secondary = sp.get_secondary_joint()
            secondary_rest_offset = sp.get_secondary_rest_offset()
            lbs_weight = sp.get_lbs_weight()
            '''
            if (
                secondary is not None
                and secondary_rest_offset is not None
                and lbs_weight < 1.0
            ):
                current_joint_pos_2 = self.skeleton.joints[secondary]
                current_R_2 = self.skeleton.get_joint_rotation(secondary)
                p2 = current_joint_pos_2 + np.dot(current_R_2, secondary_rest_offset)
                new_center = lbs_weight * p1 + (1.0 - lbs_weight) * p2
            else:
            '''
            new_center = p1

            # LBS override: the rigid centre above stays the fallback, so with LBS off this
            # loop runs exactly the code it always ran.
            if skin_rotations is not None:
                blend = self._lbs_blend(i, skin_rotations, skin_translations)
                if blend is not None:
                    blend_rotation, blend_translation = blend
                    rest_center = self.rest_skeleton.transform_point(rest_offset, parent)
                    new_center = blend_rotation @ rest_center + blend_translation

            sp.set_center_force(new_center)

        if not redraw:
            return

        def _update_all_connection_meshes() -> None:
            for c in self.connections:
                c.update_mesh()

        #measure_time(_update_all_connection_meshes, label="update_mesh (all connections)")
        _update_all_connection_meshes()
        self.update_sphere_information_callback()

    def get_selected_sphere_index(self):
        return self.selected_sphere_index

    def get_selected_sphere_display_data(self):
        """UI: the selected sphere (one slot), or the spheres of the selected cone/triangle
        (one slot per sphere, in connection order)."""
        selected_connection = self.get_selected_connection()
        if selected_connection is not None:
            endpoint_indices = list(selected_connection.sphere_indices)
            endpoint_spheres = [self.spheres[i] for i in endpoint_indices]
            return {
                "sphere_index": None,
                "connection": selected_connection,
                "twin_index": None,
                "num_slots": len(endpoint_indices),
                "endpoint_indices": endpoint_indices,
                "centers": [endpoint_sphere.get_center().tolist() for endpoint_sphere in endpoint_spheres],
                "radii": [endpoint_sphere.get_radius() for endpoint_sphere in endpoint_spheres],
                "locked_per_sphere": [endpoint_sphere.locked for endpoint_sphere in endpoint_spheres],
                "selected_local_index": None,
                "incident_connections": [],
            }
        si = self.selected_sphere_index
        if si is None or not self.spheres:
            return None
        if si < 0 or si >= len(self.spheres):
            return None
        sp = self.spheres[si]
        incident = [list(c.sphere_indices) for c in self.connections if si in c.sphere_indices]
        return {
            "sphere_index": si,
            "twin_index": self.get_mirror_sphere_index(si, pos_tol=0.02),
            "num_slots": 1,
            "endpoint_indices": [si],
            "centers": [sp.get_center().tolist()],
            "radii": [sp.get_radius()],
            "locked_per_sphere": [sp.locked],
            "selected_local_index": 0,
            "incident_connections": incident,
        }

    def get_sphere_count(self):
        return len(self.spheres)

    def check_x_symmetry(self, pos_tol: float = 0.02, radius_tol: float = 1e-4):
        """Check mirror symmetry across X axis for spheres and connections.

        Returns:
            dict with:
              - ok: bool
              - mirror_of: dict[int, int]
              - issues: list[str]
        """
        n = len(self.spheres)
        issues: List[str] = []
        mirror_of: Dict[int, int] = {}
        used = set()

        centers = [np.asarray(s.get_center(), dtype=np.float64) for s in self.spheres]
        radii = [float(s.get_radius()) for s in self.spheres]

        for i in range(n):
            if i in mirror_of:
                continue
            ci = centers[i]
            target = np.array([-ci[0], ci[1], ci[2]], dtype=np.float64)

            best_j = None
            best_d = np.inf
            for j in range(n):
                if j in used and j != i:
                    continue
                cj = centers[j]
                d = float(np.linalg.norm(cj - target))
                if d <= pos_tol and d < best_d:
                    best_d = d
                    best_j = j

            if best_j is None:
                issues.append(
                    f"Sphere {i} at {ci.tolist()} has no mirrored twin near {target.tolist()} (tol={pos_tol})."
                )
                continue

            mirror_of[i] = best_j
            mirror_of[best_j] = i
            used.add(i)
            used.add(best_j)

            if abs(radii[i] - radii[best_j]) > radius_tol:
                issues.append(
                    f"Radius mismatch for pair ({i}, {best_j}): {radii[i]:.6f} vs {radii[best_j]:.6f} (tol={radius_tol})."
                )

        conn_set = {tuple(sorted(c.sphere_indices)) for c in self.connections}
        for conn in conn_set:
            mirrored = []
            missing_map = False
            for idx in conn:
                if idx not in mirror_of:
                    issues.append(
                        f"Connection {list(conn)} contains sphere {idx} with no mirrored twin."
                    )
                    missing_map = True
                    break
                mirrored.append(mirror_of[idx])
            if missing_map:
                continue
            mirrored_conn = tuple(sorted(mirrored))
            if mirrored_conn not in conn_set:
                issues.append(
                    f"Connection {list(conn)} is missing mirrored connection {list(mirrored_conn)}."
                )

        return {
            "ok": len(issues) == 0,
            "mirror_of": mirror_of,
            "issues": issues,
        }

    def select_previous_sphere(self):
        n = len(self.spheres)
        if n == 0:
            return
        si = self.selected_sphere_index
        if si is None:
            new_i = n - 1
        else:
            new_i = (si - 1) % n
        self._unhighlight_all()
        self.selected_sphere_index = new_i
        self.selected_connection = None
        self._pending_connection_spheres = []
        self._highlight_selection()
        self.update_sphere_information_callback()

    def select_next_sphere(self):
        n = len(self.spheres)
        if n == 0:
            return
        si = self.selected_sphere_index
        if si is None:
            new_i = 0
        else:
            new_i = (si + 1) % n
        self._unhighlight_all()
        self.selected_sphere_index = new_i
        self.selected_connection = None
        self._pending_connection_spheres = []
        self._highlight_selection()
        self.update_sphere_information_callback()

    def _indices_in_any_connection(self):
        s = set()
        for c in self.connections:
            for i in c.sphere_indices:
                s.add(i)
        return s

    def get_heatmap(self, mesh) -> np.ndarray:
        """Signed distance in metres from every mesh vertex to the sphere-mesh, negative inside.

        The plain minimum over every connection's capsuloid / prysmoid, the d that
        SMFitting's SphereMesh.closestSphere() reports. Spheres in no connection count as
        spheres, which SMFitting's meshes never have but a template edited here can.
        """
        points = np.asarray(mesh.points, dtype=np.float64)
        distances = np.full(len(points), np.inf)
        for connection in self.connections:
            np.minimum(distances, connection.get_distances(points), out=distances)
        in_any_connection = self._indices_in_any_connection()
        for sphere_index, sphere in enumerate(self.spheres):
            if sphere_index not in in_any_connection:
                lone_sphere_distances = np.linalg.norm(points - sphere.get_center(), axis=1) - sphere.get_radius()
                np.minimum(distances, lone_sphere_distances, out=distances)
        return distances

    def geometry_fingerprint(self) -> int:
        """A hash of every sphere's centre and radius and every connection's indices.

        Equal fingerprints mean nothing a distance query depends on has changed, which is
        how MainWindow decides whether the heatmap is stale.
        """
        sphere_state = np.array(
            [[*sphere.get_center(), sphere.get_radius()] for sphere in self.spheres], dtype=np.float64
        )
        connection_state = tuple(connection.sphere_indices for connection in self.connections)
        return hash((sphere_state.tobytes(), connection_state))

    # ---------------------------------------------------------------------------
    # Geometric sphere fitting
    # ---------------------------------------------------------------------------

    def fit_spheres_to_mesh(
        self,
        mesh,
        *,
        max_offset: float,
        band_max: float = 0.05,
        min_radius: float = 1e-3,
        max_outer: int = 60,
        protrusion_weight: float = 10.0,
        assign_radius_scale: float = 1.75,
        respect_locks: bool = True,
    ) -> Optional[dict]:
        """Least-squares fit every sphere to the mesh surface, capped by ``max_offset``.

        Delegates to ``src.sphere_fit.optimize_spheres``; see that module's docstring for
        the objective, the degenerate direction and what the two reported RMS figures mean.
        Topology is invariant: sphere count, order, connections and parent joints are
        untouched, and only ``center`` and ``radius`` are written back.

        ``protrusion_weight`` penalises a sphere poking through the surface harder than it
        penalises a gap. At 1 the fit is a plain surface fit, whose minimiser in radius is
        the mean assigned distance rather than the minimum, so every sphere inflates until
        it protrudes; larger values approach the inscribed sphere that is actually wanted.
        Expect the reported RMS to rise as it does, and judge the run by the
        negative-residual fraction instead.

        Locked spheres are frozen rather than dropped, so they keep covering their region
        of the surface during assignment while never being solved for.

        The band is computed from the sphere configuration and mesh as they stand when this
        is called. Comparing RMS figures across two calls is only meaningful when the body
        shape was the same for both, since a different shape gives a different band and
        therefore a different point population.

        Returns the optimiser ``info`` dict, or ``None`` when there is nothing to fit.
        """
        if mesh is None or not self.spheres:
            return None
        if self._uniform_radius_override_active:
            raise RuntimeError(
                "Turn off the uniform radius preview before fitting: it overrides the "
                "displayed radii, so the fitted values could not be seen or saved."
            )
        points = np.asarray(mesh.points, dtype=np.float64)
        if points.size == 0:
            return None

        centers = np.array([s.get_center() for s in self.spheres], dtype=np.float64)
        radii = np.array([s.get_radius() for s in self.spheres], dtype=np.float64)
        connections = [tuple(c.sphere_indices) for c in self.connections]
        frozen = (
            np.array([s.locked for s in self.spheres], dtype=bool)
            if respect_locks
            else np.zeros(len(self.spheres), dtype=bool)
        )

        band = select_band(points, centers, radii, connections, band_max=band_max)
        if band.size < 4:
            return None

        new_centers, new_radii, info = optimize_spheres(
            centers,
            radii,
            points[band],
            max_offset=float(max_offset),
            min_radius=float(min_radius),
            max_outer=int(max_outer),
            protrusion_weight=float(protrusion_weight),
            assign_radius_scale=float(assign_radius_scale),
            connections=connections,
            frozen=frozen,
        )

        for index, sphere in enumerate(self.spheres):
            if frozen[index]:
                continue
            sphere.set_center_force(new_centers[index])
            sphere.set_radius_force(float(new_radii[index]))
            parent = sphere.get_parent_joint()
            rest_offset = sphere.get_rest_offset()
            if self.skeleton is not None and parent is not None and rest_offset is not None:
                sphere.set_parent_joint(
                    parent, self._rest_offset_from_posed_center(index, sphere.get_center())
                )

        self._refresh_all_connection_meshes()
        self.update_sphere_information_callback()
        self.mark_unsaved_changes()

        info["band_size"] = int(band.size)
        info["mesh_size"] = int(points.shape[0])
        info["locked_skipped"] = int(np.count_nonzero(frozen))
        return info

    # ---------------------------------------------------------------------------
    # Beta-offset API
    # ---------------------------------------------------------------------------

    def clear_beta_offsets(self) -> None:
        """Forget the loaded beta offsets and what they added to the spheres."""
        self.offsets_pos = {}
        self.offsets_r = {}
        self._applied_offset_pos = None
        self._applied_offset_r = None
        self.applied_beta = np.zeros(10, dtype=np.float64)

    def has_beta_offsets_loaded(self) -> bool:
        """True after ``load_beta_offsets_from_dir`` successfully loaded CSVs."""
        return bool(self.offsets_pos) and self._applied_offset_pos is not None

    @staticmethod
    def _parse_beta_index(path: str) -> Optional[int]:
        """Extract the numeric index from a filename like 'beta3.csv' -> 3.

        Returns None if the name does not match the pattern.
        """
        import re
        name = os.path.basename(path)
        m = re.fullmatch(r"beta(\d+)\.csv", name, re.IGNORECASE)
        return int(m.group(1)) if m else None

    def _load_single_beta_csv(self, path: str, num_spheres: int) -> tuple:
        """Return (dp, dr) from one beta*.csv.

        dp shape (N, 3), dr shape (N,).  Rows whose sphere_id is out of range
        are skipped with a warning.  Sphere ids absent from the file stay zero.
        """
        dp = np.zeros((num_spheres, 3), dtype=np.float64)
        dr = np.zeros(num_spheres, dtype=np.float64)
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None or not _BETA_CSV_REQUIRED.issubset(reader.fieldnames):
                missing = _BETA_CSV_REQUIRED - set(reader.fieldnames or [])
                raise ValueError(f"missing columns {missing}")
            for row in reader:
                sid = int(row["sphere_id"])
                if 0 <= sid < num_spheres:
                    dp[sid] = [float(row["dx"]), float(row["dy"]), float(row["dz"])]
                    dr[sid] = float(row["dr"])
                else:
                    print(f"[warn] {path}: sphere_id {sid} out of range [0, {num_spheres}), skipped")
        return dp, dr

    def load_beta_offsets_from_dir(self, data_dir: str, require_every_sphere: bool = False) -> None:
        """Scan *data_dir* for beta*.csv files and load them as offset modes.

        Each file's name determines which SMPL beta slider it corresponds to:
        ``beta0.csv`` maps to beta[0], ``beta3.csv`` to beta[3], etc.
        Missing indices simply contribute zero offset for that slider.

        Replaces any previously loaded offsets. The spheres are not moved: the first load
        takes them as the shape of betas 0, a reload keeps what was already added.
        With require_every_sphere, CSVs made for another sphere count are not loaded: rows
        are matched to spheres by index, so they would land on the wrong ones.
        """
        n = len(self.spheres)
        if n == 0:
            print("[warn] load_beta_offsets_from_dir: no spheres loaded yet")
            return

        pattern = os.path.join(data_dir, "beta*.csv")
        paths = sorted(glob.glob(pattern))
        if not paths:
            print(f"[warn] load_beta_offsets_from_dir: no beta*.csv found in {data_dir}")
            return

        new_offsets_pos: Dict[int, np.ndarray] = {}
        new_offsets_r:   Dict[int, np.ndarray] = {}
        for p in paths:
            beta_idx = self._parse_beta_index(p)
            if beta_idx is None:
                print(f"[warn] skipping {p}: cannot parse beta index from filename")
                continue
            try:
                if require_every_sphere:
                    with open(p, newline="") as offsets_file:
                        row_count = sum(1 for _ in csv.DictReader(offsets_file))
                    if row_count != n:
                        print(f"[warn] beta offsets not loaded: {p} has {row_count} rows, {n} spheres")
                        return
                dp, dr = self._load_single_beta_csv(p, n)
                new_offsets_pos[beta_idx] = dp
                new_offsets_r[beta_idx]   = dr
                print(f"  loaded beta{beta_idx} offset: {p}")
            except Exception as exc:
                print(f"[warn] skipping {p}: {exc}")

        if not new_offsets_pos:
            print("[warn] load_beta_offsets_from_dir: no valid CSV files loaded")
            return

        self.offsets_pos = new_offsets_pos
        self.offsets_r   = new_offsets_r

        if self._applied_offset_r is None:
            # First load: the spheres have the shape their file was saved in.
            self.applied_beta = self.loaded_file_beta.copy()
            self._applied_offset_pos, self._applied_offset_r = self._beta_offset_totals(self.applied_beta)
        else:
            # A reload: keep what the spheres carry; added spheres carry nothing.
            kept = min(n, len(self._applied_offset_r))
            applied_pos = np.zeros((n, 3), dtype=np.float64)
            applied_r = np.zeros(n, dtype=np.float64)
            applied_pos[:kept] = self._applied_offset_pos[:kept]
            applied_r[:kept] = self._applied_offset_r[:kept]
            self._applied_offset_pos, self._applied_offset_r = applied_pos, applied_r
        indices = sorted(new_offsets_pos.keys())
        print(f"Beta offsets ready: indices {indices}, {n} spheres")

    def _beta_offset_totals(self, betas_np) -> tuple:
        """(N, 3) centre and (N,) radius amounts the loaded offsets add at betas_np."""
        total_pos = np.zeros_like(next(iter(self.offsets_pos.values())))
        total_r = np.zeros_like(next(iter(self.offsets_r.values())))
        for k, dp in self.offsets_pos.items():
            if k < len(betas_np):
                total_pos += betas_np[k] * dp
                total_r   += betas_np[k] * self.offsets_r[k]
        return total_pos, total_r

    def apply_beta_offsets(self, beta, redraw: bool = True) -> None:
        """Move the spheres from the betas they have to *beta* along the loaded offsets.

        beta : array-like of length >= 1  (torch.Tensor or numpy array).
               Each loaded beta{k}.csv is multiplied by beta[k].
               Indices with no CSV file contribute zero.

        Only the difference is added, on top of what the sphere holds now, so manual edits
        survive the sliders and a pose change (same betas) touches nothing. A moved sphere is
        rebound there, so later FK keeps it. The offsets were fitted in the star pose: call
        this with the spheres in that pose (MainWindow._apply_current_beta sees to it).
        redraw=False leaves the connection meshes to the caller.
        """
        if not self.has_beta_offsets_loaded():
            return

        # Convert beta to a plain float64 numpy vector (a copy: the sliders edit theirs in place).
        if hasattr(beta, "detach"):
            beta = beta.detach().cpu().numpy()
        betas_np = np.array(beta, dtype=np.float64).ravel()
        if np.array_equal(betas_np, self.applied_beta):
            return

        target_pos, target_r = self._beta_offset_totals(betas_np)

        for i in range(min(len(self.spheres), len(target_r))):
            sphere = self.spheres[i]
            unshaped_radius = self._base_radius(i) - self._applied_offset_r[i]
            new_radius = max(float(unshaped_radius + target_r[i]), _MIN_RADIUS_BETA)
            self._applied_offset_r[i] = new_radius - unshaped_radius
            if self._uniform_radius_override_active:
                self._pre_uniform_radius_by_index[i] = new_radius
            else:
                sphere.set_radius_force(new_radius)

            shift = target_pos[i] - self._applied_offset_pos[i]
            if not shift.any():
                continue
            self._applied_offset_pos[i] = target_pos[i]
            new_center = sphere.get_center() + shift
            sphere.set_center_force(new_center)
            parent = sphere.get_parent_joint()
            if parent is not None and self.skeleton is not None and self.rest_skeleton is not None:
                sphere.set_parent_joint(parent, self._rest_offset_from_posed_center(i, new_center))
        self.applied_beta = betas_np

        self._apply_uniform_radius_preview()
        if not redraw:
            return
        for c in self.connections:
            c.update_mesh()
        self.update_sphere_information_callback()

    def save_to_json(self, filepath):
        spheres_out = []
        for sp in self.spheres:
            pj = sp.get_parent_joint()
            ro = sp.get_rest_offset()
            sj = sp.get_secondary_joint()
            sro = sp.get_secondary_rest_offset()
            spheres_out.append(
                {
                    "center": sp.get_center().tolist(),
                    "radius": float(sp.get_radius()),
                    "parent_joint": int(pj) if pj is not None else None,
                    "rest_offset": ro.tolist() if ro is not None else None,
                    "secondary_joint": int(sj) if sj is not None else None,
                    "secondary_rest_offset": sro.tolist() if sro is not None else None,
                    "lbs_weight": float(sp.get_lbs_weight()),
                    "rest_radius": sp.get_rest_radius(),
                    "nearest_vertex_index": sp.get_nearest_vertex_index(),
                    "locked": bool(sp.locked),
                }
            )
            if sp.has_manual_lbs_joint_weights():
                # Optional, hand-set spheres only; derived weights are re-derived on load.
                manual_weights = sp.get_lbs_joint_weights()
                spheres_out[-1]["lbs_joint_weights"] = {
                    str(joint): float(manual_weights[joint]) for joint in np.flatnonzero(manual_weights)
                }
        connections_out = [{"indices": list(c.sphere_indices)} for c in self.connections]
        payload = {
            "version": JSON_VERSION,
            "spheres": spheres_out,
            "connections": connections_out,
        }
        if self.applied_beta.any():
            # The spheres carry the offsets of these betas; a load must not add them again.
            payload["beta"] = self.applied_beta.tolist()
        with open(filepath, "w") as f:
            json.dump(payload, f, indent=2)
        self.clear_unsaved_changes()
        print(f"Sphere configuration saved to {filepath}")

    def _read_spheremesh_payload(self, filepath):
        path = Path(filepath)
        if not path.is_file():
            print(f"No file at {filepath}, skipping load")
            return None
        with open(path, "r") as f:
            data = json.load(f)
        if not isinstance(data, dict) or "spheres" not in data or "connections" not in data:
            raise ValueError(
                f"{filepath} must be an object with 'spheres' and 'connections' (new format only)"
            )
        return data

    def _build_from_payload(self, data, clear_existing: bool = True, with_connections: bool = True):
        base_index = 0
        if clear_existing:
            self.plotter.clear_sphere_widgets()
            for c in self.connections:
                c.delete()
            self.connections.clear()
            for s in self.spheres:
                s.delete_widget()
            self.spheres.clear()
            self.clear_beta_offsets()
            self.loaded_file_beta = np.array(data.get("beta", [0.0] * 10), dtype=np.float64)
            self._pre_uniform_radius_by_index.clear()
            self.selected_sphere_index = None
        else:
            base_index = len(self.spheres)
        self.selected_connection = None

        for entry in data["spheres"]:
            center = _trim_center_xyz_3decimals(entry["center"])
            radius = float(entry["radius"])
            locked = bool(entry.get("locked", False))
            pj = entry.get("parent_joint")
            ro = entry.get("rest_offset")
            sj = entry.get("secondary_joint")
            sro = entry.get("secondary_rest_offset")
            lbs_w = entry.get("lbs_weight")
            rr = entry.get("rest_radius")
            nvi = entry.get("nearest_vertex_index")

            callback_ref = {"sphere": None}

            def _cb(pos, _ref=callback_ref):
                sphere_ref = _ref["sphere"]
                if sphere_ref is None:
                    return
                try:
                    i = self.spheres.index(sphere_ref)
                except ValueError:
                    return
                self._on_sphere_interaction(i, pos)

            sp = ManagedSphere(
                self.plotter,
                center,
                radius,
                interaction_callback=_cb,
                normal_color=self.normal_color,
                selected_color=self.selected_color,
                locked_color=self.locked_color,
                locked_selected_color=self.locked_selected_color,
                opacity=self.spheremesh_opacity,
            )
            if pj is not None and ro is not None:
                sp.set_parent_joint(int(pj), np.array(ro, dtype=np.float64))
            elif pj is not None:
                sp.set_parent_joint(int(pj), None)
            if sj is not None and sro is not None:
                sp.set_secondary_joint(
                    int(sj),
                    np.array(sro, dtype=np.float64),
                    float(lbs_w) if lbs_w is not None else 1.0,
                )
            sp.set_rest_radius(rr)
            sp.set_nearest_vertex_index(nvi)
            sp.set_locked(locked)
            manual_weight_by_joint = entry.get("lbs_joint_weights")
            if manual_weight_by_joint:
                manual_weights = np.zeros(len(MIRRORED_SMPL_JOINT), dtype=np.float64)
                for joint, weight in manual_weight_by_joint.items():
                    manual_weights[int(joint)] = float(weight)
                sp.set_manual_lbs_joint_weights(manual_weights / manual_weights.sum())
            sp.set_random_color(self._scheme_color_for_sphere())
            callback_ref["sphere"] = sp
            self.spheres.append(sp)

        if with_connections:
            for conn_entry in data["connections"]:
                idxs = tuple(int(i) for i in conn_entry["indices"])
                if len(idxs) not in (2, 3) or len(set(idxs)) != len(idxs):
                    raise ValueError(f"Invalid connection indices: {idxs}")
                mapped = tuple(i + base_index for i in idxs)
                nsp = len(self.spheres)
                for i in mapped:
                    if i < 0 or i >= nsp:
                        raise ValueError(f"Connection index out of range: {i}")
                conn = SphereConnection(
                    self.plotter,
                    mapped,
                    self,
                    normal_color=self.normal_color,
                    selected_color=self.selected_color,
                    locked_color=self.locked_color,
                    locked_selected_color=self.locked_selected_color,
                    opacity=self.spheremesh_opacity,
                )
                #print(f"[DEBUG] Connection created (load/import): {mapped}")
                conn.set_random_color(self._scheme_color_for_connection(conn))
                if self.spheremesh_visible:
                    conn.set_visibility(True)
                conn.set_connector_visibility(self.sphere_widgets_visible)
                self.connections.append(conn)

        for i in range(base_index, len(self.spheres)):
            if self.spheres[i].get_rest_offset() is None:
                self.assign_parent_joint(i)

        if clear_existing:
            self._apply_uniform_radius_preview()  # Inflate on: preview the new spheres too

        if self.spheres:
            self.selected_sphere_index = len(self.spheres) - 1
        self._highlight_selection()
        self.set_sphere_widget_visibility(self.sphere_widgets_visible)
        self.update_sphere_information_callback()

    def load_from_json(self, filepath):
        data = self._read_spheremesh_payload(filepath)
        if data is None:
            return
        self._build_from_payload(data, clear_existing=True)
        self.clear_unsaved_changes()
        print(f"Sphere configuration loaded from {filepath}")

    def append_from_json(self, filepath):
        data = self._read_spheremesh_payload(filepath)
        if data is None:
            return
        self._build_from_payload(data, clear_existing=False)
        self.mark_unsaved_changes()
        print(f"Sphere configuration appended from {filepath}")

    def append_spheres_only_from_json(self, filepath):
        """Append spheres from file without importing any of its connections."""
        data = self._read_spheremesh_payload(filepath)
        if data is None:
            return
        self._build_from_payload(data, clear_existing=False, with_connections=False)
        self.mark_unsaved_changes()
        print(f"Spheres (no connections) appended from {filepath}")
