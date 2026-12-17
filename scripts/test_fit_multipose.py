"""Tests for scripts/fit_multipose.py and the template it produced, data/template_male_multipose.txt.

Pins the script's own copies of shared rules to their originals: distances against
src/topology/bumpers.py, posed skin and spheres against the tool's MainWindow (not shown).
Then the gradient against finite differences, and the delivered template against the startup one
on every pose of data/random_pose.csv, which the fit did not use.

Run with: uv run python scripts/test_fit_multipose.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pyvista as pv
import torch as tc

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts"))

from PyQt6.QtWidgets import QApplication  # noqa: E402

import fit_multipose as multipose  # noqa: E402
from src.smpl_models import MALE, load_smpl_model  # noqa: E402
from src.topology.bumpers import prysmoid_distances, round_cone_distances  # noqa: E402
from src.ui_widgets import MainWindow, set_non_interactive  # noqa: E402

STARTUP_PATH = REPOSITORY_ROOT / "data" / "template.txt"
MULTIPOSE_PATH = REPOSITORY_ROOT / "data" / "template_male_multipose.txt"
MULTIPOSE_TPOSE_PATH = REPOSITORY_ROOT / "data" / "template_male_multipose_tpose.txt"
TOOL_TOLERANCE = 1e-6       # m; the tool poses the skin in double precision, its VTK points are float32
failures: list[str] = []


def check(condition: bool, label: str, detail: str = "") -> None:
    """Print one [PASS]/[FAIL] line and remember the failures."""
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}" + (f"  ({detail})" if detail else ""))
    if not condition:
        failures.append(label)


def test_distances(spheres, edges, triangles) -> None:
    """The batched distance equals the smallest exact distance of the single primitives."""
    points = np.random.default_rng(0).uniform(-0.6, 0.6, (3000, 3))
    centers, radii = spheres[:, :3], spheres[:, 3]
    exact = np.minimum(
        round_cone_distances(points, centers[edges[:, 0]], radii[edges[:, 0]], centers[edges[:, 1]], radii[edges[:, 1]]).min(1),
        prysmoid_distances(points, centers[triangles], radii[triangles]).min(1))
    distances, sphere_indices, sphere_weights = (result[0].numpy() for result in multipose.distance_to_spheremesh(
        tc.tensor(points)[None], tc.tensor(centers)[None], tc.tensor(radii), tc.tensor(edges), tc.tensor(triangles)))
    error = np.abs(distances - exact).max()
    check(error < 1e-8, "distances match bumpers.py", f"max {error:.1e} m over {len(points)} points")
    blended = np.einsum("pk,pkj->pj", sphere_weights, spheres[sphere_indices])
    error = np.abs(np.linalg.norm(points - blended[:, :3], axis=1) - blended[:, 3] - distances).max()
    check(error < 1e-8, "the returned blend is the closest sphere", f"max {error:.1e} m")


def test_against_tool(body, tpose_spheres, pose) -> MainWindow:
    """Skin and sphere centres under a pose are the tool's, with the tool binding at the T-pose.

    Returns the window: never shown, it must outlive the checks or its OpenGL callbacks fail.
    """
    set_non_interactive(True)
    window = MainWindow(load_smpl_model(MALE), MALE)
    manager = window.sphere_manager
    shown_spheres = lambda: np.array([[*sphere.get_center(), sphere.get_radius()] for sphere in manager.spheres])
    window._load_spheremesh_file(MULTIPOSE_PATH)
    window._on_theta_changed(tc.zeros_like(window.theta))
    largest_move = np.linalg.norm(shown_spheres()[:, :3] - tpose_spheres[:, :3], axis=1).max()
    check(largest_move < 5e-3, "the tool takes the star file back to the T-pose file", f"max {largest_move * 1000:.1f} mm")
    for sphere_index in range(len(manager.spheres)):
        manager.assign_parent_joint(sphere_index)
    rest_spheres = shown_spheres()
    window._on_theta_changed(tc.tensor(pose, dtype=window.theta.dtype).reshape(window.theta.shape))
    center_error = np.abs(shown_spheres() - multipose.pose_spheres(body, rest_spheres, pose)).max()
    check(center_error < TOOL_TOLERANCE, "posed spheres match the tool", f"max {center_error:.1e} m")
    skin_points = np.asarray(pv.wrap(window.mesh_actor.GetMapper().GetInput()).points)
    skin_error = np.abs(skin_points - body.posed_vertices(*body.skinning_transforms(pose))[0]).max()
    check(skin_error < TOOL_TOLERANCE, "posed skin matches the tool", f"max {skin_error:.1e} m")
    manager.has_unsaved_changes = False
    return window


def test_gradient(fit, spheres) -> None:
    """The gradient of half the energy matches finite differences (median: the binding itself has jumps)."""
    _, gradient = fit.normal_equations(spheres)
    unknowns = np.random.default_rng(1).choice(spheres.size, 40, replace=False)
    errors = []
    for unknown in unknowns:
        shift = np.zeros(spheres.size)
        shift[unknown] = 1e-6
        shift = shift.reshape(spheres.shape)
        numeric = (fit.energy(spheres + shift) - fit.energy(spheres - shift)) / 4e-6
        errors.append(abs(numeric - gradient[unknown]) / np.abs(gradient).max())
    check(np.median(errors) < 0.01, "gradient matches finite differences", f"median relative error {np.median(errors):.1e}")


def main() -> int:
    """Run every check; 1 when one failed."""
    application = QApplication.instance() or QApplication(sys.argv)  # noqa: F841 (Qt needs it alive)
    body = multipose.SkinnedBody()
    star_spheres, connection_lines = multipose.read_engine_text(MULTIPOSE_PATH)
    tpose_spheres, _ = multipose.read_engine_text(MULTIPOSE_TPOSE_PATH)
    startup_spheres, startup_lines = multipose.read_engine_text(STARTUP_PATH)
    check(connection_lines == startup_lines, "same topology as the startup template", f"{len(star_spheres)} spheres")
    edges, triangles = multipose.primitives_of(connection_lines)
    poses = np.loadtxt(REPOSITORY_ROOT / "data" / "random_pose.csv", delimiter=",", skiprows=1)
    test_distances(tpose_spheres, edges, triangles)
    margin = body.binding_margins(tpose_spheres[:, :3]).min()
    check(margin >= multipose.MIN_BINDING_MARGIN - 1e-5, "no sphere's parent joint is a toss-up", f"smallest margin {margin * 1000:.2f} mm")
    window = test_against_tool(body, tpose_spheres, poses[[4]])  # noqa: F841

    two_sided = ~np.isin(body.dominant_joints, multipose.ONE_SIDED_JOINTS)
    skin = multipose.PosedSkin(body, poses)
    startup_rest = multipose.unpose_spheres(body, startup_spheres, multipose.STAR_POSE)
    fit = multipose.MultiPoseFit(body, skin, edges, triangles, startup_rest, (), two_sided)
    test_gradient(fit, startup_rest)
    shown_area = (skin.areas * skin.visible)[:, two_sided]
    outside = [100 * (shown_area * (fit.distances(spheres, multipose.JOINT_COUNT)[:, two_sided] < -0.005)).sum(1) / shown_area.sum(1)
               for spheres in (startup_rest, tpose_spheres)]
    check(bool((outside[1] < outside[0]).all()), "less skin with more than 5 mm sticking out, in every pose",
          f"mean {outside[0].mean():.1f}% -> {outside[1].mean():.1f}%, {len(poses)} poses")
    print("FAILED: " + ", ".join(failures) if failures else "All checks passed.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
