"""End-to-end check of hand-edited LBS joint weights (InfoPanel, "Selected sphere") on a real MainWindow.

Covers: the rows show the derived weights strongest first, and the overlay keeps its width;
Apply (button and Enter) stores the typed weights normalised, keeps the rest centre, poses the
sphere with them, mirrors them to the twin named in the status line with left and right joints
swapped, and leaves every other sphere where it was; bad input (a non-number, a negative, all
zero, a weight without a joint, a joint without a weight) is refused and left in the fields; a
pose tick does not overwrite what is being typed; hand-set weights survive a pose change, a
beta change, Reassign all parents and a posed centre edit, and a JSON save and load; Auto gives
the sphere back to derived weights; locks are respected (sphere and twin); a midline sphere has
no twin; Mirror edits off leaves the twin alone; the rows hide for a connection or no
selection, and are disabled for an unbound sphere; LBS off says so and moves nothing.

Runs with ui_widgets.set_non_interactive(True) so no modal waits for a human. Clicks and key
presses are simulated Qt events; nothing here was looked at by eye.

Run with: python scripts/test_lbs_weight_editing.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch as tc

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from src.smpl_models import MALE, load_smpl_model  # noqa: E402
from src.sphere_manager import MIRRORED_SMPL_JOINT  # noqa: E402
from src.ui_widgets import MainWindow, set_non_interactive  # noqa: E402

LEFT_COLLAR, LEFT_SHOULDER, SPINE3 = 13, 16, 9
POSE_ROW_USED = 5   # row of data/random_pose.csv the posed checks run on
failures: list[str] = []


def check(condition: bool, label: str, detail: str = "") -> None:
    """Print one [PASS]/[FAIL] line and remember the failures."""
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}" + (f"  ({detail})" if detail else ""))
    if not condition:
        failures.append(label)


def rest_center(manager, sphere_index: int) -> np.ndarray:
    """The sphere's bound centre at the rest pose."""
    sphere = manager.spheres[sphere_index]
    return manager.rest_skeleton.transform_point(sphere.get_rest_offset(), sphere.get_parent_joint())


def expected_lbs_center(manager, sphere_index: int, joint_weights: np.ndarray) -> np.ndarray:
    """Σ w_k (R_k c_rest + t_k) under the current pose, written out."""
    rotations, translations = manager._skinning_transforms()
    blend_rotation = np.einsum("k,kij->ij", joint_weights, rotations)
    return blend_rotation @ rest_center(manager, sphere_index) + joint_weights @ translations


def weights_vector(weight_by_joint: dict) -> np.ndarray:
    """(24,) weights from {joint: weight}."""
    joint_weights = np.zeros(24)
    for joint, weight in weight_by_joint.items():
        joint_weights[joint] = weight
    return joint_weights


def select_sphere(window, app, sphere_index) -> None:
    """Select one sphere (or nothing for None) and refresh the InfoPanel, as a click does."""
    manager = window.sphere_manager
    manager.selected_connection = None
    manager.selected_sphere_index = sphere_index
    window.info_panel.update_selected_info()
    app.processEvents()


def fill_rows(info_panel, rows) -> None:
    """Type (joint, weight text) pairs into the weight rows; the rest are cleared."""
    for row_index, (joint_combo, weight_edit) in enumerate(
        zip(info_panel.lbs_weight_joint_combos, info_panel.lbs_weight_edits)
    ):
        joint, weight_text = rows[row_index] if row_index < len(rows) else (-1, "")
        joint_combo.setCurrentIndex(joint_combo.findData(joint))
        weight_edit.setText(weight_text)


def shown_rows(info_panel) -> list[tuple[int, float]]:
    """The (joint, weight) pairs the rows show."""
    rows = []
    for joint_combo, weight_edit in zip(info_panel.lbs_weight_joint_combos, info_panel.lbs_weight_edits):
        if joint_combo.currentData() >= 0:
            rows.append((joint_combo.currentData(), float(weight_edit.text().replace(",", "."))))
    return rows


def pose(window, app, theta) -> None:
    """Apply theta through the theta-slider handler."""
    window._on_theta_changed(theta.clone())
    app.processEvents()


def main() -> int:
    """Run every check on one MainWindow; 1 if any failed."""
    set_non_interactive(True)
    app = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow(load_smpl_model(MALE), MALE)
    window.resize(1400, 900)
    window.show()
    window.theta_slider_group.setChecked(True)   # expanded, or its LBS checkbox is disabled
    app.processEvents()
    manager = window.sphere_manager
    info_panel = window.info_panel
    star_theta = window.theta.clone()
    posed_theta = window.theta_slider_group.random_pose_rows[POSE_ROW_USED].clone()
    check(manager.lbs_binding_enabled, "the GUI starts with LBS on")

    # A left shoulder sphere with a twin: the case the user edits.
    edited_index = next(
        index for index, sphere in enumerate(manager.spheres)
        if sphere.get_parent_joint() == LEFT_SHOULDER and manager.get_mirror_sphere_index(index) is not None
    )
    twin_index = manager.get_mirror_sphere_index(edited_index)
    print(f"Loaded {manager.get_sphere_count()} spheres; editing sphere {edited_index}, twin {twin_index}")

    # ---------------------------------------------------------------------------------
    print("\nShown weights")
    select_sphere(window, app, edited_index)
    check(info_panel.lbs_weights_widget.isVisible(), "the weight rows show for a selected sphere")
    derived_weights = manager.spheres[edited_index].get_lbs_joint_weights()
    shown = shown_rows(info_panel)
    expected_order = [int(joint) for joint in np.argsort(-derived_weights) if derived_weights[joint] > 0]
    check([joint for joint, _ in shown] == expected_order, "rows list the derived joints, strongest first",
          f"{shown}")
    shown_error = max(abs(weight - derived_weights[joint]) for joint, weight in shown)
    check(shown_error <= 5e-4, "rows show the derived weights to 3 decimals", f"max error {shown_error:.1e}")
    check("auto" in info_panel.lbs_weights_status_label.text(), "status says auto",
          info_panel.lbs_weights_status_label.text())
    check(not info_panel.lbs_weights_auto_button.isEnabled(), "Auto disabled while the weights are derived")
    check(f"twin #{twin_index}" in info_panel.lbs_weights_status_label.text(), "status names the twin Apply also sets",
          info_panel.lbs_weights_status_label.text())
    sphere_panel_width = info_panel.width()
    select_sphere(window, app, None)
    check(info_panel.width() == sphere_panel_width, "the overlay is as wide with a sphere selected as with none",
          f"{sphere_panel_width} px and {info_panel.width()} px")
    select_sphere(window, app, edited_index)

    # ---------------------------------------------------------------------------------
    print("\nApply")
    manager.clear_unsaved_changes()
    rest_before = rest_center(manager, edited_index)
    twin_rest_before = rest_center(manager, twin_index)
    # A sphere dragged elsewhere (no rebinding yet) must stay where it was left.
    dragged_index = next(index for index in range(manager.get_sphere_count()) if index not in (edited_index, twin_index))
    dragged_center = manager.spheres[dragged_index].get_center() + np.array([0.03, 0.0, 0.0])
    manager.spheres[dragged_index].set_center_force(dragged_center)
    fill_rows(info_panel, [(LEFT_COLLAR, "0,5"), (LEFT_SHOULDER, "0.25"), (SPINE3, "0.25")])
    info_panel.lbs_weights_apply_button.click()
    app.processEvents()
    dragged_move = float(np.linalg.norm(manager.spheres[dragged_index].get_center() - dragged_center))
    check(dragged_move < 1e-12, f"Apply leaves other spheres alone (sphere {dragged_index}, dragged 30 mm, stays)",
          f"{dragged_move:.1e} m")
    typed_weights = weights_vector({LEFT_COLLAR: 0.5, LEFT_SHOULDER: 0.25, SPINE3: 0.25})
    edited_sphere = manager.spheres[edited_index]
    check(edited_sphere.has_manual_lbs_joint_weights()
          and np.allclose(edited_sphere.get_lbs_joint_weights(), typed_weights, atol=1e-12),
          "the sphere holds the typed weights, marked hand-set ('0,5' read as 0.5)")
    check(manager.has_unsaved_changes, "Apply sets the unsaved flag")
    check("by hand" in info_panel.lbs_weights_status_label.text() and info_panel.lbs_weights_auto_button.isEnabled(),
          "status says set by hand, Auto enabled", info_panel.lbs_weights_status_label.text())
    rest_move = float(np.linalg.norm(rest_center(manager, edited_index) - rest_before))
    check(rest_move < 1e-12, "the rest centre stays", f"{rest_move:.1e} m")
    mirrored_weights = typed_weights[list(MIRRORED_SMPL_JOINT)]
    twin_sphere = manager.spheres[twin_index]
    check(twin_sphere.has_manual_lbs_joint_weights()
          and np.allclose(twin_sphere.get_lbs_joint_weights(), mirrored_weights, atol=1e-12)
          and mirrored_weights[14] == 0.5 and mirrored_weights[17] == 0.25,
          "Mirror edits: the twin gets right collar 0.5, right shoulder 0.25, spine3 0.25")
    twin_rest_move = float(np.linalg.norm(rest_center(manager, twin_index) - twin_rest_before))
    check(twin_rest_move < 1e-12, "the twin's rest centre stays", f"{twin_rest_move:.1e} m")

    pose(window, app, posed_theta)
    pose_error = float(np.linalg.norm(edited_sphere.get_center() - expected_lbs_center(manager, edited_index, typed_weights)))
    check(pose_error < 1e-9, f"CSV pose {POSE_ROW_USED}: the sphere sits at the blend of the typed weights",
          f"error {pose_error:.1e} m")
    derived_center = expected_lbs_center(manager, edited_index, derived_weights)
    check(float(np.linalg.norm(edited_sphere.get_center() - derived_center)) > 1e-3,
          "and that is not where the derived weights would put it",
          f"{1000 * np.linalg.norm(edited_sphere.get_center() - derived_center):.1f} mm apart")
    pose(window, app, tc.zeros(72, dtype=tc.float64))
    rest_pose_error = float(np.linalg.norm(edited_sphere.get_center() - rest_before))
    check(rest_pose_error < 1e-9, "at theta 0 the sphere is at its rest centre", f"{rest_pose_error:.1e} m")

    print("\nNormalising, Enter, bad input")
    fill_rows(info_panel, [(LEFT_COLLAR, "2"), (LEFT_SHOULDER, "1")])
    QTest.keyClick(info_panel.lbs_weight_edits[1], Qt.Key.Key_Return)
    app.processEvents()
    normalised_weights = weights_vector({LEFT_COLLAR: 2 / 3, LEFT_SHOULDER: 1 / 3})
    check(np.allclose(edited_sphere.get_lbs_joint_weights(), normalised_weights, atol=1e-12),
          "Enter in a weight field applies; 2 and 1 become 2/3 and 1/3")
    check([round(weight, 3) for _, weight in shown_rows(info_panel)] == [0.667, 0.333],
          "rows show the normalised weights", f"{shown_rows(info_panel)}")
    for bad_rows, reason in (
        ([(LEFT_COLLAR, "abc")], "not a number"),
        ([(LEFT_COLLAR, "-1"), (LEFT_SHOULDER, "1")], "negative"),
        ([(LEFT_COLLAR, "0")], "all zero"),
        ([], "no row"),
        ([(LEFT_COLLAR, "1"), (-1, "0.5")], "a weight without a joint"),
        ([(LEFT_COLLAR, "1"), (LEFT_SHOULDER, "")], "a joint without a weight"),
    ):
        fill_rows(info_panel, bad_rows)
        info_panel.lbs_weights_apply_button.click()
        app.processEvents()
        check(np.allclose(edited_sphere.get_lbs_joint_weights(), normalised_weights, atol=1e-12)
              and info_panel.lbs_weights_status_label.text().startswith("Not applied"),
              f"{reason}: refused, weights unchanged", info_panel.lbs_weights_status_label.text())
    fill_rows(info_panel, [(LEFT_COLLAR, "1"), (LEFT_SHOULDER, "0.5")])
    info_panel.lbs_weight_joint_combos[1].setCurrentIndex(0)
    check(info_panel.lbs_weight_edits[1].text() == "", "picking '-' for a joint clears its weight")
    fill_rows(info_panel, [(LEFT_COLLAR, "abc")])
    pose(window, app, posed_theta)
    check(info_panel.lbs_weight_edits[0].text() == "abc",
          "a pose tick leaves what is being typed in the fields")
    fill_rows(info_panel, [(LEFT_COLLAR, "0.5"), (LEFT_SHOULDER, "0.25"), (SPINE3, "0.25")])
    info_panel.lbs_weights_apply_button.click()
    app.processEvents()

    # ---------------------------------------------------------------------------------
    print("\nLifetime")
    pose(window, app, star_theta)
    check(np.allclose(edited_sphere.get_lbs_joint_weights(), typed_weights, atol=1e-12),
          "a pose change keeps them")
    nudged_beta = window.beta.clone()
    nudged_beta[0] += 0.5
    window._on_beta_changed(nudged_beta)
    app.processEvents()
    check(edited_sphere.has_manual_lbs_joint_weights()
          and np.allclose(edited_sphere.get_lbs_joint_weights(), typed_weights, atol=1e-12),
          "a beta change keeps them (derived ones are re-derived)")
    window._on_beta_changed(tc.zeros(10, dtype=window.beta.dtype))
    app.processEvents()
    window.reassign_all_parent_joints_clicked()
    app.processEvents()
    check(edited_sphere.has_manual_lbs_joint_weights()
          and np.allclose(edited_sphere.get_lbs_joint_weights(), typed_weights, atol=1e-12),
          "Reassign all parents keeps them")

    pose(window, app, posed_theta)
    select_sphere(window, app, edited_index)
    info_panel.sphere1_center_x.setValue(info_panel.sphere1_center_x.value() + 0.01)
    app.processEvents()
    typed_center = np.array([info_panel.sphere1_center_x.value(), info_panel.sphere1_center_y.value(),
                             info_panel.sphere1_center_z.value()])
    pose(window, app, posed_theta)
    round_trip_error = float(np.linalg.norm(edited_sphere.get_center() - typed_center))
    check(round_trip_error < 1e-9 and np.allclose(edited_sphere.get_lbs_joint_weights(), typed_weights, atol=1e-12),
          "posed centre edit: the sphere stays where typed, its weights untouched",
          f"error {round_trip_error:.1e} m")
    # Back where it was: the template's pair is already 11 mm off mirror at rest, and 10 mm
    # more would put the twin outside Mirror edits' 20 mm tolerance for the checks below.
    info_panel.sphere1_center_x.setValue(info_panel.sphere1_center_x.value() - 0.01)
    app.processEvents()
    twin_found = manager._mirror_twin_at_rest(edited_index)
    check(twin_found == twin_index, f"under CSV pose {POSE_ROW_USED} the twin is still found by rest centres",
          f"found {twin_found}; by shown centres: {manager.get_mirror_sphere_index(edited_index)}")

    # ---------------------------------------------------------------------------------
    print("\nAuto")
    rest_before_auto = rest_center(manager, edited_index)
    manager.clear_unsaved_changes()
    info_panel.lbs_weights_auto_button.click()
    app.processEvents()
    check(manager.has_unsaved_changes, "Auto sets the unsaved flag")
    rederived_weights, _ = manager._derive_lbs_joint_weights(edited_index)
    check(not edited_sphere.has_manual_lbs_joint_weights()
          and np.allclose(edited_sphere.get_lbs_joint_weights(), rederived_weights, atol=1e-12),
          "Auto: the weights are derived from the skin again")
    check(not twin_sphere.has_manual_lbs_joint_weights(),
          f"Auto reaches the twin with Mirror edits on, under the asymmetric CSV pose {POSE_ROW_USED}")
    check(float(np.linalg.norm(rest_center(manager, edited_index) - rest_before_auto)) < 1e-12,
          "Auto keeps the rest centre")
    check("auto" in info_panel.lbs_weights_status_label.text() and not info_panel.lbs_weights_auto_button.isEnabled(),
          "status says auto again, Auto disabled", info_panel.lbs_weights_status_label.text())

    window.checkbox_mirror_edits.setChecked(False)
    app.processEvents()
    fill_rows(info_panel, [(LEFT_COLLAR, "1")])
    info_panel.lbs_weights_apply_button.click()
    app.processEvents()
    check(edited_sphere.has_manual_lbs_joint_weights() and not twin_sphere.has_manual_lbs_joint_weights(),
          "Mirror edits off: the twin keeps its derived weights")
    info_panel.lbs_weights_auto_button.click()
    window.checkbox_mirror_edits.setChecked(True)
    app.processEvents()

    # ---------------------------------------------------------------------------------
    print("\nLocks, midline")
    info_panel.sphere1_lock_btn.click()   # Mirror edits locks the twin too
    app.processEvents()
    check(edited_sphere.locked and not info_panel.lbs_weights_apply_button.isEnabled()
          and "locked" in info_panel.lbs_weights_status_label.text(),
          "a locked sphere: rows disabled, status says so", info_panel.lbs_weights_status_label.text())
    try:
        manager.set_manual_lbs_joint_weights(edited_index, {LEFT_COLLAR: 1.0})
        refused = False
    except ValueError:
        refused = True
    check(refused and not edited_sphere.has_manual_lbs_joint_weights(), "the manager refuses a locked sphere")
    info_panel.sphere1_lock_btn.click()
    app.processEvents()
    twin_sphere.set_locked(True)
    fill_rows(info_panel, [(LEFT_COLLAR, "1")])
    info_panel.lbs_weights_apply_button.click()
    app.processEvents()
    check(edited_sphere.has_manual_lbs_joint_weights() and not twin_sphere.has_manual_lbs_joint_weights(),
          "a locked twin keeps its weights")
    twin_sphere.set_locked(False)
    info_panel.lbs_weights_auto_button.click()
    app.processEvents()

    pose(window, app, tc.zeros(72, dtype=tc.float64))
    midline_index = min(
        (index for index in range(manager.get_sphere_count()) if manager.spheres[index].get_parent_joint() is not None),
        key=lambda index: abs(rest_center(manager, index)[0]),
    )
    midline_x = rest_center(manager, midline_index)[0]
    neighbour_center = rest_center(manager, midline_index) + np.array([0.005 if midline_x >= 0 else -0.005, 0.0, 0.0])
    neighbour_index = manager.add_sphere(neighbour_center, 0.02)
    manager.assign_parent_joint(neighbour_index)
    check(manager.lbs_weight_twin_index(midline_index) is None,
          "a midline sphere is its own twin, not a midline neighbour 5 mm away",
          f"sphere {midline_index} at x = {1000 * midline_x:.1f} mm, neighbour {neighbour_index}")
    manager.selected_sphere_index = neighbour_index
    manager.delete_selected_sphere()
    app.processEvents()

    # ---------------------------------------------------------------------------------
    print("\nOther selections, rigid mode")
    connection = next(connection for connection in manager.connections if edited_index in connection.sphere_indices)
    manager.select_connection(connection)
    info_panel.update_selected_info()
    app.processEvents()
    check(not info_panel.lbs_weights_widget.isVisible(), "hidden while a connection is selected")
    select_sphere(window, app, None)
    check(not info_panel.lbs_weights_widget.isVisible(), "hidden with nothing selected")

    window.theta_slider_group.lbs_binding_checkbox.click()
    app.processEvents()
    pose(window, app, posed_theta)
    select_sphere(window, app, edited_index)
    check("LBS binding is off" in info_panel.lbs_weights_status_label.text(), "LBS off: the status says so",
          info_panel.lbs_weights_status_label.text())
    rigid_center = edited_sphere.get_center()
    fill_rows(info_panel, [(LEFT_COLLAR, "1")])
    info_panel.lbs_weights_apply_button.click()
    app.processEvents()
    pose(window, app, posed_theta)
    check(float(np.linalg.norm(edited_sphere.get_center() - rigid_center)) < 1e-12,
          "LBS off: applying weights moves nothing")
    info_panel.lbs_weights_auto_button.click()
    window.theta_slider_group.lbs_binding_checkbox.click()
    app.processEvents()

    print("\nSave and load")
    select_sphere(window, app, edited_index)
    fill_rows(info_panel, [(LEFT_COLLAR, "0.5"), (LEFT_SHOULDER, "0.25"), (SPINE3, "0.25")])
    info_panel.lbs_weights_apply_button.click()
    app.processEvents()
    with tempfile.TemporaryDirectory() as temporary_directory:
        saved_path = Path(temporary_directory) / "hand_set_weights.json"
        manager.save_to_json(str(saved_path))
        manager.load_from_json(str(saved_path))
    app.processEvents()
    loaded_manual = [index for index, sphere in enumerate(manager.spheres) if sphere.has_manual_lbs_joint_weights()]
    check(sorted(loaded_manual) == sorted([edited_index, twin_index])
          and np.allclose(manager.spheres[edited_index].get_lbs_joint_weights(), typed_weights, atol=1e-12)
          and np.allclose(manager.spheres[twin_index].get_lbs_joint_weights(), mirrored_weights, atol=1e-12),
          "a JSON save and load keeps the hand-set weights, and only those", f"hand-set after load: {loaded_manual}")

    unbound_index = manager.add_sphere(np.array([0.0, 1.5, 0.0]), 0.02)
    select_sphere(window, app, unbound_index)
    check(info_panel.lbs_weights_widget.isVisible() and not info_panel.lbs_weights_apply_button.isEnabled()
          and "not bound" in info_panel.lbs_weights_status_label.text(),
          "an unbound sphere: rows disabled, status says why", info_panel.lbs_weights_status_label.text())

    manager.has_unsaved_changes = False
    window.close()
    app.processEvents()

    print(f"\n{'All checks passed' if not failures else f'{len(failures)} check(s) FAILED'}")
    for label in failures:
        print(f"  - {label}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
