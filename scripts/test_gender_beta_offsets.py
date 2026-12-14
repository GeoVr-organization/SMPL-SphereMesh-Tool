"""End-to-end check that each body model loads its own beta offsets, on a real MainWindow.

Covers:
- the offsets directory of each gender (data/offsets, data/offsets_female) holds beta0..9.csv
  with one row per sphere of that gender's startup template: the offsets only fit that template;
- the offsets of the current body model are loaded at startup and on a gender switch, no click;
- a beta slider at +1 puts every sphere at template + that beta's offsets, for both genders,
  and back at 0 the template returns;
- manual radius and centre edits survive beta and pose sliders;
- a beta change under a pose gives the same spheres as the same beta, then the pose;
- after deleting a sphere every other sphere still follows its own CSV row;
- Load Topology reloads the offsets, and skips them for a file with another sphere count;
- a file saved at non-zero betas, or in another pose, loads without adding the offsets again;
- Add Sphere (unbound) and the Load Beta Offsets button do not throw spheres around;
- Inflate survives a gender switch.

Runs with ui_widgets.set_non_interactive(True) and the message boxes silenced.

Run with: python scripts/test_gender_beta_offsets.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch as tc

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts"))

from PyQt6.QtWidgets import QApplication  # noqa: E402

from src import ui_widgets  # noqa: E402
from src.smpl_models import FEMALE, MALE, beta_offsets_directory, load_smpl_model, startup_spheremesh_template_path  # noqa: E402
from src.ui_widgets import MainWindow, set_non_interactive  # noqa: E402

BETA_COUNT = 10
CENTRE_TOLERANCE = 1.5e-3  # m; loading rounds the template's centres to 3 decimals, 0.5 mm per axis
# m; LBS weights are not saved, so a load can move a crotch sphere by a few mm. Adding the
# offsets twice, which these checks are for, moves spheres by centimetres.
RELOAD_TOLERANCE = 5e-3
failures: list[str] = []


def check(condition: bool, label: str, detail: str = "") -> None:
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}" + (f"  ({detail})" if detail else ""))
    if not condition:
        failures.append(label)


def template_sphere_count(gender: str) -> int:
    """Sphere count in the first lines of gender's startup template (.txt: header, then counts)."""
    path = startup_spheremesh_template_path(gender)
    if path.suffix.lower() == ".txt":
        return int(path.read_text(encoding="utf-8").splitlines()[1].split()[0])
    import json
    return len(json.loads(path.read_text(encoding="utf-8"))["spheres"])


def csv_offsets(gender: str, beta_index: int) -> np.ndarray:
    """(N, 4) dx, dy, dz, dr of gender's betaN.csv."""
    return np.loadtxt(beta_offsets_directory(gender) / f"beta{beta_index}.csv", delimiter=",", skiprows=1)[:, 1:]


def sphere_state(manager) -> np.ndarray:
    """(N, 4) centre and radius of every shown sphere."""
    return np.array([[*sphere.get_center(), sphere.get_radius()] for sphere in manager.spheres], dtype=np.float64)


def one_beta(beta_index: int, value: float = 1.0) -> tc.Tensor:
    beta = tc.zeros(BETA_COUNT, dtype=tc.float64)
    beta[beta_index] = value
    return beta


def largest_gap(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.abs(first - second).max())


def check_beta_at_plus_one(window, gender: str, beta_index: int) -> None:
    """Beta N at +1, the others 0: every sphere is the template plus betaN.csv, and 0 restores it."""
    manager = window.sphere_manager
    template_state = sphere_state(manager)
    window._on_beta_changed(one_beta(beta_index))
    gap = largest_gap(sphere_state(manager), template_state + csv_offsets(gender, beta_index))
    check(gap < CENTRE_TOLERANCE, f"{gender}: beta{beta_index} = +1 gives template + beta{beta_index}.csv",
          f"max {1000 * gap:.3f} mm")
    window._on_beta_changed(one_beta(beta_index, 0.0))
    gap = largest_gap(sphere_state(manager), template_state)
    check(gap < 1e-6, f"{gender}: beta{beta_index} back to 0 restores the template", f"max {gap:.1e} m")


def offsets_cover_every_sphere(manager) -> bool:
    return manager.has_beta_offsets_loaded() and manager.offsets_pos[0].shape[0] == manager.get_sphere_count()


def main() -> int:
    set_non_interactive(True)
    for box_function in ("information", "warning", "critical"):
        setattr(ui_widgets.QMessageBox, box_function, staticmethod(lambda *arguments, **keywords: None))
    application = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow(load_smpl_model(MALE), MALE)
    window.resize(1400, 900)
    window.show()
    application.processEvents()
    manager = window.sphere_manager

    print("Offsets directories")
    check(beta_offsets_directory(MALE) == REPOSITORY_ROOT / "data" / "offsets", "male: data/offsets")
    check(beta_offsets_directory(FEMALE) == REPOSITORY_ROOT / "data" / "offsets_female", "female: data/offsets_female")
    for gender in (MALE, FEMALE):
        sphere_count = template_sphere_count(gender)
        files_present = all((beta_offsets_directory(gender) / f"beta{index}.csv").is_file() for index in range(BETA_COUNT))
        check(files_present, f"{gender}: beta0..9.csv present")
        if files_present:
            row_counts = {len(csv_offsets(gender, index)) for index in range(BETA_COUNT)}
            check(row_counts == {sphere_count}, f"{gender}: one row per sphere of the startup template",
                  f"{sphere_count} spheres, rows {sorted(row_counts)}")

    print("\nStartup: male offsets, no click")
    check(offsets_cover_every_sphere(manager), "male offsets loaded", f"{manager.get_sphere_count()} spheres")
    check(bool(np.array_equal(manager.offsets_pos[3], csv_offsets(MALE, 3)[:, :3])), "they are data/offsets/beta3.csv")
    check_beta_at_plus_one(window, MALE, 1)

    print("\nSwitch to female")
    manager.has_unsaved_changes = False
    window._on_gender_changed(FEMALE)
    check(window.gender == FEMALE, "female body model")
    check(offsets_cover_every_sphere(manager) and manager.get_sphere_count() == template_sphere_count(FEMALE),
          "female offsets loaded, one row per sphere", f"{manager.get_sphere_count()} spheres")
    check(bool(np.array_equal(manager.offsets_pos[3], csv_offsets(FEMALE, 3)[:, :3])), "they are data/offsets_female/beta3.csv")
    for beta_index in (0, 5):
        check_beta_at_plus_one(window, FEMALE, beta_index)

    print("\nBack to male")
    manager.has_unsaved_changes = False
    window._on_gender_changed(MALE)
    check(offsets_cover_every_sphere(manager) and manager.get_sphere_count() == template_sphere_count(MALE),
          "male offsets back", f"{manager.get_sphere_count()} spheres")
    check_beta_at_plus_one(window, MALE, 2)

    star_theta = window.theta.clone()
    posed_theta = star_theta.clone()
    posed_theta[3 * 16 + 2] = -1.2  # left arm down
    posed_theta[3 * 4 + 0] = 0.9    # left knee bent

    for lbs_enabled in (True, False):
        mode = "LBS" if lbs_enabled else "rigid"
        print(f"\nBeta under a pose, {mode} binding")
        window._on_lbs_binding_toggled(lbs_enabled)
        window._on_beta_changed(one_beta(1, 2.0))
        window._on_theta_changed(posed_theta.clone())
        beta_then_pose = sphere_state(manager)
        window._on_beta_changed(one_beta(1, 0.0))
        posed_at_zero = sphere_state(manager)
        window._on_beta_changed(one_beta(1, 2.0))
        gap = largest_gap(sphere_state(manager), beta_then_pose)
        check(gap < 1e-6, f"{mode}: pose then beta equals beta then pose", f"max {gap:.1e} m")
        check(largest_gap(beta_then_pose, posed_at_zero) > 0.005, f"{mode}: and the beta did move the spheres")
        check(bool(tc.equal(window.theta, posed_theta)), f"{mode}: the pose is kept")
        window._on_theta_changed(star_theta.clone())
        window._on_beta_changed(one_beta(1, 0.0))
    window._on_lbs_binding_toggled(True)

    print("\nManual edits survive the sliders")
    edited_index = 3
    manager.set_sphere_radius_global(edited_index, manager.spheres[edited_index].get_radius() + 0.01)
    manager.set_sphere_center_global(edited_index, manager.spheres[edited_index].get_center() + np.array([0.02, 0.0, 0.0]))
    edited_state = sphere_state(manager)[edited_index]
    window._on_theta_changed(posed_theta.clone())
    check(abs(manager.spheres[edited_index].get_radius() - edited_state[3]) < 1e-9, "a pose change keeps the radius")
    window._on_theta_changed(star_theta.clone())
    gap = largest_gap(sphere_state(manager)[edited_index], edited_state)
    check(gap < 1e-6, "back in the star pose the sphere is where it was put", f"max {gap:.1e} m")
    window._on_beta_changed(one_beta(1))
    expected = edited_state + csv_offsets(MALE, 1)[edited_index]
    gap = largest_gap(sphere_state(manager)[edited_index], expected)
    check(gap < CENTRE_TOLERANCE, "beta1 = +1 adds its offset to the edited sphere", f"max {1000 * gap:.3f} mm")
    window._on_beta_changed(one_beta(1, 0.0))
    gap = largest_gap(sphere_state(manager)[edited_index], edited_state)
    check(gap < 1e-6, "beta back to 0 gives the edited sphere", f"max {gap:.1e} m")

    print("\nDelete a sphere")
    deleted_index = 5
    state_before_delete = sphere_state(manager)
    manager.selected_sphere_index = deleted_index
    manager.selected_connection = None
    manager.delete_selected_sphere()
    check(offsets_cover_every_sphere(manager), "the offset rows shrink with the sphere list")
    window._on_beta_changed(one_beta(1))
    expected = np.delete(state_before_delete + csv_offsets(MALE, 1), deleted_index, axis=0)
    gap = largest_gap(sphere_state(manager), expected)
    check(gap < CENTRE_TOLERANCE, "every other sphere follows its own row", f"max {1000 * gap:.3f} mm")
    window._on_beta_changed(one_beta(1, 0.0))

    print("\nLoad Topology")
    with tempfile.TemporaryDirectory() as directory:
        short_path = str(Path(directory) / "short.json")
        manager.save_to_json(short_path)  # one sphere fewer than the CSVs
        window._get_json_load_path_from_dialog = lambda title: (short_path, None)
        window.load_topology_from_file()
        check(not manager.has_beta_offsets_loaded(), "another sphere count: no offsets")
        loaded_state = sphere_state(manager)
        window._on_beta_changed(one_beta(1))
        check(np.allclose(sphere_state(manager)[:, 3], loaded_state[:, 3], rtol=0, atol=1e-12),
              "and no radius is overwritten by the sliders")
        window._on_beta_changed(one_beta(1, 0.0))

        window._load_spheremesh_file(startup_spheremesh_template_path(MALE))
        full_path = str(Path(directory) / "full.json")
        manager.spheres[edited_index].set_radius(0.123)
        manager.save_to_json(full_path)
        window._get_json_load_path_from_dialog = lambda title: (full_path, None)
        window.load_topology_from_file()
        check(offsets_cover_every_sphere(manager), "same sphere count: offsets loaded again")
        check(abs(manager.spheres[edited_index].get_radius() - 0.123) < 1e-12, "the file is shown as saved")

        window._on_beta_changed(one_beta(1))
        state_at_one = sphere_state(manager)
        window._on_beta_changed(one_beta(1, 0.0))
        window._on_beta_changed(one_beta(1))
        manager.has_unsaved_changes = False
        check(largest_gap(sphere_state(manager), state_at_one) < 1e-6, "beta round trip on a loaded file")

    print("\nSave at beta1 = 2, load again")
    with tempfile.TemporaryDirectory() as directory:
        window._load_spheremesh_file(startup_spheremesh_template_path(MALE))
        window.sphere_manager.update_sphere_positions()
        window._load_matching_beta_offsets()
        template_state = sphere_state(manager)
        window._on_beta_changed(one_beta(1, 2.0))
        shaped_state = sphere_state(manager)
        shaped_path = str(Path(directory) / "shaped.json")
        manager.save_to_json(shaped_path)
        window._get_json_load_path_from_dialog = lambda title: (shaped_path, None)
        window.load_topology_from_file()
        gap = largest_gap(sphere_state(manager), shaped_state)
        check(gap < RELOAD_TOLERANCE, "sliders still at 2: the file is shown as saved", f"max {1000 * gap:.3f} mm")
        window._on_beta_changed(one_beta(1, 0.0))
        gap = largest_gap(sphere_state(manager), template_state)
        check(gap < RELOAD_TOLERANCE, "beta back to 0 gives the template", f"max {1000 * gap:.3f} mm")
        window.load_topology_from_file()
        gap = largest_gap(sphere_state(manager), template_state)
        check(gap < RELOAD_TOLERANCE, "loaded with sliders at 0: unshaped to the sliders' betas", f"max {1000 * gap:.3f} mm")

        print("\nFile saved at the rest pose, loaded in the star pose")
        window._on_theta_changed(tc.zeros_like(star_theta))
        rest_path = str(Path(directory) / "rest.json")
        manager.save_to_json(rest_path)
        window._on_theta_changed(star_theta.clone())
        window._get_json_load_path_from_dialog = lambda title: (rest_path, None)
        window.load_topology_from_file()
        window._on_beta_changed(one_beta(1, 0.1))
        window._on_beta_changed(one_beta(1, 0.0))
        window._on_theta_changed(tc.zeros_like(star_theta))
        rest_after = sphere_state(manager)
        window._on_theta_changed(star_theta.clone())
        window._load_spheremesh_file(rest_path)
        window.sphere_manager.update_sphere_positions()
        window._on_theta_changed(tc.zeros_like(star_theta))
        gap = largest_gap(rest_after, sphere_state(manager))
        check(gap < CENTRE_TOLERANCE, "a beta round trip leaves the bindings alone", f"max {1000 * gap:.3f} mm")
        window._on_theta_changed(star_theta.clone())
        window._load_matching_beta_offsets()

    print("\nAdd Sphere under a pose, then beta")
    window._on_theta_changed(posed_theta.clone())
    added_centre = window.sphere_manager.skeleton.joints[7] + np.array([0.05, 0.0, 0.0])
    added_index = manager.add_sphere(added_centre, 0.03)
    window._on_beta_changed(one_beta(1, 0.1))
    window._on_beta_changed(one_beta(1, 0.0))
    moved = float(np.linalg.norm(manager.spheres[added_index].get_center() - added_centre))
    check(moved < CENTRE_TOLERANCE, "the added sphere stays where it was put", f"{1000 * moved:.3f} mm")
    window._on_theta_changed(star_theta.clone())

    print("\nLoad Beta Offsets button after Add Sphere")
    window._on_beta_changed(one_beta(1, 2.0))
    state_before_button = sphere_state(manager)
    window.load_beta_offsets_clicked()
    window._on_theta_changed(star_theta.clone())
    gap = largest_gap(sphere_state(manager), state_before_button)
    check(gap < 1e-6, "nothing is added a second time", f"max {gap:.1e} m")
    window._on_beta_changed(one_beta(1, 0.0))

    print("\nInflate across a gender switch")
    manager.set_uniform_radius_override(True, 1.5, "scale")
    manager.has_unsaved_changes = False
    window._on_gender_changed(FEMALE)
    window._on_beta_changed(one_beta(1))
    window._on_beta_changed(one_beta(1, 0.0))
    manager.set_uniform_radius_override(False)
    inflated_radii = sphere_state(manager)[:, 3]
    manager.has_unsaved_changes = False
    window._on_gender_changed(MALE)
    manager.has_unsaved_changes = False
    window._on_gender_changed(FEMALE)
    gap = largest_gap(inflated_radii, sphere_state(manager)[:, 3])
    check(gap < 1e-9, "radii are the female template's after Inflate off", f"max {gap:.1e} m")

    print("\nSwitch gender with beta and pose set")
    manager.has_unsaved_changes = False
    window._on_gender_changed(MALE)
    window._on_beta_changed(one_beta(1))
    window._on_theta_changed(posed_theta.clone())
    window._on_gender_changed(FEMALE)
    switched_state = sphere_state(manager)
    window._on_beta_changed(one_beta(1, 0.0))
    window._on_theta_changed(star_theta.clone())
    window._on_beta_changed(one_beta(1))
    window._on_theta_changed(posed_theta.clone())
    gap = largest_gap(sphere_state(manager), switched_state)
    # Not 1e-6: the crotch spheres have two near-equal LBS weight sets, micrometres apart when posed.
    check(gap < 1e-4, "same spheres as setting beta, then pose, on the female template", f"max {gap:.1e} m")

    print()
    if failures:
        print(f"[FAIL] {len(failures)} check(s) failed")
        return 1
    print("[PASS] all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
