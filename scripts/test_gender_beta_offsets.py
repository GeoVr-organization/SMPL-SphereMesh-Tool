"""End-to-end check that each body model loads its own beta offsets, on a real MainWindow.

Covers:
- the offsets directory of each gender (data/offsets, data/offsets_female) holds beta0..9.csv
  with one row per sphere of that gender's startup template: the offsets only fit that template;
- Load Beta Offsets takes the directory of the current body model;
- a beta slider at +1 puts every sphere at template + that beta's offsets, for both genders;
- switching gender with offsets loaded reloads the new gender's, and back;
- switching gender with no offsets loaded loads none.

Runs with ui_widgets.set_non_interactive(True) and the message boxes silenced.

Run with: python scripts/test_gender_beta_offsets.py
"""
from __future__ import annotations

import sys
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


def check_beta_at_plus_one(window, gender: str, beta_index: int) -> None:
    """Beta N at +1, the others 0: every sphere is the template plus betaN.csv."""
    manager = window.sphere_manager
    template_state = np.array([*manager._beta_template_pos.T, manager._beta_template_r]).T
    beta = tc.zeros_like(window.beta)
    beta[beta_index] = 1.0
    window._on_beta_changed(beta)
    expected = template_state + csv_offsets(gender, beta_index)
    gap = float(np.abs(sphere_state(manager) - expected).max())
    check(gap < CENTRE_TOLERANCE, f"{gender}: beta{beta_index} = +1 gives template + beta{beta_index}.csv",
          f"max {1000 * gap:.3f} mm")
    window._on_beta_changed(tc.zeros_like(window.beta))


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

    print("\nMale: Load Beta Offsets")
    check(not manager.has_beta_offsets_loaded(), "nothing loaded at startup")
    window.beta = tc.zeros_like(window.beta)
    window.update_smplmodel(update_radius=True, update_pose=True)
    window.load_beta_offsets_clicked()
    check(manager.has_beta_offsets_loaded() and manager.offsets_pos[0].shape[0] == manager.get_sphere_count(),
          "male offsets loaded", f"{manager.get_sphere_count()} spheres")
    check(bool(np.array_equal(manager.offsets_pos[3], csv_offsets(MALE, 3)[:, :3])), "they are data/offsets/beta3.csv")
    check_beta_at_plus_one(window, MALE, 1)

    print("\nSwitch to female with offsets loaded")
    manager.has_unsaved_changes = False
    window._on_gender_changed(FEMALE)
    check(window.gender == FEMALE, "female body model")
    check(manager.has_beta_offsets_loaded() and manager.offsets_pos[0].shape[0] == manager.get_sphere_count() == template_sphere_count(FEMALE),
          "female offsets loaded, one row per sphere", f"{manager.get_sphere_count()} spheres")
    check(bool(np.array_equal(manager.offsets_pos[3], csv_offsets(FEMALE, 3)[:, :3])), "they are data/offsets_female/beta3.csv")
    for beta_index in (0, 5):
        check_beta_at_plus_one(window, FEMALE, beta_index)

    print("\nBack to male")
    manager.has_unsaved_changes = False
    window._on_gender_changed(MALE)
    check(manager.has_beta_offsets_loaded() and manager.offsets_pos[0].shape[0] == manager.get_sphere_count() == template_sphere_count(MALE),
          "male offsets back", f"{manager.get_sphere_count()} spheres")
    check_beta_at_plus_one(window, MALE, 2)

    print("\nSwitch with no offsets loaded")
    manager.clear_beta_offsets()
    manager.has_unsaved_changes = False
    window._on_gender_changed(FEMALE)
    check(not manager.has_beta_offsets_loaded(), "no offsets appear on their own")

    print()
    if failures:
        print(f"[FAIL] {len(failures)} check(s) failed")
        return 1
    print("[PASS] all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
