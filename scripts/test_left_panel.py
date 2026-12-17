"""End-to-end check of the left panel's startup defaults and of what moved from it to the menus.

Covers: the tool starts with the spheremeshes shown and both opacities at 100%, the actors
agree with the controls (at startup, after Load Topology and after a gender switch), the
controls still work from there, the buttons taken off the panel are gone, Divide still
answers to the D key, clip planes leave a maximized window alone, and the OBJ/FBX entries of File > Import, File > Export and View work
(an exported OBJ is imported again, hidden, shown and cleared).

Runs with ui_widgets.set_non_interactive(True) and stand-in file dialogs, so no modal waits
for a human. The FBX export itself needs Blender and is not run, only its file dialog.

Run with: uv run python scripts/test_left_panel.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QApplication, QCheckBox, QDialog, QPushButton  # noqa: E402

from src import ui_widgets  # noqa: E402
from src.smpl_models import FEMALE, MALE, load_smpl_model, startup_spheremesh_template_path  # noqa: E402
from src.ui_widgets import MainWindow, set_non_interactive  # noqa: E402

REMOVED_CONTROL_WORDS = ("divide", "closest joint", "reset colors", "export", "import")
KEPT_BUTTON_TEXTS = (
    "Add Sphere", "Add Connection…", "Remove Connection…", "Reassign all parents", "Random Colors",
    "Class Colors", "Check X Symmetry", "Fit Spheres to Body…", "Save", "Load Beta Offsets",
)

failures: list[str] = []


def check(condition: bool, label: str, detail: str = "") -> None:
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}" + (f"  ({detail})" if detail else ""))
    if not condition:
        failures.append(label)


def check_shown_opaque(window, label: str) -> None:
    """Every spheremesh is drawn, and it, the spheres and the body are at opacity 1."""
    manager = window.sphere_manager
    surface_actors = [actor for connection in manager.connections for actor in connection._actors]
    visible_count = sum(bool(actor.GetVisibility()) for actor in surface_actors)
    check(len(surface_actors) == len(manager.connections) > 0 and visible_count == len(surface_actors),
          f"{label}: every spheremesh is drawn", f"{visible_count} of {len(manager.connections)} connections")
    opacities = {actor.GetProperty().GetOpacity() for actor in surface_actors}
    opacities |= {sphere.widget.GetSphereProperty().GetOpacity() for sphere in manager.spheres}
    check(opacities == {1.0}, f"{label}: spheres and spheremeshes are opaque", f"opacities {sorted(opacities)}")
    body_opacity = window.mesh_actor.GetProperty().GetOpacity()
    check(body_opacity == 1.0, f"{label}: the body is opaque", f"opacity {body_opacity}")


def menu_entries(menu) -> list[str]:
    """Texts of a menu's entries, separators left out."""
    return [action.text() for action in menu.actions() if not action.isSeparator()]


def check_menus(window, app, working_directory: Path) -> None:
    """Export an OBJ, import it again, hide, show and clear it, all through the menu entries."""
    menus = {action.text(): action.menu() for action in window.menuBar().actions()}
    file_entries, view_entries = menu_entries(menus["File"]), menu_entries(menus["View"])
    check("Import" in file_entries and "Export" in file_entries, "File has Import and Export", str(file_entries))
    check(menu_entries(window.import_menu) == ["Import OBJ…", "Clear Imported Meshes"], "File > Import",
          str(menu_entries(window.import_menu)))
    check(menu_entries(window.export_menu) == ["Export FBX…", "Export OBJ…"], "File > Export",
          str(menu_entries(window.export_menu)))
    check("Show Imported Meshes" in view_entries and window.show_imported_action.isChecked(),
          "View > Show Imported Meshes, ticked", str(view_entries))
    check(not window.clear_imported_action.isEnabled(), "Clear is disabled with nothing imported")

    obj_path = working_directory / "body.obj"
    asked_titles: list[str] = []

    def answer_save_dialog(_parent, title, *_arguments):
        """Save the OBJ to obj_path; cancel the FBX one."""
        asked_titles.append(title)
        return (str(obj_path), "") if "OBJ" in title else ("", "")

    class AcceptedImportDialog:
        """ImportObjDialog accepted at once with the exported file."""

        def __init__(self, *_arguments):
            pass

        def exec(self):
            return QDialog.DialogCode.Accepted

        def get_options(self):
            return {"path": str(obj_path), "scale": 1.0, "color": "orange", "center": False}

    ui_widgets.QFileDialog.getSaveFileName = staticmethod(answer_save_dialog)
    ui_widgets.QMessageBox.information = staticmethod(lambda *arguments: print(*arguments[1:]))
    ui_widgets.ImportObjDialog = AcceptedImportDialog

    window.export_fbx_action.trigger()
    window.export_obj_action.trigger()
    check(asked_titles == ["Export SMPL as FBX", "Export SMPL as OBJ"], "each Export entry opens its dialog",
          str(asked_titles))
    body_vertex_count = window.mesh_actor.GetMapper().GetInput().GetNumberOfPoints()
    written_vertex_count = sum(line.startswith("v ") for line in obj_path.read_text().splitlines())
    check(written_vertex_count == body_vertex_count, "Export OBJ writes the body", f"{written_vertex_count} vertices")

    window.import_obj_action.trigger()
    app.processEvents()
    check(len(window._imported_mesh_actors) == 1 and window.clear_imported_action.isEnabled(),
          "Import OBJ adds the mesh and enables Clear")
    imported_actor = window._imported_mesh_actors[0]
    window.show_imported_action.trigger()
    hidden = not imported_actor.GetVisibility()
    window.show_imported_action.trigger()
    check(hidden and bool(imported_actor.GetVisibility()), "View > Show Imported Meshes hides and shows it")
    window.show_imported_action.trigger()
    window.import_obj_action.trigger()
    check(not window._imported_mesh_actors[1].GetVisibility(), "a mesh imported while they are hidden stays hidden")
    window.show_imported_action.trigger()
    window.clear_imported_action.trigger()
    app.processEvents()
    remaining_actors = list(window.plotter.renderer.actors.values())
    check(not window._imported_mesh_actors and imported_actor not in remaining_actors
          and not window.clear_imported_action.isEnabled(),
          "Clear removes them from the scene and is disabled again")


def main() -> int:
    set_non_interactive(True)
    app = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow(load_smpl_model(MALE), MALE)
    window.resize(1400, 900)
    window.show()
    app.processEvents()
    manager = window.sphere_manager
    print(f"Loaded {manager.get_sphere_count()} spheres, {len(manager.connections)} connections")

    print("\nStartup defaults")
    check(window.checkbox_show_spheremeshes.isChecked(), "Show Spheremeshes is ticked")
    check(window.opacity_slider.value() == 100 and window.opacity_label.text() == "Spheremesh Opacity: 1.00",
          "Spheremesh Opacity is 100%", window.opacity_label.text())
    check(window.model_opacity_slider.value() == 100 and window.model_opacity_label.text() == "Model Opacity: 1.00",
          "Model Opacity is 100%", window.model_opacity_label.text())
    check_shown_opaque(window, "startup")
    check(not manager.has_unsaved_changes, "showing them is not an edit")

    print("\nThe defaults hold for what is loaded later")
    window._load_spheremesh_file(startup_spheremesh_template_path(MALE))
    app.processEvents()
    check_shown_opaque(window, "Load Topology")
    window.gender_selector._on_gender_clicked(FEMALE)
    app.processEvents()
    check(window.gender == FEMALE, "switched to the female body")
    check_shown_opaque(window, "female template")

    print("\nThe controls still work from there")
    window.checkbox_show_spheremeshes.setChecked(False)
    app.processEvents()
    check(not any(actor.GetVisibility() for connection in manager.connections for actor in connection._actors),
          "unticking Show Spheremeshes hides them")
    window.checkbox_show_spheremeshes.setChecked(True)
    window.opacity_slider.setValue(40)
    window.model_opacity_slider.setValue(30)
    app.processEvents()
    surface_property = manager.connections[0]._actors[0].GetProperty()
    check(abs(surface_property.GetOpacity() - 0.4) < 1e-12
          and abs(window.mesh_actor.GetProperty().GetOpacity() - 0.3) < 1e-12,
          "both sliders still set their opacity",
          f"{surface_property.GetOpacity()}, {window.mesh_actor.GetProperty().GetOpacity()}")

    print("\nButtons")
    panel_texts = [control.text() for control_class in (QPushButton, QCheckBox)
                   for control in window.ui_panel.findChildren(control_class)]
    leftovers = [text for text in panel_texts if any(word in text.lower() for word in REMOVED_CONTROL_WORDS)]
    check(not leftovers, "the removed and moved controls are off the panel", str(leftovers))
    missing = [text for text in KEPT_BUTTON_TEXTS if text not in panel_texts]
    check(not missing, "the other buttons are still there", f"missing {missing}")

    print("\nMenus")
    with tempfile.TemporaryDirectory() as working_directory:
        check_menus(window, app, Path(working_directory))

    print("\nClip planes in a maximized window (main.py opens it so)")
    window.showMaximized()
    app.processEvents()
    clip_panel = window.clip_planes_panel
    size_before, plotter_size_before = window.size(), window.plotter.size()
    for axis_button in (clip_panel.btn_x, clip_panel.btn_y, clip_panel.btn_z):
        axis_button.click()
        app.processEvents()
    check(window.isMaximized() and window.size() == size_before and window.plotter.size() == plotter_size_before,
          "the window stays maximized", f"{size_before.width()} x {size_before.height()}")
    rows_fit = all(clip_panel.rect().contains(row.geometry()) for row, _low, _high in clip_panel._axis_widgets.values())
    check(rows_fit and clip_panel.parentWidget().rect().contains(clip_panel.geometry()),
          "the panel grows to show its three rows, inside the 3D view", str(clip_panel.geometry().getRect()))
    window._reset_clip_planes()
    app.processEvents()
    check(window.isMaximized() and window.size() == size_before, "Reset keeps it maximized too")

    print("\nDivide from the keyboard")
    check(manager.select_connection(manager.connections[0]), "a connection is selected")
    sphere_count_before = manager.get_sphere_count()
    window.activateWindow()
    window.setFocus()
    app.processEvents()
    QTest.keyClick(window.plotter, Qt.Key.Key_D)
    app.processEvents()
    check(manager.get_sphere_count() == sphere_count_before + 1, "D divides the selected connection",
          f"{sphere_count_before} -> {manager.get_sphere_count()} spheres")

    manager.clear_unsaved_changes()
    window.close()
    print(f"\n{'ALL PASSED' if not failures else f'{len(failures)} FAILED'}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
