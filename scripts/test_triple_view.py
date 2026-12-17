"""End-to-end check of View > Triple View on a real MainWindow.

The window splits into three panes sharing one camera: the tool's own view, the sphere mesh
alone and the heatmap. Covers the menu action, the controls set on entry and restored on
exit, the sphere mesh pane following edits, the heatmap pane following beta and pose
changes, sphere widgets staying in the left pane, clicks in the other panes, clip planes
and leaving the mode.

Clicks are simulated (VTK event injection), not physical input.

Run with: python scripts/test_triple_view.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pyvista as pv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from src.app_paths import data_file  # noqa: E402
from src.smpl_models import MALE, load_smpl_model, startup_spheremesh_template_path  # noqa: E402
from src.ui_widgets import HEATMAP_SCALARS_NAME, MainWindow, set_non_interactive  # noqa: E402
from test_divide_connection import click, display_position  # noqa: E402

failures: list[str] = []


def check(condition: bool, label: str, detail: str = "") -> None:
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}" + (f"  ({detail})" if detail else ""))
    if not condition:
        failures.append(label)


def settle(window, app) -> None:
    """Let Qt lay out, then draw a frame, which brings the extra panes up to date."""
    app.processEvents()
    window.plotter.render()
    app.processEvents()


def viewports(window) -> list[tuple]:
    """Viewports of the renderers in the render window, rounded."""
    renderers = window.plotter.render_window.GetRenderers()
    renderers.InitTraversal()
    return [tuple(round(edge, 3) for edge in renderers.GetNextItem().GetViewport())
            for _ in range(renderers.GetNumberOfItems())]


def source_actor_count(window) -> int:
    """Sphere actors drawn in the main view plus cone / triangle surface actors."""
    manager = window.sphere_manager
    enabled_widgets = sum(sphere.widget.GetEnabled() for sphere in manager.spheres)
    return enabled_widgets + sum(len(connection.get_surface_actors()) for connection in manager.connections)


def mirrors_match(window) -> tuple[bool, str]:
    """Whether the sphere mesh pane holds exactly one visible mirror per source actor."""
    mirror_actors = window.triple_view._mirrors_by_source_address.values()
    visible_mirrors = sum(bool(mirror_actor.GetVisibility()) for mirror_actor in mirror_actors)
    expected = source_actor_count(window)
    return len(mirror_actors) == expected and visible_mirrors == expected, f"{len(mirror_actors)} mirrors, {expected} sources"


def heatmap_error_mm(window) -> tuple[float, float]:
    """Largest difference of the heatmap pane's (body points, distances) from the tool's, in mm."""
    body_mesh = pv.wrap(window.mesh_actor.GetMapper().GetInput())
    pane_mesh = window.triple_view._heatmap_mesh
    point_error = 1000.0 * float(np.abs(np.asarray(pane_mesh.points) - np.asarray(body_mesh.points)).max())
    expected_distances = 1000.0 * window.sphere_manager.get_heatmap(body_mesh)
    distance_error = float(np.abs(np.asarray(pane_mesh.point_data[HEATMAP_SCALARS_NAME]) - expected_distances).max())
    return point_error, distance_error


def camera_state(window) -> np.ndarray:
    """Position, focal point and view up of the shared camera."""
    camera = window.plotter.renderer.GetActiveCamera()
    return np.array([camera.GetPosition(), camera.GetFocalPoint(), camera.GetViewUp()])


def rest_mouse_over_heatmap_pane(window) -> None:
    """Make the heatmap pane the last mouse position, which is where VTK looks on widget.On()."""
    window_width, window_height = window.plotter.render_window.GetSize()
    # Twice: SetEventInformation moves the previous position into "last event position".
    for _ in range(2):
        window.plotter.iren.interactor.SetEventInformation(window_width * 5 // 6, window_height // 2, 0, 0)


def body_vertices_outside_left_pane(window) -> int:
    """Body vertices that project outside the tool's own pane."""
    renderer = window.plotter.renderer
    outside = 0
    for point in np.asarray(pv.wrap(window.mesh_actor.GetMapper().GetInput()).points)[::10]:
        renderer.SetWorldPoint(*point, 1.0)
        renderer.WorldToDisplay()
        display_x, display_y, _ = renderer.GetDisplayPoint()
        outside += not renderer.IsInViewport(int(display_x), int(display_y))
    return outside


def widgets_in_main_renderer(window) -> int:
    """Sphere widgets whose current renderer is not the left pane."""
    main_renderer = window.plotter.renderer
    return sum(
        sphere.widget.GetEnabled() and sphere.widget.GetCurrentRenderer() is not main_renderer
        for sphere in window.sphere_manager.spheres
    )


def main() -> int:
    set_non_interactive(True)
    app = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow(load_smpl_model(MALE), MALE)
    window.show()
    window.resize(1600, 900)
    app.processEvents()
    manager = window.sphere_manager
    manager.load_beta_offsets_from_dir(str(data_file("offsets")))

    print("\nMenu")
    menu_titles = [action.text() for action in window.menuBar().actions()]
    action = window.triple_view_action
    check("View" in menu_titles and action.text() == "Triple View" and action.isCheckable()
          and action.shortcut().toString() == "T",
          "View > Triple View is a checkable menu entry with shortcut T", f"menus {menu_titles}")

    print("\nSwitching on")
    viewports_before = viewports(window)
    camera_before = camera_state(window)
    # Not what the split view sets (the startup defaults are), or the restore would go untested.
    window.checkbox_show_spheremeshes.setChecked(False)
    window.opacity_slider.setValue(50)
    controls_before = (window.checkbox_show_spheremeshes.isChecked(), window.opacity_slider.value(),
                       window.info_panel.isHidden())
    action.trigger()
    settle(window, app)
    check(window.triple_view.enabled and len(viewports(window)) == len(viewports_before) + 2,
          "two panes are added", f"viewports {viewports(window)}")
    main_renderer = window.plotter.renderer
    shared = all(renderer.GetActiveCamera() is main_renderer.GetActiveCamera()
                 for renderer in window.triple_view._extra_renderers)
    check(shared and abs(main_renderer.GetViewport()[2] - 1 / 3) < 1e-6,
          "the tool's view takes the left third and all panes share one camera")
    check(window.checkbox_show_spheremeshes.isChecked() and window.opacity_slider.value() == 100
          and window.info_panel.isHidden(),
          "spheremeshes shown opaque and the info panel hidden")
    matched, detail = mirrors_match(window)
    check(matched, "the sphere mesh pane mirrors every sphere and surface", detail)
    point_error, distance_error = heatmap_error_mm(window)
    check(point_error < 1e-6 and distance_error < 1e-6, "the heatmap pane holds the body and its distances",
          f"points {point_error:.2e} mm, distances {distance_error:.2e} mm")
    body_bounds = np.array(window.mesh_actor.GetBounds()).reshape(3, 2)
    outer_corners = [display_position(window, [x, y, body_bounds[2, 1]])
                     for x in body_bounds[0] for y in body_bounds[1]]
    check(all(main_renderer.IsInViewport(*corner) for corner in outer_corners),
          "the whole body fits the left pane", f"corner pixels {outer_corners}")

    print("\nBeta and pose sliders")
    window.beta_slider_group.sliders_list[1].setValue(-20)
    settle(window, app)
    point_error, distance_error = heatmap_error_mm(window)
    distances = np.asarray(window.triple_view._heatmap_mesh.point_data[HEATMAP_SCALARS_NAME])
    check(point_error < 1e-6 and distance_error < 1e-6, "the heatmap pane follows a beta change",
          f"points {point_error:.2e} mm, distances {distance_error:.2e} mm, "
          f"{int((distances < -10).sum())} vertices below -10 mm")
    window.beta_slider_group.reset()
    theta = window.theta_slider_group.get_theta()
    theta[18 * 3 + 1] = 0.5   # left elbow
    window._on_theta_changed(theta)
    settle(window, app)
    point_error, distance_error = heatmap_error_mm(window)
    check(point_error < 1e-6 and distance_error < 1e-6, "the heatmap pane follows a pose change",
          f"points {point_error:.2e} mm, distances {distance_error:.2e} mm")

    print("\nEdits")
    window.add_sphere_clicked()
    settle(window, app)
    matched, detail = mirrors_match(window)
    check(matched and widgets_in_main_renderer(window) == 0,
          "an added sphere appears in the sphere mesh pane", detail)
    manager._delete_sphere_at_index(len(manager.spheres) - 1)
    manager.delete_connection(manager.connections[0])
    settle(window, app)
    matched, detail = mirrors_match(window)
    check(matched, "deleting a sphere and a connection removes their mirrors", detail)

    print("\nSphere widgets stay in the left pane")
    window_width, window_height = window.plotter.render_window.GetSize()
    rest_mouse_over_heatmap_pane(window)
    window.checkbox_show_sphere_widgets.setChecked(False)
    window.checkbox_show_sphere_widgets.setChecked(True)
    settle(window, app)
    misplaced = widgets_in_main_renderer(window)
    check(misplaced == 0, "re-enabled with the mouse last over the heatmap pane", f"{misplaced} widgets elsewhere")

    print("\nClicks")
    manager.selected_sphere_index = None
    manager._highlight_selection()
    settle(window, app)
    sphere_index = max(range(len(manager.spheres)), key=lambda index: manager.spheres[index].get_center()[1])
    sphere_pixel = display_position(window, manager.spheres[sphere_index].get_center())
    pane_width = window_width // 3
    for pane_name, pane_index in (("sphere mesh", 1), ("heatmap", 2)):
        click(window, app, (sphere_pixel[0] + pane_index * pane_width, sphere_pixel[1]))
        check(manager.get_selected_sphere_index() is None and manager.get_selected_connection() is None,
              f"a click on the body in the {pane_name} pane selects nothing",
              f"sphere {manager.get_selected_sphere_index()}")
    camera_position_before_drag = np.array(window.plotter.camera.position)
    drag_start = (sphere_pixel[0] + pane_width, sphere_pixel[1])
    click(window, app, drag_start, release_position=(drag_start[0] + 40, drag_start[1]))
    camera_travel = float(np.linalg.norm(np.array(window.plotter.camera.position) - camera_position_before_drag))
    check(camera_travel > 0.01, "a drag in the sphere mesh pane rotates all the panes", f"{camera_travel:.2f} m")
    settle(window, app)
    sphere_pixel = display_position(window, manager.spheres[sphere_index].get_center())
    click(window, app, sphere_pixel)
    check(manager.get_selected_sphere_index() is not None, "a click on a sphere in the left pane still selects it",
          f"sphere {manager.get_selected_sphere_index()}")

    print("\nDragging a sphere while split")
    sphere_index = manager.get_selected_sphere_index()
    center_before = manager.spheres[sphere_index].get_center()
    sphere_pixel = display_position(window, center_before)
    click(window, app, sphere_pixel, release_position=(sphere_pixel[0] + 25, sphere_pixel[1]))
    settle(window, app)
    moved_mm = 1000.0 * float(np.linalg.norm(manager.spheres[sphere_index].get_center() - center_before))
    matched, detail = mirrors_match(window)
    point_error, distance_error = heatmap_error_mm(window)
    check(moved_mm > 1.0 and matched and distance_error < 1e-6, "the other panes follow a dragged sphere",
          f"moved {moved_mm:.1f} mm, {detail}, distances {distance_error:.2e} mm")

    print("\nLoading a template while split, mouse last over the heatmap pane")
    rest_mouse_over_heatmap_pane(window)
    window._load_spheremesh_file(startup_spheremesh_template_path(MALE))
    settle(window, app)
    matched, detail = mirrors_match(window)
    misplaced = widgets_in_main_renderer(window)
    check(matched and misplaced == 0, "new sphere widgets attach to the left pane and are mirrored",
          f"{detail}, {misplaced} widgets elsewhere")

    print("\nCamera from the other panes")
    pane_pixel = (window_width * 5 // 6, window_height // 2)
    click(window, app, pane_pixel, release_position=(pane_pixel[0] + 25, pane_pixel[1] + 5))
    settle(window, app)
    main_camera = window.plotter.renderer.GetActiveCamera()
    near_after_drag, far_after_drag = main_camera.GetClippingRange()
    window.plotter.renderer.ResetCameraClippingRange()
    near_expected, far_expected = main_camera.GetClippingRange()
    check(abs(near_after_drag - near_expected) < 1e-6 and abs(far_after_drag - far_expected) < 1e-6,
          "a drag in the heatmap pane leaves the left pane's clipping range right",
          f"{near_after_drag:.3f}-{far_after_drag:.3f} m, left pane needs {near_expected:.3f}-{far_expected:.3f} m")
    for axis_name in ("x", "y", "z"):
        window._on_camera_axis_shortcut(axis_name)
        settle(window, app)
        outside = body_vertices_outside_left_pane(window)
        check(outside == 0, f"the {axis_name.upper()} view still frames the whole body",
              f"{outside} sampled vertices outside the pane")

    print("\nClip planes")
    window._add_clip_planes_axis("x")
    window.resize(1600, 900)
    settle(window, app)
    body_planes = window.mesh_actor.GetMapper().GetClippingPlanes()
    pane_planes = window.triple_view._heatmap_actor.GetMapper().GetClippingPlanes()
    check(pane_planes is not None and pane_planes.GetNumberOfItems() == body_planes.GetNumberOfItems() == 2,
          "the heatmap pane is clipped like the body")
    window._reset_clip_planes()
    window.resize(1600, 900)
    settle(window, app)
    check(window.triple_view._heatmap_actor.GetMapper().GetClippingPlanes().GetNumberOfItems() == 0,
          "and unclipped with it")

    print("\nSwitching off")
    action.trigger()
    settle(window, app)
    check(not window.triple_view.enabled and viewports(window) == viewports_before,
          "the single view is back", f"viewports {viewports(window)}")
    controls_after = (window.checkbox_show_spheremeshes.isChecked(), window.opacity_slider.value(),
                      window.info_panel.isHidden())
    check(controls_after == controls_before, "spheremeshes, opacity and info panel are restored",
          f"{controls_before} -> {controls_after}")
    camera_error = float(np.abs(camera_state(window) - camera_before).max())
    check(camera_error < 1e-6, "the camera from before is restored", f"max difference {camera_error:.2e}")

    print("\nA control changed while split is kept, and the view can be switched on again")
    action.trigger()
    window.opacity_slider.setValue(70)
    settle(window, app)
    matched, detail = mirrors_match(window)
    check(matched, "second activation mirrors everything again", detail)
    action.trigger()
    settle(window, app)
    check(window.opacity_slider.value() == 70, "the opacity chosen while split stays", str(window.opacity_slider.value()))

    print("\nShortcut")
    window.activateWindow()
    window.setFocus()
    app.processEvents()
    QTest.keyClick(window.plotter, Qt.Key.Key_T)
    settle(window, app)
    check(window.triple_view.enabled, "T switches the view on")
    QTest.keyClick(window.plotter, Qt.Key.Key_T)
    settle(window, app)
    check(not window.triple_view.enabled, "T switches it off again")
    window.beta_slider_group.setChecked(True)
    window.beta_slider_group.beta_line_edit.setFocus()
    app.processEvents()
    QTest.keyClick(window.beta_slider_group.beta_line_edit, Qt.Key.Key_T)
    app.processEvents()
    check(not window.triple_view.enabled and window.beta_slider_group.beta_line_edit.text() == "t",
          "T typed in a text field is only text", repr(window.beta_slider_group.beta_line_edit.text()))

    manager.clear_unsaved_changes()
    window.close()
    print(f"\n{'ALL PASSED' if not failures else f'{len(failures)} FAILED'}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
