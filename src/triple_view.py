"""Triple View: the same body three times side by side, each drawn differently.

The left pane is the tool's own renderer, so every edit and control works there as before.
The middle pane shows the sphere mesh alone and the right one the body coloured by its
distance to it. All three share one camera.

The two extra panes are brought up to date from the render window's StartEvent, just before
each frame, so no edit, pose or shape path has to know they exist.
"""
import itertools
from typing import Callable, Optional

import numpy as np
import pyvista as pv
import vtk

PANE_COUNT = 3
# Left to right; the first is the tool's own view.
PANE_TITLES = ("SMPL + sphere mesh", "Sphere mesh", "Heatmap")
PANE_TITLE_FONT_SIZE = 16   # points
LEGEND_FONT_SIZE = 14   # points
# Room around the body in a pane, as a factor on its half width and height.
PANE_FIT_MARGIN = 1.12
# The heatmap legend in its pane, as fractions of the pane: below the arms, left of the legs.
LEGEND_POSITION = (0.02, 0.03)
LEGEND_SIZE = (0.18, 0.32)


def _title_actor(title: str) -> vtk.vtkTextActor:
    """Text centred at the top of whatever renderer it is added to."""
    title_actor = vtk.vtkTextActor()
    title_actor.SetInput(title)
    text_property = title_actor.GetTextProperty()
    text_property.SetFontSize(PANE_TITLE_FONT_SIZE)
    text_property.SetColor(0.0, 0.0, 0.0)
    text_property.SetJustificationToCentered()
    text_property.SetVerticalJustificationToTop()
    title_actor.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
    title_actor.SetPosition(0.5, 0.98)
    return title_actor


def _legend_actor(lookup_table) -> vtk.vtkScalarBarActor:
    """The heatmap's colour scale, labelled at every band edge."""
    legend = vtk.vtkScalarBarActor()
    legend.SetLookupTable(lookup_table)
    legend.SetTitle("d [mm]")
    legend.SetNumberOfLabels(lookup_table.GetNumberOfTableValues() + 1)
    legend.SetLabelFormat("%+.0f")
    legend.SetPosition(*LEGEND_POSITION)
    legend.SetWidth(LEGEND_SIZE[0])
    legend.SetHeight(LEGEND_SIZE[1])
    # The grey above the range, without a label.
    legend.SetDrawAboveRangeSwatch(True)
    legend.SetAboveRangeAnnotation("")
    for text_property in (legend.GetTitleTextProperty(), legend.GetLabelTextProperty()):
        text_property.SetColor(0.0, 0.0, 0.0)
        text_property.BoldOff()
        text_property.ItalicOff()
        text_property.ShadowOff()
        text_property.SetFontSize(LEGEND_FONT_SIZE)
    legend.UnconstrainedFontSizeOn()
    return legend


class TripleView:
    """Splits the plotter into three panes and keeps the two extra ones in step with the first."""

    def __init__(
        self,
        plotter,
        sphere_manager,
        get_body_actor: Callable,
        style_heatmap_actor: Callable,
        heatmap_scalars_name: str,
    ):
        self._plotter = plotter
        self._sphere_manager = sphere_manager
        self._get_body_actor = get_body_actor
        self._style_heatmap_actor = style_heatmap_actor
        self._heatmap_scalars_name = heatmap_scalars_name
        self._extra_renderers: list = []
        self._main_title_actor: Optional[vtk.vtkTextActor] = None
        self._observer_tag: Optional[int] = None
        self._mirrors_by_source_address: dict = {}
        self._heatmap_actor: Optional[vtk.vtkActor] = None
        self._heatmap_mesh: Optional[pv.PolyData] = None
        self._heatmap_fingerprint = None
        # Render window size the camera was last fitted to, and the camera from before.
        self._fitted_window_size: Optional[tuple] = None
        self._camera_before: Optional[tuple] = None

    @property
    def enabled(self) -> bool:
        """Whether the window is split."""
        return bool(self._extra_renderers)

    def enable(self) -> None:
        """Split the window into the three panes."""
        if self.enabled:
            return
        main_renderer = self._plotter.renderer
        render_window = self._plotter.render_window
        camera = main_renderer.GetActiveCamera()
        self._camera_before = (camera.GetPosition(), camera.GetFocalPoint(), camera.GetViewUp())
        for pane_index in range(1, PANE_COUNT):
            renderer = vtk.vtkRenderer()
            renderer.SetViewport(pane_index / PANE_COUNT, 0.0, (pane_index + 1) / PANE_COUNT, 1.0)
            # So no event ever picks this renderer: a sphere widget switched on with the mouse
            # last over it would move there, and a camera drag would take the clipping range
            # from its props alone.
            renderer.SetInteractive(False)
            renderer.SetBackground(main_renderer.GetBackground())
            # The main renderer's own lights, so a sphere looks the same in every pane.
            renderer.AutomaticLightCreationOff()
            lights = main_renderer.GetLights()
            lights.InitTraversal()
            for _ in range(lights.GetNumberOfItems()):
                renderer.AddLight(lights.GetNextItem())
            renderer.SetActiveCamera(main_renderer.GetActiveCamera())
            renderer.AddViewProp(_title_actor(PANE_TITLES[pane_index]))
            render_window.AddRenderer(renderer)
            self._extra_renderers.append(renderer)
        main_renderer.SetViewport(0.0, 0.0, 1.0 / PANE_COUNT, 1.0)
        self._main_title_actor = _title_actor(PANE_TITLES[0])
        main_renderer.AddViewProp(self._main_title_actor)

        self._heatmap_actor = vtk.vtkActor()
        self._heatmap_actor.SetMapper(vtk.vtkPolyDataMapper())
        self._style_heatmap_actor(self._heatmap_actor)
        heatmap_renderer = self._extra_renderers[-1]
        heatmap_renderer.AddActor(self._heatmap_actor)
        heatmap_renderer.AddViewProp(_legend_actor(self._heatmap_actor.GetMapper().GetLookupTable()))

        # Filled once before the first frame, so the observer has nothing left to build.
        self._sync()
        self._observer_tag = render_window.AddObserver("StartEvent", self._sync)

    def disable(self) -> None:
        """Give the whole window back to the tool's own view."""
        if not self.enabled:
            return
        render_window = self._plotter.render_window
        render_window.RemoveObserver(self._observer_tag)
        for renderer in self._extra_renderers:
            renderer.RemoveAllViewProps()
            render_window.RemoveRenderer(renderer)
        main_renderer = self._plotter.renderer
        main_renderer.RemoveViewProp(self._main_title_actor)
        main_renderer.SetViewport(0.0, 0.0, 1.0, 1.0)
        camera = main_renderer.GetActiveCamera()
        position, focal_point, view_up = self._camera_before
        camera.SetPosition(*position)
        camera.SetFocalPoint(*focal_point)
        camera.SetViewUp(*view_up)
        main_renderer.ResetCameraClippingRange()
        self._fitted_window_size = None
        self._camera_before = None
        self._extra_renderers = []
        self._main_title_actor = None
        self._observer_tag = None
        self._mirrors_by_source_address = {}
        self._heatmap_actor = None
        self._heatmap_mesh = None
        self._heatmap_fingerprint = None

    def refit(self) -> None:
        """Frame the body again at the next frame, after the camera was moved to a preset."""
        self._fitted_window_size = None

    def _sync(self, *_event) -> None:
        """Bring the extra panes up to date; runs just before every frame."""
        window_size = tuple(self._plotter.render_window.GetSize())
        if window_size != self._fitted_window_size:
            self._fit_body_in_pane(*window_size)
        camera = self._plotter.renderer.GetActiveCamera()
        for renderer in self._extra_renderers:
            renderer.SetActiveCamera(camera)
        self._sync_sphere_mesh_pane()
        self._sync_heatmap_pane()

    def _fit_body_in_pane(self, window_width: int, window_height: int) -> None:
        """Frame the whole body in one pane, keeping the direction the camera looks from.

        The tool starts zoomed on the torso, and a pane is a third as wide as the window.
        """
        self._fitted_window_size = (window_width, window_height)
        renderer = self._plotter.renderer
        camera = renderer.GetActiveCamera()
        camera.OrthogonalizeViewUp()
        bounds = np.array(self._get_body_actor().GetBounds()).reshape(3, 2)
        body_centre = bounds.mean(axis=1)
        corners = np.array(list(itertools.product(*bounds))) - body_centre
        toward_camera = -np.array(camera.GetDirectionOfProjection())
        up = np.array(camera.GetViewUp())
        right = np.cross(up, toward_camera)
        half_width, half_height, half_depth = (np.abs(corners @ axis).max() for axis in (right, up, toward_camera))
        pane_aspect = window_width / PANE_COUNT / window_height
        distance = half_depth + PANE_FIT_MARGIN * max(half_height, half_width / pane_aspect) / np.tan(
            np.radians(camera.GetViewAngle()) / 2.0
        )
        camera.SetFocalPoint(*body_centre)
        camera.SetPosition(*(body_centre + distance * toward_camera))
        renderer.ResetCameraClippingRange()

    def _sphere_mesh_source_actors(self) -> dict:
        """The main view's sphere and cone / triangle surface actors, keyed by address.

        vtkSphereWidget does not expose its actor; it is the renderer actor whose property is
        the widget's sphere property, or the selected one while it is being dragged.
        """
        sphere_property_addresses = set()
        for sphere in self._sphere_manager.spheres:
            if sphere.widget is not None:
                sphere_property_addresses.add(sphere.widget.GetSphereProperty().GetAddressAsString(""))
                sphere_property_addresses.add(sphere.widget.GetSelectedSphereProperty().GetAddressAsString(""))
        source_actors = {
            surface_actor.GetAddressAsString(""): surface_actor
            for connection in self._sphere_manager.connections
            for surface_actor in connection.get_surface_actors()
        }
        main_actors = self._plotter.renderer.GetActors()
        main_actors.InitTraversal()
        for _ in range(main_actors.GetNumberOfItems()):
            main_actor = main_actors.GetNextActor()
            if main_actor.GetProperty().GetAddressAsString("") in sphere_property_addresses:
                source_actors[main_actor.GetAddressAsString("")] = main_actor
        return source_actors

    def _sync_sphere_mesh_pane(self) -> None:
        """One mirror actor per source, sharing its geometry, colour and clip planes."""
        renderer = self._extra_renderers[0]
        source_actors = self._sphere_mesh_source_actors()
        for address in list(self._mirrors_by_source_address):
            if address not in source_actors:
                renderer.RemoveActor(self._mirrors_by_source_address.pop(address))
        for address, source_actor in source_actors.items():
            mirror_actor = self._mirrors_by_source_address.get(address)
            if mirror_actor is None:
                mirror_actor = vtk.vtkActor()
                renderer.AddActor(mirror_actor)
                self._mirrors_by_source_address[address] = mirror_actor
            mirror_actor.SetMapper(source_actor.GetMapper())
            mirror_actor.SetProperty(source_actor.GetProperty())
            mirror_actor.SetVisibility(source_actor.GetVisibility())

    def _sync_heatmap_pane(self) -> None:
        """Copy the body into the heatmap pane and recolour it when it or the spheres changed."""
        body_mapper = self._get_body_actor().GetMapper()
        # The same collection object, so later changes follow. It is None until the body is
        # first clipped, and VTK rejects SetClippingPlanes(None) as ambiguous.
        body_clipping_planes = body_mapper.GetClippingPlanes()
        if body_clipping_planes is not None:
            self._heatmap_actor.GetMapper().SetClippingPlanes(body_clipping_planes)
        body_mesh = pv.wrap(body_mapper.GetInput())
        body_points = np.asarray(body_mesh.points)
        fingerprint = (self._sphere_manager.geometry_fingerprint(), hash(body_points.tobytes()))
        if fingerprint == self._heatmap_fingerprint:
            return
        self._heatmap_fingerprint = fingerprint
        if self._heatmap_mesh is None or self._heatmap_mesh.n_points != body_mesh.n_points:
            self._heatmap_mesh = body_mesh.copy(deep=True)
            self._heatmap_actor.GetMapper().SetInputData(self._heatmap_mesh)
        else:
            self._heatmap_mesh.points = body_points.copy()
        distances_mm = 1000.0 * self._sphere_manager.get_heatmap(self._heatmap_mesh)
        self._heatmap_mesh.point_data[self._heatmap_scalars_name] = distances_mm
        self._heatmap_mesh.Modified()
