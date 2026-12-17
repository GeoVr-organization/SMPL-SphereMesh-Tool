"""Fit a template's spheres to the SMPL body over many poses at once, keeping its topology.

The SMFitting fits see one pose, so a sphere that is perfect there can leave the body as soon as
an arm comes down. This one moves every centre and radius to lower the error summed over all the
poses of a CSV (data/multipose_fit_poses.csv: frames of the simulator's animations, plus their
left/right mirror images). The spheres follow the body as the tool and the simulator pose them:
bound at the T-pose to the closest bone, LBS weights re-derived from the skin at every step.

Error of a skin vertex: its signed distance to the sphere mesh squared, times
PROTRUSION_WEIGHT squared where the sphere mesh sticks out. Hands, feet and head have too few
spheres to be filled, so there only what sticks out counts. The head spheres stay as they are:
the simulator aligns the sphere mesh with the body by one of them.

Writes two engine .txt files: the star pose (what the tool loads, like data/template.txt) and
the T-pose (what the simulator binds).

Run with: uv run python scripts/fit_multipose.py <output_star.txt> <output_tpose.txt>
          [--template data/template.txt] [--poses data/multipose_fit_poses.csv]
Male body only, betas 0. About 3 minutes, most of it finding which skin every pose leaves visible.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch as tc

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPOSITORY_ROOT))

from src.smpl_models import MALE, smpl_model_path  # noqa: E402

tc.set_grad_enabled(False)

# The engine's binding rules, as in SphereManager._derive_lbs_joint_weights.
NEAREST_VERTEX_COUNT = 20
DISTANCE_SOFTENING = 0.1        # times the radius, added to a vertex distance before inverting it
MAX_JOINTS_PER_SPHERE = 4
MIN_BLEND_DETERMINANT = 0.05    # below it the blended rotation is degenerate: follow the parent

JOINT_COUNT = 24
HEAD_JOINT = 15
ONE_SIDED_JOINTS = (7, 8, 10, 11, HEAD_JOINT, 20, 21, 22, 23)  # feet with the ankles, head, hands with the wrists
LEFT_RIGHT_SWAP = np.array((0, 2, 1, 3, 5, 4, 6, 8, 7, 9, 11, 10, 12, 14, 13, 15, 17, 16, 19, 18, 21, 20, 23, 22))
STAR_POSE = np.zeros((1, 72))
STAR_POSE[0, 5], STAR_POSE[0, 8] = 0.3, -0.3    # both hips' Z, as default_theta_tensor

PROTRUSION_WEIGHT = 2.0         # a protrusion counts like a gap this many times as deep
REGULARIZATION = 3e-3           # pull towards the starting template, per squared metre and sphere
MAX_PRIMITIVE_HOPS = 2          # a vertex is fitted only by primitives this close along the skeleton
MAX_STEP = 0.01                 # m, largest change of a sphere in one iteration
WEIGHT_SLOPE_STEP = 0.003       # m, finite difference of the LBS weights
MIN_RADIUS = 0.008              # m
SETTLE_REACH = 0.03             # m, how far a sphere may be moved to make its parent joint certain
SETTLE_PLACES_PER_JOINT = 8     # the closest places tried for each parent joint it could get
MIN_BINDING_MARGIN = 0.002      # m; keeps the parent joint the same after the tool's rounding to 1 mm
MAX_ITERATIONS = 40
FLAT_IMPROVEMENT = 5e-4         # relative; two iterations in a row below it end the fit


def rotation_matrices(axis_angles: np.ndarray) -> np.ndarray:
    """Rodrigues rotation (..., 3, 3) of axis-angle vectors (..., 3)."""
    angle = np.linalg.norm(axis_angles, axis=-1, keepdims=True)
    axis = axis_angles / np.where(angle < 1e-12, 1.0, angle)
    cross = np.zeros(axis.shape[:-1] + (3, 3))
    cross[..., 0, 1], cross[..., 0, 2], cross[..., 1, 2] = -axis[..., 2], axis[..., 1], -axis[..., 0]
    cross -= np.swapaxes(cross, -1, -2)
    return np.eye(3) + np.sin(angle)[..., None] * cross + (1 - np.cos(angle))[..., None] * cross @ cross


def mirrored_poses(poses: np.ndarray) -> np.ndarray:
    """The same poses with left and right exchanged."""
    return (poses.reshape(-1, JOINT_COUNT, 3)[:, LEFT_RIGHT_SWAP] * np.array([1, -1, -1])).reshape(-1, 72)


class SkinnedBody:
    """SMPL at betas 0, posed for many poses at once like the tool and the simulator: no root rotation, no pose blend shapes."""

    def __init__(self, gender: str = MALE):
        parameters = np.load(smpl_model_path(gender), allow_pickle=True)
        regressor = parameters["J_regressor"]
        regressor = np.asarray(regressor.item().toarray() if regressor.dtype == object else regressor, np.float64)
        self.rest_vertices = np.asarray(parameters["v_template"], np.float64)
        self.rest_joints = regressor @ self.rest_vertices
        self.skin_weights = np.asarray(parameters["weights"], np.float64)
        self.faces = np.asarray(parameters["f"], np.int64)
        self.parent_joints = np.asarray(parameters["kintree_table"])[0].astype(np.int64)
        self.dominant_joints = self.skin_weights.argmax(1)
        self.joint_hops = np.full((JOINT_COUNT, JOINT_COUNT), JOINT_COUNT)
        np.fill_diagonal(self.joint_hops, 0)
        for joint in range(1, JOINT_COUNT):
            parent = self.parent_joints[joint]
            self.joint_hops[joint, parent] = self.joint_hops[parent, joint] = 1
        for middle in range(JOINT_COUNT):
            self.joint_hops = np.minimum(self.joint_hops, self.joint_hops[:, [middle]] + self.joint_hops[[middle]])

    def skinning_transforms(self, poses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Rotation (P, 24, 3, 3) and translation (P, 24, 3) that take a rest point along with each joint."""
        axis_angles = poses.reshape(-1, JOINT_COUNT, 3).copy()
        axis_angles[:, 0] = 0
        rotations = rotation_matrices(axis_angles)
        positions = np.zeros((len(axis_angles), JOINT_COUNT, 3))
        positions[:, 0] = self.rest_joints[0]
        for joint in range(1, JOINT_COUNT):
            parent = self.parent_joints[joint]
            rotations[:, joint] = rotations[:, parent] @ rotations[:, joint]
            positions[:, joint] = positions[:, parent] + rotations[:, parent] @ (self.rest_joints[joint] - self.rest_joints[parent])
        return rotations, positions - np.einsum("pkij,kj->pki", rotations, self.rest_joints)

    def posed_vertices(self, rotations: np.ndarray, translations: np.ndarray) -> np.ndarray:
        """Skin vertices (P, V, 3)."""
        blends = np.einsum("vk,pkij->pvij", self.skin_weights, rotations, optimize=True)
        return np.einsum("pvij,vj->pvi", blends, self.rest_vertices) + self.skin_weights @ translations

    def bone_distances(self, centers: np.ndarray) -> np.ndarray:
        """Distance (N, 23) of rest points to the bone that ends in each joint but the pelvis."""
        bone_starts = self.rest_joints[self.parent_joints[1:]]
        bones = self.rest_joints[1:] - bone_starts
        along = np.einsum("nbi,bi->nb", centers[:, None] - bone_starts, bones) / (bones ** 2).sum(1)
        return np.linalg.norm(centers[:, None] - bone_starts - np.clip(along, 0, 1)[..., None] * bones, axis=2)

    def binding_margins(self, centers: np.ndarray) -> np.ndarray:
        """How much farther (N,) the closest bone with another parent joint is; 0 at a tie, which rounding decides.

        Ties fill whole wedges around a joint, where the joint itself is the closest point of both bones.
        """
        distances = self.bone_distances(centers)
        bone_parents = self.parent_joints[1:]
        same_parent = bone_parents == bone_parents[distances.argmin(1)][:, None]
        return np.where(same_parent, np.inf, distances).min(1) - distances.min(1)

    def bind(self, centers: np.ndarray, radii: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Parent joint (N,) and LBS joint weights (N, 24) of spheres placed on the rest body."""
        sphere_parents = self.parent_joints[1:][self.bone_distances(centers).argmin(1)]
        joint_weights = np.zeros((len(centers), JOINT_COUNT))
        for sphere_index, parent in enumerate(sphere_parents):
            candidates = np.flatnonzero(self.joint_hops[parent][self.dominant_joints] <= 1)
            vertex_distances = np.linalg.norm(self.rest_vertices[candidates] - centers[sphere_index], axis=1)
            nearest = np.argpartition(vertex_distances, NEAREST_VERTEX_COUNT - 1)[:NEAREST_VERTEX_COUNT]
            closeness = 1 / (vertex_distances[nearest] + DISTANCE_SOFTENING * radii[sphere_index])
            weights = closeness @ self.skin_weights[candidates[nearest]]
            weights[np.argsort(weights)[:-MAX_JOINTS_PER_SPHERE]] = 0
            joint_weights[sphere_index] = weights / weights.sum()
        return sphere_parents, joint_weights

    def sphere_transforms(self, sphere_parents, joint_weights, rotations, translations) -> tuple[np.ndarray, np.ndarray]:
        """(A, t), each per pose and sphere, with posed centre = A @ rest centre + t."""
        blends = np.einsum("nk,pkij->pnij", joint_weights, rotations)
        offsets = joint_weights @ translations
        degenerate = np.abs(np.linalg.det(blends)) < MIN_BLEND_DETERMINANT
        blends = np.where(degenerate[..., None, None], rotations[:, sphere_parents], blends)
        return blends, np.where(degenerate[..., None], translations[:, sphere_parents], offsets)


class PosedSkin:
    """What the fit needs of the body in every pose: vertices, vertex areas and which skin is visible."""

    def __init__(self, body: SkinnedBody, poses: np.ndarray):
        self.rotations, self.translations = body.skinning_transforms(poses)
        self.vertices = body.posed_vertices(self.rotations, self.translations)
        self.areas = np.zeros(self.vertices.shape[:2])
        self.visible = np.zeros(self.vertices.shape[:2], bool)
        for pose_index, vertices in enumerate(self.vertices):
            corners = vertices[body.faces]
            face_normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
            normals = np.zeros_like(vertices)
            for corner in range(3):
                np.add.at(normals, body.faces[:, corner], face_normals)
                np.add.at(self.areas[pose_index], body.faces[:, corner], np.linalg.norm(face_normals, axis=1) / 6)
            normals /= np.linalg.norm(normals, axis=1, keepdims=True).clip(1e-15)
            # 2 mm above the skin and still inside the body: swallowed by a fold or another limb.
            self.visible[pose_index] = winding_numbers(vertices + 0.002 * normals, vertices, body.faces) < 0.5


def winding_numbers(points: np.ndarray, vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """How many times a closed surface wraps around each point: 1 inside, 0 outside, 2 where it overlaps itself.

    Sums the solid angles of all faces (Van Oosterom and Strackee), expanded so that everything
    is a matrix product.
    """
    vertices, faces = tc.tensor(vertices), tc.tensor(faces)
    first, second, third = vertices[faces].unbind(1)
    volume = (first * tc.linalg.cross(second, third)).sum(1)
    area_normal = tc.linalg.cross(first, second) + tc.linalg.cross(second, third) + tc.linalg.cross(third, first)
    result = []
    for chunk in tc.tensor(points).split(256):
        square = (chunk ** 2).sum(1, keepdim=True)
        lengths = tc.cdist(chunk, vertices)
        length_a, length_b, length_c = (lengths[:, faces[:, corner]] for corner in range(3))

        def dot(corner_a, corner_b):
            """(a - p) . (b - p) for every point p and face."""
            return (corner_a * corner_b).sum(1) - chunk @ (corner_a + corner_b).T + square

        denominator = (length_a * length_b * length_c + dot(first, second) * length_c
                       + dot(second, third) * length_a + dot(third, first) * length_b)
        result.append(tc.atan2(volume - chunk @ area_normal.T, denominator).sum(1) / (2 * np.pi))
    return tc.cat(result).numpy()


def distance_to_spheremesh(points, centers, radii, edges, triangles):
    """Signed distance of points (P, V, 3) to the round cones and prysmoids on centers (P, N, 3).

    Returns the distance (P, V) and the closest sphere of the union as a blend of three spheres:
    their indices and weights, both (P, V, 3). Same values as src/sphere_mesh.py, in one batch.
    """
    start_index, end_index = edges.T
    starts, axes = centers[:, start_index], centers[:, end_index] - centers[:, start_index]
    squared_lengths = (axes ** 2).sum(2)
    lengths = squared_lengths.sqrt()
    growth = radii[end_index] - radii[start_index]
    units = axes / lengths[..., None].clamp_min(1e-12)
    axial = points @ units.transpose(1, 2) - (starts * units).sum(2)[:, None]
    squared = (points ** 2).sum(2)[..., None] - 2 * points @ starts.transpose(1, 2) + (starts ** 2).sum(2)[:, None]
    across = (squared - axial ** 2).clamp_min(0).sqrt()
    slope = growth / (squared_lengths - growth ** 2).clamp_min(1e-12).sqrt()
    along = ((axial + slope[:, None] * across) / lengths[:, None].clamp_min(1e-12)).clamp(0, 1)
    contained = lengths <= growth.abs()     # one sphere inside the other: the cone is the larger one
    along = tc.where(contained[:, None], (growth > 0).to(along.dtype), along)
    distances = ((axial - along * lengths[:, None]) ** 2 + across ** 2).sqrt() - radii[start_index] - along * growth
    best_distance, edge = distances.min(2)
    along = along.gather(2, edge[..., None])[..., 0]
    sphere_indices = tc.stack([start_index[edge], end_index[edge], end_index[edge]], 2)
    sphere_weights = tc.stack([1 - along, along, tc.zeros_like(along)], 2)
    if not len(triangles):
        return best_distance, sphere_indices, sphere_weights

    # Only the two flat faces: the rims are among the edges.
    first, second, third = triangles.T
    corner, edge_b, edge_c = centers[:, first], centers[:, second] - centers[:, first], centers[:, third] - centers[:, first]
    normals = tc.linalg.cross(edge_b, edge_c)
    determinant = (normals ** 2).sum(2).clamp_min(1e-18)
    dot_bb, dot_bc, dot_cc = (edge_b ** 2).sum(2), (edge_b * edge_c).sum(2), (edge_c ** 2).sum(2)
    drop_b, drop_c = radii[first] - radii[second], radii[first] - radii[third]
    tilt = (((dot_cc * drop_b - dot_bc * drop_c) / determinant)[..., None] * edge_b
            + ((dot_bb * drop_c - dot_bc * drop_b) / determinant)[..., None] * edge_c)
    squared_height = 1 - (tilt ** 2).sum(2)     # not positive: no plane touches all three spheres
    height = squared_height.clamp_min(1e-12).sqrt()
    normals = normals / determinant.sqrt()[..., None]

    def component(direction):
        """(p - corner) . direction for every point and triangle."""
        return points @ direction.transpose(1, 2) - (corner * direction).sum(2)[:, None]

    step = component(normals).abs() / height[:, None]
    foot_b = component(edge_b) - step * (tilt * edge_b).sum(2)[:, None]
    foot_c = component(edge_c) - step * (tilt * edge_c).sum(2)[:, None]
    weight_b = (dot_cc[:, None] * foot_b - dot_bc[:, None] * foot_c) / determinant[:, None]
    weight_c = (dot_bb[:, None] * foot_c - dot_bc[:, None] * foot_b) / determinant[:, None]
    on_face = (weight_b >= 0) & (weight_c >= 0) & (weight_b + weight_c <= 1) & (squared_height > 1e-6)[:, None]
    face_distances = tc.where(on_face, step - radii[first] + weight_b * drop_b + weight_c * drop_c, tc.inf)
    face_distance, face = face_distances.min(2)
    weight_b, weight_c = weight_b.gather(2, face[..., None])[..., 0], weight_c.gather(2, face[..., None])[..., 0]
    closer = face_distance < best_distance
    sphere_indices = tc.where(closer[..., None], triangles[face], sphere_indices)
    sphere_weights = tc.where(closer[..., None], tc.stack([1 - weight_b - weight_c, weight_b, weight_c], 2), sphere_weights)
    return tc.where(closer, face_distance, best_distance), sphere_indices, sphere_weights


class MultiPoseFit:
    """Gauss-Newton on the rest centres and radii (N, 4) of one topology, over all poses of a PosedSkin."""

    def __init__(self, body: SkinnedBody, skin: PosedSkin, edges: np.ndarray, triangles: np.ndarray,
                 start_spheres: np.ndarray, pinned_spheres, two_sided: np.ndarray):
        self.body, self.skin, self.start_spheres = body, skin, start_spheres
        self.edges, self.triangles = tc.tensor(edges), tc.tensor(triangles)
        self.points = tc.tensor(skin.vertices)
        self.two_sided = two_sided
        self.free = np.ones(start_spheres.size, bool)
        for sphere_index in pinned_spheres:
            self.free[4 * sphere_index:4 * sphere_index + 4] = False
        # Every pose counts the same; its weight is spread over the visible skin by area.
        weights = skin.areas * skin.visible
        self.vertex_weights = weights / weights[:, two_sided].sum(1, keepdims=True) / len(weights)

    def distances(self, spheres: np.ndarray, max_hops: int = MAX_PRIMITIVE_HOPS, visit=None) -> np.ndarray:
        """Distance (P, V) of every vertex to the primitives within *max_hops* joints of its own.

        *visit*, if given, gets every group of vertices with the same dominant joint: (vertices,
        distances, sphere indices, sphere weights, posed centres, d posed centre / d rest centre).
        """
        centers, radii = spheres[:, :3], spheres[:, 3]
        sphere_parents, joint_weights = self.body.bind(centers, radii)
        rotations, translations = self.skin.rotations, self.skin.translations
        blends, offsets = self.body.sphere_transforms(sphere_parents, joint_weights, rotations, translations)
        posed_centers = np.einsum("pnij,nj->pni", blends, centers) + offsets
        if visit is not None:
            # Moving a centre also changes the weights derived there.
            carried = np.einsum("pkij,nj->pnki", rotations, centers) + translations[:, None]
            slopes = self._joint_weight_slopes(centers, radii, sphere_parents)
            blends = tc.tensor(blends + np.einsum("pnki,nkj->pnij", carried - posed_centers[:, :, None], slopes, optimize=True))
        posed_centers, radii = tc.tensor(posed_centers), tc.tensor(radii)
        result = np.zeros(self.points.shape[:2])
        for joint in np.unique(self.body.dominant_joints):
            vertices = np.flatnonzero(self.body.dominant_joints == joint)
            near = tc.tensor(self.body.joint_hops[joint, sphere_parents] <= max_hops)
            distances, sphere_indices, sphere_weights = distance_to_spheremesh(
                self.points[:, vertices], posed_centers, radii,
                self.edges[near[self.edges].any(1)], self.triangles[near[self.triangles].any(1)])
            result[:, vertices] = distances.numpy()
            if visit is not None:
                visit(vertices, distances, sphere_indices, sphere_weights, posed_centers, blends)
        return result

    def _joint_weight_slopes(self, centers, radii, sphere_parents) -> np.ndarray:
        """d joint weights / d centre (N, 24, 3); 0 along an axis where the parent joint flips within the step."""
        slopes = np.zeros((len(centers), JOINT_COUNT, 3))
        for axis in range(3):
            shift = WEIGHT_SLOPE_STEP * np.eye(3)[axis]
            parents_above, weights_above = self.body.bind(centers + shift, radii)
            parents_below, weights_below = self.body.bind(centers - shift, radii)
            steady = (parents_above == sphere_parents) & (parents_below == sphere_parents)
            slopes[steady, :, axis] = (weights_above - weights_below)[steady] / (2 * WEIGHT_SLOPE_STEP)
        return slopes

    def residual_weights(self, distances: np.ndarray, vertices=slice(None)) -> np.ndarray:
        """Weight of each squared distance: area, times PROTRUSION_WEIGHT² outside, 0 for a gap on one-sided skin."""
        factor = np.where(distances < 0, PROTRUSION_WEIGHT ** 2, self.two_sided[vertices].astype(np.float64))
        return self.vertex_weights[:, vertices] * factor

    def energy(self, spheres: np.ndarray) -> float:
        """Weighted mean squared distance (m²) plus the pull towards the starting spheres."""
        distances = self.distances(spheres)
        pull = REGULARIZATION * ((spheres - self.start_spheres) ** 2).sum() / len(spheres)
        return float((self.residual_weights(distances) * distances ** 2).sum() + pull)

    def normal_equations(self, spheres: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Gauss-Newton Hessian and gradient of half the energy, over all 4N unknowns."""
        hessian, gradient = tc.zeros(spheres.size, spheres.size, dtype=tc.float64), tc.zeros(spheres.size, dtype=tc.float64)

        def add_vertices(vertices, distances, sphere_indices, sphere_weights, posed_centers, blends):
            """Add one joint's vertices. The closest sphere is optimal, so only the spheres it blends move the distance."""
            pose_rows = tc.arange(len(distances))[:, None, None].expand(sphere_indices.shape)
            closest_centers = (sphere_weights[..., None] * posed_centers[pose_rows, sphere_indices]).sum(2)
            directions = self.points[:, vertices] - closest_centers
            directions = directions / directions.norm(dim=2, keepdim=True).clamp_min(1e-12)
            center_parts = -sphere_weights[..., None] * tc.einsum("pvi,pvsij->pvsj", directions, blends[pose_rows, sphere_indices])
            entries = tc.cat([center_parts, -sphere_weights[..., None]], 3)
            used_spheres = tc.unique(sphere_indices)
            columns = 4 * tc.searchsorted(used_spheres, sphere_indices)[..., None] + tc.arange(4)
            jacobian = tc.zeros(distances.numel(), 4 * len(used_spheres), dtype=tc.float64)
            jacobian.scatter_add_(1, columns.reshape(-1, 12), entries.reshape(-1, 12))
            weights = tc.tensor(self.residual_weights(distances.numpy(), vertices)).reshape(-1)
            unknowns = (4 * used_spheres[:, None] + tc.arange(4)).reshape(-1)
            hessian[unknowns[:, None], unknowns] += jacobian.T @ (weights[:, None] * jacobian)
            gradient[unknowns] += jacobian.T @ (weights * distances.reshape(-1))

        self.distances(spheres, visit=add_vertices)
        pull = REGULARIZATION / len(spheres)
        return (hessian.numpy() + pull * np.eye(spheres.size),
                gradient.numpy() + pull * (spheres - self.start_spheres).ravel())

    def settle_bindings(self, spheres: np.ndarray) -> np.ndarray:
        """Move every free sphere whose parent joint is a toss-up to the best nearby place where it is not."""
        spheres, generator = spheres.copy(), np.random.default_rng(0)
        for sphere_index in np.flatnonzero(self.body.binding_margins(spheres[:, :3]) < MIN_BINDING_MARGIN):
            if not self.free[4 * sphere_index]:
                continue
            shifts = generator.uniform(-SETTLE_REACH, SETTLE_REACH, (2000, 3))
            shifts = shifts[np.argsort(np.linalg.norm(shifts, axis=1))]
            places = spheres[sphere_index, :3] + shifts
            places = places[self.body.binding_margins(places) >= MIN_BINDING_MARGIN]
            parents = self.body.parent_joints[1:][self.body.bone_distances(places).argmin(1)]
            trials = []
            for parent in np.unique(parents):
                for place in places[parents == parent][:SETTLE_PLACES_PER_JOINT]:
                    trial_spheres = spheres.copy()
                    trial_spheres[sphere_index, :3] = place
                    trials.append((self.energy(trial_spheres), trial_spheres))
            if trials:
                spheres = min(trials, key=lambda trial: trial[0])[1]
        return spheres

    def run(self, start_spheres: np.ndarray, keep_margins: bool) -> np.ndarray:
        """The fitted spheres (N, 4): Levenberg-Marquardt until two iterations in a row bring nothing.

        With *keep_margins* no sphere stops where its parent joint is a toss-up. From the start that
        would keep spheres from ever crossing to a better bone, so it belongs in the last run only.
        """
        spheres, energy, damping, flat_iterations = start_spheres.copy(), self.energy(start_spheres), 1e-3, 0
        for iteration in range(MAX_ITERATIONS):
            hessian, gradient = (array[np.ix_(*[self.free] * array.ndim)] for array in self.normal_equations(spheres))
            previous_energy = energy
            for _ in range(8):
                step = np.zeros(spheres.size)
                step[self.free] = -np.linalg.solve(hessian + damping * np.diag(np.diag(hessian) + 1e-9), gradient)
                step = step.reshape(spheres.shape)
                step *= np.minimum(1, MAX_STEP / np.abs(step).max(1, keepdims=True).clip(1e-12))
                trial_spheres = spheres + step
                trial_spheres[:, 3] = np.maximum(trial_spheres[:, 3], MIN_RADIUS)
                if keep_margins:
                    undecided = self.body.binding_margins(trial_spheres[:, :3]) < MIN_BINDING_MARGIN
                    trial_spheres[undecided] = spheres[undecided]
                trial_energy = self.energy(trial_spheres)
                if trial_energy < energy:
                    spheres, energy, damping = trial_spheres, trial_energy, max(damping / 5, 1e-7)
                    break
                damping *= 10
            print(f"  iteration {iteration:2d}: energy {energy * 1e6:.3f} mm^2", flush=True)
            flat_iterations = flat_iterations + 1 if previous_energy - energy < FLAT_IMPROVEMENT * energy else 0
            if flat_iterations == 2:
                break
        return spheres


def print_quality(label: str, body: SkinnedBody, skin: PosedSkin, distances: np.ndarray, two_sided: np.ndarray) -> None:
    """One line per region, in mm over the visible skin by area: rms, then what sticks out, then the gaps."""
    regions = {"shoulders": (13, 14, 16, 17), "chest": (9,), "pelvis and hips": (0, 1, 2), "arms": (18, 19), "legs": (4, 5)}
    masks = {name: np.isin(body.dominant_joints, joints) for name, joints in regions.items()}
    masks["trunk and limbs"] = two_sided
    masks["hands feet head"] = ~two_sided
    print(f"{label}\n  {'':18s}{'rms':>6s} | out: p99   max   %>5  %>10 | gap: mean   p95  %>10")
    for name, mask in masks.items():
        shown = skin.visible[:, mask]
        values, areas = distances[:, mask][shown] * 1000, skin.areas[:, mask][shown]
        order = np.argsort(values)
        cumulative = np.cumsum(areas[order]) / areas.sum()
        low, high = values[order][np.searchsorted(cumulative, (0.01, 0.95))]
        share = lambda condition: 100 * areas[condition].sum() / areas.sum()
        print(f"  {name:18s}{np.sqrt(np.average(values ** 2, weights=areas)):6.2f} | {max(-low, 0):8.2f} {max(-values.min(), 0):5.1f} {share(values < -5):5.2f} {share(values < -10):5.2f}"
              f" | {np.average(values.clip(0), weights=areas):9.2f} {high:5.1f} {share(values > 10):5.2f}")


def read_engine_text(path: Path) -> tuple[np.ndarray, list[str]]:
    """Spheres (N, 4) and the connection lines of an engine .txt."""
    lines = path.read_text(encoding="utf-8").splitlines()
    sphere_count = int(lines[1].split()[0])
    return np.array([[float(field) for field in line.split()] for line in lines[2:2 + sphere_count]]), lines[2 + sphere_count:]


def primitives_of(connection_lines: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Edges (E, 2), every cone and triangle side once, and triangles (T, 3) of an engine .txt's connection lines."""
    connections = [[int(field) for field in line.split()] for line in connection_lines if line.strip()]
    triangles = np.array([connection for connection in connections if len(connection) == 3])
    cones = np.array([connection for connection in connections if len(connection) == 2]).reshape(-1, 2)
    sides = np.concatenate([cones, triangles[:, (0, 1)], triangles[:, (1, 2)], triangles[:, (0, 2)]])
    return np.unique(np.sort(sides, axis=1), axis=0), triangles


def write_engine_text(path: Path, template_path: Path, spheres: np.ndarray) -> None:
    """The template's .txt with other spheres: title, counts and connections stay."""
    lines = template_path.read_text(encoding="utf-8").splitlines()
    lines[2:2 + len(spheres)] = [" ".join(f"{value:.6f}" for value in sphere) for sphere in spheres]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def pose_spheres(body: SkinnedBody, rest_spheres: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """The spheres (N, 4) as the body carries them into one pose."""
    blends, offsets = body.sphere_transforms(*body.bind(rest_spheres[:, :3], rest_spheres[:, 3]), *body.skinning_transforms(pose))
    posed_spheres = rest_spheres.copy()
    posed_spheres[:, :3] = np.einsum("nij,nj->ni", blends[0], rest_spheres[:, :3]) + offsets[0]
    return posed_spheres


def unpose_spheres(body: SkinnedBody, posed_spheres: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """Rest spheres that the body carries onto the given ones.

    Alternates binding and inverting. A crotch sphere can have no exact answer, because its weights
    change with the place they are derived at; the closest one seen is kept.
    """
    transforms = body.skinning_transforms(pose)
    rest_spheres = posed_spheres.copy()
    best_spheres, best_errors = posed_spheres.copy(), np.full(len(posed_spheres), np.inf)
    for _ in range(30):
        blends, offsets = body.sphere_transforms(*body.bind(rest_spheres[:, :3], rest_spheres[:, 3]), *transforms)
        errors = posed_spheres[:, :3] - np.einsum("nij,nj->ni", blends[0], rest_spheres[:, :3]) - offsets[0]
        error_lengths = np.linalg.norm(errors, axis=1)
        better = error_lengths < best_errors
        best_spheres[better], best_errors[better] = rest_spheres[better], error_lengths[better]
        rest_spheres[:, :3] += np.linalg.solve(blends[0], errors[..., None])[..., 0]
    print(f"Template back to the T-pose: largest mismatch {best_errors.max() * 1000:.2f} mm (sphere {best_errors.argmax()})")
    return best_spheres


def main() -> None:
    """Fit, print the quality before and after, and write the two files."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output_star", type=Path)
    parser.add_argument("output_tpose", type=Path)
    parser.add_argument("--template", type=Path, default=REPOSITORY_ROOT / "data" / "template.txt", help="star-pose engine .txt to start from")
    parser.add_argument("--poses", type=Path, default=REPOSITORY_ROOT / "data" / "multipose_fit_poses.csv")
    arguments = parser.parse_args()
    for output in (arguments.output_star, arguments.output_tpose):
        if output.exists():
            raise SystemExit(f"{output} already exists; nothing was overwritten.")

    body = SkinnedBody()
    two_sided = ~np.isin(body.dominant_joints, ONE_SIDED_JOINTS)
    star_spheres, connection_lines = read_engine_text(arguments.template)
    edges, triangles = primitives_of(connection_lines)
    start_spheres = unpose_spheres(body, star_spheres, STAR_POSE)
    # The sphere on the head joint and the crown above it; 1 cm of slack for the rounded template.
    head_spheres = np.flatnonzero(start_spheres[:, 1] > body.rest_joints[HEAD_JOINT, 1] - 0.01)
    print(f"Head spheres kept as they are: {head_spheres.tolist()}")

    poses = np.loadtxt(arguments.poses, delimiter=",", skiprows=1)
    poses = np.concatenate([poses, mirrored_poses(poses)])
    started = time.perf_counter()
    skin = PosedSkin(body, poses)
    print(f"{len(poses)} poses ready in {time.perf_counter() - started:.0f} s")
    fit = MultiPoseFit(body, skin, edges, triangles, start_spheres, head_spheres, two_sided)
    fitted_spheres = fit.run(start_spheres, keep_margins=False)
    fitted_spheres = fit.run(fit.settle_bindings(fitted_spheres), keep_margins=True)

    margins = body.binding_margins(fitted_spheres[:, :3])
    print(f"Spheres with less than {MIN_BINDING_MARGIN * 1000:.0f} mm between two parent joints: "
          f"{ {int(index): round(1000 * margins[index], 2) for index in np.flatnonzero(margins < MIN_BINDING_MARGIN)} }")
    tpose_fit = MultiPoseFit(body, PosedSkin(body, np.zeros((1, 72))), edges, triangles, start_spheres, head_spheres, two_sided)
    for label, spheres in (("before", start_spheres), ("after", fitted_spheres)):
        for pose_label, measured in (("all fitted poses", fit), ("T-pose", tpose_fit)):
            print_quality(f"{label}, {pose_label}", body, measured.skin, measured.distances(spheres, max_hops=JOINT_COUNT), two_sided)
    write_engine_text(arguments.output_star, arguments.template, pose_spheres(body, fitted_spheres, STAR_POSE))
    write_engine_text(arguments.output_tpose, arguments.template, fitted_spheres)
    print(f"Written {arguments.output_star} and {arguments.output_tpose}")


if __name__ == "__main__":
    main()
