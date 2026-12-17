"""
export_beta_objs.py
-------------------
Write the star-pose body of one SMPL gender at beta N = +1 (every other beta 0) as an .obj for
each N in 0..9, plus the base body, keeping only the vertices of a reference .obj. This is what
the GUI's File > Export > Export OBJ gives after setting one beta to +1, without opening the GUI.

The reference .obj (for example SMFitting/examples/SMPL_female.obj, already without hands and
feet) is matched to the SMPL vertices by position at beta 0, so the output has its vertices in
its order and its triangles. Files carry no normals, so loadObjMesh area-weights them the same
way for the base and every beta (a base with file normals would not be comparable).

Prints the HeadJointPin.headJointBySurface entry of each file: joint 15 as the GUI's "To joint"
gives it (J_regressor @ posed vertices), in the frame of the text files.

Usage
-----
  uv run python scripts/export_beta_objs.py --gender female \\
      --reference SMFitting/examples/SMPL_female.obj \\
      --output-dir SMFitting/examples/OBJ_female --prefix female_
      -> OBJ_female/female_base.obj, female_beta0.obj ... female_beta9.obj
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch as tc
from scipy.spatial import cKDTree

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT / "SMFitting"))

from src.smpl_models import GENDERS, load_smpl_model  # noqa: E402
from src.ui_widgets import default_theta_tensor  # noqa: E402
from ObjMesh import loadObjMesh  # noqa: E402

BETA_COUNT = 10
MATCH_TOLERANCE = 1e-5  # m; a reference vertex further than this from every SMPL vertex is not SMPL


def posed_vertices(model, beta_index: int | None) -> np.ndarray:
    """Star-pose vertices (6890, 3) at beta[beta_index] = +1, or at beta 0 for None."""
    beta = tc.zeros(BETA_COUNT, dtype=tc.float64)
    if beta_index is not None:
        beta[beta_index] = 1.0
    with tc.no_grad():
        return model(beta, default_theta_tensor()).vertices.reshape(-1, 3).numpy()


def head_joint(model, vertices: np.ndarray) -> np.ndarray:
    """Joint 15 of the posed body, regressed from its vertices like the GUI's "To joint"."""
    return (model.skinning_joint_regressor.numpy() @ vertices)[15]


def write_obj(path: Path, vertices: np.ndarray, triangles: np.ndarray) -> None:
    """Write vertices and triangles only, 1-based, the way the GUI's Export OBJ does."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as obj_file:
        for vertex in vertices:
            obj_file.write(f"v {vertex[0]:.6f} {vertex[1]:.6f} {vertex[2]:.6f}\n")
        for triangle in triangles + 1:
            obj_file.write(f"f {triangle[0]} {triangle[1]} {triangle[2]}\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gender", choices=GENDERS, required=True)
    parser.add_argument("--reference", type=Path, required=True, help=".obj with only the vertices to keep")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prefix", default="", help="prepended to base.obj and betaN.obj")
    arguments = parser.parse_args()

    model = load_smpl_model(arguments.gender)
    base_vertices = posed_vertices(model, None)
    reference_vertices, triangles, _ = loadObjMesh(arguments.reference)
    gaps, kept_indices = cKDTree(base_vertices).query(reference_vertices)
    if gaps.max() > MATCH_TOLERANCE:
        print(f"[ERROR] {arguments.reference.name} is not the star-pose {arguments.gender} body: "
              f"a vertex is {1000 * gaps.max():.4f} mm from SMPL")
        return 1
    if len(set(kept_indices)) != len(kept_indices):
        print("[ERROR] two reference vertices map to the same SMPL vertex")
        return 1
    print(f"[export] {len(kept_indices)} of {len(base_vertices)} vertices kept, {len(triangles)} triangles, "
          f"max gap {1000 * gaps.max():.4f} mm")

    for beta_index in [None, *range(BETA_COUNT)]:
        name = f"{arguments.prefix}{'base' if beta_index is None else f'beta{beta_index}'}.obj"
        vertices = base_vertices if beta_index is None else posed_vertices(model, beta_index)
        write_obj(arguments.output_dir / name, vertices[kept_indices], triangles)
        joint = head_joint(model, vertices)
        print(f'    "{name}": ({joint[0]:.6f}, {joint[1]:.6f}, {joint[2]:.6f}),')
    return 0


if __name__ == "__main__":
    sys.exit(main())
