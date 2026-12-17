"""
rebuild_family.py
-----------------
Rebuild everything that descends from a hand-made base sphere mesh, in one call:

  1. pose   a base saved in the T-pose is brought to the star pose the fits work in;
  2. seed   SMFitting/main.py fits it to the body;
  3. control SMFitting/mainbeta.py on the seed and the beta 0 body: the GUI's startup template;
  4. betas  SMFitting/mainbeta.py on the seed and the body at beta N = +1, for N in 0..9;
  5. install the fits go to SMFitting/output, the control over the startup template, and
            betaN - control to the offsets directory;
  6. shapes scripts/bulk_spheremesh.py rewrites ShapeN/SM_shapeN.txt of the simulator assets.

Nothing is replaced until every fit has finished. Takes about 4 minutes.

Usage
-----
  uv run python scripts/rebuild_family.py data/save_DDMMYYYY_HHMM.json
  uv run python scripts/rebuild_family.py data/template_female_base.txt --gender female

The base may be the .txt or the .json that the GUI's Save writes together. Prefer the .json: it
keeps the spheres' joints at full precision, so posing it moves no sphere by rounding.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import torch as tc

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts"))

from bulk_spheremesh import shown_spheremesh_text, start_headless_application  # noqa: E402
from extract_beta_offsets import compute_offsets, load_spheres, write_csv  # noqa: E402
from fit_template import FITTING_DIRECTORY, run_fit  # noqa: E402
from src.smpl_models import (  # noqa: E402
    FEMALE, GENDERS, MALE, beta_offsets_directory, load_smpl_model, startup_spheremesh_template_path,
)
from src.ui_widgets import SPHEREMESH_TXT_TITLE, MainWindow, default_theta_tensor  # noqa: E402

BETA_COUNT = 10
STAR_POSE_FOOT_X = 0.2  # m; the feet are at |x| 0.10 in the T-pose and 0.35 in the star pose
BETA_NOTEBOOK_PATH = FITTING_DIRECTORY / "mainbeta.py"
EXAMPLES_DIRECTORY = FITTING_DIRECTORY / "examples"
SHAPES_DIRECTORY = Path.home() / "Documents" / "ClothSimulatorAssetsTests"


@dataclass(frozen=True)
class FamilyPaths:
    """The surfaces one gender is fitted to, and where its fits are kept."""

    seed_surface: Path  # what main.py fits the base to
    base_surface: Path  # the beta 0 body of every mainbeta.py run
    beta_surface_pattern: str  # .format(N) is the body at beta N = +1
    fit_directory: Path
    head_radius: float | None  # m, radius of the pinned head sphere; None keeps HeadJointPin's
    shapes_folder: str  # under the simulator assets
    betas_file: str


FAMILY_PATHS = {
    MALE: FamilyPaths(
        seed_surface=EXAMPLES_DIRECTORY / "SMPL_starpose_head.obj",
        base_surface=EXAMPLES_DIRECTORY / "SMPL_starpose_head.obj",
        beta_surface_pattern=str(EXAMPLES_DIRECTORY / "OBJ_head" / "beta{}.obj"),
        fit_directory=FITTING_DIRECTORY / "output",
        head_radius=None,
        shapes_folder="Male",
        betas_file="betas_male.txt",
    ),
    FEMALE: FamilyPaths(
        seed_surface=EXAMPLES_DIRECTORY / "SMPL_female.obj",
        base_surface=EXAMPLES_DIRECTORY / "OBJ_female" / "female_base.obj",
        beta_surface_pattern=str(EXAMPLES_DIRECTORY / "OBJ_female" / "female_beta{}.obj"),
        fit_directory=FITTING_DIRECTORY / "output" / "female",
        head_radius=0.047,
        shapes_folder="Female",
        betas_file="betas_female.txt",
    ),
}


def star_pose_text(base_path: Path, gender: str) -> str:
    """The base as an engine .txt in the star pose, posed by the tool when it is in the T-pose."""
    application = start_headless_application()
    window = MainWindow(load_smpl_model(gender), gender)
    window.show()
    application.processEvents()
    manager = window.sphere_manager
    try:
        star_theta = default_theta_tensor()
        rest_theta = tc.zeros_like(star_theta)
        # The spheres are bound where the file puts them, so the body must be in the file's pose.
        window._on_theta_changed(rest_theta)
        window._load_spheremesh_file(base_path)
        lowest_sphere_center = min((sphere.get_center() for sphere in manager.spheres), key=lambda center: center[1])
        if abs(lowest_sphere_center[0]) > STAR_POSE_FOOT_X:
            # Straight from the file: the tool rounds the centres to 3 decimals when it loads one.
            if base_path.suffix.lower() == ".txt":
                return base_path.read_text(encoding="utf-8")
            converter = window._load_conversion_script("json2txt")
            return converter.convert_json_to_text(input_path=base_path, title=SPHEREMESH_TXT_TITLE)
        window._on_theta_changed(star_theta)
        return shown_spheremesh_text(window)
    finally:
        manager.has_unsaved_changes = False
        window.close()


def run_beta_fit(seed_path: Path, base_surface: Path, beta_surface: Path, output_path: Path) -> dict:
    """Run mainbeta.py headless on one body and return the last entry of its hernia loop.

    The pinned head radius is the one run_fit set for the seed.
    """
    spec = importlib.util.spec_from_file_location("beta_fitting_notebook", BETA_NOTEBOOK_PATH)
    notebook_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(notebook_module)
    _, final_definitions = notebook_module.app.run(defs={
        "sphereMeshPath": str(seed_path),
        "objPath": str(base_surface),
        "betaObjPath": str(beta_surface),
        "herniaSavePath": str(output_path),
    })
    return final_definitions["herniaHistory"][-1] | {"solves": len(final_definitions["herniaHistory"]) - 1}


def report_fit(name: str, final_iteration: dict) -> None:
    """Print one line per fit: solves, hernias left and the deepest vertex."""
    print(f"[fit] {name}: {final_iteration['solves']} solves, {final_iteration['hernias']} hernias left, "
          f"min d {final_iteration['min d [mm]']:.2f} mm", flush=True)


def fit_family(base_text: str, paths: FamilyPaths, output_directory: Path) -> None:
    """Write base_starpose, seed, control and beta0..9 .txt to output_directory."""
    output_directory.mkdir(parents=True, exist_ok=True)
    base_path = output_directory / "base_starpose.txt"
    seed_path = output_directory / "seed.txt"
    base_path.write_text(base_text, encoding="utf-8")
    report_fit("seed", run_fit(base_path, paths.seed_surface, seed_path, paths.head_radius))
    surface_by_name = {"control": paths.base_surface}
    for beta_index in range(BETA_COUNT):
        surface_by_name[f"beta{beta_index}"] = Path(paths.beta_surface_pattern.format(beta_index))
    for name, surface in surface_by_name.items():
        # Same seed for the control and every beta: the fit's own drift then cancels in the offsets.
        report_fit(name, run_beta_fit(seed_path, paths.base_surface, surface, output_directory / f"{name}.txt"))


def write_offsets(fit_directory: Path, offsets_directory: Path) -> None:
    """Write betaN - control as offsets_directory/betaN.csv."""
    control_spheres = load_spheres(fit_directory / "control.txt", "control")
    for beta_index in range(BETA_COUNT):
        beta_spheres = load_spheres(fit_directory / f"beta{beta_index}.txt", f"beta{beta_index}")
        write_csv(compute_offsets(control_spheres, beta_spheres), offsets_directory / f"beta{beta_index}.csv")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base", type=Path, help="hand-made sphere mesh, the GUI's .json or .txt, T-pose or star pose")
    parser.add_argument("--gender", choices=GENDERS, default=MALE)
    arguments = parser.parse_args()

    paths = FAMILY_PATHS[arguments.gender]
    base_path = arguments.base.resolve()
    shapes_directory = SHAPES_DIRECTORY / paths.shapes_folder
    os.environ.setdefault("MPLBACKEND", "Agg")  # the notebooks draw figures nobody looks at here
    with tempfile.TemporaryDirectory() as temporary_directory:
        family_directory = Path(temporary_directory)
        fit_family(star_pose_text(base_path, arguments.gender), paths, family_directory)
        paths.fit_directory.mkdir(parents=True, exist_ok=True)
        for fit_path in family_directory.glob("*.txt"):
            shutil.copyfile(fit_path, paths.fit_directory / fit_path.name)

    template_path = startup_spheremesh_template_path(arguments.gender)
    shutil.copyfile(paths.fit_directory / "control.txt", template_path)
    write_offsets(paths.fit_directory, beta_offsets_directory(arguments.gender))
    print(f"[install] {template_path} and {beta_offsets_directory(arguments.gender)}", flush=True)

    # A fresh process, so the tool starts on the template and the offsets just installed.
    subprocess.run([sys.executable, str(REPOSITORY_ROOT / "scripts" / "bulk_spheremesh.py"),
                    str(shapes_directory / paths.betas_file), str(shapes_directory),
                    "--gender", arguments.gender, "--overwrite"], check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
