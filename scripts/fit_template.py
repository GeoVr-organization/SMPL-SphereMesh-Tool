"""
fit_template.py
---------------
Fit a sphere mesh template (engine .txt) to the star-pose body, the way SMFitting/main.py
does: one regularized least-squares solve plus the hernia loop. The notebook runs headless,
with its three path cells overridden, so the fit is exactly the notebook's.

Usage
-----
  uv run python scripts/fit_template.py data/template.txt
      -> SMFitting/output/template_fitted.txt
  uv run python scripts/fit_template.py data/template.txt --output some/where.txt
  uv run python scripts/fit_template.py data/template.txt --install
      -> also copies the result over data/template.txt

The fitting surface is SMFitting/examples/SMPL_starpose_head.obj (body plus head), so the
head sphere is constrained. Override it with --obj.
"""

from __future__ import annotations

import argparse
import importlib.util
import shutil
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
FITTING_DIRECTORY = REPOSITORY_ROOT / "SMFitting"
NOTEBOOK_PATH = FITTING_DIRECTORY / "main.py"
DEFAULT_OBJ_PATH = FITTING_DIRECTORY / "examples" / "SMPL_starpose_head.obj"
INSTALL_PATH = REPOSITORY_ROOT / "data" / "template.txt"


def run_fit(template_path: Path, obj_path: Path, output_path: Path) -> dict:
    """Run main.py headless on template_path and save the hernia-loop result to output_path."""
    sys.path.insert(0, str(FITTING_DIRECTORY))
    spec = importlib.util.spec_from_file_location("fitting_notebook", NOTEBOOK_PATH)
    notebook_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(notebook_module)
    _, final_definitions = notebook_module.app.run(defs={
        "sphereMeshPath": str(template_path),
        "objPath": str(obj_path),
        "herniaSavePath": str(output_path),
    })
    return final_definitions["herniaHistory"][-1] | {"solves": len(final_definitions["herniaHistory"]) - 1}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("template", type=Path, help="engine .txt sphere mesh to fit (star pose)")
    parser.add_argument("--output", type=Path, help="where to save the fit (default SMFitting/output/<name>_fitted.txt)")
    parser.add_argument("--obj", type=Path, default=DEFAULT_OBJ_PATH, help="surface to fit to")
    parser.add_argument("--install", action="store_true", help="copy the result over data/template.txt")
    arguments = parser.parse_args()

    template_path = arguments.template.resolve()
    obj_path = arguments.obj.resolve()
    output_path = (arguments.output or FITTING_DIRECTORY / "output" / f"{template_path.stem}_fitted.txt").resolve()
    for required_path in (template_path, obj_path):
        if not required_path.exists():
            print(f"[ERROR] not found: {required_path}")
            return 1
    output_path.parent.mkdir(parents=True, exist_ok=True)

    final_iteration = run_fit(template_path, obj_path, output_path)
    print(f"[fit] {final_iteration['solves']} solves, {final_iteration['hernias']} hernias left, "
          f"min d {final_iteration['min d [mm]']:.2f} mm -> {output_path}")
    if arguments.install:
        shutil.copyfile(output_path, INSTALL_PATH)
        print(f"[fit] copied over {INSTALL_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
