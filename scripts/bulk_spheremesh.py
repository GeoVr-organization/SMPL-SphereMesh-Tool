"""Build one engine .txt sphere mesh per body shape, as the tool would by hand.

The list file has one body per line: an id, then its 10 betas, separated by spaces.
For each line the script opens the tool, does Load betas, turns both hips' Z back to 0 and
saves. The tool starts in the star pose; the FBX body the simulator binds the spheres to is
in the T-pose. Line N (from 0) goes to <output>/ShapeN/SM_shapeN.txt.

Run with: uv run python scripts/bulk_spheremesh.py betas.txt <output> [--gender female]
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import torch as tc

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPOSITORY_ROOT))

from PyQt6.QtWidgets import QApplication  # noqa: E402

from src import ui_widgets  # noqa: E402
from src.smpl_models import FEMALE, MALE, load_smpl_model  # noqa: E402
from src.ui_widgets import SPHEREMESH_TXT_TITLE, MainWindow, set_non_interactive  # noqa: E402

BETA_COUNT = 10


def read_body_list(list_path: Path) -> list[tuple[str, list[float]]]:
    """(id, betas) of every non-empty line of the list file."""
    bodies = []
    for line in list_path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 1 + BETA_COUNT:
            raise SystemExit(f"{list_path}: expected an id and {BETA_COUNT} betas, got: {line!r}")
        bodies.append((fields[0], [float(field) for field in fields[1:]]))
    return bodies


def build_spheremesh_text(application: QApplication, gender: str, betas: list[float]) -> str:
    """The .txt Save would write after Load betas and putting the legs in the T-pose."""
    window = MainWindow(load_smpl_model(gender), gender)
    window.show()
    application.processEvents()
    manager = window.sphere_manager
    try:
        window.beta_slider_group.beta_line_edit.setText(", ".join(str(beta) for beta in betas))
        window.beta_slider_group.load_betas_from_text()
        # Without the offsets the spheres would only follow the skeleton, not the new shape.
        if not manager.has_beta_offsets_loaded() or manager.applied_beta.tolist() != betas:
            raise SystemExit("The beta offsets were not applied: see the warnings above.")
        window._on_theta_changed(tc.zeros_like(window.theta))

        with tempfile.TemporaryDirectory() as directory:
            json_path = Path(directory) / "spheres.json"
            manager.save_to_json(str(json_path))
            converter = window._load_conversion_script("json2txt")
            return converter.convert_json_to_text(input_path=json_path, title=SPHEREMESH_TXT_TITLE)
    finally:
        manager.has_unsaved_changes = False
        window.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("list_file", type=Path, help="one body per line: id and 10 betas")
    parser.add_argument("output", type=Path, help="folder that gets ShapeN/SM_shapeN.txt")
    parser.add_argument("--gender", choices=(MALE, FEMALE), default=MALE)
    parser.add_argument("--overwrite", action="store_true", help="replace existing SM_shapeN.txt files")
    arguments = parser.parse_args()

    bodies = read_body_list(arguments.list_file)
    output_paths = [arguments.output / f"Shape{index}" / f"SM_shape{index}.txt" for index in range(len(bodies))]
    existing_paths = [path for path in output_paths if path.exists()]
    if existing_paths and not arguments.overwrite:
        raise SystemExit("Already there (use --overwrite):\n" + "\n".join(map(str, existing_paths)))

    set_non_interactive(True)
    for box_function in ("information", "warning", "critical"):
        setattr(ui_widgets.QMessageBox, box_function, staticmethod(lambda *args, **keywords: print(*args[1:])))
    application = QApplication.instance() or QApplication(sys.argv)

    for (body_id, betas), output_path in zip(bodies, output_paths):
        text = build_spheremesh_text(application, arguments.gender, betas)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text, encoding="utf-8")
        print(f"[done] {body_id} -> {output_path}")


if __name__ == "__main__":
    main()
