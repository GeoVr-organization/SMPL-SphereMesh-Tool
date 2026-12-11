"""Loading and caching of the gendered SMPL body models shipped in ``SMPL_models/``."""

from __future__ import annotations

from pathlib import Path

from smpl_pytorch.smpl import SMPL, load_numpy_params

from src.app_paths import data_file, smpl_models_dir

MALE = "male"
FEMALE = "female"

GENDERS: tuple[str, ...] = (MALE, FEMALE)

_GENDER_TO_MODEL_FILENAME: dict[str, str] = {
    MALE: "basicmodel_m_lbs_10_207_0_v1.0.0.npz",
    FEMALE: "basicModel_f_lbs_10_207_0_v1.0.0.npz",
}

GENDER_TO_DISPLAY_NAME: dict[str, str] = {
    MALE: "Male",
    FEMALE: "Female",
}

# Default sphere configuration shipped for each body model.
_GENDER_TO_TEMPLATE_FILENAME: dict[str, str] = {
    MALE: "template_male_1.0.json",
    FEMALE: "template_female_1.0.json",
}

# The sphere configuration the GUI starts on, where it differs from the shipped one: the
# SMFitting control fit in the star pose the GUI starts in (SMFitting/mainbeta.py seeded
# with template_male_1.3_seed_starpose.txt, run on the base mesh), which the beta offsets in
# data/offsets are taken against. It lives in data/, apart from SMFitting/output/, which the
# notebooks rewrite. Scripts that fit on the neutral body keep using spheremesh_template_path.
_GENDER_TO_STARTUP_TEMPLATE_FILENAME: dict[str, str] = {
    MALE: "template.txt",
    FEMALE: "template_female_control.txt",
}

# Beta offsets (betaN.csv, one row per sphere) of each body model, under data/. They are
# taken against that gender's startup template, so they only fit it: the female ones are
# against template_female_control.txt (SMFitting/mainbeta.py seeded with template_female.txt).
_GENDER_TO_BETA_OFFSETS_DIRECTORY: dict[str, str] = {
    MALE: "offsets",
    FEMALE: "offsets_female",
}

# Loading an .npz and building the torch buffers takes about a second, so keep every
# model that has been requested alive: switching gender back and forth is then instant.
_loaded_models_by_gender: dict[str, SMPL] = {}


def smpl_model_path(gender: str) -> Path:
    """Path of the .npz parameter file for *gender* (``"male"`` or ``"female"``)."""
    try:
        filename = _GENDER_TO_MODEL_FILENAME[gender]
    except KeyError:
        raise ValueError(
            f"Unknown SMPL gender {gender!r}; expected one of {GENDERS}"
        ) from None
    return smpl_models_dir() / filename


def spheremesh_template_path(gender: str) -> Path:
    """Path of the default sphere configuration that goes with the *gender* body model."""
    try:
        filename = _GENDER_TO_TEMPLATE_FILENAME[gender]
    except KeyError:
        raise ValueError(
            f"Unknown SMPL gender {gender!r}; expected one of {GENDERS}"
        ) from None
    return data_file(filename)


def startup_spheremesh_template_path(gender: str) -> Path:
    """Path of the sphere configuration the GUI loads for *gender*: a tool .json or an engine .txt."""
    startup_filename = _GENDER_TO_STARTUP_TEMPLATE_FILENAME.get(gender)
    if startup_filename is None:
        return spheremesh_template_path(gender)
    return data_file(startup_filename)


def beta_offsets_directory(gender: str) -> Path:
    """Directory of the betaN.csv offsets that go with *gender*'s startup template."""
    try:
        directory_name = _GENDER_TO_BETA_OFFSETS_DIRECTORY[gender]
    except KeyError:
        raise ValueError(
            f"Unknown SMPL gender {gender!r}; expected one of {GENDERS}"
        ) from None
    return data_file(directory_name)


def load_smpl_model(gender: str) -> SMPL:
    """Return the SMPL model for *gender*, loading it from disk on first use."""
    cached_model = _loaded_models_by_gender.get(gender)
    if cached_model is not None:
        return cached_model

    model_path = smpl_model_path(gender)
    if not model_path.is_file():
        raise FileNotFoundError(f"SMPL model file not found: {model_path}")

    smpl_model = SMPL(load_numpy_params(model_path))
    _loaded_models_by_gender[gender] = smpl_model
    return smpl_model
