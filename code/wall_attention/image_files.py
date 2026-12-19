from collections.abc import Callable
from pathlib import Path

import numpy as np
from nibabel.funcs import as_closest_canonical
from nibabel.loadsave import load
from nibabel.nifti1 import Nifti1Image
from nibabel.nifti2 import Nifti2Image

from .geometry import MASKS, PHASES, Image, Mask, Matrix, Series, read_series
from .registry import Exam
from .volumes import safe_child


def canonical_volume(path: Path) -> tuple[Image, Matrix]:
    if not path.name.endswith((".nii", ".nii.gz")):
        raise ValueError("Expected a three-dimensional NIfTI file")
    data = load(str(path))
    if not isinstance(data, (Nifti1Image, Nifti2Image)) or len(data.shape) != 3:
        raise ValueError("Each phase and structure requires one three-dimensional image")
    units: Callable[[], tuple[str, str]] = data.header.get_xyzt_units
    if units()[0] != "mm":
        raise ValueError("NIfTI spatial units must be millimetres")
    if not (int(data.header["sform_code"]) or int(data.header["qform_code"])):
        raise ValueError("No coded spatial transform in NIfTI header")
    canonical: Callable[[Nifti1Image], Nifti1Image] = as_closest_canonical
    oriented = canonical(data)
    affine = np.asarray(oriented.affine, dtype=np.float64)
    if not np.isfinite(affine).all():
        raise ValueError("Nonfinite image geometry")
    basis = affine[:3, :3]
    lengths = np.linalg.norm(basis, axis=0)
    if (lengths <= 0).any():
        raise ValueError("Degenerate voxel axis")
    directions = basis / lengths
    if not np.allclose(directions.T @ directions, np.eye(3), atol=1e-4):
        raise ValueError("Sheared axes need resampling onto an orthogonal common grid")
    values = np.asarray(
        oriented.get_fdata(dtype=np.float32, caching="unchanged"), dtype=np.float32
    )
    return values, affine


def acquisition(folder: Path, files: dict[str, str], exam: Exam) -> Series:
    if exam.delay is None:
        raise ValueError("Missing delayed acquisition")
    if files.get("archive"):
        if any(files.get(key) for key in (*PHASES, *MASKS, "reference_wall")):
            raise ValueError("Ambiguous combination of archive and separate volumes")
        series = read_series(safe_child(folder, files["archive"]))
        if series.delay != exam.delay or not np.isclose(series.thickness, exam.thickness):
            raise ValueError("Conflicting acquisition records")
        if any(
            np.array_equal(series.phases[i], series.phases[j])
            for i in range(3)
            for j in range(i)
        ):
            raise ValueError("Duplicate archived phases")
        return series
    keys = (*PHASES, *MASKS)
    if any(not files.get(k) for k in keys):
        raise ValueError("Missing CTA phase or structure mask in image manifest")
    phases: list[Image] = []
    masks: dict[str, Mask] = {}
    seen = set()
    transform = None
    for key in (*keys, "reference_wall"):
        if not files.get(key):
            continue
        path = safe_child(folder, files[key])
        if path.resolve() in seen:
            raise ValueError("Image file reused across channels or structures")
        seen.add(path.resolve())
        values, matrix = canonical_volume(path)
        if transform is None:
            transform = matrix
        elif values.shape != phases[0].shape or not np.allclose(
            matrix, transform, rtol=0, atol=1e-4
        ):
            raise ValueError("Phase and mask grids are not physically aligned")
        if key in PHASES:
            if any(np.array_equal(values, phase) for phase in phases):
                raise ValueError("Duplicate phase intensities")
            phases.append(values)
        else:
            if not np.isin(values, [0, 1]).all():
                raise ValueError("Masks must be binary")
            masks[key] = values.astype(bool)
    if transform is None:
        raise ValueError("Missing spatial reference")
    dx, dy, dz = np.linalg.norm(transform[:3, :3], axis=0)
    result = Series(
        np.stack(phases),
        masks,
        (float(dx), float(dy), float(dz)),
        exam.thickness,
        exam.delay,
        exam.motion,
    )
    result.validate()
    return result
