from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import affine_transform, gaussian_filter, map_coordinates
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

type Image = NDArray[np.float32]
type Matrix = NDArray[np.float64]
type Mask = NDArray[np.bool_]
type Spacing = tuple[float, float, float]
type Shape = tuple[int, int, int]

PHASES = ("native", "arterial", "delayed")
MASKS = ("body", "aorta", "sac", "thrombus")


@dataclass(frozen=True)
class Series:
    phases: Image
    masks: dict[str, Mask]
    spacing: Spacing
    thickness: float
    delay: float
    motion: bool

    def validate(self) -> None:
        if self.phases.ndim != 4 or self.phases.shape[0] != 3:
            raise ValueError("All three CTA phases are required")
        if self.motion or self.delay != 70 or not 0 < self.thickness <= 1.25:
            raise ValueError("Acquisition quality control failed")
        if len(self.spacing) != 3 or not all(0 < s < np.inf for s in self.spacing):
            raise ValueError("Invalid physical spacing")
        if not np.isfinite(self.phases).all():
            raise ValueError("Nonfinite CTA intensity")
        for key in MASKS:
            if key not in self.masks or self.masks[key].shape != self.phases.shape[1:]:
                raise ValueError(f"Missing or mismatched {key} mask")
            if key != "thrombus" and not self.masks[key].any():
                raise ValueError(f"Empty {key} mask")
        if (
            "reference_wall" in self.masks
            and self.masks["reference_wall"].shape != self.phases.shape[1:]
        ):
            raise ValueError("Unregistered reference wall")
        if not np.any(self.masks["body"] & self.masks["sac"]):
            raise ValueError("Sac outside the body region")

    @property
    def centre(self) -> Matrix:
        coordinates = np.argwhere(self.masks["sac"])
        bounds = coordinates.min(0) + coordinates.max(0)
        return np.asarray(bounds * 0.5, dtype=np.float64)


def read_series(path: Path) -> Series:
    with np.load(path, allow_pickle=False) as archive:
        fields = {*PHASES, *MASKS, "spacing", "thickness", "delay", "motion"}
        if fields - set(archive.files):
            raise ValueError("Incomplete phase, mask or acquisition record")
        masks = {}
        keys = (*MASKS, "reference_wall") if "reference_wall" in archive else MASKS
        for key in keys:
            values = archive[key]
            if not np.isin(values, [0, 1]).all():
                raise ValueError("Binary segmentation masks required")
            masks[key] = values.astype(bool)
        if archive["motion"].item() not in (0, 1):
            raise ValueError("Motion status must be binary")
        series = Series(
            np.stack([archive[key] for key in PHASES]).astype(np.float32),
            masks,
            tuple(archive["spacing"].tolist()),
            float(archive["thickness"].item()),
            float(archive["delay"].item()),
            bool(archive["motion"].item()),
        )
    series.validate()
    return series


def homogeneous(linear: Matrix, offset: Matrix) -> Matrix:
    matrix = np.eye(4)
    matrix[:3, :3] = linear
    matrix[:3, 3] = offset
    return matrix


def centred_transform(fixed: Series, moving: Series, linear: Matrix, shift: Matrix) -> Matrix:
    transform = np.diag(1 / np.array(moving.spacing)) @ linear @ np.diag(fixed.spacing)
    offset = moving.centre + shift / moving.spacing - transform @ fixed.centre
    return homogeneous(transform, offset)


def similarity(reference: Matrix, candidate: Matrix) -> float:
    counts, _, _ = np.histogram2d(reference, candidate, bins=32, range=[[0, 1], [0, 1]])
    mass = counts / counts.sum()
    independent = mass.sum(axis=1, keepdims=True) * mass.sum(axis=0, keepdims=True)
    nonempty = mass > 0
    return float(np.sum(mass[nonempty] * np.log(mass[nonempty] / independent[nonempty])))


def clipped(series: Series, channel: int) -> tuple[Image, Matrix]:
    image = series.phases[channel]
    values = image[series.masks["body"]]
    limits = np.percentile(values, [1, 99], overwrite_input=True)
    low, high = limits
    if low >= high:
        raise ValueError("Body histogram lacks intensity variation")
    normalized = np.empty_like(image, dtype=np.float32)
    np.clip(image, low, high, out=normalized)
    normalized -= low
    normalized /= high - low
    np.clip(normalized, 0.0, 1.0, out=normalized)
    return normalized, limits


def align(fixed: Series, moving: Series, iterations: int = 25) -> Matrix:
    fixed.validate()
    moving.validate()
    if iterations <= 0:
        raise ValueError("Registration requires positive iteration budget")
    target = clipped(fixed, 1)[0]
    source = clipped(moving, 1)[0]
    a, b = fixed.centre, moving.centre
    scale = np.asarray(fixed.spacing)[:, None]
    inverse = 1 / np.array(moving.spacing)[:, None]
    locations = np.argwhere(fixed.masks["body"])
    samples = np.linspace(0, len(locations) - 1, min(24000, len(locations)), dtype=int)
    coordinates = locations[samples].T
    physical = scale * (coordinates - a[:, None])
    if physical.shape[1] < 32:
        raise ValueError("Too few voxels for registration")
    parameters = np.zeros(12)
    for rigid, sigma in ((True, 1.5), (False, 0.6)):
        blurred = gaussian_filter(source, sigma)
        reference = gaussian_filter(target, sigma)[tuple(coordinates)].astype(np.float64)

        def cost(trial: Matrix) -> float:
            linear = (
                Rotation.from_rotvec(trial[:3]).as_matrix()
                if rigid
                else np.eye(3) + trial[:9].reshape(3, 3)
            )
            displaced = (
                inverse * (np.einsum("ij,jk->ik", linear, physical) + trial[-3:, None])
                + b[:, None]
            )
            inside = ((displaced >= 0) & (displaced < np.array(source.shape)[:, None] - 1)).all(
                0
            )
            if inside.mean() < 0.4:
                return 1.0
            warped = map_coordinates(blurred, displaced[:, inside], order=1)
            score = similarity(reference[inside], warped.astype(np.float64))
            distortion = np.square(linear.T @ linear - np.eye(3)).sum()
            return float(-score * inside.mean() + 0.05 * distortion)

        initial = np.zeros(6) if rigid else parameters
        bounds = [(-0.25, 0.25)] * (len(initial) - 3) + [(-15, 15)] * 3
        optimum = minimize(
            cost,
            initial,
            bounds=bounds,
            method="Powell",
            options={"maxiter": iterations, "xtol": 0.002},
        )
        if not np.isfinite(optimum.fun):
            raise ValueError("Nonfinite registration objective")
        best = optimum.x if optimum.fun < cost(initial) else initial
        if rigid:
            rotation = Rotation.from_rotvec(best[:3]).as_matrix()
            parameters[:9] = (rotation - np.eye(3)).ravel()
            parameters[9:] = best[3:]
        else:
            parameters = best
    linear = np.eye(3) + parameters[:9].reshape(3, 3)
    if np.linalg.det(linear) <= 0:
        raise ValueError("Registration would reverse orientation")
    return centred_transform(fixed, moving, linear, parameters[9:])


def resample(image: Image, matrix: Matrix, shape: Shape, discrete: bool) -> Image:
    values = affine_transform(
        image, matrix, output_shape=shape, order=0 if discrete else 1, cval=0.0
    )
    return np.asarray(values, dtype=np.float32)


@dataclass(frozen=True)
class Crop:
    image: Image
    masks: dict[str, Mask]
    transform: Matrix
    percentiles: Matrix
    spacing: Spacing

    def save(self, path: Path) -> None:
        with path.open("xb") as stream:
            np.savez_compressed(
                stream,
                image=self.image,
                transform=self.transform,
                percentiles=self.percentiles,
                spacing=self.spacing,
                **self.masks,
            )


def prepare(
    series: Series,
    shape: Shape = (96, 96, 64),
    spacing: Spacing = (0.8, 0.8, 1.0),
    reference: Series | None = None,
) -> Crop:
    series.validate()
    base = reference if reference is not None else series
    scale = np.diag(np.array(spacing) / base.spacing)
    centre = (np.asarray(shape) - 1) / 2
    transform = homogeneous(scale, base.centre - scale @ centre)
    if reference is not None:
        transform = align(reference, series) @ transform
    channels = np.empty((len(PHASES), *shape), dtype=np.float32)
    limits = np.empty((2, len(PHASES)), dtype=np.float64)
    for channel in range(len(PHASES)):
        phase, limits[:, channel] = clipped(series, channel)
        channels[channel] = resample(phase, transform, shape, False)
        del phase
    masks = {
        key: resample(mask.astype(np.float32), transform, shape, True) > 0
        for key, mask in series.masks.items()
    }
    if not masks["aorta"].any() or not masks["sac"].any():
        raise ValueError("The registered field misses the aorta or sac")
    return Crop(channels, masks, transform, limits, spacing)
