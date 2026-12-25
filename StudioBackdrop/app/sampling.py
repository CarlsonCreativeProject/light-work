"""Sampling and local planar fits in the oriented source coordinate system."""

import numpy as np


class InvalidSample(ValueError):
    """A source or destination no longer supplies usable repair pixels."""


def normalized_point(x, y, width, height):
    """Map a source point to saved fractional coordinates, including the last pixel."""
    return (min(1., max(0., x / max(1, width - 1))),
            min(1., max(0., y / max(1, height - 1))))


def source_points(points, shape):
    height, width = shape[:2]
    coords = np.asarray(points, dtype=np.float64)
    if (coords.ndim != 2 or coords.shape[1] != 2 or not np.isfinite(coords).all()
            or (coords < 0).any() or (coords > 1).any()):
        raise InvalidSample("Choose sample points inside the photo")
    return coords * (width - 1, height - 1)


def fit_plane(points, values):
    """Return an RGB plane using scaled coordinates for a stable fit."""
    origin = np.mean(points, axis=0)
    extent = max(1., np.abs(points - origin).max())
    design = np.column_stack((np.ones(len(points)), (points - origin) / extent))
    coefficients, _, rank, singular = np.linalg.lstsq(design, values, rcond=None)
    if rank < 3 or singular[-1] < singular[0] * .005:
        raise InvalidSample("Choose clean samples with both horizontal and vertical separation")

    def evaluate(coords):
        return coefficients[0] + ((coords - origin) / extent) @ coefficients[1:]

    return evaluate


def interpolation_points(coords, shape):
    height, width = shape[:2]
    if ((coords < 0).any() or (coords > (width - 1, height - 1)).any()
            or not np.isfinite(coords).all()):
        raise InvalidSample("The sample footprint extends outside the photo")
    lower = np.floor(coords).astype(np.intp)
    upper = np.ceil(coords).astype(np.intp)
    x0, y0 = lower.T
    x1, y1 = upper.T
    return ((y0, x0), (y0, x1), (y1, x0), (y1, x1)), coords - lower


def sample(rgb, coords, *, protected=None, excluded=None):
    """Bilinear sampling with rejection of contaminated source footprints."""
    corners, fraction = interpolation_points(coords, rgb.shape)
    if protected is not None and any(np.any(protected[corner] > 0) for corner in corners):
        raise InvalidSample("The sample footprint overlaps the protected subject")
    if excluded is not None and any(np.any(excluded(*corner)) for corner in corners):
        raise InvalidSample("Choose clean sample points outside the repair target")
    dx, dy = fraction.T
    weights = ((1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy)
    return sum(rgb[corner] * weight[:, None] for corner, weight in zip(corners, weights))
