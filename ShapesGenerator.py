"""
ShapesGenerator.py

This module provides functions for generating various model objects.

Basic shapes (original functions, same signatures and results for the same seed; faster, with an optional `rng`):
    generate_random_spherical_particles - 2D/3D arrays with randomly positioned spherical particles
    generate_sphere_slices - 3D arrays with random spheres confined to a thin slice
    generate_random_lines - 2D/3D images filled with randomly oriented straight line segments
    generate_line_grid_2d - 2D regular line grids with random orientation and position
    make_circle_grid - 2D grids of circles with specified spacing and radius

Test objects for imaging simulations (2D and 3D):
    generate_filaments - random-walk "fibres" (curved, persistent paths) with log-normal brightness
    generate_points - Gaussian point sources with log-normal brightness
    generate_smooth_field - log-normal random field with a power-law spectrum (cell-like / textured structure)
    generate_dense_object - many filaments + weak low-frequency background       (broad spectrum, "easy" for blind estimators)
    generate_sparse_object - a few filaments + bright point sources              (flat spectrum, "hard" for blind estimators)
    generate_smooth_object - log-normal power-law field                          (spectrum falls steeply with frequency)
    generate_object - dispatcher: kind in {'dense', 'sparse', 'smooth'}

All objects are non-negative, periodic (filaments and blurring wrap around the array edges, so they can be used directly in
FFT-based simulations) and normalised to unit mean. Random numbers: pass `rng` (an int seed, a numpy RandomState or
Generator); if it is None the global numpy random state is used. `generate_default=True` (original functions) uses the
fixed seed 1234 on a private generator, i.e. the same numbers as before, without touching the global random state.
"""

from __future__ import annotations

from itertools import product
from typing import Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter


# --------------------------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------------------------
def _parse_point_number(point_number, dim: int) -> tuple[int, ...]:
    if isinstance(point_number, (int, np.integer)):
        return (int(point_number),) * dim
    shape = tuple(int(n) for n in point_number)
    if len(shape) != dim:
        raise ValueError("`point_number` dimensionality does not match `image_size`.")
    return shape


def _get_rng(rng=None, generate_default: bool = False):
    """Return an object with the legacy RandomState API (uniform, normal, lognormal, rand, randint).

    generate_default -> RandomState(1234) (same stream as np.random.seed(1234), without changing the global state);
    int -> RandomState(int); RandomState -> itself; Generator -> RandomState seeded from it; None -> the global numpy state.
    """
    if generate_default:
        return np.random.RandomState(1234)
    if rng is None:
        return np.random
    if isinstance(rng, (int, np.integer)):
        return np.random.RandomState(int(rng))
    if isinstance(rng, np.random.Generator):
        return np.random.RandomState(int(rng.integers(0, 2 ** 31 - 1)))
    return rng


def _normalise_mean(array: np.ndarray) -> np.ndarray:
    mean = array.mean()
    return array / mean if mean > 0 else array


def _add_spheres(array: np.ndarray, size: Sequence[float], centers: np.ndarray, radius: float, intensity: float) -> None:
    """Add `intensity` to every voxel closer than `radius` to a centre. Only a bounding box around each centre is evaluated.

    Voxel i along axis d sits at physical position (i / N_d - 1/2) * size_d (as in the original implementation).
    """
    shape = array.shape
    dim = array.ndim
    for c in centers:
        slices, coords = [], []
        for d in range(dim):
            lo = int(np.floor(((c[d] - radius) / size[d] + 0.5) * shape[d])) - 1
            hi = int(np.ceil(((c[d] + radius) / size[d] + 0.5) * shape[d])) + 1
            lo, hi = max(lo, 0), min(hi, shape[d] - 1)
            if hi < lo:
                break
            idx = np.arange(lo, hi + 1)
            slices.append(slice(lo, hi + 1))
            coords.append((idx / shape[d] - 0.5) * size[d])
        else:
            grids = np.meshgrid(*coords, indexing='ij')
            dist2 = sum((g - c[d]) ** 2 for d, g in enumerate(grids))
            array[tuple(slices)][dist2 < radius ** 2] += intensity


# --------------------------------------------------------------------------------------------------------------------
# basic shapes (original functions)
# --------------------------------------------------------------------------------------------------------------------
def generate_random_spherical_particles(image_size: tuple[int, ...],
                                        point_number: int | tuple[int, ...],
                                        radius: float = 0.1,
                                        num_particles: int = 10,
                                        intensity: int = 1000,
                                        generate_default: bool = False,
                                        rng=None) -> np.ndarray:
    """
    Generate a 2D or 3D array containing randomly positioned spherical particles (discs in 2D).

    Each sphere contributes a constant `intensity` to all voxels within its volume; overlapping spheres add up.

    Parameters
    ----------
    image_size : tuple of 2 or 3 floats
        Physical size of the volume in each dimension. The origin is at the array centre.
    point_number : int or (Nx, Ny[, Nz])
        Number of grid points along each dimension. A single int is used for every dimension.
    radius : float
        Physical radius of each sphere.
    num_particles : int
        Number of spheres.
    intensity : float
        Value added to voxels within each sphere.
    generate_default : bool
        Fixed seed 1234 (reproducible). Does not modify the global random state.
    rng : None, int, RandomState or Generator
        Source of randomness (ignored if generate_default).

    Returns
    -------
    np.ndarray (float32) of shape `point_number` (one entry per dimension of `image_size`).
    """
    random = _get_rng(rng, generate_default)
    dim = len(image_size)
    if dim not in (2, 3):
        raise ValueError("Invalid dimensionality. Choose either 2 or 3.")
    shape = _parse_point_number(point_number, dim)
    size = [float(s) for s in image_size]
    array = np.zeros(shape, dtype=np.float32)
    centers = np.column_stack([random.rand(num_particles) * size[d] - size[d] / 2 for d in range(dim)])
    _add_spheres(array, size, centers, radius, intensity)
    return array


def generate_sphere_slices(image_size: tuple[float, float, float],
                           point_number: int | tuple[int, int, int],
                           r: float = 0.1,
                           N: int = 10,
                           I: int = 1000,
                           generate_default: bool = False,
                           rng=None) -> np.ndarray:
    """
    Generate a 3D array with random spheres confined to a thin slice (centres in the plane z = 0).

    Parameters
    ----------
    image_size : (sx, sy, sz) physical size of the volume.
    point_number : int or (Nx, Ny, Nz)
    r : float
        Sphere radius (physical units).
    N : int
        Number of spheres.
    I : float
        Value added to voxels within each sphere.
    generate_default, rng : see generate_random_spherical_particles.

    Returns
    -------
    np.ndarray (float32) of shape `point_number`.
    """
    random = _get_rng(rng, generate_default)
    dim = len(image_size)
    if dim != 3:
        raise ValueError("`generate_sphere_slices` expects a 3-D `image_size`.")
    shape = _parse_point_number(point_number, dim)
    sx, sy, sz = map(float, image_size)
    array = np.zeros(shape, dtype=np.float32)
    cx = random.rand(N) * sx - sx / 2
    cy = random.rand(N) * sy - sy / 2
    centers = np.column_stack((cx, cy, np.zeros(N)))
    _add_spheres(array, (sx, sy, sz), centers, r, I)
    return array


def generate_random_lines(
    image_size: Sequence[float],
    point_number: int | Tuple[int, ...],
    line_width: float | Sequence[float],
    num_lines: int,
    intensity: float,
    generate_default: bool = False,
    rng=None,
    width_in_pixels: bool = True,
) -> np.ndarray:
    """
    Generate a 2D or 3D image filled with randomly oriented straight line segments.

    Parameters
    ----------
    image_size : (Dx, Dy) or (Dx, Dy, Dz)
        Physical size of the image along each axis (segment end points are drawn uniformly inside it).
    point_number : int or (Nx, Ny) or (Nx, Ny, Nz)
        Number of pixels/voxels along each axis of the output grid.
    line_width : float or sequence
        Standard deviation of the Gaussian blur that gives the lines their width. In PIXELS by default (as before);
        with width_in_pixels=False it is a physical length, converted with the pixel size image_size / point_number.
    num_lines : int
    intensity : float
        Intensity deposited per sample point along a segment (one sample per pixel step).

    Returns
    -------
    img : ndarray of shape `point_number`.
    """
    random = _get_rng(rng, generate_default)
    dim = len(image_size)
    if dim not in (2, 3):
        raise ValueError("Only 2-D and 3-D images are supported.")
    shape = _parse_point_number(point_number, dim)
    size = np.asarray(image_size, dtype=float)
    spacings = size / np.asarray(shape)
    sigmas = np.broadcast_to(np.asarray(line_width, dtype=float), (dim,)).copy()
    if not width_in_pixels:
        sigmas = sigmas / spacings

    img = np.zeros(shape, dtype=np.float64)
    corners = list(product((0, 1), repeat=dim))
    shape_arr = np.asarray(shape)
    for _ in range(num_lines):
        p0 = random.uniform([0] * dim, size)
        p1 = random.uniform([0] * dim, size)
        steps = int(max(np.abs((p1 - p0) / spacings).max(), 1)) + 1
        t = np.linspace(0.0, 1.0, steps)[:, None]
        idx_f = (p0 + t * (p1 - p0)) / spacings                 # (steps, dim) fractional indices
        lows = np.floor(idx_f).astype(int)
        fracs = idx_f - lows
        highs = np.minimum(lows + 1, shape_arr - 1)
        for corner in corners:                                  # multilinear splatting onto the 2**dim neighbours
            idx = tuple(np.where(corner[d], highs[:, d], lows[:, d]) for d in range(dim))
            w = np.ones(steps)
            for d, c in enumerate(corner):
                w = w * (fracs[:, d] if c else 1.0 - fracs[:, d])
            np.add.at(img, idx, intensity * w)
    return gaussian_filter(img, sigma=tuple(sigmas)).astype(np.float32)


def generate_line_grid_2d(
        image_size: tuple[int, int],
        pitch: float,
        line_width: float,
        intensity: float,
        generate_default: bool = False,
        rng=None,
        antialias: bool = False,
) -> np.ndarray:
    """
    Generate a 2D regular line grid (parallel lines) with random orientation and position.

    Parameters
    ----------
    image_size : (height, width) in pixels
    pitch : float
        Distance between adjacent lines in pixels.
    line_width : float
        Width of each line in pixels.
    intensity : float
        Intensity of the lines.
    antialias : bool
        False (default, as before): binary mask. True: soft edges (pixel coverage approximated from the distance to the
        line centre), which avoids the aliasing of hard edges at oblique angles.

    Returns
    -------
    np.ndarray (float32) of shape image_size.
    """
    random = _get_rng(rng, generate_default)
    height, width = image_size
    theta = random.uniform(0, 2 * np.pi)
    offset_x = random.uniform(0, pitch)
    offset_y = random.uniform(0, pitch)
    y_coords, x_coords = np.indices((height, width))
    projection = (x_coords - offset_x) * np.cos(theta) + (y_coords - offset_y) * np.sin(theta)
    distance = projection % pitch
    distance = np.minimum(distance, pitch - distance)
    if antialias:
        grid = intensity * np.clip(line_width / 2 - distance + 0.5, 0.0, 1.0)
    else:
        grid = np.where(distance < line_width / 2, intensity, 0.0)
    return grid.astype(np.float32)


def make_circle_grid(im_size=128, spacing=16, radius=5, value=1.0):
    """
    Generate a 2D square grid of circles with specified spacing and radius.

    Parameters
    ----------
    im_size : int
        Size of the square image in pixels.
    spacing : int
        Distance between circle centres in pixels (first centre at spacing // 2).
    radius : float
        Radius of each circle in pixels.
    value : float
        Intensity within the circles.

    Returns
    -------
    np.ndarray (float32) of shape (im_size, im_size).
    """
    centres = np.arange(spacing // 2, im_size, spacing)
    idx = np.arange(im_size)
    nearest = centres[np.clip(np.rint((idx - spacing // 2) / spacing).astype(int), 0, len(centres) - 1)]
    dy = idx - nearest                                          # distance to the nearest centre row
    mask = dy[:, None] ** 2 + dy[None, :] ** 2 <= radius ** 2    # grid is symmetric in x and y
    return np.where(mask, value, 0.0).astype(np.float32)


# --------------------------------------------------------------------------------------------------------------------
# test objects for imaging simulations
# --------------------------------------------------------------------------------------------------------------------
def generate_filaments(shape: Sequence[int],
                       length_density: float,
                       step: float = 0.7,
                       persistence: float = 0.05,
                       length_range: Tuple[int, int] = (250, 700),
                       amplitude_sigma: float = 0.6,
                       blur_sigma: float | Sequence[float] = 1.0,
                       rng=None) -> np.ndarray:
    """
    Random-walk filaments (curved fibres) in 2D or 3D, each with its own log-normal brightness.

    A filament starts at a random position with a random direction and makes `n` steps of length `step` (pixels); the
    direction is perturbed at every step by Gaussian noise of standard deviation `persistence` (radians), so a small
    value gives long, gently curved fibres. Positions wrap around the array (periodic). The deposited intensity is blurred
    with a Gaussian of `blur_sigma` pixels (wrapped).

    Parameters
    ----------
    shape : (ny, nx) or (ny, nx, nz)
    length_density : float
        Total filament length per pixel (2D) or voxel (3D), in pixels. The number of filaments follows from it and from
        `length_range`. Typical values: 2D dense 0.08, 2D sparse 0.002; 3D dense 0.02, 3D sparse 0.0005.
    step, persistence, length_range, amplitude_sigma, blur_sigma : see above (length_range in number of steps).
    """
    random = _get_rng(rng)
    shape = tuple(int(s) for s in shape)
    dim = len(shape)
    if dim not in (2, 3):
        raise ValueError("Only 2-D and 3-D shapes are supported.")
    out = np.zeros(shape)
    mean_length = 0.5 * (length_range[0] + length_range[1]) * step
    n_fil = int(round(length_density * np.prod(shape) / mean_length))
    shape_arr = np.asarray(shape)
    for _ in range(n_fil):
        n_steps = int(random.uniform(*length_range))
        direction = random.normal(size=dim)
        direction /= np.linalg.norm(direction)
        # direction random walk: add noise, renormalise (rotation by a small random angle)
        noise = random.normal(0.0, persistence, size=(n_steps, dim))
        pos = random.uniform(0, 1, size=dim) * shape_arr
        path = np.empty((n_steps, dim))
        for i in range(n_steps):
            direction = direction + noise[i]
            direction /= np.linalg.norm(direction)
            pos = pos + step * direction
            path[i] = pos
        idx = tuple(np.mod(path[:, d].astype(int), shape[d]) for d in range(dim))
        np.add.at(out, idx, random.lognormal(0.0, amplitude_sigma))
    sigma = tuple(np.broadcast_to(np.asarray(blur_sigma, dtype=float), (dim,)))
    return gaussian_filter(out, sigma=sigma, mode='wrap')


def generate_points(shape: Sequence[int],
                    density: float,
                    sigma: float | Sequence[float] = 0.9,
                    amplitude: float = 25.0,
                    amplitude_sigma: float = 0.8,
                    rng=None) -> np.ndarray:
    """Gaussian point sources (log-normal brightness), `density` points per pixel/voxel, blur `sigma` in pixels (wrapped)."""
    random = _get_rng(rng)
    shape = tuple(int(s) for s in shape)
    dim = len(shape)
    out = np.zeros(shape)
    n_pts = int(round(density * np.prod(shape)))
    idx = tuple(np.floor(random.uniform(0, 1, size=n_pts) * shape[d]).astype(int) for d in range(dim))
    np.add.at(out, idx, amplitude * random.lognormal(0.0, amplitude_sigma, size=n_pts))
    return gaussian_filter(out, sigma=tuple(np.broadcast_to(np.asarray(sigma, dtype=float), (dim,))), mode='wrap')


def generate_smooth_field(shape: Sequence[int],
                          corner: float = 0.004,
                          exponent: float = 0.75,
                          contrast: float = 1.0,
                          blur_sigma: float = 0.7,
                          axis_scale: Sequence[float] | None = None,
                          rng=None) -> np.ndarray:
    """
    Log-normal random field with a power-law spectrum: exp(contrast * g / std(g)), with g = IFFT[ FFT(white noise) * (1 + (q / corner)^2)^(-exponent) ]
    followed by a Gaussian blur. The amplitude spectrum falls as q^(-2 exponent) beyond `corner`.

    Parameters
    ----------
    shape : (ny, nx) or (ny, nx, nz)
    corner : float
        Corner frequency in cycles/pixel (smaller = larger structures).
    exponent : float
        Spectral exponent (0.75: smooth, cloud-like texture; larger = smoother).
    contrast : float
        Standard deviation of the exponent (larger = brighter peaks over a dim background).
    axis_scale : sequence, optional
        Multiplies the frequency of each axis before computing |q| (e.g. (1, 1, 1.5) makes structures shorter along z).
    """
    random = _get_rng(rng)
    shape = tuple(int(s) for s in shape)
    dim = len(shape)
    scale = np.ones(dim) if axis_scale is None else np.asarray(axis_scale, dtype=float)
    freqs = np.meshgrid(*[np.fft.fftfreq(n) * scale[d] for d, n in enumerate(shape)], indexing='ij')
    q2 = sum(f ** 2 for f in freqs)
    field = np.real(np.fft.ifftn(np.fft.fftn(random.normal(size=shape)) * (1 + q2 / corner ** 2) ** (-exponent)))
    out = np.exp(contrast * field / field.std())
    return gaussian_filter(out, sigma=blur_sigma, mode='wrap') if blur_sigma else out


def generate_dense_object(shape: Sequence[int], rng=None, normalize: bool = True) -> np.ndarray:
    """Dense object: many curved filaments + weak low-frequency log-free background + a small floor. Broad spectrum.
    Defaults follow the objects used in the phase-estimation test bench (2D: 0.08 length per pixel; 3D: 0.02 per voxel)."""
    random = _get_rng(rng)
    shape = tuple(int(s) for s in shape)
    dim = len(shape)
    density = 0.08 if dim == 2 else 0.02
    obj = generate_filaments(shape, density, rng=random)
    background = gaussian_filter(random.normal(size=shape), 6.0, mode='wrap')
    obj = np.clip(obj + 0.15 * obj.mean() * background / background.std(), 0, None)
    obj = obj + 0.05 * obj.mean()
    return _normalise_mean(obj) if normalize else obj


def generate_sparse_object(shape: Sequence[int], rng=None, normalize: bool = True) -> np.ndarray:
    """Sparse object: a few filaments + bright point sources on a very low floor. Flat, noise-like spectrum: blind
    (object-based) estimators lose their dominant-term assumption here."""
    random = _get_rng(rng)
    shape = tuple(int(s) for s in shape)
    dim = len(shape)
    obj = generate_filaments(shape, 0.002 if dim == 2 else 0.0005, length_range=(100, 300), rng=random)
    obj = obj + generate_points(shape, 1.2e-4 if dim == 2 else 1.5e-5, rng=random)
    obj = obj + 0.01 * obj.mean()
    return _normalise_mean(obj) if normalize else obj


def generate_smooth_object(shape: Sequence[int], rng=None, normalize: bool = True, axis_scale: Sequence[float] | None = None) -> np.ndarray:
    """Smooth object: log-normal power-law field (steeply falling spectrum, no sharp features)."""
    shape = tuple(int(s) for s in shape)
    obj = generate_smooth_field(shape, corner=0.004 if len(shape) == 2 else 0.01, exponent=0.75 if len(shape) == 2 else 0.9,
                                axis_scale=axis_scale, rng=rng)
    return _normalise_mean(obj) if normalize else obj


def generate_object(kind: str, shape: Sequence[int], rng=None, **kwargs) -> np.ndarray:
    """kind in {'dense', 'sparse', 'smooth'}; shape (ny, nx) or (ny, nx, nz); mean normalised to 1 (normalize=False to disable)."""
    generators = {'dense': generate_dense_object, 'sparse': generate_sparse_object, 'smooth': generate_smooth_object}
    if kind not in generators:
        raise ValueError(f"Unknown kind '{kind}', choose from {sorted(generators)}")
    return generators[kind](shape, rng=rng, **kwargs)