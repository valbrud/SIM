"""
utils.py

This module contains commonly used operations on arrays, required in the context of our work.

Functions:
    off_grid_ft - Compute the discrete Fourier transform at arbitrary (off-grid) query points.
    find_decreasing_surface_levels3d - Find surface levels of a monotonically decaying 3D function.
    find_decreasing_surface_levels2d - Find surface levels of a monotonically decaying 2D function.
    average_mask - Average an array within regions defined by an integer mask.
    average_rings2d - Radially average a 2D array using polar-coordinate binning.
    average_rings3d - Radially average a 3D array slice-by-slice.
    expand_ring_averages2d - Expand a radially averaged 1D profile back to a 2D array.
    expand_ring_averages3d - Expand radially averaged 2D profiles back to a 3D array.
    estimate_localized_peaks - Find localized peaks in a 3D array via Gaussian fitting.
    gaussian_maxima_fitting - Fit Gaussians to maxima in a 3D array.
    downsample_circular_function - Downsample a circularly symmetric function by block-averaging.
    reverse_interpolation_nearest - Scatter-interpolate known point values onto a regular grid.
    expand_kernel - Zero-pad a kernel to match a target array shape.
    imshow3D - Interactive matplotlib viewer for 3D arrays with a slice slider.
    wrap_axes3d - Retrofit existing subplots with a shared 3D-slice slider.
    save_axes3d - Save wrapped 3D subplots as an MP4 animation.
    upsample - Upsample an image by zero-padding its Fourier transform.
    low_pass_adaptive_watershed_filter - Filter noise tail of a monotonically decaying 1D signal.
    comparative_watershed_filter - Zero the tail of a signal where it drops below a reference.
    radial_ratio - Compute for each pixel the ratio of its distance to the origin over the surface distance.
"""

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import scipy    
import hpc_utils
from matplotlib.widgets import Slider
from scipy.interpolate import RBFInterpolator, NearestNDInterpolator


def select_up_to_inversion(keys) -> tuple:
    """
    Return a deterministically ordered canonical representative for each
    inversion-symmetric harmonic pair, skipping the zero order.
    """
    canonical_keys = set()
    for key in keys:
        if not isinstance(key, tuple) or len(key) != 2:
            continue
        if np.isclose(np.sum(np.abs(np.array(key[1]))), 0):
            continue
        key_inverse = (key[0], tuple(-np.array(key[1])))
        canonical_key = key if key > key_inverse else key_inverse
        canonical_keys.add(canonical_key)
    return tuple(sorted(canonical_keys, key=lambda item: (item[0], sum(abs(v) for v in item[1]), item[1])))

def build_circular_mask(q_grid: np.ndarray, q_center: np.ndarray, q_radius: float):
    """
    Builds a circular mask in the frequency domain.

    Args:
        q_grid (np.ndarray): Grid of frequency coordinates.
        q_center (np.ndarray): Center of the circular mask.
        q_radius (float): Radius of the circular mask.
    Returns:
        np.ndarray: Circular mask.
    """
    Qx, Qy= q_grid[..., 0], q_grid[..., 1]
    qx_center, qy_center = q_center

    distance_from_center = np.sqrt((Qx - qx_center) ** 2 + (Qy - qy_center) ** 2)
    circular_mask = distance_from_center <= q_radius
    return circular_mask

def build_edwald_sphere_mask(q_grid:np.ndarray, q_center: np.ndarray, q_radius: float, angle_cutoff: float):
    """
    Builds a spherical mask in the frequency domain representing the Ewald sphere.
    """
    Qx, Qy, Qz = q_grid[..., 0], q_grid[..., 1], q_grid[..., 2]
    qx_center, qy_center, qz_center = q_center

    if np.isclose(q_center[2], 0, atol=1e-3):
        pass

    distance_from_center = np.sqrt((Qx - qx_center)**2 + (Qy - qy_center)**2 + (Qz - qz_center)**2)
    angle = np.arccos((Qz - qz_center) / (distance_from_center + 1e-12))

    sphere_mask = distance_from_center <= q_radius
    interior_mask = scipy.ndimage.binary_erosion(sphere_mask, iterations=1)
    sphere_mask = sphere_mask & ~interior_mask
    sphere_mask = sphere_mask & (angle <= angle_cutoff)
    # plt.imshow(sphere_mask[48, :, :], cmap='gray')
    # plt.show()  
    # _, _, slider = imshow3D( np.float32(sphere_mask), cmap='gray', mode='real', axis='z', vmin=0, vmax=1)
    # plt.title('Ewald Sphere Mask')
    # plt.show()
    return sphere_mask

def build_edwald_demicylinder_mask(q_grid:np.ndarray, q_center: np.ndarray, q_radius: float, angle_cutoff: float):
    """
    Builds a cylindrical mask in the frequency domain representing the Ewald cylinder.
    """
    Qx, Qy, Qz = q_grid[..., 0], q_grid[..., 1], q_grid[..., 2]
    qx_center, qy_center, qz_center = q_center

    distance_from_center = np.sqrt((Qx - qx_center)**2 + (Qy - qy_center)**2 + (Qz - qz_center)**2)
    # angle = np.arccos((Qz - qz_center) / (distance_from_center + 1e-12))
    q_bottom = 0
    q_top = q_center[2] + q_center[2] * np.cos(angle_cutoff)
    sphere_mask = distance_from_center <= q_radius
    # _, _, slider = imshow3D( np.float32(sphere_mask), cmap='gray', mode='real', axis='z', vmin=0, vmax=1)
    # plt.title('Ewald Sphere Mask')
    # plt.show()
    sphere_mask = sphere_mask & (Qz >= q_top) & (Qz >= q_bottom)
    # _, _, slider = imshow3D( np.float32(sphere_mask), cmap='gray', mode='real', axis='z', vmin=0, vmax=1)
    # plt.title('Ewald Sphere Mask angle filtered')
    # plt.show()

    qr_cylinder = q_radius * np.sin(angle_cutoff)

    cylinder_mask = (distance_from_center <= qr_cylinder) & (Qz >= q_bottom) & (Qz <= q_top)

    demicylinder_mask = cylinder_mask | sphere_mask
    # _, _, slider = imshow3D( np.float32(demicylinder_mask), cmap='gray', mode='real', axis='z', vmin=0, vmax=1)
    # plt.title('Ewald Cylinder Mask')
    # plt.show()
    return demicylinder_mask
    
def off_grid_ft(array: np.ndarray, grid: np.ndarray, q_values: np.ndarray) -> np.ndarray:
    """
    Compute the discrete Fourier transform at arbitrary (off-grid) frequency points
    via direct summation of the DFT kernel.

    Args:
        array (np.ndarray): Input array to transform.
        grid (np.ndarray): Spatial coordinate grid matching the shape of array.
        q_values (np.ndarray): Query frequency coordinates.

    Returns:
        np.ndarray: Fourier transform values evaluated at q_values.
    """
    x_grid_flat = grid.reshape(-1, len(array.shape))
    q_grid_flat = q_values.reshape(-1, len(array.shape))
    phase_matrix = q_grid_flat @ x_grid_flat.T
    fourier_exponents = np.exp(-1j * 2 * np.pi * phase_matrix)
    array_ft_values = fourier_exponents @ array.flatten()
    return array_ft_values.reshape(q_values.shape[:-1])


def find_decreasing_surface_levels3d(array: np.ndarray[tuple[int, int, int], np.float64], axes=None, direction=None) -> np.ndarray[tuple[int, int, int], np.int32]:
    """
    Assuming function is monotonically decaying around some point, finds surface levels of this function.
    No interpolation is used.

    Args:
        array (np.ndarray): 3D array to analyze.
        axes (tuple, optional): Axes for the array. Defaults to None.
        direction (int, optional): Direction to analyze. Defaults to None.

    Returns:
        np.ndarray: Mask indicating the surface levels.
    """
    if axes is None:
        ax1, ax2, ax3 = (np.arange(array.shape[0] + 1) - array.shape[0] / 2, np.arange(array.shape[1] + 1) - array.shape[1] / 2,
                         np.arange(array.shape[2] + 1) - array.shape[1] / 2)
    else:
        ax1, ax2, ax3 = axes[0], axes[1], axes[2]
    cx, cy, cz = np.array(array.shape) // 2
    ax1, ax2, ax3 = ax1[ax1 >= -1e-10], ax2[ax2 >= -1e-10], ax3[ax3 >= -1e-10]
    ax_positive = (ax1, ax2, ax3)
    if direction is None:
        max_values = (ax1[-1], ax2[-2], ax3[-3])
        ax, d = ax_positive[np.argmin(max_values)], np.argmin(max_values)
    else:
        ax, d = ax_positive[direction], direction

    mask = np.full(array.shape, -1)
    epsilon = (ax[1] - ax[0]) * 10 ** -10  # to avoid floating point errors
    for i in range(len(ax)):
        if d == 0:
            surface_value = array[cx + i, cy, cz]
        elif d == 1:
            surface_value = array[cx, cy + i, cz]
        elif d == 2:
            surface_value = array[cx, cy, cz + i]
        else:
            raise AttributeError(f"d = {direction} is an incorrect direction for a 3d array")
        mask[(mask == -1) * (array >= surface_value + epsilon)] = i
    return mask


def find_decreasing_surface_levels2d(array: np.ndarray[tuple[int, int], np.float64], axes=None, direction=None) -> np.ndarray[tuple[int, int], np.int32]:
    """
    Assuming function is monotonically decaying around some point, finds surface levels of this function.
    No interpolation is used.

    Args:
        array (np.ndarray): 2D array to analyze.
        axes (tuple, optional): Axes for the array. Defaults to None.
        direction (int, optional): Direction to analyze. Defaults to None.

    Returns:
        np.ndarray: Mask indicating the surface levels.
    """
    if axes is None:
        ax1, ax2 = np.arange(array.shape[0] + 1) - array.shape[0] / 2, np.arange(array.shape[1] + 1) - array.shape[1] / 2
    else:
        ax1, ax2 = axes[0], axes[1]
    cx, cy = np.array(array.shape) // 2
    y, x = np.meshgrid(ax2, ax1)
    ax1, ax2 = ax1[ax1 >= -1e-10], ax2[ax2 >= -1e-10]
    ax_positive = (ax1, ax2)
    if direction is None:
        ax, d = (ax1, 0) if ax1[-1] < ax2[-1] else (ax2, 1)
    else:
        ax, d = ax_positive[direction], direction
    mask = np.full(array.shape, -1)
    epsilon = (ax[1] - ax[0]) * 10 ** -10  # to avoid floating point errors
    for i in range(len(ax)):
        surface_value = array[cx + i, cy] if not d else array[cx, cy + i]
        mask[(mask == -1) * (array >= surface_value + epsilon)] = i
    return mask


def find_decreasing_radial_surface_levels(array, axes=None):
    """Not implemented yet"""
    if axes is None:
        ax1, ax2, ax3 = (np.arange(array.shape[0] + 1) - array.shape[0] / 2, np.arange(array.shape[1] + 1) - array.shape[1] / 2,
                         np.arange(array.shape[2] + 1) - array.shape[1] / 2)
    else:
        ax1, ax2, ax3 = axes[0], axes[1], axes[2]
    return


def average_mask(array: np.ndarray[np.float64], mask: np.ndarray[np.int32], shape='same') -> np.ndarray[np.float64]:
    """
    Averages an array along the surface levels of the mask.

    Args:
        array (np.ndarray): Array to average.
        mask (np.ndarray[np.int32]): Mask indicating regions to average.
        shape (str, optional): Shape of the output array. Defaults to 'same'.

    Returns:
        np.ndarray: Averaged array.
    """
    if shape == 'reduced':
        averaged = np.zeros((np.amax(mask + 1)))
    else:
        averaged = np.zeros(array.shape)
    for i in range(np.amax(mask) + 1):
        elements = array[mask == i]
        average = np.sum(elements) / elements.size
        if shape == 'same':
            averaged[mask == i] = average
        elif shape == 'reduced':
            averaged[i] = average
        else:
            raise AttributeError("Unknown output shape")
    return averaged


# def average_rings2d(array, axes=None):
#     if axes is None:
#         ax1, ax2 = np.arange(array.shape[0]) - array.shape[0]/2, np.arange(array.shape[1]) - array.shape[1] / 2
#     else:
#         ax1, ax2 = axes[0], axes[1]
#
#     y, x = np.meshgrid(ax2, ax1)
#     ax1, ax2 = ax1[ax1 >= -1e-10], ax2[ax2 >= -1e-10]
#     ax = ax1 if ax1[-1] < ax2[-1] else ax2
#     averaged = np.zeros(ax.size)
#     r = (x**2 + y**2)**0.5
#     r_old = -1
#     for i in range(len(ax)):
#         if i == 25:
#             pass
#         ring = array[(r <= ax[i] + 10**(-10)) * (r > r_old)]
#         averaged[i] = np.sum(ring)/ring.size
#         r_old = ax[i] + 10**(-10)
#     return averaged
#     # scipy.interpolate.RegularGridInterpolator((ax1, ax2), array, method='linear',
#     #                                           bounds_error=False,
#     #                                           fill_value=0.)
#     # r = ax1[ax1 >= -1e-10] if ax1[-1] < ax2[-1] else ax2[ax2 >= -1e-10]
#     # theta = np.arange(0, 2 * np.pi, 2 * np.pi / r.size)


def average_rings2d(array: np.ndarray, axes: tuple[np.ndarray] = None, degree_of_symmetry=1, theta0 = 0.,  num_angles=360, number_of_samples: int = None,):
    """
    Averages the 2D array radially using bilinear interpolation in polar coordinates.

    Parameters:
        array: 2D numpy array to average radially.
        axes: Tuple of arrays representing the grid axes (ax1, ax2).
        num_samples: Number of radial samples (r) to take.
        num_angles: Number of angular samples (theta).
        degree_of_symmetry: Avarage within an angular sector 2pi/degree_of_symmetry instead of a whole ring
        theta0: initial angle for the averaging

    Returns:
        radii: Radial distances at which the interpolation is performed.
        averaged: Radially averaged values.
    """
    if axes is None:
        ax1, ax2 = np.arange(array.shape[0]) - array.shape[0] / 2, np.arange(array.shape[1]) - array.shape[1] / 2
    else:
        ax1, ax2 = axes[0], axes[1]

    ax1, ax2 = ax1[ax1 >= -1e-10], ax2[ax2 >= -1e-10]
    ax = ax1 if ax1[-1] < ax2[-1] else ax2
    if number_of_samples:
        ax = np.linspace(ax[0], ax[-1], number_of_samples)
    # Create the interpolation function for the array

    averaged = np.zeros(ax.size, dtype = array.dtype)
    r_step = ax[1] - ax[0]
    X, Y = np.meshgrid(axes[1], axes[0])
    R = (X ** 2 + Y ** 2) ** 0.5
    THETA = np.mod(np.angle(X + 1j * Y) - theta0 + 32 * np.finfo(float).eps, 2 * np.pi)
    sector = (THETA < 2 * np.pi / degree_of_symmetry) | (R < 1e-10)
    for i, r in enumerate(ax-1e-9):
        samples = array[(R >= r) & (R < r + r_step) & sector]
        # plt.imshow((R >= r) * (R < r + r_step) * (THETA >= theta0) * (THETA < theta_max))
        # plt.show()
        averaged[i] = np.mean(samples)
    
    # Visualize the array and highlight the angular sector
    # fig, ax = plt.subplots()
    # ax.imshow(np.log1p(np.abs(array)), origin='lower', extent=[ax2[0], ax2[-1], ax1[0], ax1[-1]])

    # # Create a mask for the angular sector
    # y_grid, x_grid = np.meshgrid(axes[1], axes[0])
    # theta_grid = np.arctan2(y_grid, x_grid)
    # theta_min = theta0
    # theta_max = theta0 + 2 * np.pi / degree_of_symmetry

    # # Handle angle wrapping
    # theta_grid_wrapped = np.mod(theta_grid - theta_min, 2 * np.pi)
    # sector_mask = theta_grid_wrapped <= (theta_max - theta_min)

    # # Overlay the sector in red
    # sector_overlay = np.zeros((*array.shape, 4))
    # sector_overlay[sector_mask] = [1, 0, 0, 0.3]  # Red with transparency
    # ax.imshow(sector_overlay, origin='lower', extent=[ax2[0], ax2[-1], ax1[0], ax1[-1]])
    # plt.colorbar(ax.images[0], ax=ax)
    # plt.title('Array with Angular Sector Highlighted')
    # plt.show()

    return averaged


def average_rings3d(array: np.ndarray[tuple[int, int, int], ...], axes: tuple[np.ndarray, np.ndarray, np.ndarray] = None) -> np.ndarray[tuple[int, int], ...]:
    """
    Averages the 3D array radially by averaging each 2D slice.

    Args:
        array (np.ndarray): 3D array to average.
        axes (tuple, optional): Axes for the array. Defaults to None.

    Returns:
        np.ndarray: Radially averaged values.
    """
    if axes is None:
        axes = (np.arange(array.shape[0]) - array.shape[0] / 2, np.arange(array.shape[1]) - array.shape[1] / 2,
                np.arange(array.shape[2]) - array.shape[2] / 2)
    ring_averages = []
    for iz in range(array.shape[2]):
        ring_averages.append(average_rings2d(array[:, :, iz], (axes[0], axes[1])))
    ring_averages = np.array(ring_averages).T
    return ring_averages


def expand_ring_averages2d(averaged: np.ndarray[int, ...], axes: tuple[np.ndarray, np.ndarray] = None) -> np.ndarray[tuple[int, int], ...]:
    """
    Expands the radially averaged 2D array back to its original shape.

    Args:
        averaged (np.ndarray): Radially averaged values.
        axes (tuple, optional): Axes for the array. Defaults to None.

    Returns:
        np.ndarray: Expanded array.
    """
    if axes is None:
        ax1, ax2 = np.arange(averaged.shape[0]) - averaged.shape[0] / 2, np.arange(averaged.shape[1]) - averaged.shape[1] / 2
    else:
        ax1, ax2 = axes[0], axes[1]

    x, y = np.meshgrid(ax1, ax2, indexing='ij')
    r = (x ** 2 + y ** 2) ** 0.5
    phi = np.angle(x + 1j * y)
    ax1, ax2 = ax1[ax1 >= -1e-10], ax2[ax2 >= -1e-10]
    ax = ax1 if ax1[-1] < ax2[-1] else ax2
    shape = r.shape
    expanded = np.zeros(shape)
    r_old = -1
    for i in range(len(ax)):
        expanded[(r <= ax[i] + 10 ** -10) * (r > r_old)] = averaged[i]
        r_old = ax[i] + 10 ** -10
    return expanded

def expand_ring_averages3d(averaged: np.ndarray[tuple[int, int], ...], axes: tuple[np.ndarray, np.ndarray, np.ndarray] = None) -> np.ndarray[tuple[int, int, int], ...]:
    """
    Expands the radially averaged 3D array back to its original shape.

    Args:
        averaged (np.ndarray): Radially averaged values.
        axes (tuple, optional): Axes for the array. Defaults to None.

    Returns:
        np.ndarray: Expanded array.
    """
    if axes is None:
        axes = (np.arange(averaged.shape[0]) - averaged.shape[0] / 2, np.arange(averaged.shape[1]) - averaged.shape[1] / 2, np.arange(averaged.shape[2]) - averaged.shape[2] / 2)
    expanded = np.zeros((axes[0].size, axes[1].size, axes[2].size))
    for iz in range(axes[2].size):
        expanded[:, :, iz] = expand_ring_averages2d(averaged[:, iz], axes=(axes[0], axes[1]))
    return expanded

def estimate_localized_peaks(array, axes):
    """
    Estimates localized peaks in a 3D array.
    This particular implementation is very bad but quite universal.

    Args:
        array (np.ndarray): 3D array to analyze.
        axes (tuple): Axes for the array.

    Returns:
        tuple: Localized peaks and their amplitudes.
    """
    if len(array.shape) != 3:
        raise ValueError("Estimation is only available for 3d arrays now")
    array_abs = np.abs(array)
    max_value = np.amax(array_abs)
    array = np.where(array_abs > max_value * 10 ** -4, array, 0)
    array_abs = np.where(array_abs > max_value * 10 ** -2, array_abs, 0)
    maxima_indices = np.array(np.where((array_abs[1:-1, 1:-1, 1:-1] > array_abs[0:-2, 1:-1, 1:-1]) * (array_abs[1:-1, 1:-1, 1:-1] > array_abs[2:, 1:-1, 1:-1]) *
                                       (array_abs[1:-1, 1:-1, 1:-1] > array_abs[1:-1, 0:-2, 1:-1]) * (array_abs[1:-1, 1:-1, 1:-1] > array_abs[1:-1, 2:, 1:-1]) *
                                       (array_abs[1:-1, 1:-1, 1:-1] > array_abs[1:-1, 1:-1, 0:-2]) * (array_abs[1:-1, 1:-1, 1:-1] > array_abs[1:-1, 1:-1, 2:]))) + 1
    maxima_indices = list(zip(maxima_indices[0], maxima_indices[1], maxima_indices[2]))
    fourier_peaks, std = gaussian_maxima_fitting(array_abs, axes, maxima_indices)
    amplitudes = np.zeros(len(maxima_indices), dtype=np.complex128)
    distances2 = np.zeros((len(fourier_peaks), axes[0].size, axes[1].size, axes[2].size))
    for i in range(len(fourier_peaks)):
        xdist2 = (axes[0] - fourier_peaks[i][0]) ** 2
        ydist2 = (axes[1] - fourier_peaks[i][1]) ** 2
        zdist2 = (axes[2] - fourier_peaks[i][2]) ** 2
        Xdist2, Ydist2, Zdist2 = np.meshgrid(ydist2, xdist2, zdist2)
        Rdist2 = Xdist2 + Ydist2 + Zdist2
        a = np.argmin(Rdist2)
        distances2[i] = Rdist2
    minimal_distance_array = np.min(distances2, axis=0)
    nearest_neighbor_array = np.zeros((len(axes[0]), len(axes[1]), len(axes[2])))
    for i in range(1, len(fourier_peaks)):
        nearest_neighbor_array = np.where(distances2[i] == minimal_distance_array, i, nearest_neighbor_array)
    for i in range(0, len(fourier_peaks)):
        amplitudes[i] = np.sum(array[nearest_neighbor_array == i])
    normalization = np.amax(np.abs(amplitudes))
    amplitudes /= normalization
    return fourier_peaks, amplitudes


def gaussian_maxima_fitting(array, axes, maxima_indices, size=5):
    """
    Fits Gaussian functions to the maxima in a 3D array.

    Args:
        array (np.ndarray): 3D array to analyze.
        axes (tuple): Axes for the array.
        maxima_indices (list): Indices of the maxima.
        size (int, optional): Size of the fitting window. Defaults to 5.

    Returns:
        tuple: Fitted maxima and their standard deviations.
    """
    maxima_fitted = []
    std = []
    for index in maxima_indices:
        fitted_values = array[index[0] - size // 2:index[0] + size // 2 + 1,
                        index[1] - size // 2:index[1] + size // 2 + 1,
                        index[2] - size // 2:index[2] + size // 2 + 1]

        x, y, z = (axes[0][index[0] - size // 2:index[0] + size // 2 + 1],
                   axes[1][index[1] - size // 2:index[1] + size // 2 + 1],
                   axes[2][index[2] - size // 2:index[2] + size // 2 + 1])
        X, Y, Z = np.meshgrid(x, y, z)
        n = np.sum(fitted_values)
        x0 = np.sum(X * fitted_values) / n
        y0 = np.sum(Y * fitted_values) / n
        z0 = np.sum(Z * fitted_values) / n
        sigma = (1 / (2 * n) * np.sum(fitted_values * ((X - x0) ** 2 + (Y - y0) ** 2)) + (Z - z0) ** 2) ** 0.5
        maxima_fitted.append((x0, y0, z0))
        std.append(sigma)

    return np.array(maxima_fitted), np.array(std)


def downsample_circular_function(dense_function, small_size):
    """
    Downsample a circularly symmetric function from a large grid to a smaller grid using a vectorized approach.

    Parameters:
        dense_function: 2D NumPy array representing the function values on the large grid (e.g., 51 x 51).
        small_size: Tuple (m, n) representing the size of the small grid (e.g., (5, 5)).

    Returns:
        small_grid: 2D NumPy array representing the downsampled function on the smaller grid.
    """
    # Get the size of the large grid
    large_size = dense_function.shape

    # Compute scaling factors
    scale_x = large_size[0] // small_size[0]
    scale_y = large_size[1] // small_size[1]

    # Reshape the large grid into blocks of size (scale_x, scale_y)
    reshaped = dense_function.reshape(small_size[0], scale_x, small_size[1], scale_y)

    # Compute the mean of each block to downsample
    sparse_function = reshaped.mean(axis=(1, 3))
    # plt.figure(1)
    # plt.imshow(dense_function)
    # plt.figure(2)
    # plt.imshow(sparse_function)
    # plt.show()
    return sparse_function


def reverse_interpolation_nearest(x_axis, y_axis, points, values):
    """
    AI-generated function. 

    Interpolate values from known points to a grid, affecting only the nearest grid cells.

    Parameters:
        x_axis: 1D array representing the x-coordinates of the grid.
        y_axis: 1D array representing the y-coordinates of the grid.
        points: Array of known points' coordinates, shape (N, 2).
        values: Array of known values at the points, shape (N,).

    Returns:
        interpolated_grid: 2D array of interpolated values on the grid.
    """
    # Create an empty grid
    grid_shape = (len(x_axis), len(y_axis))
    interpolated_grid = np.zeros(grid_shape)

    # Loop through each point and its corresponding value
    for (px, py), value in zip(points, values):
        # Find the indices of the nearest grid points around the given point
        i = np.searchsorted(x_axis, px) - 1
        j = np.searchsorted(y_axis, py) - 1

        # Ensure indices are within valid bounds
        if i < 0 or j < 0 or i >= len(x_axis) - 1 or j >= len(y_axis) - 1:
            continue

        # Coordinates of the four surrounding grid points
        x1, x2 = x_axis[i], x_axis[i + 1]
        y1, y2 = y_axis[j], y_axis[j + 1]

        # Bilinear weights based on the distance to the surrounding points
        wx1 = (x2 - px) / (x2 - x1)
        wx2 = (px - x1) / (x2 - x1)
        wy1 = (y2 - py) / (y2 - y1)
        wy2 = (py - y1) / (y2 - y1)

        # Distribute the value to the four surrounding grid points
        interpolated_grid[i, j] += value * wx1 * wy1  # Top-left
        interpolated_grid[i + 1, j] += value * wx2 * wy1  # Top-right
        interpolated_grid[i, j + 1] += value * wx1 * wy2  # Bottom-left
        interpolated_grid[i + 1, j + 1] += value * wx2 * wy2  # Bottom-right

    return interpolated_grid

def expand_kernel(kernel: np.ndarray, target_shape: tuple[int]) -> np.ndarray:
    """
    Expand a kernel to match the target shape, centering it in the new shape.
    
    Args:
        kernel (np.ndarray): The kernel to expand.
        target_shape (tuple[int]): The desired shape of the kernel.
    Returns:
        np.ndarray: The expanded kernel.
    """
    if type(target_shape) is int:
        target_shape = (target_shape,) * len(kernel.shape)
    shape = np.array(kernel.shape, dtype=np.int32)

    # if ((shape % 2) == 0).any():
    #     raise ValueError("Size of the kernel must be odd!")

    if (shape > target_shape).any():
        raise ValueError("Size of the kernel is bigger than of the PSF!")

    if (shape < target_shape).any():
        kernel_expanded = np.zeros(target_shape, dtype=kernel.dtype)

        # Build slice objects for each dimension, to center `kernel_new` in `kernel_expanded`.
        slices = []
        for dim in range(len(shape)):
            center = target_shape[dim] // 2
            half_span = shape[dim] // 2
            start = center - half_span
            stop = start + shape[dim]
            slices.append(slice(start, stop))

        kernel_expanded[tuple(slices)] = kernel
        kernel = kernel_expanded
    return kernel

def imshow3D(array: np.ndarray, *imshow_args,
            mode=None, scaling=1, axis='z', **imshow_kwargs):
    """
    Display a 3-D array as an interactive 2-D image with a slider that scans
    through one axis.

    Parameters
    ----------
    array : np.ndarray
        3-D array to display.
    *imshow_args :
        Positional arguments forwarded to ``ax.imshow`` (e.g. ``cmap``).
    mode : {None, "real", "imag", "abs", "log1p"}, optional
        Transform applied to ``scaling * slice`` before plotting.
        - None    → no transform (the raw slice is shown as-is)
        - "real"  → np.real
        - "imag"  → np.imag
        - "abs"   → np.abs
        - "log1p" → np.log1p(np.abs(...))
    scaling : float, optional
        Multiplicative factor applied to each slice before ``mode``. Default 1.
    axis : {'z', 'x', 'y'}, optional
        Axis to scan with the slider.  Default 'z'.
        - 'z' → scans axis 2  (shows array[:, :, idx])
        - 'x' → scans axis 0  (shows array[idx, :, :])
        - 'y' → scans axis 1  (shows array[:, idx, :])
    **imshow_kwargs :
        Keyword arguments forwarded to ``ax.imshow`` (e.g. ``vmin``, ``vmax``,
        ``origin``, ``cmap``).

    Returns
    -------
    fig : matplotlib.figure.Figure
    ax  : matplotlib.axes.Axes
    slider : matplotlib.widgets.Slider
    """

    _AXIS_MAP = {'z': 2, 'x': 0, 'y': 1}
    if axis not in _AXIS_MAP:
        raise ValueError(f"axis must be one of {list(_AXIS_MAP)}, got {axis!r}")
    ax_idx = _AXIS_MAP[axis]
    n_slices = array.shape[ax_idx]

    _MODE_FN = {
        None:    lambda a: a,
        'real':  np.real,
        'imag':  np.imag,
        'abs':   np.abs,
        'log1p': lambda a: np.log1p(np.abs(a)),
    }
    if mode not in _MODE_FN:
        raise ValueError(f"mode must be one of {list(_MODE_FN)}, got {mode!r}")
    transform = _MODE_FN[mode]

    def _get_slice(idx: int) -> np.ndarray:
        idx = int(idx)
        if ax_idx == 0:
            sl = array[idx, :, :]
        elif ax_idx == 1:
            sl = array[:, idx, :]
        else:
            sl = array[:, :, idx]
        return transform(scaling * sl)

    fig, ax = plt.subplots(1, 1)
    plt.subplots_adjust(bottom=0.12)

    init_slice = _get_slice(0)
    im = ax.imshow(init_slice, *imshow_args, **imshow_kwargs)
    ax.set_title(f"{axis}-slice  0 / {n_slices - 1}")

    slider_ax = plt.axes([0.2, 0.03, 0.65, 0.03])
    slider = Slider(slider_ax, axis, 0, n_slices - 1, valinit=0, valstep=1)

    def _update(val):
        idx = int(slider.val)
        im.set_data(_get_slice(idx))
        ax.set_title(f"{axis}-slice  {idx} / {n_slices - 1}")
        fig.canvas.draw_idle()

    slider.on_changed(_update)
    return fig, ax, slider


def wrap_axes3d(axes, arrays, mode=None, scaling=1, axis='z', **imshow_kwargs):
    """
    Retrofit an existing figure's subplot grid with a shared slider that scans
    through a 3-D axis of the supplied arrays.

    The function replaces the image data in each subplot when the slider moves,
    while preserving every property already set on the axes (title, xlabel,
    ylabel, legend, colormap, norm, origin, etc.).

    Parameters
    ----------
    axes : matplotlib.axes.Axes  |  1-D or 2-D array-like of Axes
        The existing subplot axes, exactly as returned by ``plt.subplots()``.
        A single Axes object is also accepted.
    arrays : sequence of (np.ndarray or None)
        3-D arrays, one per subplot in row-major (C) order.  Pass ``None`` for
        a subplot that should not be touched.  All non-None arrays must have the
        same size along the scanned axis.
    mode : {None, "real", "imag", "abs", "log1p"}, optional
        Transform applied to ``scaling * slice`` before display.
    scaling : float, optional
        Scalar multiplied into each slice before ``mode``.  Default 1.
    axis : {'z', 'x', 'y'}, optional
        Which array dimension the slider scans.
        - 'z' → axis 2  (shows arr[:, :, idx])
        - 'x' → axis 0  (shows arr[idx, :, :])
        - 'y' → axis 1  (shows arr[:, idx, :])
    **imshow_kwargs :
        Extra keyword arguments forwarded to every ``ax.imshow`` call
        (these override per-axis defaults when provided).

    Returns
    -------
    slider : matplotlib.widgets.Slider
        Keep a reference to this object; if it is garbage-collected the slider
        stops responding.

    Examples
    --------
    >>> fig, axes = plt.subplots(2, 2)
    >>> axes[0, 0].imshow(vol[:, :, 0], cmap='gray')
    >>> axes[0, 0].set_title("Channel A")
    >>> # … set up the other subplots the same way …
    >>> slider = wrap_axes3d(axes, [vol_a, vol_b, vol_c, None],
    ...                      mode='abs', axis='z')
    >>> plt.show()
    """

    _AXIS_MAP = {'z': 2, 'x': 0, 'y': 1}
    if axis not in _AXIS_MAP:
        raise ValueError(f"axis must be one of {list(_AXIS_MAP)}, got {axis!r}")
    ax_idx = _AXIS_MAP[axis]

    _MODE_FN = {
        None:    lambda a: a,
        'real':  np.real,
        'imag':  np.imag,
        'abs':   np.abs,
        'log1p': lambda a: np.log1p(np.abs(a)),
    }
    if mode not in _MODE_FN:
        raise ValueError(f"mode must be one of {list(_MODE_FN)}, got {mode!r}")
    transform = _MODE_FN[mode]

    # ------------------------------------------------------------------ #
    # Flatten axes to a 1-D list, mirroring the flat order of `arrays`   #
    # ------------------------------------------------------------------ #
    axes_arr = np.asarray(axes)
    flat_axes = axes_arr.flatten().tolist() if axes_arr.ndim > 0 else [axes]

    arrays = list(arrays)
    if len(arrays) != len(flat_axes):
        raise ValueError(
            f"Number of arrays ({len(arrays)}) must equal number of "
            f"subplots ({len(flat_axes)})."
        )

    # Determine n_slices from the first non-None array
    n_slices = None
    for arr in arrays:
        if arr is not None:
            if arr.ndim != 3:
                raise ValueError("All non-None arrays must be 3-D.")
            n_slices = arr.shape[ax_idx]
            break
    if n_slices is None:
        raise ValueError("At least one array must be non-None.")

    # ------------------------------------------------------------------ #
    # Helper: extract a 2-D slice from a 3-D array                       #
    # ------------------------------------------------------------------ #
    def _get_slice(arr, idx):
        idx = int(idx)
        if ax_idx == 0:
            sl = arr[idx, :, :]
        elif ax_idx == 1:
            sl = arr[:, idx, :]
        else:
            sl = arr[:, :, idx]
        return transform(scaling * sl)

    # ------------------------------------------------------------------ #
    # Snapshot per-axes properties we want to preserve, then call imshow  #
    # ------------------------------------------------------------------ #
    im_objects = []   # list parallel to flat_axes / arrays

    for ax, arr in zip(flat_axes, arrays):
        if arr is None:
            im_objects.append(None)
            continue

        # Collect properties from the first existing AxesImage (if any)
        existing_kwargs = {}
        existing_images = ax.get_images()
        if existing_images:
            im0 = existing_images[0]
            existing_kwargs['cmap']          = im0.get_cmap()
            existing_kwargs['origin']        = im0.origin
            existing_kwargs['extent']        = im0.get_extent()
            existing_kwargs['interpolation'] = im0.get_interpolation()
            # Snapshot colour limits as vmin/vmax only (never pass norm + vmin/vmax
            # simultaneously – matplotlib raises ValueError in that case).
            clim = im0.get_clim()
            if clim[0] is not None:
                existing_kwargs['vmin'] = clim[0]
            if clim[1] is not None:
                existing_kwargs['vmax'] = clim[1]

        # Caller-supplied kwargs take priority
        merged = {**existing_kwargs, **imshow_kwargs}

        # Clear existing images from the axes (leave lines/patches intact)
        for img in list(ax.get_images()):
            img.remove()

        init_data = _get_slice(arr, 0)
        im = ax.imshow(init_data, **merged)
        im_objects.append(im)

    # ------------------------------------------------------------------ #
    # Add slider to the figure                                            #
    # ------------------------------------------------------------------ #
    fig = flat_axes[0].get_figure()
    fig.subplots_adjust(bottom=0.12)

    slider_ax = fig.add_axes([0.2, 0.03, 0.65, 0.03])
    slider = Slider(slider_ax, axis, 0, n_slices - 1, valinit=0, valstep=1)

    for arr, im in zip(arrays, im_objects):
        if im is not None:
            im._wrap_axes3d_data = (arr, transform, scaling, slider_ax)

    def _update(val):
        idx = int(slider.val)
        for ax, arr, im in zip(flat_axes, arrays, im_objects):
            if arr is None or im is None:
                continue
            im.set_data(_get_slice(arr, idx))
        fig.canvas.draw_idle()

    slider.on_changed(_update)
    return slider


def save_axes3d(axes, filename='animation.mp4', axis='z', fps=10, dpi=None):
    """
    Save the figure containing subplots previously prepared with wrap_axes3d.

    The figure's existing labels, scales, colorbars and subplot layout are
    preserved. The video is cropped to the figure's visible contents using a
    fixed bounding box. The slider is hidden and restored afterwards.
    All animated volumes must have the same number of slices along ``axis``.
    Uses the FFmpeg executable supplied by the imageio-ffmpeg package.

    Parameters
    ----------
    axes : matplotlib.axes.Axes or array-like of Axes
        The axes passed to wrap_axes3d; static subplots may also be included.
    filename : str or path-like
        Destination MP4 file.
    axis : {'x', 'y', 'z'}
        Axis along which to scan the volumes.
    fps : float
        Frames per second.
    dpi : float or None
        Output resolution; None uses the figure's DPI.
    """
    import imageio_ffmpeg
    import matplotlib
    from matplotlib.animation import FFMpegWriter
    from matplotlib.transforms import Bbox

    axis_map = {'x': 0, 'y': 1, 'z': 2}
    if axis not in axis_map:
        raise ValueError(f"axis must be one of {list(axis_map)}, got {axis!r}")
    if fps <= 0:
        raise ValueError("fps must be positive.")

    axes_arr = np.asarray(axes)
    flat_axes = axes_arr.flatten().tolist() if axes_arr.ndim > 0 else [axes]
    if not flat_axes:
        raise ValueError("At least one axes is required.")
    fig = flat_axes[0].get_figure()
    if any(ax.get_figure() is not fig for ax in flat_axes):
        raise ValueError("All axes must belong to the same figure.")

    images = []
    for ax in flat_axes:
        for im in ax.get_images():
            data = getattr(im, '_wrap_axes3d_data', None)
            if data is not None:
                images.append((im, *data))
    if not images:
        raise ValueError("No 3D volumes found; call wrap_axes3d on the axes first.")

    ax_idx = axis_map[axis]
    n_slices = images[0][1].shape[ax_idx]
    if n_slices == 0 or any(arr.shape[ax_idx] != n_slices for _, arr, _, _, _ in images):
        raise ValueError("All volumes must have the same nonzero number of slices.")

    original_data = [(im, im.get_array()) for im, _, _, _, _ in images]
    slider_axes = {slider_ax for _, _, _, _, slider_ax in images}
    slider_visibility = {slider_ax: slider_ax.get_visible() for slider_ax in slider_axes}
    try:
        for slider_ax in slider_axes:
            slider_ax.set_visible(False)

        fig.canvas.draw()
        output_dpi = fig.dpi if dpi is None else dpi
        bbox = fig.get_tightbbox(fig.canvas.get_renderer()).padded(
            matplotlib.rcParams['savefig.pad_inches']
        )
        width, height = (2 * np.ceil(np.array(bbox.size) * output_dpi / 2)).astype(int)
        # Avoid floating-point rounding reducing a saved dimension by one pixel.
        bbox = Bbox.from_bounds(bbox.x0, bbox.y0,
                                (width + 0.001) / output_dpi,
                                (height + 0.001) / output_dpi)

        class CroppedFFMpegWriter(FFMpegWriter):
            @property
            def frame_size(self):
                return width, height

            def _adjust_frame_size(self):
                return self.fig.get_size_inches()

            def grab_frame(self, **savefig_kwargs):
                self.fig.savefig(self._proc.stdin, format=self.frame_format,
                                 dpi=self.dpi, bbox_inches=bbox, **savefig_kwargs)

        with matplotlib.rc_context({'animation.ffmpeg_path': imageio_ffmpeg.get_ffmpeg_exe()}):
            writer = CroppedFFMpegWriter(fps=fps)
            with writer.saving(fig, filename, dpi=output_dpi):
                for idx in range(n_slices):
                    for im, arr, transform, scaling, _ in images:
                        im.set_data(transform(scaling * np.take(arr, idx, axis=ax_idx)))
                    writer.grab_frame()
    finally:
        for im, data in original_data:
            im.set_data(data)
        for slider_ax, visible in slider_visibility.items():
            slider_ax.set_visible(visible)
        fig.canvas.draw_idle()


def upsample(image, factor: int = 2, add_shot_noize: bool = False, naxes: int = 2) -> np.ndarray:
    """
    Upsample an image by zero-padding its Fourier transform.

    Args:
        image (np.ndarray): Input image to upsample.
        factor (int): Upsampling factor. Default is 2.
        add_shot_noize (bool): Whether to add simulated shot noise to the padded frequencies.
        naxes (int): Number of leading axes to upsample (0 = all axes).

    Returns:
        np.ndarray: Upsampled image.
    """
    # Compute new shape after upsampling
    original_shape = np.array(image.shape, dtype=np.int32)
    if not naxes:
        new_shape = np.round(original_shape * factor).astype(int)
    else:
        new_shape = np.round(original_shape[:naxes] * factor).astype(int)
        new_shape = np.concatenate((new_shape, original_shape[naxes:]), axis=0)

    # Compute Fourier transform of the image
    image_ft = hpc_utils.wrapped_fftn(image)

    # Compute padding widths for each dimension
    pad_width = []
    for orig, new in zip(original_shape, new_shape):
        pad = (new - orig)//2
        pad_width.append((pad, pad))

    # Pad the Fourier coefficients with zeros
    ft_padded = np.pad(image_ft, pad_width, mode='constant')
    if add_shot_noize:
        # Add shot noise to the padded Fourier coefficients
        variance = np.sum(image) / 2 
        center_slices = tuple(slice(pad, pad + orig) for (pad, _), orig in zip(pad_width, original_shape))
        noise = np.random.normal(0, variance**0.5, ft_padded.shape) + 1j * np.random.normal(0, variance**0.5, ft_padded.shape)
        noise[center_slices] = 0
        noise_inverse = np.flip(noise).conjugate()
        noise[:new_shape[0]//2, ...] = noise_inverse[:new_shape[0]//2, ...]
        ft_padded += noise
    # plt.imshow(np.log1p(10 ** 8 *np.abs(ft_padded)), cmap='gray')
    # plt.show()
    upsampled = hpc_utils.wrapped_ifftn(ft_padded)
    return upsampled

def low_pass_adaptive_watershed_filter(array: np.ndarray, confidence_interval: int=10) -> np.ndarray:
    """
    Filters a 1D array representing a monotonically or near-monotonically decaying function with noise.
    
    Finds a point 'i' such that all values on the right are smaller than array[i] (water level),
    and at least `confidence_interval` proportion of points on the left are higher than this level.
    Then filters out (sets to 0) all points with values lower than this water level.
    
    Args:
        array: 1D numpy array.
        confidence_interval: threshold (e.g. 0.95) for the proportion of points on the left 
                             that must be higher than the water level.
        
    Returns:
        Filtered 1D numpy array.
    """

    filtered_array = array.copy()
    n = len(array)
    
    if n < 2:
        return filtered_array
        
    
    # Traverse from right to left to find the closest point to the right border
    for i in range(n - 1, 0, -1):
        water_level = array[i]
        if (array[i:] <= water_level).all():
            left_boundary = max(i - confidence_interval, 0)
            if (array[left_boundary:i] > water_level).all():
                filtered_array[filtered_array < water_level] = 0
                break
        
    return filtered_array


def comparative_watershed_filter(array1: np.ndarray, array2: np.ndarray) -> np.ndarray:
    """
    Filters a 1D monotonically-decaying signal (array1) by comparison with a
    reference / noise floor (array2).

    As soon as any element of array2 becomes >= the corresponding element of
    array1, all values of array1 from that index onward are set to 0.

    Args:
        array1: 1D numpy array – the signal (expected to be monotonically
                decreasing and element-wise >= array2 in the clean region).
        array2: 1D numpy array of the same length – the reference / noise floor.

    Returns:
        A filtered copy of array1 with the noisy tail zeroed out.
    """
    if len(array1) != len(array2):
        raise ValueError("array1 and array2 must have the same length")

    filtered = array1.copy()
    crossover = np.argmax(array2 >= array1)
    # np.argmax returns 0 when no element satisfies the condition;
    # distinguish that from a genuine crossover at index 0.
    if crossover == 0 and array2[0] < array1[0]:
        return filtered          # no crossover found – signal is clean

    filtered[crossover:] = 0
    return filtered

def radial_ratio(X, S, smooth=False):
    """
    AI-generated function. 

    For each point p in array X compute
        ratio[p] = |p - origin| / r_surface(direction of p)
    where r_surface is interpolated from the discretized surface S.

    Parameters
    ----------
    X      : ndarray, 1-D, 2-D or 3-D
    S      : ndarray, same shape as X; non-zero where surface is defined
    smooth : bool  (3-D only) use RBF instead of nearest-direction interpolation

    Returns
    -------
    ratio  : ndarray, same shape as X  (NaN at origin / no coverage)
    """
    ndim = X.ndim
    assert S.shape == X.shape,  "X and S must have the same shape"
    assert ndim in (1, 2, 3),   "Only 1-D, 2-D and 3-D arrays are supported"

    shape  = np.array(X.shape, dtype=float)
    origin = (shape - 1) / 2.0

    # ── surface points ────────────────────────────────────────────────────────
    surf_idx  = np.argwhere(S != 0).astype(float)        # (N, ndim)
    surf_vecs = surf_idx - origin                         # displacement from centre

    if ndim == 1:
        surf_r    = np.abs(surf_vecs[:, 0])
        valid     = surf_r > 0
        surf_vecs = surf_vecs[valid]
        surf_r    = surf_r[valid]
        surf_dirs = np.sign(surf_vecs[:, 0])              # ±1
    else:
        surf_r    = np.linalg.norm(surf_vecs, axis=1)
        valid     = surf_r > 0
        surf_vecs = surf_vecs[valid]
        surf_r    = surf_r[valid]
        surf_dirs = surf_vecs / surf_r[:, None]           # unit vectors

    # ── all pixel / voxel coordinates ─────────────────────────────────────────
    grid     = np.indices(X.shape, dtype=float)           # (ndim, *shape)
    all_vecs = (grid - origin.reshape((-1,) + (1,) * ndim)).reshape(ndim, -1).T

    if ndim == 1:
        all_r    = np.abs(all_vecs[:, 0])
        all_dirs = np.sign(all_vecs[:, 0])                # ±1 (0 at origin)
    else:
        all_r    = np.linalg.norm(all_vecs, axis=1)

    nz = all_r > 0

    if ndim > 1:
        all_dirs = np.zeros_like(all_vecs)
        all_dirs[nz] = all_vecs[nz] / all_r[nz, None]

    # ── interpolate r_surface at each direction ───────────────────────────────
    r_surf = np.full(len(all_r), np.nan)

    if ndim == 1:
        # Only two directions: simply look up the surface distance on each side
        for sign in [+1.0, -1.0]:
            mask_surf = surf_dirs == sign
            mask_pts  = all_dirs  == sign
            if np.any(mask_surf):
                r_surf[mask_pts] = np.mean(surf_r[mask_surf])

    elif ndim == 2:
        surf_theta = np.arctan2(surf_dirs[:, 0], surf_dirs[:, 1])
        all_theta  = np.arctan2(all_dirs[nz, 0], all_dirs[nz, 1])

        order     = np.argsort(surf_theta)
        st, sr    = surf_theta[order], surf_r[order]

        # Wrap periodically so np.interp handles the ±π boundary cleanly
        theta_ext = np.concatenate([st - 2*np.pi, st, st + 2*np.pi])
        r_ext     = np.tile(sr, 3)
        r_surf[nz] = np.interp(all_theta, theta_ext, r_ext)

    else:  # 3-D: interpolate on the unit sphere via its 3-D embedding
        if smooth:
            interp = RBFInterpolator(surf_dirs, surf_r,
                                     kernel='linear',
                                     neighbors=min(30, len(surf_r)))
        else:
            interp = NearestNDInterpolator(surf_dirs, surf_r)
        r_surf[nz] = interp(all_dirs[nz])

    # ── ratio ─────────────────────────────────────────────────────────────────
    ratio = np.full(len(all_r), np.nan)
    good  = nz & (r_surf > 0) & np.isfinite(r_surf)
    ratio[good] = all_r[good] / r_surf[good]

    return ratio.reshape(X.shape)

def estimate_gain_given_offset(image: np.ndarray, offset: float, edge=50, readout_std=0) -> float:
    """
    Estimate the gain of a signal given an offset.

    Args:
        image (np.ndarray): Input array containing the signal.
        offset (float): The offset to be subtracted from the signal.
        edge (int, optional): The size of the edge region to consider as pure noise. Defaults to 50.
        readout_std (float, optional): The standard deviation of the readout noise. Defaults to 0.

    Returns:
        float: Estimated gain of the signal.
    """
    image_ft = hpc_utils.wrapped_fftn(image)
    mask = np.zeros(image.shape, dtype=bool)
    edge = 70
    mask[0:edge, 0:edge] = True
    mask[-edge:, 0:edge] = True
    mask[0:edge, -edge:] = True
    mask[-edge:, -edge:] = True
    # plt.imshow(mask)
    # plt.show()
    pure_noise_region = image_ft[mask]

    average_noise = np.mean(np.abs(pure_noise_region)**2)
    I0 = np.sum(image - offset)
    In = I0**2 / average_noise 
    f0 = (In + np.sqrt(In**2 + 4 * In * image.size * readout_std**2)) / 2
    gain = I0 / f0
    # print("average noise:", round(average_noise), "I0:", I0, "In:", In, "f0:", f0)
    # coordinates = np.arange(image.shape[0]) - image.shape[0] // 2, np.arange(image.shape[1]) - image.shape[1] // 2
    # noise = average_rings2d(image_ft**2, axes=coordinates)
    print("estimated gain:", gain)
    return gain

def validate_init_types(**type_specs):
    for name, (value, expected_type) in type_specs.items():
        if not isinstance(value, expected_type):
            if isinstance(expected_type, tuple):
                expected_names = ", ".join(t.__name__ for t in expected_type)
            else:
                expected_names = expected_type.__name__
            actual_name = type(value).__name__
            raise TypeError(f"{name} must be of type {expected_names}, got {actual_name}.")

def load_grayscale_image(path):
    """
    Load image as float32 grayscale in [0,1].
    Uses matplotlib image reader to avoid extra deps.
    """
    img = plt.imread(path)
    if img.ndim == 2:
        gray = img
    else:
        # Handle RGB/RGBA
        rgb = img[..., :3].astype(np.float32)
        # sRGB luma approx
        gray = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    gray = gray.astype(np.float32)
    # Normalize to [0,1] robustly
    gmin, gmax = float(np.min(gray)), float(np.max(gray))
    if gmax > gmin:
        gray = (gray - gmin) / (gmax - gmin)
    else:
        gray = np.zeros_like(gray, dtype=np.float32)
    return gray


def compute_fwhm(x_values, y_values):
    half_maximum = 0.5 * (np.max(y_values) + np.min(y_values))
    peak_index = int(np.argmax(y_values))
    shifted = y_values - half_maximum

    def interpolate_crossing(left_index, right_index):
        x0, x1 = x_values[left_index], x_values[right_index]
        y0, y1 = shifted[left_index], shifted[right_index]
        if y0 == y1:
            return x0
        return x0 - y0 * (x1 - x0) / (y1 - y0)

    left_crossing = None
    for index in range(peak_index, 0, -1):
        if shifted[index] == 0:
            left_crossing = x_values[index]
            break
        if shifted[index - 1] == 0:
            left_crossing = x_values[index - 1]
            break
        if shifted[index] * shifted[index - 1] < 0:
            left_crossing = interpolate_crossing(index - 1, index)
            break

    right_crossing = None
    for index in range(peak_index, len(y_values) - 1):
        if shifted[index] == 0:
            right_crossing = x_values[index]
            break
        if shifted[index + 1] == 0:
            right_crossing = x_values[index + 1]
            break
        if shifted[index] * shifted[index + 1] < 0:
            right_crossing = interpolate_crossing(index, index + 1)
            break

    if left_crossing is None or right_crossing is None:
        return np.nan

    return right_crossing - left_crossing
