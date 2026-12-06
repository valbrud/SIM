import os.path
import pickle
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '../..'))
sys.path.append(project_root)
sys.path.append(current_dir)

import tifffile
import numpy as np
import matplotlib.pyplot as plt
import kernels 
import base64, xml.etree.ElementTree as ET, textwrap, binascii 
import re 
import copy 
from matplotlib.colors import LinearSegmentedColormap

from OpticalSystems import System4f2D, System4f3D
from Illumination import IlluminationPlaneWaves2D, IlluminationPlaneWaves3D
from PatternEstimation.PatternEstimator import IlluminationPatternEstimator2D, IlluminationPatternEstimator3D
from PatternEstimation.ModulationEstimator import ModulationPeakHeightRatioEstimator, ModulationEstimatorLeastSquares, ModulationEstimatorInversionSymmetry
from Reconstructor import ReconstructorFourierDomain3D, ReconstructorSpatialDomain3DSliced
from config.BFPConfigurations import BFPConfiguration
from WienerFiltering import filter_true_wiener_sim
from SSNRCalculator import SSNRSIM2D, SSNRWidefield2D, SSNRSIM3D
from Apodization import TriangularApodizationSIM3D, AutocorrelationApodizationISM, AutocorrelationApodizationWidefield
import utils, hpc_utils
from resolution_measures import frc_one_image
from reconstructions.read_omx_otf import read_otf
import mrcfile
import background_estimation
from matplotlib.colors import LinearSegmentedColormap
black_green = LinearSegmentedColormap.from_list("black_green", ["black", "#00ff00"])

Nl = 256
Na = 51
wavelength = 525
px_scaled = 82
dx = px_scaled / wavelength
dz = 125 / wavelength

NA = 1.42
nmedium = 1.512
nsample = 1.47

alpha = np.arcsin(NA / nmedium)

fx_cutoff = 2 * NA 
fz_cutoff = nmedium * (1 - np.cos(alpha)) 

rmax = Nl//2 * dx
zmax = Na//2 * dz
psf_size = (2 * rmax, 2 * rmax)
psf_size3d = (2 * rmax, 2 * rmax, 2 * zmax)
x = np.linspace(-rmax, rmax, Nl, endpoint = Nl%2)
y = np.linspace(-rmax, rmax, Nl, endpoint = Nl%2)
z = np.linspace(-zmax, zmax, Na, endpoint = Na%2)
# zl = np.linspace(-zmax, zmax, Na, endpoint = Na%2)

fx = np.fft.fftfreq(Nl, d=dx)
fy = np.fft.fftfreq(Nl, d=dx)
fz = np.fft.fftfreq(Na, d=dz)

psf = read_otf(current_dir + '/OTF/FITC_514_60xOil-RT_20160222_03.tiff', [x, y, z], (dx, dz), band = 0, wavelength=wavelength)
# _, _, slider = utils.imshow3D(psf, axis='x', vmin=0, vmax=np.amax(psf), cmap='gray')
# plt.show()
with mrcfile.open(current_dir + '/20171101_3_C127_H3K4me3-rbA488_DAPI_07.dv', permissive=True) as mrc:
    data = mrc.data

shape = data.shape
print(data.shape)
data = data.reshape(3, -1, 5, 2, shape[1], shape[2])
# fig, axes, slider = utils.imshow3D(data[0, :, 0, 0], axis='x')
# plt.show()
stack = data[:, :, :, 0, ... ]
stack = np.moveaxis(stack, (1,), (4, ))
stack = stack[..., stack.shape[4]//2 - Na//2: stack.shape[4]//2 + Na//2+1]
print(stack.shape)

# plt.hist(stack[0, 0, ..., 0], bins=100)
# plt.show()


offset=200
gain=6
substack = stack[0, 0, ..., 0]

gain = utils.estimate_gain_given_offset(substack, offset, edge=20)
stack = (np.float64(stack) - offset)/gain
stack = np.where(stack <0, 0, stack)
substack = stack[0, 0, ..., 0]
frc1 = frc_one_image(
    stack[0, 0, ..., 0],
    num_bins=Nl//2+1
)

# plt.plot(frc1[0], frc1[1], label='After correction')
# plt.xlabel('Spatial frequency, $1/\lambda$')
# plt.ylabel('FRC')
# plt.legend()
# plt.show()

# _, _, slider = utils.imshow3D(stack[0, 0], cmap='gray')
# # plt.imshow(stack[0, 0, ...,  Na//2], cmap='gray')
# plt.show()

# plt.imshow(np.log1p(np.abs(hpc_utils.wrapped_fftn(stack[0, 0])))[..., Na//2], cmap='gray')
# plt.title('Raw image')
# plt.show()
optical_system3D = System4f3D(alpha = alpha, refractive_index_sample=nmedium, refractive_index_medium=nmedium, high_NA=True, vectorial=True)
optical_system3D.compute_psf_and_otf((psf_size3d, (Nl, Nl, Na)))
optical_system3D.psf=psf
ideal_otf = AutocorrelationApodizationWidefield(optical_system3D).apodization_function
otf_filtered = np.where(np.abs(ideal_otf) > 10**-6, optical_system3D._otf, 0)
optical_system3D.otf = otf_filtered
# fig, ax, slider = utils.imshow3D(np.log1p(10**4 * np.abs(optical_system3D._otf)), axis='x', vmin=0, vmax=np.log1p(10**4), cmap='gray')
# plt.show()

# fig, ax = plt.subplots(1, 2)
# ax[0].imshow((optical_system3D.psf[:, Nl//2, :]).T, cmap='gray', origin='lower')
# ax[0].set_title('Optical system PSF (max projection)')
# ax[1].imshow((psf.real[:, Nl//2, :]).T, cmap='gray', origin='lower')
# ax[1].set_title('OTF-based PSF')
# plt.show()

optical_system = System4f2D(alpha = alpha, refractive_index=nmedium, high_NA=True, vectorial=True)
optical_system.compute_psf_and_otf((psf_size, Nl))


from windowing import make_mask_cosine_edge2d
windowing_mask = make_mask_cosine_edge2d(stack.shape[2:-1], 70)
stack = stack * windowing_mask[None, None, ..., None]

configurations = BFPConfiguration(refraction_index=nmedium)

FORCE_RECOMPUTE = True

illumination_file = current_dir + '/illumination_patterns/illumination_dense.pkl'
if os.path.exists(illumination_file) and not FORCE_RECOMPUTE:
    with open(illumination_file, 'rb') as f:
        illumination = IlluminationPlaneWaves3D.load(illumination_file)
    print(f"Loaded existing illumination file.")

else:
    print("Estimating illumination pattern")
    illumination = configurations.get_2_oblique_s_waves_and_s_normal(
    alpha-0.2, 
    1, 1,
    Mr=3,
    Mt=5, 
    angles=(135 / 180 * np.pi , 15/180 * np.pi, 75/180 * np.pi),
    dimensionality=3
    ) 
    # illumination = IlluminationPlaneWaves2D.init_from_3D(illumination.project_in_quasi_2D())

    illumination.set_spatial_shifts_diagonally()

    pattern_estimator = IlluminationPatternEstimator3D(
        illumination=illumination,
        optical_system=optical_system3D,
        peak_estimation_method = 'cross_correlation',
        phase_estimation_method = 'zero_order_subtraction',
        modulation_coefficients_method = 'ratios_inversion',
        peak_search_area_size=13,
        zooming_factor=100, 
        max_iterations=2, 
        debug_info_level=1, 
        phase_debug_info_level = 2, 
        modulation_debug_info_level = 2, 
        first_order_peaks=False, 
        first_order_phases=True,
        correct_peak_position=False, 
        treat_composite_orders_separately_for_modulation=True, 
        assume_uniform_shifts=False,
        enforce_unitary=False
    )

    illumination = pattern_estimator.estimate_illumination_parameters(
        stack
    )

    illumination.save(illumination_file)
    print(f"Saved estimated illumination pattern.")

# quit()
# modulation_estimator = ModulationEstimatorLeastSquares(
#     illumination=illumination,
#     optical_system=optical_system3D, 
#     debug_info_level=1, 
# )

# modulation_estimator = ModulationEstimatorInversionSymmetry(
#     illumination=illumination,
#     optical_system=optical_system3D, 
#     debug_info_level=1, 
#     treat_composite_orders_separately=True, 
#     SSNRc=0.01
# )
# modulations = modulation_estimator.estimate_modulations(np.copy(stack), downsample_factor=1)
# print("Estimated modulations:", modulations)
# illumination.update_amplitudes(modulations, from_projected=False)
# # illumination.save(illumination_file)
quit()
# illumination.estimate_modulation_coefficients(stack, psf, optical_system3D.x_grid, method='peak_height_ratio', update=True)
# print("Estimated modulation coefficients:", illumination.get_all_apmlitudes())
# for key, harmonic in illumination.harmonics.items():
#     if key[1] != (0, 0, 0):
#         continue
#     elif np.abs(key[1][2]) == 1:
#         harmonic.amplitude  = 0.25 * illumination.harmonics[(0, (0, 0, 0))].amplitude
#     else:
#         harmonic.amplitude  = 0.49 * illumination.harmonics[(0, (0, 0, 0))].amplitude

optical_system.upsample(2)
optical_system3D.upsample(2)

stack = np.array([np.array([utils.upsample(image, factor=2, add_shot_noize=True) for image in  one_rotation]) for one_rotation in stack], dtype=np.float32)

illumination_widefield = configurations.get_widefield()
illumination_widefield = IlluminationPlaneWaves2D.init_from_3D(
    illumination_widefield, dimensions=(1, 1)
)

illumination_reconstruction = copy.deepcopy(illumination)
illumination_reconstruction = illumination_reconstruction.project_in_quasi_2D()
for key, harmonic in illumination_reconstruction.harmonics.items():
    if key[1] == (0, 0, 0):
        continue
    elif np.abs(key[1][2]) == 1:
        harmonic.amplitude  = 15 * illumination_reconstruction.harmonics[key].amplitude
    else:
        harmonic.amplitude  = 10 * illumination_reconstruction.harmonics[key].amplitude

# reconstructor = ReconstructorFourierDomain2D(illumination, optical_system, return_ft=True, unitary=False)
# reconstructed = reconstructor.reconstruct(stack)
kernel = kernels.combined_low_pass_notch_kernel(0, 0, (dx/2, dx/2), fx_cutoff, fx_cutoff) 
kernel_old = kernels.combined_low_pass_notch_kernel(9, 9) 

# kernel = kernels.sinc_kernel2d(9)
# kernel = kernels.finite_notch_kernel(9)
reconstructor = ReconstructorSpatialDomain3DSliced(illumination_reconstruction, optical_system3D, kernel, unitary=False)
reconstructor_fourier = ReconstructorFourierDomain3D(illumination, optical_system3D, return_ft=True, unitary=False)

reconstructed = reconstructor.reconstruct(stack)
reconstructed_fourier_ft = reconstructor_fourier.reconstruct(stack)
reconstructed_fourier = hpc_utils.wrapped_ifftn(reconstructed_fourier_ft).real
reconstructed_ft = hpc_utils.wrapped_fftn(reconstructed)

fig, ax= plt.subplots(2, 2)
ax[0, 0].imshow(np.log1p(10**8 * np.abs(reconstructed_ft))[:, :, reconstructed.shape[2] // 2], origin='lower', vmin=0, vmax=np.log1p(10**8 * np.abs(reconstructed_ft).max()))
ax[0, 1].imshow(np.log1p(10**8 * np.abs(reconstructed_fourier_ft))[:, :, reconstructed_fourier.shape[2] // 2], origin='lower', vmin=0, vmax=np.log1p(10**8 * np.abs(reconstructed_fourier_ft).max()))
ax[1, 0].imshow(reconstructed[:, :, reconstructed.shape[2] // 2],  origin='lower', vmin=0, vmax=reconstructed.max())
ax[1, 1].imshow(reconstructed_fourier[:, :, reconstructed_fourier.shape[2] // 2], origin='lower', vmin=0, vmax=reconstructed_fourier.max())
slider = utils.wrap_axes3d(
    ax,
    [np.log1p(10**8 * np.abs((reconstructed_ft))),
    np.log1p(10**8 * np.abs((reconstructed_fourier_ft))), 
    reconstructed, 
    reconstructed_fourier],
    axis='z',
)
# plt.show()

# fig, ax, slider = utils.imshow3D(reconstructed)
# plt.show()
# fig, ax = plt.subplots(1, 2)
# ax[0].imshow(np.log1p(10**3 * np.abs(reconstructed)).T, cmap='gray', origin='lower')
# ax[1].imsho
# del w(np.real(hpc_utils.wrapped_ifftn(reconstructed)).T, cmap='gray', origin='lower')
# plt.show()
del reconstructor
del reconstructor_fourier
del reconstructed_ft
del reconstructed_fourier_ft
del stack 

ssnr_calculator = SSNRSIM3D(illumination, optical_system3D)
# ssnr_calculator = SSNRSIM3D(illumination, optical_system3D, kernel=kernel, illumination_reconstruction=illumination_reconstruction, imperfect_phase_shifts=False)
pickle.dump(ssnr_calculator, open(current_dir + '/ssnr_calculator_dense.pkl', 'wb'))
filtered_ft, _, ssnr = filter_true_wiener_sim(
    hpc_utils.wrapped_fftn(reconstructed_fourier), 
    ssnr_calculator,    
    match_high_frequencies=False
)
pickle.dump(filtered_ft, open(current_dir + '/filtered_ft_dense.pkl', 'wb'))

filtered = hpc_utils.wrapped_ifftn(filtered_ft).real
# fig, ax, slider = utils.imshow3D(np.log1p(10**8 * np.abs(ssnr)), cmap=black_green, axis='x', vmin=0, vmax=np.log1p(10**8 * np.abs(ssnr).max()))
# plt.show()
quit()
cut_off_lateral = ssnr_calculator.compute_cut_off_lateral()
cut_off_axial = ssnr_calculator.compute_cut_off_axial()

# Solve, in radians, for alpha1 and alpha2 from
#   nmedium * (1 - cos(alpha1) + 1 - cos(alpha2)) = cut_off_axial
#   2 * nmedium * (sin(alpha1) + sin(alpha2)) = cut_off_axial.
# The equations are symmetric, so the two returned angles can be swapped.
c = float(cut_off_axial) / nmedium
print("Cut-off lateral / axial", cut_off_lateral, cut_off_axial)
if not 0 < c < 2:
    raise ValueError(f"No real solution for cut_off_axial / nmedium = {c}")

half_sum = np.arctan2(c, 2 * (2 - c))
cos_half_difference = c / (4 * np.sin(half_sum))
if not -1 <= cos_half_difference <= 1:
    raise ValueError("No real alpha1/alpha2 solution for the requested cutoff")

half_difference = np.arccos(cos_half_difference)
alpha1 = half_sum + half_difference
alpha2 = half_sum - half_difference

print(
    "alpha1, alpha2 = "
    f"{alpha1:.6g}, {alpha2:.6g} rad; "
    f"{np.degrees(alpha1):.6g}, "
    f"{np.degrees(alpha2):.6g} deg"
)
if min(alpha1, alpha2) < 0:
    print("Warning: the equations have no solution with both angles non-negative.")

optical_system_excitation_spurious = System4f3D(alpha1, nmedium * 1.15, nmedium * 1.15)
optical_system_detection_spurious = System4f3D(alpha2, nmedium * 1.15, nmedium * 1.15)

apodization_triangular = TriangularApodizationSIM3D(optical_system3D, illumination, Ndense=101)
apodization_autocorrelation = AutocorrelationApodizationISM(optical_system_excitation_spurious, optical_system_detection_spurious)

apodized_triangular_ft = apodization_triangular.apodization_function * filtered_ft
apodized_triangular = hpc_utils.wrapped_ifftn(apodized_triangular_ft).real

apodized_autocorrelation_ft = apodization_autocorrelation.apodization_function * filtered_ft
apodized_autocorrelation = hpc_utils.wrapped_ifftn(apodized_autocorrelation_ft).real

fig, ax = plt.subplots(1, 2)
ax[0].imshow(apodized_triangular[:, :, apodized_triangular.shape[2] // 2], cmap='gray', origin='lower', vmin=apodized_triangular.min(), vmax=apodized_triangular.max())
ax[1].imshow(apodized_autocorrelation[:, :, apodized_autocorrelation.shape[2] // 2], cmap='gray', origin='lower', vmin=apodized_autocorrelation.min(), vmax=apodized_autocorrelation.max())

slider_apodized = utils.wrap_axes3d(
    ax,
     [
      apodized_triangular, 
      apodized_autocorrelation
     ],
    axis='z',
)

plt.show()

