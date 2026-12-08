import os.path
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '../..'))
sys.path.append(project_root)
sys.path.append(current_dir)

import czifile
import numpy as np
import matplotlib.pyplot as plt
import kernels
import scipy 

from OpticalSystems import System4f2D
from Illumination import IlluminationPlaneWaves2D
from PatternEstimation.PatternEstimator import IlluminationPatternEstimator2D
from Reconstructor import ReconstructorFourierDomain2D, ReconstructorSpatialDomain2D
from config.BFPConfigurations import BFPConfiguration
from WienerFiltering import filter_true_wiener_sim, filter_self_consistent_wiener_tiling
from SSNRCalculator import SSNRSIM2D, SSNRSIM3D
from Apodization import AutocorrelationApodizationSIM2D, TriangularApodizationSIM2D
import utils, hpc_utils
import windowing
from matplotlib_scalebar.scalebar import ScaleBar   
import cupy
import copy
from Sources import IntensityHarmonic2D
import tifffile
from PatternEstimation.ModulationEstimator import ModulationEstimatorInversionSymmetry
from resolution_measures import frc_one_image
cupy.get_default_memory_pool().free_all_blocks()
from matplotlib.colors import LinearSegmentedColormap
black_green = LinearSegmentedColormap.from_list("black_green", ["black", "#00ff00"])

Nl = 800          # lateral pixels (x, y)

wavelength = 532e-9
px_scaled  = 40e-9
dx         = px_scaled  / wavelength
NA         = 1.4
nmedium    = 1.518
alpha      = np.arcsin(NA / nmedium)



raw = tifffile.imread(current_dir + '/NDTiffStack.tif')
stack = raw[:9, ...]
print(stack.shape)

print('stack shape', stack.shape)

max_r = Nl // 2 * dx
psf_size = np.array((2 * max_r, 2 * max_r))

x = np.linspace(-max_r, max_r, Nl, endpoint=Nl % 2)
y = np.copy(x)

image = stack[0]
# fig, ax = plt.subplots(1, 2)
# ax[0].imshow(image, cmap='gray')
# ax[1].imshow(np.log1p(np.abs(hpc_utils.wrapped_fftn(image))), cmap='gray')
# plt.show()

edge = Nl//25
edge_mask = np.zeros((Nl, Nl), dtype=bool)
e = int(edge)
edge_mask[:e, :]  = True
edge_mask[-e:, :] = True
edge_mask[:, :e] |= True
edge_mask[:, -e:] |= True

# plt.hist(image.ravel(), bins=100)
# plt.show()

offset = 80

gain = utils.estimate_gain_given_offset(image, offset, edge)

stack = (stack - offset) / gain

frc1 = frc_one_image(
    stack[0],
    num_bins=120,
    readout_noise=0,
)

plt.plot(frc1[0], frc1[1], label='After correction')
plt.xlabel('Spatial frequency, $1/\lambda$')
plt.ylabel('FRC')
plt.legend()
# plt.show()

mask2d = windowing.make_mask_cosine_edge2d((Nl, Nl), edge=40)
stack  = stack * mask2d[None, ...]
stack = stack[None, ...]
optical_system = System4f2D(alpha=alpha, refractive_index=nmedium, vectorial=True)
optical_system.compute_psf_and_otf((psf_size, (Nl, Nl)))

configurations = BFPConfiguration(refraction_index=nmedium)

illumination_file = current_dir + '/illumination_patterns/illumination_square_2d.pkl'
FORCE_RECOMPUTE   = False

if os.path.exists(illumination_file) and not FORCE_RECOMPUTE:
    illumination = IlluminationPlaneWaves2D.load(illumination_file)
    print("Loaded existing illumination file.")
else:
    print("Estimating illumination pattern")
    illumination = configurations.get_4_oblique_s_waves_and_s_normal_diagonal(
    # illumination = configurations.get_4_circular_oblique_waves_and_circular_normal(
        alpha-0.1,
        1, 0,
        Mt=9,
        alpha0=0.,
        dimensionality=2, 
    )

    illumination.set_spatial_shifts_diagonally(Mt=9)

    pattern_estimator = IlluminationPatternEstimator2D(
        illumination=illumination,
        optical_system=optical_system,
        peak_estimation_method='interpolation',
        phase_estimation_method='zero_order_subtraction',  
        modulation_coefficients_method='ratios_inversion',
        peak_search_area_size=31,
        zooming_factor=100,
        max_iterations=2,
        debug_info_level=1,
        peak_debug_info_level=2,
        phase_debug_info_level=1,
        modulation_debug_info_level=1, 
        first_order_phases=False, 
        first_order_peaks=False, 
        assume_uniform_shifts=False, 
        # ignore_orders=[(-1, 1), (1, -1), (-1, -1), (1, 1)],
        n_strongest=4000,
        SSNRc = 0.01
    )

    illumination = pattern_estimator.estimate_illumination_parameters(
        stack,
    )

    illumination.save(illumination_file)
    print("Saved estimated illumination pattern.")

modulation_estimator = ModulationEstimatorInversionSymmetry(
    illumination=illumination,
    optical_system=optical_system, 
    debug_info_level=2, 
    SSNRc=0.01
)

# modulation_estimator.estimate_modulations(stack[None, ...], downsample_factor=5)

# quit()

# illumination.spatial_shifts = illumination.estimate_spatial_shifts_from_phase_matrix()
# print(illumination.spatial_shifts)

# for harmonic in illumination.harmonics:
#     if np.abs(harmonic[1][0]) == 1 and np.abs(harmonic[1][1]) == 1:
#         illumination.harmonics[harmonic].amplitude = 0.003
#     else: 

#         illumination.harmonics[harmonic].amplitude = illumination.harmonics[(0, (0, 0))].amplitude * 0.20

# illumination.clean_plane_waves()


illumination_widefield   = BFPConfiguration(refraction_index=nmedium).get_widefield(dimensionality=2)

flc = 1 / (4 * dx)

# combined_kernel=kernels.combined_low_pass_notch_kernel(pixel_size=(dx, dx), first_zero_frequency_low_pass= flc, first_zero_frequency_notch=flc)

illumination_supporting = configurations.get_4_circular_oblique_waves_and_circular_normal(
    alpha-0.1,
    1, 0,
    Mt=9,
    alpha0=0.,
    dimensionality=2, 
)

illumination_supporting.set_spatial_shifts_diagonally(Mt=9)

pattern_estimator = IlluminationPatternEstimator2D(
    illumination=illumination_supporting,
    optical_system=optical_system,
    peak_estimation_method='interpolation',
    phase_estimation_method='default',  
    modulation_coefficients_method='default',
    peak_search_area_size=31,
    zooming_factor=100,
    max_iterations=2,
    debug_info_level=1,
    peak_debug_info_level=1,
    phase_debug_info_level=1,
    modulation_debug_info_level=1, 
    first_order_phases=False, 
    first_order_peaks=False, 
    assume_uniform_shifts=False, 
    # ignore_orders=[(-1, 1), (1, -1), (-1, -1), (1, 1)],
    n_strongest=4000,
    SSNRc = 0.01
)

illumination_supporting = pattern_estimator.estimate_illumination_parameters(
    stack,
)

# for m in [(0, 0), (2, 0), (0, 2), (-2, 0), (0, -2)]:
#     del illumination_supporting.harmonics[(0, m)]

for harmonic in illumination_supporting.harmonics:
    illumination_supporting.harmonics[harmonic].amplitude = 1.
notch_kernel = kernels.finite_notch_kernel(401)
notch_kernel =  utils.expand_kernel(notch_kernel, (Nl, Nl))

_, notch_shifted_ft = illumination_supporting.compute_effective_kernels(notch_kernel, optical_system.psf_coordinates)
for order in [(0, (0, 0)), (0, (2, 0)), (0, (0, 2)), (0, (-2, 0)), (0, (0, -2))]:
    del notch_shifted_ft[order]
notch_total = np.prod([notch_shifted_ft[order] for order in notch_shifted_ft], axis=0)
notch = hpc_utils.wrapped_ifftn(notch_total)
# plt.imshow(np.log1p(np.abs(notch_total)).T, cmap=black_green, origin='lower')
# plt.title('Notch Filtered Stack')
# # plt.show()
stack_filtered = np.stack([hpc_utils.wrapped_ifftn(hpc_utils.wrapped_fftn(s) * notch_total) for s in stack[0]], axis=0)
stack_filtered = stack_filtered[None, ...].real
fig, ax = plt.subplots(1, 2, figsize=(6, 6))
ax[0].imshow(np.log1p(np.abs(hpc_utils.wrapped_fftn(stack_filtered[0, 0, ...]))).T, cmap=black_green, origin='lower')
ax[0].set_title('Filtered Stack')
ax[1].imshow(np.log1p(np.abs(hpc_utils.wrapped_fftn(stack[0, 0, ...]))).T, cmap=black_green, origin='lower')
ax[1].set_title('Stack')
# plt.show()
optical_system.otf = optical_system.otf * notch_total
apodization = AutocorrelationApodizationSIM2D(
    optical_system=optical_system,
    illumination=illumination,
)
# plt.imshow(apodization.ideal_otf.T, cmap='gray', origin='lower')

apodization_widefield = AutocorrelationApodizationSIM2D(
    optical_system=optical_system,
    illumination=illumination_widefield,
    plane_wave_wavevectors=[np.array((0, 0, 0))]
)

# optical_system.otf = optical_system.otf * np.where(apodization_widefield.ideal_otf > 10**-6, 1, 0)

reconstructor_fourier = ReconstructorFourierDomain2D(
    illumination=illumination,        
    optical_system=optical_system,
    unitary=False, 
    kernel=kernels.psf_kernel2d(13)

)


reconstructor_widefield  = ReconstructorFourierDomain2D(
    illumination=illumination_widefield,
    optical_system=optical_system,
    kernel=kernels.psf_kernel2d(1)
)

reconstructed_fourier = reconstructor_fourier.reconstruct(stack_filtered)

print("Foruier reconstruction finished")

widefield_sum            = np.sum(stack_filtered, axis=(0, 1),) / 5  # (Nl, Nl, Na)
widefield  = reconstructor_fourier.get_widefield(stack_filtered)
reconstructed_widefield = reconstructor_widefield.reconstruct(widefield[None, None, ...])
pseudo_widefield = np.sum(stack, axis=(0, 1)) 
fig, ax = plt.subplots(2, 2, figsize=(15, 5))
fig.suptitle('Reconstructed images')
ax[0, 0].imshow(np.log1p(np.abs(hpc_utils.wrapped_fftn(reconstructed_fourier))).T, cmap=black_green, origin='lower')
ax[0, 0].set_title('Fourier')
ax[0, 1].imshow(np.log1p(np.abs(hpc_utils.wrapped_fftn(reconstructed_widefield))).T, cmap=black_green, origin='lower')
ax[0, 1].set_title('Widefield')
ax[1, 0].imshow(reconstructed_widefield.T, cmap=black_green, origin='lower')
ax[1, 0].set_title('Reconstructed Widefield')
ax[1, 1].imshow(reconstructed_fourier.T, cmap=black_green, origin='lower')
ax[1, 1].set_title('Reconstructed Fourier')
# plt.show()


ssnr_fourier = SSNRSIM2D(
    illumination=illumination,
    optical_system=optical_system,
    imperfect_phase_shifts=True, 
    kernel=kernels.psf_kernel2d(13)
)

ssnr_widefield = SSNRSIM2D(
    illumination=illumination_widefield,
    optical_system=optical_system,
)

filtered_fourier, w_fourier, ssnr_fourier_measured = filter_true_wiener_sim(
    hpc_utils.wrapped_fftn(reconstructed_fourier), 
    ssnr_fourier,
    match_high_frequencies=True, 
    debug=False, 
    numeric_noise=1e-2
)

filtered_widefield, w_widefield, ssnr_widefield_measured = filter_true_wiener_sim(
    hpc_utils.wrapped_fftn(reconstructed_widefield),
    ssnr_widefield,
)

fig, ax = plt.subplots(1, 1, figsize=(15, 5))
fig.suptitle('Filtered images')
ax.imshow(np.log1p(np.abs((filtered_fourier))).T, cmap=black_green, origin='lower')
ax.set_title('Fourier')
    

apodization_auto = AutocorrelationApodizationSIM2D(
    optical_system=optical_system,
    illumination=illumination,
)
apodization_filter_auto = apodization_auto.apodization_function

apodization_triangular = TriangularApodizationSIM2D(optical_system, illumination)
apodization_filter1  = apodization_triangular.apodization_function
apodization_triangular.power = 0.4
apodization_filter04 = apodization_triangular.apodization_function


apodized_auto       = np.real(hpc_utils.wrapped_ifftn(apodization_filter_auto * filtered_fourier))
apodized1    = np.real(hpc_utils.wrapped_ifftn(apodization_filter1 * filtered_fourier))
apodized04    = np.real(hpc_utils.wrapped_ifftn(apodization_filter04 * filtered_fourier))



fig, ax = plt.subplots(1, 4, figsize=(15, 5))
# fig.suptitle('Apodized images')
ax[0].imshow(np.abs(pseudo_widefield).T, cmap=black_green, origin='lower')
ax[0].set_title('a')
ax[1].imshow(np.abs(apodized1).T, cmap=black_green, origin='lower')
ax[1].set_title('b')
im = ax[2].imshow(np.abs(apodized04).T, cmap=black_green, origin='lower')
# plt.colorbar(im, ax=ax[2])
ax[2].set_title('c')
ax[3].imshow(np.abs(apodized_auto).T, cmap=black_green, origin='lower')
ax[3].set_title('d')
ax[0].set_axis_off()
ax[1].set_axis_off()
ax[2].set_axis_off()
ax[3].set_axis_off()
fig.tight_layout()
# plt.show()

fig, ax = plt.subplots(1, 4, figsize=(15, 5))
# fig.suptitle('Apodized images')
zoomed_widefield = pseudo_widefield[150:350, 150:350]
zoomed_apodized1 = apodized1[150:350, 150:350]
zoomed_apodized04 = apodized04[150:350, 150:350]
zoomed_apodized_auto = apodized_auto[150:350, 150:350]
ax[0].imshow(np.abs(zoomed_widefield).T, cmap=black_green, origin='lower')
ax[0].set_title('a')
ax[1].imshow(np.abs(zoomed_apodized1).T, cmap=black_green, origin='lower')
ax[1].set_title('b')
im = ax[2].imshow(np.abs(zoomed_apodized04).T, cmap=black_green, origin='lower')
# plt.colorbar(im, ax=ax[2])
ax[2].set_title('c')
ax[3].imshow(np.abs(zoomed_apodized_auto).T, cmap=black_green, origin='lower')
ax[3].set_title('d')
ax[0].set_axis_off()
ax[1].set_axis_off()
ax[2].set_axis_off()
ax[3].set_axis_off()

bg = 60
_negativity_images = {
    "Triangular": zoomed_apodized1 - bg,
    "Triangular 0.4": zoomed_apodized04 - bg,
    "Autocorrelation": zoomed_apodized_auto - bg,
}

# fig, ax = plt.subplots(1, 3, figsize=(15, 5))
# for i, hist in enumerate(_negativity_images):
#     ax[i].hist(_negativity_images[hist].ravel(), bins=100, range=(0, 100))
#     ax[i].set_title(f"Histogram of {hist}")
# plt.show()

print("Negativity level, lateral (% of positive signal)")
print(" | ".join(f"{name:>16}" for name in _negativity_images))
print(" | ".join(
    f"{np.abs(img[img < 0].sum()) / img[img > 0].sum() * 100:15.3f}%"
    for img in _negativity_images.values()
))

fig.tight_layout()
scalebar = ScaleBar(
    dx= dx*680,           
    units='nm',        
    length_fraction=0.3,
    location='lower left',
    color='white',
    box_alpha=0,        # transparent background
    label_loc='top',
    font_properties={'size': 25}
    )
ax[0].add_artist(scalebar)
plt.show()
fig.savefig(os.path.join(current_dir, "Figures/experiments/apodization_comparison_Actin_square_2D.png"), bbox_inches='tight')
