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
from matplotlib.colors import LinearSegmentedColormap

from OpticalSystems import System4f3D
from Illumination import IlluminationPlaneWaves3D, IlluminationPlaneWaves2D
from PatternEstimation.PatternEstimator import IlluminationPatternEstimator3D, IlluminationPatternEstimator2D
from Reconstructor import ReconstructorFourierDomain3D, ReconstructorSpatialDomain3D, ReconstructorSpatialDomain3DSliced
from config.BFPConfigurations import BFPConfiguration
from wrappers import wrapped_fftn, wrapped_ifftn
from WienerFiltering import filter_true_wiener_sim, filter_self_consistent_wiener
from SSNRCalculator import SSNRSIM3D
from Apodization import AutocorrelationApodizationSIM, AutocorrelationApodizationISMpSIM3D, AutocorrelationApodizationWidefield, TriangularApodizationSIM3D
import utils
import windowing
from matplotlib_scalebar.scalebar import ScaleBar
from resolution_measures import frc_one_image
import cupy
cupy.get_default_memory_pool().free_all_blocks()
black_green = LinearSegmentedColormap.from_list("black_green", ["black", "#00ff00"])


def _print_negativity_table(triangular, ism, ismp):
    volumes = (triangular, ism, ismp)
    methods = ("Triangular", "ISM", "ISMp")
    regions = (
        ("Total", lambda volume: volume),
        ("Lateral", lambda volume: volume[:, :, volume.shape[2] // 2]),
        ("Axial", lambda volume: volume[:, volume.shape[1] // 2, :].T),
    )

    print("Negativity level (% of positive signal)")
    print(f"{'Region':<10} | " + " | ".join(f"{method:>12}" for method in methods))
    print("-" * 56)
    for region_name, get_region in regions:
        percentages = []
        for volume in volumes:
            data = get_region(volume)
            negative_sum = np.abs(data[data < 0].sum())
            positive_sum = data[data > 0].sum()
            percentages.append(negative_sum / positive_sum * 100)
        print(f"{region_name:<10} | " + " | ".join(f"{value:11.3f}%" for value in percentages))

# ---------------------------------------------------------------------------
# Grid parameters
# ---------------------------------------------------------------------------
Nl = 201          # lateral pixels (x, y)

wavelength = 488e-9
px_scaled  = 80e-9
dx         = px_scaled  / wavelength
NA         = 1.4
nmedium    = 1.518
alpha      = np.arcsin(NA / nmedium)
print(alpha)
dz         = 119.4e-9 / wavelength  # axial pixel size in lambda


raw = czifile.imread(project_root + '/reconstructions/actin_488_square_lattice/images/Actin-02.czi')
raw = raw.squeeze()   
print('CZI raw shape after squeeze:', raw.shape)
data = raw.transpose(0, 2, 3, 1)

print('data shape (X, Y, Z):', data.shape)

Na = 27
max_r = Nl // 2 * dx
max_z = Na // 2 * dz
psf_size = np.array((2 * max_r, 2 * max_r, 2 * max_z))

x = np.linspace(-max_r, max_r, Nl, endpoint=Nl % 2)
y = np.copy(x)
z = np.linspace(-max_z, max_z, Na, endpoint=Na % 2)

# ---------------------------------------------------------------------------
# Gain / offset estimation from edge pixels of one frame (z-centre)
# ---------------------------------------------------------------------------
mid_z = 17
image2d    = data[0, :, :, mid_z]
# plt.hist(data[0, ...].ravel(), bins=100, range=(0, 200))
# plt.show()
offset = 120
gain   = utils.estimate_gain_given_offset(image2d, offset, edge=20)
print('gain', np.median(gain), 'offset', offset)

# ---------------------------------------------------------------------------
# Crop lateral region (Nl x Nl) and full Z stack, then calibrate
# ---------------------------------------------------------------------------
y0 = data.shape[1] // 2 - Nl // 2
x0 = data.shape[2] // 2 - Nl // 2
z0 = data.shape[3] // 2 - Na // 2
stack = data[:, y0:y0 + Nl, x0:x0 + Nl, z0: z0 + Na]          # (Nl, Nl, Na)
# frc1 = frc_one_image(
#     stack[0, :, :, mid_z],
#     num_bins=Nl//2+1
# )

# plt.plot(frc1[0], frc1[1], label='Before correction')
# plt.xlabel('Spatial frequency, $1/\lambda$')
# plt.ylabel('FRC')
# plt.legend()
# plt.show()

stack = (stack.astype(np.float64) - offset) / gain
frc1 = frc_one_image(
    stack[0, :, :, mid_z],
    num_bins=Nl//2+1
)

# plt.plot(frc1[0], frc1[1], label='After correction')
# plt.xlabel('Spatial frequency, $1/\lambda$')
# plt.ylabel('FRC')
# plt.legend()
# plt.show()

print(np.sum(stack))
print('stack shape (Nl, Nl, Na):', stack.shape)    # expected ~(101, 101, 41)

# ---------------------------------------------------------------------------
# Cosine-edge windowing
# ---------------------------------------------------------------------------
mask2d = windowing.make_mask_cosine_edge2d((Nl, Nl), edge=40)
stack  = stack * mask2d[None, ..., None]

sum_stack = np.sum(stack, axis=3)
sum_stack = sum_stack.transpose(1, 2, 0)
# fig, ax, slider = utils.imshow3D(sum_stack)
# plt.show()

# fig, ax, slider = utils.imshow3D(stack[0, :, :, :], cmap='gray', origin='lower')
# plt.show()

# ---------------------------------------------------------------------------
# Optical system (3D)
# ---------------------------------------------------------------------------
optical_system = System4f3D(alpha=alpha, refractive_index_medium=nmedium, refractive_index_sample=nmedium, vectorial=True)
optical_system.compute_psf_and_otf((psf_size, (Nl, Nl, Na)))
# plt.imshow(np.log1p(10**8 * optical_system.otf[N//2, :, :]), cmap='gray')
# plt.title("PSF")
# plt.show()
# image = 10**5 * np.ones(optical_system.psf.shape)
# plt.plot(optical_system.otf[Nl//2, :, Na//2])
# plt.show()
# fig, ax, slider =utils.imshow3D(optical_system.otf, vmin=0, vmax=np.amax(np.log1p(10**8)), mode='log1p', scaling=10**8, axis='y')
# ax.set_aspect(1/ax.get_data_ratio())
# plt.show()
# # ---------------------------------------------------------------------------
# Illumination (3D) – 4 circular oblique waves + circular normal
# ---------------------------------------------------------------------------
configurations = BFPConfiguration(refraction_index=nmedium)

illumination_file = current_dir + '/illumination_patterns/illumination_actin_3d.pkl'
FORCE_RECOMPUTE   = True

if os.path.exists(illumination_file) and not FORCE_RECOMPUTE:
    illumination = IlluminationPlaneWaves3D.load(illumination_file)
    print("Loaded existing illumination file.")
else:
    print("Estimating illumination pattern")
    illumination = configurations.get_4_circular_oblique_waves_and_circular_normal(
        alpha - 0.3,
        1, 1,
        Mt=5,
        alpha0=np.pi / 4,
        dimensionality=3
    )

    illumination.set_spatial_shifts_diagonally(Mt=13)

    pattern_estimator = IlluminationPatternEstimator3D(
        illumination=illumination,
        optical_system=optical_system,
        peak_estimation_method='interpolation',
        phase_estimation_method='zero_order_subtraction',
        modulation_coefficients_method='ratios_inversion',
        peak_search_area_size=11,
        zooming_factor=100,
        max_iterations=2,
        debug_info_level=1,
        phase_debug_info_level=1,
        modulation_debug_info_level=2,
        first_order_peaks=False,
        first_order_phases=True,
        assume_uniform_shifts=False,
        estimate_axial_phase_offsets=False,
        estimation_mode='histogram',
        n_strongest=10000,
        SSNRc=0.1
    )

    # stack fed as (R, Mt, X, Y, Z); here R=1 rotation group
    illumination = pattern_estimator.estimate_illumination_parameters(
        stack[None, :, :, :, :],
    )

    illumination.save(illumination_file)
    print("Saved estimated illumination pattern.")

# exit()
illumination.spatial_shifts = illumination.estimate_spatial_shifts_from_phase_matrix()
print(illumination.spatial_shifts)

# for harmonic in illumination.harmonics:
#     illumination.harmonics[harmonic].amplitude = np.abs(illumination.harmonics[harmonic].amplitude)
#     illumination.harmonics[harmonic].phase=0


# for n in range(illumination.Mt):
#     utils.imshow3D(illumination.get_illumination_density(optical_system.x_grid, r=0, n = n)[:10, :10, :10])
#     plt.show()

sim_input = stack[None, ...]                          # (1, Nl, Nl, Na)  [R, X, Y, Z]
upsample_factor = int(2)
optical_system.upsample(upsample_factor, naxes=2)
sim_input    = np.array([np.array([utils.upsample(image, factor=2, add_shot_noize=True, naxes=2) for image in  one_rotation]) for one_rotation in sim_input], dtype=np.float32)
print(sim_input.shape)

illumination_projected = illumination.project_in_quasi_2D()
for harmonic in illumination_projected.harmonics:
    if harmonic[1] !=(0, 0, 0):
        illumination_projected.harmonics[harmonic].amplitude *=10


illumination_projected.Mt=13



# ---------------------------------------------------------------------------
# Reconstructing the image
# ---------------------------------------------------------------------------
illumination_widefield   = BFPConfiguration(refraction_index=nmedium).get_widefield(dimensionality=3)

flc = 1 / (4 * dx)

# combined_kernel=kernels.combined_low_pass_notch_kernel(pixel_size=(dx, dx), first_zero_frequency_low_pass= flc, first_zero_frequency_notch=flc)
combined_kernel = scipy.signal.convolve(kernels.psf_kernel2d(11), kernels.finite_notch_kernel(11))

apodization_widefield = AutocorrelationApodizationWidefield(
    optical_system=optical_system,
)

optical_system.otf = optical_system.otf * np.where(apodization_widefield.ideal_otf > 10**-6, 1, 0)

kernel = kernels.combined_low_pass_notch_kernel(pixel_size=(dx, dx), first_zero_frequency_low_pass= flc, first_zero_frequency_notch=flc)[..., None] * kernels.sinc_kernel1d(5)
reconstructor_fourier = ReconstructorFourierDomain3D(
    illumination=illumination,        
    optical_system=optical_system,
    unitary=False, 
    # kernel=kernel,
)

reconstructor_widefield  = ReconstructorSpatialDomain3DSliced(
    illumination=illumination_widefield,
    optical_system=optical_system,
    kernel=kernels.psf_kernel2d(1)
)

reconstructed_fourier = reconstructor_fourier.reconstruct(sim_input)

print("Foruier reconstruction finished")


widefield_sum            = np.sum(sim_input, axis=(0, 1),) / 5  # (Nl, Nl, Na)
reconstructed_widefield  = reconstructor_widefield.reconstruct(
    widefield_sum[None, None, ...], backend='gpu'                    # (1, 1, Nl, Nl, Na)
)


print("Fourier", np.sum(reconstructed_fourier))
print("Widefield", np.sum(reconstructed_widefield))
print("Widefield reconsrtuction finished")
z_mid = Na // 2

fig, ax = plt.subplots(2, 3, figsize=(16, 6))
fig.suptitle('3D Reconstructions – middle z-slice')
for col, (name, img) in enumerate(zip(
        [ 'Widefield', 'Fourier'],
        [reconstructed_widefield, reconstructed_fourier])):
    ax[0, col].imshow(np.log1p(np.abs(wrapped_fftn(img[:, :, z_mid]))).T, cmap='gray', origin='lower')
    ax[0, col].set_title(name)
    ax[1, col].imshow(img[:, :, z_mid].T, cmap='gray', origin='lower')
    ax[1, col].set_title(name)
# plt.show()

# ---------------------------------------------------------------------------
# Compute SSNR 
# ---------------------------------------------------------------------------
ssnr_fourier = SSNRSIM3D(
    illumination,
    optical_system=optical_system,
    # kernel=kernel,
    readout_noise_variance=17/gain**2)

ssnr_widefield = SSNRSIM3D(
    illumination=illumination_widefield,
    optical_system=optical_system,
    readout_noise_variance=17/gain**2,
    kernel = kernels.psf_kernel2d(1)[..., None]
)

# -----
# Filtering
# ------
filtered_fourier_ft, w_fourier, ssnr_fourier_measured = filter_true_wiener_sim(
    wrapped_fftn(reconstructed_fourier), ssnr_fourier, match_high_frequencies = True, debug=False, degree_of_symmetry=8, theta0=-np.pi/8
)

filtered_widefield_ft, w_widefield, ssnr_widefield_measured = filter_true_wiener_sim(
    wrapped_fftn(reconstructed_widefield), ssnr_widefield, match_high_frequencies=True, debug=False
)



filtered_fourier = wrapped_ifftn(filtered_fourier_ft).real 
filtered_widefield = wrapped_ifftn(filtered_widefield_ft).real
fig, ax = plt.subplots(3, 2, figsize=(12, 6))
ax[0, 0].imshow(np.log1p(np.abs(filtered_fourier_ft[:, :, z_mid])).T, cmap='gray', origin='lower')
ax[0, 0].set_title('Filtered ft Fourier')
ax[0, 1].imshow(np.log1p(np.abs(filtered_widefield_ft[:, :, z_mid])).T, cmap='gray', origin='lower')
ax[0, 1].set_title('Filtered ft Widefield')
ax[1, 0].imshow(np.log1p(ssnr_fourier_measured[:, :, z_mid]))
ax[1, 0].set_title('SSNR Fourier')
ax[1, 1].imshow(np.log1p(10**8 * ssnr_fourier.ssnri[:, :, z_mid]))
ax[1, 1].set_title('SSNR Widefield')
ax[2, 0].plot(np.log1p(np.abs(ssnr_fourier_measured[:, Nl, z_mid])), label='Fourier')
ax[2, 0].plot(np.log1p(np.abs(ssnr_widefield_measured[:, Nl, z_mid])), label='Widefield')
ax[2, 0].set_title('SSNR comparison')
ax[2, 0].legend()
ax[2, 1].imshow(np.real(filtered_fourier[:, :, z_mid]))
ax[2, 1].set_title('Filtered real space')

# plt.show()    
# ---------------------------------------------------------------------------
# Apodization
# ---------------------------------------------------------------------------

lateral_settings = dict(
    dx= 41,
    units='nm',        
    length_fraction=0.3,
    location='lower left',
    color='white',
    box_alpha=0,        
    label_loc='top',
    font_properties={'size': 15}
    )

scalebar_axial = ScaleBar(
    dx= 125,
    units='nm',        
    length_fraction=0.8,
    location='lower left',
    color='white',
    rotation='vertical-only',
    scale_loc='right',
    box_alpha=0,        
    label_loc='top',
    font_properties={'size': 15}
    )


q_cut_off_lateral = ssnr_fourier.compute_cut_off_lateral()
q_cut_off_axial = ssnr_fourier.compute_cut_off_axial()
apodization_ISM = AutocorrelationApodizationISMpSIM3D(optical_system, q_cut_off_lateral, q_cut_off_axial, 1., square_SIMmetry_angle=np.pi/4)
apodization_ISMp = AutocorrelationApodizationISMpSIM3D(optical_system, q_cut_off_lateral, q_cut_off_axial, 1.2, square_SIMmetry_angle=np.pi/4)

apodized_ISM  = np.real(wrapped_ifftn(apodization_ISM.ideal_otf * filtered_fourier_ft))
apodized_ISMp = np.real(wrapped_ifftn(apodization_ISMp.ideal_otf * filtered_fourier_ft))
apodization_triangular = TriangularApodizationSIM3D(optical_system, illumination)
apodization_filter1 = apodization_triangular.apodization_function
apodized_triangular = np.real(wrapped_ifftn(apodization_filter1 * filtered_fourier_ft))

fig, ax = plt.subplots(1, 3, figsize=(30, 10))
ax[0].imshow(apodization_triangular.apodization_function[:, :, apodization_triangular.apodization_function.shape[2] // 2].real)
ax[1].imshow(apodization_ISM.ideal_otf[:, :, apodization_ISM.ideal_otf.shape[2] // 2].real)
ax[2].imshow(apodization_ISMp.ideal_otf[:, :, apodization_ISMp.ideal_otf.shape[2] // 2].real)

slider =utils.wrap_axes3d(
    ax,
    [
    np.log1p(10**4*apodization_triangular.apodization_function), 
    np.log1p(10**4*apodization_ISM.ideal_otf), 
    np.log1p(10**4*apodization_ISMp.ideal_otf)
    ],
    axis='z',

)
plt.show()

apodized_widefield = (wrapped_ifftn(apodization_widefield.ideal_otf * filtered_widefield_ft)).real

z_mid = Na // 2
    
print('Reconstruction ACTIN 3D')
_print_negativity_table(apodized_triangular, apodized_ISM, apodized_ISMp)
# quit()

colormap = black_green
fig, ax = plt.subplots(1, 3, figsize=(30, 12))
ax[0].set_axis_off()
ax[1].set_axis_off()
ax[2].set_axis_off()
ax[0].add_artist(ScaleBar(**lateral_settings))
im_triangular = ax[0].imshow(apodized_triangular[:, :, apodized_triangular.shape[2] // 2], cmap=colormap, origin='lower', vmin=apodized_triangular.min(), vmax=apodized_triangular.max())
im_ISM = ax[1].imshow(apodized_ISM[:, :, apodized_ISM.shape[2] // 2], cmap=colormap, origin='lower', vmin=apodized_ISM.min(), vmax=apodized_ISM.max())
im_ISMp = ax[2].imshow(apodized_ISMp[:, :, apodized_ISMp.shape[2] // 2], cmap=colormap, origin='lower', vmin=apodized_ISMp.min(), vmax=apodized_ISMp.max())
# plt.colorbar(im_triangular, ax=ax[0], fraction=0.046, pad=0.04)
# plt.colorbar(im_ISM, ax=ax[1], fraction=0.046, pad=0.04)
# plt.colorbar(im_ISMp, ax=ax[2], fraction=0.046, pad=0.04)
fig.subplots_adjust(left=0, right=1, top=1, bottom=0.12, wspace=0.02)
slider_apodized = utils.wrap_axes3d(
    ax,
    [
    apodized_triangular, 
    apodized_ISM, 
    apodized_ISMp
    ],
    axis='z',
)

utils.save_axes3d(ax, current_dir + f'./Figures/experiments/reconstructed_stack_ACTIN3D.mp4', dpi=300)

nx, ny, nz = apodized_triangular.shape
fig, ax = plt.subplots(
    2, 3,
    gridspec_kw={
        'height_ratios': [nz * 125 / (nx * 41), nx / ny],
        'hspace': 0.025,
        'wspace': 0.02,
    }, 
    figsize=(30, 20)
)
for axis in ax.flat:
    axis.set_axis_off()
for axis in ax[0]:
    axis.set_anchor('S')
for axis in ax[1]:
    axis.set_anchor('N')
ax[0, 0].add_artist(scalebar_axial)
ax[1, 0].add_artist(ScaleBar(**lateral_settings))
for i, volume in enumerate((apodized_triangular, apodized_ISM, apodized_ISMp)):
    axial_slice = volume[:, volume.shape[1] // 2, :].T
    lateral_slice = volume[:, :, volume.shape[2] // 2]
    ax[0, i].imshow(axial_slice, cmap=colormap, origin='upper', aspect=125/41,
                    vmin=axial_slice.min(), vmax=axial_slice.max())
    ax[1, i].imshow(lateral_slice, cmap=colormap, origin='lower',
                    vmin=lateral_slice.min(), vmax=lateral_slice.max())
fig.savefig(current_dir + f"/Figures/experiments/reconstructed_slice_ACTIN3D.png", bbox_inches='tight', pad_inches = 0, dpi=300)