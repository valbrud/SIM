import sys
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib_scalebar.scalebar import ScaleBar

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../.."))
sys.path.append(project_root)
sys.path.append(current_dir)
from PIL import Image
from config.BFPConfigurations import BFPConfiguration
from Illumination import IlluminationPlaneWaves2D
from OpticalSystems import System4f2D
from SSNRCalculator import SSNRSIM2D, SSNRSIM2D4F, SSNRSIMGLS2D
from SIMulator import SIMulator2D
import Reconstructor
from WienerFiltering import filter_true_wiener_sim, filter_self_consistent_wiener_tiling
import hpc_utils
import Apodization
import resolution_measures 
import ShapesGenerator
from windowing import make_mask_cosine_edge2d
plt.rcParams['font.size'] = 50         # Sets default font size
plt.rcParams['axes.titlesize'] = 50     # Title of the axes
plt.rcParams['axes.labelsize'] = 50     # Labels on x and y axes
plt.rcParams['xtick.labelsize'] = 50    # Font size for x-tick labels
plt.rcParams['ytick.labelsize'] = 50    # Font size for y-tick labels
plt.rcParams['legend.fontsize'] = 27    # Font size for legend
plt.rcParams['axes.linewidth'] = 2.0
plt.rcParams['lines.linewidth'] = 2.0

configurations = BFPConfiguration(refraction_index=1.5)

alpha = 2 * np.pi / 5
NA = 1.5 * np.sin(alpha)
N = 617
dx = 1 / (8 * NA) / 1.1
dy = dx
max_r = N//2 * dx
x = np.linspace(-max_r, max_r, N)
y = np.copy(x)
fx = np.linspace(-1 / (2 * dx), 1 / (2 * dx), N)
fy = np.linspace(-1 / (2 * dy), 1 / (2 * dy), N)
fr = fx[N//2:] / (2 * NA)

psf_size = 2 * np.array((max_r, max_r))

optical_system = System4f2D(alpha=alpha, refractive_index=1.5, vectorial=True)
optical_system.compute_psf_and_otf((psf_size, N))

# Reduced-image reconstruction schemes (see ReconstructorFourierDomain2D4F.reconstruct)
SCHEMES = ['3x3', '4x3', '6x4']
SCHEME_COLORS = {'3x3': 'green', '4x3': 'tab:blue', '6x4': 'tab:orange'}
K_CUTOFFS = [0.5, 0.65, 0.8]
K_IMAGES = 0.65                      # k for which the reconstructed images are shown
IMAGE_SCHEMES = ['3x3', '6x4']      # reduced schemes shown as images (next to the ideal 9F)

CROPx = slice(N//2-5, N//2 + 115)
CROPy = slice(N//2 - 30, N//2 + 90)

# The same object (and two noise realisations of it) is used for every k
image_n1 = Image.open('resolution_templates/1951usaf_test_target.jpg').convert('L')
image_n1 = np.array(image_n1, dtype=np.float32)[50:N+50, :N]
mask = make_mask_cosine_edge2d((N, N), 100)
# image_n1 = ShapesGenerator.generate_filaments((N, N), length_density=0.38)
image_n1 -= image_n1.min()
image_n1 /= image_n1.max()
image_n1 *= 10**4 
image_n1 *= mask
image_n2 = np.copy(image_n1)
print('photon_count',np.sum(image_n1)/image_n1.size)
# quit()
# plt.imshow(image_n1, cmap='gray')
# plt.show()

def ssnr_from_frc(frc):
    """
    SSNR of a reconstruction from the FRC between two independent reconstructions:
    FRC = SSNR / (1 + SSNR)   <=>   SSNR = FRC / (1 - FRC),   1 + SSNR = 1 / (1 - FRC).
    Negative FRC values (pure noise) are clipped to 0.
    """
    frc = np.clip(np.real(frc), 0, 1 - 1e-12)
    return frc / (1 - frc)


def wiener_apodized_image(reconstructed_ft, noise_estimator, apodization):
    filtered_ft, _, _ = filter_true_wiener_sim(reconstructed_ft, noise_estimator)
    return hpc_utils.wrapped_ifftn(filtered_ft * apodization.ideal_otf).real


def run_for_k(k, make_images=False):
    """Simulate, reconstruct (9F + 3 reduced schemes) and return SSNR curves (and images) for cut-off k."""
    illumination_3waves3d = configurations.get_2_oblique_s_waves_and_s_normal(
        np.asin(np.sin(alpha) * k), 1, 0, 3, Mt=1
    )
    illumination = IlluminationPlaneWaves2D.init_from_3D(illumination_3waves3d)
    illumination.set_spatial_shifts_diagonally(Mt=3)

    # Fair photon counting: 9F uses Mr*Mt raw images, 4F only Mr + 1. Every 4F raw image gets
    # (Mr*Mt)/(Mr+1) (= 9/4) times the intensity, so both schemes use the same total photon budget.
    photon_factor_4f = illumination.Mr * illumination.Mt / (illumination.Mr + 1)

    # ---- theory: conventional 9F and the three reduced schemes ----
    noise_estimator = SSNRSIMGLS2D(illumination, optical_system, imperfect_phase_shifts=False)
    ssnr_theory_conventional = noise_estimator.ring_average_ssnri()
    noise_estimators_reduced, ssnr_theory_reduced = {}, {}
    for scheme in SCHEMES:
        noise_estimators_reduced[scheme] = SSNRSIM2D4F(illumination, optical_system, imperfect_phase_shifts=False, scheme=scheme)
        # (Mr+1)/(Mr*Mt) = fewer images at equal intensity; times photon_factor_4f = equal photon budget (-> 1)
        ssnr_theory_reduced[scheme] = ((illumination.Mr + 1) / (illumination.Mr * illumination.Mt) * photon_factor_4f
                                       * noise_estimators_reduced[scheme].ring_average_ssnri())

    # ---- simulated data: two independent noise realisations ----
    simulator = SIMulator2D(illumination, optical_system)
    noiseless_images_n1 = simulator.generate_noiseless_sim_images(image_n1)
    noiseless_images_n2 = simulator.generate_noiseless_sim_images(image_n2)
    widefield_n1_noiseless = np.sum(noiseless_images_n1[0], axis=0) / illumination.Mt
    widefield_n2_noiseless = np.sum(noiseless_images_n2[0], axis=0) / illumination.Mt
    # 9F data: all Mr*Mt raw images at the nominal intensity
    noisy_images_n1 = simulator.add_noise(noiseless_images_n1)
    noisy_images_n2 = simulator.add_noise(noiseless_images_n2)

    # 4F data: [widefield, one structured image per rotation], each with photon_factor_4f times the
    # intensity, Poisson noise drawn independently, then scaled back so the signal level is unchanged
    # (the noise variance is thereby reduced by photon_factor_4f).
    def noisy_4f(noiseless_image):
        return np.random.poisson(photon_factor_4f * noiseless_image) / photon_factor_4f
    noisy_images_reduced1 = [noisy_4f(widefield_n1_noiseless)]
    noisy_images_reduced2 = [noisy_4f(widefield_n2_noiseless)]
    for r in range(illumination.Mr):
        noisy_images_reduced1.append(noisy_4f(noiseless_images_n1[r][0]))
        noisy_images_reduced2.append(noisy_4f(noiseless_images_n2[r][0]))

    # ---- reconstructions and numerical SSNR ----
    reconstructor_conventional = Reconstructor.ReconstructorFourierDomain2D(
        illumination, optical_system, effective_kernels=noise_estimator.effective_kernels_ft, return_ft=True, unitary=True)
    reconstructor_reduced = Reconstructor.ReconstructorFourierDomain2D4F(
        illumination, optical_system, return_ft=True, unitary=True)

    reconstructed_conventional_ft1 = reconstructor_conventional.reconstruct(noisy_images_n1)
    reconstructed_conventional_ft2 = reconstructor_conventional.reconstruct(noisy_images_n2)
    _, frc_conventional = resolution_measures.frc(
        reconstructed_conventional_ft1, reconstructed_conventional_ft2, is_fourier=True, num_bins=N//2 + 1)

    result = {
        'ssnr_numerical': {'9F': ssnr_from_frc(frc_conventional)},
        'ssnr_theory_conventional': ssnr_theory_conventional,
        'ssnr_theory_reduced': ssnr_theory_reduced,
        'images': {},
    }
    reconstructed_reduced_ft1 = {}
    for scheme in SCHEMES:
        reconstructed_reduced_ft1[scheme] = reconstructor_reduced.reconstruct(noisy_images_reduced1, scheme=scheme)
        reconstructed_ft2 = reconstructor_reduced.reconstruct(noisy_images_reduced2, scheme=scheme)
        _, frc_reduced = resolution_measures.frc(
            reconstructed_reduced_ft1[scheme], reconstructed_ft2, is_fourier=True, num_bins=N//2 + 1)
        result['ssnr_numerical'][scheme] = ssnr_from_frc(frc_reduced)

    # ---- Wiener filtering + apodization for the images ----
    if make_images:
        apodization = Apodization.AutocorrelationApodizationSIM2D(optical_system, illumination)
        result['images']['9F (ideal)'] = wiener_apodized_image(reconstructed_conventional_ft1, noise_estimator, apodization)
        for scheme in IMAGE_SCHEMES:
            result['images'][f'4F {scheme}'] = wiener_apodized_image(
                reconstructed_reduced_ft1[scheme], noise_estimators_reduced[scheme], apodization)
    return result


results = {k: run_for_k(k, make_images=(k == K_IMAGES)) for k in K_CUTOFFS}

# ------------------------------------------------------------------ figure: 3 x 3
fig, axes = plt.subplots(3, 3, figsize=(30, 30),)

# row 1: numerical SSNR for each k
for ax, k in zip(axes[0], K_CUTOFFS):
    ssnr = results[k]['ssnr_numerical']
    ax.plot(fr, 1 + ssnr['9F'], color='black', label='9F')
    for scheme in SCHEMES:
        if scheme != '4x3':
            ax.plot(fr, 1 + ssnr[scheme], color=SCHEME_COLORS[scheme], label=f'4F {scheme}')
    ax.set_yscale('log')
    ax.set_xlim(0, 1 + k)
    ax.set_ylim(bottom=1, top=10**6)
    ax.set_xlabel('$f_r [2NA/\\lambda]$')
    if ax is axes[0, 0]:
        ax.set_ylabel('1 + SSNR')
    ax.legend()

# row 2: theoretical SSNR ratio 9F / 4F for each k
for ax, k in zip(axes[1], K_CUTOFFS):
    for scheme in SCHEMES:
        ax.plot(fr, results[k]['ssnr_theory_conventional'] / results[k]['ssnr_theory_reduced'][scheme],
                color=SCHEME_COLORS[scheme], label=f'4F {scheme}')
    ax.set_xlim(0, (1+k)*0.95)
    peak = max(np.amax((results[k]['ssnr_theory_conventional'] / results[k]['ssnr_theory_reduced'][scheme])[:-150]) for scheme in SCHEMES)
    ax.set_ylim(bottom=0, top=peak / 0.8)
    ax.set_xlabel('$f_r [2NA/\\lambda]$')
    if ax is axes[1, 0]:
        ax.set_ylabel(r'$SSNR_{9F}/SSNR_{4F}$')
    ax.legend()

# row 3: reconstructed images for k = K_IMAGES
for i, (ax, (name, image)) in enumerate(zip(axes[2], results[K_IMAGES]['images'].items())):
    ax.imshow(image[CROPx, CROPy], cmap='inferno', vmin=np.min(image[CROPx, CROPy]), vmax=np.max(image[CROPx, CROPy]))
    ax.set_axis_off()
    if i == 0:
        ax.add_artist(ScaleBar(dx=dx * 488, units='nm', length_fraction=0.3, location='lower left',
                               color='white', box_alpha=0, label_loc='top', font_properties={'size': 30}))

for ax in axes[:2].flat:
    ax.set_xticks([0.0, 0.5, 1.0, 1.5], ['0.0', '0.5', '1.0', '1.5'])

for ax, title in zip(axes.flat, 'abcdefghi'):
    ax.set_title(title)

fig.tight_layout(w_pad=0.5)
fig.savefig(current_dir + "/Figures/simulations/ssnr_4f_schemes_overview.png", dpi=300, bbox_inches='tight', pad_inches=0.05)
plt.show()