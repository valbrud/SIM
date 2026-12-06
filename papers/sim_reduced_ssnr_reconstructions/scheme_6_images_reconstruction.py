import sys
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib_scalebar.scalebar import ScaleBar

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../.."))
sys.path.append(project_root)
sys.path.append(current_dir)

from kernels import psf_kernel2d

from config.BFPConfigurations import BFPConfiguration
from Illumination import IlluminationPlaneWaves2D
from OpticalSystems import System4f2D
import utils
from SSNRCalculator import SSNRSIM2D, SSNRSIMGLS2D, SSNRSIM2D6F
import copy

from SIMulator import SIMulator2D
import copy
import ShapesGenerator
import Reconstructor
from WienerFiltering import filter_true_wiener_sim, filter_self_consistent_wiener_tiling
import hpc_utils
import Apodization
import resolution_measures
from windowing import make_mask_cosine_edge2d
from PIL import Image

plt.rcParams['font.size'] = 50
plt.rcParams['axes.titlesize'] = 50
plt.rcParams['axes.labelsize'] = 50
plt.rcParams['xtick.labelsize'] = 50
plt.rcParams['ytick.labelsize'] = 50
plt.rcParams['legend.fontsize'] = 27
plt.rcParams['axes.linewidth'] = 2.0
plt.rcParams['lines.linewidth'] = 2.0

configurations = BFPConfiguration(refraction_index=1.5)

alpha = 2 * np.pi / 5
NA = 1.5 * np.sin(alpha)
N = 617
dx = 1 / (8 * NA) 
dy = dx
max_r = N//2 * dx
x = np.linspace(-max_r, max_r, N)
y = np.copy(x)
print(x)
fx = np.linspace(-1 / (2 * dx), 1 / (2 * dx), N)
fy = np.linspace(-1 / (2 * dy), 1 / (2 * dy), N)
fr = fx[N//2:] / (2 * NA)

psf_size = 2 * np.array((max_r, max_r))

k = 0.65
optical_system = System4f2D(alpha=alpha, refractive_index=1.5, vectorial=True)
optical_system.compute_psf_and_otf((psf_size, N))
illumination_3waves3d = configurations.get_2_oblique_s_waves_and_s_normal(
    np.asin(np.sin(alpha) * k), 1, 0, 3, Mt=1
)
illumination = IlluminationPlaneWaves2D.init_from_3D(
    illumination_3waves3d
)
illumination.set_spatial_shifts_diagonally(Mt=3)

noise_estimator = SSNRSIM2D(illumination, optical_system, imperfect_phase_shifts=False)
ssnr_conventional = noise_estimator.ring_average_ssnri()

noise_estimator_reduced = SSNRSIM2D6F(illumination, optical_system, imperfect_phase_shifts=False)
ssnr_reduced = noise_estimator_reduced.ring_average_ssnri()
# plt.imshow(np.log1p(10**5 *np.abs(noise_estimator_reduced.dj)), extent=(fx[0] / (2*NA), fx[-1] / (2*NA), fy[0] / (2*NA), fy[-1] / (2*NA)))
# plt.show()
# fig, ax = plt.subplots(1, 2, figsize=(10, 8))
# ax[0].plot(fr, ssnr_conventional, label='conventional')
# ax[0].plot(fr, ssnr_reduced, label='reduced')
# ax[0].legend()
# ax[0].set_xlim(0, 1.5)
# ax[1].plot(fr, ssnr_conventional / ssnr_reduced, label='advantage')
# ax[1].set_xlim(0, 1.5)
# ax[1].legend()
# plt.show()

# image = ShapesGenerator.generate_random_lines(
#     image_size=psf_size,
#     point_number=N,
#     line_width=0.4,
#     num_lines=100,
#     intensity=10**3
# )
scalebar = ScaleBar(
    dx= dx*488,        
    units='nm',        
    length_fraction=0.3,
    location='lower left',
    color='white',
    box_alpha=0,       
    label_loc='top',
    font_properties={'size': 30}
    )

# image_n1 = ShapesGenerator.generate_random_lines(psf_size, N, 0.1, 300, 2*10**4, generate_default=True)
# np.save(current_dir + f"/Figures/simulations/line_object.npy", image_n1)
mask = make_mask_cosine_edge2d((N, N), 50)
image_n1 = Image.open('resolution_templates/1951usaf_test_target.jpg').convert('L')
image_n1 = np.array(image_n1, dtype=np.float32)[50:50+N, :N]
image_n1 -= image_n1.min()
image_n1 /= image_n1.max()
image_n1 *= 10**4 
image_n1 *= mask
# image = np.array(Image.open(project_root + f"/resolution_templates/1951usaf_test_target.jpg").convert('L'), dtype=np.float32) 
# image -= np.min(image)
# image /= np.max(image)
# Nmax = 20000
# image *= Nmax

# image_n1 = np.zeros((N, N), dtype=np.float32)
# image_n1[:image.shape[0], :image.shape[1]] = image

# plt.imshow(image_n1)
# plt.show()
image_n2 = np.copy(image_n1)
print(np.average(image_n1))
# fig, ax = plt.subplots()
# ax.imshow(image_n1)
# ax.set_axis_off()
# ax.add_artist(scalebar)
# # fig.savefig(current_dir + f"/Figures/simulations/line_object.png", bbox_inches='tight', pad_inches=0.01)
# plt.show()


# exit()

simulator = SIMulator2D(illumination, optical_system)
illumination_reduced = copy.deepcopy(illumination)
phase_matrix_reduced = {}
for r in range(illumination.Mr):
    for n in range(2):
        phase_matrix_reduced[(r, n, (0, 0))] = 1 
        phase_matrix_reduced[(r, n, (2, 0))] = np.exp(1j * n * np.pi)
        phase_matrix_reduced[(r, n, (-2, 0))] = np.exp(1j * n * np.pi)
illumination_reduced.phase_matrix = phase_matrix_reduced

simulator_reduced = SIMulator2D(illumination_reduced, optical_system)

noiseless_images_conventional = simulator.generate_noiseless_sim_images(image_n1)

noisy_images_n1 = simulator.add_noise(noiseless_images_conventional)
noisy_images_n2 = simulator.add_noise(noiseless_images_conventional)

reconstructor_conventional = Reconstructor.ReconstructorFourierDomain2D(illumination, optical_system, effective_kernels=noise_estimator.effective_kernels_ft, return_ft=True, unitary=True)
reconstructor_reduced = Reconstructor.ReconstructorFourierDomain2D6F(illumination_reduced, optical_system, return_ft=True, unitary=True)

noiseless_images_reduced = simulator_reduced.generate_noiseless_sim_images(image_n1)
noisy_images_reduced_n1 = simulator_reduced.add_noise(noiseless_images_reduced)
noisy_images_reduced_n2 = simulator_reduced.add_noise(noiseless_images_reduced)
reconstructed_conventional_ft1 = reconstructor_conventional.reconstruct(noisy_images_n1)
reconstructed_reduced_ft1 = reconstructor_reduced.reconstruct(noisy_images_reduced_n1)
reconstructed_conventional_ft2 = reconstructor_conventional.reconstruct(noisy_images_n2)
reconstructed_reduced_ft2 = reconstructor_reduced.reconstruct(noisy_images_reduced_n2)
# plt.imshow(np.log1p(np.abs(reconstructed_conventional_ft1)))
# plt.show()
# plt.imshow(np.log1p(np.abs(reconstructed_reduced_ft1)))
# plt.show()

# filtered_conventional_ft1, _, _ = filter_self_consistent_wiener_tiling(reconstructed_conventional_ft1, noise_estimator)
# filtered_reduced_ft1, _, _ = filter_self_consistent_wiener_tiling(reconstructed_reduced_ft1, noise_estimator_reduced)

# apodization_mask = Apodization.AutocorrelationApodizationSIM2D(optical_system, illumination).ideal_otf
# apodized_conventional = hpc_utils.wrapped_ifftn(filtered_conventional_ft1 * apodization_mask)
# apodized_reduced = hpc_utils.wrapped_ifftn(filtered_reduced_ft1 * apodization_mask)

# fig, ax = plt.subplots(1, 2, figsize=(10, 8))
# ax[0].imshow(apodized_conventional.real)
# ax[0].set_title('Filtered Conventional FT1')
# ax[1].imshow(apodized_reduced.real)
# ax[1].set_title('Filtered Reduced FT1')
# plt.show()

def ssnr_from_frc(frc):
    """
    SSNR of ONE reconstruction from the FRC between two independent reconstructions:
        FRC = SSNR / (1 + SSNR)  <=>  SSNR = FRC / (1 - FRC),  1 + SSNR = 1 / (1 - FRC).
    Negative FRC values (pure noise) are clipped to 0.
    """
    frc = np.clip(np.real(frc), 0, 1 - 1e-12)
    return frc / (1 - frc)



apodization = Apodization.AutocorrelationApodizationSIM2D(optical_system, illumination)
filtered_reduced_ft1, _, _ = filter_true_wiener_sim(reconstructed_reduced_ft1, noise_estimator_reduced)
filtered_reduced_ft2, _, _ = filter_true_wiener_sim(reconstructed_reduced_ft2, noise_estimator_reduced)
filtered_conventional_ft1, _, _ = filter_true_wiener_sim(reconstructed_conventional_ft1, noise_estimator)
filtered_conventional_ft2, _, _ = filter_true_wiener_sim(reconstructed_conventional_ft2, noise_estimator)
image_reduced = hpc_utils.wrapped_ifftn(filtered_reduced_ft1 * apodization.ideal_otf).real

_, frc_conventional = resolution_measures.frc(filtered_conventional_ft1 * apodization.ideal_otf, filtered_conventional_ft2 * apodization.ideal_otf, is_fourier=True, num_bins=N//2 +1)
_, frc_reduced = resolution_measures.frc(filtered_reduced_ft1 * apodization.ideal_otf, filtered_reduced_ft2 * apodization.ideal_otf, is_fourier=True, num_bins=N//2 + 1)

ssnr_numerical_conventional = ssnr_from_frc(frc_conventional)
ssnr_numerical_reduced = ssnr_from_frc(frc_reduced)


CROPx = slice(N//2-5, N//2 + 115)
CROPy = slice(N//2 - 30, N//2 + 90)

fig, axes = plt.subplots(1, 3, figsize=(30, 10))

# 1) numerical SSNR: 9F (unitary) vs 6F
ax = axes[0]
ax.plot(fr, 1 + ssnr_numerical_conventional, color='black', label='9F')
ax.plot(fr, 1 + ssnr_numerical_reduced, color='red', label='6F')
ax.set_yscale('log')
ax.set_xlim(0, 1 + k)
ax.set_ylim(bottom=1, top=10**6)
ax.set_xlabel('$f_r [2NA/\\lambda]$')
ax.set_ylabel('1 + SSNR')
ax.legend()

ax = axes[1]
ssnr_ratio = ssnr_conventional / ssnr_reduced
ax.plot(fr, ssnr_ratio, color='black', label='6F theory')
ax.plot(fr, ssnr_numerical_conventional / np.maximum(ssnr_numerical_reduced, 1e-12),
        color='red', label='6F numerics')
ax.set_xlim(0, (1 + k) * 0.95)
ax.set_ylim(bottom=0, top=np.amax(ssnr_ratio[:-150]) / 0.8)
ax.set_xlabel('$f_r [2NA/\\lambda]$')
ax.set_ylabel(r'$SSNR_{9F}/SSNR_{6F}$')
ax.legend()

# 3) 6F reconstruction
ax = axes[2]
ax.imshow(image_reduced[CROPx, CROPy], cmap='inferno',
          vmin=np.min(image_reduced[CROPx, CROPy]), vmax=np.max(image_reduced[CROPx, CROPy]))
ax.set_anchor('W')
ax.set_axis_off()
ax.add_artist(scalebar)

for ax in axes[:2]:
    ax.set_xticks([0.0, 0.5, 1.0, 1.5], ['0.0', '0.5', '1.0', '1.5'])
    ax.set_box_aspect(1)
    ax.set_anchor('E')

for ax, title in zip(axes, 'abc'):
    ax.set_title(title)

fig.tight_layout(w_pad=0.5)
fig.savefig(current_dir + f"/Figures/simulations/ssnr_6f_overview.png", dpi=300, bbox_inches='tight', pad_inches=0.05)
plt.show()