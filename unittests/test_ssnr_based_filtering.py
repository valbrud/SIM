import os.path
import sys
print(__file__)
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.append(project_root)
sys.path.append(current_dir)

import numpy as np
import scipy.signal

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import axes3d

import WienerFiltering
import hpc_utils
from config.BFPConfigurations import *
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import time
import skimage
from matplotlib.widgets import Slider
from matplotlib.animation import FuncAnimation
from matplotlib import colors
from SSNRCalculator import SSNRSIM3D, SSNRSIM2D
from OpticalSystems import System4f3D, System4f2D
from Reconstructor import ReconstructorFourierDomain2D
from Illumination import IlluminationPlaneWaves2D
import ShapesGenerator
import SIMulator
from windowing import make_mask_cosine_edge3d
configurations = BFPConfiguration()


class TestWiener(unittest.TestCase):
    def test_model_object(self):
        theta = np.pi/4
        alpha = np.pi/4
        r = np.sin(theta) / np.sin(alpha)
        NA = np.sin(alpha)
        max_r = 4
        max_z = 4
        N = 100
        psf_size = 2 * np.array((max_r, max_r, max_z))
        x = np.linspace(-max_r, max_r, N)
        y = np.copy(x)
        z = np.linspace(-max_r, max_z, N)

        fx = np.linspace(-N / (4 * max_r), N / (4 * max_r), N)
        fy = np.copy(fx)
        fz = np.linspace(-N / (4 * max_r), N / (4 * max_r), N)
        image = np.zeros((N, N, N))

        X, Y, Z = np.meshgrid(x, y, z)
        R = (X**2 + Y**2 + Z**2)**0.5
        # image[R < max_r//2] = 1000
        image = ShapesGenerator.generate_random_spherical_particles(psf_size, N, r = 0.5,  N=100)
        image_ft = hpc_utils.wrapped_fftn(image)
        # plt.imshow(image[:, :, N//2])
        # plt.show()
        # plt.imshow(np.abs(image_ft[:, :, N//2]))
        # plt.show()
        arg = N // 2
        print(fz[arg])

        two_NA_fx = fx / (2 * NA)
        two_NA_fy = fy / (2 * NA)
        two_NA_fz = fz / (1 - np.cos(alpha))

        optical_system = System4f3D(alpha=alpha)
        optical_system.compute_psf_and_otf((psf_size, N),
                                           apodization_function="Sine")
        image_blurred = scipy.signal.convolve(image, optical_system.psf, mode='same')
        image_blurred = np.random.poisson(image_blurred)
        # plt.imshow(image_blurred[:, :, N//2])
        # plt.show()

        illumination_s_polarized = configurations.get_4_oblique_s_waves_and_circular_normal(theta, 1, 1, Mt=32)
        illumination_circular = configurations.get_4_circular_oblique_waves_and_circular_normal(theta, 1 / 2 ** 0.5, 1, Mt=64)
        illumination_seven_waves = configurations.get_6_oblique_s_waves_and_circular_normal(theta, 1, 1, Mt=64)
        illumination_3waves = configurations.get_2_oblique_s_waves_and_s_normal(theta, 1, 1, 3, Mt=1)
        illumination_widefield = configurations.get_widefield()

        noise_estimator = SSNRSIM3D(illumination_3waves, optical_system)
        noise_estimator_widefield = SSNRSIM3D(illumination_widefield, optical_system)
        noise_estimator.ssnri
        noise_estimator_widefield.ssnri

        # plt.imshow(np.abs(np.log10(1 + 10 ** 4 * noise_estimator.ssnri[:, :, N//2])))
        # plt.show()
        filtered_ft, wj, ssnr = WienerFiltering.filter_true_wiener_sim(image_ft, noise_estimator)
        widefield_ft, wjw, ssnrw = WienerFiltering.filter_true_wiener_sim(image_ft, noise_estimator_widefield)
        image_filtered = np.abs(hpc_utils.wrapped_ifftn(filtered_ft))
        widefield_benchmark = np.abs(hpc_utils.wrapped_ifftn(widefield_ft))
        wjr = hpc_utils.wrapped_ifftn(wj)
        wjr /= np.amax(wjr)

        Fx, Fy = np.meshgrid(fx, fy)
        fig = plt.figure(figsize=(15, 9), constrained_layout=True)
        plt.subplots_adjust(left=0.1,
                            bottom=0.1,
                            right=0.9,
                            top=0.9,
                            wspace=0.4,
                            hspace=0.4)
        ax1 = fig.add_subplot(221)
        ax2 = fig.add_subplot(222)
        ax3 = fig.add_subplot(223)
        ax4 = fig.add_subplot(224)

        ax1.set_title("Object", fontsize=25, pad=15)
        ax1.tick_params(labelsize=20)

        ax2.set_title("Blurred", fontsize=25)
        ax2.tick_params(labelsize=20)

        ax3.set_title("Wiener widefield", fontsize=25, pad=15)
        ax3.tick_params(labelsize=20)

        ax4.set_title("Wiener SIM", fontsize=25, pad=15)
        ax4.tick_params(labelsize=20)

        im1 = ax1.imshow(image[:, :, int(N//2)], vmin=0)
        # plt.colorbar(im1)

        im2 = ax2.imshow(np.abs(image_blurred[:, :, int(N//2)]), vmin=0)
        # plt.colorbar(im2)

        im3 = ax3.imshow(widefield_benchmark[:, :, int(N//2)], vmin=0)

        im4 = ax4.imshow(image_filtered[:, :, int(N//2)], vmin=0)


        def update1(val):
            ax1.clear()
            ax2.clear()
            ax3.clear()
            ax4.clear()

            ax1.set_title("Object", fontsize=25, pad=15)
            ax2.set_title("Blurred", fontsize=25)
            ax3.set_title("Wiener widefield", fontsize=25, pad=15)
            ax4.set_title("Wiener SIM", fontsize=25, pad=15)

            im1 = ax1.imshow(image[:, :, int(val)], vmin=0)
            im2 = ax2.imshow(np.abs(image_blurred[:, :, int(val)]), vmin=0)
            im3 = ax3.imshow(widefield_benchmark[:, :, int(val)], vmin=0)
            im4 = ax4.imshow(image_filtered[:, :, int(val)], vmin=0)

        slider_loc = plt.axes((0.2, 0.0, 0.3, 0.03))  # slider location and size
        slider_ssnr = Slider(slider_loc, 'fz', 0, N-1)  # slider properties
        slider_ssnr.on_changed(update1)

        ax1.legend(fontsize=15)
        ax2.legend(fontsize=15)
        # fig.savefig(f'{path_to_figures}comparison_of_3d_SIM_modalities_fz={:.2f}_r_={:.2f}.png'.format(two_NA_fz[arg], r))
        # fig.savefig(f'{path_to_figures}square_sim_anisotropies_fz={:.2f}_r_={:.2f}.png'.format(two_NA_fz[arg], r))
        plt.show()

    def test_wj_real_space(self):
        theta = np.pi/4
        alpha = np.pi/4
        r = np.sin(theta) / np.sin(alpha)
        NA = np.sin(alpha)
        max_r = 4
        max_z = 4
        N = 100
        psf_size = 2 * np.array((max_r, max_r, max_z))
        x = np.linspace(-max_r, max_r, N)
        y = np.copy(x)
        z = np.linspace(-max_r, max_z, N)

        fx = np.linspace(-N / (4 * max_r), N / (4 * max_r), N)
        fy = np.copy(fx)
        fz = np.linspace(-N / (4 * max_r), N / (4 * max_r), N)
        image = np.zeros((N, N, N))

        X, Y, Z = np.meshgrid(x, y, z)
        R = (X**2 + Y**2 + Z**2)**0.5
        # image[R < max_r//2] = 1000
        image = ShapesGenerator.generate_random_spherical_particles(psf_size, N, r = 0.5,  N=100, I=1000)
        image_ft = hpc_utils.wrapped_fftn(image)
        # plt.imshow(image[:, :, N//2])
        # plt.show()
        # plt.imshow(np.abs(image_ft[:, :, N//2]))
        # plt.show()
        arg = N // 2
        print(fz[arg])

        two_NA_fx = fx / (2 * NA)
        two_NA_fy = fy / (2 * NA)
        two_NA_fz = fz / (1 - np.cos(alpha))

        optical_system = System4f3D(alpha=alpha)
        optical_system.compute_psf_and_otf((psf_size, N),
                                           apodization_function="Sine")
        image_blurred = scipy.signal.convolve(image, optical_system.psf, mode='same')
        image_blurred = np.random.poisson(image_blurred)
        # plt.imshow(image_blurred[:, :, N//2])
        # plt.show()

        illumination_s_polarized = configurations.get_4_oblique_s_waves_and_circular_normal(theta, 1, 1, Mt=32)
        illumination_circular = configurations.get_4_circular_oblique_waves_and_circular_normal(theta, 1 / 2 ** 0.5, 1, Mt=64)
        illumination_seven_waves = configurations.get_6_oblique_s_waves_and_circular_normal(theta, 1, 1, Mt=64)
        illumination_3waves = configurations.get_2_oblique_s_waves_and_s_normal(theta, 1, 1, 3, Mt=1)
        illumination_widefield = configurations.get_widefield()

        noise_estimator = SSNRSIM3D(illumination_3waves, optical_system, readout_noise_variance=1)
        noise_estimator_widefield = SSNRSIM3D(illumination_widefield, optical_system, readout_noise_variance=1)
        noise_estimator.ssnri
        noise_estimator_widefield.ssnri

        # plt.imshow(np.abs(np.log10(1 + 10 ** 4 * noise_estimator.ssnri[:, :, N//2])))
        # plt.show()
        filtered_ft, wj, ssnr = WienerFiltering.filter_true_wiener_sim(image_ft, noise_estimator)
        widefield_ft, wjw, ssnrw = WienerFiltering.filter_true_wiener_sim(image_ft, noise_estimator_widefield)
        image_filtered = np.abs(hpc_utils.wrapped_ifftn(filtered_ft))
        widefield_benchmark = np.abs(hpc_utils.wrapped_ifftn(widefield_ft))

        wjr = hpc_utils.wrapped_ifftn(wj)
        wjrw = hpc_utils.wrapped_ifftn(wjw)
        # plt.imshow(np.abs(wjr - wjrw)[:, :, N//2])
        # plt.show()
        Fx, Fy = np.meshgrid(fx, fy)
        fig = plt.figure(figsize=(15, 9), constrained_layout=True)
        plt.subplots_adjust(left=0.1,
                            bottom=0.1,
                            right=0.9,
                            top=0.9,
                            wspace=0.4,
                            hspace=0.4)
        ax1 = fig.add_subplot(221)
        ax2 = fig.add_subplot(222)
        ax3 = fig.add_subplot(223)
        ax4 = fig.add_subplot(224)

        ax1.set_title("Widefield Fourier", fontsize=25, pad=15)
        ax1.tick_params(labelsize=20)

        ax2.set_title("Widefield Real", fontsize=25)
        ax2.tick_params(labelsize=20)

        ax3.set_title("SIM Fourier", fontsize=25, pad=15)
        ax3.tick_params(labelsize=20)

        ax4.set_title("SIM Real", fontsize=25, pad=15)
        ax4.tick_params(labelsize=20)

        mp = 10**4
        im1 = ax1.imshow(np.log10(1 + mp * wjw[:, :, int(N//2)]), vmin=0)
        im2 = ax2.imshow(np.real(wjrw[:, :, int(N//2)]))
        im3 = ax3.imshow(np.log10(1 + mp * wj[:, :, int(N//2)]), vmin=0)
        im4 = ax4.imshow(np.real(wjr[:, :, int(N//2)]))


        def update1(val):
            ax1.clear()
            ax2.clear()
            ax3.clear()
            ax4.clear()

            ax1.set_title("Widefield Fourier", fontsize=25, pad=15)
            ax2.set_title("Widefield Real", fontsize=25, pad=15)
            ax3.set_title("SIM Fourier", fontsize=25, pad=15)
            ax4.set_title("SIM Real", fontsize=25, pad=15)

            im1 = ax1.imshow(np.log10(1 + mp * wjw[:, :, int(val)]), vmin=0)
            im2 = ax2.imshow(np.real(wjrw[:, :, int(val)]))
            im3 = ax3.imshow(np.log10(1 + mp * wj[:, :, int(val)]), vmin=0)
            im4 = ax4.imshow(np.real(wjr[:, :, int(val)]))

        slider_loc = plt.axes((0.2, 0.0, 0.3, 0.03))  # slider location and size
        slider_ssnr = Slider(slider_loc, 'fz', 0, N-1)  # slider properties
        slider_ssnr.on_changed(update1)

        ax1.legend(fontsize=15)
        ax2.legend(fontsize=15)
        # fig.savefig(f'{path_to_figures}comparison_of_3d_SIM_modalities_fz={:.2f}_r_={:.2f}.png'.format(two_NA_fz[arg], r))
        # fig.savefig(f'{path_to_figures}square_sim_anisotropies_fz={:.2f}_r_={:.2f}.png'.format(two_NA_fz[arg], r))
        plt.show()


    def test_tj_real_space(self):
        theta = np.pi/4
        alpha = np.pi/4
        r = np.sin(theta) / np.sin(alpha)
        NA = np.sin(alpha)
        max_r = 4
        max_z = 4
        N = 100
        psf_size = 2 * np.array((max_r, max_r, max_z))
        dx = 2 * max_r / N
        dy = 2 * max_r / N
        dz = 2 * max_z / N
        dV = dx * dy * dz
        x = np.linspace(-max_r, max_r, N)
        y = np.copy(x)
        z = np.linspace(-max_r, max_z, N)

        fx = np.linspace(-N / (4 * max_r), N / (4 * max_r), N)
        fy = np.copy(fx)
        fz = np.linspace(-N / (4 * max_r), N / (4 * max_r), N)
        image = np.zeros((N, N, N))

        X, Y, Z = np.meshgrid(x, y, z)
        R = (X**2 + Y**2 + Z**2)**0.5
        # image[R < max_r//2] = 1000
        image = ShapesGenerator.generate_random_spherical_particles(psf_size, N, r=0.1,  N=500, I=100)
        image_ft = hpc_utils.wrapped_fftn(image)
        # plt.imshow(image[:, :, N//2])
        # plt.show()
        # plt.imshow(np.abs(image_ft[:, :, N//2]))
        # plt.show()
        arg = N // 2
        print(fz[arg])

        two_NA_fx = fx / (2 * NA)
        two_NA_fy = fy / (2 * NA)
        two_NA_fz = fz / (1 - np.cos(alpha))

        optical_system = System4f3D(alpha=alpha)
        optical_system.compute_psf_and_otf((psf_size, N),
                                           apodization_function="Sine")
        image_blurred = scipy.signal.convolve(image, optical_system.psf, mode='same')
        image_blurred = np.random.poisson(image_blurred)
        # plt.imshow(image_blurred[:, :, N//2])
        # plt.show()

        illumination_s_polarized = configurations.get_4_oblique_s_waves_and_circular_normal(theta, 1, 1, Mt=32)
        illumination_circular = configurations.get_4_circular_oblique_waves_and_circular_normal(theta, 1 / 2 ** 0.5, 1, Mt=64)
        illumination_seven_waves = configurations.get_6_oblique_s_waves_and_circular_normal(theta, 1, 1, Mt=64)
        illumination_3waves = configurations.get_2_oblique_s_waves_and_s_normal(theta, 1, 1, 3, Mt=1)
        illumination_widefield = configurations.get_widefield()

        noise_estimator = SSNRSIM3D(illumination_s_polarized, optical_system)
        noise_estimator_widefield = SSNRSIM3D(illumination_widefield, optical_system)
        noise_estimator.ssnri
        noise_estimator_widefield.ssnri

        # plt.imshow(np.abs(np.log10(1 + 10 ** 4 * noise_estimator.ssnri[:, :, N//2])))
        # plt.show()
        filtered_ft, wj, ssnr = WienerFiltering.filter_true_wiener_sim(image_ft, noise_estimator)
        widefield_ft, wjw, ssnrw = WienerFiltering.filter_true_wiener_sim(image_ft, noise_estimator_widefield)

        filtered_image = np.abs(hpc_utils.wrapped_ifftn(filtered_ft))
        widefield_filtered_image = np.abs(hpc_utils.wrapped_ifftn(widefield_ft))

        Fx, Fy = np.meshgrid(fx, fy)
        fig = plt.figure(figsize=(15, 9), constrained_layout=True)
        plt.subplots_adjust(left=0.1,
                            bottom=0.1,
                            right=0.9,
                            top=0.9,
                            wspace=0.4,
                            hspace=0.4)
        ax1 = fig.add_subplot(221)
        ax2 = fig.add_subplot(222)
        ax3 = fig.add_subplot(223)
        ax4 = fig.add_subplot(224)

        ax1.set_title("Widefield Fourier", fontsize=25, pad=15)
        ax1.tick_params(labelsize=20)

        ax2.set_title("Widefield Real", fontsize=25)
        ax2.tick_params(labelsize=20)

        ax3.set_title("SIM Fourier", fontsize=25, pad=15)
        ax3.tick_params(labelsize=20)

        ax4.set_title("SIM Real", fontsize=25, pad=15)
        ax4.tick_params(labelsize=20)

        mp = 10**4
        im1 = ax1.imshow(np.log10(1 + np.abs(widefield_ft[:, :, int(N//2)])), vmin=0)
        im2 = ax2.imshow(np.real(widefield_filtered_image[:, :, int(N//2)]))
        im3 = ax3.imshow(np.log10(1 + np.abs(filtered_ft[:, :, int(N//2)])), vmin=0)
        im4 = ax4.imshow(np.real(filtered_image[:, :, int(N//2)]))


        def update1(val):
            ax1.clear()
            ax2.clear()
            ax3.clear()
            ax4.clear()

            ax1.set_title("Widefield Fourier", fontsize=25, pad=15)
            ax2.set_title("Widefield Real", fontsize=25, pad=15)
            ax3.set_title("SIM Fourier", fontsize=25, pad=15)
            ax4.set_title("SIM Real", fontsize=25, pad=15)

            im1 = ax1.imshow(np.log10(1 + np.abs(widefield_ft[:, :, int(val)])), vmin=0)
            im2 = ax2.imshow(np.real(widefield_filtered_image[:, :, int(val)]))
            im3 = ax3.imshow(np.log10(1 + np.abs(filtered_ft[:, :, int(val)])), vmin=0)
            im4 = ax4.imshow(np.real(filtered_image[:, :, int(val)]))

        slider_loc = plt.axes((0.2, 0.0, 0.3, 0.03))  # slider location and size
        slider_ssnr = Slider(slider_loc, 'fz', 0, N-1)  # slider properties
        slider_ssnr.on_changed(update1)

        ax1.legend(fontsize=15)
        ax2.legend(fontsize=15)
        # fig.savefig(f'{path_to_figures}comparison_of_3d_SIM_modalities_fz={:.2f}_r_={:.2f}.png'.format(two_NA_fz[arg], r))
        # fig.savefig(f'{path_to_figures}square_sim_anisotropies_fz={:.2f}_r_={:.2f}.png'.format(two_NA_fz[arg], r))
        plt.show()

    def test_different_illuminations(self):
        theta = np.pi/4
        alpha = np.pi/4
        r = np.sin(theta) / np.sin(alpha)
        NA = np.sin(alpha)
        max_r = 4
        max_z = 4
        N = 50
        psf_size = 2 * np.array((max_r, max_r, max_z))
        dx = 2 * max_r / N
        dy = 2 * max_r / N
        dz = 2 * max_z / N
        dV = dx * dy * dz
        x = np.linspace(-max_r, max_r, N)
        y = np.copy(x)
        z = np.linspace(-max_r, max_z, N)

        fx = np.linspace(-N / (4 * max_r), N / (4 * max_r), N)
        fy = np.copy(fx)
        fz = np.linspace(-N / (4 * max_r), N / (4 * max_r), N)
        image = np.zeros((N, N, N))

        X, Y, Z = np.meshgrid(x, y, z)
        R = (X**2 + Y**2 + Z**2)**0.5
        # image[R < max_r//2] = 1000
        # image = ShapesGenerator.generate_random_spherical_particles(psf_size, N, r= 0.1,  N=1000, I=200)
        image = ShapesGenerator.generate_sphere_slices(psf_size, N, r= 0.1,  N=100, I=200000)
        image_ft = hpc_utils.wrapped_fftn(image)
        # plt.imshow(image[:, :, N//2])
        # plt.show()
        # plt.imshow(np.abs(image_ft[:, :, N//2]))
        # plt.show()
        arg = N // 2
        print(fz[arg])

        two_NA_fx = fx / (2 * NA)
        two_NA_fy = fy / (2 * NA)
        two_NA_fz = fz / (1 - np.cos(alpha))

        optical_system = System4f3D(alpha=alpha)
        optical_system.compute_psf_and_otf((psf_size, N),
                                           apodization_function="Sine")
        image_blurred = scipy.signal.convolve(image, optical_system.psf, mode='same') + 10**-10
        image_blurred = np.random.poisson(image_blurred)
        # plt.imshow(image_blurred[:, :, N//2])
        # plt.show()

        illumination_s_polarized = configurations.get_4_oblique_s_waves_and_circular_normal(theta, 1, 1, Mt=32)
        illumination_circular = configurations.get_4_circular_oblique_waves_and_circular_normal(theta, 1 / 2 ** 0.5, 1, Mt=64)
        illumination_seven_waves = configurations.get_6_oblique_s_waves_and_circular_normal(theta, 1, 1, Mt=64)
        illumination_3waves = configurations.get_2_oblique_s_waves_and_s_normal(theta, 1, 1, 3, Mt=1)
        illumination_widefield = configurations.get_widefield()

        noise_estimator_linear = SSNRSIM3D(illumination_3waves, optical_system)
        noise_estimator_s_polarized = SSNRSIM3D(illumination_s_polarized, optical_system)
        noise_estimator_circular = SSNRSIM3D(illumination_circular, optical_system)
        noise_estimator_hexagonal = SSNRSIM3D(illumination_seven_waves, optical_system)
        noise_estimator_widefield = SSNRSIM3D(illumination_widefield, optical_system)
        noise_estimator_linear.ssnri
        noise_estimator_s_polarized.ssnri
        noise_estimator_circular.ssnri
        noise_estimator_hexagonal.ssnri
        noise_estimator_widefield.ssnri

        # plt.imshow(np.abs(np.log10(1 + 10 ** 4 * noise_estimator.ssnri[:, :, N//2])))
        # plt.show()
        image_linear = np.abs(hpc_utils.wrapped_ifftn(WienerFiltering.filter_true_wiener_sim(image_ft, noise_estimator_linear)[0]))
        image_s = np.abs(hpc_utils.wrapped_ifftn(WienerFiltering.filter_true_wiener_sim(image_ft, noise_estimator_s_polarized)[0]))
        image_circular = np.abs(hpc_utils.wrapped_ifftn(WienerFiltering.filter_true_wiener_sim(image_ft, noise_estimator_circular)[0]))
        image_hexagonal = np.abs(hpc_utils.wrapped_ifftn(WienerFiltering.filter_true_wiener_sim(image_ft, noise_estimator_hexagonal)[0]))
        image_widefield = np.abs(hpc_utils.wrapped_ifftn(WienerFiltering.filter_true_wiener_sim(image_ft, noise_estimator_widefield)[0]))


        Fx, Fy = np.meshgrid(fx, fy)
        fig = plt.figure(figsize=(15, 9), constrained_layout=True)
        plt.subplots_adjust(left=0.1,
                            bottom=0.1,
                            right=0.9,
                            top=0.9,
                            wspace=0.4,
                            hspace=0.4)
        ax1 = fig.add_subplot(321)
        ax2 = fig.add_subplot(322)
        ax3 = fig.add_subplot(323)
        ax4 = fig.add_subplot(324)
        ax5 = fig.add_subplot(325)
        ax6 = fig.add_subplot(326)

        ax1.set_title("Widefield", fontsize=25, pad=15)
        ax2.set_title("Linear", fontsize=25)
        ax3.set_title("Square (s)", fontsize=25, pad=15)
        ax4.set_title("Square (c)", fontsize=25, pad=15)
        ax5.set_title("Hexagonal", fontsize=25, pad = 15)
        ax6.set_title("Object", fontsize=25, pad=15)

        im1 = ax1.imshow(image_widefield[:, :, int(N//2)], vmin=0)
        im2 = ax2.imshow(image_linear[:, :, int(N//2)], vmin=0)
        im3 = ax3.imshow(image_s[:, :, int(N//2)], vmin=0)
        im4 = ax4.imshow(image_circular[:, :, int(N//2)], vmin=0)
        im5 = ax5.imshow(image_hexagonal[:, :, int(N//2)], vmin=0)
        im6 = ax6.imshow(image[:, :, int(N//2)], vmin=0)


        def update1(val):
            ax1.clear()
            ax2.clear()
            ax3.clear()
            ax4.clear()
            ax1.set_title("Widefield", fontsize=25, pad=15)
            ax2.set_title("Linear", fontsize=25)
            ax3.set_title("Square (s)", fontsize=25, pad=15)
            ax4.set_title("Square (c)", fontsize=25, pad=15)
            ax5.set_title("Hexagonal", fontsize=25, pad=15)

            im1 = ax1.imshow(image_widefield[:, :, int(val)], vmin=0)
            im2 = ax2.imshow(image_linear[:, :, int(val)], vmin=0)
            im3 = ax3.imshow(image_s[:, :, int(val)], vmin=0)
            im4 = ax4.imshow(image_circular[:, :, int(val)], vmin=0)
            im5 = ax5.imshow(image_hexagonal[:, :, int(val)], vmin=0)
            im6 = ax6.imshow(image[:, :, int(val)], vmin=0)

        slider_loc = plt.axes((0.2, 0.0, 0.3, 0.03))  # slider location and size
        slider_ssnr = Slider(slider_loc, 'fz', 0, N-1)  # slider properties
        slider_ssnr.on_changed(update1)

        ax1.legend(fontsize=15)
        ax2.legend(fontsize=15)
        # fig.savefig(f'{path_to_figures}comparison_of_3d_SIM_modalities_fz={:.2f}_r_={:.2f}.png'.format(two_NA_fz[arg], r))
        # fig.savefig(f'{path_to_figures}square_sim_anisotropies_fz={:.2f}_r_={:.2f}.png'.format(two_NA_fz[arg], r))
        plt.show()

    def test_SDR_Wiener(self):
        theta = np.pi/4
        alpha = np.pi/4
        r = np.sin(theta) / np.sin(alpha)
        NA = np.sin(alpha)
        max_r = 4
        max_z = 10
        N = 71
        psf_size = 2 * np.array((max_r, max_r, max_z))
        x = np.linspace(-max_r, max_r, N)
        y = np.copy(x)
        z = np.linspace(-max_z, max_z , N)
        X, Y, Z = np.meshgrid(x, y, z)
        fx = np.linspace(-N / (4 * max_r), N / (4 * max_r), N)
        fy = np.copy(fx)
        fz = np.linspace(-N / (4 * max_r), N / (4 * max_r), N)

        R = (X**2 + Y**2 + Z**2)**0.5
        # image = ShapesGenerator.generate_random_spherical_particles(psf_size, N, r=0.25, N=1000, I=10 ** 6)
        image = np.zeros((N, N, N))
        # image[R < max_r/10] = 10**5
        image[N//2, N//2, N//2] = 10**5
        image[(3*N+1)//4, N//2+4, N//2] = 10**5
        image[(N+1)//4, N//2-3, N//2] = 10**5
        image[(N+1)//4, (3 * N+1)//4, N//2] = 10**5
        image += 100
        X, Y, Z = np.meshgrid(x, y, z)
        image_ft = hpc_utils.wrapped_fftn(image)
        arg = N // 2
        print(fz[arg])

        two_NA_fx = fx / (2 * NA)
        two_NA_fy = fy / (2 * NA)
        two_NA_fz = fz / (1 - np.cos(alpha))

        optical_system = System4f3D(alpha=alpha)
        optical_system.compute_psf_and_otf((psf_size, N),
                                           apodization_function="Sine")
        image_blurred = scipy.signal.convolve(image, optical_system.psf, mode='same')
        image_blurred = np.random.poisson(image_blurred)
        plt.imshow(image_blurred[:, :, N//2])
        plt.show()
        illumination_s_polarized = configurations.get_5_s_waves(theta, 1, 1, Mt=10)
        illumination_widefield = configurations.get_widefield()
        spatial_shifts = np.array(((0., 0, 0), (1, 3, 0), (2, 6, 0), (3, 9, 0), (4, 2, 0), (5, 5, 0), (6, 8, 0), (7, 1, 0), (8, 4, 0), (9, 7, 0)))
        spatial_shifts /= (10 * np.sin(theta))
        illumination_s_polarized.spatial_shifts = spatial_shifts
        noise_estimator = SSNRSIM3D(illumination_s_polarized, optical_system)
        noise_estimator_widefield = SSNRSIM3D(illumination_widefield, optical_system)
        noise_estimator.ssnri
        noise_estimator_widefield.ssnri


        simulator = SIMulator.SIMulator(illumination_s_polarized, optical_system, psf_size, N)
        images = simulator.generate_noiseless_sim_images(image)
        image_sr = simulator.reconstruct_real_space(images)
        image_sr_ft = hpc_utils.wrapped_fftn(image_sr)
        plt.plot(np.log(1 + 10**4 * np.abs(image_sr_ft[:, 25, 25])), label='ft rec')
        plt.plot(np.log(1 + 10**4 * np.abs(hpc_utils.wrapped_fftn(image)[:, 25, 25] * noise_estimator.dj[:, 25, 25])))
        plt.legend()
        plt.show()
        image_widefield = simulator.generate_widefield(images)
        filtered_ft, wj, ssnr = WienerFiltering.filter_self_consistent_wiener(hpc_utils.wrapped_fftn(image_sr), noise_estimator)
        widefield_ft, wjw, ssnrw = WienerFiltering.filter_self_consistent_wiener(hpc_utils.wrapped_fftn(image_widefield), noise_estimator_widefield)
        image_filtered = np.abs(hpc_utils.wrapped_ifftn(filtered_ft))
        widefield_benchmark = np.abs(hpc_utils.wrapped_ifftn(widefield_ft))
        wjr = hpc_utils.wrapped_ifftn(wj)
        wjr /= np.amax(wjr)

        Fx, Fy = np.meshgrid(fx, fy)
        fig = plt.figure(figsize=(15, 9), constrained_layout=True)
        plt.subplots_adjust(left=0.1,
                            bottom=0.1,
                            right=0.9,
                            top=0.9,
                            wspace=0.4,
                            hspace=0.4)
        ax1 = fig.add_subplot(221)
        ax2 = fig.add_subplot(222)
        ax3 = fig.add_subplot(223)
        ax4 = fig.add_subplot(224)

        ax1.set_title("Blurred", fontsize=25, pad=15)
        ax1.tick_params(labelsize=20)

        ax2.set_title("No filter SDR", fontsize=25)
        ax2.tick_params(labelsize=20)

        ax3.set_title("Wiener widefield", fontsize=25, pad=15)
        ax3.tick_params(labelsize=20)

        ax4.set_title("Wiener SDR", fontsize=25, pad=15)
        ax4.tick_params(labelsize=20)

        im1 = ax1.imshow(np.abs(image_widefield[:, :, int(N//2)]), vmin=0)
        # plt.colorbar(im1)

        im2 = ax2.imshow(np.abs(image_sr[:, :, int(N//2)]), vmin=0)
        # plt.colorbar(im2)

        im3 = ax3.imshow(widefield_benchmark[:, :, int(N//2)], vmin=0)

        im4 = ax4.imshow(image_filtered[:, :, int(N//2)], vmin=0)


        def update1(val):
            ax1.clear()
            ax2.clear()
            ax3.clear()
            ax4.clear()

            ax1.set_title("Object", fontsize=25, pad=15)
            ax2.set_title("Blurred", fontsize=25)
            ax3.set_title("SDR", fontsize=25, pad=15)
            ax4.set_title("Wiener SDR SIM", fontsize=25, pad=15)

            im1 = ax1.imshow(image[:, :, int(val)], vmin=0)
            im2 = ax2.imshow(np.abs(image_blurred[:, :, int(val)]), vmin=0)
            im3 = ax3.imshow(widefield_benchmark[:, :, int(val)], vmin=0)
            im4 = ax4.imshow(image_filtered[:, :, int(val)], vmin=0)

        slider_loc = plt.axes((0.2, 0.0, 0.3, 0.03))  # slider location and size
        slider_ssnr = Slider(slider_loc, 'fz', 0, N-1)  # slider properties
        slider_ssnr.on_changed(update1)

        ax1.legend(fontsize=15)
        ax2.legend(fontsize=15)
        # fig.savefig(f'{path_to_figures}comparison_of_3d_SIM_modalities_fz={:.2f}_r_={:.2f}.png'.format(two_NA_fz[arg], r))
        # fig.savefig(f'{path_to_figures}square_sim_anisotropies_fz={:.2f}_r_={:.2f}.png'.format(two_NA_fz[arg], r))
        plt.show()

    def test_FDR_reconstruction(self):
        theta = np.pi / 4
        alpha = np.pi / 4
        r = np.sin(theta) / np.sin(alpha)
        NA = np.sin(alpha)
        max_r = 3
        max_z = 8
        N = 51
        psf_size = 2 * np.array((max_r, max_r, max_z))
        x = np.linspace(-max_r, max_r, N)
        y = np.copy(x)
        z = np.linspace(-max_z, max_z, N)
        X, Y, Z = np.meshgrid(x, y, z)
        image = ShapesGenerator.generate_random_spherical_particles(psf_size, N, r=0.1, N=1000, I=10 ** 6)
        # image = ShapesGenerator.generate_sphere_slices(psf_size, N, r = 0.1, N = 100, I=10**5)
        R = (X**2 + Y**2 + Z**2)**0.5

        # image = np.zeros((N, N, N))
        # image[R < max_r/10] = 10**5
        # image[N//2, N//2, N//2] = 10**5
        # image[(3*N+1)//4, N//2+4, N//2] = 10**5
        # image[(N+1)//4, N//2-3, N//2] = 10**5
        # image[(N+1)//4, (3 * N+1)//4, N//2] = 10**5
        image += 100
        mask = make_mask_cosine_edge3d(image.shape, 10)
        image *= mask
        arg = N // 2

        optical_system = System4f3D(alpha=alpha)
        optical_system.compute_psf_and_otf((psf_size, N),
                                           apodization_function="Sine")
        # plt.imshow(optical_system.psf[:, :, N // 2])
        # plt.show()
        illumination_s_polarized = configurations.get_5_s_waves(theta, 1, 0, Mt=10)
        illumination_circular = configurations.get_4_circular_oblique_waves_and_circular_normal(theta, 1 / 2 ** 0.5, 1, Mt=64)
        illumination_seven_waves = configurations.get_6_oblique_s_waves_and_circular_normal(theta, 1, 1, Mt=64)
        illumination_3waves = configurations.get_2_oblique_s_waves_and_s_normal(theta, 1, 1, 3, Mt=1)
        illumination_widefield = configurations.get_widefield()
        # spatial_shifts = np.array(((1., 9, 0), (2, 2, 0), (3, 6, 0), (4, 10, 0), (5, 3, 0), (6, 7, 0), (7, 11, 0), (8, 4, 0), (9, 8, 0), (10, 1, 0), (11, 5, 0))) - np.array((1., 9, 0))
        # spatial_shifts /= (11 * np.sin(theta))
        spatial_shifts = np.array(((0., 0, 0), (1, 3, 0), (2, 6, 0), (3, 9, 0), (4, 2, 0), (5, 5, 0), (6, 8, 0), (7, 1, 0), (8, 4, 0), (9, 7, 0)))
        spatial_shifts /= (10 * np.sin(theta))
        illumination_s_polarized.spatial_shifts = spatial_shifts

        spatial_shifts = np.array(((0., 0., 0), (1, 0, 0), (2, 0, 0), (3., 0, 0), (4, 0, 0)))
        spatial_shifts /= (5 * np.sin(theta))
        illumination_3waves.spatial_shifts = spatial_shifts

        illumination = illumination_3waves
        noise_estimator = SSNRSIM3D(illumination, optical_system, readout_noise_variance=0)
        noise_estimator.ssnri

        simulator = SIMulator.SIMulator(illumination, optical_system, psf_size, N, readout_noise_variance=0)
        images = simulator.generate_noiseless_sim_images(image)
        image_sr_ft, image_sr = simulator.reconstruct_Fourier_space(images)
        image_widefield = simulator.generate_widefield(images)
        plt.plot(np.log(1 + 10**4 * np.abs(image_sr_ft[:, N//2, N//2])), label='ft rec')
        plt.plot(np.log(1 + 10**4 * np.abs(hpc_utils.wrapped_fftn(image)[:, N//2, N//2] * noise_estimator.dj[:, N//2, N//2])))
        # plt.plot(np.log(1 + 10**4 * np.abs(hpc_utils.wrapped_fftn(image_widefield)[:, N//2, N//2])))
        plt.legend()
        plt.show()
        expected_ft, wj, ssnr = WienerFiltering.filter_simulated_object_wiener(
            hpc_utils.wrapped_fftn(image),
            noise_estimator,
            hpc_utils.wrapped_fftn(image),
        )
        expected_image = np.abs(hpc_utils.wrapped_ifftn(expected_ft))

        filtered_ft_rec, wj_rec, ssnr_rec = WienerFiltering.filter_true_wiener_sim(hpc_utils.wrapped_fftn(image_sr), noise_estimator)
        filtered_image = np.abs(hpc_utils.wrapped_ifftn(filtered_ft_rec))
        plt.plot(np.log(1 + 10 ** 4 * np.abs(ssnr_rec[:, N//2, N//2])), label='ssnr rec')
        plt.plot(np.log(1 + 10 ** 4 * np.abs(ssnr[:, N//2, N//2])))
        plt.legend()
        plt.show()
        print("COMPUTED AT THE END", np.abs(ssnr_rec[N//2, N//2, N//2]))
        print("WHAT IT SHOULD BE", np.abs(ssnr[N//2, N//2, N//2]))
        plt.plot(np.log(1 + 10 ** 4 * np.abs((hpc_utils.wrapped_fftn(filtered_image[:, N//2, N//2])))), label='freqs rec')
        plt.plot(np.log(1 + 10 ** 4 * np.abs((hpc_utils.wrapped_fftn(expected_image[:, N//2, N//2])))))
        plt.legend()
        plt.show()
        fig = plt.figure(figsize=(15, 9), constrained_layout=True)
        plt.subplots_adjust(left=0.1,
                            bottom=0.1,
                            right=0.9,
                            top=0.9,
                            wspace=0.4,
                            hspace=0.4)
        ax1 = fig.add_subplot(221)
        ax2 = fig.add_subplot(222)
        ax3 = fig.add_subplot(223)
        ax4 = fig.add_subplot(224)

        ax1.set_title("Widefield", fontsize=25, pad=15)
        ax2.set_title("Reconstuction", fontsize=25, pad=15)
        # ax3.set_title("Filtered reconstruction", fontsize=25)
        ax3.set_title("SSNR rec", fontsize=25)
        ax4.set_title("SSNR true", fontsize=25)
        # ax4.set_title("Filtered model", fontsize=25)
        rec_exp = hpc_utils.wrapped_ifftn(noise_estimator.dj * hpc_utils.wrapped_fftn(image)).real
        # ax3.tick_params(labelsize=20)
        im1 = ax1.imshow(rec_exp[:, :, N // 2], vmin=0, vmax=np.amax(rec_exp))
        im2 = ax2.imshow(image_sr[:, :, N // 2], vmin=0, vmax=np.amax(image_sr))
        im3 = ax3.imshow(filtered_image[:, :, N // 2], vmin=0, vmax=np.amax(filtered_image))
        # im3 = ax3.imshow(np.log(1 + 10 ** 4 * np.abs(ssnr_rec[:, :, N // 2])), vmin=0, vmax=np.amax(ssnr_rec))
        im3 = ax4.imshow(expected_image[:, :, N // 2], vmin=0, vmax=np.amax(expected_image))
        # im4 = ax4.imshow(np.log(1 + 10 ** 4 * np.abs(ssnr[:, :, N // 2])), vmin=0, vmax=np.amax(ssnr))
        # # plt.colorbar(im2)
        #
        # im3 = ax3.imshow(widefield_benchmark[:, :, int(N//2)], vmin=0)
        #
        # im4 = ax4.imshow(image_filtered[:, :, int(N//2)], vmin=0)

        def update1(val):
            ax1.clear()
            ax2.clear()
            ax3.clear()
            ax4.clear()

            ax1.set_title("Reconstuction_expected", fontsize=25, pad=15)
            ax2.set_title("Image SR", fontsize=25, pad=15)
            ax3.set_title("Filtered", fontsize=25)
            # ax3.set_title("SSNR diff", fontsize=25)
            ax4.set_title("Filtered xpected", fontsize=25)
            # ax4.set_title("SSNR true", fontsize=25)

            im1 = ax1.imshow(rec_exp[:, :, int(val)], vmin=0, vmax = np.amax(rec_exp))
            im2 = ax2.imshow(image_sr[:, :, int(val)], vmin=0, vmax=np.amax(image_sr))
            im3 = ax3.imshow(filtered_image[:, :, int(val)], vmin=0, vmax=np.amax(filtered_image))
            # im3 = ax3.imshow(np.log(1 + 10 ** 4 * np.abs((ssnr_rec)[:, :, int(val)])), vmin=0)
            im4 = ax4.imshow(expected_image[:, :, int(val)], vmin=0, vmax = np.amax(expected_image))
            # im4 = ax4.imshow(np.log(1 + 10 ** 4 * np.abs(ssnr[:, :, int(val)])), vmin=0)

        slider_loc = plt.axes((0.2, 0.0, 0.3, 0.03))  # slider location and size
        slider_ssnr = Slider(slider_loc, 'fz', 0, N - 1)  # slider properties
        slider_ssnr.on_changed(update1)

        ax1.legend(fontsize=15)
        ax2.legend(fontsize=15)
        # fig.savefig(f'{path_to_figures}comparison_of_3d_SIM_modalities_fz={:.2f}_r_={:.2f}.png'.format(two_NA_fz[arg], r))
        # fig.savefig(f'{path_to_figures}square_sim_anisotropies_fz={:.2f}_r_={:.2f}.png'.format(two_NA_fz[arg], r))
        plt.show()


class TestWienerTiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        np.random.seed(1234)

        cls.N = 501
        cls.alpha = 2 * np.pi / 5
        cls.nmedium = 1.5
        cls.theta = np.arcsin(0.9 * np.sin(cls.alpha))
        cls.dimensions = (1, 1)
        cls.center = cls.N // 2

        NA = cls.nmedium * np.sin(cls.alpha)
        dx = 1 / (8 * NA)
        max_r = cls.center * dx
        psf_size = np.array((2 * max_r, 2 * max_r))

        cls.image = ShapesGenerator.generate_random_lines(
            image_size=psf_size,
            point_number=cls.N,
            line_width=0.4,
            num_lines=100,
            intensity=10 ** 2,
            generate_default=True,
        )

        optical_system = System4f2D(alpha=cls.alpha, refractive_index=cls.nmedium)
        optical_system.compute_psf_and_otf((psf_size, cls.N))

        illumination_3waves3d = configurations.get_2_oblique_s_waves_and_s_normal(
            cls.theta,
            1,
            0,
            3,
            Mt=1,
        )
        illumination = IlluminationPlaneWaves2D.init_from_3D(illumination_3waves3d, cls.dimensions)
        illumination.set_spatial_shifts_diagonally()

        cls.noise_estimator = SSNRSIM2D(
            illumination=illumination,
            optical_system=optical_system,
            readout_noise_variance=1,
        )
        cls.noise_estimator.ssnri

        simulator = SIMulator.SIMulator2D(illumination, optical_system, readout_noise_variance=1)
        noiseless_images = simulator.generate_noiseless_sim_images(cls.image)
        noisy_images = simulator.add_noise(noiseless_images)
        cls.pseudowidefield_noisy = np.sum(noisy_images, axis=(0, 1))
        reconstructor = ReconstructorFourierDomain2D(
            illumination=illumination,
            optical_system=optical_system,
            return_ft=True,
            unitary=True,
        )
        cls.image_sr_ft = reconstructor.reconstruct(noisy_images)
        cls.image_sr = np.abs(hpc_utils.wrapped_ifftn(cls.image_sr_ft))

    def test_simple_tiling(self):
        filtered_ft, w, ssnr_tiled = WienerFiltering.filter_self_consistent_wiener_tiling(
            self.image_sr_ft,
            self.noise_estimator,
            method='simple',
            debug=True,
            debug_iterations=5,
            SSNRc = 7
        )
        filtered_image = np.abs(hpc_utils.wrapped_ifftn(filtered_ft))

        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        axes[0].imshow(self.image, vmin=0)
        axes[0].set_title("Object")
        axes[1].imshow(self.pseudowidefield_noisy, vmin=0)
        axes[1].set_title("Pseudo-widefield noisy")
        axes[2].imshow(self.image_sr, vmin=0)
        axes[2].set_title("Reconstruction")
        axes[3].imshow(filtered_image, vmin=0)
        axes[3].set_title("Filtered")
        plt.show()


    def test_fast_tiling(self):
        # filtered, _, ssnr = WienerFiltering.filter_true_wiener_sim(
        #     self.image_sr_ft,
        #     self.noise_estimator,
        # )
        # plt.plot(np.log1p(ssnr[self.N//2, self.N//2:]))
        # plt.show()

        filtered_fast, w_fast, ssnr_fast = WienerFiltering.filter_self_consistent_wiener_tiling(
            self.image_sr_ft,
            self.noise_estimator,
            method='fast',
            debug=False,
            debug_iterations=5,
            SSNRc = 10
        )

        fig, ax = plt.subplots(1, 3)
        ax[0].imshow(np.log1p(np.abs(filtered_fast)))
        ax[1].imshow(np.log1p(np.abs(w_fast)))
        imssnr = ax[2].imshow(np.log1p(np.abs(ssnr_fast)))
        # plt.colorbar(imssnr, cax=ax[2])
        # plt.show()

        # plt.plot(np.log1p(np.abs(w_fast[self.N//2:, self.N//2])))
        # plt.show()
        filtered_image = np.abs(hpc_utils.wrapped_ifftn(filtered_fast))
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        axes[0].imshow(self.image, vmin=0)
        axes[0].set_title("Object")
        axes[1].imshow(self.pseudowidefield_noisy, vmin=0)
        axes[1].set_title("Pseudo-widefield noisy")
        axes[2].imshow(self.image_sr, vmin=0)
        axes[2].set_title("Reconstruction")
        axes[3].imshow(filtered_image, vmin=0)
        axes[3].set_title("Filtered fast")
        plt.show()


class TestFlat(unittest.TestCase):
    def test_model_object(self):
        theta = np.pi / 4
        alpha = np.pi / 4
        r = np.sin(theta) / np.sin(alpha)
        NA = np.sin(alpha)
        max_r = 40
        max_z = 160
        N = 101
        psf_size = 2 * np.array((max_r, max_r, max_z))
        x = np.linspace(-max_r, max_r, N)
        y = np.copy(x)
        z = np.linspace(-max_r, max_z, N)

        fx = np.linspace(-N / (4 * max_r), N / (4 * max_r), N)
        fy = np.copy(fx)
        fz = np.linspace(-N / (4 * max_r), N / (4 * max_r), N)

        image = np.zeros((N, N, N))

        X, Y, Z = np.meshgrid(x, y, z)
        R = (X ** 2 + Y ** 2 + Z ** 2) ** 0.5
        image[N//2, N//2, N//2] = 10000000

        # image = ShapesGenerator.generate_random_spherical_particles(psf_size, N, r=0.1, N=100)
        image_ft = hpc_utils.wrapped_fftn(image)
        # plt.imshow(image[:, :, N//2])
        # plt.show()
        # plt.imshow(np.abs(image_ft[:, :, N//2]))
        # plt.show()
        arg = N // 2
        print(fz[arg])

        two_NA_fx = fx / (2 * NA)
        two_NA_fy = fy / (2 * NA)
        two_NA_fz = fz / (1 - np.cos(alpha))

        optical_system = System4f3D(alpha=alpha)
        optical_system.compute_psf_and_otf((psf_size, N),
                                           apodization_function="Sine")
        image_blurred = scipy.signal.convolve(image, optical_system.psf, mode='same')
        # image_blurred = np.random.poisson(image_blurred)
        # plt.imshow(image_blurred[:, :, N//2])
        # plt.show()

        illumination_s_polarized = configurations.get_4_oblique_s_waves_and_circular_normal(theta, 1, 1, Mt=32)
        illumination_circular = configurations.get_4_circular_oblique_waves_and_circular_normal(theta, 1 / 2 ** 0.5, 1, Mt=64)
        illumination_seven_waves = configurations.get_6_oblique_s_waves_and_circular_normal(theta, 1, 1, Mt=64)
        illumination_3waves = configurations.get_2_oblique_s_waves_and_s_normal(theta, 1, 1, 3, Mt=1)
        illumination_widefield = configurations.get_widefield()

        noise_estimator = SSNRSIM3D(illumination_3waves, optical_system)
        noise_estimator_widefield = SSNRSIM3D(illumination_widefield, optical_system)
        noise_estimator.ssnri
        noise_estimator_widefield.ssnri

        # plt.imshow(np.abs(np.log10(1 + 10 ** 4 * noise_estimator.ssnri[:, :, N//2])))
        # plt.show()
        filtered_ft, wj, _ = WienerFiltering.filter_flat_noise_sim(image_ft, noise_estimator)
        widefield_ft, wjw, _ = WienerFiltering.filter_flat_noise_sim(image_ft, noise_estimator_widefield)
        image_filtered = np.abs(hpc_utils.wrapped_ifftn(filtered_ft))
        widefield_benchmark = np.abs(hpc_utils.wrapped_ifftn(widefield_ft))
        wjr = hpc_utils.wrapped_ifftn(wj)
        wjr /= np.amax(wjr)

        Fx, Fy = np.meshgrid(fx, fy)
        fig = plt.figure(figsize=(15, 9), constrained_layout=True)
        plt.subplots_adjust(left=0.1,
                            bottom=0.1,
                            right=0.9,
                            top=0.9,
                            wspace=0.4,
                            hspace=0.4)
        ax1 = fig.add_subplot(221)
        ax2 = fig.add_subplot(222)
        ax3 = fig.add_subplot(223)
        ax4 = fig.add_subplot(224)

        ax1.set_title("Object", fontsize=25, pad=15)
        ax1.tick_params(labelsize=20)

        ax2.set_title("Blurred", fontsize=25)
        ax2.tick_params(labelsize=20)

        ax3.set_title("Flat Noise widefield", fontsize=25, pad=15)
        ax3.tick_params(labelsize=20)

        ax4.set_title("Flat Noise SIM", fontsize=25, pad=15)
        ax4.tick_params(labelsize=20)

        im1 = ax1.imshow(image[:, :, int(N // 2)], vmin=0)
        # plt.colorbar(im1)

        im2 = ax2.imshow(np.abs(image_blurred[:, :, int(N // 2)]), vmin=0)
        # plt.colorbar(im2)

        im3 = ax3.imshow(widefield_benchmark[:, :, int(N // 2)], vmin=0)

        im4 = ax4.imshow(image_filtered[:, :, int(N // 2)], vmin=0)

        def update1(val):
            ax1.clear()
            ax2.clear()
            ax3.clear()
            ax4.clear()

            ax1.set_title("Object", fontsize=25, pad=15)
            ax2.set_title("Blurred", fontsize=25)
            ax3.set_title("Flat noise widefield", fontsize=25, pad=15)
            ax4.set_title("Flat noise SIM", fontsize=25, pad=15)

            im1 = ax1.imshow(image[:, :, int(val)], vmin=0)
            im2 = ax2.imshow(np.abs(image_blurred[:, :, int(val)]), vmin=0)
            im3 = ax3.imshow(widefield_benchmark[:, :, int(val)], vmin=0)
            im4 = ax4.imshow(image_filtered[:, :, int(val)], vmin=0)

        slider_loc = plt.axes((0.2, 0.0, 0.3, 0.03))  # slider location and size
        slider_ssnr = Slider(slider_loc, 'fz', 0, N - 1)  # slider properties
        slider_ssnr.on_changed(update1)

        ax1.legend(fontsize=15)
        ax2.legend(fontsize=15)
        # fig.savefig(f'{path_to_figures}comparison_of_3d_SIM_modalities_fz={:.2f}_r_={:.2f}.png'.format(two_NA_fz[arg], r))
        # fig.savefig(f'{path_to_figures}square_sim_anisotropies_fz={:.2f}_r_={:.2f}.png'.format(two_NA_fz[arg], r))
        plt.show()



class TestSectorialWienerFilter(unittest.TestCase):
    @staticmethod
    def make_calculator(shape):
        axes = tuple(
            np.arange(size, dtype=float) - size // 2
            for size in shape
        )
        coordinates = np.meshgrid(*axes, indexing="ij")
        radius_squared = sum(coordinate**2 for coordinate in coordinates)
        support_radius = min(shape) // 3
        dj = np.where(radius_squared < support_radius**2, 1.0, 1e-9)
        image_ft = (
            5
            + sum((index + 1) * coordinate for index, coordinate in enumerate(coordinates))
            / max(shape)
        ).astype(complex)
        calculator = SimpleNamespace(
            dj=dj,
            vj=np.full(shape, 0.1),
            readout_noise_variance=0.0,
            optical_system=SimpleNamespace(otf_frequencies=axes),
        )
        return image_ft, calculator

    def test_2d_sector_angle_rotates_sector_boundaries(self):
        image_ft, calculator = self.make_calculator((31, 31))

        _, _, lower_sector = WienerFiltering.filter_true_wiener_sim(
            image_ft,
            calculator,
            degree_of_symmetry=4,
            theta0=-np.pi / 2,
            match_high_frequencies=False,
        )
        _, _, upper_sector = WienerFiltering.filter_true_wiener_sim(
            image_ft,
            calculator,
            degree_of_symmetry=4,
            theta0=-np.pi / 4,
            match_high_frequencies=False,
        )

        self.assertEqual(lower_sector.shape, image_ft.shape)
        self.assertTrue(np.isfinite(lower_sector).all())
        self.assertFalse(np.allclose(lower_sector, upper_sector))

    def test_sector_profiles_are_applied_to_their_own_quadrants(self):
        for shape, axis in (((21, 21), 2), ((13, 21, 21), 0),
                            ((21, 13, 21), 1), ((21, 21, 13), 2)):
            with self.subTest(shape=shape, axis=axis):
                frequencies = tuple(np.arange(n) - n // 2 for n in shape)
                lateral = [i for i in range(len(shape)) if len(shape) == 2 or i != axis]
                x, y = np.meshgrid(frequencies[lateral[0]], frequencies[lateral[1]], indexing="ij")
                angle = np.mod(np.angle(y + 1j * x), 2 * np.pi)
                sectors = np.minimum((angle / (np.pi / 2)).astype(int), 3)
                plane = np.array([3., 4., 5., 6.])[sectors]
                if len(shape) == 2:
                    image_ft = plane.copy()
                else:
                    image_ft = np.moveaxis(
                        np.repeat(plane[..., None], shape[axis], axis=-1), -1, axis
                    )
                center = tuple(n // 2 for n in shape)
                image_ft[center] = 10
                calculator = SimpleNamespace(
                    dj=np.ones(shape),
                    vj=np.full(shape, 0.1),
                    readout_noise_variance=0.,
                    optical_system=SimpleNamespace(otf_frequencies=frequencies),
                )
                filtered, _, ssnr = WienerFiltering.filter_true_wiener_sim(
                    image_ft.astype(complex), calculator, degree_of_symmetry=4,
                    axis=axis, match_high_frequencies=False,
                )

                values = []
                gains = []
                for x_offset, y_offset in ((3, 3), (3, -3), (-3, -3), (-3, 3)):
                    position = list(center)
                    position[lateral[0]] += x_offset
                    position[lateral[1]] += y_offset
                    position = tuple(position)
                    values.append(ssnr[position])
                    gains.append(filtered[position] / image_ft[position])
                expected = (np.array([3., 4., 5., 6.]) ** 2 - 1) / (1 + 1e-6)
                np.testing.assert_allclose(values, expected, rtol=1e-6)
                self.assertEqual(len(np.unique(gains)), 4)

                boundary_values = []
                for x_offset, y_offset in ((0, 4), (4, 0), (0, -4), (-4, 0)):
                    position = list(center)
                    position[lateral[0]] += x_offset
                    position[lateral[1]] += y_offset
                    boundary_values.append(ssnr[tuple(position)])
                np.testing.assert_allclose(
                    boundary_values,
                    (expected + np.roll(expected, 1)) / 2,
                    rtol=1e-6,
                )

                seam_values = []
                for x_offset in (-1, 1):
                    position = list(center)
                    position[lateral[0]] += x_offset
                    position[lateral[1]] += 4
                    seam_values.append(ssnr[tuple(position)])
                fraction = np.arctan(1 / 4) / (np.pi / 2)
                midpoint = (expected[3] + expected[0]) / 2
                np.testing.assert_allclose(
                    seam_values,
                    [midpoint + fraction * (expected[3] - expected[0]),
                     midpoint + fraction * (expected[0] - expected[3])],
                    rtol=1e-6,
                )

    def test_full_ring_and_wrapped_sector_start(self):
        image_ft, calculator = self.make_calculator((31, 31))
        _, _, full_ring = WienerFiltering.filter_true_wiener_sim(
            image_ft, calculator, degree_of_symmetry=1, match_high_frequencies=False
        )
        self.assertAlmostEqual(full_ring[18, 19], full_ring[12, 11])

        _, _, sector = WienerFiltering.filter_true_wiener_sim(
            image_ft, calculator, degree_of_symmetry=4, theta0=np.pi / 4,
            match_high_frequencies=False,
        )
        _, _, wrapped = WienerFiltering.filter_true_wiener_sim(
            image_ft, calculator, degree_of_symmetry=4, theta0=np.pi / 4 + 2 * np.pi,
            match_high_frequencies=False,
        )
        np.testing.assert_allclose(sector, wrapped)

    def test_3d_axis_modes_return_full_shape_and_keep_high_frequency_matching(self):
        image_ft, calculator = self.make_calculator((9, 11, 13))

        for axis in (0, 1, 2, "y"):
            with self.subTest(axis=axis):
                filtered, regularization, ssnr = WienerFiltering.filter_true_wiener_sim(
                    image_ft,
                    calculator,
                    axis=axis,
                    degree_of_symmetry=2,
                    theta0=-np.pi,
                    match_high_frequencies=True,
                )
                self.assertEqual(filtered.shape, image_ft.shape)
                self.assertEqual(regularization.shape, image_ft.shape)
                self.assertEqual(ssnr.shape, image_ft.shape)
                self.assertTrue(np.isfinite(filtered).all())
                self.assertTrue(np.isfinite(regularization).all())
                self.assertTrue(np.isfinite(ssnr).all())

    def test_high_frequency_normalization_uses_one_mean_for_all_sectors_and_slices(self):
        image_ft = np.ones((3, 2, 2), dtype=complex)
        calculator = SimpleNamespace(
            dj=np.ones(image_ft.shape),
            vj=np.ones(image_ft.shape),
            readout_noise_variance=0.,
            optical_system=SimpleNamespace(otf_frequencies=()),
        )
        total_power = np.array([
            [[9., 9.], [9., 9.]],
            [[4., 4.], [4., 4.]],
            [[1., 3.], [5., 7.]],
        ])
        dj_profile = np.ones(total_power.shape)
        dj_profile[-1] = 0
        noise_profile = np.ones(total_power.shape)
        before = set(plt.get_fignums())
        with patch.object(WienerFiltering, "_sectorial_ring_averages",
                          side_effect=[total_power, dj_profile, noise_profile]), \
             patch.object(WienerFiltering, "_expand_sectorial_ring_averages",
                          side_effect=lambda values, *args: values.copy()), \
             patch("matplotlib.pyplot.show"), patch("builtins.print") as print_mock:
            _, _, ssnr = WienerFiltering.filter_true_wiener_sim(
                image_ft, calculator, degree_of_symmetry=2, debug=True,
                match_high_frequencies=True,
            )

        print_mock.assert_any_call("edge", 1)
        print_mock.assert_any_call("high-frequency normalization:", 4.)
        np.testing.assert_allclose(ssnr[0], np.full((2, 2), 1.25 / (1 + 1e-6)))
        for number in set(plt.get_fignums()) - before:
            plt.close(number)

    def test_ssnr_is_real_for_complex_noise_estimates(self):
        for shape in ((21, 21), (11, 11, 9)):
            with self.subTest(shape=shape):
                image_ft, calculator = self.make_calculator(shape)
                calculator.dj = calculator.dj.astype(complex)
                calculator.vj = calculator.vj.astype(complex) * (1 + 0.2j)
                _, _, ssnr = WienerFiltering.filter_true_wiener_sim(
                    image_ft, calculator, degree_of_symmetry=4,
                    match_high_frequencies=False,
                )
                self.assertTrue(np.isrealobj(ssnr))
                self.assertTrue(np.isfinite(ssnr).all())
                center = tuple(size // 2 for size in shape)
                noise = 0.5 + 0.1j
                expected = (abs(25 - noise) / (noise + 1e-6)).real
                self.assertAlmostEqual(ssnr[center], expected)

    def test_debug_plots_label_sector_angles(self):
        for shape, axis, plane_axes in (((21, 21), 2, (0, 1)),
                                        ((9, 11, 13), 0, (1, 2))):
            with self.subTest(shape=shape):
                image_ft, calculator = self.make_calculator(shape)
                before = set(plt.get_fignums())
                with patch("matplotlib.pyplot.show"):
                    WienerFiltering.filter_true_wiener_sim(
                        image_ft, calculator, degree_of_symmetry=2,
                        theta0=-np.pi / 4, axis=axis, debug=True,
                        match_high_frequencies=False,
                    )
                figures = [plt.figure(number) for number in sorted(set(plt.get_fignums()) - before)]
                self.assertEqual(len(figures), 2)
                ax = figures[0].axes[1]
                self.assertEqual(
                    ax.get_legend_handles_labels()[1],
                    ["Sector 1: -45 to 135 deg", "Sector 2: 135 to 315 deg"],
                )
                self.assertIn(f"atan2(q{plane_axes[0]}, q{plane_axes[1]})", ax.get_title())
                for figure in figures:
                    plt.close(figure)

    def test_debug_path_and_3d_ssnr_method_delegate_to_filter(self):
        image_ft, calculator = self.make_calculator((9, 9, 9))
        with patch("matplotlib.pyplot.show"):
            filtered_ssnr = SSNRSIM3D.ssnr_like_sectorial_average_from_image(
                calculator,
                image_ft,
                degree_of_symmetry=2,
                theta0=-np.pi,
                axis="z",
            )
            direct_ssnr = WienerFiltering.filter_true_wiener_sim(
                image_ft,
                calculator,
                degree_of_symmetry=2,
                theta0=-np.pi,
                axis="z",
            )[2]
            debug_result = WienerFiltering.filter_true_wiener_sim(
                image_ft,
                calculator,
                degree_of_symmetry=2,
                theta0=-np.pi,
                axis=2,
                debug=True,
                match_high_frequencies=False,
            )[2]

        self.assertTrue(np.array_equal(filtered_ssnr, direct_ssnr))
        self.assertEqual(debug_result.shape, image_ft.shape)
        self.assertTrue(np.isfinite(debug_result).all())
        plt.close("all")



