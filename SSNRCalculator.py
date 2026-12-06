"""
SSNRCalculator.py

This module contains classes for calculating the (image-independent) spectral signal-to-noise ratio (SSNR)
for a given optical system and illumination.

Mathematical details will be provided in the later documentation versions and in the corresponding papers.

Classes:
    SSNRBase - Base class for SSNR calculators with ring-averaging, volume and entropy metrics.
    SSNRWidefield2D - SSNR calculator for 2D widefield microscopy.
    SSNRWidefield3D - SSNR calculator for 3D widefield microscopy.
    SSNRSIM - Abstract base for SIM SSNR calculators.
    SSNRSIM2D - SSNR calculator for 2D SIM.
    SSNRSIM3D - SSNR calculator for 3D SIM.
    SSNRPointScanning2D - SSNR calculator for 2D point-scanning microscopy.
    SSNRPointScanning3D - SSNR calculator for 3D point-scanning microscopy.
"""

import numpy
import numpy as np

from Illumination import PlaneWavesSIM, IlluminationPlaneWaves2D, IlluminationPlaneWaves3D, IlluminationNPhotonSIM2D
import OpticalSystems
import hpc_utils
from utils import average_rings2d, expand_ring_averages2d
import VectorOperations
import matplotlib.pyplot as plt
from abc import abstractmethod
from Dimensions import DimensionMeta
import utils

class SSNRBase(metaclass=DimensionMeta):
    """
    Base class for SSNR calculators. 
    

    Attributes:
        optical_system: OpticalSystem object, the optical system used in the experiment.
        ssnri: numpy.ndarray, the spectral signal-to-noise ratio (SSNR) image.
    Methods:
        ring_average_ssnri(number_of_samples=None): Computes the ring-averaged SSNR.
        compute_ssnri_volume(factor=10, volume_element=1): Computes the SSNR volume.
        compute_ssnri_entropy(factor=100): Computes the SSNR entropy.
        compute_radial_ssnri_entropy(factor=100): Computes the radial SSNR entropy.
        compute_full_ssnr(object_ft): Computes the full SSNR for a given object Fourier transform.        
    """
    def __init__(self, optical_system, readout_noise_variance=0):
        utils.validate_init_types(
            optical_system=(optical_system, OpticalSystems.OpticalSystem),
            readout_noise_variance=(readout_noise_variance, (int, float, np.integer, np.floating)),
        )
        self._optical_system = optical_system
        self._ssnri = None
        self.readout_noise_variance = readout_noise_variance

    @property
    def ssnri(self):
        return self._ssnri

    @property
    def optical_system(self):
        return self._optical_system

    @optical_system.setter
    def optical_system(self, new_optical_system):
        if not isinstance(new_optical_system, OpticalSystems.OpticalSystem):
            raise AttributeError("Trying to set optical system with a wrong object!")
        if not new_optical_system.otf.shape == self.optical_system.otf.shape:
            raise AttributeError("Trying to set optical system with a wrong OTF shape!")
        self._optical_system = new_optical_system
        self._compute_ssnri()

    def ring_average_ssnri(self, number_of_samples=None):
        q_axes = self.optical_system.otf_frequencies
        ssnri = np.copy(self.ssnri)
        if len(q_axes) == 2:
            return average_rings2d(ssnri, q_axes, number_of_samples=number_of_samples)
        elif len(q_axes) != 3:
            raise AttributeError("PSF dimension is not equal to 2 or 3!")

        averaged_slices = []
        for i in range(ssnri.shape[2]):
            averaged_slices.append(average_rings2d(ssnri[:, :, i], (q_axes[0], q_axes[1]), number_of_samples=number_of_samples))
        return np.array(averaged_slices).T

    def compute_ssnri_volume(self, factor=10, volume_element=1):
        return np.sum(np.abs(self.ssnri)) * volume_element * factor

    def compute_ssnri_entropy(self, factor=100):
        noise_filtered = np.where(self.ssnri > 10 ** (-10) * np.amax(self.ssnri), self.ssnri, 0)
        sum = np.sum(noise_filtered)
        print(sum)
        probabilities = noise_filtered / sum
        Sdensity = probabilities * np.where(probabilities > 0, np.log(probabilities), 0)
        # plt.imshow(np.log(np.abs(probabilities)))
        # plt.colorbar()
        # plt.show()
        S = -np.sum(Sdensity)
        return S.real * factor

    def compute_radial_ssnri_entropy(self, factor=100):
        ssnr_ra = self.ring_average_ssnri()
        ssnr_ra = ssnr_ra[~np.isnan(ssnr_ra.real) & ~np.isnan(ssnr_ra.imag)]
        noise_filtered = ssnr_ra[ssnr_ra > 10 ** (-12) * np.amax(ssnr_ra)]
        sum = np.sum(noise_filtered)
        probabilities = noise_filtered / sum
        S = -np.sum(probabilities * np.log(probabilities))
        return S.real * factor

    def compute_shannon_infomation(self, image, readout_noise_variance=0, ft=False):
        if not ft: 
            image = hpc_utils.wrapped_fftn(image)
        shape = image.shape
        center = tuple(s // 2 for s in shape)
        poisson_variance = image[center]
        total_variance = poisson_variance + readout_noise_variance
        Mdensity = 1/2 * np.log(1 + self.ssnri * np.abs(image)**2 / total_variance)
        M= np.sum(Mdensity)
        return M
    
    @staticmethod
    def estimate_ssnr_from_image_binomial_splitting(
        data: np.ndarray,
        n_iter: int = 1,
        radial: bool = False,
        return_freq: bool = False,
        rng: np.random.Generator | None = None,
    ):
        """
        Spectral Signal-to-Noise Ratio (SSNR) based on ½–½ binomial pixel splitting.

        * Single Poisson image  → pixels are split once per iteration
        * Stack of images      → **each frame** is split independently and the
                                resulting SSNR maps are averaged.
        """
        rng = np.random.default_rng() if rng is None else rng
        if data.ndim not in (2, 3):
            raise ValueError("`data` must be 2-D or 3-D (stack).")

        Ny, Nx = data.shape[-2:]
        ssnr_accum = np.zeros((Ny, Nx), float)

        # Fourier-space radius grid for optional radial averaging
        if radial:
            u = np.fft.fftfreq(Nx) * Nx
            v = np.fft.fftfreq(Ny) * Ny
            R = np.hypot(*np.meshgrid(u, v))
            r_int = R.astype(int)
            r_max = r_int.max()
            radial_counts = np.bincount(r_int.ravel())

        n_frames = 1 if data.ndim == 2 else data.shape[0]

        # ------------------------------------------------------------------------
        for _ in range(n_iter):
            # ---- SINGLE IMAGE ---------------------------------------------------
            if data.ndim == 2:
                frames = [data]
            # ---- IMAGE STACK ----------------------------------------------------
            else:
                frames = data                                 # iterate over frames

            for frame in frames:
                nA = rng.binomial(frame.astype(int), 0.5)
                nB = frame - nA

                # wrappers for centred FFT / IFFT
                e1 = hpc_utils.wrapped_fftn(nA, axes=(-2, -1))
                e2 = hpc_utils.wrapped_fftn(nB, axes=(-2, -1))

                num = np.abs(e1 + e2) ** 2        # |ê₁+ê₂|²
                den = np.abs(e1 - e2) ** 2        # |ê₁–ê₂|²
                with np.errstate(divide="ignore", invalid="ignore"):
                    ssnr_map = num / den - 1.0
                ssnr_map[np.isnan(ssnr_map) | np.isinf(ssnr_map)] = 0.0
                # plt.imshow(np.log1p(10**4 * ssnr_map), cmap='gray')
                # plt.show()
                ssnr_accum += ssnr_map

        # average over (iterations × frames)
        ssnr_mean = ssnr_accum / (n_iter * n_frames)

        # ---------------- optional radial average -------------------------------
        if not radial:
            return ssnr_mean

        radial_accum = np.bincount(r_int.ravel(), weights=ssnr_mean.ravel())
        radial_profile = radial_accum / radial_counts
        radial_profile[np.isnan(radial_profile)] = 0.0

        if return_freq:
            return radial_profile, np.arange(r_max + 1) / max(Nx, Ny)
        return radial_profile

    @abstractmethod
    def _compute_ssnri(self):
        ...

    @abstractmethod
    def compute_full_ssnr(self, object_ft):
        ...

class SSNRPointScanning(SSNRBase):
    def __init__(self, optical_system):
        utils.validate_init_types(
            optical_system=(optical_system, OpticalSystems.OpticalSystem),
        )
        super().__init__(optical_system)
        self._compute_ssnri()

    def _compute_ssnri(self):
        self._ssnri = np.abs(self.optical_system.otf) ** 2 / np.amax(np.abs(self.optical_system.otf))

    def compute_full_ssnr(self, object_ft):
        ((np.abs(object_ft)) ** 2 /
                (np.amax(np.abs(object_ft)) + self.optical_system.otf.size * self.readout_noise_variance))


class SSNRPointScanning2D(SSNRPointScanning):
    dimensionality = 2
    def __init__(self, optical_system):
        if not isinstance(optical_system, OpticalSystems.OpticalSystem2D):	
            raise AttributeError("Trying to initialize 2D SSNR class with the wrong OTF!")
        super().__init__(optical_system)


class SSNRPointScanning3D(SSNRPointScanning):
    dimensionality = 2
    def __init__(self, optical_system):
        if not isinstance(optical_system, OpticalSystems.OpticalSystem3D):
            raise AttributeError("Trying to initialize 3D SSNR class with the wrong OTF!")
        super().__init__(optical_system)


SSNRConfocal2D = SSNRPointScanning2D
SSNRConfocal3D = SSNRPointScanning3D

SSNRRCM2D = SSNRPointScanning2D
SSNRRCM3D = SSNRPointScanning3D

SSNRWidefield2D = SSNRPointScanning2D
SSNRWidefield3D = SSNRPointScanning3D

class SSNRSIM(SSNRBase):
    def __init__(self, illumination: PlaneWavesSIM,
                 optical_system:OpticalSystems.OpticalSystem,
                 kernel: np.ndarray=None,
                 readout_noise_variance:float=0,
                 effective_otfs={},
                 effective_kernels_ft={},
                 save_memory=False, 
                 illumination_reconstruction=None, 
                 imperfect_phase_shifts=False
                 ):
        
        utils.validate_init_types(
            illumination=(illumination, PlaneWavesSIM),
            optical_system=(optical_system, OpticalSystems.OpticalSystem),
            readout_noise_variance=(readout_noise_variance, (int, float, np.integer, np.floating)),
            effective_otfs=(effective_otfs, dict),
            effective_kernels_ft=(effective_kernels_ft, dict),
            save_memory=(save_memory, bool),
            imperfect_phase_shifts=(imperfect_phase_shifts, bool),
        )

        if kernel is not None and not isinstance(kernel, np.ndarray):
            raise TypeError(f"kernel must be of type ndarray when provided, got {type(kernel).__name__}.")
        if illumination_reconstruction is not None and not isinstance(illumination_reconstruction, PlaneWavesSIM):
            raise TypeError(
                "illumination_reconstruction must be of type PlaneWavesSIM when provided, "
                f"got {type(illumination_reconstruction).__name__}."
            )
        
        super().__init__(optical_system, readout_noise_variance)
        
        if self.dimensionality is not None: 
            self._check_dimensionality(illumination, optical_system, illumination_reconstruction)

        self._illumination = illumination
        self._illumination_reconstruction = illumination_reconstruction if not illumination_reconstruction is None else illumination
        self.vj = None
        self.dj = None

        self.effective_otfs = {} if not effective_otfs else effective_otfs
        self.otf_sim = None
        if self.effective_otfs:
            self._compute_otf_sim()

        self.effective_kernels_ft = {} if not effective_kernels_ft else effective_kernels_ft
        self._kernel = None
        self._kernel_ft = None
        self._ccM = None
        self._error_matrix = None
        
        self.imperfect_phase_shifts = imperfect_phase_shifts 

        if self.imperfect_phase_shifts:
            if self.illumination_reconstruction.Mt < len(self.illumination.rearranged_indices) // self.illumination.Mr:
                raise AttributeError("To rigidly account for phase shifts, phase matrix must have correct dimensions!")

        self.save_memory = save_memory
        self.readout_noise_variance = readout_noise_variance
        if optical_system.otf is None:
            raise AttributeError("Optical system otf is not computed")

        if not self.effective_otfs:
            self._compute_effective_otfs()
        
        if not self.effective_kernels_ft:
            if not kernel is None:
                self._kernel = utils.expand_kernel(kernel, self.optical_system.psf.shape)
            else:
                self._kernel = self.optical_system.psf

        self._compute_ssnri()
    
    def _check_dimensionality(self, illumination, optical_system, illumination_reconstruction):
        if not illumination.dimensionality == self.dimensionality:
            raise AttributeError("Illumination data is not of the valid dimension!")
        if not optical_system.dimensionality == self.dimensionality:
            raise AttributeError("Optical system data is not of the valid dimension!")
        if not illumination_reconstruction is None and not illumination_reconstruction.dimensionality == self.dimensionality:
            raise AttributeError("Illumination reconstruction data is not of the valid dimension!")
        
    @property
    def optical_system(self):
        return self._optical_system

    @optical_system.setter
    def optical_system(self, new_optical_system):
        self._optical_system = new_optical_system
        self.effective_otfs = {}
        self._compute_effective_otfs()
        self._compute_ssnri()

    @property
    def illumination(self):
        return self._illumination

    @illumination.setter
    def illumination(self, new_illumination):
        if self._illumination is self._illumination_reconstruction:
            self._illumination_reconstruction = None 
        self._illumination = new_illumination
        self.effective_otfs = {}
        self._ccM = None
        self._error_matrix = None
        self._compute_effective_otfs()
        if self.illumination_reconstruction is None:
            self.illumination_reconstruction = new_illumination
        else:
            self._compute_ssnri()

    @property 
    def illumination_reconstruction(self):
        return self._illumination_reconstruction
    
    @illumination_reconstruction.setter
    def illumination_reconstruction(self, new_illumination_reconstruction):
        self._illumination_reconstruction = new_illumination_reconstruction
        self.effective_kernels_ft = {}
        self._compute_effective_kernels_ft()
        self._compute_ssnri()

    @property
    def kernel(self):
        return self._kernel

    @kernel.setter
    def kernel(self, kernel_new):
        kernel_new = utils.expand_kernel(kernel_new, self.optical_system.psf.shape)
        # center = np.array(kernel_new.shape, dtype=np.int32) // 2
        self._kernel_ft = hpc_utils.wrapped_fftn(kernel_new)
        # self._kernel_ft = self._kernel_ft * kernel_new.size  / (kernel_new[center] if kernel_new[center] != 0 else 1) # this gives a consistent noramlization for both notch and low-pass kernels
        self._kernel = kernel_new
        self.effective_kernels_ft = {}
        self._compute_effective_kernels_ft()

        self._compute_ssnri()

    def _compute_effective_otfs(self):
        _, self.effective_otfs = self.illumination.compute_effective_kernels(self.optical_system.psf, self.optical_system.psf_coordinates)
        # for otf_key in self.effective_otfs:
            # plt.imshow(np.log1p(np.abs(self.effective_otfs[otf_key][:, :, self.optical_system.otf.shape[2] // 2])))
            # plt.title(otf_key)
            # plt.show()

        self._compute_otf_sim()

    def _compute_otf_sim(self):
        self.otf_sim = np.zeros(self.optical_system.otf.shape)
        for m in self.effective_otfs:
            self.otf_sim += np.abs(self.effective_otfs[m])

    def _compute_order_ccM(self):
        Mr = self.illumination.Mr
        center = np.array(self.optical_system.otf.shape, dtype=np.int32) // 2
        block_size = self.effective_otfs.keys().__len__()//Mr

        self._ccM = np.zeros((Mr * block_size, Mr * block_size), dtype=np.complex128)
        # print("m to number matrix", self.illumination.m_to_number_matrix)
        for idx1 in self.effective_otfs.keys():
            for idx2 in self.effective_otfs.keys():
                if idx1[0] != idx2[0]:
                    continue
                r = idx1[0]
                m1 = idx1[1]
                m2 = idx2[1]
                m21 = tuple(xy2 - xy1 for xy1, xy2 in zip(m1, m2))
                if (r, m21) not in self.illumination.rearranged_indices:
                    continue
                self._ccM[self.illumination.m_to_number_matrix[idx1], self.illumination.m_to_number_matrix[idx2]] = self.effective_otfs[(r, m21)][*center]

    def _compute_error_matrix(self):
        self._error_matrix = self.illumination.phase_matrix_inverse_array_form.T.conjugate() @ self.illumination.phase_matrix_inverse_array_form
        self._error_matrix *= self.illumination.Mt

    def _compute_effective_kernels_ft(self):
        if np.isclose(self.kernel, self.optical_system.psf).all() and self.illumination_reconstruction is self.illumination:
            self.effective_kernels_ft = self.effective_otfs
        else:
            _, self.effective_kernels_ft = self.illumination_reconstruction.compute_effective_kernels(self.kernel, self.optical_system.psf_coordinates)

    def _compute_Dj(self):
        d_j = np.zeros(self.optical_system.otf.shape, dtype=np.complex128)
        for m in self.effective_otfs.keys():
            d_j += self.effective_otfs[m] * self.effective_kernels_ft[m].conjugate()   
        # plt.title("Dj")
        # plt.imshow(np.log(1 + 10**8 * np.abs(d_j)[:, :, 50]))
        # plt.show()
        d_j *= self.illumination.Mt
        return d_j

    def _compute_Vj(self):
        if self._ccM is None:
            self._compute_order_ccM()

        # print("ccM", np.round(self._ccM, 5))

        if self._error_matrix is None:
            self._compute_error_matrix()
        
        # print("error_matrix", np.round(self._error_matrix, 3))
        # print("phase_matrix", np.round(self.illumination.phase_matrix_array_form, 3))
        # print("inverse_matrix", np.round(self.illumination.phase_matrix_inverse_array_form, 3))
        # print("product", self.illumination.phase_matrix_inverse_array_form @ self.illumination.phase_matrix_array_form)
        v_j = np.zeros(self.optical_system.otf.shape, dtype=np.complex128)

        for idx1 in self.effective_otfs.keys():
            for idx2 in self.effective_otfs.keys():
                if idx1[0] != idx2[0]:
                    continue
                K1 = self.effective_kernels_ft[idx1]
                K2 = self.effective_kernels_ft[idx2]
                if self.imperfect_phase_shifts:
                    term =  K1 * K2.conjugate() * np.diag(np.diag(self._error_matrix))[self.illumination.m_to_number_matrix[idx1], self.illumination.m_to_number_matrix[idx2]] / (self.illumination.Mr * self.illumination.Mt)
                else: 
                    term = K1 * K2.conjugate() * self._ccM[self.illumination.m_to_number_matrix[idx1], self.illumination.m_to_number_matrix[idx2]]
                v_j += term
        v_j *= self.illumination.Mt
        # v_j *= self.illumination.Mt
        # plt.title("Vj")
        # plt.imshow(np.log(1 + 10**8 * np.abs(v_j)[:, :, 50]))
        # plt.show()
        return v_j

    def _compute_ssnri(self):
        # Only needed if effective otfs were deleted in a memory efficient mode
        if not self.effective_otfs:
            self._compute_effective_otfs()
        
        if not self.effective_kernels_ft:
            self._compute_effective_kernels_ft()

        self.dj = self._compute_Dj()
        self.vj = self._compute_Vj()
        ssnr = np.zeros(self.dj.shape, dtype=np.float64)
        mask = (self.vj != 0) * (self.dj != 0)
        numpy.putmask(ssnr, mask, np.abs(self.dj ** 2 / self.vj))
        self._ssnri = ssnr
        if self.save_memory:
            self.effective_otfs = {}
            self.effective_kernels_ft = {}

    def compute_full_ssnr(self, object_ft):
        return ((np.abs(self.dj * object_ft)) ** 2 /
                np.abs((np.amax(np.abs(object_ft)) * self.vj + self.optical_system.otf.size * self.readout_noise_variance * self.dj)))


    def compute_analytic_ssnri_volume(self, factor=10, volume_element=1):
        g2 = np.sum(self.optical_system.otf * self.optical_system.otf.conjugate()).real
        g0 = np.abs(np.amax(self.optical_system.otf))
        weights = np.array([harmonic.amplitude for harmonic in self.illumination.harmonics.values()])
        weighted2sum = np.sum(weights * weights.conjugate()).real
        volume = ((self.illumination.Mt * self.illumination.Mr) ** 2 * weighted2sum * g2 /
                  g0 * volume_element * factor)
        return volume

    def compute_total_signal_to_noise(self, factor=10, volume_element=1):
        mask = (self.dj != 0) * (self.vj != 0)
        total_signal_power = np.sum(np.abs(self.dj[mask]) ** 2)
        total_noise_power = np.sum(np.abs(self.vj[mask]))
        return total_signal_power / total_noise_power * volume_element * factor

    def compute_total_analytic_signal_to_noise(self, factor=10, volume_element=1):
        g2 = np.sum(self.optical_system.otf * self.optical_system.otf.conjugate()).real
        g4 = np.sum(self.optical_system.otf ** 2 * self.optical_system.otf.conjugate() ** 2).real
        g0 = np.abs(np.amax(self.optical_system.otf))
        weights = np.array([harmonic.amplitude for harmonic in self.illumination.harmonics.values()])
        weighted2sum = np.sum(weights * weights.conjugate()).real
        weighted4sum = np.sum(weights ** 2 * weights.conjugate() ** 2).real
        total = ((self.illumination.Mt * self.illumination.Mr) ** 2 * weighted4sum * g4 /
                 weighted2sum / g2 / g0 * volume_element * factor)
        return total

    def _find_threshold_value(self, stock, max, min, noise_level, ssnr_widefield):
        average = (max + min) / 2
        less_min = ssnr_widefield[(ssnr_widefield < min) * (self.ssnri > noise_level)]
        less_max = ssnr_widefield[(ssnr_widefield < max) * (self.ssnri > noise_level)]
        if less_max.size == less_min.size:
            return average
        less = ssnr_widefield[(ssnr_widefield < average) * (self.ssnri > noise_level)]
        sum_less = np.sum(less)
        fill = less.size * max - sum_less
        if fill > stock:
            return self._find_threshold_value(stock, average, min, noise_level, ssnr_widefield)
        else:
            return self._find_threshold_value(stock, max, average, noise_level, ssnr_widefield)

    def compute_cut_off_lateral(self):
        fR = 2 * self.optical_system.nm * np.sin(self.optical_system.alpha)
        fourier_peaks_wavevectors = np.array([spatial_wave.wavevector for spatial_wave in self.illumination.harmonics.values()])
        fI = np.max(np.array([(wavevector[0] ** 2 + wavevector[1] ** 2) ** 0.5 / (2 * np.pi) for wavevector in fourier_peaks_wavevectors]))
        return fR + fI

    def compute_ssnr_waterline_measure(self, factor=10):
        Widefield = SSNRWidefield2D if self.dimensionality == 2 else SSNRWidefield3D
        ssnr_widefield = Widefield(self.optical_system).ssnri
        diff = np.sum(self.ssnri - ssnr_widefield).real
        upper_estimate = np.abs(np.amax(self.ssnri - ssnr_widefield))
        noise_level = 10 ** -10 * np.abs(np.amax(self.ssnri))
        threshold = self._find_threshold_value(diff, upper_estimate, 0, noise_level, ssnr_widefield)
        measure = np.where((np.abs(ssnr_widefield) < threshold) * (np.abs(self.ssnri) > noise_level), np.abs(self.ssnri - ssnr_widefield), 0)
        measure = np.where(measure < threshold, measure, threshold)
        return np.sum(measure) * factor, threshold


class SSNRSIM2D(SSNRSIM):
    dimensionality = 2

    def ssnri_like_sectorial_average(self,  mask=None, degree_of_symmetry=1, theta0=0.):
        """
        Compute avergaged ssnri as <Dj^2> / <Vj> in a sector instead of <Dj^2 / Vj>
        """
        q_axes = self.optical_system.otf_frequencies
        dj = np.copy(self.dj)
        vj = np.copy(self.vj)
        if len(q_axes) != 2:
            raise AttributeError("PSF dimensionality is not equal to 2!")
        
        if mask is not None:
            d2ja = utils.average_mask(dj * dj.conjugate(), mask, shape='reduced')
            vja = utils.average_mask(vj, mask, shape='reduced')
            return np.nan_to_num(d2ja / vja)
        else:
            d2ja = average_rings2d(dj * dj.conjugate(), q_axes, degree_of_symmetry, theta0)
            vja = average_rings2d(vj, q_axes, degree_of_symmetry, theta0)
            return (d2ja / vja).real
        

    def ssnr_like_sectorial_average_from_image(self, image_ft, degree_of_symmetry=1, theta0=0.):
        if image_ft.ndim != self.dimensionality:
            raise ValueError("The image and SSNR calculator dimensions do not match.")

        center = np.array(image_ft.shape)//2
        # print(image_ft[*center])
        # print(self.dj[*center])
        f0 = image_ft[*center] / self.dj[*center]
        bj2 = np.abs(image_ft) ** 2

        obj2sa = average_rings2d(bj2, self.optical_system.otf_frequencies, degree_of_symmetry, theta0)    
        djsa = average_rings2d(np.copy(self.dj), self.optical_system.otf_frequencies, degree_of_symmetry, theta0)
        vjsa = average_rings2d(np.copy(self.vj), self.optical_system.otf_frequencies, degree_of_symmetry, theta0)

        numeric_noise = 10**-12
        # print('total_counts', f0)
        # noise_power_ra = vjra * f0 + image_ft.size * self.readout_noise_variance**2 * djra
        noise_power = vjsa * f0 + image_ft.size * self.readout_noise_variance**2 * djsa
        ssnr_sa = ((obj2sa - noise_power ) /
                    noise_power).real
        ssnr_sa = np.nan_to_num(ssnr_sa)
        ssnr_sa = np.where(djsa > numeric_noise, ssnr_sa, 0)
        
        return ssnr_sa.real


    def plot_effective_kernel_and_otf(self):
        Nx, Ny = self.optical_system.otf.shape
        fig, ax = plt.subplots()
        ax.plot(self.optical_system.otf_frequencies[0] / (2 * self.optical_system.NA), self.kernel_ft[:, Ny // 2], label="Kernel")
        ax.plot(self.optical_system.otf_frequencies[0] / (2 * self.optical_system.NA), self.optical_system.otf[:, Ny // 2], label="OTF")
        ax.set_title("Kernel vs OTF")
        ax.set_xlabel("$f_r, \\frac{2NA}{\lambda}$")
        ax.set_ylabel("OTF/K, u.e.")
        ax.set_xlim(-2, 2)
        ax.set_ylim(0, 1)
        ax.legend()
        ax.grid()
        plt.show()

    def imshow_effective_kernel_and_otf(self, m=(0, (0, 0))):
        Nx, Ny = self.optical_system.otf.shape
        scaled_frequencies = self.optical_system.otf_frequencies / (2 * self.optical_system.NA)
        fig, ax = plt.subplots(2)
        ax[0].set_title("OTF")
        ax[0].imshow(self.optical_system.effective_otfs[m],
                     extent=(scaled_frequencies[0][0], scaled_frequencies[0][-1], scaled_frequencies[1][0], scaled_frequencies[1][-1]))
        ax[1].set_title("Kernel")
        ax[1].imshow(self.effective_kernels_ft[m],
                     extent=(scaled_frequencies[0][0], scaled_frequencies[0][-1], scaled_frequencies[1][0], scaled_frequencies[1][-1]))


class SSNRSIM3D(SSNRSIM):
    dimensionality = 3

    def __init__(self, illumination: PlaneWavesSIM,
                 optical_system:OpticalSystems.OpticalSystem,
                 kernel: np.ndarray=None,
                 readout_noise_variance:float=0,
                 effective_otfs={},
                 effective_kernels_ft={},
                 save_memory=False, 
                 illumination_reconstruction=None, 
                 imperfect_phase_shifts=False
                 ):
        
        if kernel is not None and kernel.ndim == 2:
            kernel = kernel[..., None]

        super().__init__(illumination=illumination,
                         optical_system=optical_system,
                         kernel=kernel,
                         readout_noise_variance=readout_noise_variance,
                         effective_otfs=effective_otfs,
                         effective_kernels_ft=effective_kernels_ft,
                         save_memory=save_memory,
                         illumination_reconstruction=illumination_reconstruction,
                         imperfect_phase_shifts=imperfect_phase_shifts
                         )

        
    def ssnr_like_sectorial_average(self, number_of_samples=None, mask=None):
        """
        Compute ring avergaged ssnri as <Dj^2> / <Vj> instead of <Dj^2 / Vj>
        """
        q_axes = self.optical_system.otf_frequencies
        dj = np.copy(self.dj)
        vj = np.copy(self.vj)
        
        if len(q_axes) != 3:
            raise AttributeError("PSF dimension is not equal to 3!")

        averaged_slices = []
        for i in range(dj.shape[2]):
            if mask is not None:
                dja = utils.average_mask(dj[i], mask, shape='reduced')
                vja = utils.average_mask(vj[i], mask, shape='reduced')
                averaged_slices.append(np.nan_to_num(dja**2 / vja))
            else:
                averaged_slices.append(average_rings2d(dj[i]**2, q_axes, number_of_samples=number_of_samples) / average_rings2d(vj[i], q_axes, number_of_samples=number_of_samples))
        return np.array(averaged_slices)

    def ssnr_like_sectorial_average_from_image(self, image_ft, degree_of_symmetry=1, theta0=0., axis=2):
        """
        Compute the SSNR-like sectorial average from an image, processing slice by slice.

        The 3-D volume is traversed one 2-D plane at a time, where each plane is
        orthogonal to *axis*.  For every plane the same formula as in the 2-D
        version is applied:

            SSNR_sa = (<|B_j|²>_sa - noise_power_sa) / noise_power_sa

        where the averages are sectorial ring averages computed with
        ``average_rings2d``.

        Parameters
        ----------
        image_ft : np.ndarray, shape (Nx, Ny, Nz)
            Fourier transform of the observed image.
        degree_of_symmetry : int, optional
            Rotational degree of symmetry passed to ``average_rings2d`` (default 1).
        theta0 : float, optional
            Starting angle (radians) of the sector passed to ``average_rings2d``
            (default 0.).
        axis : int {0, 1, 2} or str {'x', 'y', 'z'}, optional
            Axis along which the volume is sliced.  The two remaining axes form
            the lateral plane on which the ring average is computed (default 2 / 'z').

        Returns
        -------
        np.ndarray
            Array of shape ``(N_slices, N_rings)`` where ``N_slices`` is the
            length of *image_ft* along *axis* and ``N_rings`` is the number of
            radial bins returned by ``average_rings2d``.
        """
        if image_ft.ndim != self.dimensionality:
            raise ValueError("The image and SSNR calculator dimensions do not match.")
        _axis_aliases = {'x': 0, 'y': 1, 'z': 2}
        if isinstance(axis, str):
            if axis not in _axis_aliases:
                raise ValueError(f"axis string must be 'x', 'y', or 'z', got {axis!r}.")
            axis = _axis_aliases[axis]
        if axis not in (0, 1, 2):
            raise ValueError("axis must be 0, 1, or 2 (or 'x', 'y', 'z').")

        q_axes = self.optical_system.otf_frequencies  # tuple of 3 frequency arrays
        # Pick the two transverse frequency axes (the ones NOT sliced along)
        lateral_axes_idx = [i for i in range(3) if i != axis]
        q_lateral = (q_axes[lateral_axes_idx[0]], q_axes[lateral_axes_idx[1]])

        # Move the averaging axis to the last position for uniform indexing
        img = np.moveaxis(image_ft, axis, -1)
        dj = np.moveaxis(np.copy(self.dj), axis, -1)
        vj = np.moveaxis(np.copy(self.vj), axis, -1)

        n_slices = img.shape[-1]
        center_full = np.array(image_ft.shape) // 2
        # Centre of the full 3-D array, used to estimate f0 from the DC component
        center_slice = (center_full[lateral_axes_idx[0]], center_full[lateral_axes_idx[1]])
        center_along_axis = center_full[axis]

        numeric_noise = 1e-12

        # Estimate the total photon count f0 from the DC component of the
        # centre slice — same approach as the 2-D version.  Done once before
        # the loop so every slice (including those before centre_along_axis)
        # can use it.
        dc_dj = dj[:, :, center_along_axis][center_slice]
        dc_img = img[:, :, center_along_axis][center_slice]
        f0 = dc_img / dc_dj if np.abs(dc_dj) > numeric_noise else 0.0

        averaged_slices = []

        for i in range(n_slices):
            img_sl = img[:, :, i]
            dj_sl = dj[:, :, i]
            vj_sl = vj[:, :, i]

            bj2 = np.abs(img_sl) ** 2

            obj2sa = average_rings2d(bj2, q_lateral,  degree_of_symmetry, theta0)
            djsa = average_rings2d(dj_sl, q_lateral, degree_of_symmetry, theta0)
            vjsa = average_rings2d(vj_sl, q_lateral, degree_of_symmetry, theta0)

            noise_power = vjsa * f0 + image_ft.size * self.readout_noise_variance ** 2 * djsa
            ssnr_sa = ((obj2sa - noise_power) / noise_power).real
            ssnr_sa = np.nan_to_num(ssnr_sa)
            ssnr_sa = np.where(np.abs(djsa) > numeric_noise, ssnr_sa, 0)

            averaged_slices.append(ssnr_sa)

        return np.array(averaged_slices).T

    def compute_cut_off_axial(self):
        nm = self.optical_system.nm
        ns = self.optical_system.ns
        fO = (ns - np.sqrt(ns**2 - self.optical_system.NA**2))
        fourier_peaks_wavevectors = np.array([spatial_wave.wavevector for spatial_wave in self.illumination.harmonics.values()])
        fI = np.max(np.array([wavevector[2] ** 2 for wavevector in fourier_peaks_wavevectors])) ** 0.5 / (2 * np.pi)
        return fO + fI
    
    def plot_effective_kernel_and_otf(self, m=(0, (0, 0, 0))):
        fig, ax = plt.subplots(1, 2)

        # plt.imshow(np.log1p(np.abs(self.effective_kernels_ft[m][:, :, self.optical_system.otf.shape[2] // 2])))
        # plt.show()
        # plt.imshow(np.log1p(np.abs(self.effective_otfs[m][:, :, self.optical_system.otf.shape[2] // 2])))
        # plt.show()
        ax[0].set_title("Kernel")
        ax[1].set_title("OTF")
        ax[0].set_xlabel("$f_r, \\frac{2NA}{\lambda}$")
        ax[1].set_xlabel("$f_r, \\frac{2NA}{\lambda}$")
        ax[0].set_ylabel("$f_r, \\frac{2NA}{\lambda}$")
        slider = utils.wrap_axes3d(ax, [self.effective_kernels_ft[m], self.effective_otfs[m]], mode='log1p',  extent=[-4, 4, -4, 4])
        return slider         

class SSNRSIMGLS(SSNRSIM):
    def __init__(self,
                 illumination, 
                 optical_system, 
                 kernel=None, 
                 readout_noise_variance=0, 
                 save_memory=False, 
                 illumination_reconstruction=None, 
                 imperfect_phase_shifts=False, 
                 neglect_cross_correlation=True):
        utils.validate_init_types(
            illumination=(illumination, PlaneWavesSIM),
            optical_system=(optical_system, OpticalSystems.OpticalSystem),
            readout_noise_variance=(readout_noise_variance, (int, float, np.integer, np.floating)),
            save_memory=(save_memory, bool),
            imperfect_phase_shifts=(imperfect_phase_shifts, bool),
            neglect_cross_correlation=(neglect_cross_correlation, bool),
        )
        if kernel is not None and not isinstance(kernel, np.ndarray):
            raise TypeError(f"kernel must be of type ndarray when provided, got {type(kernel).__name__}.")
        if illumination_reconstruction is not None and not isinstance(illumination_reconstruction, PlaneWavesSIM):
            raise TypeError(
                "illumination_reconstruction must be of type PlaneWavesSIM when provided, "
                f"got {type(illumination_reconstruction).__name__}."
            )
        self._mixing_matrix = None
        self._diagonalizing_matrix = None
        self.neglect_cross_correlation = neglect_cross_correlation
        super().__init__(illumination, 
                         optical_system, 
                         kernel=kernel,
                         readout_noise_variance=readout_noise_variance,
                         save_memory=save_memory,
                         illumination_reconstruction=illumination_reconstruction,
                         imperfect_phase_shifts=imperfect_phase_shifts, 
                         )

    def _compute_mixing_matrix(self):
        if not self.imperfect_phase_shifts:
            self._mixing_matrix = self.illumination.Mt * np.linalg.inv(self._ccM)
        else:
            if self.neglect_cross_correlation:
                self._mixing_matrix = self.illumination.Mr * np.linalg.inv(np.diag(np.diag(self._error_matrix)))
            else:
                ...
            # print("Phase matrix inverse", np.round(self.illumination.phase_matrix_inverse_array_form, 5))
            # print("CCM inverse", np.round(np.linalg.inv(self._ccM), 5))
            # print("Error matrix", np.round(self._error_matrix, 5))
            # print("Mixing matrix", np.round(self._mixing_matrix, 5))

    
    def _compute_diagonalizing_matrix(self):
        self._diagonalizing_matrix = np.linalg.eigh(self._ccM)[1]

    @property 
    def ccM(self):
        return self._ccM
    
    @property
    def mixing_matrix(self):
        return self._mixing_matrix
    
    @property
    def diagonalizing_matrix(self):
        return self._diagonalizing_matrix
    
    def _compute_effective_kernels_ft(self):

        if self._ccM is None:
            self._compute_order_ccM()

        if self.imperfect_phase_shifts:
            if self._error_matrix is None:
                self._compute_error_matrix()
        
        if self._mixing_matrix is None:
            self._compute_mixing_matrix()

        if self._diagonalizing_matrix is None:
            self._compute_diagonalizing_matrix()

        if np.isclose(self.kernel, self.optical_system.psf).all() and self.illumination_reconstruction is self.illumination:
            effective_kernels_uncorrelated_ft = self.effective_otfs
        else: 
            effective_kernels_uncorrelated_ft = self.illumination_reconstruction.compute_effective_kernels(self.kernel, self.optical_system.psf_coordinates)[1]
        
        for m in self.effective_otfs.keys():
            row = self.illumination.m_to_number_matrix[m]
            effective_kernel_ft = np.zeros(self.optical_system.otf.shape, dtype=np.complex128)
            for idx in self.effective_otfs.keys():
                effective_kernel_ft += self._mixing_matrix[row, self.illumination.m_to_number_matrix[idx]] * effective_kernels_uncorrelated_ft[idx]
            self.effective_kernels_ft[m] = effective_kernel_ft
            # plt.imshow(np.abs(self.effective_kernels_ft[m]))
            # plt.title(m)
            # plt.show()
class SSNRSIMGLS2D(SSNRSIMGLS, SSNRSIM2D):
    dimensionality = 2
    def __init__(self,
                illumination: IlluminationPlaneWaves2D,
                optical_system: OpticalSystems.OpticalSystem2D,
                kernel=None,
                readout_noise_variance=0,
                save_memory=False,
                illumination_reconstruction=None, 
                imperfect_phase_shifts=False,
                neglect_cross_correlation=True):

        super().__init__(illumination,
                         optical_system, 
                         kernel=kernel, 
                         readout_noise_variance=readout_noise_variance, 
                         save_memory=save_memory, 
                         illumination_reconstruction=illumination_reconstruction, 
                         imperfect_phase_shifts=imperfect_phase_shifts,
                         neglect_cross_correlation=neglect_cross_correlation)


class SSNRSIMGLS3D(SSNRSIMGLS, SSNRSIM3D):
    dimensionality = 3

    def __init__(self,
                illumination: IlluminationPlaneWaves3D,
                optical_system: OpticalSystems.OpticalSystem3D,
                kernel=None,
                readout_noise_variance=0,
                save_memory=False,
                illumination_reconstruction=None, 
                imperfect_phase_shifts=False,
                neglect_cross_correlation=True):
        self.numeric_noise = 1e-3
        super().__init__(illumination, 
                         optical_system, 
                         kernel=kernel, 
                         readout_noise_variance=readout_noise_variance, 
                         save_memory=save_memory, 
                         illumination_reconstruction=illumination_reconstruction, 
                         imperfect_phase_shifts=imperfect_phase_shifts,
                         neglect_cross_correlation=neglect_cross_correlation)

class SSNRSIM2D4F(SSNRSIM2D):
    """
    SSNR of the reduced scheme [widefield, one structured image per rotation], for the three
    reconstructions of Reconstructor.ReconstructorFourierDomain2D4F.reconstruct(scheme=...).

    Notation (per rotation r, band frequency q, K = illumination wavevector, p = intensity weight):
        w(x)    = |g(x)|^2
        D(q)    = |g(q)|^2 + sum_r [kernel_r(q) + kernel_r(-q)]       (3x3 'Dj' before normalisation)
        D_r(q)  = D(q) - kernel_r(-q)                                 (D without rotation r's own mirror band)

    Band kernels (= 1 / variance of the band estimate, cross-covariances neglected):
        '3x3' : plus/minus bands
                Var = [ 1/(p^2 w(q-K)) + 1/w(q-K)   + |a_m|^2 / w(q-2K)   ] / |a_p|^2
        '4x3' : '3x3' + one centre band per rotation (S(q) used for the central f(q)):
                Var_c = 1/(p^2 w(q)) + |a_m|^2/w(q-K) + |a_p|^2/w(q+K)
                -> kernel_c = p^2 w(q) w(q-K) w(q+K) / [ w(q-K) w(q+K) + p^2 w(q) (|a_m|^2 w(q+K) + |a_p|^2 w(q-K)) ]
                   (= S57; at q = 0, p = 1: g(K)^2 / (2 a^2 + g(K)^2), S58)
        '6x4' : '4x3' centre bands + improved plus/minus bands
                Var = [ 1/(p^2 w(q-K)) + 1/D_r(q-K) + |a_m|^2 / D_r(q-2K) ] / |a_p|^2
                 the widefield estimates of f(q-K), f(q-2K) are replaced by the full first-pass
                 estimates, so their noise is 1/D instead of 1/w; used on the '3x3' support
                 (|g(q-K)|, |g(q-2K)| > numeric_noise).

    Dominant terms: where many bands overlap at q-K, D_r(q-K) >> p^2 w(q-K), and with
    D_r(q-2K) ~ w(q-2K) the '6x4' kernel tends to
        p^2 |a_p|^2 w(q-K) w(q-2K) / ( w(q-2K) + p^2 |a_m|^2 w(q-K) ),
    i.e. the '3x3' kernel with (1 + p^2) -> 1: a gain of (1 + p^2) (= 2 for p = 1) at the
    highest frequencies. At mid frequencies the 1/D_r(q-K) term is not negligible, so the
    full three-term expression is used.
    """

    SCHEMES = ('3x3', '4x3', '6x4')

    def __init__(self, illumination: PlaneWavesSIM,
                 optical_system: OpticalSystems.OpticalSystem,
                 kernel: np.ndarray = None,
                 readout_noise_variance: float = 0,
                 effective_otfs={},
                 effective_kernels_ft={},
                 save_memory=False,
                 illumination_reconstruction=None,
                 imperfect_phase_shifts=False,
                 p=1,
                 numeric_noise=1e-3,
                 scheme='3x3'
                 ):
        if scheme not in self.SCHEMES:
            raise ValueError(f"scheme must be one of {self.SCHEMES}, got {scheme!r}")
        # p is an intensity weighting parameter
        self.p = p
        self.numeric_noise = numeric_noise
        self.scheme = scheme

        illumination_expanded = IlluminationNPhotonSIM2D.init_from_linear_illumination(illumination, nphoton=2)
        for harmonic in illumination_expanded.harmonics:
            illumination_expanded.harmonics[harmonic].amplitude = 1
        effective_kernels_ft = illumination_expanded.compute_effective_kernels(optical_system.psf, optical_system.psf_coordinates)[1]

        super().__init__(illumination,
                         optical_system,
                         kernel=kernel,
                         readout_noise_variance=readout_noise_variance,
                         effective_otfs=effective_otfs,
                         effective_kernels_ft=effective_kernels_ft,
                         save_memory=save_memory,
                         illumination_reconstruction=illumination_reconstruction,
                         imperfect_phase_shifts=imperfect_phase_shifts)
        self._compute_ssnri()

    # ------------------------------------------------------------------ helpers
    def _shift_by_k(self, array_ft, r, steps):
        """shifted(q) = array_ft(q - steps*K_r), same convention as in the reconstructor."""
        if not hasattr(self, '_phase_modulation_patterns'):
            self._phase_modulation_patterns = self.illumination.get_phase_modulation_patterns(self.optical_system.psf_coordinates)
        pattern = self._phase_modulation_patterns[r, (-2, 0)]
        modulation = pattern.conjugate() ** steps if steps >= 0 else pattern ** (-steps)
        return hpc_utils.wrapped_fftn(hpc_utils.wrapped_ifftn(array_ft) * modulation)

    def _amplitudes(self, r):
        a0 = self.illumination.harmonics[(r, (0, 0))].amplitude
        a_m = self.illumination.harmonics[(r, (-2, 0))].amplitude / a0
        a_p = self.illumination.harmonics[(r, (2, 0))].amplitude / a0
        return a_m, a_p

    def _kernel_plus_3x3(self, r):
        """Original 3x3 band kernel of rotation r (unchanged)."""
        otf_m = self.effective_kernels_ft[(r, (-2, 0))]     # g(q - K)
        otf_mm = self.effective_kernels_ft[(r, (-4, 0))]    # g(q - 2K)
        a_m, a_p = self._amplitudes(r)
        return (np.abs(self.p)**2 * np.abs(otf_mm)**2 * np.abs(otf_m)**2 * np.abs(a_p)**2
                / ((np.abs(self.p)**2 + 1) * np.abs(otf_mm)**2 + np.abs(self.p)**2 * np.abs(otf_m)**2 * np.abs(a_m)**2 + self.numeric_noise))

    def _kernel_plus_6x4(self, r, D_without_own_mirror):
        """6x4 band kernel of rotation r:  |a_p|^2 / ( 1/(p^2 w(q-K)) + 1/D_r(q-K) + |a_m|^2/D_r(q-2K) )."""
        w_S = np.abs(self.effective_kernels_ft[(r, (-2, 0))])**2                        # w(q - K)
        D_at_q_minus_K = np.clip(self._shift_by_k(D_without_own_mirror, r, +1).real, 0, None)
        D_at_q_minus_2K = np.clip(self._shift_by_k(D_without_own_mirror, r, +2).real, 0, None)
        a_m, a_p = self._amplitudes(r)
        tiny = self.numeric_noise**2
        support = np.where((np.abs(self.effective_kernels_ft[(r, (-2, 0))]) > self.numeric_noise)
                           & (np.abs(self.effective_kernels_ft[(r, (-4, 0))]) > self.numeric_noise), 1, 0)
        return support * np.abs(a_p)**2 / (1 / (np.abs(self.p)**2 * w_S + tiny)
                                           + 1 / (D_at_q_minus_K + tiny)
                                           + np.abs(a_m)**2 / (D_at_q_minus_2K + tiny))

    def _kernel_centre(self, r):
        """Centre band of rotation r (S57):  1 / [ 1/(p^2 w(q)) + |a_m|^2/w(q-K) + |a_p|^2/w(q+K) ]."""
        otf_0 = self.effective_kernels_ft[(0, (0, 0))]
        otf_m = self.effective_kernels_ft[(r, (-2, 0))]
        otf_p = self.effective_kernels_ft[(r, (2, 0))]
        w_0, w_m1, w_p1 = np.abs(otf_0)**2, np.abs(otf_m)**2, np.abs(otf_p)**2
        a_m, a_p = self._amplitudes(r)
        p2 = np.abs(self.p)**2
        support = np.where((np.abs(otf_0) > self.numeric_noise) & (np.abs(otf_m) > self.numeric_noise)
                           & (np.abs(otf_p) > self.numeric_noise), 1, 0)
        return support * p2 * w_0 * w_m1 * w_p1 / (w_m1 * w_p1 + p2 * w_0 * (np.abs(a_m)**2 * w_p1 + np.abs(a_p)**2 * w_m1)
                                                   + self.numeric_noise**2)

    # ------------------------------------------------------------------ SSNR
    def _compute_Dj(self):
        norm = self.illumination.Mr + 1
        zero_band = np.abs(self.effective_kernels_ft[(0, (0, 0))])**2

        kernels_3x3 = [self._kernel_plus_3x3(r) for r in range(self.illumination.Mr)]
        dj_3x3 = np.copy(zero_band)
        for kernel_plus in kernels_3x3:
            dj_3x3 += kernel_plus + np.flip(kernel_plus, axis=(0, 1))

        centre_bands = sum(self._kernel_centre(r) for r in range(self.illumination.Mr))

        match self.scheme:
            case '3x3':
                dj = dj_3x3
            case '4x3':
                dj = dj_3x3 + centre_bands
            case '6x4':
                dj = np.copy(zero_band) + centre_bands
                for r, kernel_3x3 in enumerate(kernels_3x3):
                    D_without_own_mirror = dj_3x3 - np.flip(kernel_3x3, axis=(0, 1))
                    kernel_plus = self._kernel_plus_6x4(r, D_without_own_mirror)
                    dj += kernel_plus + np.flip(kernel_plus, axis=(0, 1))

        return (4 / (self.p + 1)**2 * dj / norm).astype(np.complex128)

    def _compute_Vj(self):
        return self.dj
    
class SSNRSIM2D6F(SSNRSIM2D):
    def __init__(self, illumination: PlaneWavesSIM,
                 optical_system:OpticalSystems.OpticalSystem,
                 kernel: np.ndarray=None,
                 readout_noise_variance:float=0,
                 effective_otfs={},
                 effective_kernels_ft={},
                 save_memory=False, 
                 illumination_reconstruction=None, 
                 imperfect_phase_shifts=False, 
                 numeric_noise=1e-3
                 ):
        self.numeric_noise = numeric_noise

        illumination_expanded = IlluminationNPhotonSIM2D.init_from_linear_illumination(illumination, nphoton=2)
        for harmonic in illumination_expanded.harmonics:
            illumination_expanded.harmonics[harmonic].amplitude = 1
        effective_kernels_ft = illumination_expanded.compute_effective_kernels(optical_system.psf, optical_system.psf_coordinates)[1]
    
        super().__init__(illumination, 
                         optical_system, 
                         kernel=kernel, 
                         readout_noise_variance=readout_noise_variance, 
                         effective_otfs=effective_otfs, 
                         effective_kernels_ft=effective_kernels_ft, 
                         save_memory=save_memory, 
                         illumination_reconstruction=illumination_reconstruction, 
                         imperfect_phase_shifts=imperfect_phase_shifts)
        self._compute_ssnri()

    def _compute_Dj(self):
        dj = np.zeros(self.optical_system.otf.shape, dtype=np.complex128)
        norm = 2 * self.illumination.Mr
        dj += norm * np.abs(self.effective_kernels_ft[(0, (0, 0))])**2 
        for r in range(self.illumination.Mr):
            otf_p = self.effective_kernels_ft[(r, (2, 0))]
            otf_m = self.effective_kernels_ft[(r, (-2, 0))]
            otf_pp = self.effective_kernels_ft[(r, (4, 0))]
            otf_mm = self.effective_kernels_ft[(r, (-4, 0))]
            a0 = self.illumination.harmonics[(r, (0, 0))].amplitude 
            a_m = self.illumination.harmonics[(r, (-2, 0))].amplitude / a0 
            a_p = self.illumination.harmonics[(r, (2, 0))].amplitude / a0 
            kernel_plus = 2 * np.abs(otf_mm)**2 * np.abs(otf_m)**2 * np.abs(a_p)**2 / (np.abs(otf_mm)**2 + np.abs(otf_m)**2 * np.abs(a_m)**2 + self.numeric_noise)
            dj += kernel_plus
            dj += np.flip(kernel_plus, axis=(0, 1)).conjugate()
        return dj / norm

    def _compute_Vj(self):
        return self.dj