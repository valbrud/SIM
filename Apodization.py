"""
Apodization.py

This module provides apodization methods for band-limited imaging systems.
Apodization functions suppress artifacts near the frequency support boundary, improving
image quality in widefield, confocal, point-scanning, and SIM modalities.

Classes:
    TriangularApodization - Apodization based on triangular (linear roll-off) weighting of the transfer function.
    TriangularApodizationSIM - Triangular apodization specialized for SIM effective transfer functions.
    AutocorrelationApodization - Abstract base for autoconvolution-based optimal apodization (Stallinga et al., 2022).
    AutocorrelationApodizationWidefield - Autoconvolution apodization for widefield microscopy.
    AutocorrelationApodizationPointScanning - Autoconvolution apodization for point-scanning modalities.
    AutocorrelationApodizationSIM - Autoconvolution apodization base for SIM (dimension-specific).
    AutocorrelationApodizationSIM2D - 2D autoconvolution apodization for SIM.
    AutocorrelationApodizationSIM3D - 3D autoconvolution apodization for SIM using Ewald sphere construction.

Functions:
    _build_edwald_sphere_mask - Build a spherical mask in frequency domain representing the Ewald sphere.
"""

import os.path
import sys

from numpy.ma import filled

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.append(project_root)
sys.path.append(current_dir)

import Illumination
from OpticalSystems import OpticalSystem2D, OpticalSystem3D, OpticalSystem
from abc import ABC, abstractmethod
import hpc_utils, utils
import numpy as np
import scipy 
from VectorOperations import VectorOperations
import matplotlib.pyplot as plt
from Dimensions import DimensionMetaAbstract
from OpticalSystems import System4f3DCoherent, System4f3D
from SSNRCalculator import SSNRSIM2D, SSNRSIM3D

class ApodizationSIM(metaclass=DimensionMetaAbstract):
    def __init__(self, optical_system: OpticalSystem, illumination: Illumination.PlaneWavesSIM, plane_wave_wavevectors: list[np.ndarray], Ndense: int = 201):
        utils.validate_init_types(
            optical_system=(optical_system, OpticalSystem),
            illumination=(illumination, Illumination.PlaneWavesSIM),
            Ndense=(Ndense, (int, np.integer)),
        )
        if plane_wave_wavevectors is not None and not isinstance(plane_wave_wavevectors, (list, tuple)):
            raise TypeError(
                "plane_wave_wavevectors must be of type list or tuple when provided, "
                f"got {type(plane_wave_wavevectors).__name__}."
            )
        self.optical_system = optical_system
        self.illumination = illumination
        if plane_wave_wavevectors: 
            self.plane_wave_wavevectors = plane_wave_wavevectors
        else: 
            self.plane_wave_wavevectors = []
            if not illumination.source_electromagnetic_plane_waves and not plane_wave_wavevectors:
                raise ValueError("Plane wave wavevectors required.")
            for plane_wave in illumination.source_electromagnetic_plane_waves:
                self.plane_wave_wavevectors.append(plane_wave.wavevector)
            
        self.Ndense = Ndense
        self.grid_coordinates = None
        self._apodization_function = None   

    @abstractmethod
    def _get_dense_grid(self):
        pass 
    
    @abstractmethod
    def _compute_ideal_ctf_support(self):
        pass 
    
    def _interpolate_to_system_grid(self, transfer_function_dense):
        interpolator = scipy.interpolate.RegularGridInterpolator(self.grid_coordinates, transfer_function_dense, method='linear',
                                                                bounds_error=True,
                                                                fill_value=0.)
        
        return interpolator(self.optical_system.q_grid.flatten()).reshape(self.optical_system.otf.shape)
    
class ApodizationSIM2D(ApodizationSIM):
    dimensionality = 2
    def __init__(self, optical_system: OpticalSystem2D, illumination: Illumination.IlluminationPlaneWaves2D, plane_wave_wavevectors: list[np.ndarray] = None, Ndense: int = 201):
            if self.dimensionality != optical_system.dimensionality:
                raise ValueError("The optical system and apodization dimensions do not match.")
            super().__init__(optical_system, illumination, plane_wave_wavevectors, Ndense=Ndense)

    def _get_dense_grid(self):
        qx, qy = self.optical_system.otf_frequencies
        qx_min, qx_max = qx.min(), qx.max()
        qy_min, qy_max = qy.min(), qy.max()
        Nx, Ny = max(self.Ndense, len(qx)), max(self.Ndense, len(qy))
        qx_dense = np.linspace(qx_min, qx_max, Nx)
        qy_dense = np.linspace(qy_min, qy_max, Ny)
        self.grid_coordinates = (qx_dense, qy_dense)
        return np.stack(np.meshgrid(qx_dense, qy_dense, indexing='ij'), axis=-1)

    def _compute_ideal_ctf_support(self):
        ideal_ctf_support = np.zeros(self._get_dense_grid().shape[:-1], dtype=np.float64)
        grid = self._get_dense_grid()

        for Mr in range(self.illumination.Mr):
            for plane_wave_wavevector in self.plane_wave_wavevectors:
                wavevector = np.copy(plane_wave_wavevector)[:2]
                wavevector = VectorOperations.rotate_vector2d(np.copy(wavevector), self.illumination.angles[Mr])
                circular_mask = utils.build_circular_mask(grid, wavevector / (2 * np.pi), self.optical_system.NA / np.sin(self.optical_system.alpha))
                ideal_ctf_support[circular_mask] = 1

        return ideal_ctf_support
    
class ApodizationSIM3D(ApodizationSIM):
    dimensionality = 3
    def __init__(self, optical_system: OpticalSystem3D, illumination: Illumination.IlluminationPlaneWaves3D, plane_wave_wavevectors: list[np.ndarray] = None, Ndense: int = 201):
        if self.dimensionality != optical_system.dimensionality:
            raise ValueError("The optical system and apodization dimensions do not match.")
        super().__init__(optical_system, illumination, plane_wave_wavevectors, Ndense=Ndense)

    def _get_dense_grid(self):
        qx, qy, qz = self.optical_system.otf_frequencies
        qx_min, qx_max = qx.min(), qx.max()
        qy_min, qy_max = qy.min(), qy.max()
        qz_min, qz_max = qz.min(), qz.max()
        Nx, Ny, Nz = max(self.Ndense, len(qx)), max(self.Ndense, len(qy)), max(self.Ndense, len(qz))
        qx_dense = np.linspace(qx_min, qx_max, Nx)
        qy_dense = np.linspace(qy_min, qy_max, Ny)
        qz_dense = np.linspace(qz_min, qz_max, Nz)
        self.grid_coordinates = (qx_dense, qy_dense, qz_dense)
        return np.stack(np.meshgrid(qx_dense, qy_dense, qz_dense, indexing='ij'), axis=-1)
    

    
class TriangularApodization(metaclass=DimensionMetaAbstract):
    """
    Apodization based on triangular (linear roll-off) weighting of a band-limited transfer function.
    The apodization function equals (1 - r/r_edge)^power, where r is the radial ratio
    to the transfer function support boundary.

    Attributes:
        transfer_function (np.ndarray): The band-limited transfer function to apodize.
        apodization_function (np.ndarray): Computed apodization weights.
        power (float): Exponent controlling the roll-off steepness.
    """
    def __init__(self, transfer_function, power=1):
        utils.validate_init_types(
            transfer_function=(transfer_function, np.ndarray),
            power=(power, (int, float, np.integer, np.floating)),
        )
        self._transfer_function = transfer_function
        self._apodization_function = None
        self._power = power

        self._compute_apodization_function()

    @property
    def transfer_function(self):
        return self._transfer_function
    
    @property
    def apodization_function(self):
        return self._apodization_function ** self._power
    
    @property
    def power(self):
        return self._power
    
    @power.setter
    def power(self, new_power):
        self._power = new_power
    
    def _compute_apodization_function(self, **kwargs):
        """
        Computes the apodization function for the given band-limited transfer function.
        """
        transfer_function_mask = np.where(np.abs(self.transfer_function) > 10**-10, 1, 0)
        # _, _, slider=utils.imshow3D(transfer_function_mask, cmap='gray', vmin=0, vmax=1)
        # plt.imshow(np.log1p(10**8 *transfer_function_mask), vmin=0)
        # plt.show()
        interior_mask = scipy.ndimage.binary_dilation(transfer_function_mask, iterations=1)
        surface_mask = ~transfer_function_mask & interior_mask
        triangular_function = utils.radial_ratio(self.transfer_function, surface_mask)
        triangular_function = np.nan_to_num(triangular_function)
        self._apodization_function = np.where(triangular_function<=1+1e-10, 1-triangular_function, 0)
        if (np.array(self.optical_system.otf.shape) < self.Ndense).any():
            self._apodization_function = self._interpolate_to_system_grid(self._apodization_function)
        # _, _, slider=utils.imshow3D(self._apodization_function, cmap='gray', vmin=0, vmax=1)
        # plt.show()
        # plt.imshow(self._apodization_function)
        # plt.show()  

class TriangularApodization2D(TriangularApodization):
    dimensionality = 2

class TriangularApodization3D(TriangularApodization):
    dimensionality = 3

class TriangularApodizationSIM(ApodizationSIM, TriangularApodization):
    """
    Triangular apodization specialized for SIM: computes the effective transfer function 
    from a sum of effective OTFs, then applies the triangular roll-off.
    """
    def __init__(self, optical_system: OpticalSystem, illumination: Illumination.PlaneWavesSIM, power=1, noise_cutoff=10**-4, Ndense=201):
        utils.validate_init_types(
            optical_system=(optical_system, OpticalSystem),
            illumination=(illumination, Illumination.PlaneWavesSIM),
            power=(power, (int, float, np.integer, np.floating)),
            noise_cutoff=(noise_cutoff, (int, float, np.integer, np.floating)),
            Ndense=(Ndense, (int, np.integer)),
        )
        super().__init__(optical_system, illumination, plane_wave_wavevectors=None, Ndense=Ndense)
        effective_otf = np.zeros(self._get_dense_grid().shape[:-1], dtype=np.float64)
        for r in range(self.illumination.Mr):
            ctf_support_one_rotation = self._compute_ideal_ctf_support(r=r)
            effective_otf_one_rotation= scipy.signal.convolve(ctf_support_one_rotation, np.flip(ctf_support_one_rotation).conjugate(), mode='same')
            effective_otf += np.where(effective_otf_one_rotation > noise_cutoff, effective_otf_one_rotation, 0)
        effective_otf /= np.amax(effective_otf)
        # fig, ax, slider = utils.imshow3D(np.where(effective_otf, , cmap='gray', mode='log1p', vmin=noise_cutoff, vmax=1)
        # plt.show()
        TriangularApodization.__init__(self, effective_otf, power=power)

class TriangularApodizationSIM2D(TriangularApodizationSIM, ApodizationSIM2D):
    dimensionality = 2
    def __init__(self, optical_system: OpticalSystem2D, illumination: Illumination.IlluminationPlaneWaves2D, power=1, noise_cutoff=10**-4, Ndense=201):
        super().__init__(optical_system, illumination, power=power, noise_cutoff=noise_cutoff, Ndense=Ndense)

    def _compute_ideal_ctf_support(self, r=0):
        ideal_ctf_support = np.zeros(self._get_dense_grid().shape[:-1], dtype=np.float64)
        grid = self._get_dense_grid()
        for plane_wave_wavevector in self.plane_wave_wavevectors:
            wavevector = np.copy(plane_wave_wavevector)[:2]
            wavevector = VectorOperations.rotate_vector2d(np.copy(wavevector), self.illumination.angles[r])
            circular_mask = utils.build_circular_mask(grid, wavevector / (2 * np.pi), self.optical_system.NA / np.sin(self.optical_system.alpha))
            ideal_ctf_support[circular_mask] = 1
        return ideal_ctf_support
     
class TriangularApodizationSIM3D(TriangularApodizationSIM, ApodizationSIM3D):
    dimensionality = 3
    def __init__(self, optical_system: OpticalSystem3D, illumination: Illumination.IlluminationPlaneWaves3D, power=1, noise_cutoff=10**-4, Ndense=201):
        super().__init__(optical_system, illumination, power=power, noise_cutoff=noise_cutoff, Ndense=Ndense)

    def _compute_ideal_ctf_support(self, r=0):
        q_grid_dense = self._get_dense_grid()
        ideal_ctf_support = np.zeros(q_grid_dense.shape[:-1], dtype=np.float64)
        angle_cutoff = self.optical_system.alpha 
        wavevector_length = 2 * np.pi * self.optical_system.nm # this is strongly attached to the conventions in the BFPConfigurations
        plane_wave_wavevectors = [wavevector for wavevector in self.plane_wave_wavevectors]
        plane_wave_wavevectors = [wavevector + np.array([0, 0, wavevector_length]) for wavevector in plane_wave_wavevectors]
        sin_incident_max = max([(wavevector[0]**2 + wavevector[1]**2)**0.5 / wavevector_length for wavevector in plane_wave_wavevectors])
        cos_incident_max = (1 - sin_incident_max**2)**0.5
        plane_wave_wavevectors = [wavevector - np.array([0, 0, wavevector_length * (np.cos(angle_cutoff) + cos_incident_max)]) for wavevector in plane_wave_wavevectors]
        q_radius = self.optical_system.NA / np.sin(angle_cutoff)
        for wavevector in plane_wave_wavevectors:
            wavevector_rotated = np.copy(wavevector)
            wavevector_rotated[:2] = VectorOperations.rotate_vector2d(np.copy(wavevector[:2]), self.illumination.angles[r])
            q_center = (wavevector_rotated) / (2 * np.pi)
            # if np.isclose(np.sum(wavevector[:2]), 0, atol=10**-6):
            #     ideal_ctf_support = np.where(widefield_ctf_support, 1., ideal_ctf_support)
            #     continue
            sphere_mask = utils.build_edwald_sphere_mask(q_grid_dense, q_center, q_radius, angle_cutoff)
            ideal_ctf_support = np.where(sphere_mask, 1., ideal_ctf_support)
        # _, _, slider = utils.imshow3D(ideal_ctf_support, cmap='gray', mode='real', vmin=0, vmax=1)
        # plt.show()
        return ideal_ctf_support
    
class AutocorrelationApodization(ABC):
    """
    This class implements apodization based on the autoconvolution method presented
    in the paper 'Optimal Transfer Functions for bandlimiting imaging' by Stallinga at al. (2022) 
    Object oriented design it for easiness of the extrapolation to different microscopy modalities.
    """
    def __init__(self):
        self._ideal_ctf = None
        self._ideal_psf = None
        self._ideal_otf = None
        self._compute_ideal_transfer_functions()

    @property
    def ideal_ctf(self):
        return self._ideal_ctf
    
    @property 
    def ideal_psf(self):
        return self._ideal_psf
    
    @property
    def ideal_otf(self):
        return self._ideal_otf

    @property
    def apodization_function(self):
        return self._ideal_otf
    
    @abstractmethod
    def _compute_ideal_transfer_functions(self, **kwargs):
        """
        Computes the ideal transfer functions for the given pupil function.
        """

    
class AutocorrelationApodizationWidefield(AutocorrelationApodization):
    def __init__(self, optical_system: OpticalSystem):
        utils.validate_init_types(
            optical_system=(optical_system, OpticalSystem),
        )
        self._optical_system = optical_system
        super().__init__()
        
    def _compute_ideal_transfer_functions(self, noise_level=10**-6):
        self._ideal_ctf = np.float64(self._optical_system.get_transfer_function_support())
        self._ideal_otf = scipy.signal.convolve(self._ideal_ctf, np.flip(self._ideal_ctf).conjugate(), mode='same')
        # fig, ax, slider = utils.imshow3D(self._ideal_otf, cmap='gray', mode='real', vmin=0, vmax=1)
        # plt.show()
        self._ideal_otf /= np.amax(self._ideal_otf)
        self._ideal_psf = hpc_utils.wrapped_ifftn(self._ideal_otf)
        self._ideal_psf /= np.sum(self._ideal_psf)


class AutocorrelationApodizationPointScanning(AutocorrelationApodization):
    """Autocorrelation apodization with an optional rotated square detection pupil.

    ``square_SIMmetry_angle`` is the angle in radians from the first lateral
    frequency axis to a square vertex. The square is inscribed in the detection
    pupil's lateral support; the original CTF is retained inside it.
    """

    def __init__(self, optical_system_excitation: OpticalSystem, optical_system_detection: OpticalSystem, square_SIMmetry_angle=None):
        utils.validate_init_types(
            optical_system_excitation=(optical_system_excitation, OpticalSystem),
            optical_system_detection=(optical_system_detection, OpticalSystem),
            square_SIMmetry_angle=(square_SIMmetry_angle, (type(None), int, float, np.integer, np.floating)),
        )
        if square_SIMmetry_angle is not None and not np.isfinite(square_SIMmetry_angle):
            raise ValueError("square_SIMmetry_angle must be finite.")
        self._optical_system_excitation = optical_system_excitation
        self._optical_system = optical_system_detection
        self._square_SIMmetry_angle = square_SIMmetry_angle
        super().__init__()
 
    @property
    def ctf_support_exitation(self):
        return self._optical_system_excitation.get_transfer_function_support(squeeze_to_center=True)

    @property
    def ctf_support_detection(self):
        ctf_detection = self._optical_system.get_transfer_function_support(squeeze_to_center=True)
        if self._square_SIMmetry_angle is not None:
            qx, qy = self._optical_system.otf_frequencies[:2]
            angle = self._square_SIMmetry_angle
            cosine, sine = np.cos(angle), np.sin(angle)
            along = qx[:, None] * cosine + qy[None, :] * sine
            perpendicular = -qx[:, None] * sine + qy[None, :] * cosine
            cutoff = self._optical_system.NA
            tolerance = np.finfo(float).eps * max(1., abs(cutoff)) * 8
            square = np.abs(along) + np.abs(perpendicular) <= cutoff + tolerance
            ctf_detection = np.where(square[..., None], ctf_detection, 0)
        return ctf_detection

    def _compute_ideal_transfer_functions(self, **kwargs):
        ideal_excitatiton = np.where(np.abs(self.ctf_support_exitation) > 10**-12 * np.amax(self.ctf_support_exitation), 1., 0)
        ideal_detection = np.where(np.abs(self.ctf_support_detection) > 10**-12 * np.amax(self.ctf_support_detection), 1., 0)
        ctf_effective = scipy.signal.convolve(ideal_excitatiton, ideal_detection, mode='same')
        self._ideal_ctf = np.where(np.abs(ctf_effective) > 10**-12 * np.amax(ctf_effective), 1., 0)
        # fig, ax, slider = utils.imshow3D(self.ctf_support_detection, cmap='gray', mode='real', vmin=0, vmax=1)
        # plt.show()
        self._ideal_otf = scipy.signal.convolve(self._ideal_ctf, np.flip(self._ideal_ctf).conjugate(), mode='same')
        self._ideal_otf /= np.amax(self._ideal_otf)
        self._ideal_psf = hpc_utils.wrapped_ifftn(self._ideal_otf)
        self._ideal_psf /= np.sum(self._ideal_psf)


AutocorrelationApodizationConfocal = AutocorrelationApodizationPointScanning
AutocorrelationApodizationISM = AutocorrelationApodizationPointScanning
AutocorrelationApodizationRCM = AutocorrelationApodizationPointScanning

class AutocorrelationApodizationSIM(ApodizationSIM, AutocorrelationApodization):
    def __init__(self, optical_system: OpticalSystem, illumination: Illumination.PlaneWavesSIM, plane_wave_wavevectors: list[np.ndarray] = None, Ndense: int = 201):
        utils.validate_init_types(
            optical_system=(optical_system, OpticalSystem),
            illumination=(illumination, Illumination.PlaneWavesSIM),
            Ndense=(Ndense, (int, np.integer)),
        )
        if plane_wave_wavevectors is not None and not isinstance(plane_wave_wavevectors, (list, tuple)):
            raise TypeError(
                "plane_wave_wavevectors must be of type list or tuple when provided, "
                f"got {type(plane_wave_wavevectors).__name__}."
            )
        super().__init__(optical_system, illumination, plane_wave_wavevectors, Ndense=Ndense)
        AutocorrelationApodization.__init__(self)

    @property
    def apodization_function(self):
        return self._ideal_otf
    
    def _compute_ideal_transfer_functions(self):
        dense_ctf = self._compute_ideal_ctf_support()
        dense_otf = scipy.signal.convolve(dense_ctf, np.flip(dense_ctf).conjugate(), mode='same')
        dense_psf = hpc_utils.wrapped_ifftn(dense_otf).real
        dense_psf/= np.amax(dense_psf)
        # fig, ax, slider = utils.imshow3D(np.transpose(dense_psf, (0, 2, 1)), mode='real', vmin=0, vmax=1, axis='x')
        # plt.show()
        if (np.array(self.optical_system.otf.shape) < self.Ndense).any():
            self._ideal_otf = self._interpolate_to_system_grid(dense_otf)
            self._ideal_ctf = self._interpolate_to_system_grid(dense_ctf)
        else: 
            self._ideal_otf = dense_otf
            self._ideal_ctf = dense_ctf

        self._ideal_otf /= np.amax(self._ideal_otf)
        self._ideal_psf = hpc_utils.wrapped_ifftn(self._ideal_otf).real
        self._ideal_psf /= np.sum(self._ideal_psf)

class AutocorrelationApodizationSIM2D(AutocorrelationApodizationSIM, ApodizationSIM2D):
    dimensionality = 2
    def __init__(self, optical_system: OpticalSystem2D, illumination: Illumination.IlluminationPlaneWaves2D, plane_wave_wavevectors: list[np.ndarray] = None, Ndense: int = 201):
        super().__init__(optical_system, illumination, plane_wave_wavevectors, Ndense=Ndense)


class AutocorrelationApodizationSIM3D(AutocorrelationApodizationSIM, ApodizationSIM3D):
    dimensionality = 3
    def __init__(self, optical_system: OpticalSystem3D, illumination: Illumination.IlluminationPlaneWaves3D, plane_wave_wavevectors: list[np.ndarray] = None, Ndense: int = 201):
        super().__init__(optical_system, illumination, plane_wave_wavevectors, Ndense=Ndense)

    def _compute_ideal_ctf_support(self):
        q_grid_dense = self._get_dense_grid()
        ideal_ctf_support = np.zeros(q_grid_dense.shape[:-1], dtype=np.float64)
        angle_cutoff = self.optical_system.alpha 
        wavevector_length = 2 * np.pi * self.optical_system.nm # this is strongly attached to the conventions in the BFPConfigurations
        self.plane_wave_wavevectors = [wavevector + np.array([0, 0, wavevector_length]) for wavevector in self.plane_wave_wavevectors]
        sin_incident_max = max([(wavevector[0]**2 + wavevector[1]**2)**0.5 / wavevector_length for wavevector in self.plane_wave_wavevectors])
        cos_incident_max = (1 - sin_incident_max**2)**0.5
        self.plane_wave_wavevectors = [wavevector - np.array([0, 0, wavevector_length * (np.cos(angle_cutoff) + cos_incident_max)]) for wavevector in self.plane_wave_wavevectors]
        for Mr in range(self.illumination.Mr):
            for wavevector in self.plane_wave_wavevectors:
                wavevector_rotated = np.copy(wavevector)
                wavevector_rotated[:2] = VectorOperations.rotate_vector2d(np.copy(wavevector[:2]), self.illumination.angles[Mr])
                q_center = (wavevector_rotated) / (2 * np.pi)
                q_radius = self.optical_system.NA / np.sin(angle_cutoff)
                # if np.isclose(np.sum(wavevector[:2]), 0, atol=10**-6):
                #     ideal_ctf_support = np.where(widefield_ctf_support, 1., ideal_ctf_support)
                #     continue
                sphere_mask = utils.build_edwald_demicylinder_mask(q_grid_dense, q_center, q_radius, angle_cutoff)
                ideal_ctf_support = np.where(sphere_mask, 1., ideal_ctf_support)
        # _, _, slider = utils.imshow3D(ideal_ctf_support, cmap='gray', mode='real', vmin=0, vmax=1)
        # plt.show()

        ctf_shell = ideal_ctf_support  
        # shell_inverted = np.flip(ctf_shell)
        zero_slice = np.zeros_like(ctf_shell)
        zero_slice[..., ctf_shell.shape[-1]//2] = ctf_shell[..., ctf_shell.shape[-1]//2]
        zero_slice[..., ctf_shell.shape[-1]//2] = scipy.ndimage.binary_fill_holes(zero_slice[..., ctf_shell.shape[-1]//2])
        surface = (ctf_shell > 0) | (zero_slice > 0)
        filled_volume = scipy.ndimage.binary_fill_holes(surface)
        # fig, ax, slider = utils.imshow3D(filled_volume, cmap='gray', mode='real', vmin=0, vmax=1)
        # plt.show()
        return np.float64(filled_volume)

class AutocorrelationApodizationISMpSIM3D(AutocorrelationApodizationISM):
    dimensionality = 3
    def __init__(self, optical_system_base, q_cut_off_lateral, q_cut_off_axial, scaling=1.0, square_SIMmetry_angle = None):
        # Solve, in radians, for alpha1 and alpha2 from
        #   nmedium * (1 - cos(alpha1) + 1 - cos(alpha2)) = cut_off_axial
        #   2 * nmedium * (sin(alpha1) + sin(alpha2)) = cut_off_axial.
        # The equations are symmetric, so the two returned angles can be swapped.
        nmedium = optical_system_base.nm
        nsample = optical_system_base.ns
        print("fc axial", q_cut_off_axial)
        print("fc lateral", q_cut_off_lateral)
        

        print("fc axial", q_cut_off_axial)
        print("fc lateral", q_cut_off_lateral)
        
        sum_cos = 2 - q_cut_off_axial /  nmedium
        sum_sin = q_cut_off_lateral / (2 * nmedium) 
        print(sum_cos)
        print(sum_sin)
        resultant = np.hypot(sum_cos, sum_sin)

        half_sum = np.arctan2(sum_sin, sum_cos)
        cos_half_difference = np.clip(resultant / 2, -1, 1)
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

        optical_system_excitation_spurious = System4f3D(alpha1, nmedium * scaling, nsample * scaling)
        optical_system_detection_spurious = System4f3D(alpha2, nsample * scaling, nsample * scaling)
        optical_system_excitation_spurious.psf_coordinates = optical_system_base.psf_coordinates
        optical_system_detection_spurious.psf_coordinates = optical_system_base.psf_coordinates

        super().__init__(optical_system_excitation_spurious, optical_system_detection_spurious, square_SIMmetry_angle=square_SIMmetry_angle)