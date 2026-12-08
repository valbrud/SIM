# ModulationEstimator.py v5.26 (= v5.25 plus): zero_tolerance_otf = None (default): 1e-4 in 2D, 1e-3 / (number of axial slices) in 3D; a number overrides it; the level-1 pixel budget shows the tolerance used. Before: v5.25 = v5.24 + measured cos-law weight; v5.24 = v5.21.1 + regression on the subtracted amplitudes, least squares for the projected orders, pixel budget
from __future__ import annotations

"""
ModulationEstimator.py

Modulation-amplitude estimators used by SIM illumination-pattern estimation.

Structure
    ModulationEstimator                      shared configuration, kernel preparation, order computation
    <Method>(ModulationEstimator)            one class per METHOD with the method's algorithm (dimension-independent parts)
        ModulationEstimatorLeastSquares      least-squares fitting of  a_m g_m I_0 = g_0 I_m
        ModulationPeakHeightRatioEstimator   Fourier peak-height ratios
        ModulationEstimatorInversionSymmetry regression of the inverse-symmetric products (u(q) conj(u(-q)))
    <Method>2D / <Method>3D                  the versions that are used: they check that the illumination and the optical system have
                                             the right dimensionality; the 3D version of the inversion-symmetry method also contains the
                                             3D-specific logic (separate axial components, z-projection, axial phase offset)
    make_modulation_estimator(method, ...)   picks the 2D / 3D class from illumination.dimensionality

Convention for 3D illuminations (illumination.dimensions = (dx, dy, dz), 1 = the pattern is structured along that axis):
    dimensions[2] == 0   composite lateral orders: the lateral order m = (m1, m2) is the sum of an upper and a lower axial component
                         (m1, m2, +1) and (m1, m2, -1). Used: separate amplitudes of the components, the amplitude of the z-projected
                         (quasi-2D) order and, from the three, the phase offset between the components.
    dimensions[2] == 1   every harmonic is a separate order: all orders are estimated separately on the 3D data (no projection, no offsets).
"""

import os.path
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.append(project_root)
sys.path.append(current_dir)

import matplotlib.pyplot as plt
import numpy as np

import Reconstructor
import hpc_utils
import utils
from Illumination import PlaneWavesSIM
from OpticalSystems import OpticalSystem
from utils import off_grid_ft
from copy import deepcopy
import kernels
import scipy
import scipy.ndimage
import scipy.optimize
import scipy.signal


def _reflect_q(a):
	"""q -> -q on a centred FFT grid. np.flip alone is off by one pixel on even-sized axes (DC sits at index n/2)."""
	shifts = tuple(1 if s % 2 == 0 else 0 for s in a.shape)
	return np.roll(np.flip(a), shifts, axis=tuple(range(a.ndim)))


def _partner(coords, shape):
	"""indices of -q for centred-grid indices (N, ndim), the same mapping as _reflect_q"""
	return np.stack([(n - c) % n if n % 2 == 0 else n - 1 - c for c, n in zip(coords.T, shape)], axis=1)


def _noise_power(a, beyond):
	"""noise power E|n|^2 of the spectrum a from the pixels beyond the cut-off: (mean |a|^2, median |a|^2 / ln 2 (exact for complex Gaussian noise, insensitive to leaked signal), number of pixels)"""
	v = np.abs(a[beyond]) ** 2
	return (np.mean(v), np.median(v) / np.log(2), v.size) if v.size else (np.float64('nan'), np.float64('nan'), 0)


def _dilate(mask, n):
	"""binary dilation by n pixels (scipy repeats until nothing changes for n = 0: the mask is returned as it is)"""
	return scipy.ndimage.binary_dilation(mask, iterations=n) if n else mask


def axial_phase_offset(a_upper: float, a_lower: float, a_combined: float,
					   weight_upper: float = 1.0, weight_lower: float = 1.0, weight_cross: float = 1.0, weight_combined: float = 4.0) -> tuple:
	"""
	Phase offset psi = gamma_upper - gamma_lower between the upper and the lower axial component of a composite lateral order from
	the amplitudes a_u, a_l of the components and the amplitude a_c of the z-projected (quasi-2D) order.

	Acquisition geometry: the illumination is fixed w.r.t. the focal plane (the sample is scanned through both), so the kernel of a component with axial
	wavenumber kz is PSF(rho, zeta) exp(-2 pi i kz zeta) and the object only enters shifted laterally:
		I_s(q_xy, q_z) = a_s e^{i gamma_s} H(q_xy, q_z + kz_s) S(q_xy - k_xy, q_z)
	-- the SAME object spectrum for the upper and the lower component, only the OTF copies H_s are shifted axially (and overlap only partially; only the
	overlap is sensitive to psi). In the z-projected image (the q_z = 0 plane) the order is a_c g_c S = (a_u e^{i gamma_u} kappa_u + a_l e^{i gamma_l} kappa_l) S with
	kappa_s = H(q_xy, kz_s), hence
		a_c^2 |g_c|^2 = a_u^2 |kappa_u|^2 + a_l^2 |kappa_l|^2 + 2 a_u a_l Re(kappa_u conj(kappa_l)) cos(psi)  (+ a sin(psi) term if kappa_u conj(kappa_l) is complex).
	With the weights (means over the used pixels) w_u = |kappa_u|^2, w_l = |kappa_l|^2, w_x = Re(kappa_u conj kappa_l), w_c = |g_c|^2 (defaults: kappa_u = kappa_l,
	g_c = kappa_u + kappa_l  ->  4 a_c^2 = a_u^2 + a_l^2 + 2 a_u a_l cos(psi)):
		cos(psi) = (w_c a_c^2 - w_u a_u^2 - w_l a_l^2) / (2 w_x a_u a_l).
	Returns (|psi| in [0, pi], raw cos(psi)); the sign of psi cannot be obtained from a modulus. The raw value outside [-1, 1] means an inconsistent input.
	"""
	denominator = 2.0 * weight_cross * a_upper * a_lower
	if denominator <= 0:
		return float('nan'), float('nan')
	cos_raw = (weight_combined * a_combined ** 2 - weight_upper * a_upper ** 2 - weight_lower * a_lower ** 2) / denominator
	return float(np.arccos(np.clip(cos_raw, -1.0, 1.0))), float(cos_raw)


class ModulationEstimator:
	"""Base class. required_dimensionality is checked in __init__ by the 2D / 3D classes (None: no check)."""
	required_dimensionality = None
	ignored = frozenset()         # harmonic keys (r, m) that are not estimated (ignore_orders)
	returns_projected = True      # True: estimate_modulations returns the amplitudes of the (projected) orders of the illumination, update_amplitudes(..., from_projected=True); False: those of every harmonic

	def __init__(self,
				 illumination: PlaneWavesSIM,
				 optical_system: OpticalSystem,
				 effective_otfs: dict = None,
				 SSNRc: float = 1, 
				 debug_info_level: int = 1,
				 estimate_axial_phase_offsets: bool = True,
				 notch_filter: bool = True,
				 notch_kernel_size: int = 9,
				 mode: str = 'regression',
				 n_strongest: int = 100,
				 ignore_orders: tuple = ()):
		utils.validate_init_types(
			illumination=(illumination, PlaneWavesSIM),
			optical_system=(optical_system, OpticalSystem),
		)
		if self.required_dimensionality is not None:
			for name, obj in (('illumination', illumination), ('optical_system', optical_system)):
				if obj.dimensionality != self.required_dimensionality:
					raise ValueError(f"{type(self).__name__} needs a {self.required_dimensionality}D {name}, got dimensionality {obj.dimensionality}. "
									 f"Use make_modulation_estimator(...) to pick the class from the dimensionality.")
		self.optical_system = optical_system
		self.debug_info_level = debug_info_level
		self.SSNRc = SSNRc
		self.mode = mode                      # inversion symmetry method: 'regression' | 'histogram'
		ignored = {tuple(sign * v for v in m) for m in ignore_orders for sign in (1, -1)}
		self.ignored = {key for key in illumination.harmonics if key[1] in ignored}     # harmonic keys (r, m) that are not estimated (not in the returned dict)
		self.n_strongest = n_strongest        # inversion symmetry method: number of pixels that enter the estimate (fewer if there are fewer)
		self.estimate_axial_phase_offsets = estimate_axial_phase_offsets      # 3D inversion symmetry method, dimensions[2] == 0 only: True: the amplitudes of the lower axial components are returned complex (relative phase psi to the upper ones), False: real (psi = 0, no projected estimate)
		self.notch_filter = notch_filter                                    # 3D, separate axial components: suppress the axial stripes of the raw stack
		self.notch_kernel_size = notch_kernel_size
		self.phase_offsets = {}              # {(r, (m1, m2)): |psi| in rad}      filled by the 3D estimators of composite orders
		self.separate_modulations = {}       # {(r, (m1, m2, +-1)): a}            amplitudes of the axial components
		self.combined_modulations = {}       # {(r, (m1, m2, 0)): a}              amplitudes of the z-projected orders

		self._illumination_input = illumination
		self.illumination = illumination
		if effective_otfs is None:
			mode = 'projected' if illumination.dimensionality == 3 else 'native'
			self.illumination, effective_otfs = self._kernels(mode)
		self.effective_otfs = effective_otfs

		if self.illumination.dimensionality != self.optical_system.dimensionality:
			raise ValueError(
				f"Illumination and optical system dimensionality do not match: "
				f"{self.illumination.dimensionality} != {self.optical_system.dimensionality}"
			)

	def _kernels(self, mode: str):
		"""(illumination, effective kernels) for the three situations
			'native'    the illumination as it is (2D; 3D with every harmonic a separate order)
			'split'     3D: every axial component of a composite order is a separate order (dimensions = (1, 1, 1))
			'projected' 3D: z-projected quasi-2D illumination (the composite order is one order)"""
		illumination = self._illumination_input
		for key in illumination.harmonics:
			illumination.harmonics[key].amplitude = 1.0
		if mode == 'split':
			illumination_split_orders = deepcopy(illumination)
			illumination_split_orders.dimensions = (1, 1, 1)
			_, effective_otfs = illumination_split_orders.compute_effective_kernels(self.optical_system.psf, self.optical_system.psf_coordinates)
			return illumination, effective_otfs
		if mode == 'projected':
			illumination = illumination.project_in_quasi_2D()
		_, effective_otfs = illumination.compute_effective_kernels(self.optical_system.psf, self.optical_system.psf_coordinates)
		return illumination, effective_otfs

	def estimate_modulations(self,
							 stack: np.ndarray | None = None,
							 spatial_frequency_orders: dict | None = None) -> dict:
		raise NotImplementedError

	def _compute_spatial_frequency_orders(self, stack: np.ndarray | None) -> dict:
		if stack is None:
			return {}
		reconstructor_class = Reconstructor.ReconstructorFourierDomain2D if self.illumination.dimensionality == 2 else Reconstructor.ReconstructorFourierDomain3D
		reconstructor = reconstructor_class(self.illumination, self.optical_system, return_ft=True, unitary=False)
		return reconstructor.compute_spatial_frequency_orders(stack)


class ModulationEstimatorLeastSquares(ModulationEstimator):
	def estimate_modulations(self,
							 stack: np.ndarray | None = None,
							 spatial_frequency_orders: dict | None = None) -> dict:
		if spatial_frequency_orders is None:
			spatial_frequency_orders = self._compute_spatial_frequency_orders(stack)
		am = {}
		a0 = 1
		for r in range(self.illumination.Mr):
			key_zero = (r, tuple([0] * self.illumination.dimensionality))
			am[key_zero] = 1.0 + 0.0j
			I0 = spatial_frequency_orders[key_zero]
			# im = plt.imshow(np.log1p(np.abs(I0[..., I0.shape[2] // 2].real)), cmap='gray')
			# plt.colorbar(im)
			# plt.title('I0 (central slice)')
			# plt.show()
			g0 = self.effective_otfs[key_zero]
			# print('Max values of I0 and g0 for key', key_zero, ':', np.amax(I0), np.amax(g0))
			if self.debug_info_level >= 2 and self.illumination.dimensionality == 3:
				fig, ax = plt.subplots(1, 2)
				ax[0].imshow(hpc_utils.wrapped_ifftn(I0)[..., I0.shape[2] // 2].real, cmap='gray')
				ax[0].set_title('I0 (central slice)')
				ax[1].imshow(I0[..., I0.shape[2] // 2].real, cmap='gray')
				ax[1].set_title('I0 ft (central slice)')
				plt.show()

			for key in spatial_frequency_orders.keys():
				if key[0] != r or key == key_zero or key in self.ignored:
					continue
				I = spatial_frequency_orders[key]
				g = self.effective_otfs[key]
				I0f = np.copy(I0)
				f1 = g * I0f
				f2 = g0 * I
				# print('Max values of f1 and f2 for key', key, ':', np.amax(f1), np.amax(f2))

				if self.debug_info_level >= 2 and self.illumination.dimensionality == 3:
					fig, ax = plt.subplots(1, 2)
					ax[0].imshow(hpc_utils.wrapped_ifftn(f1)[..., f1.shape[2] // 2].real, cmap='gray')
					ax[1].imshow(hpc_utils.wrapped_ifftn(f2)[..., f2.shape[2] // 2].real, cmap='gray')
					ax[0].set_title('g I0')
					ax[1].set_title('g0 I')
					plt.show()

				if self.debug_info_level >= 3:
					fig, ax = plt.subplots(2, 2)
					if self.illumination.dimensionality == 3:
						ax[0, 0].imshow(np.log1p(np.abs(10**5 * I0f[:, :, I.shape[2] // 2])), cmap='gray')
						ax[0, 1].imshow(np.log1p(np.abs(10**5 * I[:, :, I.shape[2] // 2])), cmap='gray')
						ax[1, 0].imshow(np.log1p(np.abs(10**5 * g0[:, g.shape[1] // 2, :])), cmap='gray')
						ax[1, 1].imshow(np.log1p(np.abs(10**5 * g[:, g.shape[1] // 2, :])), cmap='gray')
					else:
						ax[0, 0].imshow(np.log1p(np.abs(10**2 * I0f)), cmap='gray')
						ax[0, 1].imshow(np.log1p(np.abs(10**2 * I)), cmap='gray')
						ax[1, 0].imshow(np.log1p(np.abs(10**2 * g0)), cmap='gray')
						ax[1, 1].imshow(np.log1p(np.abs(10**2 * g)), cmap='gray')
					for axis in ax.flat:
						axis.axis('off')
						axis.set_aspect('equal')
					plt.tight_layout()
					plt.show()

				mask = g0 * g > 1e-8
				template = (g * I0f)[mask]
				target = (a0 * g0 * I)[mask]
				denominator = np.vdot(template, template).real
				a = (
					1.0 + 0.0j
					if denominator == 0
					else np.vdot(template, target) / denominator
				)
				if self.debug_info_level >= 1:	
					print(f"Estimated modulation coefficient for key {key}: {a}")
				am[key] = a
				diff = a0 * g0 * I - a * g * I0f
				if self.debug_info_level >= 2:
					if self.illumination.dimensionality == 3:
						plt.imshow(np.log1p(np.abs(10**5 * diff[:, :, diff.shape[2] // 2])), cmap='gray')
					else:
						plt.imshow(np.log1p(np.abs(10**2 * diff)), cmap='gray')
					plt.title(f"Residual for key {key} with a={a}")
					plt.axis('off')
					plt.show()
		return am


class ModulationPeakHeightRatioEstimator(ModulationEstimator):
	def estimate_modulations(self,
							 stack: np.ndarray | None = None,
							 spatial_frequency_orders: dict | None = None) -> dict:
		del spatial_frequency_orders

		grid = self.optical_system.x_grid
		am = {}
		ft0 = off_grid_ft(stack[0, 0], grid, (np.array([0.] * self.illumination.dimensionality)), )

		for r in range(self.illumination.Mr):
			harmonics = {index[1]: harmonic for index, harmonic in self.illumination.harmonics.items() if index[0] == r}
			for harmonic in harmonics.keys():
				if np.isclose(np.sum(np.abs(np.array(harmonic))), 0):
					am[(r, harmonic)] = 1.0 / self.illumination.Mt / self.illumination.Mr
					continue
				if (r, harmonic) in self.ignored:
					continue
				wavevector = self.illumination.harmonics[(r, harmonic)].wavevector / (2 * np.pi)
				otf = self.effective_otfs[(r, harmonic)]
				otf_value = otf[tuple([s // 2 for s in otf.shape])]
				ft = off_grid_ft(stack[r, 0], grid, np.array((wavevector, )))
				if self.debug_info_level >= 2:
					print(f"ft for key {harmonic}: {ft}")
					print(f"ft0: {ft0}")
					print(f"otf_value: {otf_value}")
					# fig, ax, slider = utils.imshow3D(np.log1p(10**8 * np.abs(otf)), cmap='gray', title=f"OTF for key {harmonic}")
					# plt.show()

				if self.debug_info_level >= 3: 
					extent = [self.optical_system.q_grid[..., 0].min(), self.optical_system.q_grid[..., 0].max(),
							  self.optical_system.q_grid[..., 1].min(), self.optical_system.q_grid[..., 1].max()]
					plt.imshow(np.log1p(10**4 * np.abs(otf[..., otf.shape[-1] // 2].real)), extent=extent, cmap='gray', origin='lower')
					plt.plot(0., 0., 'r+', markersize=10)
					plt.title(f"OTF for key {harmonic}")
					plt.axis('off')
					plt.show()

				amplitude = np.abs(ft)[0] / np.abs(ft0) / np.abs(otf_value)
				if self.debug_info_level:
					print(harmonic, amplitude)
				amplitude /= (self.illumination.Mt * self.illumination.Mr)
				am[(r, harmonic)] = amplitude
		return am


class ModulationEstimatorInversionSymmetry(ModulationEstimator):
	"""
	|a_m / a_0| of every order from the inverse-symmetric products of the unmixed order spectra (u = order shifted by -k_m / 2, v(q) = u(-q)):
		x = u_0 conj(v_0) = a_0^2 H H' S S',   y = u_m conj(v_m) = a_m^2 H H' S S'      (real object, S(-q) = conj(S(q)); H and S cancel)  ->  y = s x,  s = (a_m / a_0)^2.
	The n_strongest pixels with the largest locally smoothed signal/noise of x (all of them if there are fewer) are used, mode =
		'regression': a = (sum p1 / sum p2)^(1/2) over the used pairs with p2 > 0 (p1 may be negative), p1 = |y| - c_m, p2 = |x| - c_0 (the amplitudes minus the noise, as in the histogram): least squares through the origin of p1 on p2 with the weights 1 / p2 (pair ratios weighted with p2)
		'histogram' : a = most probable value of (p1 / p2)^(1/2) over the pairs with p1 > 0, p2 > 0 and 1e-4 <= p1 / p2 < 1 (maximum of the smoothed histogram on (0, 1), refined by a parabola)
		c = pi/4 x s^2, s^2 = noise power of the order measured beyond its cut-off (median |.|^2 / ln 2; the Poisson rule max |order_0| if there is no such pixel): E|n_1||n_2| = pi/4 s^2 for two independent complex Gaussian noise amplitudes. The phases of x and y are NOT used, the phase coherence of y / x is only printed.
	Pixels: both effective OTFs > zero_tolerance_otf and |order| > SSNRc * sigma_order, |order_0| > SSNRc * sigma_0 with the noise amplitudes sigma = sqrt(median |.|^2 / ln 2) measured on the pixels beyond the cut-off of the order (complex Gaussian noise; the Poisson rule sqrt(max |order_0|) only if there is no such pixel).
	debug_info_level 1: one line per order (estimate first); >= 2 also prints the diagnostics (noise power beyond the cut-off, frame probe, pixel budget, estimate by signal strength, normalization), >= 3 plots. The diagnostics: the noise power beyond the cut-off of the order 0 and of every order (mean |.|^2 and median |.|^2 / ln 2 of the pixels where the effective OTF vanishes) with the SSNRc threshold in units of it and the numbers of pixels removed by the cut, and one line per order, >= 2 plots the two orders (Fourier space and real space) and the histogram and the regression.
	Use ModulationEstimatorInversionSymmetry2D / 3D.
	"""
	zero_tolerance_otf = None  # OTF value below which a pixel is outside the support. None: 1e-4 in 2D, 1e-3 / (number of axial slices) in 3D (found on real data: the 3D OTF drops more sharply with more slices); a number overrides it
	other_component_ratio = 0.0  # components of composite orders: the other axial component counts as present where its OTF > max(zero_tolerance_otf, ratio * OTF of this component); 0: where it is > zero_tolerance_otf
	noise_subtraction = True  # subtract the measured noise in the estimates (sigma^2 from |u|^2 in the regression, pi/4 sigma^2 from |x|, |y| in the histogram); False: none (the noise is still measured beyond the cut-off, for SSNRc and denominator_snr)
	denominator_snr = 0.0  # histogram: only pairs with |x| - c_0 > denominator_snr * c_0 (the noise of the denominator broadens the ratio and pulls its mode down; selecting on x does not bias y); 0: all pairs
	other_component_margin = 0  # components of composite orders: pixels removed around the support of the OTF copy of the other axial component (0: none)
	_components = False       # True while the 3D class estimates the axial components of composite orders (see ModulationEstimatorInversionSymmetry3D)

	def _otf_tolerance(self, otf: np.ndarray) -> float:
		if self.zero_tolerance_otf is not None:
			return self.zero_tolerance_otf
		return 5e-3 / otf.shape[-1] if otf.ndim == 3 else 5e-3

	def estimate_modulations(self,
							 stack: np.ndarray | None = None,
							 spatial_frequency_orders: dict | None = None) -> dict:
		if self.mode not in ('regression', 'histogram'):
			raise ValueError(f"mode must be 'regression' or 'histogram', got {self.mode!r}")
		if spatial_frequency_orders is None:
			spatial_frequency_orders = self._compute_spatial_frequency_orders(stack)
		otfs = self.effective_otfs
		ifftn, fftn = hpc_utils.wrapped_ifftn, hpc_utils.wrapped_fftn
		m0 = tuple([0] * self.illumination.dimensionality)
		tol = self._otf_tolerance(otfs[(0, m0)])
		canonical_half = utils.select_up_to_inversion(otfs.keys())
		modulations = {}

		def hist_peak(v):
			"""most probable value: maximum of the histogram (200 bins on (0, 1)) smoothed by a Gaussian of the Silverman bandwidth 0.9 min(std, IQR / 1.34) n^(-1/5) (a single high bin cannot win), refined by a parabola through the maximum and its neighbours; also returns the smoothed counts per bin"""
			h, e = np.histogram(v, bins=200, range=(0, 1))
			centers = 0.5 * (e[:-1] + e[1:])
			if not np.any(h):
				return 0.0, centers, h.astype(float)
			bandwidth = max(0.9 * min(np.std(v), np.subtract(*np.percentile(v, [75, 25])) / 1.34) * v.size ** -0.2, 2 * (e[1] - e[0]))
			smooth = scipy.ndimage.gaussian_filter1d(h.astype(float), bandwidth / (e[1] - e[0]), mode='constant')
			i = int(np.argmax(smooth))
			peak = centers[i]
			if 0 < i < len(h) - 1 and smooth[i - 1] - 2 * smooth[i] + smooth[i + 1] < 0:
				peak += 0.5 * (smooth[i - 1] - smooth[i + 1]) / (smooth[i - 1] - 2 * smooth[i] + smooth[i + 1]) * (e[1] - e[0])
			return float(peak), centers, smooth

		for r in range(self.illumination.Mr):
			order0 = spatial_frequency_orders[(r, m0)]
			f0 = np.abs(np.amax(np.abs(order0)))
			noise_0 = _noise_power(order0, otfs[(r, m0)] <= tol)
			sigma_0 = np.sqrt(noise_0[1]) if noise_0[1] > 0 else f0 ** 0.5           # (nan > 0 is False: no pixel beyond the cut-off -> Poisson rule)
			if self.debug_info_level >= 2:
				print(f"r = {r}, order 0: noise power beyond the cut-off ({noise_0[2]} pixels): mean {noise_0[0]:.4g}, median based {noise_0[1]:.4g}; max |order_0| = {f0:.4g}; noise / max|order_0| = {noise_0[1] / f0:.4g} (1 for orders in photon units: Poisson noise power of the FT = its DC)")
			order0_r = ifftn(order0)          # real space; shifted below for every order
			modulations[(r, m0)] = 1.0
			for key in canonical_half:
				if key[0] != r or key == (r, m0) or key in self.ignored:
					continue
				m = key[1]
				n_margin = 0
				if self._components:      # 3D, separate axial components: the order of the projected index (m1, m2, 0), only the pixels where the OTF of the opposite component vanishes
					order = spatial_frequency_orders[(r, (m[0], m[1], 0))]
					m_neg = (m[0], m[1], -m[2])
					other = (otfs[(r, m_neg)] > np.maximum(tol, self.other_component_ratio * otfs[key])) if m_neg != m else np.zeros(otfs[key].shape, dtype=bool)          # where the other component is present
					mask_o = (otfs[key] > tol) & ~other
					n_margin = int(mask_o.sum()); mask_o = mask_o & ~_dilate(other, self.other_component_margin); n_margin -= int(mask_o.sum())          # keep away from the other component: the pixels between the fragments of its contour are not clean
					beyond = (otfs[key] <= tol) & (otfs[(r, m_neg)] <= tol)           # neither component has signal
				else:
					order = spatial_frequency_orders[key]
					mask_o = otfs[key] > tol
					beyond = otfs[key] <= tol
				mask_0 = otfs[(r, m0)] > tol
				mask = mask_o & mask_0
				noise_m = _noise_power(order, beyond)
				sigma_m = np.sqrt(noise_m[1]) if noise_m[1] > 0 else f0 ** 0.5
				mask_cut = mask & (np.abs(order) > self.SSNRc * sigma_m) & (np.abs(order0) > self.SSNRc * sigma_0)
				order_r = ifftn(order)
				if self.debug_info_level >= 2:
					print(f"{key}: noise power beyond the cut-off ({noise_m[2]} pixels): mean {noise_m[0]:.4g}, median based {noise_m[1]:.4g}, median based / that of order 0 = {noise_m[1] / noise_0[1]:.3f}; SSNRc = {self.SSNRc:g}: thresholds {self.SSNRc * sigma_m:.4g} (order), {self.SSNRc * sigma_0:.4g} (order 0)")
					# frame probe: where is the order displaced relative to order 0 (0: the same frame; +-k: raw frame)?
					corr = np.abs(fftn(np.conj(order0_r) * order_r))
					peak = np.array(np.unravel_index(np.argmax(corr), corr.shape)) - np.array(corr.shape) // 2
					k_px = np.array(self.illumination.harmonics[key].wavevector, dtype=float) / (2 * np.pi) / np.array([abs(np.diff(np.asarray(f).reshape(-1))[0]) for f in self.optical_system.otf_frequencies[:corr.ndim]])
					print(f"{key}: frame probe: conj(order_0) order peaks at {peak.tolist()} px (k = {np.round(k_px, 1).tolist()} px); peak holds {corr.max() / np.sum(np.abs(order0_r) * np.abs(order_r)):.3f} of sum |order_0||order|, at 0: {corr[tuple(np.array(corr.shape) // 2)] / corr.max():.3f} of the peak")
				# ---- inverse-symmetric products: the order AND the order 0 are shifted by -k / 2, k = (k_x, k_y, k_z) of the harmonic (all components); the symmetry point of both is then q = 0, v(q) = u(-q)
				k = np.array(self.illumination.harmonics[key].wavevector, dtype=float)
				phase = np.exp(-1j * np.einsum('...l, l->...', self.optical_system.x_grid, k / 2))
				shift = lambda a: fftn(ifftn(a) * phase)
				mask_s = np.abs(fftn(ifftn(mask_cut) * phase)) > 1e-1          # the pixel mask (found above), shifted
				u, u0 = fftn(order_r * phase) * mask_s, fftn(order0_r * phase) * mask_s
				valid = mask_s & _reflect_q(mask_s)
				ic = np.argwhere(valid); ip = _partner(ic, valid.shape)          # a pair: pixel q and its partner -q
				ic = ic[np.ravel_multi_index(ic.T, valid.shape) <= np.ravel_multi_index(ip.T, valid.shape)]; ip = _partner(ic, valid.shape)          # every pair once (q and -q give conjugate products)
				pairs, ic, ip = ic, tuple(ic.T), tuple(ip.T)
				y, x = u[ic] * np.conj(u[ip]), u0[ic] * np.conj(u0[ip])
				# the n_strongest pixels: ranked by the locally smoothed signal/noise of x (raw |x| would select positive noise fluctuations of x and bias the slope down; |u_0|^2 + |v_0|^2 would select pixels where one factor is only noise)
				pu = scipy.ndimage.gaussian_filter(np.abs(u0) ** 2, tuple(2 if size > 16 else 0 for size in u0.shape))          # smoothed |u_0|^2
				rank = pu[ic] * pu[ip] / (pu[ic] + pu[ip] + 1e-300)          # ~ signal / noise of x = u_0 conj(v_0): large only where BOTH factors are strong
				used = np.argsort(rank)[::-1][:self.n_strongest]
				lone = np.argwhere(mask_s & ~valid); lone = tuple(_partner(lone, valid.shape).T)          # where are the pixels lost: the mask pixels without a partner, by the reason: partners of the pixels without a partner
				in_otfs = np.abs(shift((otfs[key] > tol) & mask_0)) > 1e-1
				in_other = np.abs(shift(_dilate(other, self.other_component_margin))) > 1e-1 if self._components else np.zeros_like(valid)          # OTF of the other component with its margin
				lost = [int(np.sum(~in_otfs[lone])), int(np.sum(in_otfs[lone] & in_other[lone]))]
				if self.debug_info_level >= 2:
					print(f"{key}: pixels: single-component support {int(mask.sum())} (margin {self.other_component_margin if self._components else 0} px removed {n_margin}), after the SSNRc cut {int(mask_cut.sum())}; {int(valid.sum())} have a partner -q inside ({len(x)} pairs); "
						  f"no partner: {int(mask_s.sum() - valid.sum())} = {lost[0]} partner outside the OTFs + {lost[1]} partner in the OTF of the other component (with its margin) + {int(mask_s.sum() - valid.sum()) - sum(lost)} other (cut by SSNRc / mask edge); used {len(used)} (n_strongest = {self.n_strongest} is only an upper bound)")
				xs, ys = x[used], y[used]
				if len(xs) == 0 or np.sum(np.abs(xs) ** 2) == 0:
					print(f"{key}: no pixel pair with both OTFs > {tol:g} and amplitude > SSNRc * noise amplitude (SSNRc = {self.SSNRc:g}): modulation set to 0")
					modulations[key] = 0.0
					if (key[0], tuple(-np.array(m))) in self.illumination.harmonics:
						modulations[(key[0], tuple(-np.array(m)))] = 0.0
					continue
				s2_m, s2_0 = (noise_m[1] if np.isfinite(noise_m[1]) else 0.0), (noise_0[1] if np.isfinite(noise_0[1]) else 0.0)           # no pixel beyond the cut-off: no subtraction
				coherence = np.sum(np.conj(xs) * ys) / np.sum(np.abs(xs) * np.abs(ys))          # |.| = 1: y / x has the same phase in all pixels (0 deg: y = s x with s > 0)
				n_m, n_0 = np.pi / 4 * (s2_m if s2_m > 0 else f0), np.pi / 4 * (s2_0 if s2_0 > 0 else f0)          # noise level of |y|, |x|: E|n_1||n_2| = pi / 4 sigma^2 for two independent complex Gaussian noise amplitudes; sigma^2 = the MEASURED noise power of the order (the original script: sigma^2 = max |order_0|, valid only for orders in photon units)
				c_m, c_0 = (n_m, n_0) if self.noise_subtraction else (0.0, 0.0)
				p1, p2 = np.abs(y) - c_m, np.abs(x) - c_0          # |y|, |x| minus the noise; ALL pairs, a pair with p1 <= 0 or p2 <= 0 is dropped (and a ratio outside [1e-4, 1) as in the original)
				good = (p1 > 0) & (p2 > 0) & (np.abs(x) > (1 + self.denominator_snr) * n_0) & (p1 < p2) & (p1 >= 1e-4 * p2)
				a_hist = np.sqrt(p1[good] / p2[good])
				a_his, hist_x, hist_smooth = hist_peak(a_hist)
				isused = np.zeros(len(x), bool); isused[used] = True
				reg_pairs = isused & (p2 > 0)          # regression: the used pairs with |x| above the noise (p1 is NOT clipped: the pairs with |y| below the noise count with their negative p1, which keeps the estimate free of the bias of a selection on y)
				a_reg = float(np.sqrt(max(np.sum(p1[reg_pairs]) / np.sum(p2[reg_pairs]), 0.0))) if np.any(reg_pairs) else 0.0
				reg_note = '' if np.any(reg_pairs) and np.sum(p1[reg_pairs]) > 0 else '  (sum of |y| - c_m <= 0 or no pair above the noise: no usable signal)'
				if self.debug_info_level:          # one line per order: the estimate first
					print(f"r = {r}, order {tuple(int(v) for v in m)}: a = {a_his if self.mode == 'histogram' else a_reg:.4f} ({self.mode}) | histogram {a_his:.4f} ({int(good.sum())} of {len(x)} pairs) | regression {a_reg:.4f} ({int(reg_pairs.sum())} of {len(used)} used pairs){reg_note} | coherence of y/x {abs(coherence):.2f} | pixels (OTF tolerance {tol:.2g}): support {int(mask_cut.sum())}, no partner {int(mask_s.sum() - valid.sum())} ({lost[0]} partner outside the OTFs, {lost[1]} partner in the other component) -> {len(x)} pairs")
				if self.debug_info_level >= 2:
					print(f"{key}: shift -k/2, k = {np.round(k, 4).tolist()}; pairs {len(x)}; "
						  f"pairs with the amplitude of u_0 and v_0 above 3 noise amplitudes: {int(np.sum(np.abs(x) > 9 * (s2_0 if s2_0 > 0 else f0)))}; histogram (|.| minus {c_m:.4g} (order), {c_0:.4g} (order 0); pi/4 x the measured noise power if noise_subtraction): {int(good.sum())} pairs kept ({int(np.sum((p1 <= 0) | (p2 <= 0)))} with a negative value dropped), peak {a_his:.4f}; "
						  f"regression: {len(xs)} strongest pairs, {int(reg_pairs.sum())} with |x| above the noise, {a_reg:.4f}; phase coherence of y/x {abs(coherence):.3f}, mean arg {np.degrees(np.angle(coherence)):.1f} deg")
				if self.debug_info_level >= 2:          # does the estimate depend on the signal strength? pairs ranked by the smoothed |u_0|^2 of both members (strongest first), five groups
					groups = np.array_split(np.argsort(rank)[::-1], 5)
					by_reg = [float(np.sqrt(max(np.sum(p1[g][p2[g] > 0]) / np.sum(p2[g][p2[g] > 0]), 0.0))) if np.any(p2[g] > 0) else float('nan') for g in groups]
					by_med = [float(np.median(np.sqrt(p1[g][good[g]] / p2[g][good[g]]))) if np.any(good[g]) else float('nan') for g in groups]
					print(f"{key}: by signal strength (quintiles of the pairs, strongest first): regression {', '.join(f'{v:.3f}' for v in by_reg)}; median of the pair values {', '.join(f'{v:.3f}' for v in by_med)}")
				am = a_reg if self.mode == 'regression' else a_his
				sel = used if self.mode == 'regression' else np.flatnonzero(good)          # the pairs that enter the estimate
				if self.debug_info_level >= 3:
					sl = (Ellipsis, order.shape[-1] // 2) if order.ndim == 3 else (Ellipsis,)
					fig, ax = plt.subplots(2, 2, figsize=(9, 9), layout='constrained')
					for col, (name, a) in enumerate((('order 0', order0), (f'order {key[1]}', order))):
						ax[0, col].imshow(np.log10(1 + np.abs(a))[sl], origin='lower'); ax[0, col].set_title(f'{name}: |FT|, log10(1 + |.|)')
						ax[1, col].imshow(np.abs(ifftn(a))[sl], origin='lower'); ax[1, col].set_title(f'{name}: |real space|')
					fig.suptitle(f"rotation r = {r}, order {m}: separated orders")
					plt.show()
					# the shifted orders u_0, u (both by -k / 2) with the shifted supports: the symmetry point must be the crosshair (q = 0)
					ax_l = 0 if abs(k[0]) >= abs(k[1]) else 1
					planes = [(ax_l, 2), (0, 1)] if u.ndim == 3 else [(0, 1)]          # (q_lat, q_z) through q = 0 of the other lateral axis, (q_x, q_y) through q_z = 0
					idx = np.concatenate([pairs[sel], _partner(pairs[sel], valid.shape)]) - np.array(valid.shape) // 2          # centred pixel coordinates of the used pixels, both members of every pair
					supports = [(np.abs(shift(otfs[(r, m0)] > tol)) > 0.1, 'w', 'OTF of order 0'), (np.abs(shift(otfs[key] > tol)) > 0.1, 'r', 'OTF of the order')]
					if self._components:
						supports.append((np.abs(shift(otfs[(r, m_neg)] > tol)) > 0.1, 'c', 'OTF of the other component'))
					supports.append((valid, 'y', 'valid pixels (support and its mirror image)'))
					fig, ax = plt.subplots(len(planes), 2, figsize=(12, 5.5 * len(planes)), layout='constrained', squeeze=False)
					for row, (i, j) in enumerate(planes):
						cut = lambda a: a[tuple(slice(None) if d in (i, j) else a.shape[d] // 2 for d in range(a.ndim))]
						xc, yc = np.arange(u.shape[i]) - u.shape[i] // 2, np.arange(u.shape[j]) - u.shape[j] // 2
						for col, (name, a) in enumerate((('order 0', u0), (f'order {m}', u))):
							ax[row, col].imshow(np.log10(1 + np.abs(cut(a))).T, origin='lower', extent=[xc[0] - 0.5, xc[-1] + 0.5, yc[0] - 0.5, yc[-1] + 0.5], aspect='auto')
							for support, colour, label in supports:
								if np.any(cut(support)) and not np.all(cut(support)):
									ax[row, col].contour(xc, yc, cut(support).T.astype(float), levels=[0.5], colors=colour, linewidths=1)
							ax[row, col].plot(idx[:, i], idx[:, j], '.', ms=2, color='m', alpha=0.4)
							ax[row, col].axhline(0, color='k', lw=0.5); ax[row, col].axvline(0, color='k', lw=0.5)
							ax[row, col].set_xlabel(f'q_{"xyz"[i]} (pixels)'); ax[row, col].set_ylabel(f'q_{"xyz"[j]} (pixels)'); ax[row, col].set_title(f'{name} shifted by -k/2: log10(1 + |FT|), q_{"xyz"[3 - i - j] if u.ndim == 3 else ""} = 0'.replace(', q_ = 0', ''))
					fig.suptitle(f"rotation r = {r}, order {m}: order 0 and order shifted by -k/2, k = {np.round(k, 3).tolist()}\ncontours: " + ', '.join(f'{c} {l}' for _, c, l in supports[:3]) + '\n' + (', '.join(f'{c} {l}' for _, c, l in supports[3:]) + '; ' if len(supports) > 3 else '') + 'magenta dots: used pixels (projected); crosshair: q = 0')
					plt.show()
					fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
					ax[0].hist(a_hist, bins=100, range=(0, 1))          # the histogram estimator: sqrt((|y| - c_m) / (|x| - c_0)) of the pairs with both differences > 0 (in any mode)
					ax[0].plot(hist_x, hist_smooth * 2, 'k', lw=1, label='smoothed (counts per 0.01)')
					ax[0].axvline(a_reg, color='r', label=f'regression {a_reg:.4f}'); ax[0].axvline(a_his, color='g', ls=':', label=f'histogram peak {a_his:.4f}')
					ax[0].set_xlabel('sqrt((|y| - pi/4 s_m^2) / (|x| - pi/4 s_0^2))'); ax[0].set_title(f'{len(a_hist)} of {len(x)} pairs (the rest has |y| or |x| below the noise)'); ax[0].legend()
					ctx = np.arange(len(x))[::max(1, len(x) // 8000)]
					ok, oku = (p2[ctx] > 0) & (p1[ctx] > 0), reg_pairs & (p1 > 0)          # |x| - c_0 and |y| - c_m (the pairs with a value <= 0 cannot be shown on the log axes)
					ax[1].loglog(p2[ctx][ok], p1[ctx][ok], '.', ms=2, color='0.7', label='valid pairs')
					ax[1].loglog(p2[oku], p1[oku], '.', ms=5, color='C0', label='used')
					if np.any(oku):
						xl = np.array([p2[oku].min(), p2[oku].max()])
						ax[1].loglog(xl, a_reg ** 2 * xl, 'r', label=f'regression |y| - c_m = {a_reg ** 2:.4g} (|x| - c_0)'); ax[1].loglog(xl, a_his ** 2 * xl, 'g:', label='histogram peak')
					ax[1].set_xlabel('|x| - pi/4 s_0^2'); ax[1].set_ylabel('|y| - pi/4 s_m^2'); ax[1].set_title(f'regression ({int(np.sum(reg_pairs & (p1 <= 0)))} of {int(reg_pairs.sum())} pairs with |x| above the noise have |y| below it, not shown)'); ax[1].legend()
					fig.suptitle(f"rotation r = {r}, order {m}, mode {self.mode}")
					plt.show()
				modulations[key] = am
				inverse_key = (key[0], tuple(-np.array(m)))
				if inverse_key in self.illumination.harmonics:
					modulations[inverse_key] = am
		return modulations


class ModulationEstimatorInversionSymmetry2D(ModulationEstimatorInversionSymmetry):
	required_dimensionality = 2


class ModulationEstimatorInversionSymmetry3D(ModulationEstimatorInversionSymmetry):
	"""
	3D SIM.  illumination.dimensions[2] decides what an 'order' is:

	dimensions[2] == 1   every harmonic is a separate order; estimated on the 3D spectra directly (no projection, no offsets).

	dimensions[2] == 0   composite lateral orders m = (m1, m2): sum of the upper (m1, m2, +1) and the lower (m1, m2, -1) axial component, a_c = a_u + a_l (with phases).
		1. |a_u|, |a_l|: the components are estimated one by one on the 3D spectra, in the pixels where the OTF copy of the other
		   component is zero (illumination with dimensions = (1, 1, 1), effective kernels of the single components);
		2. |a_c|: the stack is summed over z (the q_z = 0 plane), the illumination and the optical system are projected, and the 2D estimator is applied;
		3. the relative phase psi = gamma_upper - gamma_lower from |a_u|, |a_l|, |a_c| (axial_phase_offset, cos law). The global phase drops out; only |psi| is observable from the moduli.
		The returned dict holds the amplitudes of the COMPONENTS (keys (r, (m1, m2, +-1)), update_amplitudes(..., from_projected=False), returns_projected = False):
		upper |a_u| exp(i s psi / 2), lower |a_l| exp(-i s psi / 2) (mean phase 0: the common phase belongs to the phase matrix, no chi is estimated), the negative orders are conjugated. |psi| is from the moduli.
			The sign s from the phases against order 0: in the pixels where only the upper (lower) OTF copy is non-zero (away from the other copy by other_component_margin pixels) the sum of O conj(G0) conj(H) H0
			(O = composite order, G0 = order 0, both as separated, H, H0 = the model OTFs in the same frame) has the phase gamma_upper (gamma_lower): S, the pattern phase and the OTF phases cancel; s = sign(gamma_upper - gamma_lower).
			The printed coherence of each sum (1 = all pixels agree) tells whether the assumed frame (S not shifted along z in the composite order) holds.
		(c_{-m} = conj(c_m)). estimate_axial_phase_offsets = False: real |a_u|, |a_l| (psi = 0), no projected estimate. The offsets |psi| in rad are kept in self.phase_offsets[(r, (m1, m2))],
		the real amplitudes in self.separate_modulations / self.combined_modulations.
	The cos law of axial_phase_offset holds for objects of any thickness when the illumination is fixed to the focal plane (simulated: the energy of the projected order follows
	cos^2(psi / 2) for a dense thick object). The weights default to equal kernels and can be set in axial_offset_weights. Step 1 needs pixels where only one of the two OTF copies is non-zero.
	notch_filter (default True): the stack is convolved slice by slice with kernels.finite_notch_kernel(notch_kernel_size) before the components are estimated
	(removes the axial stripes that make the region of the components unreliable). It is applied only if the orders are computed here (spatial_frequency_orders is None).
	"""
	required_dimensionality = 3
	projected_noise_subtraction = True  # the z-projected (2D) estimate: subtract the noise measured beyond its support or not (projected_estimator = 'inversion_symmetry' only)
	projected_estimator = 'least_squares'  # the z-projected composite orders: 'least_squares' (ModulationEstimatorLeastSquares2D, a warning is printed) or 'inversion_symmetry'
	axial_offset_weights = dict(weight_upper=1.0, weight_lower=1.0, weight_cross=1.0, weight_combined=None)  # weight_combined None: measured, (|model OTF of the projected order| / |OTF of one component at q_z = 0|)^2 (1 if it cannot be measured); 4 = the model OTF of the projected order is the sum of both components

	@property
	def returns_projected(self) -> bool:
		return bool(self._illumination_input.dimensions[2])

	def estimate_modulations(self,
							 stack: np.ndarray | None = None,
							 spatial_frequency_orders: dict | None = None) -> dict:
		original = self._illumination_input
		if original.dimensions[2]:
			illumination, otfs = self._kernels('native')
			self.illumination, self.effective_otfs = illumination, otfs
			return ModulationEstimatorInversionSymmetry.estimate_modulations(self, stack, spatial_frequency_orders)

		separate = self._estimate_components(stack, spatial_frequency_orders)
		self.separate_modulations = separate
		if not self.estimate_axial_phase_offsets:
			return separate
		combined = self._estimate_projected(stack)
		self._prepared_stack = None
		self.combined_modulations = combined
		self.phase_offsets = self._axial_phase_offsets(separate, combined)
		amplitudes, done, self.axial_phases = dict(separate), set(), {}
		for (r, (m1, m2)), psi in self.phase_offsets.items():
			if not np.isfinite(psi) or (r, (-m1, -m2)) in done:                       # one of m, -m: the negative order is the conjugate
				continue
			done.add((r, (m1, m2)))
			# the separated orders are already registered with order 0 (the frame probe peaks at [0, 0, 0]) and the model OTFs are in the same frame: no shift here
			H0, Hu, Hl = self._split_otfs[(r, (0, 0, 0))], self._split_otfs[(r, (m1, m2, 1))], self._split_otfs[(r, (m1, m2, -1))]          # complex model OTFs
			G0, O = self._orders[(r, (0, 0, 0))], self._orders[(r, (m1, m2, 0))]
			tol = self._otf_tolerance(H0)
			noise = lambda a, beyond: np.sqrt(np.median(np.abs(a[beyond]) ** 2) / np.log(2)) if np.any(beyond) else 0.0          # measured noise amplitude (complex Gaussian) beyond the cut-off
			cut = (np.abs(G0) > self.SSNRc * noise(G0, np.abs(H0) <= tol)) & (np.abs(O) > self.SSNRc * noise(O, (np.abs(Hu) <= tol) & (np.abs(Hl) <= tol)))
			# order / order 0 at the same pixel: S cancels, O conj(G0) = a e^{i gamma} H conj(H0) |S|^2 in the pixels where only the upper (lower) OTF copy is non-zero; times conj(H) H0: a e^{i gamma} |H H0|^2 |S|^2,
			# a positive number times e^{i gamma}: its sum gives gamma_upper (gamma_lower) with the pattern phase and the phase of S gone. psi = gamma_upper - gamma_lower, WITH its sign.
			gamma, weight, coherent, error = {}, {}, {}, {}
			for name, H, other in (('upper', Hu, Hl), ('lower', Hl, Hu)):
				region = cut & (np.abs(H0) > tol) & (np.abs(H) > tol) & ~_dilate(np.abs(other) > tol, self.other_component_margin)
				terms = (O * np.conj(G0) * np.conj(H) * H0)[region]
				gamma[name], weight[name], coherent[name] = (np.angle(np.sum(terms)), int(region.sum()), np.abs(np.sum(terms)) / np.sum(np.abs(terms))) if terms.size else (np.nan, 0, 0.0)
				error[name] = abs(np.angle(np.sum(terms[::2]) * np.conj(np.sum(terms[1::2])))) / 2 if terms.size > 1 else np.nan          # phase error of the sum from the difference of two interleaved halves
			psi_signed = np.angle(np.exp(1j * (gamma['upper'] - gamma['lower'])))          # nan if a region is empty
			sign = -1.0 if psi_signed < 0 else 1.0                                      # +1 also if undetermined (nan)
			psi_error = np.hypot(error['upper'], error['lower'])
			phase_u, phase_l = np.exp(1j * sign * psi / 2), np.exp(-1j * sign * psi / 2)      # mean phase gamma_u + gamma_l = 0: the common phase belongs to the phase matrix
			self.axial_phases[(r, (m1, m2))] = sign * psi
			if self.debug_info_level:
				print(f"r = {r}, order {(int(m1), int(m2))}: a_upper {separate[(r, (m1, m2, 1))]:.3f}, a_lower {separate[(r, (m1, m2, -1))]:.3f}, a_projected {combined[(r, (m1, m2, 0))]:.3f} -> |psi| {np.degrees(psi):.1f} deg (moduli, weight_combined {getattr(self, '_weights_used', {}).get((r, (int(m1), int(m2))), float('nan')):.2f}); "
					  f"phases against order 0: psi {np.degrees(psi_signed):+.1f} +- {np.degrees(psi_error):.1f} deg (coherence {coherent['upper']:.2f} / {coherent['lower']:.2f}); used {np.degrees(sign * psi):+.1f} deg"
					  + ("; |psi| near 0 or 180: sign irrelevant" if min(psi, np.pi - psi) < np.radians(5) else "") + ("; a region is empty" if not np.isfinite(psi_signed) else "") + ("; sign not significant" if np.isfinite(psi_signed) and abs(psi_signed) < 2 * psi_error else ""))
			for key, ph in (((r, (m1, m2, 1)), phase_u), ((r, (m1, m2, -1)), phase_l)):
				amplitudes[key] = separate[key] * ph
				amplitudes[(r, tuple(-v for v in key[1]))] = separate[(r, tuple(-v for v in key[1]))] * np.conj(ph)
		return amplitudes

	# ---- 1. components ------------------------------------------------------------------------------------------------------------
	def _estimate_components(self, stack, spatial_frequency_orders) -> dict:
		original = self._illumination_input
		saved = (self.illumination, self.effective_otfs, original.dimensions)
		self._prepared_stack = None
		_, otfs_split = self._kernels('split')
		self.illumination, self.effective_otfs, self._split_otfs = original, otfs_split, otfs_split
		try:
			# the orders are computed FIRST, with the original (composite) dimensions: keys (r, (m1, m2, 0)) = projected indices (as in the original script);
			# only then the dimensions are set to (1, 1, 1) so that the upper / lower components are treated as separate orders
			if spatial_frequency_orders is None:
				prepared = self._notch_filtered(stack) if self.notch_filter else stack
				self._prepared_stack = prepared          # reused by the z-projected estimate
				if self.debug_info_level >= 2:
					self._normalization_report(stack, prepared, otfs_split)
				spatial_frequency_orders = self._compute_spatial_frequency_orders(prepared)
			elif self.notch_filter and self.debug_info_level:
				print('notch filter not applied: the spatial frequency orders were passed in (filter the stack before computing them)')
			original.dimensions = (1, 1, 1)
			self._components = True; self._orders = spatial_frequency_orders
			return ModulationEstimatorInversionSymmetry.estimate_modulations(self, None, spatial_frequency_orders)
		finally:
			self._components = False
			self.illumination, self.effective_otfs, original.dimensions = saved

	def _normalization_report(self, stack: np.ndarray, prepared: np.ndarray, otfs) -> None:
		"""noise power / DC along the chain: raw frame -> after the notch kernel -> mean of the frames (the unmixed order 0 is printed with the orders). Noise power = median |FT|^2 / ln 2 beyond the cut-off of order 0 (3D support), DC = FT at q = 0.
		For Poisson noise (photons) the FT of a frame has noise power = DC = number of photons. compute_spatial_frequency_orders (unitary=False, ideal phases) gives order_m = sum_n exp(-i m phi_n) frame_n: order 0 = SUM of the frames, DC = Mt F, noise power = Mt g F, noise / DC = g, the same as in one frame (a MEAN would give g / Mt). A linear filter K multiplies the DC by K(0) and the noise power by K(q)^2."""
		for r in range(stack.shape[0]):
			beyond, centre = otfs[(r, (0, 0, 0))] <= self._otf_tolerance(otfs[(r, (0, 0, 0))]), None
			for name, volume in (('raw frame 0', stack[r, 0]), ('frame 0 after the notch kernel', prepared[r, 0]), ('sum of the raw frames', np.sum(stack[r], axis=0)), ('sum of the frames after the notch kernel', np.sum(prepared[r], axis=0))):
				spectrum = hpc_utils.wrapped_fftn(volume); dc = np.abs(spectrum[tuple(s // 2 for s in spectrum.shape)])
				noise = np.median(np.abs(spectrum[beyond]) ** 2) / np.log(2) if np.any(beyond) else np.nan
				print(f"r = {r}: {name}: DC {dc:.4g}, noise power beyond the cut-off {noise:.4g}, noise / DC {noise / dc:.4g}  (per voxel of the {spectrum.size} voxels: mean {dc / spectrum.size:.4g}, noise variance {noise / spectrum.size:.4g}; Poisson: equal)")

	def _notch_volume(self, volume: np.ndarray) -> np.ndarray:
		"""every z-slice (last axis) convolved with the notch kernel: a LATERAL filter, the 3D spectrum is multiplied by K(q_x, q_y), the same for all q_z"""
		notch_kernel = kernels.finite_notch_kernel(self.notch_kernel_size)
		return np.stack([scipy.signal.convolve(volume[..., i], notch_kernel, mode='same') for i in range(volume.shape[-1])], axis=-1)

	def _notch_filtered(self, stack: np.ndarray) -> np.ndarray:
		"""copy of the stack, every z-slice convolved with the notch kernel"""
		filtered = np.array(stack, dtype=float, copy=True)
		for r in range(filtered.shape[0]):
			for n in range(filtered.shape[1]):
				filtered[r, n] = self._notch_volume(filtered[r, n])
		return filtered

	# ---- 2. z-projected orders ----------------------------------------------------------------------------------------------------
	def _estimate_projected(self, stack) -> dict:
		from Illumination import IlluminationPlaneWaves2D
		optical_system_2d = self.optical_system.project_in_2D()
		illumination_2d = IlluminationPlaneWaves2D.init_from_3D(self._illumination_input.project_in_quasi_2D())
		stack_2d = np.sum(getattr(self, '_prepared_stack', None) if getattr(self, '_prepared_stack', None) is not None else stack, axis=-1)          # the notch filtered stack of the components (lateral kernel per z-slice: cancels in the ratio y / x, removes the lateral DC) if there is one
		if self.projected_estimator == 'least_squares':
			print("WARNING: the z-projected composite orders are estimated by the LEAST-SQUARES estimator (ModulationEstimatorLeastSquares2D: a = <g I_0, g_0 I> / <g I_0, g I_0> over the pixels where both model OTFs are non-zero), not by inversion symmetry. "
				  "The noise of order 0 is not subtracted, so a is too low where it is not small (in the z-sum the fixed-pattern noise of order 0 adds up). |a| of this estimate enters the cos law for the axial phase offsets. projected_estimator = 'inversion_symmetry' switches back.")
			estimator_2d = ModulationEstimatorLeastSquares2D(illumination_2d, optical_system_2d, debug_info_level=0, ignore_orders={m[:2] for (r, m) in self.ignored})
			modulations_2d = estimator_2d.estimate_modulations(stack=stack_2d)          # complex a (the phase of the projected order is not used)
			if self.debug_info_level:
				for (r, m), a in modulations_2d.items():
					if any(m) and tuple(m) > tuple(-v for v in m):
						print(f"r = {r}, projected order {tuple(int(v) for v in m)}: |a| = {abs(a):.4f} (least squares), phase {np.degrees(np.angle(a)):+.1f} deg")
			modulations_2d = {key: float(abs(a)) for key, a in modulations_2d.items()}
		else:
			estimator_2d = ModulationEstimatorInversionSymmetry2D(illumination_2d, optical_system_2d, SSNRc=self.SSNRc, debug_info_level=self.debug_info_level,
														  mode=self.mode, n_strongest=self.n_strongest,
												  ignore_orders={m[:2] for (r, m) in self.ignored})
			estimator_2d.noise_subtraction, estimator_2d.denominator_snr = self.projected_noise_subtraction, self.denominator_snr
			modulations_2d = estimator_2d.estimate_modulations(stack=stack_2d)
		self._projected_otf_ratio = {}          # normalisation of the projected order: its model OTF relative to the OTF of one component at q_z = 0 (median over the pixels where both exceed the tolerance): 2 = the sum of both components (weight 4), 1 = one component (weight 1)
		for (r, m), otf in estimator_2d.effective_otfs.items():
			tol = self._otf_tolerance(otf)
			kappa = self._split_otfs.get((r, (*m, 1)))
			if kappa is None or kappa.shape[:2] != otf.shape:
				continue
			kappa, g = np.abs(kappa[..., kappa.shape[-1] // 2]), np.abs(otf)
			used = (kappa > 10 * tol) & (g > 10 * tol)
			if np.any(used):
				self._projected_otf_ratio[(r, tuple(int(v) for v in m))] = float(np.median(g[used] / kappa[used]))
		return {(r, (*m, 0)): value for (r, m), value in modulations_2d.items()}

	# ---- 3. offsets ---------------------------------------------------------------------------------------------------------------
	def _axial_phase_offsets(self, separate: dict, combined: dict) -> dict:
		offsets = {}
		self._weights_used = {}
		for (r, m), a_c in combined.items():
			if m[2] != 0 or all(v == 0 for v in m):
				continue
			a_u, a_l = separate.get((r, (m[0], m[1], 1))), separate.get((r, (m[0], m[1], -1)))
			if a_u is None or a_l is None:
				continue
			weights = dict(self.axial_offset_weights)
			if weights['weight_combined'] is None:          # measured: the model OTF of the projected order relative to one component, squared (1 if it could not be measured)
				weights['weight_combined'] = getattr(self, '_projected_otf_ratio', {}).get((r, (int(m[0]), int(m[1]))), 1.0) ** 2
			self._weights_used[(r, (int(m[0]), int(m[1])))] = weights['weight_combined']
			psi, cos_raw = axial_phase_offset(a_u, a_l, a_c, **weights)
			offsets[(r, (m[0], m[1]))] = psi
			if self.debug_info_level >= 2 and (r, (-m[0], -m[1])) not in offsets:
				flag = '' if -1.0 <= cos_raw <= 1.0 else '  (cos outside [-1, 1]: inconsistent amplitudes)'
				print(f"r = {r}, order {(m[0], m[1])}: a_upper = {a_u:.4f}, a_lower = {a_l:.4f}, a_combined = {a_c:.4f}, weight_combined = {weights['weight_combined']:.2f}  ->  |psi| = {np.degrees(psi):.1f} deg{flag}")
		return offsets



class ModulationEstimatorLeastSquares2D(ModulationEstimatorLeastSquares):
	required_dimensionality = 2


class ModulationEstimatorLeastSquares3D(ModulationEstimatorLeastSquares):
	required_dimensionality = 3


class ModulationPeakHeightRatioEstimator2D(ModulationPeakHeightRatioEstimator):
	required_dimensionality = 2


class ModulationPeakHeightRatioEstimator3D(ModulationPeakHeightRatioEstimator):
	required_dimensionality = 3


MODULATION_ESTIMATORS = {
	'least_squares': (ModulationEstimatorLeastSquares2D, ModulationEstimatorLeastSquares3D),
	'peak_height_ratio': (ModulationPeakHeightRatioEstimator2D, ModulationPeakHeightRatioEstimator3D),
	'ratios_inversion': (ModulationEstimatorInversionSymmetry2D, ModulationEstimatorInversionSymmetry3D),
}


def make_modulation_estimator(method_name: str, illumination: PlaneWavesSIM, optical_system: OpticalSystem, **kwargs) -> ModulationEstimator:
	"""2D or 3D version of the estimator of the method, chosen from illumination.dimensionality."""
	if method_name not in MODULATION_ESTIMATORS:
		raise ValueError(f"Unknown method of modulation estimation {method_name}. Available methods are {tuple(MODULATION_ESTIMATORS)}")
	if illumination.dimensionality not in (2, 3):
		raise ValueError(f"Unsupported dimensionality {illumination.dimensionality}")
	return MODULATION_ESTIMATORS[method_name][illumination.dimensionality - 2](illumination, optical_system, **kwargs)