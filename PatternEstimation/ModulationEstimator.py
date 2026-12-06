# ModulationEstimator.py v3.1: relative phases of the orders (self.relative_phases; return_phases=True returns complex amplitudes a exp(i gamma); signed axial phase offsets in 3D). v3.0: inversion symmetry method rewritten (one linear estimate_modulations, n_strongest pixels, modes 'regression' / 'histogram', debug plots of the separated orders)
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

	def __init__(self,
				 illumination: PlaneWavesSIM,
				 optical_system: OpticalSystem,
				 effective_otfs: dict = None,
				 treat_composite_orders_separately: bool = False,
				 SSNRc: float = 1, 
				 debug_info_level: int = 1,
				 estimate_axial_phase_offsets: bool = True,
				 notch_filter: bool = True,
				 notch_kernel_size: int = 9,
				 mode: str = 'regression',
				 n_strongest: int = 100,
				 return_phases: bool = False):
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
		self.n_strongest = n_strongest        # inversion symmetry method: number of pixels that enter the estimate (fewer if there are fewer)
		self.return_phases = return_phases    # inversion symmetry method: True -> estimate_modulations returns the complex amplitudes a_m exp(i gamma_m) instead of the real a_m
		self.relative_phases = {}             # {(r, m): gamma_m in rad}   phase of the order m relative to the zero order, w.r.t. the phase matrix used for the separation (always filled)
		self.relative_phase_std = {}          # {(r, m): rad}              std of the pixel phases (not the error of the mean)
		self.signed_phase_offsets = {}        # {(r, (m1, m2)): psi in (-pi, pi]}   3D composite orders: gamma_upper - gamma_lower (signed, from the complex orders)
		self.treat_composite_orders_separately = treat_composite_orders_separately
		self.estimate_axial_phase_offsets = estimate_axial_phase_offsets      # 3D, dimensions[2] == 0 only
		self.notch_filter = notch_filter                                    # 3D, separate axial components: suppress the axial stripes of the raw stack
		self.notch_kernel_size = notch_kernel_size
		self.phase_offsets = {}              # {(r, (m1, m2)): |psi| in rad}      filled by the 3D estimators of composite orders
		self.separate_modulations = {}       # {(r, (m1, m2, +-1)): a}            amplitudes of the axial components
		self.combined_modulations = {}       # {(r, (m1, m2, 0)): a}              amplitudes of the z-projected orders
		self.separate_phases, self.combined_phases = {}, {}      # the same keys: relative phases gamma (rad)

		self._illumination_input = illumination
		self.illumination = illumination
		if effective_otfs is None:
			mode = 'split' if (treat_composite_orders_separately and illumination.dimensionality == 3) else \
				   'projected' if illumination.dimensionality == 3 else 'native'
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
				if key[0] != r or key == key_zero:
					continue
				I = spatial_frequency_orders[key]
				g = self.effective_otfs[key]
				I0f = np.copy(I0)
				f1 = g * I0f
				f2 = g0 * I
				print('Max values of f1 and f2 for key', key, ':', np.amax(f1), np.amax(f2))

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
	|a_m / a_0| of every order from the inverse-symmetric products of the unmixed order spectra (u = order shifted by k_m / 2, v(q) = u(-q)):
		x = u_0 conj(v_0) = a_0^2 H H' S S',   y = u_m conj(v_m) = a_m^2 H H' S S'      (real object, S(-q) = conj(S(q)); H and S cancel)  ->  y = s x,  s = (a_m / a_0)^2.
	The n_strongest pixels with the largest locally smoothed signal/noise of x (all of them if there are fewer) are used, mode =
		'regression': s = sum |x| |y| / sum |x|^2,  a = sqrt(s)   (least squares through the origin of |y| on |x| = pixel ratios |y| / |x|
		              weighted with |x|^2; no noise subtraction: the pixels are chosen where x is far above its noise; the phases of x and y are NOT used (as in the original script), the phase coherence of y / x is only printed; sigma^2 = noise power of order 0 beyond the OTF support removes the noise power of x, no subtraction if it cannot be measured)
		'histogram' : a = most probable value of the pixel values sqrt(|y| / |x|) (highest bin of the histogram on (0, 1), refined over 1.5 bins)
	Pixels: both effective OTFs > zero_tolerance_otf and |order|, |order_0| > SSNRc * sqrt(max |order_0|) (Poisson noise amplitude).
	debug_info_level >= 1 prints one line per order, >= 2 plots the two orders (Fourier space and real space) and the histogram and the regression.
	Phase: gamma_m = arg of sum conj(order_0(q)) order_m(q + k_m) over the n_strongest pixels (the object cancels: = conj(c_0) c_m H H' |S(q)|^2, the same phase in every pixel),
	the phase of the coefficient c_m = a_m exp(i gamma_m) of the order in frame 0 RELATIVE TO THE PHASE MATRIX that was used to separate the orders (0 if the phase matrix already contains the
	global phase of the order, e.g. the zero order subtraction estimator; the full phase is arg phase_matrix[(r, 0, m)] + gamma_m). self.relative_phases, self.relative_phase_std (always),
	return_phases=True: the returned dict holds a_m exp(i gamma_m) (complex), c_{-m} = conj(c_m).
	Use ModulationEstimatorInversionSymmetry2D / 3D.
	"""
	zero_tolerance_otf = 10**-4
	_components = False       # True while the 3D class estimates the axial components of composite orders (see ModulationEstimatorInversionSymmetry3D)

	def estimate_modulations(self,
							 stack: np.ndarray | None = None,
							 spatial_frequency_orders: dict | None = None) -> dict:
		"""{(r, m): a_m} (real), or {(r, m): a_m exp(i gamma_m)} (complex) if return_phases"""
		return self._with_phases(self._estimate_amplitudes(stack, spatial_frequency_orders), self.relative_phases)

	def _with_phases(self, amplitudes: dict, phases: dict) -> dict:
		return {key: a * np.exp(1j * phases.get(key, 0.0)) for key, a in amplitudes.items()} if self.return_phases else amplitudes

	def _estimate_amplitudes(self,
							 stack: np.ndarray | None = None,
							 spatial_frequency_orders: dict | None = None) -> dict:
		if self.mode not in ('regression', 'histogram'):
			raise ValueError(f"mode must be 'regression' or 'histogram', got {self.mode!r}")
		if spatial_frequency_orders is None:
			spatial_frequency_orders = self._compute_spatial_frequency_orders(stack)
		otfs = self.effective_otfs
		tol = self.zero_tolerance_otf
		m0 = tuple([0] * self.illumination.dimensionality)
		canonical_half = utils.select_up_to_inversion(otfs.keys())
		modulations = {}
		phases, phases_std = {}, {}

		def hist_peak(v, lo, hi, nb):
			"""most probable value: centre of the highest histogram bin, refined by the mean of the values within 1.5 bins of it"""
			h, e = np.histogram(v, bins=nb, range=(lo, hi))
			c0 = 0.5 * (e[np.argmax(h)] + e[np.argmax(h) + 1])
			near = np.abs(v - c0) <= 1.5 * (e[1] - e[0])
			return float(np.mean(v[near])) if np.any(near) else c0

		for r in range(self.illumination.Mr):
			order0 = spatial_frequency_orders[(r, m0)]
			f0 = np.abs(np.amax(np.abs(order0))); thr = self.SSNRc * f0 ** 0.5
			modulations[(r, m0)] = 1.0; phases[(r, m0)] = 0.0
			for key in canonical_half:
				if key[0] != r or key == (r, m0):
					continue
				m = key[1]
				if self._components:      # 3D, separate axial components: the order of the projected index (m1, m2, 0), only the pixels where the OTF of the opposite component vanishes
					order = spatial_frequency_orders[(r, (m[0], m[1], 0))]
					m_neg = (m[0], m[1], -m[2])
					mask_m = (otfs[key] > tol) * ((otfs[(r, m_neg)] < tol) | (m_neg == m))
				else:
					order = spatial_frequency_orders[key]
					mask_m = (otfs[key] > tol)
				mask_m = mask_m * (np.abs(order) > thr); mask_0 = (otfs[(r, m0)] > tol) * (np.abs(order0) > thr); mask = mask_m * mask_0
				# ---- inverse-symmetric products about k_m / 2
				phase = np.einsum('...l, l->...', self.optical_system.x_grid, self.illumination.harmonics[key].wavevector / 2)
				shift = lambda a: hpc_utils.wrapped_fftn(hpc_utils.wrapped_ifftn(a) * np.exp(-1j * phase))
				mask_s = np.abs(shift(mask)) > 1e-1
				u, u0 = shift(order) * mask_s, shift(order0) * mask_s
				valid = mask_s & _reflect_q(mask_s)
				y = (u * np.conj(_reflect_q(u)))[valid]
				x = (u0 * np.conj(_reflect_q(u0)))[valid]
				# ---- the n_strongest pixels: ranked by the locally smoothed signal/noise of x (raw |x| would select positive noise fluctuations of x and bias the slope down; |u_0|^2 + |v_0|^2 would select pixels where one factor is only noise)
				pu = scipy.ndimage.gaussian_filter(np.abs(u0) ** 2, tuple(2 if size > 16 else 0 for size in u0.shape)); pv = _reflect_q(pu)       # smoothed |u_0|^2, |v_0|^2
				rank = (pu * pv / (pu + pv + 1e-300))[valid]          # ~ signal / noise of x = u_0 conj(v_0): large only where BOTH factors are strong
				used = np.argsort(rank)[::-1][:self.n_strongest]
				xs, ys = x[used], y[used]
				if len(xs) == 0 or np.sum(np.abs(xs) ** 2) == 0:
					print(f"{key}: no pixel with both OTFs > {tol:g} and amplitude > SSNRc * sqrt(max |order_0|) (SSNRc = {self.SSNRc:g}): modulation set to 0")
					modulations[key] = 0.0
					if (key[0], tuple(-np.array(m))) in self.illumination.harmonics:
						modulations[(key[0], tuple(-np.array(m)))] = 0.0
					continue
				a_pix = np.sqrt(np.abs(ys) / np.abs(xs))
				coherence = np.sum(np.conj(xs) * ys) / np.sum(np.abs(xs) * np.abs(ys))          # |.| = 1: y / x has the same phase in all pixels (0 deg: y = s x with s > 0)
				a_reg = float(np.sqrt(max(np.sum(np.abs(xs) * np.abs(ys)) / np.sum(np.abs(xs) ** 2), 0.0)))
				a_his = hist_peak(a_pix, 0.0, 1.0, 40)
				am = a_reg if self.mode == 'regression' else a_his
				# ---- phase relative to the zero order: conj(order_0(q)) order_m(q + k_m) = conj(c_0) c_m H H' |S(q)|^2 has the same phase in every pixel
				k_demod = np.array(self.illumination.harmonics[key].wavevector, dtype=float)
				if self._components:
					k_demod[-1] = 0.0                  # 3D components: the object is shifted laterally only
				phase_k = np.einsum('...l, l->...', self.optical_system.x_grid, k_demod)
				shift_k = lambda a: hpc_utils.wrapped_fftn(hpc_utils.wrapped_ifftn(a) * np.exp(-1j * phase_k))
				z = (np.conj(order0) * shift_k(order))[mask_0 & (np.abs(shift_k(mask_m.astype(float))) > 0.5)]
				z = z[np.argsort(np.abs(z))[::-1][:self.n_strongest]]
				gamma = float(np.angle(np.sum(z))) if len(z) else 0.0
				gamma_std = float(np.sqrt(-2 * np.log(max(np.abs(np.sum(z)) / np.sum(np.abs(z)), 1e-12)))) if len(z) else float('nan')       # circular std of the pixel phases
				if self.debug_info_level:
					w = np.abs(xs) ** 2
					print(f"{key}: {len(xs)} strongest of {int(valid.sum())} pixels, mode {self.mode}: regression {a_reg:.4f}, histogram peak {a_his:.4f}; "
						  f"pixel values mean {np.mean(a_pix):.4f} (weighted {np.sum(w * a_pix) / np.sum(w):.4f}), std {np.std(a_pix):.4f}; phase coherence of y/x {abs(coherence):.3f}, mean arg {np.degrees(np.angle(coherence)):.1f} deg  ->  a = {am:.4f}, gamma = {np.degrees(gamma):.2f} deg (pixel std {np.degrees(gamma_std):.2f})")
				if self.debug_info_level >= 2:
					sl = (Ellipsis, order.shape[-1] // 2) if order.ndim == 3 else (Ellipsis,)
					fig, ax = plt.subplots(2, 2, figsize=(9, 9), layout='constrained')
					for col, (name, a) in enumerate((('order 0', order0), (f'order {key[1]}', order))):
						ax[0, col].imshow(np.log10(1 + np.abs(a))[sl], origin='lower'); ax[0, col].set_title(f'{name}: |FT|, log10(1 + |.|)')
						ax[1, col].imshow(np.abs(hpc_utils.wrapped_ifftn(a))[sl], origin='lower'); ax[1, col].set_title(f'{name}: |real space|')
					fig.suptitle(f"rotation r = {r}, order {m}: separated orders")
					plt.show()
					fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
					ax[0].hist(a_pix, bins=40, range=(0, 1))
					ax[0].axvline(a_reg, color='r', label=f'regression {a_reg:.4f}'); ax[0].axvline(a_his, color='g', ls=':', label=f'histogram peak {a_his:.4f}')
					ax[0].set_xlabel('sqrt(|y| / |x|) = a_m / a_0 of the pixel'); ax[0].set_title(f'{len(xs)} strongest pixels'); ax[0].legend()
					ctx = np.arange(len(x))[::max(1, len(x) // 8000)]
					ax[1].loglog(np.abs(x[ctx]), np.abs(y[ctx]), '.', ms=2, color='0.7', label='valid pixels')
					ax[1].loglog(np.abs(xs), np.abs(ys), '.', ms=5, color='C0', label='used')
					xl = np.array([np.abs(xs).min(), np.abs(xs).max()])
					ax[1].loglog(xl, a_reg ** 2 * xl, 'r', label=f'regression |y| = {a_reg ** 2:.4g} |x|'); ax[1].loglog(xl, a_his ** 2 * xl, 'g:', label='histogram peak')
					ax[1].set_xlabel('|x| = |u_0 conj(v_0)|'); ax[1].set_ylabel('|y| = |u_m conj(v_m)|'); ax[1].set_title('regression'); ax[1].legend()
					fig.suptitle(f"rotation r = {r}, order {m}, mode {self.mode}")
					plt.show()
				modulations[key] = am; phases[key] = gamma; phases_std[key] = gamma_std
				inverse_key = (key[0], tuple(-np.array(m)))
				if inverse_key in self.illumination.harmonics:
					modulations[inverse_key] = am; phases[inverse_key] = -gamma; phases_std[inverse_key] = gamma_std
		self.relative_phases, self.relative_phase_std = phases, phases_std
		return modulations


class ModulationEstimatorInversionSymmetry2D(ModulationEstimatorInversionSymmetry):
	required_dimensionality = 2


class ModulationEstimatorInversionSymmetry3D(ModulationEstimatorInversionSymmetry):
	"""
	3D SIM.  illumination.dimensions[2] decides what an 'order' is:

	dimensions[2] == 1   every harmonic is a separate order; estimated on the 3D spectra directly (no projection, no offsets).

	dimensions[2] == 0   composite lateral orders m = (m1, m2): sum of the upper (m1, m2, +1) and the lower (m1, m2, -1) axial component.
		1. separate amplitudes a_u, a_l: the components are estimated one by one on the 3D spectra, in the pixels where the OTF copy of the other
		   component is zero (illumination with dimensions = (1, 1, 1), effective kernels of the single components);
		2. combined amplitude a_c: the stack is summed over z (the q_z = 0 plane), the illumination and the optical system are projected,
		   and the 2D estimator is applied; the result is lifted to the keys (r, (m1, m2, 0));
		3. phase offset psi between the components from a_u, a_l, a_c (axial_phase_offset): self.phase_offsets[(r, (m1, m2))] = |psi| in rad.
		   treat_composite_orders_separately selects what is RETURNED (True: the components, False: the projected orders); the other results
		   are kept in self.separate_modulations / self.combined_modulations. estimate_axial_phase_offsets = False skips the extra computation.
	Step 3 uses the cos law of axial_phase_offset (see there); it holds for objects of any thickness when the illumination is fixed to the focal plane
	(simulated: the energy of the projected order follows cos^2(psi / 2) for a dense thick object). The weights default to equal kernels and can be set in
	axial_offset_weights. Step 1 needs pixels where only one of the two OTF copies is non-zero.
	notch_filter (default True): the stack is convolved slice by slice with kernels.finite_notch_kernel(notch_kernel_size) before the components are estimated
	(removes the axial stripes that make the region of the components unreliable). It is applied only if the orders are computed here (spatial_frequency_orders is None).
	"""
	required_dimensionality = 3
	axial_offset_weights = dict(weight_upper=1.0, weight_lower=1.0, weight_cross=1.0, weight_combined=4.0)

	def estimate_modulations(self,
							 stack: np.ndarray | None = None,
							 spatial_frequency_orders: dict | None = None) -> dict:
		original = self._illumination_input
		if original.dimensions[2]:
			illumination, otfs = self._kernels('native')
			self.illumination, self.effective_otfs = illumination, otfs
			return self._with_phases(ModulationEstimatorInversionSymmetry._estimate_amplitudes(self, stack, spatial_frequency_orders), self.relative_phases)

		separate_returned = self.treat_composite_orders_separately
		separate = combined = None
		if separate_returned or self.estimate_axial_phase_offsets:
			separate = self._estimate_components(stack, spatial_frequency_orders)
			self.separate_modulations = separate; self.separate_phases = dict(self.relative_phases)
		if (not separate_returned) or self.estimate_axial_phase_offsets:
			combined = self._estimate_projected(stack)
			self.combined_modulations = combined
		if self.estimate_axial_phase_offsets and separate is not None and combined is not None:
			self.phase_offsets = self._axial_phase_offsets(separate, combined)
		if separate is not None:          # signed offset psi = gamma_upper - gamma_lower from the complex components (|psi| above comes from the amplitudes and has no sign)
			self.signed_phase_offsets = {(r, (m[0], m[1])): float(np.angle(np.exp(1j * (g - self.separate_phases[(r, (m[0], m[1], -1))]))))
										 for (r, m), g in self.separate_phases.items() if m[2] == 1 and (r, (m[0], m[1], -1)) in self.separate_phases}
			if self.debug_info_level:
				for key, psi in self.signed_phase_offsets.items():
					print(f"r = {key[0]}, order {key[1]}: signed psi = gamma_upper - gamma_lower = {np.degrees(psi):.1f} deg" + (f"  (|psi| from the amplitudes: {np.degrees(self.phase_offsets[key]):.1f} deg)" if key in self.phase_offsets else ''))
		return self._with_phases(separate, self.separate_phases) if separate_returned else self._with_phases(combined, self.combined_phases)

	# ---- 1. components ------------------------------------------------------------------------------------------------------------
	def _estimate_components(self, stack, spatial_frequency_orders) -> dict:
		original = self._illumination_input
		saved = (self.illumination, self.effective_otfs, original.dimensions)
		_, otfs_split = self._kernels('split')
		self.illumination, self.effective_otfs = original, otfs_split
		try:
			# the orders are computed FIRST, with the original (composite) dimensions: keys (r, (m1, m2, 0)) = projected indices (as in the original script);
			# only then the dimensions are set to (1, 1, 1) so that the upper / lower components are treated as separate orders
			if spatial_frequency_orders is None:
				spatial_frequency_orders = self._compute_spatial_frequency_orders(self._notch_filtered(stack) if self.notch_filter else stack)
			elif self.notch_filter and self.debug_info_level:
				print('notch filter not applied: the spatial frequency orders were passed in (filter the stack before computing them)')
			original.dimensions = (1, 1, 1)
			self._components = True
			return ModulationEstimatorInversionSymmetry._estimate_amplitudes(self, None, spatial_frequency_orders)
		finally:
			self._components = False
			self.illumination, self.effective_otfs, original.dimensions = saved

	def _notch_filtered(self, stack: np.ndarray) -> np.ndarray:
		"""copy of the stack, every z-slice convolved with the notch kernel"""
		notch_kernel = kernels.finite_notch_kernel(self.notch_kernel_size)
		filtered = np.array(stack, dtype=float, copy=True)
		for r in range(filtered.shape[0]):
			for n in range(filtered.shape[1]):
				for i in range(filtered.shape[-1]):
					filtered[r, n, ..., i] = scipy.signal.convolve(filtered[r, n, ..., i], notch_kernel, mode='same')
		return filtered

	# ---- 2. z-projected orders ----------------------------------------------------------------------------------------------------
	def _estimate_projected(self, stack) -> dict:
		from Illumination import IlluminationPlaneWaves2D
		optical_system_2d = self.optical_system.project_in_2D()
		illumination_2d = IlluminationPlaneWaves2D.init_from_3D(self._illumination_input.project_in_quasi_2D())
		stack_2d = np.sum(stack, axis=-1)
		estimator_2d = ModulationEstimatorInversionSymmetry2D(illumination_2d, optical_system_2d, SSNRc=self.SSNRc, debug_info_level=self.debug_info_level,
													  mode=self.mode, n_strongest=self.n_strongest)
		modulations_2d = estimator_2d._estimate_amplitudes(stack=stack_2d)
		self.combined_phases = {(r, (*m, 0)): value for (r, m), value in estimator_2d.relative_phases.items()}
		return {(r, (*m, 0)): value for (r, m), value in modulations_2d.items()}

	# ---- 3. offsets ---------------------------------------------------------------------------------------------------------------
	def _axial_phase_offsets(self, separate: dict, combined: dict) -> dict:
		offsets = {}
		for (r, m), a_c in combined.items():
			if m[2] != 0 or all(v == 0 for v in m):
				continue
			a_u, a_l = separate.get((r, (m[0], m[1], 1))), separate.get((r, (m[0], m[1], -1)))
			if a_u is None or a_l is None:
				continue
			psi, cos_raw = axial_phase_offset(a_u, a_l, a_c, **self.axial_offset_weights)
			offsets[(r, (m[0], m[1]))] = psi
			if self.debug_info_level:
				flag = '' if -1.0 <= cos_raw <= 1.0 else '  (cos outside [-1, 1]: inconsistent amplitudes)'
				print(f"r = {r}, order {(m[0], m[1])}: a_upper = {a_u:.4f}, a_lower = {a_l:.4f}, a_combined = {a_c:.4f}  ->  |psi| = {np.degrees(psi):.1f} deg{flag}")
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