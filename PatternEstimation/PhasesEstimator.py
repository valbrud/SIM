# PhasesEstimator.py v5.7: ignore_orders: the ignored orders are used nowhere in an estimate (ZOS: scale factors, pixel regions, separation, offset; regression: competing copies); in ZOS they only fix the sign ambiguity of their own phases. v5.5: ignore_orders (all estimators, orders m as in the harmonics keys), old name PhasesZeroOrderRemovalEstimator removed. v5.4: dynamic_amplitudes option (moduli in the phase matrix), debug: steps per estimated order + figures at level 2, energy ratio instead of share. v5.3: order moduli free per frame (energy matrix of the frame spectra with the zero order direction removed), compact debug output. v5.2: joint fit, normalisation, peak_radius. v5.1: regression = dominant eigenvector of the noise-subtracted energy matrix (no reference frame). v5.0: zero order subtraction rewritten: n_strongest pixels, modes 'regression' / 'histogram', no regions beyond the Voronoi cell, no fallbacks
from __future__ import annotations

"""
PhasesEstimator.py

This module contains phase-matrix estimators used by SIM illumination-pattern
estimation.

Responsibilities:
    PhasesEstimator - Shared phase-estimator configuration and helpers.
    PhasesAutocorrelationEstimator - Phase estimation from autocorrelation peaks.
    PhasesCrossCorrelationEstimator - Phase estimation from cross-correlation optimization.
    PhasesPeakValueEstimator - Phase estimation from direct Fourier peak values.
    PhasesWeakObjectRegressionEstimator - Phase estimation from pairwise regressions of demodulated spectra (weak object).
"""

import os.path
import itertools
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.append(project_root)
sys.path.append(current_dir)

from abc import abstractmethod

import numpy as np
from scipy import ndimage
import scipy.optimize
from scipy.optimize import minimize
from scipy.signal.windows import tukey

import utils
from hpc_utils import wrapped_fftn, wrapped_ifftn
from Illumination import PlaneWavesSIM
from OpticalSystems import OpticalSystem
from PatternEstimation.PeaksEstimator import PeaksEstimatorCrossCorrelation
from utils import off_grid_ft
import Reconstructor
import matplotlib.pyplot as plt

class PhasesEstimator:
    _resolves_sublattice = False         # True: the estimator resolves the ambiguity of the phases of the ignored orders by continuity along the frames (see _check_determined)
    def __init__(self,
                 illumination: PlaneWavesSIM,
                 optical_system: OpticalSystem,
                 first_order_phases: bool = True,
                 phase_estimation_method: str = 'autocorrelation',
                 debug_info_level: int = 1,
                 ignore_orders: tuple = ()):
        utils.validate_init_types(
            illumination=(illumination, PlaneWavesSIM),
            optical_system=(optical_system, OpticalSystem),
            first_order_phases=(first_order_phases, bool),
        )
        self.illumination = illumination
        self.optical_system = optical_system
        if self.illumination.dimensionality != self.optical_system.dimensionality:
            raise ValueError(
                f"Illumination and optical system dimensionality do not match: "
                f"{self.illumination.dimensionality} != {self.optical_system.dimensionality}"
            )
        self.first_order_only = first_order_phases
        self.phase_estimation_method = phase_estimation_method
        self.debug_info_level = debug_info_level
        self._m = utils.select_up_to_inversion(self.illumination.harmonics)
        if first_order_phases:
            self._m = self.illumination.filter_first_orders(self._m)
        ignored = {tuple(sign * v for v in m) for m in ignore_orders for sign in (1, -1)}
        self._ignored = {key for key in self.illumination.harmonics if key[1] in ignored}      # not estimated: their phases follow from the others, phi_{n,m} = m . beta_n (as with first_order_phases)
        if self._ignored:
            self._m = [key for key in self._m if key not in self._ignored]
            self._check_determined()

    def _check_determined(self):
        """the estimated orders must fix the phases of all orders (rank); if their indices generate only a sublattice (gcd of the minors g > 1, e.g. the second harmonics (2, 0), (0, 2)
        without the orders between them) the others are fixed up to multiples of 2 pi / g in every frame: resolved by the continuity of the base phases along the frames"""
        import math
        nd = self.illumination.find_non_degenerate_dimensions()
        for r in range(self.illumination.Mr):
            rows = sorted({tuple(m[i] for i in nd) for (r_, m) in (self._m if self.first_order_only else self.illumination.harmonics) if r_ == r and (r, m) not in self._ignored and any(m[i] for i in nd)})
            if np.linalg.matrix_rank(np.array(rows, dtype=float)) < len(nd):
                raise ValueError(f"ignore_orders: the remaining orders {rows} do not determine the phases of all orders (rotation r = {r})")
            minors = [round(abs(np.linalg.det(np.array(sub, dtype=float)))) for sub in itertools.combinations(rows, len(nd))]
            if math.gcd(*minors) > 1 and not self._resolves_sublattice:
                raise ValueError(f"ignore_orders: the remaining orders {rows} fix the other phases only up to multiples of 2 pi / {math.gcd(*minors)} per frame, {type(self).__name__} cannot resolve that (PhasesZeroOrderSubtractionEstimator can)")
            if self.debug_info_level and math.gcd(*minors) > 1:
                print(f"ignore_orders: r = {r}, the remaining orders {rows} fix the other phases up to multiples of 2 pi / {math.gcd(*minors)} per frame (continuity along the frames, |step| < pi / {math.gcd(*minors)})")

    @property
    def _linear(self) -> bool:
        """True: the phases of all orders are tied, phi_{n,m} = m . beta_n"""
        return self.first_order_only or bool(self._ignored)

    def estimate_phases(self,
                        stack: np.ndarray | None = None,
                        refined_wavevectors: dict | None = None,
                        spatial_frequency_orders: dict | None = None) -> dict:
        del spatial_frequency_orders
        return self.estimate_phase_matrix(stack, refined_wavevectors)

    @abstractmethod
    def estimate_phase_matrix(self,
                              stack: np.ndarray | None,
                              refined_wavevectors: dict | None) -> dict:
        ...

    def _compute_full_phase_matrix_from_first_order_phases(self, phase_matrix: dict) -> dict:
        non_degenerate_dimensions = self.illumination.find_non_degenerate_dimensions()
        for r in range(self.illumination.Mr):
            for n in range(self.illumination.Mt):
                vec_m = []
                vec_phases = []
                for index in phase_matrix:
                    m = index[2]
                    if index[0] == r and index[1] == n and tuple([r, m]) in self._m:
                        vec_m.append(np.array([m[i] for i in non_degenerate_dimensions]))
                        vec_phases.append(np.angle(phase_matrix[index]))
                vec_m, vec_phases = np.array(vec_m, dtype=float), np.array(vec_phases)
                if np.linalg.matrix_rank(vec_m) < len(non_degenerate_dimensions):
                    raise ValueError(f"the estimated orders do not determine the phases of all orders (r = {r}); ignore_orders / first_order_phases leave too few orders")
                base_phase_vectors = np.linalg.solve(vec_m, vec_phases) if len(vec_m) == len(non_degenerate_dimensions) else self._base_phases(vec_m, vec_phases)

                for harmonic in self.illumination.harmonics:
                    r_, m = harmonic
                    if r_ == r:
                        phase = np.dot(np.array([m[i] for i in non_degenerate_dimensions]), np.array(base_phase_vectors))
                        phase_matrix[r, n, m] = np.exp(1j * phase)
        return phase_matrix

    @staticmethod
    def _base_phases(vec_m: np.ndarray, angles: np.ndarray) -> np.ndarray:
        """base phases from more orders than base phases: wrapped least squares of angles = vec_m . base (mod 2 pi)"""
        d = vec_m.shape[1]
        grid = np.linspace(-np.pi, np.pi, 72 if d < 3 else 36, endpoint=False)
        candidates = np.array(np.meshgrid(*([grid] * d), indexing='ij')).reshape(d, -1).T
        target = np.exp(1j * angles)
        start = candidates[np.argmin(np.sum(np.abs(np.exp(1j * (candidates @ vec_m.T)) - target) ** 2, axis=1))]
        residual = lambda x: np.concatenate([(np.exp(1j * (vec_m @ x)) - target).real, (np.exp(1j * (vec_m @ x)) - target).imag])
        return scipy.optimize.least_squares(residual, start).x

    @staticmethod
    def _dict_to_tensor(data: dict, *index_grids) -> np.ndarray:
        shape = tuple(len(g) for g in index_grids)
        tensor = np.zeros(shape, dtype=complex)
        for pos in np.ndindex(shape):
            tensor[pos] = data[tuple(g[i] for g, i in zip(index_grids, pos))]
        return tensor

    def _peak_values(self, stack: np.ndarray, refined_wavevectors: dict) -> dict:
        peak_values = {}
        grid = self.optical_system.x_grid
        for n in range(stack.shape[1]):
            for index in self._m:
                r = index[0]
                m = index[1]
                wavevector = refined_wavevectors[index] / (2 * np.pi)
                ft = off_grid_ft(stack[r, n], grid, np.array((wavevector,)))
                peak_values[(r, n, m)] = np.abs(ft)

        return peak_values

    def _to_images(self, peak_values: dict) -> np.ndarray:
        mt = self.illumination.Mt
        mr = self.illumination.Mr
        peak_images = np.zeros((mr, mt, len(self._m)), dtype=np.float64)
        for r in range(mr):
            for n in range(mt):
                for h, m in enumerate(sorted(m for (r_, m) in self._m if r_ == r)):
                    peak_images[r, n, h] = peak_values[(r, n, m)]
        return peak_images

    def _compute_spatial_frequency_orders(self, stack: np.ndarray | None, illumination: PlaneWavesSIM | None) -> dict:
        if stack is None:
            raise ValueError("Empty stack")
        if illumination is None:
            illumination = self.illumination
        reconstructor_class = Reconstructor.ReconstructorFourierDomain2D if illumination.dimensionality == 2 else Reconstructor.ReconstructorFourierDomain3D
        reconstructor = reconstructor_class(illumination, self.optical_system, return_ft=True, unitary=False)
        return reconstructor.compute_spatial_frequency_orders(stack)

class PhasesAutocorrelationEstimator(PhasesEstimator):
    def estimate_phase_matrix(self,
                              stack: np.ndarray | None,
                              refined_wavevectors: dict | None) -> dict:
        phase_matrix = {}
        zero_m = tuple([0] * self.optical_system.dimensionality)

        for r in range(self.illumination.Mr):
            for n in range(self.illumination.Mt):
                phase_matrix[(r, n, zero_m)] = 1.0 + 0.0j

        for m_idx in self._m:
            r = m_idx[0]
            single_pattern = PeaksEstimatorCrossCorrelation.phase_modulation_patterns(
                self.optical_system, {m_idx: refined_wavevectors[m_idx]}
            )
            autocorrelation = PeaksEstimatorCrossCorrelation.autocorrelation_matrix(
                self.optical_system,
                self.illumination,
                stack,
                r,
                single_pattern,
                self.optical_system.otf_frequencies,
            )
            sample_arr = next(iter(autocorrelation.values()))
            center = tuple(s // 2 for s in sample_arr.shape)
            for n in range(self.illumination.Mt):
                phase_val = np.angle(autocorrelation[(m_idx, n)][center])
                phase_matrix[(r, n, m_idx[1])] = np.exp(1j * phase_val)
                phase_matrix[(r, n, tuple(-v for v in m_idx[1]))] = np.exp(-1j * phase_val)

        if self._linear:
            phase_matrix = self._compute_full_phase_matrix_from_first_order_phases(phase_matrix)
        return phase_matrix


class PhasesCrossCorrelationEstimator(PhasesEstimator):
    @staticmethod
    def _loss_function(Cmm1m2: np.ndarray, phimn: np.ndarray, weight: np.ndarray) -> float:
        Dmm1m2 = phimn @ Cmm1m2 @ phimn.conj().T
        return float(np.sum(weight * np.abs(Dmm1m2) ** 0.5))

    @staticmethod
    def _order_weight_tensor(shift_orders: list, full_orders: list) -> np.ndarray:
        weight = np.zeros((len(shift_orders), len(full_orders), len(full_orders)))
        for mi, m in enumerate(shift_orders):
            neg_m = tuple(-v for v in m)
            for i1, m1 in enumerate(full_orders):
                for i2, m2 in enumerate(full_orders):
                    diff = tuple(a - b for a, b in zip(m1, m2))
                    if m1 != m2 and diff != m and diff != neg_m:
                        weight[mi, i1, i2] = 1.0
        return weight


    def estimate_phase_matrix(self,
                              stack: np.ndarray | None,
                              refined_wavevectors: dict | None) -> dict:
        dimensionality = self.optical_system.dimensionality
        zero_m = tuple([0] * dimensionality)
        mt = self.illumination.Mt
        non_deg_dims = self.illumination.find_non_degenerate_dimensions()
        phase_matrix = PhasesAutocorrelationEstimator.estimate_phase_matrix(self, stack, refined_wavevectors)

        for r in range(self.illumination.Mr):
            m_r = sorted(m for (r_, m) in self._m if r_ == r)
            if not m_r:
                continue
            shift_orders = m_r + [zero_m]
            harmonics_r = sorted(m for (r_, m) in self.illumination.harmonics if r_ == r)
            x0 = np.array([np.angle(phase_matrix[(r, n, m)]) for n in range(mt) for m in m_r])

            raw = {}
            for m in shift_orders:
                m_idx = (r, m)
                shift_wavevector = refined_wavevectors[m_idx] if m != zero_m else np.zeros(dimensionality)
                pattern_m = PeaksEstimatorCrossCorrelation.phase_modulation_patterns(
                    self.optical_system, {m_idx: shift_wavevector}
                )
                correlation = PeaksEstimatorCrossCorrelation.cross_correlation_matrix(
                    self.optical_system, self.illumination, stack, r, pattern_m, self.optical_system.otf_frequencies,
                )
                sample_arr = next(iter(correlation.values()))
                center = tuple(s // 2 for s in sample_arr.shape)
                for n1 in range(mt):
                    for n2 in range(mt):
                        raw[(m, n1, n2)] = correlation[(m_idx, n1, n2)][center]
            Cmm1m2 = self._dict_to_tensor(raw, shift_orders, list(range(mt)), list(range(mt)))
            weight = self._order_weight_tensor(shift_orders, harmonics_r)
            vec_m = np.array([[m[i] for i in non_deg_dims] for m in m_r])

            def merit(x, m_r=m_r, harmonics_r=harmonics_r, vec_m=vec_m, Cmm1m2=Cmm1m2, weight=weight):
                x = x.reshape(mt, len(m_r))
                partial = {(r, n, zero_m): 1.0 + 0.0j for n in range(mt)}
                if self.first_order_only:
                    for n in range(mt):
                        base_phase = np.linalg.solve(vec_m, x[n])
                        for m in harmonics_r:
                            phase = np.dot([m[i] for i in non_deg_dims], base_phase)
                            partial[(r, n, m)] = np.exp(1j * phase)
                else:
                    for n in range(mt):
                        for h, m in enumerate(m_r):
                            partial[(r, n, m)] = np.exp(1j * x[n, h])
                            partial[(r, n, tuple(-v for v in m))] = np.exp(-1j * x[n, h])
                mixing_matrix = np.array([[partial[(r, n, m)] for m in harmonics_r] for n in range(mt)])
                phimn = np.linalg.pinv(mixing_matrix)
                return self._loss_function(Cmm1m2, phimn, weight)

            f0 = merit(x0)
            result = minimize(
                merit, x0, method="Nelder-Mead",
                options={"xatol": 1e-6, "fatol": max(abs(f0), 1.0) * 1e-6, "maxiter": 10000},
            )
            x_final = result.x if result.fun <= f0 else x0
            x_opt = np.mod(x_final, 2 * np.pi).reshape(mt, len(m_r))
            if self.debug_info_level:
                print("f0:", f0, "result.fun:", result.fun, "improved:", result.fun < f0)
                print("max |x_opt - x0|:", np.max(np.abs(np.mod(result.x - x0 + np.pi, 2 * np.pi) - np.pi)))
            if self.debug_info_level >= 2:
                print("x_final:", x_final)
            for n in range(mt):
                phase_matrix[(r, n, zero_m)] = 1.0 + 0.0j
                for h, m in enumerate(m_r):
                    phase_matrix[(r, n, m)] = np.exp(1j * x_opt[n, h])
                    if not self.first_order_only:
                        phase_matrix[(r, n, tuple(-v for v in m))] = np.exp(-1j * x_opt[n, h])

        if self._linear:
            phase_matrix = self._compute_full_phase_matrix_from_first_order_phases(phase_matrix)
        return phase_matrix


class PhasesPeakValueEstimator(PhasesEstimator):
    def estimate_phase_matrix(self,
                              stack: np.ndarray | None,
                              refined_wavevectors: dict | None) -> dict:
        phase_matrix = {}
        grid = self.optical_system.x_grid
        for n in range(stack.shape[1]):
            for index in self._m:
                r = index[0]
                m = index[1]
                wavevector = refined_wavevectors[index] / (2 * np.pi)
                ft = off_grid_ft(stack[r, n], grid, np.array((wavevector,)))
                phase_matrix[(r, n, m)] = np.exp(-1j * np.angle(ft))
                phase_matrix[(r, n, tuple(-v for v in m))] = np.exp(1j * np.angle(ft))
                phase_matrix[(r, n, tuple([0] * self.optical_system.dimensionality))] = 1.0 + 0.0j

        if self._linear:
            phase_matrix = self._compute_full_phase_matrix_from_first_order_phases(phase_matrix)
        return phase_matrix


class PhasesSidePeakSuppressionEstimator(PhasesEstimator):
    @staticmethod
    def _loss_function(spatial_frequency_orders: dict, harmonics: dict, grid: np.ndarray, extent=None) -> float:
        loss = 0.0
        dimensionality = grid.shape[-1]
        zero_m = tuple([0] * dimensionality)
        # qx = grid[: , 0,  0]
        # qy = grid[0, :,  1]
        # print(qx, qy)
        for key_order in harmonics.keys():
            order_ft = spatial_frequency_orders[key_order]
            order_zero_ft = spatial_frequency_orders[(0, zero_m)]
            order = wrapped_ifftn(order_ft)
            wavevector_order = harmonics[key_order].wavevector / (2 * np.pi)
            for key_harmonics in harmonics.keys():
                wavevector_peak = harmonics[key_harmonics].wavevector / (2 * np.pi)
                if np.allclose(wavevector_order, -wavevector_peak):
                    continue
                wavevector_side = wavevector_peak + wavevector_order
                # plt.imshow(np.log1p(10**4 * np.abs(spatial_frequency_orders[key_order])).T, extent=extent, origin='lower')
                # plt.plot(wavevector_order[1], wavevector_order[0], 'rx')
                # plt.show()
                residue = off_grid_ft(order, grid, np.array((wavevector_side,)))
                loss += np.abs(residue) ** 2
                # if key_order == (0, (1, 0)):
                #     plt.imshow(np.log1p(10**4 * np.abs(order_ft)).T, extent=extent, origin='lower')
                #     plt.plot(wavevector_side[0], wavevector_side[1], 'rx')
                #     plt.colorbar()
                #     plt.title(str(key_order) + str(key_harmonics) + f" Residue: {np.abs(residue) ** 2}")
                #     plt.show()
                # print
        return loss

    def estimate_phase_matrix(self,
                              stack: np.ndarray | None,
                              refined_wavevectors: dict | None) -> dict:
        dimensionality = self.optical_system.dimensionality
        zero_m = tuple([0] * dimensionality)
        mt = self.illumination.Mt
        non_deg_dims = self.illumination.find_non_degenerate_dimensions()

        phase_matrix = PhasesAutocorrelationEstimator.estimate_phase_matrix(self, stack, refined_wavevectors)
        # phase_matrix = {}
        # for n in range(mt):
        #     for r, m in self._m:
        #         phase_matrix[(r, n, zero_m)] = 1.0 + 0.0j
        #         phase_matrix[(r, n, m)] = 1.0 + 0.0j
        #         print(f"Setting phase for (r={r}, n={n}, m={m})")
        #         phase_matrix[(r, n, tuple(-v for v in m))] = 1.0 + 0.0j
        self.illumination.phase_matrix = phase_matrix
    
        for r in range(self.illumination.Mr):
            m_r = sorted(m for (r_, m) in self._m if r_ == r)
            if not m_r:
                continue
            shift_orders = m_r + [zero_m]
            harmonics_r = sorted(m for (r_, m) in self.illumination.harmonics if r_ == r)
            harmonics_dict_r = {
                (0, m): self.illumination.harmonics[(r, m)]
                for m in harmonics_r
            }
            for m in harmonics_r:
                harmonics_dict_r[(0, m)].wavevector = refined_wavevectors[(r, m)]

            stack_r = stack[r:r + 1]
            illumination_r = type(self.illumination)(
                harmonics_dict_r,
                self.illumination.dimensions,
                Mr=1,
                angles=(self.illumination.angles[r],),
            )
            x0 = np.array([np.angle(phase_matrix[(r, n, m)]) for n in range(mt) for m in m_r])


            vec_m = np.array([[m[i] for i in non_deg_dims] for m in m_r])

            def merit(x, m_r=m_r, harmonics_r=harmonics_r, vec_m=vec_m, stack_r=stack_r, illumination_r=illumination_r):
                x = x.reshape(mt, len(m_r))
                phase_matrix_r = {(0, n, zero_m): 1.0 + 0.0j for n in range(mt)}
                if self.first_order_only:
                    for n in range(mt):
                        base_phase = np.linalg.solve(vec_m, x[n])
                        for m in harmonics_r:
                            phase = np.dot([m[i] for i in non_deg_dims], base_phase)
                            phase_matrix_r[(0, n, m)] = np.exp(1j * phase)
                else:
                    for n in range(mt):
                        for h, m in enumerate(m_r):
                            phase_matrix_r[(0, n, m)] = np.exp(1j * x[n, h])
                            phase_matrix_r[(0, n, tuple(-v for v in m))] = np.exp(-1j * x[n, h])
                illumination_r.phase_matrix = phase_matrix_r
                spatial_frequency_orders_r = self._compute_spatial_frequency_orders(stack_r, illumination_r)
                q_grid = self.optical_system.q_grid
                extent = [q_grid[0, 0, 0], q_grid[-1, -1, 0], q_grid[0, 0, 1], q_grid[-1, -1, 1]]
                loss= self._loss_function(
                    spatial_frequency_orders_r,
                    illumination_r.harmonics,
                    self.optical_system.x_grid,
                    extent=extent,
                )
                print("loss:", loss)
                return loss
            

            f0 = merit(x0)
            result = minimize(
                merit,
                x0,
                method="BFGS",
                jac="2-point",
                options={"gtol": 1e-5, "maxiter": 50},
            )
            x_final = result.x if result.fun <= f0 else x0
            x_opt = np.mod(x_final, 2 * np.pi).reshape(mt, len(m_r))
            if self.debug_info_level:
                print("f0:", f0, "result.fun:", result.fun, "improved:", result.fun < f0)
                print("max |x_opt - x0|:", np.max(np.abs(np.mod(result.x - x0 + np.pi, 2 * np.pi) - np.pi)))
            if self.debug_info_level >= 2:
                spatial_frequency_orders_r = self._compute_spatial_frequency_orders(stack_r, illumination_r)
                for key, order in spatial_frequency_orders_r.items():
                    plt.imshow(np.log1p(10**4 * np.abs(order)))
                    plt.colorbar()
                    plt.title(f"Spatial frequency order: {key}")
                    plt.show()

            for n in range(mt):
                phase_matrix[(r, n, zero_m)] = 1.0 + 0.0j
                for h, m in enumerate(m_r):
                    phase_matrix[(r, n, m)] = np.exp(1j * x_opt[n, h])
                    if not self.first_order_only:
                        phase_matrix[(r, n, tuple(-v for v in m))] = np.exp(-1j * x_opt[n, h])

        if self._linear:
            phase_matrix = self._compute_full_phase_matrix_from_first_order_phases(phase_matrix)
        return phase_matrix




class PhasesWeakObjectRegressionEstimator(PhasesEstimator):
    """
    Phase estimation from pairwise regressions between demodulated spectra (weak-object / dominant-term principle).

    Model (any dimensionality, any lattice):  D_n(q) = H(q) sum_m c_{n,m} a_m S(q - k_m),  c_{n,0} = 1.
    Demodulating frame n by the order a gives  E_{n,a}(q) = D_n(q + k_a)  (Fourier shift, exact for sub-pixel k_a) and
        E_{n,a}(q) = c_{n,a} a_a H(q+k_a) S(q)  +  sum_{m != a} c_{n,m} a_m H(q+k_a) S(q + k_a - k_m).
    For a pair of orders (a, b) both E_{n,a} and E_{n,b} contain the SAME object value S(q). Where it dominates all the other
    terms (the object spectrum decays with |q|, so this is the Voronoi-type region where q is closer to 0 than to every
    competitor lattice point d in {k_m - k_a, m != a} U {k_m - k_b, m != b}) and both OTF copies are non-zero,
        E_{n,b}(q) / E_{n,a}(q)  ~  (c_{n,b} a_b H(q+k_b)) / (c_{n,a} a_a H(q+k_a)),   angle = phi_{n,b} - phi_{n,a}.
    The angle is taken from the regression (OLS of E_b on E_a through the origin: angle(sum conj(E_a) E_b), i.e. the
    autocorrelation of the data at the shift k_b - k_a restricted to the validity region). All pairs of the used orders are
    then combined by weighted least squares (weight = number of pixels of the pair region) on the wrapped angles, with the
    phases parametrised by the basis phase vector (first_order_phases=True: phi_{n,m} = m . beta_n) or free per order.

    Not valid for very sparse / flat-spectrum objects (the dominant-term approximation fails), and an aberrated (complex)
    OTF would add psi(q+k_b) - psi(q+k_a) to the angle, which is not corrected here.
    """
    # Convention of the returned matrix: phase_matrix[(r, n, m)] = c_{n,m} = coefficient of exp(+i k_m . x) in frame n relative to
    # the zero order, i.e. D_n(q) = H(q) sum_m c_{n,m} a_m S(q - k_m). This is the mixing matrix used by PhasesCrossCorrelationEstimator
    # (pinv(mixing) separates the orders) when the modulation pattern of the correlations is exp(-i k x), as in ModulationEstimator.
    # Set phase_sign = -1 if the output is the complex conjugate of what PhasesAutocorrelationEstimator returns for the same data.
    phase_sign = -1              # verified on real output: with +1 the phases were the complex conjugate of the reference (steps -120/+120 instead of +120/-120)
    otf_threshold = 0.05         # |H| / max|H| above which an OTF copy is considered non-zero
    dominance_ratio = 1.0        # rho: region |q| <= rho * |q - d| for every competitor d (1.0 = Voronoi cell, <1 stricter)
    apodization_alpha = 0.1      # Tukey window applied to the frames before the FFT (None: no window)
    min_pixels = 100             # pair regions with fewer pixels are ignored
    shared_copies = True         # also use the other spectrum copies shared by E_a and E_b (not only the central one, d = 0)
    order_amplitudes = None      # {m: a_m} (relative modulation of every order, e.g. the modulation estimates) -> amplitude-aware validity regions;
                                 # None: estimated from the data in a first pass if auto_amplitudes, else all orders are assumed equal
    auto_amplitudes = True       # estimate order_amplitudes from the regression slope |sum conj(E_0) E_m| / sum |E_0|^2 of the pairs (0, m)
    dominance_margin = 2.0       # the central copy must be this many times stronger than a competing copy (used with amplitudes)
    spectrum_exponent = 2.0      # |S(q)| ~ |q|^-p, used to turn amplitude ratios into distance ratios
    pair_statistic = 'histogram'   # 'histogram': Gaussian fit of the histogram of the pixel-wise angles (see _histogram_angle);
                                   # 'regression': angle(sum conj(E_a) E_b);  'ratio_mean': angle(mean(E_b/E_a / |E_b/E_a|))
    hist_bins = None             # number of histogram bins over (-pi, pi]; None: clip(N / 30, 36, 360) for a pair region of N pixels
    hist_threshold = 3.0         # only bins with counts > floor + hist_threshold * sqrt(floor) enter the Gaussian fit
    hist_floor_quantile = 0.5    # noise floor = this quantile of the bin counts (0.5: median; the peak occupies few bins)
    robust = True                # Cauchy re-weighting of the pair residuals in the final fit
    weighting = 'coherence'      # 'coherence': weight = N rho^2 / (1 - rho^2) (inverse angle variance; pairs with noise-only orders get ~0); 'pixels': number of pixels
    min_coherence = 0.05         # pairs with a noise-bias corrected coherence rho below this are not used ('coherence' weighting)
    max_fit_iterations = 20

    # ------------------------------------------------------------------ geometry
    def _order_vectors(self, r: int, refined_wavevectors: dict):
        dim = self.optical_system.dimensionality
        zero = tuple([0] * dim)
        orders = sorted(m for (r_, m) in self.illumination.harmonics if r_ == r)
        k = {m: (np.zeros(dim) if m == zero else np.asarray(refined_wavevectors[(r, m)], dtype=float)) for m in orders}
        return orders, k, zero

    def _used_orders(self, r: int, orders: list, zero: tuple) -> list:
        if not self.first_order_only:
            return [m for m in orders if (r, m) not in self._ignored]
        used = {zero}
        for (r_, m) in self._m:
            if r_ == r and m != zero:
                used.add(m)
                used.add(tuple(-v for v in m))
        return [m for m in orders if m in used]

    def _shifted_otf(self, otf_abs: np.ndarray, k: np.ndarray, freqs) -> np.ndarray:
        """|H|(q + k) on the grid (linear interpolation; only used for the support mask)."""
        shift = [-(k[i] / (2 * np.pi)) / (f[1] - f[0]) if len(f) > 1 else 0.0 for i, f in enumerate(freqs)]
        return ndimage.shift(otf_abs, shift, order=1, mode='constant', cval=0.0)

    @staticmethod
    def region_mask(Q: np.ndarray, q2: np.ndarray, d: np.ndarray, competitors: list, rho) -> np.ndarray:
        """True where the spectrum copy centred at d dominates every competing copy c:  |q - d|^2 <= rho_c^2 |q - c|^2.
        `competitors` is a list of vectors c, `rho` a scalar or a list of ratios rho_c (one per competitor)."""
        rhos = rho if isinstance(rho, (list, tuple, np.ndarray)) else [rho] * len(competitors)
        mask = np.ones(q2.shape, dtype=bool)
        for c, rc in zip(competitors, rhos):
            mask &= ((1 - rc ** 2) * q2 - 2 * (Q @ (d - rc ** 2 * c)) + d @ d - rc ** 2 * (c @ c)) <= 0
        return mask

    def pair_regions(self, r: int, refined_wavevectors: dict, return_masks: bool = False, amplitudes: dict | None = None):
        """Validity regions of all equations (a, b, m, m'): order pair (a, b) (inversion-mirrored pairs dropped) and a spectrum copy
        that E_a and E_b share.

        E_a(q) = D(q + k_a) contains the object spectrum of order m centred at q = k_m - k_a; E_b(q) = D(q + k_b) the one of order m'
        centred at q = k_m' - k_b. If these positions coincide (d = k_m - k_a = k_m' - k_b) both contain the SAME object values S(q - d), and
        around d (where this copy dominates the other copies) the angle of sum conj(E_a) E_b is phi_m' - phi_m.
        d = 0 (m = a, m' = b) is the central copy of the original method; with shared_copies = True all coinciding copies are used.
        Returns {(a, b, m, m'): flat pixel indices (or mask)}; the centre d and the competing copies are stored in self._region_info."""
        orders, k, zero = self._order_vectors(r, refined_wavevectors)
        used = self._used_orders(r, orders, zero)
        present = [m for m in orders if (r, m) not in self._ignored]           # copies that compete in the regions: ignored orders are not part of the estimate
        freqs = self.optical_system.otf_frequencies
        Q = np.stack(np.meshgrid(*[2 * np.pi * np.asarray(f, dtype=float) for f in freqs], indexing='ij'), axis=-1)
        q2 = np.sum(Q ** 2, axis=-1)
        otf_abs = np.abs(np.asarray(self.optical_system.otf))
        otf_abs = otf_abs / otf_abs.max()
        support = {m: self._shifted_otf(otf_abs, k[m], freqs) > self.otf_threshold for m in used}
        tol = 1e-9 * max([np.linalg.norm(v) for v in k.values()] + [1e-30])
        regions, info, seen = {}, {}, set()
        neg = lambda m: tuple(-v for v in m)
        for i, a in enumerate(used):
            for b in used[i + 1:]:
                key = tuple(sorted((a, b)))
                if tuple(sorted((neg(a), neg(b)))) in seen:
                    continue
                seen.add(key)
                pts_a = {m: k[m] - k[a] for m in present}
                pts_b = {m: k[m] - k[b] for m in present}
                every = list(pts_a.values()) + list(pts_b.values())
                if self.shared_copies:
                    candidates = [(m, mp) for m in present for mp in present if np.linalg.norm(pts_a[m] - pts_b[mp]) <= tol]
                else:
                    candidates = [(a, b)]
                for (m, mp) in candidates:
                    d = pts_a[m]
                    comps, ratios = [], []
                    # competing copies: (position, amplitude of its order, amplitude of the central copy it competes with)
                    entries = [(pts_a[n], n, m) for n in present if n != m] + [(pts_b[n], n, mp) for n in present if n != mp]
                    for c, n, centre in entries:
                        if np.linalg.norm(c - d) <= tol:
                            continue
                        if amplitudes is None:
                            rc = self.dominance_ratio
                        else:      # |S| ~ q^-p: a_centre |q-d|^-p >= margin a_n |q-c|^-p  <=>  |q-d| <= (a_centre / (margin a_n))^(1/p) |q-c|
                            rc = min(self.dominance_ratio, (amplitudes.get(centre, 1.0) / (self.dominance_margin * max(amplitudes.get(n, 1.0), 1e-12))) ** (1.0 / self.spectrum_exponent))
                        hit = [idx for idx, e in enumerate(comps) if np.linalg.norm(c - e) <= tol]
                        if hit:
                            ratios[hit[0]] = min(ratios[hit[0]], rc)
                        else:
                            comps.append(c); ratios.append(rc)
                    mask = support[a] & support[b] & self.region_mask(Q, q2, d, comps, ratios)
                    if np.sum(mask) >= self.min_pixels:
                        regions[(a, b, m, mp)] = mask if return_masks else np.flatnonzero(mask)
                        info[(a, b, m, mp)] = (d, comps)
        self._region_info = info
        return regions, used, orders, k, zero

    # --------------------------------------------------------------- parametrisation
    def _parametrisation(self, r: int, orders: list, zero: tuple):
        """A[m] such that phi_{n,m} = A[m] . x_n ; returns (A, P)."""
        if self._linear:
            nd = self.illumination.find_non_degenerate_dimensions()
            A = {m: np.array([m[i] for i in nd], dtype=float) for m in orders}
            return A, len(nd)
        canon = sorted(m for (r_, m) in self._m if r_ == r and m != zero)
        P = len(canon)
        A = {zero: np.zeros(P)}
        for h, m in enumerate(canon):
            e = np.zeros(P); e[h] = 1.0
            A[m] = e
            A[tuple(-v for v in m)] = -e
        for m in orders:
            A.setdefault(m, np.zeros(P))
        return A, P

    # ------------------------------------------------------------------- numerics
    def _apodization(self, shape):
        if not self.apodization_alpha:
            return 1.0
        w = np.ones(shape)
        for ax, s in enumerate(shape):
            if s > 2:
                shp = [1] * len(shape); shp[ax] = s
                w = w * tukey(s, self.apodization_alpha).reshape(shp)
        return w

    def _demodulate(self, frame_windowed: np.ndarray, k: np.ndarray) -> np.ndarray:
        """E(q) = D(q + k) through the Fourier shift theorem (exact for sub-pixel k)."""
        phase = np.einsum('...l, l->...', self.optical_system.x_grid, k)
        return wrapped_fftn(frame_windowed * np.exp(-1j * phase))

    def _pair_angle(self, ea: np.ndarray, eb: np.ndarray) -> float:
        if self.pair_statistic == 'ratio_mean':
            ratio = eb / np.where(np.abs(ea) > 0, ea, 1e-30)
            ratio = ratio / np.maximum(np.abs(ratio), 1e-30)
            return float(np.angle(np.mean(ratio)))
        return float(np.angle(np.sum(np.conj(ea) * eb)))

    def _histogram_angle(self, ea: np.ndarray, eb: np.ndarray):
        """
        Angle of the pair from the histogram of the pixel-wise angles  phi_p = angle(conj(E_a(q_p)) E_b(q_p)),  q_p in the validity region.
        Model: counts(phi) = A exp(-(phi - mu)^2 / (2 s^2)) + floor (wrapped); the floor is the level of the pixels without a usable
        signal (uniform angles). Only the bins above the floor (counts > floor + hist_threshold sqrt(floor)) are fitted by a Gaussian,
        with the same variance floor (Poisson counting statistics of the noise level) for every bin.
        Returns (mu, var_mu, ok, histogram data) where var_mu is the covariance-based variance of mu.
        """
        phi = np.angle(np.conj(ea) * eb)
        nb = int(self.hist_bins) if self.hist_bins else int(np.clip(round(len(phi) / 30), 36, 360))
        counts, edges = np.histogram(phi, bins=nb, range=(-np.pi, np.pi))
        centres = 0.5 * (edges[1:] + edges[:-1]); dphi = edges[1] - edges[0]
        floor = max(float(np.quantile(counts, self.hist_floor_quantile)), 1.0)
        sel = counts > floor + self.hist_threshold * np.sqrt(floor)
        mu0 = float(np.angle(np.sum(np.conj(ea) * eb)))               # regression angle: fallback and starting point
        if sel.sum() < 3:
            return mu0, np.inf, False, (counts, centres, floor, None)
        # contiguous run of selected bins (circular) that contains the highest bin
        peak = int(np.argmax(np.where(sel, counts, -1)))
        run = {peak}
        for step in (1, -1):
            j = peak
            while sel[(j + step) % nb] and len(run) < nb:
                j = (j + step) % nb; run.add(j)
        idx = np.array(sorted(run))
        if len(idx) < 3:
            return mu0, np.inf, False, (counts, centres, floor, None)
        x = self._wrap(centres[idx] - centres[peak]); y = counts[idx].astype(float)         # unwrapped around the peak bin
        sigma_y = np.sqrt(floor)
        def gauss(x, A, mu, s):
            return A * np.exp(-0.5 * ((x - mu) / s) ** 2)
        try:
            p0 = [y.max() - floor, x[np.argmax(y)], max(0.5 * (x.max() - x.min()), dphi)]
            popt, pcov = scipy.optimize.curve_fit(lambda xx, A, mu, s: gauss(xx, A, mu, s) + floor, x, y, p0=p0, sigma=np.full(len(x), sigma_y),
                                                  absolute_sigma=True, maxfev=2000)
            var_mu = float(pcov[1, 1])
            if not np.isfinite(var_mu) or var_mu <= 0 or abs(popt[2]) > np.pi:
                raise RuntimeError
            mu = self._wrap(centres[peak] + popt[1])
            return float(mu), var_mu, True, (counts, centres, floor, (popt, centres[peak], idx))
        except Exception:
            return mu0, np.inf, False, (counts, centres, floor, None)

    @staticmethod
    def _wrap(a):
        return (a + np.pi) % (2 * np.pi) - np.pi

    def _fit(self, theta: np.ndarray, J: np.ndarray, w: np.ndarray, x0: np.ndarray):   # w: weights of this frame
        x = x0.copy()
        weights = w.astype(float).copy()
        for it in range(self.max_fit_iterations):
            res = self._wrap(theta - J @ x)
            if self.robust and it >= 1:
                s = 1.4826 * np.median(np.abs(res)) + 1e-4
                weights = w / (1.0 + (res / (2.5 * s)) ** 2)
            sw = np.sqrt(weights)
            dx, *_ = np.linalg.lstsq(J * sw[:, None], res * sw, rcond=None)
            x = x + dx
            if np.max(np.abs(dx)) < 1e-10:
                break
        return x, self._wrap(theta - J @ x)

    # ------------------------------------------------------------------------ debug
    @staticmethod
    def _label(key) -> str:
        a, b, m, mp = key
        return f"{a} -> {b}" + ("" if (m, mp) == (a, b) else f" via copy {m} -> {mp}")

    def _debug_regions(self, r: int, refined_wavevectors: dict):
        """debug_info_level >= 3: text summary + figures of the validity regions (projected along the axes beyond the first two)."""
        masks, used, orders, k, zero = self.pair_regions(r, refined_wavevectors, return_masks=True)
        info = self._region_info
        freqs = [np.asarray(f, dtype=float) for f in self.optical_system.otf_frequencies]
        otf_abs = np.abs(np.asarray(self.optical_system.otf))
        project = lambda a, f: (f(a, axis=tuple(range(2, a.ndim))) if a.ndim > 2 else a)
        otf_img = np.log10(project(otf_abs, np.max) / otf_abs.max() + 1e-6)
        extent = [freqs[1][0], freqs[1][-1], freqs[0][0], freqs[0][-1]]      # x = axis 1, y = axis 0 (same units as otf_frequencies)
        print(f"--- r = {r}: orders used {used}")
        print("    order vectors k_m / 2 pi: " + ", ".join(f"{m}: {np.round(k[m] / (2 * np.pi), 4).tolist()}" for m in orders))
        for key, mask in masks.items():
            print(f"    {self._label(key)}: {int(np.sum(mask))} pixels, centred at d / 2 pi = {np.round(info[key][0] / (2 * np.pi), 3).tolist()}, {len(info[key][1])} competing copies")
        if not masks:
            print("    no valid regions (lower otf_threshold / raise dominance_ratio?)")
            return
        ncols = min(5, len(masks)); nrows = int(np.ceil(len(masks) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 3.4 * nrows), squeeze=False)
        for ax in axes.ravel():
            ax.axis('off')
        coverage = np.zeros(otf_img.shape)
        for ax, (key, mask) in zip(axes.ravel(), masks.items()):
            ax.axis('on')
            m2 = project(mask.astype(float), np.max)
            coverage += m2
            ax.imshow(otf_img, origin='lower', extent=extent, cmap='gray', vmin=-6, vmax=0, aspect='auto')
            ax.imshow(np.ma.masked_where(m2 < 0.5, m2), origin='lower', extent=extent, cmap='autumn', alpha=0.6, vmin=0, vmax=1, aspect='auto')
            d, comps = info[key]
            for c in comps:
                ax.plot(c[1] / (2 * np.pi), c[0] / (2 * np.pi), 'c+', markersize=7)
            ax.plot(d[1] / (2 * np.pi), d[0] / (2 * np.pi), 'wo', markersize=4)
            ax.set_title(f"{self._label(key)}\n{int(np.sum(mask))} px", fontsize=6)
            ax.tick_params(labelsize=6)
        fig.suptitle(f"r = {r}: validity regions (highlighted) over log10 OTF projection; white dot: centre of the shared copy, cyan +: competing copies "
                     f"({'3D, max-projection along the remaining axes' if otf_abs.ndim > 2 else '2D'})", fontsize=8)
        fig.tight_layout()
        fig2, ax2 = plt.subplots(figsize=(5, 5))
        im = ax2.imshow(coverage, origin='lower', extent=extent, cmap='viridis', aspect='auto')
        plt.colorbar(im, ax=ax2, label='number of regions covering the pixel')
        ax2.set_title(f"r = {r}: coverage")
        plt.show()

    def _debug_pairs(self, r, pairs, npix, rho, weights, active, theta, J, x_all, angles0, undetermined, hist0=None, hist_ok=None, var_mu=None):
        """debug_info_level >= 2: one line per pair (pixels, coherence, weight, status, rms residual over frames) + histograms of the pixel angles."""
        mt = theta.shape[0]
        residual = np.array([self._wrap(theta[n] - J @ x_all[n]) for n in range(mt)])           # (mt, pairs)
        rms = np.degrees(np.sqrt(np.mean(residual ** 2, axis=0)))
        print(f"--- r = {r}: pair statistics over {mt} frames (coherence = |sum conj(Ea) Eb| / sqrt(sum|Ea|^2 sum|Eb|^2), noise-bias corrected; "
              f"1 = pure signal, 0 = no common object content)")
        hist = self.pair_statistic == 'histogram' and hist_ok is not None
        print("    pair | pixels | coherence | weight | used | rms residual [deg]" + (" | Gaussian fits ok | median sigma(mu) [deg]" if hist else ""))
        for i, key in enumerate(pairs):
            extra = ""
            if hist:
                sm = np.degrees(np.sqrt(var_mu[hist_ok[:, i], i])) if np.any(hist_ok[:, i]) else np.array([np.nan])
                extra = f" | {int(hist_ok[:, i].sum())}/{mt} | {np.median(sm):6.2f}"
            print(f"    {self._label(key)} | {int(npix[i])} | {rho[i]:.3f} | {weights[i]:.1f} | {'yes' if active[i] else 'NO '} | {rms[i]:6.1f}{extra}")
        if np.any(active):
            wa = weights[active]
            print(f"    weighted rms residual of the used pairs: {np.degrees(np.sqrt(np.sum(wa * (residual[:, active] ** 2).mean(axis=0)) / np.sum(wa))):.2f} deg;"
                  f" {int(np.sum(active))} of {len(pairs)} pairs used, {int(np.sum(active))} equations for {J.shape[1]} unknowns")
        if undetermined:
            print(f"    WARNING: no coherent pair constrains the phase parameter(s) {undetermined}: the order(s) are probably absent (modulation ~ 0); their phases are set to 0")
        ncols = min(5, len(pairs)); nrows = int(np.ceil(len(pairs) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.6 * nrows), squeeze=False)
        for ax in axes.ravel():
            ax.axis('off')
        for i, (ax, key) in enumerate(zip(axes.ravel(), pairs)):
            ax.axis('on')
            if hist0 is not None and hist0[i] is not None:
                counts, centres, floor, fit = hist0[i]
                ax.bar(np.degrees(centres), counts, width=np.degrees(centres[1] - centres[0]), color='tab:blue' if active[i] else 'lightgray')
                ax.axhline(floor, color='g', lw=0.8)
                if fit is not None:
                    popt, c0, idx = fit
                    xx = np.linspace(-np.pi, np.pi, 721)
                    ax.plot(np.degrees(self._wrap(c0 + xx)), floor + popt[0] * np.exp(-0.5 * ((xx - popt[1]) / popt[2]) ** 2), 'm.', ms=1)
                    ax.plot(np.degrees(centres[idx]), counts[idx], 'k.', ms=2)
            else:
                ax.hist(np.degrees(angles0[i]), bins=60, range=(-180, 180), color='tab:blue' if active[i] else 'lightgray')
            ax.axvline(np.degrees(theta[0, i]), color='k', lw=1)
            ax.axvline(np.degrees(self._wrap(J[i] @ x_all[0])), color='r', lw=1, ls='--')
            ax.set_title(f"{self._label(key)}\ncoh {rho[i]:.2f}, w {weights[i]:.0f}{'' if active[i] else '  (not used)'}", fontsize=6)
            ax.tick_params(labelsize=6); ax.set_xlim(-180, 180)
        fig.suptitle(f"r = {r}, frame 0: histogram of the pixel-wise angle of conj(E_a) E_b in the validity region; black line: estimated angle, red dashed: fitted; green: noise floor, black dots: bins used in the Gaussian fit, magenta: fitted Gaussian", fontsize=8)
        fig.tight_layout()
        plt.show()

    def _estimate_amplitudes(self, stack_r, window, regions, used, orders, k, zero) -> dict:
        """a_m / a_0 ~ |sum conj(E_0) E_m| / sum |E_0|^2 / <H(q+k_m)/H(q)> over the central region of the pair (0, m); mirrored orders share the value.
        Orders without a usable (0, m) region get the median of the others."""
        mt = stack_r.shape[0]
        freqs = self.optical_system.otf_frequencies
        otf_abs = np.abs(np.asarray(self.optical_system.otf)); otf_abs = otf_abs / otf_abs.max()
        sums = {}
        for n in range(mt):
            frame = stack_r[n] * window
            E = {m: self._demodulate(frame, k[m]).ravel() for m in used}
            for key, idx in regions.items():
                a, b, m, mp = key
                if (m, mp) != (a, b) or zero not in (a, b):
                    continue
                other = b if a == zero else a
                e0, em = E[zero][idx], E[other][idx]
                h0 = otf_abs.ravel()[idx]
                hm = self._shifted_otf(otf_abs, k[other], freqs).ravel()[idx]
                # slope = (a_m / a_0) * [sum h_0 h_m |S|^2 / sum h_0^2 |S|^2]; the bracket is approximated with |E_0|^2 ~ h_0^2 |S|^2 as weights
                otf_factor = np.sum(np.abs(e0) ** 2 * hm / np.maximum(h0, 1e-12)) / np.sum(np.abs(e0) ** 2)
                val = np.abs(np.sum(np.conj(e0) * em)) / np.sum(np.abs(e0) ** 2) / max(otf_factor, 1e-12)
                sums.setdefault(other, []).append(val)
        amp = {zero: 1.0}
        for m, v in sums.items():
            amp[m] = float(np.mean(v)); amp[tuple(-x for x in m)] = amp[m]
        known = [v for m, v in amp.items() if m != zero]
        fallback = float(np.median(known)) if known else 1.0
        return {m: amp.get(m, fallback) for m in orders}

    # ---------------------------------------------------------------------- main
    def estimate_phase_matrix(self,
                              stack: np.ndarray | None,
                              refined_wavevectors: dict | None) -> dict:
        mt = self.illumination.Mt
        phase_matrix = {}
        window = self._apodization(stack.shape[2:])
        for r in range(self.illumination.Mr):
            regions, used, orders, k, zero = self.pair_regions(r, refined_wavevectors)
            amplitudes = None
            if self.order_amplitudes is not None:
                amplitudes = {m: float(self.order_amplitudes.get((r, m), self.order_amplitudes.get(m, 1.0))) for m in orders}
            elif self.auto_amplitudes:
                amplitudes = self._estimate_amplitudes(stack[r], window, regions, used, orders, k, zero)
            if amplitudes is not None:
                if self.debug_info_level:
                    print(f"r = {r}: order amplitudes relative to order 0 used for the validity regions: " + ", ".join(f"{m}: {amplitudes[m]:.3f}" for m in orders if m != zero))
                regions, used, orders, k, zero = self.pair_regions(r, refined_wavevectors, amplitudes=amplitudes)
            self._amplitudes_used = amplitudes
            A, P = self._parametrisation(r, orders, zero)
            pairs = list(regions.keys())
            if len(pairs) < P:
                raise ValueError(f"r = {r}: only {len(pairs)} valid order pairs for {P} unknown phases")
            J = np.array([A[mp] - A[m] for (a, b, m, mp) in pairs])
            keep = np.any(J != 0, axis=1)                     # equations without any unknown phase carry no information
            pairs = [p for p, kp in zip(pairs, keep) if kp]; J = J[keep]
            npix = np.array([len(regions[p]) for p in pairs], dtype=float)
            sign = int(self.phase_sign)
            first = sorted(m for (r_, m) in self._m if r_ == r and m != zero)

            # ---- pass 1: angle and coherence of every pair in every frame
            theta = np.zeros((mt, len(pairs)))
            rho2 = np.zeros((mt, len(pairs)))
            angles0 = [None] * len(pairs)
            hist0 = [None] * len(pairs)
            var_mu = np.full((mt, len(pairs)), np.inf)
            hist_ok = np.zeros((mt, len(pairs)), dtype=bool)
            for n in range(mt):
                frame = stack[r, n] * window
                E = {m: self._demodulate(frame, k[m]).ravel() for m in used}
                for i, key in enumerate(pairs):
                    ea, eb = E[key[0]][regions[key]], E[key[1]][regions[key]]
                    if self.pair_statistic == 'histogram':
                        theta[n, i], var_mu[n, i], hist_ok[n, i], h = self._histogram_angle(ea, eb)
                        if n == 0:
                            hist0[i] = h
                    else:
                        theta[n, i] = self._pair_angle(ea, eb)
                    s_ab = np.sum(np.conj(ea) * eb)
                    power = np.sum(np.abs(ea) ** 2) * np.sum(np.abs(eb) ** 2)
                    rho2[n, i] = max(np.abs(s_ab) ** 2 / power - 1.0 / npix[i], 0.0) / (1.0 - 1.0 / npix[i])
                    if n == 0 and self.debug_info_level >= 2:
                        angles0[i] = np.angle(np.conj(ea) * eb)
            rho = np.sqrt(np.mean(rho2, axis=0))

            # ---- weights: inverse variance of the angle  var(theta) ~ (1 - rho^2) / (2 N rho^2)  (complex Gaussian noise)
            if self.weighting == 'coherence':
                weights = npix * rho ** 2 / (1.0 - rho ** 2 + 0.01)
                active = rho >= self.min_coherence
            else:                                           # 'pixels': weight = number of pixels of the region (every pair used)
                weights = npix.copy()
                active = np.ones(len(pairs), dtype=bool)
            if np.sum(active) == 0:
                raise ValueError(f"r = {r}: no pair with coherence >= {self.min_coherence}; lower min_coherence or check otf_threshold / wavevectors")
            # per-frame weights: histogram statistic -> 1 / var(mu) of the Gaussian fit (a failed fit keeps the regression angle with 1e-3 of the coherence weight)
            W = np.tile(weights, (mt, 1))
            if self.pair_statistic == 'histogram':
                W = np.where(hist_ok, 1.0 / np.where(np.isfinite(var_mu), var_mu, 1.0), 1e-3 * W)
                W = W * (npix > 0)
                weights = W.mean(axis=0)
            Ja = J[active]
            rank = np.linalg.matrix_rank(Ja)
            undetermined = [] if rank == P else [h for h in range(P) if not np.any(Ja[:, h] != 0)]

            # ---- initial guess: P independent active pairs (highest weight first), solved exactly; Gauss-Newton on all active pairs follows
            # rows with coefficients beyond +-1 (e.g. 2 beta) solve only modulo 2 pi / coefficient: prefer rows with entries in {-1, 0, 1} for the start
            order_by_weight = sorted([i for i in range(len(pairs)) if active[i]], key=lambda i: (np.max(np.abs(J[i])) > 1, -np.mean(hist_ok[:, i]) if self.pair_statistic == 'histogram' else 0, -weights[i]))
            sel = []
            for i in order_by_weight:
                if np.linalg.matrix_rank(J[sel + [i]]) > len(sel):
                    sel.append(i)
                if len(sel) == P:
                    break
            x_all = np.zeros((mt, P))
            for n in range(mt):
                if len(sel) == P:
                    x0 = np.linalg.solve(J[sel], theta[n, sel])
                else:
                    x0 = np.linalg.lstsq(Ja, theta[n, active], rcond=None)[0]
                x_all[n], _ = self._fit(theta[n, active], Ja, W[n, active], x0)
                for m in orders:
                    phase_matrix[(r, n, m)] = np.exp(1j * sign * float(A[m] @ x_all[n])) if m != zero else 1.0 + 0.0j

            # ---- debug
            if self.debug_info_level:
                print(f"r = {r}: {len(pairs)} order pairs ({int(np.sum(active))} used), {P} unknown phase parameter(s) -> {int(np.sum(active)) - P} degree(s) of freedom"
                      + (" (zero: the fit residual is exactly 0 by construction and says nothing about accuracy)" if int(np.sum(active)) - P <= 0 else ""))
            if self.debug_info_level >= 2:
                self._debug_pairs(r, pairs, npix, rho, weights, active, theta, J, x_all, angles0, undetermined, hist0, hist_ok, var_mu)
            if self.debug_info_level >= 3:
                self._debug_regions(r, refined_wavevectors)
                for n in range(mt):
                    print(f"    r = {r}, n = {n}: pair | measured angle | fitted | residual  [degrees]")
                    for i, key in enumerate(pairs):
                        print(f"        {self._label(key)} | {np.degrees(theta[n, i]):8.2f} | {np.degrees(self._wrap(J[i] @ x_all[n])):8.2f} | {np.degrees(self._wrap(theta[n, i] - J[i] @ x_all[n])):7.2f}")
        return phase_matrix



class PhasesZeroOrderSubtractionEstimator(PhasesWeakObjectRegressionEstimator):
    """
    Phases of the orders from the frame spectra E_j(q), j = 0 .. Mt-1, at the pixels around the centre k_m of the copy of every measured order m.
    There the order dominates (the object spectrum is largest at the centre of its copy) and
        E_j(q) = G_0(q) + g(q) p_j + noise,       p_j = |p_j| exp(i phi_j),     Delta_j = phi_j - phi_0,
    with the same zero order G_0(q) in every frame and the same g(q) = a_m H(q) S(q - k_m); the modulus |p_j| may differ between the frames
    (a unit modulus, as in a plain subtraction D_j = E_0 - E_j ~ 1 - exp(i Delta_j), biased the phases by up to 20 degrees on real lattice data with 10 % differences).

    0. frames are scaled so that their zero orders (the spectrum close to q = 0) are equal.
    One order m:
      1. pixels: H(q) / max H > otf_threshold, closer to k_m than to the centre of any other non-zero order, within peak_radius pixels of k_m,
         amplitude signal/noise >= SSNRc (signal: power of E_0 - E_j over the frames, noise nu: spectrum beyond the OTF support).
         The n_strongest pixels with the largest signal power are used (all of them if there are fewer).
      2. mode = 'regression': energy matrix C = sum_q w E E^H - N nu I = a 1 1^T + b p p^H (zero order and order are uncorrelated over the pixels). The weight a of the
                  zero order is chosen so that C - a 1 1^T has rank one, p is its dominant eigenvector, Delta_j = arg(p_j / p_0). Pixels weigh with their energy, then
                  (reweight_iterations passes) with 1 / (energy outside span{1, p} + noise): pixels contaminated by other orders count less.
                  Uncertainty: rms deviation of Delta_j over `bootstrap` resamplings of the pixels.
         mode = 'histogram': histogram (bins of angle_bin_deg, weight |E_0 E_j|) of the angle of E_j conj(E_0) pixel by pixel, the highest bin is refined by a Gaussian
                  fitted to the bins within 3 sigma of it (the zero order biases this angle: it is not removed).
    All measured orders give the base phases x_n (first_order_phases = True: phi_{n,m} = m . beta_n, else one free phase per order). The orders are then separated with
    these phases; the separated orders give the offset of the pattern with respect to the object  Z_m = sum_q conj(G_0) G_m ~ exp(-i A[m] . delta) * positive.

    Parameters:  mode ('regression' | 'histogram'),  n_strongest (100),  SSNRc (1.0),  otf_threshold (None: 1e-3 for 2D SIM, 1e-5 for 3D SIM, applied to the zero order H(q)),
                 peak_radius (4.0 pixels; None: whole region of the order), angle_bin_deg (1.0), reweight_iterations (5), bootstrap (20), normalise_frames (True),
                 dynamic_amplitudes (False: unit modulus in the phase matrix; True: the estimated moduli |p_j| / |p_0| of the measured orders, other orders 1).
    Needs about 100 pixels beyond the OTF support to measure the noise nu; without them the signal/noise gate and the noise subtraction are skipped.
    """
    _resolves_sublattice = True
    otf_threshold = None          # H(q) / max H of the used pixels: None -> 1e-3 (2D SIM), 1e-5 (3D SIM)
    mode = 'regression'           # 'regression' | 'histogram'
    n_strongest = 100             # number of pixels (per order) that enter the estimate; fewer if the region has fewer
    SSNRc = 1.0                   # pixels with amplitude signal / noise below this are not used
    angle_bin_deg = 1.0           # histogram bin of the angle [deg] (estimate and plots)
    bootstrap = 20                # resamplings of the pixels for the uncertainty of Delta_j (debug output)
    peak_radius = 4.0             # pixels around the centre k_m of an order that are used [pixels of the spectrum]; None / 0: the whole region of the order
    reweight_iterations = 5       # passes that down-weight pixels whose D is not along d (leakage of the neighbouring orders); 0: weights = energy only
    normalise_frames = True       # equalise the zero orders of the frames
    dynamic_amplitudes = False    # True: the modulus ratio |p_j| / |p_0| of every measured order enters the returned phase matrix (|c_{n,m}|, frame 0: 1) and the separation of the orders

    def estimate_phase_matrix(self, stack, refined_wavevectors):
        mt = self.illumination.Mt
        if mt < 3:
            raise ValueError("zero order subtraction needs at least 3 frames")
        if self.mode not in ('regression', 'histogram'):
            raise ValueError(f"mode must be 'regression' or 'histogram', got {self.mode!r}")
        n1 = mt - 1
        thr = float(self.otf_threshold) if self.otf_threshold is not None else (1e-5 if self.illumination.dimensionality == 3 else 1e-3)
        sign = int(self.phase_sign)
        label = lambda m: '(' + ','.join(str(v) for v in m) + ')'
        deg = np.degrees
        angle_bin = np.radians(self.angle_bin_deg)
        angle_bins = int(round(360.0 / self.angle_bin_deg))                    # bins of the angle histogram
        window = self._apodization(stack.shape[2:])
        freqs = self.optical_system.otf_frequencies
        Q = np.stack(np.meshgrid(*[2 * np.pi * np.asarray(f, dtype=float) for f in freqs], indexing='ij'), axis=-1)
        q2 = np.sum(Q ** 2, axis=-1)
        otf_abs = np.abs(self.optical_system.otf); otf_abs = otf_abs / otf_abs.max()

        def hist_peak(v, w, lo, hi, step, circular):
            """highest bin of the histogram (bin width step), then a Gaussian fitted to the bins within 3 sigma of it: position with sub-bin precision"""
            wrap = (lambda x: np.angle(np.exp(1j * x))) if circular else (lambda x: x)
            h, e = np.histogram(v, bins=int(round((hi - lo) / step)), range=(lo, hi), weights=w)
            c = 0.5 * (e[1:] + e[:-1]); mu0 = c[np.argmax(h)]
            near = np.abs(wrap(v - mu0)) <= 10 * step
            mu_w = mu0 + np.sum(w[near] * wrap(v[near] - mu0)) / np.sum(w[near])                       # weighted mean near the peak (fallback)
            sigma = max(np.sqrt(np.sum(w[near] * wrap(v[near] - mu_w) ** 2) / np.sum(w[near])), step)
            inside = np.abs(wrap(c - mu_w)) <= 3 * sigma
            try:
                p = scipy.optimize.curve_fit(lambda x, a, dm, s: a * np.exp(-0.5 * ((x - dm) / s) ** 2), wrap(c[inside] - mu_w), h[inside], p0=(h.max(), 0.0, sigma))[0]
                return mu_w + p[1] if (abs(p[1]) <= 3 * sigma and 0 < abs(p[2]) <= 10 * sigma) else mu_w
            except (RuntimeError, ValueError):
                return mu_w

        def dominant_order(E, w):
            """E (mt, N) = G_0 * 1 + g * p^T + noise. The energy matrix  C = sum_q w E E^H - noise  =  a 1 1^T + b p p^H  (zero order and order are uncorrelated over the pixels):
            a is chosen so that C - a 1 1^T has rank one, p is its dominant eigenvector. Returns p (up to a complex factor) and the energy of the zero order relative to the energy of the order, a |1|^2 / lambda_max."""
            C = (E * w) @ E.conj().T - np.sum(w) * nu * np.eye(mt)
            C = C / np.real(np.trace(C)); one = np.ones(mt)
            rest = lambda a: (lambda ev: np.sum(ev ** 2) - ev[-1] ** 2)(np.linalg.eigvalsh(C - a * np.outer(one, one)))        # energy outside the rank one part
            top = max(float(np.real(one @ C @ one)) / mt ** 2, 1e-12)
            a = scipy.optimize.minimize_scalar(rest, bounds=(0.0, top), method='bounded', options=dict(xatol=1e-10)).x
            ev, vec = np.linalg.eigh(C - a * np.outer(one, one))
            return vec[:, -1], a * mt / max(ev[-1], 1e-300)

        phase_matrix = {}
        for r in range(self.illumination.Mr):
            orders, k, zero = self._order_vectors(r, refined_wavevectors)
            A, P = self._parametrisation(r, orders, zero)
            all_half = [m for m in orders if m != zero and m > tuple(-v for v in m)]
            half = [m for m in self._used_orders(r, orders, zero) if m != zero and m > tuple(-v for v in m)]      # measured orders (first_order_phases: the first orders only)
            frames = [stack[r, n] * window for n in range(mt)]
            spectra = [wrapped_fftn(f).ravel() for f in frames]
            # ---- 0. equal zero orders: scale every frame to frame 0 (spectrum at |q| < a quarter of the shortest pattern vector)
            kept = [m for m in all_half if (r, m) not in self._ignored]                           # orders that are not ignored (all half orders, or the first orders only)
            low = q2.ravel() < 0.25 ** 2 * min(float(np.sum(k[m] ** 2)) for m in kept)
            scale = np.array([np.sum(np.real(np.conj(s[low]) * spectra[0][low])) / np.sum(np.abs(s[low]) ** 2) for s in spectra]) if self.normalise_frames else np.ones(mt)
            spectra = [scale[n] * spectra[n] for n in range(mt)]; frames = [scale[n] * frames[n] for n in range(mt)]
            spec_all = np.array(spectra)                                                           # (mt, npix)
            D = spec_all[0][None, :] - spec_all[1:]                                                # (n1, npix); D[j-1] = D_j
            pw = np.sum(np.abs(D) ** 2, axis=0) - np.abs(np.sum(D, axis=0)) ** 2 / (n1 + 1)      # D^H W D, W = (I + 1 1^T)^-1: n1 nu for pure noise
            free = otf_abs.ravel() < 0.1 * thr                                                     # beyond the OTF support: only noise
            nu = float(np.mean([np.mean(np.abs(s[free]) ** 2) for s in spectra])) if free.sum() >= 100 else 0.0      # noise power per pixel of one frame
            snr = np.sqrt(np.maximum(pw / (n1 * nu) - 1.0, 0.0)) if nu > 0 else np.full(pw.shape, np.inf)            # amplitude signal / noise per pixel
            if self.debug_info_level:
                print(f"r = {r}: frame scale factors (zero orders equalised): " + ", ".join(f"{v:.4f}" for v in scale))
                if nu == 0:
                    print(f"r = {r}: fewer than 100 pixels beyond the OTF support, the noise is unknown: no SSNRc gate, no noise subtraction")
            akey = lambda m_: tuple(np.round(A[m_], 9))
            ones = np.ones(mt)
            Dhat, wts, Rho = {}, {}, {}
            for m in half:
                # ---- 1. the strongest pixels around the centre of the order
                comps = [k[mp] for mp in orders if mp not in (zero, m) and (r, mp) not in self._ignored]
                region = ((otf_abs > thr) & self.region_mask(Q, q2, k[m], comps, 1.0)).ravel()
                if self.peak_radius:                                              # only the pixels around the exact centre k_m: the object spectrum is largest there, so one order dominates
                    region &= (np.sum((Q - k[m]) ** 2, axis=-1) <= (self.peak_radius * 2 * np.pi * abs(freqs[0][1] - freqs[0][0])) ** 2).ravel()
                cand = np.flatnonzero(region & (snr >= self.SSNRc))
                if len(cand) == 0:
                    raise RuntimeError(f"zero order subtraction, rotation r = {r}, order {label(m)}: no pixel with otf > {thr:g} and signal/noise >= SSNRc = {self.SSNRc:g} "
                                       f"({int(region.sum())} pixels in the region). Lower SSNRc or otf_threshold, or raise peak_radius.")
                sel = cand[np.argsort(pw[cand])[::-1][:self.n_strongest]]
                N = len(sel)
                E = spec_all[:, sel]                                                               # (mt, N): the frame spectra at the pixels
                # ---- 2. regression: E[:, q] = G_0(q) * 1 + g(q) * p + noise,  p_j = |p_j| exp(i phi_j): the order in frame j, its modulus may differ between the frames
                wq = np.ones(N)                                                                    # pixel weights, first the energy only
                for _ in range(1 + self.reweight_iterations):
                    p, zeta = dominant_order(E, wq)
                    B = np.stack([ones, p], axis=1)
                    off = np.sum(np.abs(E - B @ np.linalg.lstsq(B, E, rcond=None)[0]) ** 2, axis=0)      # energy of the pixel outside span{1, p}: leakage of the other orders
                    wq = 1.0 / (off + (mt - 2) * nu + 1e-30 * np.sum(np.abs(E) ** 2, axis=0))
                d_reg = np.angle(p[1:] / p[0]); modulus = np.abs(p[1:] / p[0])                    # phase steps and modulus ratios |p_j| / |p_0| of the order
                boot = []
                for ib in np.random.default_rng(0).integers(0, N, (self.bootstrap, N)):            # uncertainty: the regression on resampled pixels
                    pb = dominant_order(E[:, ib], wq[ib])[0]
                    boot.append(np.angle(pb[1:] / pb[0] / (p[1:] / p[0])))
                d_err = deg(np.sqrt(np.mean(np.array(boot) ** 2, axis=0)))
                # ---- histogram: angle of E_j / E_0 pixel by pixel, weight |E_0 E_j|, bins of angle_bin_deg, Gaussian peak
                pix_angle = np.angle(E[1:] * np.conj(E[0])); pix_w = np.abs(E[1:]) * np.abs(E[0])
                d_his = np.array([hist_peak(pix_angle[j], pix_w[j], -np.pi, np.pi, angle_bin, True) for j in range(n1)])
                delta = d_reg if self.mode == 'regression' else d_his
                Dhat[m] = delta; wts[m] = float(np.sum(pw[sel])); Rho[m] = modulus
                if self.debug_info_level:
                    Rw = np.sum(pix_w * np.exp(1j * pix_angle), axis=1) / np.sum(pix_w, axis=1)
                    pix_std = deg(np.sqrt(-2 * np.log(np.maximum(np.abs(Rw), 1e-12))))              # weighted circular std of the pixel angles
                    steps = np.angle(np.exp(1j * np.diff(np.r_[0.0, delta])))                       # phase step between consecutive frames j-1 -> j
                    mean_step = np.angle(np.mean(np.exp(1j * steps))); dev = np.angle(np.exp(1j * (steps - mean_step))); worst = int(np.argmax(np.abs(dev)))
                    row = lambda name, vals, fmt='7.2f': print(f"      {name:<36s}" + " ".join(f"{v:{fmt}}" for v in vals))
                    print(f"r = {r}, order {label(m)}: {N} pixels (of {len(cand)}; otf > {thr:g}, snr >= {self.SSNRc:g}), noise nu = {nu:.3g}, "
                          f"zero order / order energy {zeta:.3g}, used: {self.mode}")
                    row("frame j", np.arange(1, mt), '7d')
                    row("Delta_j regression [deg]", deg(d_reg)); row("   +- bootstrap [deg]", d_err)
                    row("Delta_j histogram peak [deg]", deg(d_his)); row("   weighted pixel std [deg]", pix_std)
                    row("|p_j| / |p_0| " + ("(applied)" if self.dynamic_amplitudes else "(not applied)"), modulus)
                    row("step j-1 -> j, used mode [deg]", deg(steps))
                    print(f"      steps: mean {deg(mean_step):.2f}, std {deg(np.std(dev)):.2f}, biggest deviation {deg(dev[worst]):+.2f} (step {worst} -> {worst + 1}), "
                          f"min {deg(steps.min()):.2f}, max {deg(steps.max()):.2f} [deg]")
                    if self.debug_info_level >= 2:
                        import matplotlib.pyplot as plt
                        shape = stack.shape[2:]
                        sub = cand[::max(1, len(cand) // 3000)]
                        if len(shape) == 2:                                                           # crop around the strongest pixel
                            iy, ix = np.unravel_index(sel[0], shape)
                            pix = np.arange(int(np.prod(shape))).reshape(shape)[max(iy - 7, 0):iy + 8, max(ix - 7, 0):ix + 8]
                            Ec = spec_all[:, pix.ravel()]
                            dev_map = np.angle(np.exp(1j * (np.angle(Ec[1:] * np.conj(Ec[0])) - d_reg[:, None])))      # angle of the pixel minus the regression
                            alpha = 0.3 + 0.7 * (np.abs(Ec[0]) / np.abs(Ec[0]).max()) ** 0.5
                        with plt.rc_context({'font.size': 7, 'axes.titlesize': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6, 'ytick.labelsize': 6, 'legend.fontsize': 6}):
                            fig, ax = plt.subplots(3, n1, figsize=(1.9 * n1 + 0.8, 6.5), layout='constrained', squeeze=False)
                            for j in range(n1):
                                span = max(10.0, 4 * pix_std[j])
                                ax[0, j].hist(deg(pix_angle[j]), bins=angle_bins, range=(-180, 180), weights=pix_w[j], color='0.5')
                                ax[0, j].axvline(deg(d_reg[j]), color='r', label='regression'); ax[0, j].axvline(deg(d_his[j]), color='g', ls=':', label='histogram peak')
                                ax[0, j].set_xlim(deg(d_reg[j]) - span, deg(d_reg[j]) + span); ax[0, j].set_title(f'frame {j + 1}'); ax[0, j].set_xlabel(f'arg(E_{j + 1} / E_0) [deg], bin {self.angle_bin_deg:g}')
                                ax[1, j].loglog(np.abs(spec_all[0, sub]), np.abs(spec_all[j + 1, sub]), '.', ms=2, color='0.75')
                                ax[1, j].loglog(np.abs(E[0]), np.abs(E[j + 1]), '.', ms=4, color='C0')
                                xs = np.array([np.abs(E[0]).min(), np.abs(E[0]).max()])
                                ax[1, j].loglog(xs, xs, color='0.4', ls=':'); ax[1, j].loglog(xs, modulus[j] * xs, 'r')
                                ax[1, j].set_xlabel('|E_0|'); ax[1, j].set_ylabel(f'|E_{j + 1}|')
                                if len(shape) == 2:
                                    im = ax[2, j].imshow(deg(dev_map[j]).reshape(pix.shape), cmap='twilight_shifted', vmin=-10, vmax=10, alpha=alpha.reshape(pix.shape), interpolation='nearest')
                                    ax[2, j].set_title('pixel - regression [deg]')
                            if len(shape) == 2:
                                fig.colorbar(im, ax=ax[2, :], shrink=0.6)
                            ax[0, 0].legend()
                            fig.suptitle(f"r = {r}, order {label(m)}, used: {self.mode}. Row 2: red line = estimated modulus ratio |p_j|/|p_0|, dotted = 1. Row 3: crop around the strongest pixel, opacity ~ |E_0|")
                            plt.show()
            A_all = np.array([A[m] for m in all_half]); A_obs = np.array([A[m] for m in half])
            if np.linalg.matrix_rank(A_obs) < np.linalg.matrix_rank(A_all):
                raise RuntimeError(f"zero order subtraction, rotation r = {r}: the measured orders do not determine all phases (use first_order_phases=False and fewer ignore_orders to measure more orders)")
            # ---- base phases x_n of the frames: exp(i Delta_{n,m}) = exp(i A[m] . x_n), weighted by the signal of the order
            w_obs = np.array([wts[m] for m in half]); w_obs = w_obs / w_obs.max()
            Dmat = np.stack([Dhat[m] for m in half], axis=1)                    # (n1, n_obs)
            X = np.zeros((mt, P))
            used_par = np.any(np.abs(A_obs) > 0, axis=0); npar = int(used_par.sum())
            g48 = np.linspace(-np.pi, np.pi, 48, endpoint=False)
            cand_u = np.array(np.meshgrid(*([g48] * npar), indexing='ij')).reshape(npar, -1).T if npar <= 3 else np.random.default_rng(0).uniform(-np.pi, np.pi, (20000, npar))
            cand_x = np.zeros((len(cand_u), P)); cand_x[:, used_par] = cand_u
            pred = np.exp(1j * (cand_x @ A_obs.T)); sw = np.sqrt(w_obs)
            for n in range(1, mt):
                obs_n = np.exp(1j * Dmat[n - 1])
                cost = np.sum(w_obs[None, :] * np.abs(pred - obs_n[None, :]) ** 2, axis=1)
                ties = np.flatnonzero(cost <= cost.min() + 1e-9)             # candidates with identical predictions (they differ by a lattice vector, e.g. pi if only second harmonics are measured)
                guess = X[n - 1]                                                     # continuity of the base phases along the frames decides (steps smaller than pi / lattice index)
                x0 = cand_x[ties[np.argmin(np.sum(np.angle(np.exp(1j * (cand_x[ties] - guess))) ** 2, axis=1))]]
                f = lambda x: np.concatenate([(sw * (np.exp(1j * (A_obs @ x)) - obs_n)).real, (sw * (np.exp(1j * (A_obs @ x)) - obs_n)).imag])
                X[n] = scipy.optimize.least_squares(f, x0).x
            # ---- separate the zero order and the orders `used` from the frames (their phases are known: A[m] . x_n), correlation Z_m of every order with the zero order
            def separate(used):
                keys = list(dict.fromkeys(akey(m_) for m_ in used))                   # columns of the mixing matrix  E_n = sum_c M[n, c] G_c: zero order, +orders, -orders
                Aall = np.array([np.zeros(P)] + [np.array(kk) for kk in keys] + [-np.array(kk) for kk in keys])
                rho_k = np.ones((mt, len(keys)))                                  # modulus ratio |p_j| / |p_0| of the measured orders, one column per mixing column (average if shared)
                if self.dynamic_amplitudes:
                    for c, kk in enumerate(keys):
                        own = [Rho[m_] for m_ in half if akey(m_) == kk]
                        if own:
                            rho_k[:, c] = np.r_[1.0, np.mean(own, axis=0)]
                M = np.concatenate([np.ones((mt, 1)), rho_k, rho_k], axis=1) * np.exp(1j * (X @ Aall.T))
                U = np.linalg.pinv(M, rcond=0.02)
                G0 = (U @ spec_all)[0]
                Zs = {}
                for m in used:
                    Bm = sum(U[1 + keys.index(akey(m)), n] * self._demodulate(frames[n], k[m]).ravel() for n in range(mt))
                    shifted_otf = self._shifted_otf(otf_abs, k[m], freqs).ravel()
                    msk = (otf_abs.ravel() > thr) & (shifted_otf > thr)
                    rivals = [k[mp] - k[m] for mp in used if mp != m and akey(mp) == akey(m)]
                    if rivals:                  # copies sharing a mixing column (3D data with separate axial copies): stay where the centre dominates
                        msk = msk & self.region_mask(Q, q2, np.zeros(Q.shape[-1]), rivals, 0.5).ravel()
                    Zs[m] = np.sum(np.conj(G0[msk]) * Bm[msk])
                return Zs, rho_k, keys
            Zs, rho_k, keys = separate(kept)
            self.order_correlations = dict(Zs)
            # ---- offset of the pattern with respect to the object, from the orders that are not ignored
            A_z = np.array([A[m] for m in kept]); Zv = np.array([Zs[m] for m in kept])
            if npar_z := int(np.sum(np.any(np.abs(A_z) > 0, axis=0))):
                used_z = np.any(np.abs(A_z) > 0, axis=0)
                if npar_z <= 3:
                    cu = np.array(np.meshgrid(*([g48] * npar_z), indexing='ij')).reshape(npar_z, -1).T
                else:       # independent phases: every parameter belongs to one order, delta_h = -arg Z
                    cu = np.zeros((1, npar_z))
                    for h, col in enumerate(np.flatnonzero(used_z)):
                        rows = np.flatnonzero(np.abs(A_z[:, col]) > 0)
                        cu[0, h] = -np.angle(Zv[rows[0]]) * np.sign(A_z[rows[0], col])
                cz = np.zeros((len(cu), P)); cz[:, used_z] = cu
                sc = -np.sum(np.real(Zv[None, :] * np.exp(1j * (cz @ A_z.T))), axis=1)
                start = np.argmin(sc)
                if len(kept) < len(all_half):         # the kept orders fix the offset up to a lattice vector (equal scores): the ignored orders only choose among these candidates
                    ign = [m for m in all_half if m not in kept]
                    Zi = separate(all_half)[0]
                    ties = np.flatnonzero(sc <= sc.min() + 1e-9 * abs(sc.min()))
                    start = ties[np.argmin(-np.sum(np.real(np.array([Zi[m] for m in ign])[None, :] * np.exp(1j * (cz[ties] @ np.array([A[m] for m in ign]).T))), axis=1))]
                offset = scipy.optimize.minimize(lambda dl: -np.sum(np.real(Zv * np.exp(1j * (A_z @ dl)))), cz[start], method='Nelder-Mead',
                                                 options=dict(xatol=1e-9, fatol=1e-14)).x
            else:
                offset = np.zeros(P)
            Xf = X - offset[None, :]
            if self.debug_info_level:
                labels = [f"beta_{i + 1}" for i in range(int(np.sum(used_par)))] if self._linear else [label(m) for m in sorted(m for (r_, m) in self._m if r_ == r and m != zero)]
                if len(half) > npar:                                                          # more measured orders than phase parameters: how well do they agree?
                    resid = np.angle(np.exp(1j * (Dmat - X[1:] @ A_obs.T)))
                    print(f"r = {r}: measured Delta_j minus base phase model, rms per order {', '.join(label(m_) for m_ in half)} [deg]: " + ", ".join(f"{v:.2f}" for v in deg(np.sqrt(np.mean(resid ** 2, axis=0)))))
                print(f"r = {r}: offset delta of the pattern w.r.t. the object [deg] ({', '.join(labels)}): " + ", ".join(f"{v:.1f}" for v in deg(offset)))
            for n in range(mt):
                for m in orders:
                    ak = akey(m if m in all_half else tuple(-v for v in m))
                    rho = rho_k[n, keys.index(ak)] if m != zero and ak in keys else 1.0       # 1 unless dynamic_amplitudes (and for ignored orders)
                    phase_matrix[(r, n, m)] = rho * np.exp(1j * sign * float(A[m] @ Xf[n])) if m != zero else 1.0 + 0.0j
        return phase_matrix


__all__ = [
    'PhasesEstimator',
    'PhasesAutocorrelationEstimator',
    'PhasesCrossCorrelationEstimator',
    'PhasesPeakValueEstimator',
    'PhasesSidePeakSuppressionEstimator',
    'PhasesWeakObjectRegressionEstimator',
    'PhasesZeroOrderSubtractionEstimator',
]