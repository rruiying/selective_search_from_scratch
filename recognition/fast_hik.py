"""Fast intersection-kernel classification (optional inference backend).

Source
------
S. Maji, A. C. Berg, J. Malik, "Classification using Intersection Kernel Support
Vector Machines is Efficient", CVPR 2008 -- reference [19] of ICCV 2011 and [22]
of IJCV 2013, both of which say they use exactly this at test time: "We use the
fast, approximate classification strategy of [19]."

The decomposition, quoted
-------------------------
Their eqs. (8)-(10): because ``min`` acts per dimension, the sums in the kernel
expansion can be exchanged::

    h(x) = sum_l alpha_l y_l sum_i min(x(i), x_l(i)) + b
         = sum_i ( sum_l alpha_l y_l min(x(i), x_l(i)) ) + b
         = sum_i h_i(x(i)) + b

and each ``h_i`` "can be represented exactly using m + 1 piecewise linear
segments".  With the support vectors sorted along dimension ``i`` (their
eqs. (14)-(16))::

    h_i(s) = A_i(r) + s * B_i(r)          for  x_r(i) <= s < x_{r+1}(i)
    A_i(r) = sum_{l <= r} alpha_l y_l x_l(i)
    B_i(r) = sum_{l > r}  alpha_l y_l

"Thus, if we precompute h_i(x_r) then h_i(s) can be computed by first finding r,
the position of s = x(i) in the sorted list x(i) using binary search and linearly
interpolating between h_i(x_r) and h_i(x_{r+1})", giving ``O(n log m)`` instead of
``O(n m)``.

Their Section 3.2 then approximates each ``h_i`` "with simpler functions": both
piecewise constant and piecewise linear approximations "with uniform spacing
between segments", so a lookup (piecewise constant) or "two table lookups and
linear interpolation" (piecewise linear) evaluates a dimension in constant time,
independent of the number of support vectors.

Three modes
-----------
=================  ===========================  ==========================
mode               cost per vector              relation to exact scoring
=================  ===========================  ==========================
``"exact"``        ``O(D log S)``               **identical** (up to float)
``"linear"``       ``O(D)``                     approximate, Section 3.2
``"constant"``     ``O(D)``                     approximate, Section 3.2
=================  ===========================  ==========================

IMPLEMENTATION NOTE:
    :meth:`recognition.hik_svm.HIKSVMModel.decision_function` -- the ``O(D S)``
    kernel expansion -- remains the correctness reference for the whole
    repository, and every test here checks against it.  ``"exact"`` is a
    re-association of the same sum and must match it to floating-point noise;
    the two approximate modes must not be presented as equal to it, and the
    tests bound their error rather than asserting equality.

IMPLEMENTATION NOTE (weighted kernels):
    Phase 10 may weight each dimension (the spatial-pyramid cell weights of
    TPAMI 2010 eq. (20)).  A per-dimension weight passes straight through the
    decomposition -- ``w_i`` multiplies ``h_i`` -- so weighted models are
    supported by scaling each dimension's table.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from recognition.hik_svm import HIKSVMModel

__all__ = ["FAST_HIK_MODES", "AdditiveHIKClassifier"]

#: Evaluation modes; see the table in the module docstring.
FAST_HIK_MODES: tuple[str, ...] = ("exact", "linear", "constant")


@dataclass
class AdditiveHIKClassifier:
    """Additive representation of a trained HIK SVM: ``h(x) = sum_i h_i(x_i) + b``.

    Attributes
    ----------
    breakpoints : numpy.ndarray
        Shape ``(D, S)`` -- per dimension, the support-vector values sorted
        ascending (the ``x_r(i)`` of eq. (14)), or, for the approximate modes,
        ``(D, num_bins)`` uniformly spaced sample points.
    values : numpy.ndarray
        Shape like ``breakpoints`` -- ``h_i`` evaluated at those points.
    tail_values : numpy.ndarray
        Shape ``(D,)`` -- ``h_i`` above the largest breakpoint, where every
        ``min`` saturates and ``h_i`` is constant.
    intercept : float
        ``b``.
    mode : str
        One of :data:`FAST_HIK_MODES`.
    class_name : str
    """

    breakpoints: np.ndarray
    values: np.ndarray
    tail_values: np.ndarray
    intercept: float
    mode: str
    class_name: str = ""

    @property
    def feature_dimension(self) -> int:
        """``D``."""
        return int(self.breakpoints.shape[0])

    @property
    def num_breakpoints(self) -> int:
        """Sample points per dimension."""
        return int(self.breakpoints.shape[1])

    @classmethod
    def from_model(
        cls,
        model: HIKSVMModel,
        mode: str = "exact",
        *,
        num_bins: int = 100,
    ) -> "AdditiveHIKClassifier":
        """Build the additive tables of eqs. (14)-(16) from a trained model.

        Parameters
        ----------
        model : HIKSVMModel
            A Phase 10 model; its ``kernel_weights``, if any, are folded in.
        mode : str
            ``"exact"`` (their Section 3.1), or ``"linear"`` / ``"constant"``
            (Section 3.2, uniformly spaced approximations).
        num_bins : int
            Sample points per dimension for the approximate modes.  Maji et al.
            report good accuracy with around 100; the value is a parameter here
            rather than a hard-coded constant.

        Returns
        -------
        AdditiveHIKClassifier

        Complexity
        ----------
        ``O(D S log S)`` to sort each dimension's support-vector values, then
        ``O(D S)`` for the prefix sums of ``A_i`` and ``B_i``.
        """
        if mode not in FAST_HIK_MODES:
            raise ValueError(f"mode must be one of {FAST_HIK_MODES}, got {mode!r}")
        if num_bins < 2:
            raise ValueError(f"num_bins must be >= 2, got {num_bins}")

        support = np.asarray(model.support_features, dtype=np.float64)  # (S, D)
        coefficients = np.asarray(model.dual_coefficients, dtype=np.float64)  # (S,)
        if support.shape[0] == 0:
            raise ValueError("model has no support vectors")

        # Sort each dimension independently: x_1(i) <= ... <= x_S(i).
        order = np.argsort(support, axis=0, kind="stable")  # (S, D)
        sorted_support = np.take_along_axis(support, order, axis=0)
        sorted_coefficients = coefficients[order]  # (S, D)

        # eq. (15) A_i(r) = sum_{l<=r} a_l x_l(i); eq. (16) B_i(r) = sum_{l>r} a_l.
        a_terms = np.cumsum(sorted_coefficients * sorted_support, axis=0)
        total = sorted_coefficients.sum(axis=0)
        b_terms = total[None, :] - np.cumsum(sorted_coefficients, axis=0)
        # h_i at each breakpoint: A_i(r) + x_r(i) * B_i(r).
        breakpoint_values = a_terms + sorted_support * b_terms
        # Above the largest support value every min() saturates: h_i = A_i(S).
        tail = a_terms[-1, :]

        weights = (
            None
            if model.kernel_weights is None
            else np.asarray(model.kernel_weights, dtype=np.float64)
        )
        if weights is not None:
            breakpoint_values = breakpoint_values * weights[None, :]
            tail = tail * weights

        breakpoints = sorted_support.T  # (D, S)
        values = breakpoint_values.T  # (D, S)

        if mode != "exact":
            # Section 3.2: resample h_i on a uniform grid over [0, max_i].
            maxima = breakpoints[:, -1]
            grid = np.linspace(
                np.zeros_like(maxima), np.maximum(maxima, np.finfo(np.float64).tiny), num_bins
            ).T  # (D, num_bins)
            resampled = np.empty_like(grid)
            for dimension in range(grid.shape[0]):
                resampled[dimension] = _evaluate_exact_dimension(
                    grid[dimension], breakpoints[dimension], values[dimension], tail[dimension]
                )
            breakpoints, values = grid, resampled

        return cls(
            breakpoints=breakpoints,
            values=values,
            tail_values=tail,
            intercept=float(model.intercept),
            mode=mode,
            class_name=model.class_name,
        )

    def decision_function(self, features: np.ndarray) -> np.ndarray:
        """Score feature rows through the additive tables.

        Parameters
        ----------
        features : numpy.ndarray
            Shape ``(N, D)``, non-negative.

        Returns
        -------
        numpy.ndarray
            Shape ``(N,)``, float64.  In ``"exact"`` mode this equals
            :meth:`recognition.hik_svm.HIKSVMModel.decision_function` up to
            floating-point noise.

        Complexity
        ----------
        ``O(N * D * log S)`` for ``"exact"``; ``O(N * D)`` for the approximate
        modes, independent of the number of support vectors -- which is the point
        of Maji et al.'s Section 3.2.
        """
        array = np.asarray(features, dtype=np.float64)
        if array.ndim != 2:
            raise ValueError(f"features must be (N, D), got {array.shape}")
        if array.shape[1] != self.feature_dimension:
            raise ValueError(
                f"features have width {array.shape[1]} but the classifier expects "
                f"{self.feature_dimension}"
            )
        if np.any(array < 0.0):
            raise ValueError("features must be non-negative histograms")
        if array.shape[0] == 0:
            return np.zeros((0,), dtype=np.float64)

        totals = np.full(array.shape[0], self.intercept, dtype=np.float64)
        for dimension in range(self.feature_dimension):
            column = array[:, dimension]
            if self.mode == "constant":
                totals += _evaluate_piecewise_constant(
                    column,
                    self.breakpoints[dimension],
                    self.values[dimension],
                    self.tail_values[dimension],
                )
            else:
                totals += _evaluate_exact_dimension(
                    column,
                    self.breakpoints[dimension],
                    self.values[dimension],
                    self.tail_values[dimension],
                )
        return totals


def _evaluate_exact_dimension(
    samples: np.ndarray,
    breakpoints: np.ndarray,
    values: np.ndarray,
    tail_value: float,
) -> np.ndarray:
    """Piecewise-linear evaluation of one ``h_i`` (Maji et al. eq. (14)).

    Below the smallest breakpoint ``h_i`` is linear through the origin -- every
    ``min(s, x_l)`` equals ``s`` -- and above the largest it is the constant
    ``tail_value``.  In between, ``h_i`` is linear, so linear interpolation
    between the tabulated ``h_i(x_r)`` is exact rather than approximate.
    """
    below_slope = values[0] / breakpoints[0] if breakpoints[0] > 0 else 0.0
    result = np.interp(samples, breakpoints, values)
    result = np.where(samples < breakpoints[0], samples * below_slope, result)
    return np.where(samples > breakpoints[-1], tail_value, result)


def _evaluate_piecewise_constant(
    samples: np.ndarray,
    breakpoints: np.ndarray,
    values: np.ndarray,
    tail_value: float,
) -> np.ndarray:
    """Piecewise-constant evaluation: one table lookup, no interpolation."""
    indices = np.clip(
        np.searchsorted(breakpoints, samples, side="right") - 1, 0, breakpoints.shape[0] - 1
    )
    result = values[indices]
    return np.where(samples > breakpoints[-1], tail_value, result)
