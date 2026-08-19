"""Tests for the from-scratch separable Gaussian smoothing (Phase 1)."""

from __future__ import annotations

import numpy as np
import pytest

from segmentation.gaussian import gaussian_blur, gaussian_kernel_1d


def test_kernel_is_normalised_and_symmetric() -> None:
    kernel = gaussian_kernel_1d(0.8)
    assert kernel.sum() == pytest.approx(1.0)
    assert np.allclose(kernel, kernel[::-1])
    assert kernel.argmax() == kernel.size // 2


def test_kernel_radius_follows_truncate_times_sigma() -> None:
    # radius = ceil(4.0 * 0.8) = 4  ->  length 9
    assert gaussian_kernel_1d(0.8, truncate=4.0).shape == (9,)
    # radius = ceil(2.0 * 1.0) = 2  ->  length 5
    assert gaussian_kernel_1d(1.0, truncate=2.0).shape == (5,)


def test_kernel_matches_the_analytic_gaussian_up_to_normalisation() -> None:
    sigma = 1.3
    kernel = gaussian_kernel_1d(sigma)
    radius = kernel.size // 2
    offsets = np.arange(-radius, radius + 1)
    reference = np.exp(-0.5 * (offsets / sigma) ** 2)
    assert np.allclose(kernel, reference / reference.sum())


def test_invalid_sigma_for_kernel() -> None:
    with pytest.raises(ValueError):
        gaussian_kernel_1d(0.0)


def test_blur_preserves_shape_and_dtype() -> None:
    grey = np.zeros((5, 7), dtype=np.float32)
    colour = np.zeros((5, 7, 3), dtype=np.float32)
    assert gaussian_blur(grey, 0.8).shape == (5, 7)
    assert gaussian_blur(colour, 0.8).shape == (5, 7, 3)
    assert gaussian_blur(colour, 0.8).dtype == np.float32


def test_blur_preserves_a_constant_image_including_borders() -> None:
    """Unit DC gain + border padding must not darken the image edges."""
    image = np.full((6, 6, 3), 128.0, dtype=np.float32)
    for border_mode in ("reflect", "symmetric", "edge"):
        smoothed = gaussian_blur(image, 0.8, border_mode=border_mode)
        assert np.allclose(smoothed, 128.0, atol=1e-4)


def test_blur_of_a_delta_reproduces_the_separable_kernel() -> None:
    kernel = gaussian_kernel_1d(0.8)
    radius = kernel.size // 2
    # The image is wide enough that the reflected copies of the delta created by
    # the border padding stay more than `radius` away from every output pixel.
    size = 4 * radius + 1
    centre = size // 2
    image = np.zeros((size, size), dtype=np.float64)
    image[centre, centre] = 1.0

    smoothed = gaussian_blur(image, 0.8, dtype=np.float64)
    expected = np.zeros_like(image)
    expected[centre - radius : centre + radius + 1, centre - radius : centre + radius + 1] = (
        np.outer(kernel, kernel)
    )
    assert np.allclose(smoothed, expected, atol=1e-12)


def test_blur_is_energy_preserving_in_the_interior() -> None:
    rng = np.random.default_rng(3)
    image = rng.uniform(0, 255, size=(20, 20)).astype(np.float64)
    smoothed = gaussian_blur(image, 1.5, dtype=np.float64)
    # Smoothing must not change the overall brightness much, and must reduce
    # the variance (it is a low-pass filter).
    assert smoothed.mean() == pytest.approx(image.mean(), rel=0.05)
    assert smoothed.var() < image.var()


def test_sigma_zero_disables_smoothing() -> None:
    rng = np.random.default_rng(1)
    image = rng.uniform(0, 255, size=(4, 4, 3)).astype(np.float32)
    assert np.array_equal(gaussian_blur(image, 0.0), image)


def test_degenerate_axis_lengths_do_not_crash() -> None:
    """A 1-pixel-wide image has no valid 'reflect' padding; the code falls back."""
    image = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)  # shape (1, 3)
    smoothed = gaussian_blur(image, 0.8)
    assert smoothed.shape == (1, 3)
    assert np.all(np.isfinite(smoothed))


def test_invalid_border_mode_rejected() -> None:
    with pytest.raises(ValueError):
        gaussian_blur(np.zeros((3, 3)), 0.8, border_mode="wrap")
