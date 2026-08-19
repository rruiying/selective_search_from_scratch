"""Tests for the colour-space conversions used by the Phase 3 descriptors.

The Selective Search papers list the spaces (IJCV 2013, Section 3.2) but not
their numeric scaling, so these tests pin down this project's contract: every
space returns ``(H, W, C)`` float32 on the ``[0, 255]`` scale via a fixed affine
map, so histogram bin edges never depend on the image.
"""

from __future__ import annotations

import numpy as np
import pytest

from selective_search.color_space import COLOR_SPACES, convert_color_space, num_channels

# A few reference colours, as an (1, 5, 3) uint8 image.
_SWATCH = np.array(
    [[[0, 0, 0], [255, 255, 255], [255, 0, 0], [0, 255, 0], [0, 0, 255]]], dtype=np.uint8
)


@pytest.mark.parametrize("color_space", sorted(COLOR_SPACES))
def test_output_contract(color_space: str) -> None:
    converted = convert_color_space(_SWATCH, color_space)

    assert converted.ndim == 3
    assert converted.shape[:2] == _SWATCH.shape[:2]
    assert converted.shape[2] == num_channels(color_space) == COLOR_SPACES[color_space]
    assert converted.dtype == np.float32
    assert np.all(np.isfinite(converted))
    assert converted.min() >= 0.0 and converted.max() <= 255.0


@pytest.mark.parametrize("color_space", sorted(COLOR_SPACES))
def test_conversion_is_a_pure_per_pixel_map(color_space: str) -> None:
    """No image-dependent statistics: the same pixel converts the same way anywhere."""
    single = convert_color_space(_SWATCH[:, 2:3], color_space)
    within_image = convert_color_space(_SWATCH, color_space)[:, 2:3]
    assert np.allclose(single, within_image, atol=1e-5)


def test_rgb_is_the_identity() -> None:
    assert np.array_equal(convert_color_space(_SWATCH, "rgb"), _SWATCH.astype(np.float32))


def test_intensity_is_bt601_luma() -> None:
    converted = convert_color_space(_SWATCH, "intensity")
    assert converted.shape == (1, 5, 1)
    assert converted[0, 0, 0] == pytest.approx(0.0)
    assert converted[0, 1, 0] == pytest.approx(255.0, abs=1e-3)
    assert converted[0, 2, 0] == pytest.approx(0.299 * 255, abs=1e-3)
    assert converted[0, 3, 0] == pytest.approx(0.587 * 255, abs=1e-3)
    assert converted[0, 4, 0] == pytest.approx(0.114 * 255, abs=1e-3)


def test_normalized_rgb_divides_out_intensity() -> None:
    """Grey pixels of any brightness share the same normalised chromaticity."""
    greys = np.array([[[20, 20, 20], [200, 200, 200]]], dtype=np.uint8)
    converted = convert_color_space(greys, "normalized_rgb")
    assert np.allclose(converted[0, 0], converted[0, 1], atol=1e-4)
    assert np.allclose(converted[0, 0], 255.0 / 3.0, atol=1e-3)


def test_normalized_rgb_handles_black_without_nan() -> None:
    black = np.zeros((1, 1, 3), dtype=np.uint8)
    converted = convert_color_space(black, "normalized_rgb")
    assert np.all(converted == 0.0)
    assert not np.any(np.isnan(converted))


def test_rgi_is_normalized_rg_plus_intensity() -> None:
    converted = convert_color_space(_SWATCH, "rgi")
    normalized = convert_color_space(_SWATCH, "normalized_rgb")
    intensity = convert_color_space(_SWATCH, "intensity")
    assert np.allclose(converted[..., 0], normalized[..., 0])
    assert np.allclose(converted[..., 1], normalized[..., 1])
    assert np.allclose(converted[..., 2], intensity[..., 0])


def test_hsv_primaries() -> None:
    """Hue is scaled from [0, 360) to [0, 255): red 0, green 85, blue 170."""
    converted = convert_color_space(_SWATCH, "hsv")
    assert converted[0, 2, 0] == pytest.approx(0.0, abs=1e-3)  # red
    assert converted[0, 3, 0] == pytest.approx(120.0 / 360.0 * 255.0, abs=1e-3)  # green
    assert converted[0, 4, 0] == pytest.approx(240.0 / 360.0 * 255.0, abs=1e-3)  # blue
    # Saturation and value of a pure primary are both 1.
    assert converted[0, 2, 1] == pytest.approx(255.0, abs=1e-3)
    assert converted[0, 2, 2] == pytest.approx(255.0, abs=1e-3)
    # Achromatic pixels: hue 0, saturation 0.
    assert converted[0, 1, 0] == pytest.approx(0.0)
    assert converted[0, 1, 1] == pytest.approx(0.0)


def test_hue_is_the_first_hsv_channel() -> None:
    hue = convert_color_space(_SWATCH, "hue")
    hsv = convert_color_space(_SWATCH, "hsv")
    assert hue.shape == (1, 5, 1)
    assert np.allclose(hue[..., 0], hsv[..., 0])


def test_lab_reference_values() -> None:
    """sRGB -> CIE L*a*b* (D65), then L*255/100 and a,b + 128."""
    converted = convert_color_space(_SWATCH, "lab")
    # Black: L = 0, a = b = 0.
    assert converted[0, 0, 0] == pytest.approx(0.0, abs=1e-3)
    assert converted[0, 0, 1] == pytest.approx(128.0, abs=1e-3)
    assert converted[0, 0, 2] == pytest.approx(128.0, abs=1e-3)
    # White: L = 100 -> 255, a = b = 0.
    assert converted[0, 1, 0] == pytest.approx(255.0, abs=1e-2)
    assert converted[0, 1, 1] == pytest.approx(128.0, abs=0.5)
    assert converted[0, 1, 2] == pytest.approx(128.0, abs=0.5)
    # Pure red: L* = 53.24, a* = 80.09, b* = 67.20 (standard sRGB values).
    assert converted[0, 2, 0] == pytest.approx(53.24 * 255.0 / 100.0, abs=0.1)
    assert converted[0, 2, 1] == pytest.approx(80.09 + 128.0, abs=0.1)
    assert converted[0, 2, 2] == pytest.approx(67.20 + 128.0, abs=0.1)


def test_greyscale_input_is_rejected_and_unknown_spaces_too() -> None:
    with pytest.raises(ValueError):
        convert_color_space(np.zeros((4, 4), dtype=np.uint8), "rgb")
    with pytest.raises(ValueError):
        convert_color_space(_SWATCH, "opponent_c")
    with pytest.raises(ValueError):
        num_channels("opponent_c")


def test_paper_space_c_is_absent_on_purpose() -> None:
    """IJCV 2013 defines C only by citation, so it is not implemented yet."""
    assert "c" not in COLOR_SPACES
    assert sorted(COLOR_SPACES) == [
        "hsv",
        "hue",
        "intensity",
        "lab",
        "normalized_rgb",
        "rgb",
        "rgi",
    ]
