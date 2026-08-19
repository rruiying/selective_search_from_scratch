"""Colour-space conversions for the Selective Search diversification strategies.

Reference
---------
J. R. R. Uijlings, K. E. A. van de Sande, T. Gevers, A. W. M. Smeulders,
"Selective Search for Object Recognition", IJCV 2013, Section 3.2
("Complementary Colour Spaces"):

    "Specifically we [use] the following colour spaces with an increasing degree
     of invariance: (1) RGB, (2) the intensity (grey-scale image) I, (3) Lab,
     (4) the rg channels of normalized RGB plus intensity denoted as rgI,
     (5) HSV, (6) normalized RGB denoted as rgb, (7) C [14] which is an opponent
     colour space where intensity is divided out, and finally (8) the Hue
     channel H from HSV."

and

    "In this paper we always use a single colour space throughout the algorithm,
     meaning that both the initial grouping algorithm of [13] and our subsequent
     grouping algorithm are performed in this colour space."

van de Sande et al., ICCV 2011, Section 3.2 says the same: "we always perform
each segmentation in a single colour space, including the initial segmentation
of [10]".

Scope
-----
Phase 3 only needs *one active colour space at a time*: the descriptor code must
not be hard-wired to RGB.  The diversification sweep over colour spaces is a
Phase 5+ concern and is not implemented here.

IMPLEMENTATION NOTE:
    Seven of the paper's eight spaces are implemented.  ``C`` is deliberately
    missing: the paper defines it only by citation ("C [14]"), and that reference
    is not in this repository, so implementing it would mean guessing a formula.
    It will be added once the definition can be checked against its source.

IMPLEMENTATION NOTE:
    Every converted image is returned on the same ``[0, 255]`` float32 scale as
    the input RGB image, with each channel mapped by a *fixed* affine transform
    (never a per-image min/max stretch).  Two reasons:

    * The histogram bin edges of Phase 3 must not depend on the image, otherwise
      the descriptors of two images -- or of two regions binned under different
      edges -- would not be comparable, and the merge rule of IJCV 2013 eq. (2)
      would silently mix incompatible bins.
    * It matches how the reference pipeline treats the colour-space image: the
      converted image is handed to ``mexFelzenSegmentIndex``, which rejects
      anything that is not ``uint8``
      (``if(!mxIsClass(input[0], "uint8")) mexErrMsgTxt(...)``), so the reference
      colour spaces are 8-bit ranged too.

    The exact per-space scaling (e.g. Lab's ``L in [0, 100]``) is not stated by
    the paper; the choices made here are listed per function.
"""

from __future__ import annotations

import numpy as np

__all__ = ["COLOR_SPACES", "convert_color_space", "num_channels"]

#: Supported colour spaces, mapped to their number of channels.
#: Paper name -> key used here: RGB -> ``"rgb"``, I -> ``"intensity"``,
#: Lab -> ``"lab"``, rgI -> ``"rgi"``, HSV -> ``"hsv"``,
#: rgb (normalised) -> ``"normalized_rgb"``, H -> ``"hue"``.
#: The paper's ``C`` space is not implemented (see the module docstring).
COLOR_SPACES: dict[str, int] = {
    "rgb": 3,
    "intensity": 1,
    "lab": 3,
    "rgi": 3,
    "hsv": 3,
    "normalized_rgb": 3,
    "hue": 1,
}

#: Guard for the divisions by ``R + G + B`` in the normalised colour spaces.
_EPSILON = 1e-6


def num_channels(color_space: str) -> int:
    """Return ``C``, the number of channels the named colour space produces."""
    if color_space not in COLOR_SPACES:
        raise ValueError(
            f"unknown colour space {color_space!r}; expected one of {sorted(COLOR_SPACES)}"
        )
    return COLOR_SPACES[color_space]


def _as_rgb_float(image: np.ndarray) -> np.ndarray:
    """Validate and convert an input image to ``(H, W, 3)`` float32 in ``[0, 255]``."""
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"expected an (H, W, 3) RGB image, got shape {array.shape}")
    return array.astype(np.float32, copy=False)


def _intensity(rgb: np.ndarray) -> np.ndarray:
    """Luminance ``0.299 R + 0.587 G + 0.114 B`` (ITU-R BT.601), shape ``(H, W)``.

    IMPLEMENTATION NOTE:
        The paper says only "the intensity (grey-scale image) I".  BT.601 luma is
        the conventional reading of "grey-scale"; a plain channel mean is the
        other candidate.  The choice is recorded here rather than hidden.
    """
    return rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def _normalized_rgb(rgb: np.ndarray) -> np.ndarray:
    """``r = R/(R+G+B)``, ``g = G/(R+G+B)``, ``b = B/(R+G+B)``, scaled to ``[0, 255]``.

    Black pixels (``R+G+B == 0``) have no defined chromaticity; they are mapped
    to 0 rather than producing NaN or a division warning.
    """
    total = rgb.sum(axis=2, keepdims=True)
    normalized = np.where(total > _EPSILON, rgb / np.maximum(total, _EPSILON), 0.0)
    return (normalized * 255.0).astype(np.float32, copy=False)


def _hsv(rgb: np.ndarray) -> np.ndarray:
    """Standard HSV, with ``H in [0, 360)`` and ``S, V in [0, 1]`` scaled to ``[0, 255]``.

    Achromatic pixels (``max == min``) get ``H = 0``, the usual convention.
    """
    scaled = rgb / 255.0
    maximum = scaled.max(axis=2)
    minimum = scaled.min(axis=2)
    chroma = maximum - minimum
    red, green, blue = scaled[..., 0], scaled[..., 1], scaled[..., 2]

    safe_chroma = np.where(chroma > _EPSILON, chroma, 1.0)
    hue = np.zeros_like(maximum)
    hue = np.where(maximum == red, ((green - blue) / safe_chroma) % 6.0, hue)
    hue = np.where(maximum == green, (blue - red) / safe_chroma + 2.0, hue)
    hue = np.where(maximum == blue, (red - green) / safe_chroma + 4.0, hue)
    hue = np.where(chroma > _EPSILON, hue * 60.0, 0.0)  # degrees in [0, 360)

    saturation = np.where(maximum > _EPSILON, chroma / np.maximum(maximum, _EPSILON), 0.0)
    return np.stack(
        [hue / 360.0 * 255.0, saturation * 255.0, maximum * 255.0], axis=2
    ).astype(np.float32, copy=False)


def _lab(rgb: np.ndarray) -> np.ndarray:
    """CIE L*a*b* under D65, from sRGB, rescaled to ``[0, 255]`` per channel.

    Pipeline: sRGB (with the standard inverse companding) -> linear RGB -> CIE XYZ
    (sRGB/D65 matrix) -> L*a*b* with the CIE ``f(t)`` nonlinearity.

    IMPLEMENTATION NOTE:
        The paper does not state a scaling.  ``L in [0, 100]`` is mapped by
        ``L * 255/100`` and ``a, b in [-128, 127]`` by ``value + 128``, then
        clipped -- a fixed affine map, so bin edges stay image-independent.
    """
    scaled = rgb / 255.0
    linear = np.where(scaled <= 0.04045, scaled / 12.92, ((scaled + 0.055) / 1.055) ** 2.4)

    # sRGB (D65) to CIE XYZ.
    matrix = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float32,
    )
    xyz = linear @ matrix.T
    white_point = np.array([0.95047, 1.00000, 1.08883], dtype=np.float32)
    ratio = xyz / white_point

    delta = 6.0 / 29.0
    f = np.where(ratio > delta**3, np.cbrt(ratio), ratio / (3 * delta**2) + 4.0 / 29.0)
    lightness = 116.0 * f[..., 1] - 16.0
    a_star = 500.0 * (f[..., 0] - f[..., 1])
    b_star = 200.0 * (f[..., 1] - f[..., 2])

    return np.stack(
        [
            np.clip(lightness * 255.0 / 100.0, 0.0, 255.0),
            np.clip(a_star + 128.0, 0.0, 255.0),
            np.clip(b_star + 128.0, 0.0, 255.0),
        ],
        axis=2,
    ).astype(np.float32, copy=False)


def convert_color_space(image: np.ndarray, color_space: str) -> np.ndarray:
    """Convert an RGB image into the named Selective Search colour space.

    Reference
    ---------
    Uijlings et al., IJCV 2013, Section 3.2 (list of colour spaces, Table 1 for
    their invariance properties).

    Parameters
    ----------
    image : numpy.ndarray
        Shape ``(H, W, 3)``, RGB, ``uint8`` or float on the ``[0, 255]`` scale.
    color_space : str
        A key of :data:`COLOR_SPACES`.

    Returns
    -------
    numpy.ndarray
        Shape ``(H, W, C)``, dtype float32, every channel on the ``[0, 255]``
        scale.  ``C`` is 1 for ``"intensity"`` and ``"hue"``, else 3.  The
        channel axis is always present, even when ``C == 1``, so downstream code
        never has to special-case single-channel spaces.

    Shape notes
    -----------
    ``(H, W, 3)`` -> ``(H, W, C)``.  This is the input to *both* Phase 3
    descriptors: the colour histogram bins these values directly, the texture
    histogram differentiates them.

    Complexity
    ----------
    ``O(H * W)`` with a small constant; no image-dependent statistics are
    computed, so the mapping is a pure per-pixel function.
    """
    if color_space not in COLOR_SPACES:
        raise ValueError(
            f"unknown colour space {color_space!r}; expected one of {sorted(COLOR_SPACES)}"
        )
    rgb = _as_rgb_float(image)

    if color_space == "rgb":
        converted = rgb
    elif color_space == "intensity":
        converted = _intensity(rgb)[:, :, np.newaxis]
    elif color_space == "normalized_rgb":
        converted = _normalized_rgb(rgb)
    elif color_space == "rgi":
        normalized = _normalized_rgb(rgb)
        converted = np.stack(
            [normalized[..., 0], normalized[..., 1], _intensity(rgb)], axis=2
        )
    elif color_space == "hsv":
        converted = _hsv(rgb)
    elif color_space == "hue":
        converted = _hsv(rgb)[:, :, :1]
    elif color_space == "lab":
        converted = _lab(rgb)
    else:  # pragma: no cover - guarded by the membership check above
        raise ValueError(color_space)

    return np.ascontiguousarray(converted, dtype=np.float32)
