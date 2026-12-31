"""Test vectorized conversion functions.

:author: Shay Hill
:created: 2024-08-22
"""

# pyright: reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false
# pyright: reportPrivateUsage=false

import numpy as np

from basic_colormath import hsl_to_rgb, hsv_to_rgb

from basic_colormath.conversion import (
    float_tuple_to_8bit_int_tuple,
    hex_to_rgb,
    rgb_to_hex,
    rgb_to_hsl,
    rgb_to_hsv,
)
from basic_colormath.vec_conversion import (
    _get_hues_from_rgbs,
    floats_to_uint8,
    hexs_to_rgb,
    hsls_to_rgb,
    hsvs_to_rgb,
    rgbs_to_hex,
    rgbs_to_hsl,
    rgbs_to_hsv,
)

rng = np.random.default_rng()


class TestGetHuesFromRgbs:
    def test_explicit(self) -> None:
        rgbs = np.array(
            [
                [0, 0, 0],
                [255, 0, 0],
                [255, 255, 0],
                [0, 255, 0],
                [0, 255, 255],
                [0, 0, 255],
                [255, 0, 255],
                [255, 255, 255],
            ],
            dtype=np.uint8,
        )
        # set mins as the minimum value for each of the rgb channels
        mins = np.min(rgbs, axis=-1)
        maxs = np.max(rgbs, axis=-1)
        hues = _get_hues_from_rgbs(rgbs, mins.astype(float), maxs.astype(float))
        np.testing.assert_array_almost_equal([0, 0, 60, 120, 180, 240, 300, 0], hues)


class TestRgbsToHsvs:
    def test_match_single(self) -> None:
        """Match result of single conversion mapped over array."""
        rgbs = rng.integers(low=0, high=256, size=(10, 11, 12, 3), dtype=np.uint8)
        hsvs = rgbs_to_hsv(rgbs)
        for ixs in np.ndindex(rgbs.shape[:-1]):
            r, g, b = map(int, rgbs[ixs])
            hsv = rgb_to_hsv((r, g, b))
            np.testing.assert_array_almost_equal(hsvs[ixs], hsv)


class TestHscsToRgbs:
    def test_roflection(self) -> None:
        """rgb to hsv to rgb to hsv

        hsv to rgb to hsv will not always be the same, because hue information is
        lost when saturation or value are zero.
        """
        rgbs_a = rng.integers(low=0, high=256, size=(10, 11, 12, 3), dtype=np.uint8)
        hsvs_a = rgbs_to_hsv(rgbs_a)
        rgbs_b = hsvs_to_rgb(hsvs_a)
        hsvs_b = rgbs_to_hsv(rgbs_b)
        np.testing.assert_array_almost_equal(hsvs_a, hsvs_b)


class TestRgbsToHsls:
    def test_match_single(self) -> None:
        """Match result of single conversion mapped over array."""
        rgbs = rng.integers(low=0, high=256, size=(10, 11, 12, 3), dtype=np.uint8)
        hsls = rgbs_to_hsl(rgbs)
        for ixs in np.ndindex(rgbs.shape[:-1]):
            r, g, b = map(int, rgbs[ixs])
            hsl = rgb_to_hsl((r, g, b))
            np.testing.assert_array_almost_equal(hsls[ixs], hsl)


class TestHslsToRgbs:
    def test_reflection(self) -> None:
        """rgb to hsl to rgb to hsl

        hsl to rgb to hsl will not always be the same, because hue information is
        lost when saturation or lightness are zero.
        """
        rgbs_a = rng.integers(low=0, high=256, size=(10, 11, 12, 3), dtype=np.uint8)
        hsls_a = rgbs_to_hsl(rgbs_a)
        rgbs_b = hsls_to_rgb(hsls_a)
        hsls_b = rgbs_to_hsl(rgbs_b)
        np.testing.assert_array_almost_equal(hsls_a, hsls_b)


class TestRgbsToHexs:
    def test_match_single(self) -> None:
        """Match result of single conversion mapped over array."""
        rgbs = rng.integers(low=0, high=256, size=(10, 11, 12, 3), dtype=np.uint8)
        hexs = rgbs_to_hex(rgbs)
        for ixs in np.ndindex(rgbs.shape[:-1]):
            r, g, b = map(int, rgbs[ixs])
            hex_ = rgb_to_hex((r, g, b))
            assert hexs[ixs] == hex_


class TestHexsToRgbs:
    def test_match_single(self) -> None:
        """Match result of single conversion mapped over array."""
        hexs = np.array(
            [
                "#000000",
                "#ff0000",
                "#ffff00",
                "#00ff00",
                "#00ffff",
                "#0000ff",
                "#ff00ff",
                "#ffffff",
            ],
            dtype=np.str_,
        )
        rgbs = hexs_to_rgb(hexs)
        for ixs in np.ndindex(hexs.shape):
            one_hex = hexs[ixs]
            assert isinstance(one_hex, str)
            rgb = hex_to_rgb(one_hex)
            np.testing.assert_array_almost_equal(rgbs[ixs], rgb)

    def test_reflection(self) -> None:
        """rgb to hex to rgb

        hex to rgb to hex will always be the same.
        """
        rgbs_a = rng.integers(low=0, high=256, size=(10, 11, 12, 3), dtype=np.uint8)
        hexs_a = rgbs_to_hex(rgbs_a)
        rgbs_b = hexs_to_rgb(hexs_a)
        hexs_b = rgbs_to_hex(rgbs_b)
        np.testing.assert_array_equal(hexs_a, hexs_b)


class TestFloatsToUint8:
    def test_match_single(self) -> None:
        """Match result of single conversion mapped over array."""
        floats = rng.random((10, 11, 12, 3)) * 255
        uint8s = floats_to_uint8(floats)
        for ixs in np.ndindex(floats.shape[:-1]):
            r, g, b = map(float, floats[ixs])
            uint8 = float_tuple_to_8bit_int_tuple((r, g, b))
            np.testing.assert_array_almost_equal(uint8s[ixs], uint8)


def test_hsl_hsv_hue_wrap_matches_scalar() -> None:
    hues = np.array([0, 60, 120, 180, 240, 300, 360, -60, 420, 720])
    hsls = np.stack((hues, np.full_like(hues, 100), np.full_like(hues, 50)), -1)
    hsvs = np.stack((hues, np.full_like(hues, 100), np.full_like(hues, 100)), -1)
    np.testing.assert_allclose(
        hsls_to_rgb(hsls), [hsl_to_rgb(tuple(hsl)) for hsl in hsls], atol=1e-10
    )
    np.testing.assert_allclose(
        hsvs_to_rgb(hsvs), [hsv_to_rgb(tuple(hsv)) for hsv in hsvs], atol=1e-10
    )
