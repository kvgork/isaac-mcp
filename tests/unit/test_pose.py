"""
Unit tests for isaac_mcp.utils.pose conversion helpers.

Uses the pxr stubs from conftest _mock_isaac_modules fixture.
"""

from __future__ import annotations

import pytest

from isaac_mcp.utils.pose import (
    gf_to_quat_xyzw,
    gf_to_vec3,
    quat_xyzw_to_gf,
    vec3_to_gf,
)


class TestVec3ToGf:
    def test_vec3_to_gf_basic(self):
        """Converts a 3-tuple to Gf.Vec3d without error."""
        result = vec3_to_gf((1.0, 2.0, 3.0))
        # Verify subscriptable
        assert float(result[0]) == pytest.approx(1.0)
        assert float(result[1]) == pytest.approx(2.0)
        assert float(result[2]) == pytest.approx(3.0)

    def test_vec3_to_gf_list_input(self):
        """Also accepts a list."""
        result = vec3_to_gf([0.5, -1.0, 0.0])
        assert float(result[0]) == pytest.approx(0.5)

    def test_vec3_to_gf_zeros(self):
        """Zero vector round-trips correctly."""
        result = vec3_to_gf((0.0, 0.0, 0.0))
        assert float(result[0]) == pytest.approx(0.0)
        assert float(result[2]) == pytest.approx(0.0)

    def test_vec3_to_gf_negative(self):
        """Negative values are preserved."""
        result = vec3_to_gf((-1.5, -2.5, -3.5))
        assert float(result[0]) == pytest.approx(-1.5)


class TestQuatXyzwToGf:
    def test_identity_quat(self):
        """Identity quaternion [0,0,0,1] → Gf.Quatf(1.0, 0,0,0)."""
        result = quat_xyzw_to_gf((0.0, 0.0, 0.0, 1.0))
        assert float(result.GetReal()) == pytest.approx(1.0)
        imag = result.GetImaginary()
        assert float(imag[0]) == pytest.approx(0.0)

    def test_nonidentity_quat(self):
        """Non-identity quaternion correctly maps XYZW to Gf WXYZ."""
        import math

        angle = math.pi / 2
        s = math.sin(angle / 2)
        c = math.cos(angle / 2)
        result = quat_xyzw_to_gf((0.0, 0.0, s, c))  # 90 deg around Z
        assert float(result.GetReal()) == pytest.approx(c)
        assert float(result.GetImaginary()[2]) == pytest.approx(s)

    def test_list_input(self):
        """Accepts a list as well as tuple."""
        result = quat_xyzw_to_gf([0.0, 0.0, 0.0, 1.0])
        assert float(result.GetReal()) == pytest.approx(1.0)


class TestGfToVec3:
    def test_basic_roundtrip(self):
        """vec3_to_gf → gf_to_vec3 round-trips."""
        gf_vec = vec3_to_gf((1.0, 2.0, 3.0))
        back = gf_to_vec3(gf_vec)
        assert back == pytest.approx((1.0, 2.0, 3.0))

    def test_returns_tuple_of_floats(self):
        """gf_to_vec3 always returns (float, float, float)."""
        gf_vec = vec3_to_gf((7.0, 8.0, 9.0))
        result = gf_to_vec3(gf_vec)
        assert isinstance(result, tuple)
        assert len(result) == 3
        assert all(isinstance(v, float) for v in result)


class TestGfToQuatXyzw:
    def test_identity_roundtrip(self):
        """quat_xyzw_to_gf → gf_to_quat_xyzw round-trips identity."""
        gf_q = quat_xyzw_to_gf((0.0, 0.0, 0.0, 1.0))
        back = gf_to_quat_xyzw(gf_q)
        assert back == pytest.approx((0.0, 0.0, 0.0, 1.0))

    def test_returns_four_floats(self):
        """Returns a 4-tuple of floats."""
        gf_q = quat_xyzw_to_gf((0.0, 0.0, 0.0, 1.0))
        result = gf_to_quat_xyzw(gf_q)
        assert len(result) == 4
        assert all(isinstance(v, float) for v in result)
