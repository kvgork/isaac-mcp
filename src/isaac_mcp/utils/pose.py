"""
Pose conversion helpers between Python tuples and pxr.Gf types.

All pxr imports are lazy (inside function bodies) so this module can be
imported without an active Isaac Sim / Omniverse environment.
"""

from __future__ import annotations

from typing import Any


def vec3_to_gf(v: tuple) -> Any:
    """
    Convert a (x, y, z) tuple to pxr.Gf.Vec3d.

    Args:
        v: Tuple or list of 3 floats (x, y, z).

    Returns:
        pxr.Gf.Vec3d instance.
    """
    from pxr import Gf  # noqa: PLC0415

    return Gf.Vec3d(float(v[0]), float(v[1]), float(v[2]))


def quat_xyzw_to_gf(q: tuple) -> Any:
    """
    Convert a quaternion in XYZW order to pxr.Gf.Quatf.

    Isaac Lab convention is [x, y, z, w]. USD/Gf convention is Quatf(w, x, y, z).

    Args:
        q: Tuple or list of 4 floats [x, y, z, w].

    Returns:
        pxr.Gf.Quatf instance.
    """
    from pxr import Gf  # noqa: PLC0415

    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return Gf.Quatf(w, x, y, z)


def gf_to_vec3(g: Any) -> tuple[float, float, float]:
    """
    Convert a pxr.Gf.Vec3d / Vec3f to a plain Python (x, y, z) tuple.

    Args:
        g: pxr.Gf.Vec3d or Vec3f instance.

    Returns:
        Tuple (x, y, z) of floats.
    """
    return (float(g[0]), float(g[1]), float(g[2]))


def gf_to_quat_xyzw(g: Any) -> tuple[float, float, float, float]:
    """
    Convert a pxr.Gf.Quatf / Quatd to XYZW tuple (Isaac Lab convention).

    Gf stores as (w, imaginary) internally; .GetImaginary() returns Vec3.

    Args:
        g: pxr.Gf.Quatf or Quatd instance.

    Returns:
        Tuple (x, y, z, w) of floats.
    """
    imag = g.GetImaginary()
    w = float(g.GetReal())
    x = float(imag[0])
    y = float(imag[1])
    z = float(imag[2])
    return (x, y, z, w)
