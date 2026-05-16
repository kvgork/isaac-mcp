"""
Shared pytest fixtures for isaac-mcp unit tests.

Installs sys.modules stubs for isaacsim, omni, pxr, isaaclab, and gymnasium
so unit tests can import tool/bridge modules without a real Isaac Sim install.
"""

import sys
import types

import pytest


def _stub_module(name: str) -> types.ModuleType:
    m = types.ModuleType(name)
    sys.modules[name] = m
    return m


class _FakeVec3:
    """Subscriptable fake pxr.Gf.Vec3d/Vec3f."""

    def __init__(self, x, y, z):
        self._data = (float(x), float(y), float(z))

    def __getitem__(self, i):
        return self._data[i]

    def __iter__(self):
        return iter(self._data)


class _FakeQuat:
    """Fake pxr.Gf.Quatf/Quatd: Quatf(w, x, y, z)."""

    def __init__(self, w, x=0.0, y=0.0, z=0.0):
        self._w = float(w)
        self._x = float(x)
        self._y = float(y)
        self._z = float(z)

    def GetReal(self):
        return self._w

    def GetImaginary(self):
        return _FakeVec3(self._x, self._y, self._z)


@pytest.fixture(autouse=True, scope="session")
def _mock_isaac_modules():
    # Pre-populate sys.modules so `from isaacsim... import X` works in unit tests.
    for name in [
        "isaacsim",
        "isaacsim.core",
        "isaacsim.core.api",
        "isaacsim.core.api.world",
        "isaacsim.core.utils",
        "isaacsim.core.utils.stage",
        "isaacsim.sensors",
        "isaacsim.sensors.rtx",
        "isaacsim.sensors.physics",
        "isaacsim.storage",
        "isaacsim.storage.native",
        "omni",
        "omni.kit",
        "omni.kit.app",
        "pxr",
        "isaaclab",
        "isaaclab.envs",
        "gymnasium",
    ]:
        _stub_module(name)

    # --- isaacsim.SimulationApp stub ---
    sys.modules["isaacsim"].SimulationApp = lambda *a, **kw: types.SimpleNamespace(
        close=lambda: None, update=lambda: None
    )

    # --- isaacsim.core.api.world.World stub ---
    def _make_world(physics_dt=1 / 60, rendering_dt=1 / 60):
        return types.SimpleNamespace(
            reset=lambda: None,
            step=lambda render=True: None,
        )

    sys.modules["isaacsim.core.api.world"].World = _make_world

    # --- pxr stubs for pose helpers and scene tools ---
    Gf = types.SimpleNamespace(
        Vec3d=_FakeVec3,
        Vec3f=_FakeVec3,
        Quatf=_FakeQuat,
        Quatd=_FakeQuat,
    )

    # UsdGeom prim stubs
    def _noop_define(stage, path):
        return types.SimpleNamespace(GetPath=lambda: path)

    def _make_xform_api(prim):
        return types.SimpleNamespace(
            SetTranslate=lambda v: None,
            SetScale=lambda v: None,
        )

    def _make_xformable(prim):
        orient_attr = types.SimpleNamespace(Set=lambda v: None)
        return types.SimpleNamespace(
            AddOrientOp=lambda: orient_attr,
        )

    def _make_xform_cache():
        def _get_transform(prim):
            translation = _FakeVec3(0.0, 0.0, 0.0)
            rotation = _FakeQuat(1.0, 0.0, 0.0, 0.0)
            return types.SimpleNamespace(
                ExtractTranslation=lambda: translation,
                ExtractRotationQuat=lambda: rotation,
            )

        return types.SimpleNamespace(GetLocalToWorldTransform=_get_transform)

    UsdGeom = types.SimpleNamespace(
        Cube=types.SimpleNamespace(Define=_noop_define),
        Sphere=types.SimpleNamespace(Define=_noop_define),
        Cylinder=types.SimpleNamespace(Define=_noop_define),
        Xform=types.SimpleNamespace(Define=_noop_define),
        XformCommonAPI=_make_xform_api,
        Xformable=_make_xformable,
        XformCache=_make_xform_cache,
    )

    sys.modules["pxr"].Gf = Gf
    sys.modules["pxr"].UsdGeom = UsdGeom

    # --- isaacsim.core.utils.stage stubs ---
    def _stub_add_reference(usd_path, prim_path):
        pass

    def _stub_get_current_stage():
        """Fake stage — /World, /World/TestCube, /World/ValidPrim are valid prims."""

        def _get_prim(path):
            if path in ("/World", "/World/TestCube", "/World/ValidPrim"):
                return types.SimpleNamespace(
                    IsValid=lambda: True,
                    GetPath=lambda: path,
                    GetTypeName=lambda: "Xform",
                    GetChildren=lambda: [],
                )
            return types.SimpleNamespace(IsValid=lambda: False)

        return types.SimpleNamespace(
            GetPrimAtPath=_get_prim,
            RemovePrim=lambda path: None,
        )

    sys.modules["isaacsim.core.utils.stage"].add_reference_to_stage = _stub_add_reference
    sys.modules["isaacsim.core.utils.stage"].get_current_stage = _stub_get_current_stage

    # --- isaacsim.storage.native stubs ---
    sys.modules["isaacsim.storage.native"].get_assets_root_path = lambda: "/isaac-sim/assets"

    # --- isaacsim.sensors.rtx stubs ---
    # Default resolution 320x240 — both dims ≤ 512 so camera reads return inline base64.
    # Tests that need >512 override the stub locally.
    import numpy as np

    def _make_camera(prim_path, resolution=(320, 240)):
        rgba_arr = np.zeros((resolution[1], resolution[0], 4), dtype="uint8")
        frame: dict = {}
        return types.SimpleNamespace(
            initialize=lambda: None,
            get_rgba=lambda: rgba_arr,
            get_current_frame=lambda: frame,
        )

    def _make_lidar(prim_path, config="Example_Rotary"):
        pts = np.zeros((100, 3), dtype="float32")
        frame = {"point_cloud": pts}
        return types.SimpleNamespace(
            initialize=lambda: None,
            get_current_frame=lambda: frame,
        )

    sys.modules["isaacsim.sensors.rtx"].Camera = _make_camera
    sys.modules["isaacsim.sensors.rtx"].LidarRtx = _make_lidar

    # --- isaacsim.sensors.physics stubs ---
    def _make_imu(prim_path):
        frame = {
            "lin_acc": [0.0, 0.0, 9.81],
            "ang_vel": [0.0, 0.0, 0.0],
            "orientation": [0.0, 0.0, 0.0, 1.0],
        }
        return types.SimpleNamespace(
            initialize=lambda: None,
            get_current_frame=lambda: frame,
        )

    sys.modules["isaacsim.sensors.physics"].IMUSensor = _make_imu

    yield
