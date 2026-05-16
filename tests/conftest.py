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
        "isaacsim.core.prims",
        "isaacsim.sensors",
        "isaacsim.sensors.rtx",
        "isaacsim.sensors.physics",
        "isaacsim.storage",
        "isaacsim.storage.native",
        "omni",
        "omni.kit",
        "omni.kit.app",
        "omni.importer",
        "omni.importer.urdf",
        "omni.graph",
        "omni.graph.core",
        "omni.usd",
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
            play=lambda: None,
            pause=lambda: None,
            stop=lambda: None,
            is_playing=lambda: False,
            is_paused=lambda: False,
            is_stopped=lambda: True,
            current_time=0.0,
            get_physics_context=lambda: types.SimpleNamespace(
                set_gravity=lambda g: None,
                get_gravity=lambda: (0.0, -9.81, 0.0),
                set_physics_dt=lambda dt: None,
                get_physics_dt=lambda: 1 / 60,
                set_solver_type=lambda t: None,
                set_num_position_iterations=lambda n: None,
                set_num_velocity_iterations=lambda n: None,
            ),
        )

    sys.modules["isaacsim.core.api.world"].World = _make_world
    # Static instance() method for tools that call World.instance()
    sys.modules["isaacsim.core.api.world"].World.instance = staticmethod(lambda: None)

    # --- pxr stubs for pose helpers and scene tools ---
    Gf = types.SimpleNamespace(
        Vec3d=_FakeVec3,
        Vec3f=_FakeVec3,
        Quatf=_FakeQuat,
        Quatd=_FakeQuat,
    )

    # UsdGeom prim stubs
    def _noop_define(stage, path):
        return types.SimpleNamespace(
            GetPath=lambda: path,
            GetPrim=lambda: types.SimpleNamespace(
                IsValid=lambda: True,
                GetPath=lambda: path,
                GetTypeName=lambda: "Xform",
                GetChildren=lambda: [],
                GetAttributes=lambda: [],
                GetParent=lambda: types.SimpleNamespace(IsValid=lambda: False, GetPath=lambda: ""),
            ),
        )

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
        Mesh=types.SimpleNamespace(Define=_noop_define),
        XformCommonAPI=_make_xform_api,
        Xformable=_make_xformable,
        XformCache=_make_xform_cache,
    )

    # UsdPhysics stubs
    UsdPhysics = types.SimpleNamespace(
        Scene=types.SimpleNamespace(
            Define=lambda stage, path: types.SimpleNamespace(
                CreateGravityDirectionAttr=lambda: types.SimpleNamespace(Set=lambda v: None),
                CreateGravityMagnitudeAttr=lambda: types.SimpleNamespace(Set=lambda v: None),
            )
        ),
        CollisionAPI=types.SimpleNamespace(Apply=lambda prim: None),
    )

    # UsdLux stubs
    def _make_light_define(stage, path):
        prim_ns = types.SimpleNamespace(
            GetPath=lambda: path,
            GetPrim=lambda: _make_fake_prim(path),
            CreateIntensityAttr=lambda: types.SimpleNamespace(Set=lambda v: None),
            CreateColorAttr=lambda: types.SimpleNamespace(Set=lambda v: None),
        )
        return prim_ns

    UsdLux = types.SimpleNamespace(
        DistantLight=types.SimpleNamespace(Define=_make_light_define),
        SphereLight=types.SimpleNamespace(Define=_make_light_define),
        DiskLight=types.SimpleNamespace(Define=_make_light_define),
        RectLight=types.SimpleNamespace(Define=_make_light_define),
        CylinderLight=types.SimpleNamespace(Define=_make_light_define),
        DomeLight=types.SimpleNamespace(Define=_make_light_define),
        LightAPI=lambda prim: types.SimpleNamespace(
            CreateIntensityAttr=lambda: types.SimpleNamespace(Set=lambda v: None),
            CreateColorAttr=lambda: types.SimpleNamespace(Set=lambda v: None),
        ),
    )

    # UsdShade stubs
    # Material must be callable both as Material.Define(stage, path) and Material(prim)
    class _FakeUsdShadeMaterial:
        """Fake UsdShade.Material — supports both Define() class method and instance constructor."""

        @staticmethod
        def Define(stage, path):
            return types.SimpleNamespace(
                CreateSurfaceOutput=lambda: types.SimpleNamespace(ConnectToSource=lambda src: None),
            )

        def __init__(self, prim=None):
            """Instance constructor: UsdShade.Material(prim)."""
            self._prim = prim

    UsdShade = types.SimpleNamespace(
        Material=_FakeUsdShadeMaterial,
        Shader=types.SimpleNamespace(
            Define=lambda stage, path: types.SimpleNamespace(
                CreateIdAttr=lambda v: None,
                CreateInput=lambda name, typ: types.SimpleNamespace(Set=lambda v: None),
                CreateOutput=lambda name, typ: types.SimpleNamespace(),
            )
        ),
        MaterialBindingAPI=types.SimpleNamespace(
            Apply=lambda prim: types.SimpleNamespace(Bind=lambda mat: None)
        ),
    )

    # Sdf stubs
    class _FakeSdfPath:
        def __init__(self, path):
            self._path = path

    class _FakeBatchNamespaceEdit:
        def Add(self, edit):
            pass

    class _FakeNamespaceEdit:
        @staticmethod
        def Copy(src, dst):
            return types.SimpleNamespace()

    Sdf = types.SimpleNamespace(
        Path=_FakeSdfPath,
        BatchNamespaceEdit=_FakeBatchNamespaceEdit,
        NamespaceEdit=_FakeNamespaceEdit,
        ValueTypeNames=types.SimpleNamespace(
            Color3f="color3f",
            Float="float",
            Token="token",
        ),
    )

    sys.modules["pxr"].Gf = Gf
    sys.modules["pxr"].UsdGeom = UsdGeom
    sys.modules["pxr"].UsdPhysics = UsdPhysics
    sys.modules["pxr"].UsdLux = UsdLux
    sys.modules["pxr"].UsdShade = UsdShade
    sys.modules["pxr"].Sdf = Sdf

    # --- isaacsim.core.utils.stage stubs ---
    def _stub_add_reference(usd_path, prim_path):
        pass

    def _make_fake_prim(path, valid=True):
        """Create a fake prim at path."""
        children = []
        if path in ("/World", "/World/TestCube", "/World/ValidPrim"):
            pass
        attrs = []
        parent = types.SimpleNamespace(IsValid=lambda: False, GetPath=lambda: "")
        return types.SimpleNamespace(
            IsValid=lambda: valid,
            GetPath=lambda: path,
            GetTypeName=lambda: "Xform",
            GetChildren=lambda: children,
            GetAttributes=lambda: attrs,
            GetParent=lambda: parent,
        )

    def _stub_get_current_stage():
        """Fake stage — /World, /World/TestCube, /World/ValidPrim are valid prims."""

        _valid_paths = {"/World", "/World/TestCube", "/World/ValidPrim", "/World/Material"}

        def _get_prim(path):
            if path in _valid_paths:
                return _make_fake_prim(path, valid=True)
            return types.SimpleNamespace(
                IsValid=lambda: False,
                GetPath=lambda: path,
                GetTypeName=lambda: "",
                GetChildren=lambda: [],
                GetAttributes=lambda: [],
                GetParent=lambda: types.SimpleNamespace(IsValid=lambda: False, GetPath=lambda: ""),
            )

        world_prim = _make_fake_prim("/World", valid=True)
        # World has a child for clear_scene tests
        world_prim.GetChildren = lambda: [_make_fake_prim("/World/TestCube", valid=True)]

        def _get_prim_with_world(path):
            if path == "/World":
                return world_prim
            if path in _valid_paths:
                return _make_fake_prim(path, valid=True)
            return types.SimpleNamespace(
                IsValid=lambda: False,
                GetPath=lambda: path,
                GetTypeName=lambda: "",
                GetChildren=lambda: [],
                GetAttributes=lambda: [],
                GetParent=lambda: types.SimpleNamespace(IsValid=lambda: False, GetPath=lambda: ""),
            )

        return types.SimpleNamespace(
            GetPrimAtPath=_get_prim_with_world,
            RemovePrim=lambda path: None,
            GetRootLayer=lambda: types.SimpleNamespace(Apply=lambda edit: None),
        )

    sys.modules["isaacsim.core.utils.stage"].add_reference_to_stage = _stub_add_reference
    sys.modules["isaacsim.core.utils.stage"].get_current_stage = _stub_get_current_stage

    # --- isaacsim.storage.native stubs ---
    sys.modules["isaacsim.storage.native"].get_assets_root_path = lambda: "/isaac-sim/assets"

    # --- isaacsim.core.prims stubs (ArticulationView) ---
    import numpy as np

    class _FakeArticulationView:
        def __init__(self, prim_paths_expr, name=""):
            self._path = prim_paths_expr
            self.num_dof = 7
            self.dof_names = [f"joint_{i}" for i in range(7)]
            self.num_bodies = 8
            self.body_names = [f"body_{i}" for i in range(8)]

        def get_dof_limits(self):
            limits = np.zeros((1, 7, 2))
            limits[0, :, 0] = -3.14  # lower
            limits[0, :, 1] = 3.14  # upper
            return limits

        def get_joint_positions(self):
            return np.zeros((1, 7))

        def set_joint_positions(self, positions):
            pass  # no-op

        def get_max_efforts(self):
            return np.ones((1, 7)) * 100.0

        def get_max_joint_velocities(self):
            return np.ones((1, 7)) * 10.0

        def get_gains(self):
            kp = np.ones((1, 7)) * 400.0
            kd = np.ones((1, 7)) * 40.0
            return kp, kd

    sys.modules["isaacsim.core.prims"].ArticulationView = _FakeArticulationView

    # --- isaacsim.sensors.rtx stubs ---
    # Default resolution 320x240 — both dims ≤ 512 so camera reads return inline base64.
    # Tests that need >512 override the stub locally.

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

    # --- omni.importer.urdf stubs ---
    class _FakeImportConfig:
        fix_base = True
        merge_fixed_joints = False
        dest_path = ""

    sys.modules["omni.importer.urdf"]._urdf = types.SimpleNamespace(
        ImportConfig=_FakeImportConfig,
        import_robot=lambda path, config: "/World/ImportedRobot",
    )

    # --- omni.graph.core stubs ---
    class _FakeOgController:
        class Keys:
            CREATE_NODES = "create_nodes"
            DELETE_NODES = "delete_nodes"
            CONNECT = "connect"

        @staticmethod
        def edit(graph_spec, edit_dict):
            graph = types.SimpleNamespace(get_path=lambda: graph_spec.get("graph_path", "/graph"))
            nodes = []
            for item in edit_dict.get(_FakeOgController.Keys.CREATE_NODES, []):
                name, typ = item
                nodes.append(
                    types.SimpleNamespace(
                        get_path=lambda n=name, p=graph_spec.get("graph_path", "/graph"): f"{p}/{n}"
                    )
                )
            return (graph, nodes, [], [])

        @staticmethod
        def set(attr, value):
            pass

        @staticmethod
        def attribute(path):
            return types.SimpleNamespace(path=path)

    sys.modules["omni.graph.core"].Controller = _FakeOgController
    sys.modules["omni.graph.core"].GraphPipeline = types.SimpleNamespace(PUSH="push")

    yield
