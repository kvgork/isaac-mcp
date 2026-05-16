"""
Sensor tools: camera, lidar, IMU.

Camera reads ≤512×512 return base64-encoded data in JSON.
Camera reads >512×512 write to a tmp .npy file and return the path.
Lidar reads always write to tmp .npy and return the path (point clouds too large for JSON).

All isaacsim.sensors.* imports are lazy (inside function bodies).
"""

from __future__ import annotations

import base64
import tempfile

from isaac_mcp.tools._bridge_helper import require_running
from isaac_mcp.utils.exceptions import IsaacMCPError
from isaac_mcp.utils.logger import get_logger
from isaac_mcp.utils.operation_result import (
    ErrorCodes,
    OperationResult,
    error_result,
    success_result,
)
from isaac_mcp.utils.validators import validate_prim_path

_logger = get_logger("tools.sensors")

_CAMERA_MODALITIES = {"rgb", "depth", "segmentation"}
_CAMERA_INLINE_MAX = 512  # threshold for base64-inline vs tmp-file


def attach_camera(
    prim_path: str,
    resolution: list[int] | None = None,
) -> OperationResult:
    """
    Attach an RTX camera sensor at the given prim path.

    Args:
        prim_path: Stage path for the camera (e.g. "/World/Camera").
        resolution: [width, height] in pixels (default [640, 480]).

    Returns:
        OperationResult with prim_path and resolution.
    """
    result = require_running()
    if isinstance(result, OperationResult):
        return result

    try:
        validate_prim_path(prim_path)
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)

    if resolution is None:
        resolution = [640, 480]

    if len(resolution) != 2 or not all(isinstance(v, int) and v > 0 for v in resolution):
        return error_result(
            f"resolution must be [width, height] with positive integers, got {resolution}",
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=["Example: resolution=[640, 480]"],
        )

    try:
        from isaacsim.sensors.rtx import Camera  # noqa: PLC0415

        cam = Camera(prim_path=prim_path, resolution=tuple(resolution))
        cam.initialize()
        _logger.info(f"attach_camera succeeded: {prim_path} {resolution}")
        return success_result({"prim_path": prim_path, "resolution": resolution})
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except Exception as e:
        _logger.exception("attach_camera failed", error=str(e))
        return error_result(
            f"Failed to attach camera: {e}", error_code=ErrorCodes.SENSOR_READ_FAILED
        )


def read_camera(prim_path: str, modality: str) -> OperationResult:
    """
    Read a frame from an attached camera sensor.

    Modalities:
    - "rgb": RGBA uint8 image
    - "depth": float32 depth map
    - "segmentation": instance segmentation

    Output encoding:
    - Resolution ≤512×512: data returned as base64-encoded bytes in JSON.
    - Resolution >512×512: data written to a tmp .npy file; path returned.

    Args:
        prim_path: Stage path of the camera prim.
        modality: One of "rgb", "depth", "segmentation".

    Returns:
        OperationResult with either base64 payload or file path.
    """
    result = require_running()
    if isinstance(result, OperationResult):
        return result

    try:
        validate_prim_path(prim_path)
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)

    if modality not in _CAMERA_MODALITIES:
        return error_result(
            f"Invalid modality '{modality}'. Must be one of {sorted(_CAMERA_MODALITIES)}.",
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=[f"Use one of: {', '.join(sorted(_CAMERA_MODALITIES))}"],
        )

    try:
        import numpy as np  # noqa: PLC0415
        from isaacsim.sensors.rtx import Camera  # noqa: PLC0415

        cam = Camera(prim_path=prim_path)
        cam.initialize()

        modality_map = {
            "rgb": "rgba",
            "depth": "distance_to_image_plane",
            "segmentation": "instance_segmentation",
        }
        data = (
            cam.get_rgba()
            if modality == "rgb"
            else cam.get_current_frame().get(modality_map[modality])
        )

        if data is None:
            return error_result(
                f"Camera at '{prim_path}' returned no data for modality '{modality}'.",
                error_code=ErrorCodes.SENSOR_READ_FAILED,
                suggestions=["Ensure the camera is initialized and simulation has stepped"],
            )

        arr = np.array(data)
        h, w = arr.shape[:2]

        if h <= _CAMERA_INLINE_MAX and w <= _CAMERA_INLINE_MAX:
            encoded = base64.b64encode(arr.tobytes()).decode("ascii")
            _logger.info(f"read_camera inline: {prim_path} {modality} {w}x{h}")
            return success_result(
                {
                    "prim_path": prim_path,
                    "modality": modality,
                    "width": w,
                    "height": h,
                    "dtype": str(arr.dtype),
                    "encoding": "base64",
                    "data": encoded,
                }
            )
        else:
            with tempfile.NamedTemporaryFile(suffix=".npy", delete=False) as f:
                np.save(f, arr)
                tmp_path = f.name
            _logger.info(f"read_camera to file: {prim_path} {modality} {w}x{h} -> {tmp_path}")
            return success_result(
                {
                    "prim_path": prim_path,
                    "modality": modality,
                    "width": w,
                    "height": h,
                    "dtype": str(arr.dtype),
                    "encoding": "file",
                    "file_path": tmp_path,
                }
            )

    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except Exception as e:
        _logger.exception("read_camera failed", error=str(e))
        return error_result(f"Failed to read camera: {e}", error_code=ErrorCodes.SENSOR_READ_FAILED)


def attach_lidar(prim_path: str, config: str = "Example_Rotary") -> OperationResult:
    """
    Attach an RTX lidar sensor at the given prim path.

    Args:
        prim_path: Stage path for the lidar (e.g. "/World/Lidar").
        config: Lidar configuration name (default "Example_Rotary").

    Returns:
        OperationResult with prim_path and config.
    """
    result = require_running()
    if isinstance(result, OperationResult):
        return result

    try:
        validate_prim_path(prim_path)
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)

    try:
        from isaacsim.sensors.rtx import LidarRtx  # noqa: PLC0415

        lidar = LidarRtx(prim_path=prim_path, config=config)
        lidar.initialize()
        _logger.info(f"attach_lidar succeeded: {prim_path} config={config}")
        return success_result({"prim_path": prim_path, "config": config})
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except Exception as e:
        _logger.exception("attach_lidar failed", error=str(e))
        return error_result(
            f"Failed to attach lidar: {e}", error_code=ErrorCodes.SENSOR_READ_FAILED
        )


def read_lidar(prim_path: str) -> OperationResult:
    """
    Read a point cloud from an attached lidar sensor.

    The full point cloud is always written to a tmp .npy file (too large for JSON).
    Summary statistics (N points, bounding box) are returned inline.

    Args:
        prim_path: Stage path of the lidar prim.

    Returns:
        OperationResult with point count, bounding box, and tmp file path.
    """
    result = require_running()
    if isinstance(result, OperationResult):
        return result

    try:
        validate_prim_path(prim_path)
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)

    try:
        import numpy as np  # noqa: PLC0415
        from isaacsim.sensors.rtx import LidarRtx  # noqa: PLC0415

        lidar = LidarRtx(prim_path=prim_path)
        lidar.initialize()
        frame = lidar.get_current_frame()
        points = frame.get("point_cloud", None)

        if points is None:
            return error_result(
                f"Lidar at '{prim_path}' returned no point cloud data.",
                error_code=ErrorCodes.SENSOR_READ_FAILED,
                suggestions=["Ensure the lidar is initialized and simulation has stepped"],
            )

        arr = np.array(points)
        n_points = len(arr)

        with tempfile.NamedTemporaryFile(suffix=".npy", delete=False) as f:
            np.save(f, arr)
            tmp_path = f.name

        bbox: dict = {}
        if n_points > 0 and arr.ndim == 2 and arr.shape[1] >= 3:
            bbox = {
                "min": arr[:, :3].min(axis=0).tolist(),
                "max": arr[:, :3].max(axis=0).tolist(),
            }

        _logger.info(f"read_lidar: {prim_path} {n_points} points -> {tmp_path}")
        return success_result(
            {
                "prim_path": prim_path,
                "n_points": n_points,
                "bounding_box": bbox,
                "file_path": tmp_path,
            }
        )

    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except Exception as e:
        _logger.exception("read_lidar failed", error=str(e))
        return error_result(f"Failed to read lidar: {e}", error_code=ErrorCodes.SENSOR_READ_FAILED)


def attach_imu(prim_path: str) -> OperationResult:
    """
    Attach a physics-based IMU sensor at the given prim path.

    Args:
        prim_path: Stage path for the IMU sensor (e.g. "/World/Robot/IMU").

    Returns:
        OperationResult with prim_path.
    """
    result = require_running()
    if isinstance(result, OperationResult):
        return result

    try:
        validate_prim_path(prim_path)
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)

    try:
        from isaacsim.sensors.physics import IMUSensor  # noqa: PLC0415

        imu = IMUSensor(prim_path=prim_path)
        imu.initialize()
        _logger.info(f"attach_imu succeeded: {prim_path}")
        return success_result({"prim_path": prim_path})
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except Exception as e:
        _logger.exception("attach_imu failed", error=str(e))
        return error_result(f"Failed to attach IMU: {e}", error_code=ErrorCodes.SENSOR_READ_FAILED)


def read_imu(prim_path: str) -> OperationResult:
    """
    Read linear acceleration, angular velocity, and orientation from an IMU.

    Args:
        prim_path: Stage path of the IMU prim.

    Returns:
        OperationResult with lin_accel [x,y,z], ang_vel [x,y,z], orientation [x,y,z,w].
    """
    result = require_running()
    if isinstance(result, OperationResult):
        return result

    try:
        validate_prim_path(prim_path)
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)

    try:
        from isaacsim.sensors.physics import IMUSensor  # noqa: PLC0415

        imu = IMUSensor(prim_path=prim_path)
        imu.initialize()
        reading = imu.get_current_frame()

        lin_accel = reading.get("lin_acc", [0.0, 0.0, 0.0])
        ang_vel = reading.get("ang_vel", [0.0, 0.0, 0.0])
        orientation = reading.get("orientation", [0.0, 0.0, 0.0, 1.0])

        # Normalize to plain Python lists
        lin_accel = [float(v) for v in lin_accel]
        ang_vel = [float(v) for v in ang_vel]
        orientation = [float(v) for v in orientation]

        _logger.info(f"read_imu succeeded: {prim_path}")
        return success_result(
            {
                "prim_path": prim_path,
                "lin_accel": lin_accel,
                "ang_vel": ang_vel,
                "orientation": orientation,
            }
        )
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except Exception as e:
        _logger.exception("read_imu failed", error=str(e))
        return error_result(f"Failed to read IMU: {e}", error_code=ErrorCodes.SENSOR_READ_FAILED)
