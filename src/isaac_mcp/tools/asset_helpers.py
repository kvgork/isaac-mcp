"""
Asset management tools (Phase 4b).

Covers: import_urdf, search_usd, generate_3d.

All heavy imports (omni.importer.urdf, etc.) are lazy.
Security notes:
- import_urdf: urdf_path validated against home/$ISAAC_ASSETS_ROOT/tmp allowlist.
- search_usd: walk depth capped at 5; omniverse:// asset_root rejected (M1).
- generate_3d: blocked unless ISAAC_MCP_GEN3D_ENDPOINT env var is set;
               tmp file unlinked on error (M2).
"""

from __future__ import annotations

import os

from isaac_mcp.tools._bridge_helper import require_running
from isaac_mcp.utils.exceptions import IsaacMCPError
from isaac_mcp.utils.logger import get_logger
from isaac_mcp.utils.operation_result import (
    ErrorCodes,
    OperationResult,
    error_result,
    success_result,
)
from isaac_mcp.utils.validators import validate_prim_path, validate_safe_file_path, validate_vec3

_logger = get_logger("tools.asset_helpers")

_MAX_SEARCH_DEPTH = 5
_MAX_SEARCH_RESULTS = 100


def import_urdf(
    urdf_path: str,
    dest_prim_path: str,
    fix_base: bool = True,
    merge_fixed_joints: bool = False,
) -> OperationResult:
    """
    Import a URDF file onto the stage using omni.importer.urdf.

    Args:
        urdf_path: Absolute path to the URDF file. Must be under $HOME, /tmp,
                   or $ISAAC_ASSETS_ROOT.
        dest_prim_path: Stage prim path for the imported robot.
        fix_base: Whether to fix the base link (default True).
        merge_fixed_joints: Whether to merge fixed joints. NOTE: This option is
                            documented as broken in Isaac Sim 5.1 and restored
                            in Isaac Lab v2.3.1. Use with caution.

    Returns:
        OperationResult with dest_prim_path and import settings.
    """
    result = require_running()
    if isinstance(result, OperationResult):
        return result

    try:
        validate_safe_file_path(urdf_path, "urdf_path")
        validate_prim_path(dest_prim_path)
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)

    # Verify file exists
    if not os.path.isfile(urdf_path):
        return error_result(
            f"URDF file not found: '{urdf_path}'",
            error_code=ErrorCodes.URDF_IMPORT_FAILED,
            suggestions=[
                "Check that the URDF file exists at the given path",
                "Use an absolute path",
            ],
        )

    try:
        from omni.importer.urdf import _urdf  # noqa: PLC0415

        import_config = _urdf.ImportConfig()
        import_config.fix_base = fix_base
        import_config.merge_fixed_joints = merge_fixed_joints
        import_config.dest_path = dest_prim_path

        result_path = _urdf.import_robot(
            urdf_path,
            import_config,
        )

        _logger.info(f"import_urdf succeeded: {urdf_path} -> {dest_prim_path}")
        return success_result(
            {
                "urdf_path": urdf_path,
                "dest_prim_path": dest_prim_path,
                "result_path": result_path,
                "fix_base": fix_base,
                "merge_fixed_joints": merge_fixed_joints,
            }
        )

    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except ImportError as e:
        return error_result(
            f"omni.importer.urdf is not available: {e}",
            error_code=ErrorCodes.URDF_IMPORT_FAILED,
            suggestions=[
                "Ensure Isaac Sim is running with the URDF importer extension enabled",
                "Extension name: omni.importer.urdf",
            ],
        )
    except Exception as e:
        _logger.exception("import_urdf failed", error=str(e))
        return error_result(f"Failed to import URDF: {e}", error_code=ErrorCodes.URDF_IMPORT_FAILED)


def search_usd(
    query: str,
    asset_root: str | None = None,
    max_results: int = 25,
) -> OperationResult:
    """
    Search for USD files by name substring in the assets root.

    Walks up to 5 directory levels deep. Returns up to max_results matches.

    If asset_root is None, resolves via Isaac Sim's get_assets_root_path().
    If the resolved root is an omniverse:// URL, returns an error — local
    filesystem walk does not support Omniverse Nucleus paths (M1 fix).

    Args:
        query: Case-insensitive substring to search for in USD file basenames.
        asset_root: Root directory to search (default: Isaac Sim assets root).
                    Must be a local absolute path; omniverse:// URLs are rejected.
        max_results: Maximum number of results to return (default 25, max 100).

    Returns:
        OperationResult with list of {name, usd_path, size_bytes} dicts.
    """
    result = require_running()
    if isinstance(result, OperationResult):
        return result

    if not query:
        return error_result(
            "query must not be empty.",
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=["Provide a search string, e.g. 'franka' or 'warehouse'"],
        )

    max_results = min(int(max_results), _MAX_SEARCH_RESULTS)

    # Resolve asset root
    if asset_root is None:
        try:
            from isaacsim.storage.native import get_assets_root_path  # noqa: PLC0415

            asset_root = get_assets_root_path()
        except Exception as e:
            return error_result(
                f"Could not determine asset root: {e}",
                error_code=ErrorCodes.UNKNOWN_ERROR,
                suggestions=["Provide asset_root explicitly"],
            )

        # M1: if the resolved root is an omniverse:// URL, reject it —
        # os.path.isdir does not handle Nucleus URLs and would silently fail.
        if asset_root and asset_root.startswith("omniverse://"):
            return error_result(
                "search_usd does not support omniverse:// URLs in v0.1.0; "
                "pass asset_root with an absolute local path",
                error_code=ErrorCodes.INVALID_PARAMETER,
                suggestions=[
                    "Provide an explicit local asset_root, e.g. asset_root='/home/user/assets'",
                    "Mount the Nucleus cache locally if you need to search remote assets",
                ],
            )
    else:
        # M1: explicitly-provided omniverse:// root also rejected.
        if asset_root.startswith("omniverse://"):
            return error_result(
                "search_usd does not support omniverse:// URLs in v0.1.0; "
                "pass asset_root with an absolute local path",
                error_code=ErrorCodes.INVALID_PARAMETER,
                suggestions=[
                    "Provide an absolute local path for asset_root",
                    "Mount the Nucleus cache locally if you need to search remote assets",
                ],
            )
        # Validate provided root
        try:
            validate_safe_file_path(asset_root, "asset_root")
        except IsaacMCPError as e:
            return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)

    if not os.path.isdir(asset_root):
        return error_result(
            f"Asset root directory not found: '{asset_root}'",
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=["Check that the asset root path exists and is a directory"],
        )

    query_lower = query.lower()
    matches: list[dict] = []

    def _walk(dirpath: str, depth: int) -> None:
        if depth > _MAX_SEARCH_DEPTH or len(matches) >= max_results:
            return
        try:
            with os.scandir(dirpath) as it:
                for entry in it:
                    if len(matches) >= max_results:
                        break
                    if entry.is_file(follow_symlinks=False):
                        name = entry.name
                        if (
                            name.endswith(".usd")
                            or name.endswith(".usda")
                            or name.endswith(".usdc")
                        ):
                            if query_lower in name.lower():
                                try:
                                    size = entry.stat().st_size
                                except OSError:
                                    size = -1
                                matches.append(
                                    {
                                        "name": name,
                                        "usd_path": entry.path,
                                        "size_bytes": size,
                                    }
                                )
                    elif entry.is_dir(follow_symlinks=False):
                        _walk(entry.path, depth + 1)
        except PermissionError:
            pass

    _walk(asset_root, 0)

    _logger.info(f"search_usd query='{query}' found {len(matches)} results")
    return success_result(
        {
            "query": query,
            "asset_root": asset_root,
            "results": matches,
            "count": len(matches),
            "max_depth": _MAX_SEARCH_DEPTH,
        }
    )


def generate_3d(
    text_prompt: str | None = None,
    image_url: str | None = None,
    dest_prim_path: str = "/World/Generated",
    position: list[float] | None = None,
    scale: list[float] | None = None,
) -> OperationResult:
    """
    Generate a 3D asset from a text prompt or image URL (STUB).

    This tool requires the ISAAC_MCP_GEN3D_ENDPOINT environment variable to be set.
    Without it, the tool returns an error with configuration instructions.

    If the endpoint is configured, it POSTs to the URL with the prompt/image
    and downloads the returned USD file.

    The temporary file is always cleaned up on error (M2 fix).

    Args:
        text_prompt: Text description for 3D generation.
        image_url: URL to an image for image-to-3D generation.
        dest_prim_path: Stage prim path for the generated asset.
        position: Optional [x, y, z] position.
        scale: Optional [x, y, z] scale.

    Returns:
        OperationResult with generated asset info or configuration error.
    """
    result = require_running()
    if isinstance(result, OperationResult):
        return result

    endpoint = os.environ.get("ISAAC_MCP_GEN3D_ENDPOINT", "")

    if not endpoint:
        return error_result(
            "3D generation is not configured. Set the ISAAC_MCP_GEN3D_ENDPOINT environment variable.",
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=[
                "Set ISAAC_MCP_GEN3D_ENDPOINT to your 3D generation service URL",
                "Example: export ISAAC_MCP_GEN3D_ENDPOINT=http://localhost:8080/generate",
                "This feature requires an external 3D generation service (not included)",
            ],
        )

    if not text_prompt and not image_url:
        return error_result(
            "Either text_prompt or image_url must be provided.",
            error_code=ErrorCodes.INVALID_PARAMETER,
            suggestions=["Provide text_prompt or image_url for 3D generation"],
        )

    try:
        validate_prim_path(dest_prim_path)
        if position is not None:
            validate_vec3(position, "position")
        if scale is not None:
            validate_vec3(scale, "scale")
    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)

    try:
        import json as _json  # noqa: PLC0415
        import tempfile  # noqa: PLC0415
        import urllib.request  # noqa: PLC0415

        payload = {
            "text_prompt": text_prompt,
            "image_url": image_url,
        }
        payload_bytes = _json.dumps(payload).encode("utf-8")

        req = urllib.request.Request(
            endpoint,
            data=payload_bytes,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        with urllib.request.urlopen(req, timeout=120) as resp:  # noqa: S310
            if resp.status != 200:
                return error_result(
                    f"3D generation endpoint returned status {resp.status}.",
                    error_code=ErrorCodes.UNKNOWN_ERROR,
                    suggestions=["Check the endpoint URL and service status"],
                )
            usd_bytes = resp.read()

        # M2: Save to temp file and load onto stage; always unlink on error.
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".usd", delete=False) as tmp:
                tmp.write(usd_bytes)
                tmp_path = tmp.name

            from isaacsim.core.utils.stage import add_reference_to_stage  # noqa: PLC0415

            add_reference_to_stage(usd_path=tmp_path, prim_path=dest_prim_path)
        except Exception:
            # Clean up the tmp file if anything went wrong after creation.
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
            raise

        _logger.info(f"generate_3d succeeded: {dest_prim_path}")
        return success_result(
            {
                "dest_prim_path": dest_prim_path,
                "source": "text_prompt" if text_prompt else "image_url",
                "endpoint": endpoint,
                "tmp_usd_path": tmp_path,
            }
        )

    except IsaacMCPError as e:
        return error_result(e.message, error_code=e.error_code, suggestions=e.suggestions)
    except Exception as e:
        _logger.exception("generate_3d failed", error=str(e))
        return error_result(
            f"Failed to generate 3D asset: {e}", error_code=ErrorCodes.UNKNOWN_ERROR
        )
