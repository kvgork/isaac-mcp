"""
Operation Result Pattern for Agent-Friendly Responses.

Provides standardized response format with helpful error messages,
suggestions, and example fixes - making it easy for AI agents to
understand and recover from errors.

Based on: claude/skills/*/operations.py pattern
"""

import json
from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class OperationResult:
    """
    Standardized operation result for agent-friendly responses.

    This pattern ensures consistent error handling and provides
    agents with actionable suggestions when operations fail.

    Attributes:
        success: Whether the operation succeeded
        data: Operation result data (if successful)
        error: Human-readable error message (if failed)
        error_code: Machine-readable error code (if failed)
        suggestions: List of suggested actions to fix the error
        example_fix: Example code showing how to fix the issue
        metadata: Additional operation metadata

    Example:
        >>> # Success case:
        >>> result = OperationResult(
        ...     success=True,
        ...     data={"prim_path": "/World/Robot", "position": [0, 0, 0]}
        ... )

        >>> # Error case with helpful suggestions:
        >>> result = OperationResult(
        ...     success=False,
        ...     error="Simulation is not running",
        ...     error_code="SIM_NOT_RUNNING",
        ...     suggestions=[
        ...         "Call isaac_sim__start first",
        ...         "Check that SimulationApp booted successfully",
        ...     ],
        ...     example_fix='isaac_sim__start(headless=True)'
        ... )
    """

    success: bool
    data: dict[str, Any] | None = None
    error: str | None = None
    error_code: str | None = None
    suggestions: list[str] | None = None
    example_fix: str | None = None
    metadata: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)

    def to_json(self, indent: int | None = None) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OperationResult":
        """Create from dictionary."""
        return cls(**data)

    @classmethod
    def from_json(cls, json_str: str) -> "OperationResult":
        """Create from JSON string."""
        data = json.loads(json_str)
        return cls.from_dict(data)

    def __str__(self) -> str:
        """String representation."""
        if self.success:
            return f"OperationResult(success=True, data={self.data})"
        else:
            return f"OperationResult(success=False, error='{self.error}', code={self.error_code})"


class ErrorCodes:
    """Standard error codes for Isaac MCP operations."""

    # SimulationApp lifecycle
    SIM_NOT_RUNNING = "SIM_NOT_RUNNING"
    SIM_ALREADY_RUNNING = "SIM_ALREADY_RUNNING"
    SIM_LIFECYCLE_TERMINAL = "SIM_LIFECYCLE_TERMINAL"  # SimulationApp closed; must restart process
    SIM_IMPORT_FAILED = "SIM_IMPORT_FAILED"  # isaacsim not importable
    SIM_BOOT_FAILED = "SIM_BOOT_FAILED"

    # Stage / scene
    PRIM_NOT_FOUND = "PRIM_NOT_FOUND"
    PRIM_ALREADY_EXISTS = "PRIM_ALREADY_EXISTS"
    USD_LOAD_FAILED = "USD_LOAD_FAILED"
    INVALID_PRIM_PATH = "INVALID_PRIM_PATH"

    # Sensors
    SENSOR_NOT_FOUND = "SENSOR_NOT_FOUND"
    SENSOR_TYPE_INVALID = "SENSOR_TYPE_INVALID"
    SENSOR_READ_FAILED = "SENSOR_READ_FAILED"

    # Isaac Lab
    LAB_IMPORT_FAILED = "LAB_IMPORT_FAILED"
    TASK_NOT_FOUND = "TASK_NOT_FOUND"
    ENV_INSTANTIATE_FAILED = "ENV_INSTANTIATE_FAILED"
    TRAIN_PROC_FAILED = "TRAIN_PROC_FAILED"
    TRAIN_PROC_NOT_FOUND = "TRAIN_PROC_NOT_FOUND"
    TB_LOG_NOT_FOUND = "TB_LOG_NOT_FOUND"

    # Runtime mutex
    RUNTIME_LOCKED = "RUNTIME_LOCKED"  # train.py owns Isaac Sim, in-process tools blocked

    # Phase 4b: new error codes
    LIGHT_TYPE_INVALID = "LIGHT_TYPE_INVALID"
    MATERIAL_TYPE_INVALID = "MATERIAL_TYPE_INVALID"
    ROBOT_TYPE_INVALID = "ROBOT_TYPE_INVALID"
    URDF_IMPORT_FAILED = "URDF_IMPORT_FAILED"
    GRAPH_INVALID = "GRAPH_INVALID"
    JOINT_DIM_MISMATCH = "JOINT_DIM_MISMATCH"
    PHYSICS_PARAMS_INVALID = "PHYSICS_PARAMS_INVALID"

    # General
    INVALID_PARAMETER = "INVALID_PARAMETER"
    OPERATION_TIMEOUT = "OPERATION_TIMEOUT"
    UNKNOWN_ERROR = "UNKNOWN_ERROR"


def success_result(data: dict[str, Any], metadata: dict[str, Any] | None = None) -> OperationResult:
    """
    Create a success result.

    Args:
        data: Operation result data
        metadata: Optional metadata

    Returns:
        OperationResult with success=True
    """
    return OperationResult(success=True, data=data, metadata=metadata)


def error_result(
    error: str,
    error_code: str,
    suggestions: list[str] | None = None,
    example_fix: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> OperationResult:
    """
    Create an error result with helpful suggestions.

    Args:
        error: Human-readable error message
        error_code: Machine-readable error code
        suggestions: List of suggested fixes
        example_fix: Example code to fix the issue
        metadata: Optional metadata

    Returns:
        OperationResult with success=False
    """
    return OperationResult(
        success=False,
        error=error,
        error_code=error_code,
        suggestions=suggestions or [],
        example_fix=example_fix,
        metadata=metadata,
    )


def invalid_parameter_error(param_name: str, param_value: Any, expected: str) -> OperationResult:
    """Create error result for invalid parameter."""
    return error_result(
        error=f"Invalid parameter '{param_name}': got {param_value}, expected {expected}",
        error_code=ErrorCodes.INVALID_PARAMETER,
        suggestions=[
            f"Check {param_name} value",
            f"Expected: {expected}",
            "See function documentation for valid values",
        ],
        example_fix=f"# Correct usage:\n# {param_name}={expected}",
    )


def operation_timeout_error(operation: str, timeout: float) -> OperationResult:
    """Create error result for operation timeout."""
    return error_result(
        error=f"Operation '{operation}' timed out after {timeout}s",
        error_code=ErrorCodes.OPERATION_TIMEOUT,
        suggestions=[
            f"Increase timeout (current: {timeout}s)",
            "Check Isaac Sim is responsive",
            "Check system resources (CPU, memory, GPU)",
        ],
        example_fix=f"# Increase timeout:\n# {operation}(timeout={timeout * 2})",
    )
