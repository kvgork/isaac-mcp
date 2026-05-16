"""
Unit tests for OperationResult and ErrorCodes.

Covers: happy-path success, error-path, JSON round-trip, error codes presence.
"""

from isaac_mcp.utils.operation_result import (
    ErrorCodes,
    OperationResult,
    error_result,
    invalid_parameter_error,
    operation_timeout_error,
    success_result,
)


class TestOperationResult:
    def test_success_result_sets_success_true(self):
        result = success_result(data={"prim_path": "/World/Robot"})
        assert result.success is True
        assert result.data == {"prim_path": "/World/Robot"}
        assert result.error is None
        assert result.error_code is None

    def test_error_result_sets_success_false(self):
        result = error_result(
            error="Sim not running",
            error_code=ErrorCodes.SIM_NOT_RUNNING,
            suggestions=["Call isaac_sim__start first"],
        )
        assert result.success is False
        assert result.error == "Sim not running"
        assert result.error_code == ErrorCodes.SIM_NOT_RUNNING
        assert "Call isaac_sim__start first" in result.suggestions  # type: ignore[operator]

    def test_success_result_with_metadata(self):
        result = success_result(data={"x": 1}, metadata={"duration_ms": 5})
        assert result.metadata == {"duration_ms": 5}

    def test_error_result_default_suggestions_is_empty_list(self):
        result = error_result(error="fail", error_code=ErrorCodes.UNKNOWN_ERROR)
        assert result.suggestions == []

    def test_to_dict_and_from_dict_roundtrip(self):
        original = success_result(data={"value": 42})
        d = original.to_dict()
        restored = OperationResult.from_dict(d)
        assert restored.success == original.success
        assert restored.data == original.data

    def test_to_json_and_from_json_roundtrip(self):
        original = error_result(
            error="timeout",
            error_code=ErrorCodes.OPERATION_TIMEOUT,
            suggestions=["retry"],
        )
        json_str = original.to_json()
        restored = OperationResult.from_json(json_str)
        assert restored.success is False
        assert restored.error_code == ErrorCodes.OPERATION_TIMEOUT
        assert restored.suggestions == ["retry"]

    def test_str_representation_success(self):
        result = success_result(data={"k": "v"})
        s = str(result)
        assert "success=True" in s

    def test_str_representation_error(self):
        result = error_result(error="bad", error_code="X")
        s = str(result)
        assert "success=False" in s
        assert "bad" in s


class TestHelperFunctions:
    def test_invalid_parameter_error_contains_param_name(self):
        result = invalid_parameter_error("timeout", -1, "positive float")
        assert result.success is False
        assert result.error_code == ErrorCodes.INVALID_PARAMETER
        assert "timeout" in result.error  # type: ignore[operator]

    def test_operation_timeout_error_contains_operation(self):
        result = operation_timeout_error("start_sim", 30.0)
        assert result.success is False
        assert result.error_code == ErrorCodes.OPERATION_TIMEOUT
        assert "start_sim" in result.error  # type: ignore[operator]
        assert "30" in result.error  # type: ignore[operator]


class TestErrorCodes:
    def test_all_isaac_sim_lifecycle_codes_present(self):
        assert ErrorCodes.SIM_NOT_RUNNING == "SIM_NOT_RUNNING"
        assert ErrorCodes.SIM_ALREADY_RUNNING == "SIM_ALREADY_RUNNING"
        assert ErrorCodes.SIM_LIFECYCLE_TERMINAL == "SIM_LIFECYCLE_TERMINAL"
        assert ErrorCodes.SIM_IMPORT_FAILED == "SIM_IMPORT_FAILED"
        assert ErrorCodes.SIM_BOOT_FAILED == "SIM_BOOT_FAILED"

    def test_all_prim_codes_present(self):
        assert ErrorCodes.PRIM_NOT_FOUND == "PRIM_NOT_FOUND"
        assert ErrorCodes.PRIM_ALREADY_EXISTS == "PRIM_ALREADY_EXISTS"
        assert ErrorCodes.USD_LOAD_FAILED == "USD_LOAD_FAILED"
        assert ErrorCodes.INVALID_PRIM_PATH == "INVALID_PRIM_PATH"

    def test_all_sensor_codes_present(self):
        assert ErrorCodes.SENSOR_NOT_FOUND == "SENSOR_NOT_FOUND"
        assert ErrorCodes.SENSOR_TYPE_INVALID == "SENSOR_TYPE_INVALID"
        assert ErrorCodes.SENSOR_READ_FAILED == "SENSOR_READ_FAILED"

    def test_all_lab_codes_present(self):
        assert ErrorCodes.LAB_IMPORT_FAILED == "LAB_IMPORT_FAILED"
        assert ErrorCodes.TASK_NOT_FOUND == "TASK_NOT_FOUND"
        assert ErrorCodes.ENV_INSTANTIATE_FAILED == "ENV_INSTANTIATE_FAILED"
        assert ErrorCodes.TRAIN_PROC_FAILED == "TRAIN_PROC_FAILED"
        assert ErrorCodes.TRAIN_PROC_NOT_FOUND == "TRAIN_PROC_NOT_FOUND"
        assert ErrorCodes.TB_LOG_NOT_FOUND == "TB_LOG_NOT_FOUND"

    def test_runtime_and_general_codes_present(self):
        assert ErrorCodes.RUNTIME_LOCKED == "RUNTIME_LOCKED"
        assert ErrorCodes.INVALID_PARAMETER == "INVALID_PARAMETER"
        assert ErrorCodes.OPERATION_TIMEOUT == "OPERATION_TIMEOUT"
        assert ErrorCodes.UNKNOWN_ERROR == "UNKNOWN_ERROR"
