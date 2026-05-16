"""
Custom exceptions for Isaac MCP.

Provides structured exception types with error codes and suggestions
for agent-friendly error reporting.
"""


class IsaacMCPError(Exception):
    """
    Base exception for all Isaac MCP errors.

    Attributes:
        message: Human-readable error description.
        error_code: Machine-readable error code (see ErrorCodes).
        suggestions: List of suggested remediation steps.

    Example:
        >>> raise IsaacMCPError(
        ...     message="Simulation is not running",
        ...     error_code="SIM_NOT_RUNNING",
        ...     suggestions=["Call isaac_sim__start first"],
        ... )
    """

    def __init__(
        self,
        message: str,
        error_code: str = "UNKNOWN_ERROR",
        suggestions: list[str] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.suggestions = suggestions or []

    def __str__(self) -> str:
        return f"IsaacMCPError({self.error_code}): {self.message}"

    def __repr__(self) -> str:
        return (
            f"IsaacMCPError(message={self.message!r}, "
            f"error_code={self.error_code!r}, "
            f"suggestions={self.suggestions!r})"
        )
