"""
Structured Logging for Isaac MCP.

Provides consistent logging across the MCP server with context-aware
formatting, different log levels, and optional file output.

Features:
- Structured logging with context (operation, prim, sensor, etc.)
- Multiple log levels (DEBUG, INFO, WARNING, ERROR, CRITICAL)
- JSON formatting for machine parsing
- Performance tracking (timing operations)
- Optional process-wide ring buffer for isaac_sim__get_isaac_logs
"""

import json
import logging
import sys
import time
from collections import deque
from collections.abc import Generator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

# Configure root logger:
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stderr)  # Log to stderr (stdout reserved for MCP protocol)
    ],
)

# Process-wide ring buffer — opt-in via enable_capture().
# Stores (level_name, message) tuples.
_LOG_BUFFER: deque[tuple[str, str]] = deque(maxlen=2000)
_CAPTURE_ENABLED: bool = False


def enable_capture() -> None:
    """Enable the process-wide ring buffer. Idempotent. Safe to call from tools."""
    global _CAPTURE_ENABLED  # noqa: PLW0603
    _CAPTURE_ENABLED = True


def get_log_tail(level: str = "INFO", max_lines: int = 100) -> list[str]:
    """
    Return the tail of the in-memory log buffer filtered by level.

    Args:
        level: Minimum log level to include (DEBUG, INFO, WARNING, ERROR, CRITICAL).
        max_lines: Maximum number of log lines to return.

    Returns:
        List of formatted log strings, most recent last.
    """
    level_order = {"DEBUG": 0, "INFO": 1, "WARNING": 2, "ERROR": 3, "CRITICAL": 4}
    min_level = level_order.get(level.upper(), 1)
    filtered = [msg for lvl, msg in _LOG_BUFFER if level_order.get(lvl, 0) >= min_level]
    return filtered[-max_lines:]


class _RingBufferHandler(logging.Handler):
    """Logging handler that appends to the global ring buffer."""

    def emit(self, record: logging.LogRecord) -> None:
        if _CAPTURE_ENABLED:
            try:
                msg = self.format(record)
                _LOG_BUFFER.append((record.levelname, msg))
            except Exception:
                self.handleError(record)


# Singleton ring buffer handler attached once.
_ring_handler = _RingBufferHandler()
_ring_handler.setFormatter(
    logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
)
logging.getLogger("isaac_mcp").addHandler(_ring_handler)


class IsaacMCPLogger:
    """
    Structured logger for Isaac MCP operations.

    Provides context-aware logging with optional JSON formatting.

    Example:
        >>> logger = get_logger("sim_lifecycle")
        >>> logger.info("Starting SimulationApp", headless=True)
        >>> # Output: 2026-01-01 12:00:00 - sim_lifecycle - INFO - Starting SimulationApp [headless=True]
        >>>
        >>> with logger.operation("start_sim"):
        ...     # Do work
        ...     pass
        >>> # Output: Operation 'start_sim' completed in 30.123s
    """

    def __init__(
        self,
        name: str,
        log_level: int = logging.INFO,
        json_format: bool = False,
        log_file: str | None = None,
    ):
        """
        Initialize logger.

        Args:
            name: Logger name (e.g., "sim_lifecycle", "sensor_tools")
            log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
            json_format: Use JSON formatting for structured logs
            log_file: Optional file path for log output
        """
        self.name = name
        self.logger = logging.getLogger(f"isaac_mcp.{name}")
        self.logger.setLevel(log_level)
        self.json_format = json_format

        # Add file handler if specified:
        if log_file:
            file_handler = logging.FileHandler(log_file)
            file_handler.setLevel(log_level)

            if json_format:
                file_handler.setFormatter(JSONFormatter())
            else:
                file_handler.setFormatter(
                    logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
                )

            self.logger.addHandler(file_handler)

    def _format_context(self, **context: Any) -> str:
        """Format context dictionary for logging."""
        if not context:
            return ""

        if self.json_format:
            return json.dumps(context)
        else:
            items = [f"{k}={v}" for k, v in context.items()]
            return f" [{', '.join(items)}]"

    def debug(self, message: str, **context: Any) -> None:
        """Log debug message with context."""
        ctx = self._format_context(**context)
        self.logger.debug(f"{message}{ctx}")

    def info(self, message: str, **context: Any) -> None:
        """Log info message with context."""
        ctx = self._format_context(**context)
        self.logger.info(f"{message}{ctx}")

    def warning(self, message: str, **context: Any) -> None:
        """Log warning message with context."""
        ctx = self._format_context(**context)
        self.logger.warning(f"{message}{ctx}")

    def error(self, message: str, **context: Any) -> None:
        """Log error message with context."""
        ctx = self._format_context(**context)
        self.logger.error(f"{message}{ctx}")

    def critical(self, message: str, **context: Any) -> None:
        """Log critical message with context."""
        ctx = self._format_context(**context)
        self.logger.critical(f"{message}{ctx}")

    def exception(self, message: str, exc_info: bool = True, **context: Any) -> None:
        """Log exception with stack trace and context."""
        ctx = self._format_context(**context)
        self.logger.exception(f"{message}{ctx}", exc_info=exc_info)

    @contextmanager  # type: ignore[misc]
    def operation(self, operation_name: str, **context: Any) -> Generator[None, None, None]:
        """
        Context manager for timing operations.

        Example:
            >>> with logger.operation("start_sim", headless=True):
            ...     # Do work
            ...     pass
            >>> # Logs: "Operation 'start_sim' completed in 30.123s [headless=True]"
        """
        start_time = time.time()
        self.debug(f"Starting operation '{operation_name}'", **context)

        try:
            yield
            duration = time.time() - start_time
            self.info(
                f"Operation '{operation_name}' completed",
                duration_sec=f"{duration:.3f}",
                **context,
            )

        except Exception as e:
            duration = time.time() - start_time
            self.error(
                f"Operation '{operation_name}' failed",
                error=str(e),
                duration_sec=f"{duration:.3f}",
                **context,
            )
            raise

    def log_sim_event(self, event: str, **details: Any) -> None:
        """Log simulation lifecycle event."""
        self.info(f"Simulation {event}", **details)

    def log_prim_event(self, event: str, prim_path: str, **details: Any) -> None:
        """Log prim-related event."""
        self.info(f"Prim {event}", prim_path=prim_path, **details)

    def log_sensor_event(self, event: str, sensor_path: str, **details: Any) -> None:
        """Log sensor-related event."""
        self.info(f"Sensor {event}", sensor_path=sensor_path, **details)

    def log_train_event(self, event: str, job_id: str, **details: Any) -> None:
        """Log training job event."""
        self.info(f"Training {event}", job_id=job_id, **details)


class JSONFormatter(logging.Formatter):
    """
    JSON formatter for structured logging.

    Outputs log records as JSON for easy parsing by log aggregation systems.
    """

    def format(self, record: logging.LogRecord) -> str:
        """Format log record as JSON."""
        log_data = {
            "timestamp": datetime.utcnow().isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }

        # Add exception info if present:
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)

        # Add extra context if present:
        if hasattr(record, "context"):
            log_data["context"] = record.context

        return json.dumps(log_data)


# Global logger registry:
_loggers: dict[str, IsaacMCPLogger] = {}


def get_logger(
    name: str,
    log_level: int | None = None,
    json_format: bool = False,
    log_file: str | None = None,
) -> IsaacMCPLogger:
    """
    Get or create a logger instance.

    Args:
        name: Logger name
        log_level: Optional log level (defaults to INFO)
        json_format: Use JSON formatting
        log_file: Optional log file path

    Returns:
        IsaacMCPLogger instance

    Example:
        >>> logger = get_logger("sim_lifecycle")
        >>> logger.info("SimulationApp booted", headless=True)
    """
    if name not in _loggers:
        _loggers[name] = IsaacMCPLogger(
            name=name,
            log_level=log_level or logging.INFO,
            json_format=json_format,
            log_file=log_file,
        )

    return _loggers[name]


def set_global_log_level(level: int) -> None:
    """
    Set log level for all existing loggers.

    Args:
        level: Logging level (logging.DEBUG, logging.INFO, etc.)

    Example:
        >>> set_global_log_level(logging.DEBUG)  # Enable debug logging
    """
    for logger in _loggers.values():
        logger.logger.setLevel(level)


def configure_file_logging(log_dir: str, json_format: bool = False) -> None:
    """
    Configure file logging for all loggers.

    Args:
        log_dir: Directory for log files
        json_format: Use JSON formatting

    Example:
        >>> configure_file_logging("/var/log/isaac_mcp", json_format=True)
    """
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    # Create log file with timestamp:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_path / f"isaac_mcp_{timestamp}.log"

    # Update all existing loggers:
    for logger in _loggers.values():
        file_handler = logging.FileHandler(str(log_file))

        if json_format:
            file_handler.setFormatter(JSONFormatter())
        else:
            file_handler.setFormatter(
                logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
            )

        logger.logger.addHandler(file_handler)


# Convenience function for timing code blocks:
@contextmanager  # type: ignore[misc]
def timed_operation(
    logger: IsaacMCPLogger, operation_name: str, **context: Any
) -> Generator[None, None, None]:
    """
    Convenience context manager for timing operations.

    Args:
        logger: Logger instance
        operation_name: Name of the operation
        **context: Additional context to log

    Example:
        >>> logger = get_logger("sim_lifecycle")
        >>> with timed_operation(logger, "start_sim", headless=True):
        ...     # Do work
        ...     pass
    """
    with logger.operation(operation_name, **context):
        yield
