"""
SimulationApp lifecycle manager.

Owns the single SimulationApp instance for the process. Isaac Sim can only
boot once per process — after shutdown the process must be restarted.

Critical rules:
- NEVER import isaacsim at module top-level.
  All Isaac imports happen lazily inside method bodies.
- SimulationApp must be constructed before any other omni.* / isaacsim.* import.
- This module is safe to import without an active Isaac Sim environment.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from isaac_mcp.utils.exceptions import IsaacMCPError
from isaac_mcp.utils.logger import get_logger
from isaac_mcp.utils.operation_result import ErrorCodes

if TYPE_CHECKING:
    pass  # type-only imports allowed here

_logger = get_logger("bridge.sim_app")

_PIXI_HINT = (
    "Activate lerobot-isaac-training pixi env first: "
    "cd ~/workspaces/lerobot-isaac-training && pixi shell -e full"
)


class SimAppManager:
    """
    Singleton managing the SimulationApp lifecycle. Process-wide.

    Usage::

        mgr = SimAppManager()
        app = mgr.ensure_app(headless=True, physics_dt=1/60, rendering_dt=1/60)
        world = mgr.get_world()
        mgr.step(render=False)
        mgr.shutdown()
    """

    _instance: SimAppManager | None = None

    # Instance-level state
    _app: Any | None
    _world: Any | None
    _headless: bool | None
    _physics_dt: float | None
    _rendering_dt: float | None
    _terminal: bool  # True once shutdown() has been called

    def __new__(cls) -> SimAppManager:
        if cls._instance is None:
            obj = object.__new__(cls)
            obj._app = None
            obj._world = None
            obj._headless = None
            obj._physics_dt = None
            obj._rendering_dt = None
            obj._terminal = False
            cls._instance = obj
        return cls._instance

    # ------------------------------------------------------------------
    # Public predicates
    # ------------------------------------------------------------------

    def is_running(self) -> bool:
        """Return True if SimulationApp is alive and not in terminal state."""
        return self._app is not None and not self._terminal

    def is_terminal(self) -> bool:
        """Return True if SimulationApp was shut down (no restart in this process)."""
        return self._terminal

    # ------------------------------------------------------------------
    # Core lifecycle
    # ------------------------------------------------------------------

    def ensure_app(
        self,
        *,
        headless: bool,
        physics_dt: float,
        rendering_dt: float,
    ) -> Any:
        """
        Idempotent SimulationApp boot.

        - If already running with the same headless setting → returns existing app.
        - If already running with a different headless setting → raises
          IsaacMCPError(SIM_ALREADY_RUNNING).
        - If previously shut down → raises IsaacMCPError(SIM_LIFECYCLE_TERMINAL).
        - On first call → imports SimulationApp lazily and boots it.

        Raises:
            IsaacMCPError: SIM_LIFECYCLE_TERMINAL, SIM_ALREADY_RUNNING, SIM_IMPORT_FAILED,
                           or SIM_BOOT_FAILED.
        """
        if self._terminal:
            raise IsaacMCPError(
                message=(
                    "SimulationApp was already shut down in this process. "
                    "Restart the isaac-mcp-server process to start a new simulation."
                ),
                error_code=ErrorCodes.SIM_LIFECYCLE_TERMINAL,
                suggestions=[
                    "Restart the isaac-mcp-server process",
                    "This is an Isaac Sim limitation — SimulationApp can only run once per process",
                ],
            )

        if self._app is not None:
            if self._headless != headless:
                raise IsaacMCPError(
                    message=(
                        f"SimulationApp is already running in "
                        f"{'headless' if self._headless else 'GUI'} mode. "
                        f"Cannot switch to {'headless' if headless else 'GUI'} mode "
                        f"without restarting the server process."
                    ),
                    error_code=ErrorCodes.SIM_ALREADY_RUNNING,
                    suggestions=[
                        "Restart the isaac-mcp-server process and start with the desired headless setting",
                        f"Current mode: {'headless' if self._headless else 'GUI'}",
                    ],
                )
            # Already running with matching settings — idempotent
            _logger.debug(f"SimulationApp already running (headless={self._headless}) — reusing")
            return self._app

        # --- First boot ---
        _logger.info(
            f"Booting SimulationApp (headless={headless}, "
            f"physics_dt={physics_dt:.4f}, rendering_dt={rendering_dt:.4f})"
        )

        try:
            from isaacsim import SimulationApp  # noqa: PLC0415
        except ImportError as exc:
            raise IsaacMCPError(
                message=f"Failed to import isaacsim.SimulationApp: {exc}",
                error_code=ErrorCodes.SIM_IMPORT_FAILED,
                suggestions=[
                    _PIXI_HINT,
                    "Ensure Isaac Sim 6.0 is installed in the lerobot-isaac-training env",
                    f"Original error: {exc}",
                ],
            ) from exc

        try:
            app = SimulationApp({"headless": headless})
        except Exception as exc:
            raise IsaacMCPError(
                message=f"SimulationApp failed to boot: {exc}",
                error_code=ErrorCodes.SIM_BOOT_FAILED,
                suggestions=[
                    "Check GPU is available and CUDA drivers are up-to-date",
                    "Check that Isaac Sim license is valid",
                    f"Original error: {exc}",
                ],
            ) from exc

        self._app = app
        self._headless = headless
        self._physics_dt = physics_dt
        self._rendering_dt = rendering_dt
        _logger.info("SimulationApp booted successfully")
        return self._app

    def get_world(self) -> Any:
        """
        Return the World object, creating it lazily on first call.

        The World is constructed with the physics/rendering dt supplied at
        ensure_app() time.

        Raises:
            IsaacMCPError: SIM_NOT_RUNNING if ensure_app() has not been called.
        """
        if self._app is None or self._terminal:
            raise IsaacMCPError(
                message="SimulationApp is not running. Call isaac_sim__start first.",
                error_code=ErrorCodes.SIM_NOT_RUNNING,
                suggestions=["Call isaac_sim__start before accessing the world"],
            )

        if self._world is None:
            _logger.debug(
                f"Creating World (physics_dt={self._physics_dt:.4f}, "
                f"rendering_dt={self._rendering_dt:.4f})"
            )
            try:
                from isaacsim.core.api.world import World  # noqa: PLC0415
            except ImportError as exc:
                raise IsaacMCPError(
                    message=f"Failed to import isaacsim.core.api.world.World: {exc}",
                    error_code=ErrorCodes.SIM_IMPORT_FAILED,
                    suggestions=[_PIXI_HINT],
                ) from exc

            self._world = World(
                physics_dt=self._physics_dt,
                rendering_dt=self._rendering_dt,
            )
            _logger.info("World created")

        return self._world

    def step(self, *, render: bool = True) -> None:
        """
        Step the simulation forward by one physics tick.

        Args:
            render: Whether to render the frame.

        Raises:
            IsaacMCPError: SIM_NOT_RUNNING if app is not running.
        """
        if self._app is None or self._terminal:
            raise IsaacMCPError(
                message="SimulationApp is not running.",
                error_code=ErrorCodes.SIM_NOT_RUNNING,
                suggestions=["Call isaac_sim__start first"],
            )
        self._app.update()

    def reset(self) -> None:
        """
        Reset the world.

        Raises:
            IsaacMCPError: SIM_NOT_RUNNING if app is not running.
        """
        world = self.get_world()
        world.reset()
        _logger.debug("World reset")

    def shutdown(self) -> None:
        """
        Shut down SimulationApp and mark this manager as terminal.

        After calling this, the process must be restarted to boot a new
        SimulationApp.
        """
        if self._app is None:
            _logger.warning("shutdown() called but SimulationApp is not running — no-op")
            return

        _logger.info("Shutting down SimulationApp")
        try:
            self._app.close()
        except Exception as exc:
            _logger.warning(f"Error during SimulationApp.close(): {exc}")
        finally:
            self._terminal = True
            self._app = None
            self._world = None
            _logger.info("SimulationApp shut down; process is now in terminal state")

    @property
    def info(self) -> dict:
        """
        Return a status dict suitable for the isaac_sim__status tool response.

        Keys: running, headless, physics_dt, rendering_dt, terminal.
        """
        return {
            "running": self.is_running(),
            "headless": self._headless,
            "physics_dt": self._physics_dt,
            "rendering_dt": self._rendering_dt,
            "terminal": self._terminal,
        }


# ---------------------------------------------------------------------------
# Test helper — NOT for production use
# ---------------------------------------------------------------------------


def reset_for_testing() -> None:
    """
    Reset the SimAppManager singleton for test isolation.

    MUST only be called from test code. Resets the class-level _instance
    pointer and nullifies all cached state refs so the next SimAppManager()
    call creates a fresh instance.
    """
    if SimAppManager._instance is not None:
        inst = SimAppManager._instance
        inst._app = None
        inst._world = None
        inst._headless = None
        inst._physics_dt = None
        inst._rendering_dt = None
        inst._terminal = False
    SimAppManager._instance = None
