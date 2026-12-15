#!/usr/bin/env python
# ===================================================================
# Purpose:      Helper utilities for RunState management.
#               Provides decorators and context managers for cleaner state tracking.
# Author:       Fabian Eisenstein
# Created:      2026/02/28
# Revision:     v1.4
# Last Change:  2026/03/06: removed CachedLoader (cache removed from RunState),
#                            fixed getStatus rename, improved ensureStepCompleted
# ===================================================================

from functools import wraps
from contextlib import contextmanager
from typing import Callable, Any
from SPACEtomo.modules.state import RunState, Step, StepStatus
from SPACEtomo.modules.utils import log


def trackStep(step: Step, allow_skip: bool = True):
    """
    Decorator that automatically tracks a step's execution with state management.

    The decorated function MUST have ``grid_state: RunState`` as its first
    positional argument or as a keyword argument named ``grid_state``.

    Behavior:
      - If allow_skip=True and the step is already completed, the function is
        skipped and returns None.
      - Marks the step as IN_PROGRESS before calling the function.
      - Marks as COMPLETED on normal return, or FAILED on exception.

    Example::

        @trackStep(Step.WG_MAP)
        def collectWGMap(grid_state: RunState, microscope, imaging_params, WG_model):
            wg_nav_id = microscope.collectFullMontage(imaging_params, WG_model)
            return wg_nav_id

        # Calling this will skip if WG_MAP is already completed:
        wg_nav_id = collectWGMap(grid_state, microscope, imaging_params, WG_model)
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            grid_state = None
            if args and isinstance(args[0], RunState):
                grid_state = args[0]
            elif "grid_state" in kwargs:
                grid_state = kwargs["grid_state"]

            if grid_state is None:
                raise ValueError(
                    f"@trackStep requires grid_state as the first argument on {func.__name__}"
                )

            if allow_skip and grid_state.isCompleted(step):
                log(f"Step {step.value} already completed, skipping {func.__name__}")
                return None

            grid_state.markInProgress(step)
            try:
                result = func(*args, **kwargs)
                grid_state.markCompleted(step)
                return result
            except Exception as e:
                grid_state.markFailed(step, f"{func.__name__} failed: {str(e)}")
                raise

        return wrapper
    return decorator


@contextmanager
def stepContext(grid_state: RunState, step: Step, allow_skip: bool = True):
    """
    Context manager for tracking a step's execution.

    Yields ``True`` if the step was skipped (already completed), ``False`` if
    executing. On normal exit from the ``with`` block, marks the step as
    completed. On exception, marks it as failed and re-raises.

    Example::

        with stepContext(grid_state, Step.WG_MAP) as skipped:
            if skipped:
                pass  # already done, nothing to do
            else:
                wg_nav_id = microscope.collectFullMontage(imaging_params, WG_model)
                # state automatically marked completed on exit
    """
    if allow_skip and grid_state.isCompleted(step):
        log(f"Step {step.value} already completed, skipping")
        yield True
    else:
        grid_state.markInProgress(step)
        try:
            yield False
            grid_state.markCompleted(step)
        except Exception as e:
            grid_state.markFailed(step, str(e))
            raise


class StepGuard:
    """
    Guard for conditional step execution based on current status.

    Reads the step status once at construction so callers can branch cleanly
    without querying the state object multiple times.

    Example::

        guard = StepGuard(grid_state, Step.WG_MAP)

        if guard.shouldExecute():
            # First attempt — step was never started
            ...
        elif guard.shouldRetry():
            # Previous run was interrupted (IN_PROGRESS) or explicitly failed
            ...
        else:
            # Already completed, skip
            ...
    """

    def __init__(self, grid_state: RunState, step: Step):
        self.grid_state = grid_state
        self.step = step
        self.status = grid_state.getStatus(step)

    def shouldExecute(self) -> bool:
        """Step has never been attempted."""
        return self.status == StepStatus.NOT_STARTED

    def shouldRetry(self) -> bool:
        """Step was interrupted (IN_PROGRESS after crash) or failed and should be retried."""
        return self.status in [StepStatus.IN_PROGRESS, StepStatus.FAILED]

    def isCompleted(self) -> bool:
        """Step has been successfully completed."""
        return self.status == StepStatus.COMPLETED

    def wasFailed(self) -> bool:
        """Step ran but ended in an explicit failure."""
        return self.status == StepStatus.FAILED


def ensureStepCompleted(
    grid_state: RunState,
    step: Step,
    execution_func: Callable[[], Any],
    retry_on_failure: bool = False,
) -> Any:
    """
    Execute a step only if it has not been successfully completed yet.

    - Already COMPLETED: skipped, returns None.
    - IN_PROGRESS (interrupted/crashed): always retried.
    - FAILED: retried only if ``retry_on_failure=True``, otherwise skipped.
    - NOT_STARTED: executed normally.

    Handles all state transitions automatically.

    Args:
        grid_state:        The run state to track against.
        step:              The step to check and execute.
        execution_func:    Callable that performs the step work (no arguments).
        retry_on_failure:  If True, re-execute even if a previous attempt failed.

    Returns:
        Result from execution_func, or None if skipped.

    Example::

        ensureStepCompleted(
            grid_state,
            Step.WG_MAP,
            lambda: microscope.collectFullMontage(imaging_params, WG_model),
        )
    """
    if grid_state.isCompleted(step):
        log(f"Step {step.value} already completed, skipping")
        return None

    status = grid_state.getStatus(step)
    if status == StepStatus.FAILED and not retry_on_failure:
        log(f"Step {step.value} previously failed, skipping (pass retry_on_failure=True to retry)")
        return None

    # Execute: covers NOT_STARTED, IN_PROGRESS (crash recovery), and FAILED with retry
    grid_state.markInProgress(step)
    try:
        result = execution_func()
        grid_state.markCompleted(step)
        return result
    except Exception as e:
        grid_state.markFailed(step, str(e))
        raise
