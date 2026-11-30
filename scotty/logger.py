# -*- coding: utf-8 -*-
# Copyright 2018 - 2023, Valerian Hall-Chen and the Scotty contributors
# SPDX-License-Identifier: GPL-3.0

from functools import wraps
import logging
import matplotlib
import numpy as np
import pathlib
import time
from typing import Any, Callable, Optional, Tuple, Union, ParamSpec, TypeVar

# Attribute set on the handlers `config_logger` adds, so that the next run
# removes those and leaves the user's own
_SCOTTY_HANDLER = "_scotty_handler"

# The logger every Scotty module logs under (`scotty.<module>`): runs attach
# their handlers and level here, not on the root logger
SCOTTY_LOGGER_NAME = "scotty"

_valid_log_level_dict = {
    "debug": 10,
    "info": 20,
    "warning": 30,
    "error": 40,
    "critical": 50,
}


# from https://stackoverflow.com/a/35804945/1691778
def _add_log_level(levelname, levelvalue):
    levelname = levelname.lower()
    if hasattr(logging, levelname) or hasattr(logging.getLoggerClass(), levelname):
        log = logging.getLogger(SCOTTY_LOGGER_NAME)
        log.debug(f"{levelname} is already an existing log level. Skipping this step")
    else:

        def _log_for_level(self, msg, *args, **kwargs):
            if self.isEnabledFor(levelvalue):
                self._log(levelvalue, msg, args, **kwargs)

        def _log_to_root(msg, *args, **kwargs):
            logging.log(levelvalue, msg, *args, **kwargs)

        logging.addLevelName(levelvalue, levelname)
        setattr(logging, levelname, levelvalue)
        setattr(logging.getLoggerClass(), levelname, _log_for_level)
        setattr(logging, levelname, _log_to_root)

        _valid_log_level_dict[levelname] = levelvalue


# Register "trace" (level 5) on import, not only in config_logger: modules
# call log.trace, so scotty functions used without beam_me_up (scripts,
# tests run on their own) would otherwise fail with AttributeError
_add_log_level("trace", 5)


def _validate_log_level(log_level: Union[str, int], log_location: str) -> int:

    if isinstance(log_level, str):
        log_level = log_level.lower()
        if log_level in _valid_log_level_dict:
            log_level = _valid_log_level_dict[log_level]
        else:
            print(
                f"`{log_location}_log_level` must be one of {_valid_log_level_dict.keys()} or {_valid_log_level_dict.values()}, but got `{log_level}`"
            )
            print(f"Setting `{log_location}_log_level` to `info` (20)")
            log_level = 20

    _key = min(_valid_log_level_dict, key=lambda k: _valid_log_level_dict[k])
    _val = _valid_log_level_dict[_key]
    if log_location == "console" and log_level <= _val:
        print(
            f"Setting `{log_location}_log_level` to a level lower than {_key} or {_val} is not allowed"
        )
        print(f"Setting `{log_location}_log_level` to `info` (20)")
        log_level = 20

    return log_level


def config_logger(
    console_log_level: Union[str, int],
    file_log_level: Optional[Union[str, int]],
    output_path: pathlib.Path,
    output_filename_suffix: str,
):
    r"""Set up the ``"scotty"`` logger for a run: messages at
    ``console_log_level`` and above go to the console, and, if
    ``file_log_level`` is given, those at that level and above go to
    ``output_path / f"scotty_log{output_filename_suffix}.log"`` (appended to).
    It also adds the level ``"trace"`` (5), below ``"debug"``.

    Handlers that an earlier run added are removed. The root logger is not
    touched: its handlers and level stay as the user (or a notebook, or
    pytest) set them. Scotty's messages still propagate to the root logger,
    so a handler the user put there receives them too; to stop that, set
    ``logging.getLogger("scotty").propagate = False``."""
    log = logging.getLogger(SCOTTY_LOGGER_NAME)

    # Remove only the handlers an earlier run added, which carry
    # `_SCOTTY_HANDLER` (#205, B17)
    ours = [h for h in log.handlers if getattr(h, _SCOTTY_HANDLER, False)]
    for handler in ours:
        log.removeHandler(handler)
        handler.close()

    log_message_format = logging.Formatter(
        "%(levelname)8s  >  %(funcName)s()  >  %(filename)s:%(lineno)-4s  >  %(message)s"
    )

    # Adding an additional log level 'trace' (to deal with
    # logging specific variable states during calculations
    # -- i.e. error tracing -- mostly from the Hamiltonian and
    # derivative calculations which would otherwise be
    # too lengthy and laggy to display in the main terminal)
    _add_log_level("trace", 5)

    # Create console handler (print logs to console)
    console_log_level = _validate_log_level(console_log_level, "console")
    console_handler = logging.StreamHandler()
    console_handler.setLevel(console_log_level)
    console_handler.setFormatter(log_message_format)
    setattr(console_handler, _SCOTTY_HANDLER, True)
    log.addHandler(console_handler)

    # Create file handler (print logs to file)
    if file_log_level:
        file_log_level = _validate_log_level(file_log_level, "file")
        log_filename = output_path / f"scotty_log{output_filename_suffix}.log"
        file_handler = logging.FileHandler(log_filename, mode="a", encoding="utf-8")
        file_handler.setLevel(file_log_level)
        file_handler.setFormatter(log_message_format)
        setattr(file_handler, _SCOTTY_HANDLER, True)
        log.addHandler(file_handler)

    # Setting the log level
    if file_log_level is None:
        log.setLevel(console_log_level)
    else:
        log.setLevel(min(console_log_level, file_log_level))

    # Suppress all matplotlib log messages (except those
    # which are important)
    matplotlib.set_loglevel("warning")


# RALT short for return_and_log_trace
P = ParamSpec("P")
R = TypeVar("R")


def timer(func: Callable[P, R]) -> Callable[P, Tuple[R, float]]:
    r"""Decorator: the wrapped function returns ``(result, duration)``, with
    the time it took in s."""

    @wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> Tuple[Any, float]:
        start = time.perf_counter()
        result = func(*args, **kwargs)
        duration = time.perf_counter() - start
        return result, duration

    return wrapper


# MLN short for multi-line numbers
# To make arrays have commas in them (for debug messages)
def arr2str(
    arr: Union[list, np.ndarray], precision: int = 7, separator: str = ", "
) -> str:
    r"""An array (or list) as a string with ``separator`` between the
    elements, for log messages."""
    if isinstance(arr, list):
        arr = np.array(arr)
    msg = np.array2string(arr, precision=precision, separator=separator)
    return msg
