"""Tests for the small fixes after 4.0.0, from issue #205: a launch position
given as a list (B14), the user's own logging handlers (B17), and the debug
prints in the thick lens. Each test fails with its fix reverted"""

import logging
import pathlib

import numpy as np
import pytest
from numpy.testing import assert_allclose

import scotty.geometry
import scotty.init_bruv
from scotty.antenna.lenses import make_my_lens
from scotty.beam_me_up import beam_me_up
from scotty.init_bruv import get_parameters_for_Scotty
from scotty.logger import SCOTTY_LOGGER_NAME, _SCOTTY_HANDLER, config_logger


# --------------------------------------- B14: launch_position as a list


def test_launch_position_may_be_a_list(tmp_path):
    """A list gave AttributeError: 'list' object has no attribute 'ndim'"""
    kwargs = get_parameters_for_Scotty("DBS_synthetic")
    kwargs["len_tau"] = 20
    position = kwargs["launch_position"]
    runs = {}
    cases = [("array", np.asarray(position)), ("list", list(position))]
    for label, given in cases:
        out = tmp_path / label
        out.mkdir()
        dt = beam_me_up(**{**kwargs, "launch_position": given, "output_path": out})
        runs[label] = dt["solver"]["q_initial_cylindrical"].values
    assert_allclose(runs["list"], runs["array"], rtol=0, atol=0)


# ------------------------------------- B17: the user's logging handlers


@pytest.fixture
def loggers():
    """Restore the root and ``"scotty"`` loggers' handlers and levels after
    the test, leaving out handlers that earlier Scotty runs added"""
    saved = []
    for log in (logging.getLogger(), logging.getLogger(SCOTTY_LOGGER_NAME)):
        keep = [h for h in log.handlers if not getattr(h, _SCOTTY_HANDLER, False)]
        saved.append((log, keep, log.level))
    yield saved[0][0], saved[1][0]
    for log, keep, level in saved:
        for handler in list(log.handlers):
            if handler not in keep:
                log.removeHandler(handler)
                handler.close()
        for handler in keep:
            if handler not in log.handlers:
                log.addHandler(handler)
        log.setLevel(level)


class _ListHandler(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.records = []

    def emit(self, record):
        self.records.append(record)


def test_config_logger_leaves_the_root_logger_alone(loggers, tmp_path):
    """Each run cleared every handler on the root logger, the user's too, and
    set its level; now a run configures only the ``"scotty"`` logger"""
    root, scotty_log = loggers
    mine = _ListHandler()
    root.addHandler(mine)
    root.setLevel(logging.ERROR)
    root_handlers = list(root.handlers)
    added = []
    for _ in range(2):  # two runs in the same process
        before = set(scotty_log.handlers)
        config_logger("info", "debug", tmp_path, "_test")
        added.append(set(scotty_log.handlers) - before)
    # the root logger is as the user left it
    assert root.handlers == root_handlers
    assert root.level == logging.ERROR
    assert scotty_log.level == logging.DEBUG
    # the second run replaced the first run's two handlers, not added to them
    assert len(added[1]) == 2
    assert not (added[0] & set(scotty_log.handlers))
    # and the first run's log file was closed
    (first_file,) = [h for h in added[0] if isinstance(h, logging.FileHandler)]
    assert first_file.stream is None
    # the messages of `geometry` and `init_bruv`, which logged to the root
    # logger, reach Scotty's log file and, by propagation, the user's handler
    mine.records.clear()
    scotty.geometry.log.debug("from geometry")
    scotty.init_bruv.log.debug("from init_bruv")
    (second_file,) = [h for h in added[1] if isinstance(h, logging.FileHandler)]
    second_file.flush()
    text = pathlib.Path(second_file.baseFilename).read_text()
    assert "from geometry" in text and "from init_bruv" in text
    assert [r.getMessage() for r in mine.records] == [
        "from geometry",
        "from init_bruv",
    ]


# --------------------------------------------- the thick lens is quiet


def test_thick_lens_prints_nothing(capsys):
    """`Thick_Lens.output_beam` printed "B", "C" and "D" with their values"""
    lens = make_my_lens("MAST_V_band", "thick")
    lens.output_beam(np.eye(2, dtype=complex), 55.0)
    assert capsys.readouterr().out == ""
