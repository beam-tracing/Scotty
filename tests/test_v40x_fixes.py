"""Tests for the small fixes after 4.0.0, from issue #205: a launch position
given as a list (B14), the user's own logging handlers (B17), and the debug
prints in the thick lens. Each test fails on master 96aa209 (4.0.0)"""

import logging

import numpy as np
import pytest
from numpy.testing import assert_allclose

from scotty.antenna.lenses import make_my_lens
from scotty.beam_me_up import beam_me_up
from scotty.init_bruv import get_parameters_for_Scotty
from scotty.logger import _SCOTTY_HANDLER, config_logger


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
def root_logger():
    """Restore the root logger's own handlers and level after the test,
    leaving out handlers that earlier Scotty runs added"""
    log = logging.getLogger()
    level = log.level
    handlers = [h for h in log.handlers if not getattr(h, _SCOTTY_HANDLER, False)]
    yield log
    for handler in list(log.handlers):
        if handler not in handlers:
            log.removeHandler(handler)
            handler.close()
    for handler in handlers:
        if handler not in log.handlers:
            log.addHandler(handler)
    log.setLevel(level)


def test_config_logger_keeps_the_users_handlers(root_logger, tmp_path):
    """Each run cleared every handler on the root logger, the user's too"""
    mine = logging.StreamHandler()
    root_logger.addHandler(mine)
    added = []
    for _ in range(2):  # two runs in the same process
        before = set(root_logger.handlers)
        config_logger("info", "debug", tmp_path, "_test")
        added.append(set(root_logger.handlers) - before)
    assert mine in root_logger.handlers
    # the second run replaced the first run's two handlers, not added to them
    assert len(added[1]) == 2
    assert not (added[0] & set(root_logger.handlers))
    # and the first run's log file was closed
    (first_file,) = [h for h in added[0] if isinstance(h, logging.FileHandler)]
    assert first_file.stream is None


# --------------------------------------------- the thick lens is quiet


def test_thick_lens_prints_nothing(capsys):
    """`Thick_Lens.output_beam` printed "B", "C" and "D" with their values"""
    lens = make_my_lens("MAST_V_band", "thick")
    lens.output_beam(np.eye(2, dtype=complex), 55.0)
    assert capsys.readouterr().out == ""
