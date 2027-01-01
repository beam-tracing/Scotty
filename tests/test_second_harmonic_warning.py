"""The warning for a beam stopped at the second harmonic (4.1.0): it
says whether the beam had reached its cut-off. In DBS_synthetic (55 GHz, 1 T on
axis) the layer is met before the cut-off once the field is raised to 1.2 T"""

import logging

import numpy as np
import pytest

from scotty.beam_me_up import beam_me_up
from scotty.init_bruv import get_parameters_for_Scotty
from scotty.ray_solver import passed_smallest_K, second_harmonic_stop_message

STOPPED = "-mode beam was stopped at the second harmonic"


def run(tmp_path, caplog, **changes):
    kwargs = get_parameters_for_Scotty("DBS_synthetic")
    kwargs.update(len_tau=202, output_path=tmp_path, write_output=False, mode_flag="O")
    kwargs.update(changes)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="scotty"):
        dt = beam_me_up(**kwargs)
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    return dt, [w for w in warnings if STOPPED in w]


@pytest.mark.parametrize("ray_tracing_flag", [False, True])
def test_stop_before_the_cutoff_warns(tmp_path, caplog, ray_tracing_flag):
    stopped, warned = run(
        tmp_path, caplog, B_T_axis=1.2, ray_tracing_flag=ray_tracing_flag
    )
    assert len(warned) == 1
    assert warned[0].startswith("The O-mode")
    assert "strong for the X-mode" not in warned[0]
    assert "had NOT reached a cut-off" in warned[0]
    assert "(R in m, zeta in rad, Z in m) = (" in warned[0]
    assert 'second_harmonic_flag="pass"' in warned[0]
    # It is true: the "cut-off" is the last point, outside the one that the
    # beam reaches if it passes the layer
    assert int(stopped["beam"]["cutoff_index"]) == stopped["beam"].sizes["tau"] - 1
    passed, silent = run(
        tmp_path,
        caplog,
        B_T_axis=1.2,
        ray_tracing_flag=ray_tracing_flag,
        second_harmonic_flag="pass",
    )
    assert silent == []
    assert passed["beam"].sizes["tau"] - 1 > int(passed["beam"]["cutoff_index"]) > 0
    R = [
        float(d["solver"]["q_R_output"][int(d["beam"]["cutoff_index"])])
        for d in (stopped, passed)
    ]
    assert R[0] > R[1] + 0.02


def test_no_warning_without_the_layer(tmp_path, caplog):
    assert run(tmp_path, caplog)[1] == []


def test_X_mode_warns_too(tmp_path, caplog):
    dt, warned = run(tmp_path, caplog, B_T_axis=1.3, mode_flag="X")
    assert not bool(dt["solver"]["left_plasma"])
    assert len(warned) == 1
    assert warned[0].startswith("The X-mode")
    assert "strong for the X-mode" in warned[0]
    i, last = int(dt["beam"]["cutoff_index"]), dt["beam"].sizes["tau"] - 1
    assert ("had NOT reached a cut-off" in warned[0]) == (i == last)


def test_message_after_the_cutoff():
    message = second_harmonic_stop_message(
        np.array([1.8, 0.1, 0.2]), turned=True, X_mode=False
    )
    assert "after the cut-off" in message
    assert "NOT" not in message


def test_passed_smallest_K():
    assert not passed_smallest_K(np.array([5.0, 4.0, 3.0, 2.0]))
    assert passed_smallest_K(np.array([5.0, 3.0, 2.0, 2.5]))
