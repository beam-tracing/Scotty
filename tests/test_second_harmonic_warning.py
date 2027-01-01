"""The warning for a beam stopped at the second harmonic (4.1.0): it
says whether a cut-off was found before that. In DBS_synthetic (55 GHz, 1 T on
axis) the layer is met before the cut-off once the field is raised to 1.2 T"""

import logging

import numpy as np
import pytest

from scotty.beam_me_up import beam_me_up
from scotty.init_bruv import get_parameters_for_Scotty
from scotty.ray_solver import find_cutoff_state, second_harmonic_stop_message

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
    assert "smallest at the last output point, so NO cut-off was found" in warned[0]
    R_stop = float(warned[0].split("Z in m) = (")[1].split(",")[0])
    assert R_stop == pytest.approx(
        float(stopped["solver"]["q_R_output"][-1]), abs=0.005
    )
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
    assert ("NO cut-off was found" in warned[0]) == (i == last)


def test_stop_after_the_cutoff(tmp_path, caplog):
    """The beam turns first, and meets the layer on its way out"""
    changes = dict(B_T_axis=1.19, poloidal_launch_angle_Torbeam=20.0)
    stopped, warned = run(tmp_path, caplog, **changes)
    assert len(warned) == 1
    assert "This is after the cut-off (where K is smallest)" in warned[0]
    assert "NO cut-off" not in warned[0]
    i, last = int(stopped["beam"]["cutoff_index"]), stopped["beam"].sizes["tau"] - 1
    assert 0 < i < last
    passed, silent = run(tmp_path, caplog, second_harmonic_flag="pass", **changes)
    assert silent == []
    j = int(passed["beam"]["cutoff_index"])
    assert float(stopped["solver"]["q_R_output"][i]) == pytest.approx(
        float(passed["solver"]["q_R_output"][j]), abs=1e-3
    )


@pytest.mark.parametrize("toroidal", [0.0, -8.0])
def test_stop_in_vacuum_is_not_after_a_cutoff(tmp_path, caplog, toroidal):
    """The layer is outside the plasma, where K is constant to rounding"""
    stopped, warned = run(
        tmp_path,
        caplog,
        B_T_axis=1.5,
        launch_flag="vacuum_numerical",
        Psi_BC_flag=None,
        toroidal_launch_angle_Torbeam=toroidal,
        ray_tracing_flag=True,
    )
    assert float(stopped["solver"]["q_R_output"][-1]) > 2.05
    assert len(warned) == 1
    assert "K had not fallen by more than 1e-4 of its value at the start" in warned[0]
    assert "after the cut-off" not in warned[0]


@pytest.mark.parametrize("cutoff", ["passed", "falling", "flat"])
def test_message(cutoff):
    message = second_harmonic_stop_message(
        np.array([1.8, 0.1, 0.2]), cutoff, X_mode=False, cartesian=True
    )
    assert "(X, Y, Z in m) = (1.8, 0.1, 0.2)" in message
    assert ("after the cut-off" in message) == (cutoff == "passed")
    assert ("NO cut-off was found" in message) == (cutoff != "passed")
    in_X_mode = second_harmonic_stop_message(
        np.array([1.8, 0.1, 0.2]), cutoff, X_mode=True
    )
    assert ("strong for the X-mode" in in_X_mode) == (cutoff != "flat")
    assert ("in vacuum there is none" in in_X_mode) == (cutoff == "flat")


@pytest.mark.parametrize(
    ("K_path", "expected"),
    [
        ([5.0, 4.0, 3.0, 2.0], "falling"),
        ([5.0, 3.0, 2.0, 2.5], "passed"),
        ([5.0, 4.0, 3.0, 3.0], "falling"),  # no rise seen yet
        ([5.0, 3.0, 4.0, 2.0], "falling"),  # the smallest is the last
        ([2.0, 3.0, 4.0, 5.0], "flat"),  # it only rises
        ([5.0, 5.0 - 2e-7, 5.0, 5.0 + 1e-7], "flat"),
    ],
)
def test_find_cutoff_state(K_path, expected):
    assert find_cutoff_state(np.array(K_path)) == expected
