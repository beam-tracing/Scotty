import numpy as np
from numpy.testing import assert_allclose

from scotty.beam_me_up import beam_me_up
from scotty.fun_general import find_q_labframe_cyl_to_cart
from scotty.init_bruv import get_parameters_for_Scotty


def test_initial_position_is_the_start_of_the_ray(tmp_path):
    """q_initial is the first point in the plasma, where the solver starts;
    not q_launch (the vacuum launch position) and, by up to a small nudge
    inwards, not the plasma boundary ("entry") either. In both coordinate
    systems"""
    kwargs = get_parameters_for_Scotty("DBS_synthetic")
    kwargs.update(len_tau=52)
    so = beam_me_up(**kwargs, output_path=tmp_path)["solver"]

    first = [so["q_R_output"][0], so["q_zeta_output"][0], so["q_Z_output"][0]]
    assert_allclose(so["q_initial_cylindrical"], first)
    assert_allclose(
        so["q_initial_cartesian"],
        find_q_labframe_cyl_to_cart(np.asarray(first)),
        atol=1e-12,
    )
    assert not np.allclose(so["q_initial_cylindrical"], so["q_launch_cylindrical"])


def test_resonance_flags_saved_in_the_inputs(tmp_path):
    """The three flags, as strings, in the output and in the saved file"""
    import xarray as xr

    kwargs = get_parameters_for_Scotty("DBS_synthetic")
    kwargs.update(
        len_tau=12,
        ray_tracing_flag=True,
        console_log_level="WARNING",
        first_harmonic_flag="raise",
        second_harmonic_flag="pass",
        upper_hybrid_flag="stop",
        output_filename_suffix="_flags",
    )
    dt = beam_me_up(**kwargs, output_path=tmp_path)
    expected = {
        "first_harmonic_flag": "raise",
        "second_harmonic_flag": "pass",
        "upper_hybrid_flag": "stop",
    }
    with xr.open_datatree(
        tmp_path / "scotty_output_flags.h5", engine="h5netcdf"
    ) as saved:
        for inputs in (dt["inputs"], saved["inputs"]):
            for name, value in expected.items():
                assert str(inputs[name].values) == value
            assert "resonance_flag" not in inputs


def test_write_output_false_writes_no_file(tmp_path):
    """``write_output=False`` writes no file, and returns the output that is
    otherwise written: every variable and attribute byte for byte, the
    durations, ``output_path`` and ``date_created`` aside"""
    import xarray as xr

    kwargs = get_parameters_for_Scotty("DBS_synthetic")
    kwargs.update(len_tau=30, console_log_level="ERROR", output_filename_suffix="_kept")
    beam_me_up(**kwargs, output_path=tmp_path / "written")
    kept = beam_me_up(**kwargs, output_path=tmp_path / "none", write_output=False)
    assert list((tmp_path / "none").iterdir()) == []
    path = tmp_path / "written" / "scotty_output_kept.h5"
    with xr.open_datatree(path, engine="h5netcdf") as written:
        assert written.groups == kept.groups
        compared = 0
        for group in written.groups:
            x, y = written[group], kept[group]
            attrs = [
                {k: v for k, v in z.attrs.items() if k != "date_created"}
                for z in (x, y)
            ]
            assert attrs[0] == attrs[1], group
            assert sorted(x.variables) == sorted(y.variables), group
            for name in x.variables:
                if name.endswith("_duration") or name == "output_path":
                    continue
                u, v = x[name].values, y[name].values
                assert u.dtype == v.dtype and u.shape == v.shape, (group, name)
                if u.dtype.kind in "biufc":
                    assert u.tobytes() == v.tobytes(), (group, name)
                else:
                    assert np.array_equal(u, v), (group, name)
                assert x[name].attrs == y[name].attrs, (group, name)
                compared += 1
        assert compared > 100
