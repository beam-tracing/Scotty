"""`write_output_tree` writes the same file as ``DataTree.to_netcdf(engine=
"h5netcdf", invalid_netcdf=True)``: compared at HDF5 level (groups,
datasets, dtypes, fill values, attributes, dimension scales and what each
axis is attached to), read back by netCDF4-python, and read back by xarray.
For every shape of `beam_me_up`'s output (cylindrical with both analyses,
with the beam analysis only, with neither, and Cartesian), and for a tree
with what `beam_me_up` doesn't make yet (bools, dates, strings, a nested
group, a coordinate no variable carries)"""

import os

import h5py
import numpy as np
import pytest
import xarray as xr

from scotty.beam_me_up import beam_me_up
from scotty.data_io import write_output_tree
from scotty.init_bruv import get_parameters_for_Scotty

# ------------------------------------------------------------------ the trees


def _synthetic(path, **changes):
    kwargs = get_parameters_for_Scotty("DBS_synthetic")
    kwargs.update(len_tau=30, output_path=path, figure_flag=False)
    kwargs.update(changes)
    return beam_me_up(**kwargs)


def _cartesian(path):
    from test_slab_vacuum_launch import run

    return run(0, "continuous", path)


def _edge_cases():
    """What a netCDF writer must handle beyond floats on shared dimensions"""
    t = np.arange(4)
    inputs = xr.Dataset(
        {
            "flag_on": ((), np.bool_(True)),
            "flag_off": ((), np.bool_(False)),
            "flags": (("t",), np.array([True, False, True, True])),
            "name": ((), "O-mode"),
            "names": (("t",), np.array(["a", "bb", "ccc", ""], dtype=object)),
            "fixed_names": (("t",), np.array(["a", "bb", "ccc", "d"])),
            "when": ((), np.datetime64("2026-11-29T08:00:00", "ns")),
            "count": ((), np.int64(7)),
            "complex_scalar": ((), 1.0 + 2.0j),
        },
        attrs={"title": "edge cases", "number": 3, "list": [1.0, 2.0]},
    )
    solver = xr.Dataset(
        {
            "x": (("t", "c"), np.arange(12.0).reshape(4, 3), {"units": "m"}),
            "z": (("t",), np.array([1.0, np.nan, 3.0, 4.0]) * (1 + 1j)),
            "i": (("t",), t.astype(np.int32)),
        },
        coords={
            "t": t * 0.5,
            "c": ["R", "zeta", "Z"],
            "length": (("t",), t * 2.0),  # carried by x, z and i
            "stray": (("c",), [1.0, 2.0, 3.0]),  # carried by x only
            "lonely": (("k",), [5.0, 6.0]),  # carried by no variable
        },
    )
    nested = xr.Dataset({"y": (("t",), t * 1.5)}, coords={"t": t * 0.5})
    # A coordinate on the group above a nested one, which inherits it
    parent = xr.Dataset(coords={"t": t * 0.5})
    return xr.DataTree.from_dict(
        {
            "inputs": inputs,
            "solver": solver,
            "diagnostics": parent,
            "diagnostics/dbs": nested,
        }
    )


def _runs(path):
    """Two runs of different shapes as groups of one tree, as a user may keep
    a scan: the groups are nested one level deeper than in a run's own file"""
    tree = xr.DataTree()
    tree["run_0"] = _synthetic(path / "r0", write_output=False)
    tree["run_2"] = _synthetic(
        path / "r2", write_output=False, analysis_flag=False, dbs_analysis_flag=False
    )
    tree.attrs = {
        "n_runs": 3,
        "failed_runs": "1: RuntimeError: ray\\nfails",
        "none": "",
    }
    return tree


SHAPES = ["both", "beam", "none", "cartesian", "edge", "runs"]


@pytest.fixture(scope="module", params=SHAPES)
def files(request, tmp_path_factory):
    """The tree written by xarray (``A``) and by `write_output_tree` (``B``)"""
    path = tmp_path_factory.mktemp(request.param)
    make = {
        "both": lambda: _synthetic(path),
        "beam": lambda: _synthetic(path, dbs_analysis_flag=False),
        "none": lambda: _synthetic(path, analysis_flag=False, dbs_analysis_flag=False),
        "cartesian": lambda: _cartesian(path),
        "edge": _edge_cases,
        "runs": lambda: _runs(path),
    }[request.param]
    dt = make()
    a, b = path / "A.h5", path / "B.h5"
    dt.to_netcdf(a, engine="h5netcdf", invalid_netcdf=True)
    write_output_tree(dt, b)
    return dt, a, b


# --------------------------------------------------------------- HDF5 level


def _value(value, f):
    """An attribute or dataset value as a comparable Python object; object
    references (dimension scales) by the path they point to"""
    if isinstance(value, h5py.Reference):
        return f[value].name
    if isinstance(value, np.ndarray) and value.dtype.kind == "O":
        return [_value(v, f) for v in value.ravel()]
    if isinstance(value, np.ndarray) and value.dtype.names:
        return [tuple(_value(x, f) for x in row) for row in value.ravel()]
    if isinstance(value, np.void):
        return tuple(_value(x, f) for x in value)
    if isinstance(value, np.ndarray):
        return ("array", value.dtype.str, value.shape, value.tobytes())
    if isinstance(value, np.generic):
        return ("scalar", value.dtype.str, value.tobytes())
    if isinstance(value, bytes):
        return value.decode()
    return value


def _data(obj, f):
    if h5py.check_string_dtype(obj.dtype):
        return np.asarray(obj.asstr()[()], dtype=object).ravel().tolist()
    return _value(np.asarray(obj[()]), f)


def _describe(path):
    """Everything about the file that a reader can see, as a dict by path"""
    out = {}
    with h5py.File(path, "r") as f:

        def entry(obj):
            e = {
                "kind": type(obj).__name__,
                "attrs": {k: _value(obj.attrs[k], f) for k in obj.attrs},
            }
            if isinstance(obj, h5py.Dataset):
                e.update(
                    dtype=str(obj.dtype),
                    string=repr(h5py.check_string_dtype(obj.dtype)),
                    enum=h5py.check_enum_dtype(obj.dtype),
                    shape=obj.shape,
                    fillvalue=_value(np.asarray(obj.fillvalue), f),
                    is_scale=h5py.h5ds.is_scale(obj.id),
                    dims=[[s.name for s in d.values()] for d in obj.dims],
                    chunks=obj.chunks,
                    compression=obj.compression,
                    data=_data(obj, f),
                )
            return e

        out["/"] = entry(f)
        f.visititems(lambda name, obj: out.__setitem__(name, entry(obj)))
    return out


def _assert_same(want, got, skip=()):
    assert sorted(got) == sorted(want)
    for name in want:
        if name in skip:
            continue
        assert got[name] == want[name], name


def test_same_file_at_hdf5_level(files):
    _, a, b = files
    _assert_same(_describe(a), _describe(b))


def test_attributes_and_types_are_xarrays(files):
    """What xarray's encoding adds, each checked on its own against xarray's
    file, so that a failure says which: the fill values of floats, bools as
    int8 and not an HDF5 enum, the sorted ``coordinates`` names of variables
    and groups, and dates and strings"""
    dt, a, b = files
    with h5py.File(a, "r") as fa, h5py.File(b, "r") as fb:
        for node in dt.subtree:
            ga, gb = fa[node.path], fb[node.path]
            assert _value(gb.attrs.get("coordinates"), fb) == _value(
                ga.attrs.get("coordinates"), fa
            ), node.path
            for name, da in ga.items():
                if not isinstance(da, h5py.Dataset):
                    continue
                db = gb[name]
                where = f"{node.path}/{name}"
                assert ("_FillValue" in db.attrs) == ("_FillValue" in da.attrs), where
                assert h5py.check_enum_dtype(db.dtype) == h5py.check_enum_dtype(
                    da.dtype
                ), where
                assert db.dtype == da.dtype, where
                for key in ("dtype", "units", "calendar", "coordinates"):
                    assert _value(db.attrs.get(key), fb) == _value(
                        da.attrs.get(key), fa
                    ), (where, key)


# ------------------------------------------------------- netCDF4-python, xarray


def _netcdf4_describe(path):
    netCDF4 = pytest.importorskip("netCDF4")
    out = {}
    with netCDF4.Dataset(path, "r", auto_complex=True) as nc:

        def walk(group, prefix):
            out[prefix or "/"] = {
                "attrs": {k: repr(group.getncattr(k)) for k in group.ncattrs()},
                "dims": {k: len(d) for k, d in group.dimensions.items()},
            }
            for name, var in group.variables.items():
                data = var[...]
                out[f"{prefix}/{name}"] = {
                    "dims": var.dimensions,
                    "dtype": str(var.dtype),
                    "attrs": {k: repr(var.getncattr(k)) for k in var.ncattrs()},
                    "data": repr(np.ma.getdata(data).tolist()),
                    "mask": repr(np.ma.getmaskarray(data).tolist()),
                }
            for name, child in group.groups.items():
                walk(child, f"{prefix}/{name}")

        walk(nc, "")
    return out


def test_netcdf4_python_reads_the_same(files):
    _, a, b = files
    assert _netcdf4_describe(b) == _netcdf4_describe(a)


def _listing_order(path):
    """The order in which readers list things: netCDF4-python's variables per
    group and attributes per variable (creation order, as ncdump shows), h5py's
    attribute order, and xarray's coordinate order"""
    netCDF4 = pytest.importorskip("netCDF4")
    out = {}
    with netCDF4.Dataset(path, "r", auto_complex=True) as nc:

        def walk(group, prefix):
            out[("nc vars", prefix or "/")] = list(group.variables)
            out[("nc group attrs", prefix or "/")] = list(group.ncattrs())
            for name, var in group.variables.items():
                out[("nc attrs", f"{prefix}/{name}")] = list(var.ncattrs())
            for name, child in group.groups.items():
                walk(child, f"{prefix}/{name}")

        walk(nc, "")
    with h5py.File(path, "r") as f:
        out[("h5 attrs", "/")] = list(f.attrs)
        f.visititems(
            lambda name, obj: out.__setitem__(("h5 attrs", name), list(obj.attrs))
        )
    with xr.open_datatree(path, engine="h5netcdf") as dt:
        for node in dt.subtree:
            out[("xr coords", node.path)] = list(node.coords)
            out[("xr data_vars", node.path)] = list(node.data_vars)
    return out


def test_listing_order_is_xarrays(files):
    """The other comparisons ignore order; this one checks that every reader
    lists variables, attributes and coordinates in the order of xarray's file"""
    _, a, b = files
    want, got = _listing_order(a), _listing_order(b)
    assert sorted(got) == sorted(want)
    for key in want:
        assert got[key] == want[key], key


def test_xarray_reads_back_the_tree(files):
    dt, a, b = files
    with (
        xr.open_datatree(b, engine="h5netcdf") as got,
        xr.open_datatree(a, engine="h5netcdf") as want,
    ):
        xr.testing.assert_identical(got, want)
        xr.testing.assert_identical(got.load(), dt)
        for node in want.subtree:
            for name, variable in node.variables.items():
                assert got[node.path].variables[name].encoding.get(
                    "dtype"
                ) == variable.encoding.get("dtype"), (node.path, name)


def test_beam_me_up_writes_with_it(tmp_path):
    dt = _synthetic(tmp_path)
    (written,) = tmp_path.glob("scotty_output*.h5")
    reference = tmp_path / "A.h5"
    dt.to_netcdf(reference, engine="h5netcdf", invalid_netcdf=True)
    _assert_same(_describe(reference), _describe(written))


@pytest.mark.parametrize(
    "encoding",
    [{"zlib": True}, {"zlib": False}, {"_FillValue": None}, {"contiguous": True}],
)
def test_an_encoding_it_cannot_write_goes_to_to_netcdf(tmp_path, encoding):
    """The file is still to_netcdf's, rather than an error"""
    dt = xr.DataTree.from_dict({"g": xr.Dataset({"x": (("t",), np.arange(3.0))})})
    dt["g"]["x"].encoding = dict(encoding)
    reference = tmp_path / "A.h5"
    dt.to_netcdf(reference, engine="h5netcdf", invalid_netcdf=True)
    write_output_tree(dt, tmp_path / "B.h5")
    _assert_same(_describe(reference), _describe(tmp_path / "B.h5"))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["A.h5", "B.h5"]


def test_a_tree_read_back_from_a_file_is_written_as_to_netcdf_writes_it(tmp_path):
    """A re-read tree carries backend encodings, so it goes to to_netcdf"""
    dt = _synthetic_tree_for_reread()
    first = tmp_path / "first.h5"
    write_output_tree(dt, first)
    with xr.open_datatree(first, engine="h5netcdf") as opened:
        tree = opened.load()
    reference = tmp_path / "A.h5"
    tree.to_netcdf(reference, engine="h5netcdf", invalid_netcdf=True)
    write_output_tree(tree, tmp_path / "B.h5")
    _assert_same(_describe(reference), _describe(tmp_path / "B.h5"))


def _synthetic_tree_for_reread():
    return xr.DataTree.from_dict(
        {
            "/": xr.Dataset(attrs={"title": "t"}),
            "g": xr.Dataset(
                {
                    "x": (("t",), np.arange(3.0)),
                    "b": (("t",), np.array([True, False, True])),
                },
                coords={"t": np.arange(3)},
            ),
        }
    )


def test_without_get_child_store_it_uses_to_netcdf(tmp_path, monkeypatch):
    """xarray before 2025.9 has no ``get_child_store``"""
    import scotty.data_io as data_io

    monkeypatch.setattr(data_io, "_has_child_stores", lambda: False)
    calls = []
    real = data_io._to_netcdf
    monkeypatch.setattr(data_io, "_to_netcdf", lambda *a: (calls.append(a), real(*a)))
    dt = xr.DataTree.from_dict({"g": xr.Dataset({"x": (("t",), np.arange(3.0))})})
    reference = tmp_path / "A.h5"
    dt.to_netcdf(reference, engine="h5netcdf", invalid_netcdf=True)
    write_output_tree(dt, tmp_path / "B.h5")
    _assert_same(_describe(reference), _describe(tmp_path / "B.h5"))
    assert len(calls) == 1


def test_a_failed_write_leaves_the_old_file(tmp_path, monkeypatch):
    import scotty.data_io as data_io

    path = tmp_path / "out.h5"
    path.write_bytes(b"old")

    def fail(dt, partial):
        with open(partial, "wb") as f:
            f.write(b"half")
        raise OSError("disk full")

    monkeypatch.setattr(data_io, "_has_child_stores", lambda: True)
    monkeypatch.setattr(data_io, "_write_groups", fail)
    dt = xr.DataTree.from_dict({"g": xr.Dataset({"x": (("t",), np.arange(3.0))})})
    with pytest.raises(OSError, match="disk full"):
        write_output_tree(dt, path)
    assert path.read_bytes() == b"old"
    assert [p.name for p in tmp_path.iterdir()] == ["out.h5"]


def test_a_tilde_path_is_expanded(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    dt = xr.DataTree.from_dict({"g": xr.Dataset({"x": (("t",), np.arange(3.0))})})
    write_output_tree(dt, "~/x.h5")
    assert (tmp_path / "x.h5").exists()


@pytest.mark.parametrize("fast", [True, False])
def test_a_failed_hand_over_leaves_the_old_file(tmp_path, monkeypatch, fast):
    import scotty.data_io as data_io

    path = tmp_path / "out.h5"
    path.write_bytes(b"old")

    def fail(dt, partial):
        with open(partial, "wb") as f:
            f.write(b"half")
        raise RuntimeError("bad encoding")

    monkeypatch.setattr(data_io, "_has_child_stores", lambda: fast)
    monkeypatch.setattr(data_io, "_to_netcdf", fail)
    dt = xr.DataTree.from_dict({"g": xr.Dataset({"x": (("t",), np.arange(3.0))})})
    dt["g"]["x"].encoding = {"zlib": True}
    with pytest.raises(RuntimeError, match="bad encoding"):
        write_output_tree(dt, path)
    assert path.read_bytes() == b"old"
    assert [p.name for p in tmp_path.iterdir()] == ["out.h5"]


def test_a_failed_rename_leaves_no_temporary_file(tmp_path):
    folder = tmp_path / "out.h5"
    folder.mkdir()
    (folder / "inside").write_bytes(b"x")
    dt = xr.DataTree.from_dict({"g": xr.Dataset({"x": (("t",), np.arange(3.0))})})
    with pytest.raises(OSError):
        write_output_tree(dt, folder)
    assert [p.name for p in tmp_path.iterdir()] == ["out.h5"]


def _small_tree():
    return xr.DataTree.from_dict({"g": xr.Dataset({"x": (("t",), np.arange(3.0))})})


def test_the_fast_writer_is_used(tmp_path, monkeypatch):
    """Where xarray has what it needs, a run's output is not handed over: the
    comparisons above would otherwise compare ``to_netcdf`` with itself"""
    import scotty.data_io as data_io

    if tuple(int(n) for n in xr.__version__.split(".")[:2]) < (2025, 9):
        pytest.skip("the fast writer needs xarray 2025.9 or later")

    def not_this(dt, path):
        raise AssertionError("handed over to to_netcdf")

    monkeypatch.setattr(data_io, "_to_netcdf", not_this)
    _synthetic(tmp_path)


@pytest.mark.parametrize("where", ["_write_groups", "_has_child_stores"])
def test_an_unforeseen_failure_is_handed_over(tmp_path, monkeypatch, caplog, where):
    """With a warning, and the file is ``to_netcdf``'s: a failure while
    writing, or in looking for what xarray has"""
    import scotty.data_io as data_io

    def fail(*args):
        if args:
            with open(args[1], "wb") as f:
                f.write(b"half")
        raise AttributeError("no such method")

    monkeypatch.setattr(data_io, "_has_child_stores", lambda: True)
    monkeypatch.setattr(data_io, where, fail)
    dt = _small_tree()
    dt.to_netcdf(tmp_path / "A.h5", engine="h5netcdf", invalid_netcdf=True)
    with caplog.at_level("WARNING", logger="scotty.data_io"):
        write_output_tree(dt, tmp_path / "B.h5")
    assert "no such method" in caplog.text
    _assert_same(_describe(tmp_path / "A.h5"), _describe(tmp_path / "B.h5"))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["A.h5", "B.h5"]


def test_a_folder_that_refuses_the_file_fails_at_once(tmp_path, monkeypatch):
    """The file is tried once (`tempfile.mkstemp` tries again without end on
    Windows), and the error is passed on"""
    import scotty.data_io as data_io

    tried = []

    def refuse(dt, partial):
        # The file is made by the writer itself, and not before it
        assert not os.path.exists(partial)
        tried.append(partial)
        raise PermissionError("no write access")

    monkeypatch.setattr(data_io, "_has_child_stores", lambda: True)
    monkeypatch.setattr(data_io, "_write_groups", refuse)
    monkeypatch.setattr(data_io, "_to_netcdf", refuse)
    with pytest.raises(PermissionError, match="no write access"):
        write_output_tree(_small_tree(), tmp_path / "out.h5")
    assert len(tried) == 1 and list(tmp_path.iterdir()) == []


def test_a_read_only_file_is_refused(tmp_path):
    path = tmp_path / "out.h5"
    path.write_bytes(b"old")
    path.chmod(0o444)
    if os.access(path, os.W_OK):
        pytest.skip("this user can write to a read-only file")
    try:
        with pytest.raises(PermissionError):
            write_output_tree(_small_tree(), path)
        assert path.read_bytes() == b"old"
        assert [p.name for p in tmp_path.iterdir()] == ["out.h5"]
    finally:
        path.chmod(0o666)


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions and links")
def test_permissions_and_links_are_kept(tmp_path):
    """A new file gets the mode the umask gives, an earlier file keeps its own,
    and a symbolic link stays one"""
    umask = os.umask(0o022)
    try:
        path = tmp_path / "out.h5"
        write_output_tree(_small_tree(), path)
        assert path.stat().st_mode & 0o777 == 0o644
        path.chmod(0o664)
        link = tmp_path / "link.h5"
        link.symlink_to(path)
        write_output_tree(_small_tree(), link)
        assert link.is_symlink() and path.stat().st_mode & 0o777 == 0o664
    finally:
        os.umask(umask)
