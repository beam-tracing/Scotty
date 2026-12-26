"""`write_output_tree` writes the same file as ``DataTree.to_netcdf(engine=
"h5netcdf", invalid_netcdf=True)``: compared at HDF5 level (groups,
datasets, dtypes, fill values, attributes, dimension scales and what each
axis is attached to), read back by netCDF4-python, and read back by xarray.
For every shape of `beam_me_up`'s output (cylindrical with both analyses,
with the beam analysis only, with neither, and Cartesian), and for a tree
with what `beam_me_up` doesn't make yet (bools, dates, strings, a nested
group, a coordinate no variable carries)"""

import contextlib
import errno
import io
import os
import shutil
import subprocess
import sys
import types
import uuid

import h5py
import numpy as np
import pytest
import xarray as xr

from scotty.beam_me_up import beam_me_up
from scotty.data_io import write_output_tree
from scotty.init_bruv import get_parameters_for_Scotty

needs_the_fast_writer = pytest.mark.skipif(
    tuple(int(n) for n in xr.__version__.split(".")[:2]) < (2025, 9),
    reason="the fast writer needs xarray 2025.9 or later",
)

ROUTES = ["on the disk", "in memory"]


def _set_route(monkeypatch, route):
    """Where HDF5 writes, on every system: by default it is in memory on
    Windows only"""
    import scotty.data_io as data_io

    monkeypatch.setattr(data_io, "WRITE_IN_MEMORY", route == "in memory", raising=False)


@pytest.fixture(params=ROUTES)
def route(request, monkeypatch):
    _set_route(monkeypatch, request.param)
    return request.param


@pytest.fixture
def in_memory(monkeypatch):
    _set_route(monkeypatch, "in memory")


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
def written(request, tmp_path_factory):
    """The tree, written by xarray (``A``) and by `write_output_tree` on each
    route"""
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
    paths = {"A": path / "A.h5"}
    dt.to_netcdf(paths["A"], engine="h5netcdf", invalid_netcdf=True)
    for i, route in enumerate(ROUTES):
        paths[route] = path / f"B{i}.h5"
        with pytest.MonkeyPatch.context() as monkeypatch:
            _set_route(monkeypatch, route)
            write_output_tree(dt, paths[route])
    return dt, paths


@pytest.fixture(params=ROUTES)
def files(request, written):
    """The tree, xarray's file and `write_output_tree`'s"""
    dt, paths = written
    return dt, paths["A"], paths[request.param]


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


@needs_the_fast_writer
@pytest.mark.parametrize("removable", [True, False])
def test_a_failed_write_leaves_the_old_file(
    tmp_path, monkeypatch, in_memory, removable
):
    """The disk's own error is raised, even if the half-written file can't be
    removed (on Windows, while another program has it open)"""
    import scotty.data_io as data_io

    path = tmp_path / "out.h5"
    path.write_bytes(b"old")

    class FullDisk(io.FileIO):
        def write(self, data):
            super().write(data[:4])
            raise OSError(errno.ENOSPC, "disk full")

    def refuse(name):
        raise PermissionError(errno.EACCES, "in use", name)

    monkeypatch.setattr(data_io, "open", FullDisk, raising=False)
    if not removable:
        monkeypatch.setattr(os, "remove", refuse)
    with pytest.raises(OSError, match="disk full") as raised:
        write_output_tree(_small_tree(), path)
    assert raised.value.errno == errno.ENOSPC
    assert path.read_bytes() == b"old"
    left = [p.name for p in tmp_path.iterdir() if p != path]
    assert len(left) == (0 if removable else 1)


def test_a_tilde_path_is_expanded(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    dt = xr.DataTree.from_dict({"g": xr.Dataset({"x": (("t",), np.arange(3.0))})})
    write_output_tree(dt, "~/x.h5")
    assert (tmp_path / "x.h5").exists()


@pytest.mark.parametrize("fast", [True, False])
def test_a_failed_hand_over_leaves_the_old_file(tmp_path, monkeypatch, route, fast):
    import scotty.data_io as data_io

    path = tmp_path / "out.h5"
    path.write_bytes(b"old")

    def fail(dt, path_or_file):
        _write_half(path_or_file)
        raise RuntimeError("bad encoding")

    monkeypatch.setattr(data_io, "_has_child_stores", lambda: fast)
    monkeypatch.setattr(data_io, "_to_netcdf", fail)
    dt = xr.DataTree.from_dict({"g": xr.Dataset({"x": (("t",), np.arange(3.0))})})
    dt["g"]["x"].encoding = {"zlib": True}
    with pytest.raises(RuntimeError, match="bad encoding"):
        write_output_tree(dt, path)
    assert path.read_bytes() == b"old"
    assert [p.name for p in tmp_path.iterdir()] == ["out.h5"]


def test_a_failed_rename_leaves_the_complete_file(tmp_path, monkeypatch):
    """Under its temporary name, which the error gives. Here the name is a
    folder's"""
    import scotty.data_io as data_io

    monkeypatch.setattr(data_io, "RENAME_PATIENCE", 0.1, raising=False)
    folder = tmp_path / "out.h5"
    folder.mkdir()
    (folder / "inside").write_bytes(b"x")
    with pytest.raises(OSError, match="complete") as raised:
        write_output_tree(_small_tree(), folder)
    (left,) = tmp_path.glob("*.partial")
    assert raised.value.filename == str(left) and left.name in str(raised.value)
    assert raised.value.filename2 == str(folder)
    _small_tree().to_netcdf(tmp_path / "A.h5", engine="h5netcdf", invalid_netcdf=True)
    _assert_same(_describe(tmp_path / "A.h5"), _describe(left))
    assert [p.name for p in folder.iterdir()] == ["inside"]


def test_a_refused_rename_is_tried_again(tmp_path, monkeypatch):
    rename, tries = os.replace, []

    def busy(source, target):
        tries.append(source)
        if len(tries) < 4:
            raise PermissionError(errno.EACCES, "in use")
        rename(source, target)

    monkeypatch.setattr(os, "replace", busy)
    write_output_tree(_small_tree(), tmp_path / "out.h5")
    assert len(tries) == 4
    assert [p.name for p in tmp_path.iterdir()] == ["out.h5"]


def test_a_refused_rename_is_given_up_after_5_s(tmp_path, monkeypatch):
    import scotty.data_io as data_io

    class Clock:
        now = 0.0

        def monotonic(self):
            return self.now

        def sleep(self, seconds):
            self.now += seconds

    def busy(source, target):
        raise PermissionError(errno.EACCES, "in use")

    clock = Clock()
    monkeypatch.setattr(data_io, "time", clock, raising=False)
    monkeypatch.setattr(os, "replace", busy)
    path = tmp_path / "out.h5"
    path.write_bytes(b"old")
    with pytest.raises(OSError, match="complete") as raised:
        write_output_tree(_small_tree(), path)
    assert 5.0 <= clock.now < 5.2
    assert raised.value.errno == errno.EACCES and path.read_bytes() == b"old"
    with xr.open_datatree(raised.value.filename, engine="h5netcdf") as got:
        xr.testing.assert_identical(got.load(), _small_tree())


@pytest.mark.parametrize("fails", [False, True])
def test_a_file_with_the_same_temporary_name_is_left_alone(
    tmp_path, monkeypatch, route, fails
):
    """It could be the complete output that an earlier rename left"""
    import scotty.data_io as data_io

    def fail(*args):
        raise RuntimeError("bad encoding")

    names = iter([uuid.UUID(letter * 32) for letter in "aab"])
    # (not `uuid.uuid4` itself, which xarray uses too)
    fake = types.SimpleNamespace(uuid4=lambda: next(names))
    monkeypatch.setattr(data_io, "uuid", fake, raising=False)
    earlier = tmp_path / ("a" * 8 + ".partial")
    earlier.write_bytes(b"an earlier output")
    dt = _small_tree()
    if fails:
        dt["g"]["x"].encoding = {"zlib": True}
        monkeypatch.setattr(data_io, "_to_netcdf", fail)
        with pytest.raises(RuntimeError, match="bad encoding"):
            write_output_tree(dt, tmp_path / "out.h5")
    else:
        write_output_tree(dt, tmp_path / "out.h5")
    assert next(names, None) is None
    assert earlier.read_bytes() == b"an earlier output"
    left = {p.name for p in tmp_path.iterdir()} - {earlier.name}
    assert left == (set() if fails else {"out.h5"})


@pytest.mark.skipif(os.name != "nt", reason="only Windows refuses the rename")
def test_the_old_file_is_replaced_once_another_program_closes_it(tmp_path, monkeypatch):
    """A refused rename is tried again, here with the refusal made by Windows"""
    path = tmp_path / "out.h5"
    path.write_bytes(b"old")
    other_program = open(path, "rb")
    rename, refused = os.replace, []

    def close_after_a_refusal(source, target):
        try:
            rename(source, target)
        except PermissionError:
            refused.append(source)
            other_program.close()
            raise

    monkeypatch.setattr(os, "replace", close_after_a_refusal)
    write_output_tree(_small_tree(), path)
    assert len(refused) == 1
    with xr.open_datatree(path, engine="h5netcdf") as got:
        xr.testing.assert_identical(got.load(), _small_tree())


@contextlib.contextmanager
def _what_hdf5_is_given(monkeypatch, refuse=None):
    """The files that h5py is asked to open, meanwhile, as a list of "a path"
    and "a file object". ``refuse``, an error, is raised for the latter"""
    real, given = h5py.File.__init__, []

    def note(self, name, *args, **kwargs):
        # (h5py also makes a `File` from the id of one that is open)
        if isinstance(name, (str, bytes, os.PathLike)):
            given.append("a path")
        elif hasattr(name, "write"):
            given.append("a file object")
            if refuse is not None:
                raise refuse
        real(self, name, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(h5py.File, "__init__", note)
        yield given


@needs_the_fast_writer
def test_hdf5_writes_in_memory_on_windows_only(tmp_path, monkeypatch):
    """The other systems don't need it on their own drives, and Linux may promise memory that it
    doesn't have, so asking for it first would not protect the run there"""
    with _what_hdf5_is_given(monkeypatch) as given:
        write_output_tree(_small_tree(), tmp_path / "out.h5")
    assert set(given) == {"a file object" if os.name == "nt" else "a path"}


@needs_the_fast_writer
@pytest.mark.parametrize("encoding", [{}, {"zlib": True}])
def test_hdf5_writes_where_it_is_told(tmp_path, monkeypatch, route, encoding):
    """By the fast writer or, for an encoding it can't write, by ``to_netcdf``.
    In memory no file on the disk is opened: Windows may not let HDF5 close one
    (the next test)"""
    dt = _small_tree()
    dt["g"]["x"].encoding = encoding
    with _what_hdf5_is_given(monkeypatch) as given:
        write_output_tree(dt, tmp_path / "out.h5")
    assert set(given) == {"a file object" if route == "in memory" else "a path"}


# Another program, played by this one: whenever HDF5 closes a file on the disk,
# the file is mapped into memory, and stays so. HDF5 has to shorten the file of
# this tree when it closes it
MAPPED_AT_THE_CLOSE = """
import mmap, os, sys
import h5py
import numpy as np
import xarray as xr
from scotty.data_io import write_output_tree

close, maps = h5py.File.close, []

def close_while_mapped(self):
    if self.id.valid and os.path.isfile(self.filename):
        self.flush()
        with open(self.filename, "rb") as file:
            maps.append(mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ))
    close(self)

h5py.File.close = close_while_mapped
variables = {f"v{i}": (("t",), i + np.arange(30.0)) for i in range(40)}
dt = xr.DataTree.from_dict({"g": xr.Dataset(variables)})
write_output_tree(dt, sys.argv[1])
print("written")
"""


@needs_the_fast_writer
@pytest.mark.skipif(os.name != "nt", reason="only Windows refuses to shorten it")
def test_a_file_mapped_by_another_program_does_not_crash_python(tmp_path):
    """In a child process, since a failed close can end Python with an access
    violation, which no ``except`` catches"""
    path = tmp_path / "out.h5"
    run = subprocess.run(
        [sys.executable, "-c", MAPPED_AT_THE_CLOSE, str(path)],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, f"exit code {run.returncode:#x}: {run.stderr[-2000:]}"
    assert run.stdout.split() == ["written"]
    with xr.open_datatree(path, engine="h5netcdf") as got:
        assert got["g"].sizes == {"t": 30} and len(got["g"].data_vars) == 40
    assert [p.name for p in tmp_path.iterdir()] == ["out.h5"]


@needs_the_fast_writer
@pytest.mark.parametrize("missing", ["when asked for", "while writing"])
def test_with_too_little_memory_the_file_is_written_on_the_disk(
    tmp_path, monkeypatch, in_memory, missing
):
    """By the fast writer too. If memory ran out while HDF5 wrote in it, Python
    could crash"""
    import scotty.data_io as data_io

    write_groups = data_io._write_groups

    reached = []

    def none_left(size):
        reached.append(size)
        raise MemoryError

    def none_left_in_memory(dt, file):
        if isinstance(file, io.BytesIO):
            file.write(b"half")
            reached.append(file)
            raise MemoryError
        write_groups(dt, file)

    if missing == "when asked for":
        monkeypatch.setattr(data_io, "bytes", none_left, raising=False)
    else:
        monkeypatch.setattr(data_io, "_write_groups", none_left_in_memory)
    handed_over = []
    monkeypatch.setattr(data_io, "_to_netcdf", lambda *args: handed_over.append(args))
    dt = _small_tree()
    dt.to_netcdf(tmp_path / "A.h5", engine="h5netcdf", invalid_netcdf=True)
    with _what_hdf5_is_given(monkeypatch) as given:
        write_output_tree(dt, tmp_path / "B.h5")
    assert len(reached) == 1
    assert set(given) == {"a path"} and not handed_over
    _assert_same(_describe(tmp_path / "A.h5"), _describe(tmp_path / "B.h5"))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["A.h5", "B.h5"]


@needs_the_fast_writer
def test_the_memory_asked_for(tmp_path, monkeypatch, in_memory):
    """Three times the size of the arrays plus 16 MiB, before HDF5 is given
    anything"""
    import scotty.data_io as data_io

    asked = []
    monkeypatch.setattr(
        data_io, "bytes", lambda n: asked.append((n, list(given))), raising=False
    )
    dt = xr.DataTree.from_dict({"g": xr.Dataset({"x": (("t",), np.zeros(10**6))})})
    with _what_hdf5_is_given(monkeypatch) as given:
        write_output_tree(dt, tmp_path / "out.h5")
    assert asked == [(24_000_000 + 2**24, [])] and given


@needs_the_fast_writer
@pytest.mark.parametrize("encoding", [{}, {"zlib": True}])
@pytest.mark.parametrize("error", [TypeError, OSError, MemoryError])
def test_the_disk_is_tried_last(
    tmp_path, monkeypatch, caplog, in_memory, error, encoding
):
    """If writing in memory fails, by the fast writer and by ``to_netcdf``, so
    that a finished run's output isn't lost where the disk would do"""
    dt = _small_tree()
    dt["g"]["x"].encoding = encoding
    dt.to_netcdf(tmp_path / "A.h5", engine="h5netcdf", invalid_netcdf=True)
    with (
        caplog.at_level("WARNING", logger="scotty.data_io"),
        _what_hdf5_is_given(monkeypatch, refuse=error("not in memory")) as given,
    ):
        write_output_tree(dt, tmp_path / "B.h5")
    assert given[0] == "a file object" and given[-1] == "a path"
    assert ("writing it on the disk" in caplog.text) == (error is not MemoryError)
    _assert_same(_describe(tmp_path / "A.h5"), _describe(tmp_path / "B.h5"))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["A.h5", "B.h5"]


def test_a_drive_that_refuses_permissions_still_gets_the_file(tmp_path, monkeypatch):
    """The earlier file's permissions can't be copied on some mounted drives"""

    def refuse(source, target):
        raise PermissionError(errno.EPERM, "Operation not permitted", target)

    path = tmp_path / "out.h5"
    path.write_bytes(b"old")
    monkeypatch.setattr(shutil, "copymode", refuse)
    write_output_tree(_small_tree(), path)
    with xr.open_datatree(path, engine="h5netcdf") as got:
        xr.testing.assert_identical(got.load(), _small_tree())
    assert [p.name for p in tmp_path.iterdir()] == ["out.h5"]


def _write_half(path_or_file):
    if isinstance(path_or_file, io.BytesIO):
        path_or_file.write(b"half")
    else:
        with open(path_or_file, "wb") as f:
            f.write(b"half")


def _small_tree():
    return xr.DataTree.from_dict({"g": xr.Dataset({"x": (("t",), np.arange(3.0))})})


@needs_the_fast_writer
def test_the_fast_writer_is_used(tmp_path, monkeypatch, route):
    """Where xarray has what it needs, a run's output is not handed over: the
    comparisons above would otherwise compare ``to_netcdf`` with itself"""
    import scotty.data_io as data_io

    # (an error raised here instead would be caught, and the other route tried)
    write_groups, to_netcdf, done = data_io._write_groups, data_io._to_netcdf, []

    def note(dt, file):
        write_groups(dt, file)
        done.append("in memory" if isinstance(file, io.BytesIO) else "on the disk")

    def note_hand_over(dt, file):
        done.append("handed over")
        to_netcdf(dt, file)

    monkeypatch.setattr(data_io, "_write_groups", note)
    monkeypatch.setattr(data_io, "_to_netcdf", note_hand_over)
    _synthetic(tmp_path)
    assert done == [route]


@needs_the_fast_writer
@pytest.mark.parametrize("error", [AttributeError, OSError])
@pytest.mark.parametrize("where", ["_write_groups", "_has_child_stores"])
def test_an_unforeseen_failure_is_handed_over(
    tmp_path, monkeypatch, caplog, route, where, error
):
    """With a warning, and the file is ``to_netcdf``'s, on the same route: a
    failure while writing, or in looking for what xarray has. h5py raises
    OSError also where the disk isn't at fault"""
    import scotty.data_io as data_io

    def fail(*args):
        if args:
            _write_half(args[1])
        raise error("no such method")

    monkeypatch.setattr(data_io, where, fail)
    dt = _small_tree()
    dt.to_netcdf(tmp_path / "A.h5", engine="h5netcdf", invalid_netcdf=True)
    with (
        caplog.at_level("WARNING", logger="scotty.data_io"),
        _what_hdf5_is_given(monkeypatch) as given,
    ):
        write_output_tree(dt, tmp_path / "B.h5")
    assert "no such method" in caplog.text
    assert set(given) == {"a file object" if route == "in memory" else "a path"}
    _assert_same(_describe(tmp_path / "A.h5"), _describe(tmp_path / "B.h5"))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["A.h5", "B.h5"]


@needs_the_fast_writer
def test_a_folder_that_refuses_the_file_fails_at_once(tmp_path, monkeypatch, route):
    """The file is tried once (`tempfile.mkstemp` tries again without end on
    Windows), and the error is passed on"""
    import scotty.data_io as data_io

    tried = []

    def refuse(name, mode):
        # The file is made here, and not before
        assert not os.path.exists(name)
        tried.append(name)
        raise PermissionError(errno.EACCES, "no write access", name)

    monkeypatch.setattr(data_io, "open", refuse, raising=False)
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
