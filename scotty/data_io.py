# -*- coding: utf-8 -*-
# Copyright 2018 - 2023, Valerian Hall-Chen and the Scotty contributors
# SPDX-License-Identifier: GPL-3.0

"""The output: the datasets made from the inputs and the solver, and which group
of the output each variable is stored in"""

from __future__ import annotations

import contextlib
import errno
import io
import logging
import numpy as np
import os
import shutil
import time
from typing import BinaryIO, Callable, Dict, Optional, Tuple, TYPE_CHECKING
import uuid
import xarray as xr

# Only for type hints: scotty.checks imports scotty.compat, which imports this
if TYPE_CHECKING:
    from scotty.checks import Parameters, VALID_FIELDS

log = logging.getLogger(__name__)

CYLINDRICAL_VECTOR_COMPONENTS = ["R", "zeta", "Z"]
CARTESIAN_VECTOR_COMPONENTS = ["X", "Y", "Z"]
FIELD_ALIGNED_COMPONENTS = ["u1", "u2", "b"]
SOLUTION_COMPONENTS = ["solution_1", "solution_2", "solution_3"]


def dict_to_dataset(data_dict: dict, data_coords: dict) -> xr.Dataset:
    r"""An `xarray.Dataset` from a dict of variables and a dict of
    coordinates, as `inputs_to_dicts` and `solver_output_to_dicts` return."""
    return xr.Dataset(data_dict, data_coords)


def inputs_to_dicts(params: Parameters, field: VALID_FIELDS) -> Tuple[dict, dict]:
    r"""The variables and coordinates of the output's ``inputs`` group: the
    inputs of the run as checked by `scotty.checks.Parameters` (with paths and
    the field and profile methods as strings, since netCDF can store neither
    `None` nor objects), and the field's grid."""
    cart = params.cartesian_flag

    inputs_dict = {
        # Main parameters
        "geometry": params.geometry,
        "poloidal_launch_angle_Torbeam": params.poloidal_launch_angle_deg_Torbeam,
        "toroidal_launch_angle_Torbeam": params.toroidal_launch_angle_deg_Torbeam,
        "launch_freq_GHz": params.launch_frequency_GHz,
        "launch_angular_frequency": params.launch_angular_frequency,
        "launch_wavenumber": params.launch_wavenumber,
        "launch_beam_width": params.launch_beam_width,
        "launch_beam_curvature": params.launch_beam_curvature,
        "launch_position": params.q_launch,
        "mode_flag": params.mode_flag_launch,
        # Solver settings and finite-difference parameters
        "ray_tracing_flag": params.ray_tracing_flag,
        "launch_flag": params.launch_flag,
        # As a string, since netCDF cannot store `None`
        "Psi_BC_flag": str(params.Psi_BC_flag),
        "relativistic_flag": params.relativistic_flag,
        "first_harmonic_flag": params.first_harmonic_flag,
        "second_harmonic_flag": params.second_harmonic_flag,
        "upper_hybrid_flag": params.upper_hybrid_flag,
        "auto_delta_sign": params.auto_delta_sign,
        "derivative_method": params.derivative_method,
        "solver_method": params.solver_method,
        **({"delta_X": params.delta_X} if cart else {"delta_R": params.delta_R}),
        **({"delta_Y": params.delta_Y} if cart else {}),
        "delta_Z": params.delta_Z,
        **(
            {"delta_K_X": params.delta_K_X} if cart else {"delta_K_R": params.delta_K_R}
        ),
        **(
            {"delta_K_Y": params.delta_K_Y}
            if cart
            else {"delta_K_zeta": params.delta_K_zeta}
        ),
        "delta_K_Z": params.delta_K_Z,
        "len_tau": params.len_tau,
        "rtol": params.rtol,
        "atol": params.atol,
        "poloidal_flux_enter": params.poloidal_flux_enter,
        "poloidal_flux_zero_density": params.poloidal_flux_zero_density,
        "poloidal_flux_zero_temperature": params.poloidal_flux_zero_temperature,
        # Data input and output arguments
        "find_B_method": str(params.find_B_method),
        # The paths of the files that the run read, as strings ("None" for
        # none), since netCDF cannot store `None`
        # A field object read from a file by a constructor (for example
        # `EFITField.from_MAST_saved`) records the file and the time it took
        "magnetic_data_path": str(
            getattr(field, "data_file", None) or params.magnetic_data_path
        ),
        # NaN for a file with one time, or no file
        "magnetic_data_time": float(
            np.nan
            if getattr(field, "data_time", None) is None
            else getattr(field, "data_time")
        ),
        "interp_order_magnetic": params.interp_order_magnetic,  # int
        "interp_smoothing_magnetic": params.interp_smoothing_magnetic,
        "ne_data_path": str(params.ne_data_path),
        "interp_order_ne": params.interp_order_ne,
        "interp_smoothing_ne": params.interp_smoothing_ne,
        # "density_fit_parameters": params.density_fit_parameters, # TODO: netCDF cannot serialise (int, WindowsPath)
        # As strings, since the methods can be ProfileFit objects, which
        # netCDF cannot serialise (as for `find_B_method` above)
        "density_fit_method": str(params.density_fit_method),
        "Te_data_path": str(params.Te_data_path),
        "interp_order_Te": params.interp_order_Te,
        "interp_smoothing_Te": params.interp_smoothing_Te,
        # "temperature_fit_parameters": params.temperature_fit_parameters, # TODO: netCDF cannot serialise (int, WindowsPath)
        "temperature_fit_method": str(params.temperature_fit_method),
        "output_path": str(params.output_path),
        "output_filename_suffix": params.output_filename_suffix,
        # Plotting arguments
        "figure_flag": params.figure_flag,
        "analysis_flag": params.analysis_flag,
        "dbs_analysis_flag": params.dbs_analysis_flag,
    }
    # A plasma launch starts from the user's K and Psi (Cartesian, lab
    # frame), so keep them to make the run reproducible from its output
    if params.launch_flag == "plasma":
        inputs_dict["plasmaLaunch_K_cartesian"] = (
            ["col_cart"],
            np.asarray(params.K_plasmaLaunch_cartesian, dtype=float),
        )
        if not params.ray_tracing_flag:
            inputs_dict["plasmaLaunch_Psi_3D_lab_cartesian"] = (
                ["row_cart", "col_cart"],
                np.asarray(params.Psi_3D_plasmaLaunch_labframe_cartesian),
            )
    inputs_coords = {
        **({"X": field.X_coord} if cart else {"R": field.R_coord}),  # type: ignore
        **({"Y": field.Y_coord} if cart else {}),  # type: ignore
        "Z": field.Z_coord,
        "row": ["X", "Y", "Z"] if cart else ["R", "zeta", "Z"],
        "col": ["X", "Y", "Z"] if cart else ["R", "zeta", "Z"],
    }

    return inputs_dict, inputs_coords


def solver_output_to_dicts(params: Parameters) -> Tuple[dict, dict]:
    r"""The variables and coordinates of the output's ``solver`` group: q, K
    and Psi along the beam, in both coordinate systems, with the launch, entry
    and initial values and the solver's status. In cylindrical coordinates,
    ``K_zeta`` is the toroidal mode number, not the toroidal component of K
    (which is ``K_zeta / R``)."""
    cart = params.cartesian_flag
    btf = not params.ray_tracing_flag
    solver_output_dict = {
        # launch stuff
        "q_launch_cartesian": (["col_cart"], params.q_launch_cartesian),
        "q_launch_cylindrical": (["col_cyld"], params.q_launch_cylindrical),
        "K_launch_cartesian": (["col_cart"], params.K_launch_cartesian),
        "K_launch_cylindrical": (["col_cyld"], params.K_launch_cylindrical),
        **(
            {
                "Psi_3D_launch_labframe_cartesian": (
                    ["row_cart", "col_cart"],
                    params.Psi_3D_launch_labframe_cartesian,
                )
            }
            if btf
            else {}
        ),
        **(
            {
                "Psi_3D_launch_labframe_cylindrical": (
                    ["row_cyld", "col_cyld"],
                    params.Psi_3D_launch_labframe_cylindrical,
                )
            }
            if btf
            else {}
        ),
        # entry stuff
        # for q and K, entry and initial are the same
        **(
            {
                "Psi_3D_entry_labframe_cartesian": (
                    ["row_cart", "col_cart"],
                    params.Psi_3D_entry_labframe_cartesian,
                )
            }
            if btf
            else {}
        ),
        **(
            {
                "Psi_3D_entry_labframe_cylindrical": (
                    ["row_cyld", "col_cyld"],
                    params.Psi_3D_entry_labframe_cylindrical,
                )
            }
            if btf
            else {}
        ),
        # initial stuff
        "q_initial_cartesian": (["col_cart"], params.q_initial_cartesian),
        "q_initial_cylindrical": (["col_cyld"], params.q_initial_cylindrical),
        "K_initial_cartesian": (["col_cart"], params.K_initial_cartesian),
        "K_initial_cylindrical": (["col_cyld"], params.K_initial_cylindrical),
        **(
            {
                "Psi_3D_initial_labframe_cartesian": (
                    ["row_cart", "col_cart"],
                    params.Psi_3D_initial_labframe_cartesian,
                )
            }
            if btf
            else {}
        ),
        **(
            {
                "Psi_3D_initial_labframe_cylindrical": (
                    ["row_cyld", "col_cyld"],
                    params.Psi_3D_initial_labframe_cylindrical,
                )
            }
            if btf
            else {}
        ),
        "e_hat_initial": (["col_field"], params.e_hat_initial),
        "mode_flag_initial": params.mode_flag_initial,
        "mode_index": params.mode_index,
        "distance_from_launch_to_entry": params.distance_from_launch_to_entry,
        # general solver stuff
        "solver_status": params.solver_status,
        "solver_nfev": params.solver_nfev,
        "solver_duration": params.solver_duration,
        "tau_leave": params.tau_leave,
        "left_plasma": params.left_plasma,
        # ray-tracing solver output
        "q_R_output": (["tau"], params.q_output_cylindrical.T[0]),
        "q_zeta_output": (["tau"], params.q_output_cylindrical.T[1]),
        "q_Z_output": (["tau"], params.q_output_cylindrical.T[2]),
        "q_output_cartesian": (["tau", "row_cart"], params.q_output_cartesian),
        "q_output_cylindrical": (["tau", "row_cyld"], params.q_output_cylindrical),
        "K_R_output": (["tau"], params.K_output_cylindrical.T[0]),
        "K_zeta_output": (["tau"], params.K_output_cylindrical.T[1]),
        "K_Z_output": (["tau"], params.K_output_cylindrical.T[2]),
        "K_output_cartesian": (["tau", "col_cart"], params.K_output_cartesian),
        "K_output_cylindrical": (["tau", "col_cyld"], params.K_output_cylindrical),
        "K_output_magnitude": (["tau"], params.K_output_magnitude),
        # beam-tracing solver output
        **(
            {
                "Psi_3D_output_labframe_cartesian": (
                    ["tau", "row_cart", "col_cart"],
                    params.Psi_3D_output_labframe_cartesian,
                )
            }
            if btf
            else {}
        ),
        **(
            {
                "Psi_3D_output_labframe_cylindrical": (
                    ["tau", "row_cyld", "col_cyld"],
                    params.Psi_3D_output_labframe_cylindrical,
                )
            }
            if btf
            else {}
        ),
    }
    solver_output_coords = {
        "tau": params.tau_output,
        "row_cart": CARTESIAN_VECTOR_COMPONENTS,
        "row_cyld": CYLINDRICAL_VECTOR_COMPONENTS,
        "col_cart": CARTESIAN_VECTOR_COMPONENTS,
        "col_cyld": CYLINDRICAL_VECTOR_COMPONENTS,
        "col_field": FIELD_ALIGNED_COMPONENTS,
    }

    return solver_output_dict, solver_output_coords


# The output's groups. The analysis functions make `analysis` and `dbs_analysis`;
# everything in `analysis` goes to `beam`, and everything in `dbs_analysis` goes
# to `diagnostics/dbs` except BEAM_FROM_DBS, which describe the beam rather than
# DBS and go to `beam`
BEAM_FROM_DBS = (
    "beam_waist",
    "binormal_hat",
    "cos_theta",
    "d_theta_d_tau",
    "det_Im_Psi_w",
    "k_perp1_hat",
    "normal_hat",
    "sin_theta",
    "theta",
    "xhat_dot_grad_bhat_dot_ghat",
    "xhat_dot_grad_bhat_dot_xhat",
    "xhat_dot_grad_bhat_dot_yhat",
    "yhat_dot_grad_bhat_dot_ghat",
    "yhat_dot_grad_bhat_dot_xhat",
    "yhat_dot_grad_bhat_dot_yhat",
)


def _split(ds: xr.Dataset, names: Tuple[str, ...]) -> Tuple[xr.Dataset, xr.Dataset]:
    """The variables of ``ds`` in ``names``, and the rest"""
    present = [name for name in names if name in ds.data_vars]
    return ds[present], ds.drop_vars(present)


def to_output_tree(
    inputs: xr.Dataset,
    solver_output: xr.Dataset,
    analysis: Optional[xr.Dataset] = None,
    dbs_analysis: Optional[xr.Dataset] = None,
) -> xr.DataTree:
    """The output's groups, from what the analysis functions make. Without
    ``analysis`` (``analysis_flag=False``) there is no ``beam`` group, and
    without ``dbs_analysis`` no ``diagnostics/dbs`` group"""
    groups = {"inputs": inputs, "solver": solver_output}
    if analysis is None:
        if dbs_analysis is not None:
            raise ValueError("The DBS analysis needs the beam analysis")
        return xr.DataTree.from_dict(groups)
    if dbs_analysis is None:
        groups["beam"] = analysis
        return xr.DataTree.from_dict(groups)
    from_dbs, dbs = _split(dbs_analysis, BEAM_FROM_DBS)
    # `analysis` has the path lengths as variables, `dbs_analysis` as coordinates
    from_dbs = from_dbs.drop_vars(
        [c for c in from_dbs.coords if c in analysis.data_vars]
    )
    groups["beam"] = xr.merge([analysis, from_dbs], join="exact", compat="override")
    groups["diagnostics/dbs"] = dbs
    return xr.DataTree.from_dict(groups)


def beam_group(dt: xr.DataTree) -> xr.DataTree:
    """The ``beam`` group of an output, or a ValueError saying why it is
    missing"""
    if "beam" not in dt.children:
        raise ValueError(
            "This output has no `beam` group: it was made with "
            "`analysis_flag=False`. Rerun with the analysis on"
        )
    return dt["beam"]


# Whether HDF5 writes the output file in memory: only on Windows, where it may
# not be able to close a file on the disk (see `write_output_tree`)
WRITE_IN_MEMORY = os.name == "nt"
# For how long `write_output_tree` tries to rename a complete file, in s
RENAME_PATIENCE = 5.0


def write_output_tree(dt: xr.DataTree, path) -> None:
    """Write ``dt`` to the netCDF-4 (HDF5) file ``path``, as
    ``dt.to_netcdf(path, engine="h5netcdf", invalid_netcdf=True)`` does, in
    a fifth to a quarter less time.

    The encoding is xarray's own: each group goes through xarray's
    ``H5NetCDFStore``, which adds the CF ``coordinates`` attributes (on the
    variables and, for coordinates no variable carries, on the group), the
    ``_FillValue`` of floats, bools as int8 with ``dtype="bool"``, and dates
    and strings as xarray writes them. Only the writing is done here: each
    variable is created with its data in one h5netcdf call, rather than
    created, looked up again and filled through xarray's array writer.
    ``tests/test_output_writer.py`` compares the two files at HDF5 level.

    It hands the whole tree to ``to_netcdf`` instead, so that the file is
    still the same, when xarray is older than 2025.9 (no
    ``get_child_store``), and when a variable carries a backend encoding
    that this writer doesn't honour (compression, chunks, ``contiguous``,
    ``_FillValue=None``: any tree read back from a file) or has a dtype it
    doesn't write. The arrays of `beam_me_up` have none of these.

    If the fast writer fails in a way not foreseen here (a later xarray may
    change the parts it uses), it logs a warning and hands over too, so that a
    finished run's output isn't lost.

    On Windows, HDF5 writes the file in memory, and ordinary Python saves it.
    HDF5 often shortens a file as it closes it, and Windows refuses that while
    another program (a virus scanner, say) has the file mapped into memory: the
    close would fail, and Python could crash. The file is written on the disk,
    where this can still happen, with xarray older than 2025.9, if there is too
    little free memory (three times the size of the tree's arrays plus 16 MiB
    is asked for), and if writing in memory fails. Python can crash in memory
    too, if another program takes the memory after it was asked for, or if the
    tree has about a thousand small variables or more, which need more than
    that. Linux and macOS shorten a mapped file on their own drives, so there
    HDF5 always writes on the disk. (On a Windows drive used from Linux, as in
    WSL, the close can still fail.)

    The file is saved under a short temporary name in the same folder and
    renamed to ``path`` only once it is complete, so a failed write leaves any
    earlier file at ``path`` as it was. Windows refuses the rename while
    another program has the new file or the earlier one open, so it is tried
    again for about `RENAME_PATIENCE` seconds. If it still fails, the complete file
    keeps its temporary name, which the error gives. Any other
    ``<8 hex digits>.partial`` may be incomplete: a process killed outright
    during the write (by the operating system, say, at a memory limit) can
    leave one, and so can a failed write whose file can't be removed. The
    folder needs room for both files while the write is under way. An earlier
    file's permissions are kept, where the drive allows it, and one that can't
    be written to is refused. If ``path`` is a symbolic link, the file it
    points to is replaced.

    Not done here, unlike ``to_netcdf``: the check for a ``/`` in variable
    names, the conversion of ``None`` names, and writing enum dtypes. Scotty's
    outputs have none of these.
    """
    # as `to_netcdf` normalises a path, with links followed
    path = os.path.realpath(os.path.expanduser(os.fspath(path)))
    # the rename would replace a read-only file
    if os.path.isfile(path) and not os.access(path, os.W_OK):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), path)
    contents = _write_in_memory(dt) if WRITE_IN_MEMORY else None
    file = _new_file_beside(path)
    partial = file.name
    try:
        with file:
            if contents is not None:
                file.write(contents.getbuffer())
        if contents is None:
            _write_file(dt, lambda: partial)
    except BaseException:
        # if another program has it open, so that Windows won't remove it, the
        # error to raise is still the first one
        with contextlib.suppress(OSError):
            os.remove(partial)
        raise
    if os.path.isfile(path):
        # not worth losing the file for, where a mounted drive refuses it
        with contextlib.suppress(OSError):
            shutil.copymode(path, partial)
    _rename_complete_file(partial, path)


def _new_file_beside(path: str) -> BinaryIO:
    """A new file ``<8 hex digits>.partial`` in the folder of ``path``, open for
    writing. A file that is already there is never opened"""
    # Not `tempfile.mkstemp`: on Windows it tries again, without end, in a folder
    # that can't be written to
    tries = 100
    while True:
        name = f"{uuid.uuid4().hex[:8]}.partial"
        try:
            return open(os.path.join(os.path.dirname(path), name), "xb")
        except FileExistsError:
            tries -= 1
            if not tries:
                raise


def _write_in_memory(dt: xr.DataTree) -> Optional[io.BytesIO]:
    """The contents of the file for `write_output_tree`, or None where it has
    to be written on the disk: xarray is older than 2025.9 (2025.8 could write
    in memory too, but that isn't tried), memory is short, or writing in memory
    failed"""
    try:
        with contextlib.suppress(Exception):  # for `_write_file` to report
            if not _has_child_stores():
                return None
        # If memory runs out as HDF5 writes there, Python can crash. So ask for
        # it first, and let go of it at once: HDF5 takes up to twice the file's
        # size plus 8 MB in the cases tried, of up to 400 variables, and more
        # for a thousand small ones. That another program takes the memory in
        # between can't be ruled out.
        bytes(3 * dt.nbytes + 2**24)
        return _write_file(dt, io.BytesIO)
    except MemoryError:
        return None
    except Exception as error:  # noqa: BLE001 - a finished run's output
        log.warning(
            "The output file could not be written in memory "
            f"({type(error).__name__}: {error}); writing it on the disk"
        )
        return None


def _write_file(dt: xr.DataTree, new_file: Callable):
    """Write ``dt`` into ``new_file()``, a path or an `io.BytesIO`, with the fast
    writer or, where that can't, with ``to_netcdf``. Returns the file"""
    file = new_file()
    try:
        if _has_child_stores():
            _write_groups(dt, file)
            return file
    except _NotHandledHere:
        pass
    except Exception as error:  # noqa: BLE001 - a finished run's output
        # not again in memory: Python could crash
        if isinstance(error, MemoryError) and isinstance(file, io.BytesIO):
            raise
        log.warning(
            "The fast writer of the output file failed "
            f"({type(error).__name__}: {error}); writing with `to_netcdf`"
        )
    file = new_file()
    _to_netcdf(dt, file)
    return file


def _rename_complete_file(partial: str, path: str) -> None:
    """Rename ``partial`` to ``path``, trying again for `RENAME_PATIENCE`
    seconds if that is refused. If it can't be done, ``partial`` stays"""
    give_up = time.monotonic() + RENAME_PATIENCE
    while True:
        try:
            os.replace(partial, path)
            return
        except OSError as error:
            if isinstance(error, PermissionError) and time.monotonic() < give_up:
                time.sleep(0.05)
                continue
            raise OSError(
                error.errno,
                "The output file is complete but could not be renamed "
                f"({error.strerror}); it keeps its temporary name",
                partial,
                getattr(error, "winerror", None),
                path,
            ) from error


def _has_child_stores() -> bool:
    """Whether xarray's ``H5NetCDFStore`` has ``get_child_store`` (2025.9 on)"""
    from xarray.backends import H5NetCDFStore

    return "get_child_store" in vars(H5NetCDFStore)


def _to_netcdf(dt: xr.DataTree, path_or_file) -> None:
    dt.to_netcdf(path_or_file, engine="h5netcdf", invalid_netcdf=True)


class _NotHandledHere(Exception):
    """A variable that `write_output_tree` leaves to ``to_netcdf``"""


def _write_groups(dt: xr.DataTree, file) -> None:
    """The fast writer of `write_output_tree`: every group of ``dt`` into the
    new HDF5 file ``file``, a path or a file object"""
    import h5py
    from xarray import conventions
    from xarray.backends import H5NetCDFStore
    from xarray.coding.strings import is_unicode_dtype

    root = H5NetCDFStore.open(file, mode="w", invalid_netcdf=True)
    try:
        for node in dt.subtree:
            at_root = node is dt
            dataset = node.to_dataset(inherit=at_root)
            store = root if at_root else root.get_child_store(node.path)
            variables, attributes = conventions.encode_dataset_coordinates(dataset)
            variables, attributes = store.encode(variables, attributes)
            store.set_attributes(attributes)
            store.set_dimensions(variables)
            group = store.ds
            # in xarray's order, so that the file lists its variables and
            # attributes as `to_netcdf`'s does (netCDF4-python, ncdump and
            # xarray's coordinate order all follow creation order). Writing
            # the dimension coordinates first would save another tenth of
            # the time but reorder the listing.
            for name in variables:
                variable = variables[name]
                # what is left after xarray's encoders: only dtype=str (as
                # `_nc4_dtype` allows) and where the data came from
                extra = set(variable.encoding) - {"source", "original_shape"}
                if variable.encoding.get("dtype") is str:
                    extra.discard("dtype")
                if extra:
                    raise _NotHandledHere(f"{node.path}/{name}: {sorted(extra)}")
                attrs = dict(variable.attrs)
                fillvalue = attrs.pop("_FillValue", None)
                data = np.asarray(variable.data)
                # as xarray's `_nc4_dtype`: unicode, or object strings, or an
                # encoding of dtype=str, become variable-length strings
                if variable.encoding.get("dtype") is str or is_unicode_dtype(
                    data.dtype
                ):
                    dtype, data = h5py.string_dtype(), data.astype(object)
                elif data.dtype.kind in "iufcS":
                    dtype = data.dtype
                else:
                    raise _NotHandledHere(f"{node.path}/{name}: {data.dtype}")
                h5var = group.create_variable(
                    name,
                    dimensions=variable.dims,
                    dtype=dtype,
                    data=data,
                    fillvalue=fillvalue,
                )
                for key, value in attrs.items():
                    h5var.attrs[key] = value
    finally:
        root.close()


def from_output_tree(dt: xr.DataTree) -> Dict[str, xr.Dataset]:
    """What `to_output_tree` was given, by name. The analysis groups are
    absent from a run made with ``analysis_flag`` or ``dbs_analysis_flag``
    off, and so are their entries here"""
    groups = {
        "inputs": dt["inputs"].to_dataset(),
        "solver_output": dt["solver"].to_dataset(),
    }
    if "beam" not in dt.children:
        return groups
    beam = dt["beam"].to_dataset()
    if "diagnostics" not in dt.children or "dbs" not in dt["diagnostics"].children:
        groups["analysis"] = beam
        return groups
    from_dbs, analysis = _split(beam, BEAM_FROM_DBS)
    groups["analysis"] = analysis
    groups["dbs_analysis"] = xr.merge(
        [dt["diagnostics/dbs"].to_dataset(), from_dbs], join="exact", compat="override"
    )
    return groups
