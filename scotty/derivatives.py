# -*- coding: utf-8 -*-
# Copyright 2018 - 2023, Valerian Hall-Chen and the Scotty contributors
# SPDX-License-Identifier: GPL-3.0

import numpy as np

from typing import Callable, Dict, List, Optional, Tuple, Union
from scotty.typing import ArrayLike, FloatArray

import functools
from typing import cast


def _maybe_bytes(arg):
    """Return either ``arg`` as bytes if possible, or just ``arg``"""
    try:
        return arg.tobytes()
    except AttributeError:
        try:
            return _maybe_bytes(arg.data)
        except AttributeError:
            return arg


def cache(func):
    """Simple caching of a function compatible with numpy array arguments"""
    hits = misses = 0

    @functools.wraps(func)
    def wrapper_cache(*args, **kwargs):
        nonlocal hits, misses
        # Keyed on the arguments themselves, not on their hash, so that two
        # points whose hashes collide can't share a result
        cache_key = (
            tuple(map(_maybe_bytes, args)),
            tuple((k, _maybe_bytes(v)) for k, v in kwargs.items()),
        )

        try:
            result = wrapper_cache.cache[cache_key]  # type: ignore
            hits += 1
        except KeyError:
            result = func(*args, **kwargs)
            wrapper_cache.cache[cache_key] = result  # type: ignore
            misses += 1

        return result

    def cache_info():
        """Return some information on cache usage by this function"""
        nonlocal hits, misses
        return {"hits": hits, "misses": misses}

    wrapper_cache.cache = {}  # type: ignore
    wrapper_cache.cache_info = cache_info  # type: ignore
    return wrapper_cache


Stencil = Dict[Tuple, float]

STENCILS: Dict[str, Stencil] = {
    "d1_FFD2": {(0,): -3 / 2, (1,): 2, (2,): -0.5},
    "d2_FFD2": {(0,): 2, (1,): -5, (2,): 4, (3,): -1},
    "d1_CFD2": {(-1,): -0.5, (1,): 0.5},
    "d1_CFD4": {(-2,): 1 / 12, (-1,): -2 / 3, (1,): 2 / 3, (2,): -1 / 12},
    "d2_CFD2": {(-1,): 1, (0,): -2, (1,): 1},
    "d1d1_FFD_FFD2": {
        (0, 0): 2.25,
        (0, 1): -3,
        (0, 2): 0.75,
        (1, 0): -3,
        (1, 1): 4,
        (1, 2): -1,
        (2, 0): 0.75,
        (2, 1): -1,
        (2, 2): 0.25,
    },
    "d1d1_FFD_CFD2": {
        (0, -1): 0.25,
        (0, 0): 1,
        (0, 1): -1.25,
        (1, 0): -2,
        (1, 1): 2,
        (2, -1): -0.25,
        (2, 0): 1,
        (2, 1): -0.75,
    },
    "d1d1_CFD_CFD2": {
        (1, 1): 0.25,
        (1, -1): -0.25,
        (-1, 1): -0.25,
        (-1, -1): 0.25,
    },
}
"""Finite difference stencils for `derivative`.

The second-derivative stencils are optimised for minimal function evaluations.

The naming scheme here is ``<order>_<kind><error>`` with:

- ``<order>`` is ``d<n>`` for the ``n``th derivative, and this is repeated for
  multiple dimensions
- ``<kind>`` is either ``FFD`` for forward finite difference or ``CFD`` for
  central finite difference, again repeated for each dimension
- ``<error>`` is the order of the error scaling

So ``d1d1_FFD_CFD2`` is the first mixed-derivative of two dimensions, using
forward differences for the first dimension and central for the second, with
second-order error overall
"""

_derivative_function_cache: Dict[Callable, Callable] = {}


def clear_derivative_cache() -> None:
    """Forget every cached function and evaluation used by `derivative`.

    The cache holds each wrapped function (for example a field's spline
    function) and every point it was evaluated at, so without clearing it
    grows with every run in the same process. `beam_me_up` clears it at the
    start and end of each run.
    """
    _derivative_function_cache.clear()


def _resolve_stencil(
    dims: Union[str, Tuple[str, ...]],
    args: Dict[str, ArrayLike],
    spacings: Union[float, Dict[str, float]],
    stencil: Optional[str],
) -> Tuple[Tuple[str, ...], Dict[str, float], List[float], Stencil]:
    """Check the arguments of a derivative and look up its stencil.

    Returns the dimensions with a repeated one removed (second derivatives in
    one dimension), the spacings as a dict, the step size for each of the
    original ``dims`` (their product divides the weighted sum), and the
    stencil itself. Shared by `derivative` and `stencil_derivatives`.
    """
    # Ensure that dims is a tuple
    if isinstance(dims, str):
        dims = (dims,)

    for dim in dims:
        if dim not in args:
            raise ValueError(f"Dimension '{dim}' not in 'args' ({list(args.keys())})")

    if not isinstance(spacings, dict):
        default_spacing = spacings
        spacings = {dim: default_spacing for dim in dims}

    # Collect the relative spacings for the derivative dimensions
    dim_spacings = [spacings[dim] for dim in dims]
    # For second order derivatives, remove repeated dimensions. We need to do
    # this after getting the list of step sizes so that this is correct for
    # second order derivatives
    if len(dims) == 2 and dims[1] == dims[0]:
        dims = (dims[0],)

    if stencil is None:
        if len(dims) == 2:
            stencil = "d1d1_CFD_CFD2"
        elif len(dim_spacings) == 2:
            stencil = "d2_CFD2"
        elif len(dim_spacings) == 1:
            stencil = "d1_CFD2"
        else:
            raise ValueError(
                f"No stencil given and unsupported derivative order (dims={dims})"
            )

    try:
        stencil_ = STENCILS[stencil]
    except KeyError:
        raise ValueError(
            f"Unknown stencil name '{stencil}', expected one of {list(STENCILS.keys())}"
        )

    return dims, spacings, dim_spacings, stencil_


def derivative(
    func: Callable,
    dims: Union[str, Tuple[str, ...]],
    args: Dict[str, ArrayLike],
    spacings: Union[float, Dict[str, float]] = 1e-8,
    stencil: Optional[str] = None,
    use_cache: bool = True,
) -> ArrayLike:
    """Partial derivative of a function along one or more of its arguments.

    Currently this can take partial derivatives in one or two arguments, given
    by ``dims`` and evaluated at ``args``. The arguments to ``func`` must be
    exactly the keys of ``args``, and ``func`` must be able to take them as
    keyword arguments.

    The function will be evaluated at points around ``args`` given by the
    integer offsets in the stencil multiplied by the step size in each dimension
    given in ``spacings``.

    By default, calls to ``func`` with a given set of arguments will be cached,
    which enables re-use of evaluation points across multiple derivatives. This
    is particularly useful when needing to take partial derivatives in many
    directions. However, if ``func`` has side effects, such as printing
    variables, these will not work, and you should set ``use_cache = False``.

    Parameters
    ----------
    func : callable
        Function to take the derivative of
    dims : str or tuple of str
        The name(s) of the dimension(s) to take the derivative along. ``dims``
        must appear in the keys of ``args``. For second derivatives in one
        dimension, pass a tuple with the argument name repeated, for example
        ``("x", "x")`` for the second derivative in ``x``
    args : dict
        Arguments to ``func`` at the point to evaluate the derivative
    spacings : float or dict, default 1e-8
        Step size for derivative. If a single float, used for all dimensions,
        otherwise if a mapping of dimension names to step size then the keys
        must be identical to those of ``dims``
    stencil : str, optional
        Stencil name (see `STENCILS` for supported stencils). Defaults to
        second-order central differences
    use_cache : bool, default True
        If true, then wraps ``func`` with the decorator `cache`

    Returns
    -------
    ArrayLike
        Derivative of ``func`` evaluated at ``args``

    Examples
    --------
    >>> derivative(lambda x: np.sin(x), "x", {"x": 0.0})
    1.0

    >>> round(derivative(lambda x, y: np.sin(x) * y**2, ("x", "y"), {"x": 0.0, "y": 2.0}), 6)
    4.0

    """

    dims, spacings, dim_spacings, stencil_ = _resolve_stencil(
        dims, args, spacings, stencil
    )

    # Retrieve or create a version of the user function that caches results
    global _derivative_function_cache
    if use_cache:
        try:
            cached_func = _derivative_function_cache[func]
        except KeyError:
            cached_func = cache(func)
            _derivative_function_cache[func] = cached_func
    else:
        cached_func = func

    # We need an array with a shape compatible with input arrays in `args`
    full_result = None

    # Now we can actually compute the derivative
    for stencil_offsets, weight in stencil_.items():
        offsets = dict(zip(dims, stencil_offsets))
        # Convert integer offsets to absolute positions
        coords = {
            dim: start + offsets.get(dim, 0) * spacings.get(dim, 0.0)
            for dim, start in args.items()
        }
        result = weight * cached_func(**coords)
        if full_result is None:
            full_result = np.zeros_like(result)
        full_result += result

    # If float, return float
    # If FloatArray, return FloatArray
    final_result = cast(FloatArray, full_result) / np.prod(dim_spacings)
    return final_result.squeeze()
    # if isinstance(final_result, np.ndarray) and final_result.shape == (1,): return np.float64(final_result)
    # else: return final_result


def stencil_derivatives(
    func: Callable,
    requests: Dict[str, Tuple[Union[str, Tuple[str, ...]], Optional[str]]],
    args: Dict[str, ArrayLike],
    spacings: Union[float, Dict[str, float]] = 1e-8,
) -> Dict[str, ArrayLike]:
    """Several partial derivatives of a function from a single call to it.

    Gives the same derivatives as calling `derivative` once for each entry of
    ``requests``, but collects the distinct stencil points of all of them and
    evaluates ``func`` at every point in one call, with the points stacked
    along a new leading axis and flattened. Each derivative is then the same
    weighted sum, in the same order, as in `derivative`.

    ``func`` must be elementwise in its arguments: given 1D arrays of equal
    length, it returns a 1D array of that length whose ``i`` th element depends
    only on the ``i`` th elements of the arguments. The arguments in ``args``
    may be scalars or arrays of any broadcastable shapes.

    Calling ``func`` once with arrays, rather than once per point, removes the
    Python overhead of the per-point calls, which for `Hamiltonian` was most
    of the cost of a derivative set. Values of ``func`` are not cached: points
    are shared between the derivatives of one call by their integer offsets,
    and not between calls. Only the plan (the offsets and weights, which
    depend on ``requests``, the argument names and ``spacings``) is cached.

    ``func`` is evaluated at every stencil point of every point of ``args`` at
    once, so memory grows with the number of distinct offsets: 47 for the
    first and second derivatives of `Hamiltonian` in cylindrical coordinates.

    The values of ``spacings`` must be hashable (floats, not arrays), since the
    plan is cached on them.

    Parameters
    ----------
    func : callable
        Elementwise function to take the derivatives of
    requests : dict
        Maps an output name to ``(dims, stencil)``, as the arguments of the
        same names in `derivative`
    args : dict
        Arguments to ``func`` at the point(s) to evaluate the derivatives at
    spacings : float or dict, default 1e-8
        Step size in each dimension, as in `derivative`

    Returns
    -------
    dict
        The derivatives, under the names of ``requests``

    Examples
    --------
    >>> d = stencil_derivatives(
    ...     lambda x, y: np.sin(x) * y**2,
    ...     {"dx": ("x", None), "dxdy": (("x", "y"), None)},
    ...     {"x": 0.0, "y": 2.0},
    ...     1e-4,
    ... )
    >>> round(float(d["dx"]), 6), round(float(d["dxdy"]), 6)
    (4.0, 4.0)
    """
    names = tuple(args)
    if not isinstance(spacings, dict):
        spacings = {name: spacings for name in names}

    # Lists of dims, which `derivative` accepts, become tuples for the cache key
    request_key = tuple(
        (output, (tuple(dims) if isinstance(dims, list) else dims, stencil))
        for output, (dims, stencil) in requests.items()
    )
    offsets, plans = _stencil_plan(request_key, names, tuple(spacings.items()))
    steps = np.array([spacings.get(name, 0.0) for name in names])

    # Stack the starting point along a leading axis of the arguments, then add
    # the offsets: start + offset * step, the same arithmetic as in `derivative`
    starts = np.stack(np.broadcast_arrays(*(np.asarray(args[name]) for name in names)))
    shape = starts.shape[1:]
    trailing = (slice(None), slice(None)) + (None,) * len(shape)
    coords = starts[None] + (offsets * steps)[trailing]  # (points, args, *shape)
    stacked = {name: coords[:, i].reshape(-1) for i, name in enumerate(names)}
    values = np.asarray(func(**stacked)).reshape((len(offsets),) + shape)

    result = {}
    for output, (terms, denominator) in plans.items():
        full_result = np.zeros_like(values[0])
        for index, weight in terms:
            full_result += weight * values[index]
        result[output] = (full_result / denominator).squeeze()
    return result


@functools.lru_cache(maxsize=64)
def _stencil_plan(requests, names, spacings):
    """The distinct stencil points of a set of derivatives, as integer offsets
    in every argument, and for each derivative its ``(point, weight)`` terms and
    the product of its step sizes. Depends on the requests, the argument names
    and the spacings, which together form the cache key.
    """
    spacings = dict(spacings)
    point_index: Dict[Tuple[int, ...], int] = {}
    plans = {}
    for output, (dims, stencil) in requests:
        dims_, _, dim_spacings, stencil_ = _resolve_stencil(
            dims, dict.fromkeys(names), spacings, stencil
        )
        terms = []
        for stencil_offsets, weight in stencil_.items():
            offsets = dict(zip(dims_, stencil_offsets))
            key = tuple(offsets.get(name, 0) for name in names)
            index = point_index.setdefault(key, len(point_index))
            terms.append((index, weight))
        plans[output] = (terms, np.prod(dim_spacings))
    return np.array(list(point_index), dtype=int), plans
