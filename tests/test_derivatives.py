import numpy as np
import numpy.testing as npt
import scotty.derivatives as derivatives_module
from scotty.derivatives import (
    derivative,
    cache,
    clear_derivative_cache,
    stencil_derivatives,
)
from time import sleep, time_ns


def test_first_derivative():
    result = derivative(lambda x: np.sin(x), "x", {"x": 0.0})

    assert np.isclose(result, 1.0)


def test_2D_derivative():
    result = derivative(lambda x, y: np.sin(x) * y**2, ("x", "y"), {"x": 0.0, "y": 2.0})
    assert np.isclose(result, 4.0)


@cache
def add_points(x, y, z):
    sleep(0.5)
    return x + y + z


def test_cache_free_function():
    start = time_ns()
    result1 = add_points(np.array([1, 2, 3]), np.array([1, 2, 3]), 2.1)
    end = time_ns()
    time1 = end - start

    start = time_ns()
    result2 = add_points(np.array([1, 2, 3]), np.array([1, 2, 3]), 2.1)
    end = time_ns()
    time2 = end - start

    expected = np.array([4.1, 6.1, 8.1])

    npt.assert_array_equal(result1, expected)
    npt.assert_array_equal(result2, expected)
    # First call should be slow, second much faster
    assert time1 >= 5e8
    assert time2 < 1e6


class ObjectWithMethod:
    def __init__(self, x):
        self.x = x

    @cache
    def add_points(self, y, z):
        sleep(0.5)
        return self.x + y + z


def test_cache_method():
    foo = ObjectWithMethod(np.array([2, 3, 4]))

    start = time_ns()
    result1 = foo.add_points(np.array([1, 2, 3]), 2.1)
    end = time_ns()
    time1 = end - start

    start = time_ns()
    result2 = foo.add_points(np.array([1, 2, 3]), 2.1)
    end = time_ns()
    time2 = end - start

    expected = np.array([5.1, 7.1, 9.1])

    npt.assert_array_equal(result1, expected)
    npt.assert_array_equal(result2, expected)
    # First call should be slow, second much faster
    assert time1 >= 5e8
    assert time2 < 1e6


class Functor:
    def __init__(self, x):
        self.x = x

    @cache
    def __call__(self, y, z):
        sleep(0.5)
        return self.x + y + z


def test_cache_functor():
    foo = Functor(np.array([2, 3, 4]))

    start = time_ns()
    result1 = foo(np.array([1, 2, 3]), 2.1)
    end = time_ns()
    time1 = end - start

    start = time_ns()
    result2 = foo(np.array([1, 2, 3]), 2.1)
    end = time_ns()
    time2 = end - start

    expected = np.array([5.1, 7.1, 9.1])

    npt.assert_array_equal(result1, expected)
    npt.assert_array_equal(result2, expected)
    # First call should be slow, second much faster
    assert time1 >= 5e8
    assert time2 < 1e6


def test_clear_derivative_cache():
    """The cache keeps every wrapped function and its evaluations until cleared"""

    def f(x):
        return x**2

    derivative(f, "x", {"x": np.array([1.0, 2.0])})
    assert f in derivatives_module._derivative_function_cache
    clear_derivative_cache()
    assert derivatives_module._derivative_function_cache == {}
    # Still works, and gives the same answer, after clearing
    npt.assert_allclose(derivative(f, "x", {"x": 3.0}), 6.0, rtol=1e-6)
    clear_derivative_cache()


def _smooth(x, y, z):
    """An elementwise function with every kind of mixed partial, for the stencil tests"""
    return np.exp(-(x**2)) * np.cos(y) * (1 + z**3) + x * y * z


STENCIL_REQUESTS = {
    "d1_FFD2": (("x",), "d1_FFD2"),
    "d1_CFD2": (("y",), "d1_CFD2"),
    "d2_FFD2": (("x", "x"), "d2_FFD2"),
    "d2_CFD2": (("z", "z"), "d2_CFD2"),
    "d1d1_FFD_FFD2": (("x", "y"), "d1d1_FFD_FFD2"),
    "d1d1_FFD_CFD2": (("x", "z"), "d1d1_FFD_CFD2"),
    "d1d1_CFD_CFD2": (("y", "z"), "d1d1_CFD_CFD2"),
}


def test_stencil_derivatives_matches_derivative_for_arrays():
    # Same points, same weights, same order of summation: bit-identical to
    # one `derivative` call per partial when the points are arrays. Every
    # argument is an array, so neither side does scalar arithmetic, which can
    # round differently from NumPy's array loops
    args = {
        "x": np.linspace(-1, 1, 7),
        "y": np.linspace(0.3, 2, 7),
        "z": np.full(7, 0.5),
    }
    spacings = {"x": 1e-4, "y": 2e-4, "z": 3e-4}
    result = stencil_derivatives(_smooth, STENCIL_REQUESTS, args, spacings)
    clear_derivative_cache()
    for name, (dims, stencil) in STENCIL_REQUESTS.items():
        expected = derivative(_smooth, dims, args, spacings, stencil, use_cache=False)
        assert result[name].shape == expected.shape, name
        npt.assert_array_equal(result[name], expected, err_msg=name)


def test_stencil_derivatives_calls_func_once_on_distinct_points():
    calls = []

    def counting(x, y, z):
        calls.append(np.size(x))
        return _smooth(x, y, z)

    stencil_derivatives(
        counting, STENCIL_REQUESTS, {"x": 0.1, "y": 0.2, "z": 0.3}, 1e-4
    )
    assert len(calls) == 1
    # One evaluation per distinct offset vector, shared between the partials
    distinct = set()
    from scotty.derivatives import STENCILS

    for dims, stencil in STENCIL_REQUESTS.values():
        for offsets in STENCILS[stencil]:
            point = dict.fromkeys("xyz", 0)
            for dim, offset in zip(dims, offsets):
                point[dim] = offset
            distinct.add(tuple(point.values()))
    assert calls[0] == len(distinct)


def test_stencil_derivatives_scalars():
    # Scalar inputs give scalar outputs. Here `derivative` evaluates on NumPy
    # scalars and the batch on arrays, which may round differently, so compare
    # to the rounding floor of the stencils: about eps |f| / h**2 for a second
    # derivative (|f| ~ 1, h = 1e-4: 2e-8), with a margin of 100
    h = 1e-4
    floor = np.finfo(float).eps / h**2
    args = {"x": 0.1, "y": 0.2, "z": 0.3}
    result = stencil_derivatives(_smooth, STENCIL_REQUESTS, args, h)
    for name, (dims, stencil) in STENCIL_REQUESTS.items():
        expected = derivative(_smooth, dims, args, h, stencil, use_cache=False)
        assert np.shape(result[name]) == np.shape(expected) == ()
        npt.assert_allclose(
            result[name], expected, rtol=0, atol=100 * floor, err_msg=name
        )


def test_stencil_derivatives_production_paths():
    # The ways `Hamiltonian.derivatives` and other callers use it: negative
    # spacings (the default with auto_delta_sign), list-valued and string
    # dims, the default stencil, and a scalar argument broadcast against
    # arrays. Each matches `derivative` on the same arrays bit for bit
    args = {
        "x": np.linspace(-1, 1, 5),
        "y": np.full(5, 0.7),
        "z": np.linspace(0.1, 0.9, 5),
    }
    spacings = {"x": -1e-4, "y": 2e-4, "z": -3e-4}
    requests = {
        "negative": (("x",), "d1_FFD2"),
        "list_dims": (["x", "z"], "d1d1_FFD_CFD2"),
        "str_dims": ("y", "d1_CFD2"),
        "default_first": (("z",), None),
        "default_second": (("x", "x"), None),
    }
    result = stencil_derivatives(_smooth, requests, args, spacings)
    for name, (dims, stencil) in requests.items():
        expected = derivative(_smooth, dims, args, spacings, stencil, use_cache=False)
        npt.assert_array_equal(result[name], expected, err_msg=name)

    # A scalar y beside array x and z: broadcast as `derivative` broadcasts
    mixed = {"x": args["x"], "y": 0.7, "z": args["z"]}
    result = stencil_derivatives(_smooth, requests, mixed, spacings)
    for name, (dims, stencil) in requests.items():
        expected = derivative(_smooth, dims, args, spacings, stencil, use_cache=False)
        assert result[name].shape == (5,), name
        npt.assert_allclose(result[name], expected, rtol=1e-12, atol=1e-8, err_msg=name)
