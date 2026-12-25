"""Remove uses eager inference while the verified Metal graph is being prepared."""

from contextlib import nullcontext
import sys
from threading import Event, get_ident
from types import ModuleType

import numpy as np
import pytest

from StudioBackdrop.app import remove_metal


@pytest.fixture
def compilation(monkeypatch):
    coordinator = remove_metal._Compilation()
    monkeypatch.setattr(remove_metal, "_IDLE_SECONDS", 0)
    monkeypatch.setattr(remove_metal, "_compilation", coordinator)
    yield coordinator
    if coordinator._pool is not None:
        coordinator._pool.shutdown()


def test_first_and_pending_repairs_stay_eager_then_use_prepared_graph(compilation, monkeypatch, tmp_path):
    compiling = Event()
    allow_publish = Event()
    calls = []
    first = np.full((512, 512, 3), .3, dtype=np.float32)
    second = np.full_like(first, .6)
    holes = np.zeros(first.shape[:2], bool)
    path = tmp_path / "weights.onnx"

    def eager(path, pixels, holes):
        calls.append(("eager", get_ident()))
        return pixels.copy()

    def prepare(path):
        owner = get_ident()
        compiling.set()
        if not allow_publish.wait(5):
            raise AssertionError("No permission to complete test preparation")

        def compiled(pixels, holes):
            assert get_ident() == owner
            calls.append(("compiled", owner))
            return pixels.copy()

        return compiled

    monkeypatch.setattr(remove_metal, "_eager", eager)
    monkeypatch.setattr(remove_metal, "_compile_graph", prepare)
    rendering_thread = get_ident()
    try:
        np.testing.assert_array_equal(remove_metal.predict(path, first, holes), first)
        assert compiling.wait(5)
        np.testing.assert_array_equal(remove_metal.predict(path, second, holes), second)
    finally:
        allow_publish.set()
    assert compilation.ready.wait(5)
    np.testing.assert_array_equal(remove_metal.predict(path, first, holes), first)
    assert [route for route, _ in calls] == ["eager", "eager", "compiled"]
    assert calls[0][1] == calls[1][1] == rendering_thread
    assert calls[-1][1] != rendering_thread


@pytest.mark.parametrize("failure", ["nonfinite", "shape", "dtype", "runtime"])
def test_bad_compiled_result_keeps_eager_repairs(compilation, monkeypatch, tmp_path, failure):
    pixels = np.full((512, 512, 3), .3, dtype=np.float32)
    holes = np.zeros(pixels.shape[:2], bool)
    path = tmp_path / "weights.onnx"
    calls = []

    def compiled(pixels, holes):
        calls.append("compiled")
        if failure == "nonfinite":
            return np.full_like(pixels, np.nan)
        if failure == "shape":
            return pixels[..., 0]
        if failure == "dtype":
            return pixels.astype(np.float64)
        raise RuntimeError("Compiled evaluation failed")

    def eager(path, pixels, holes):
        calls.append("eager")
        return pixels.copy()

    monkeypatch.setattr(remove_metal, "_eager", eager)
    monkeypatch.setattr(remove_metal, "_compile_graph", lambda path: compiled)

    np.testing.assert_array_equal(remove_metal.predict(path, pixels, holes), pixels)
    assert compilation.ready.wait(5)
    np.testing.assert_array_equal(remove_metal.predict(path, pixels, holes), pixels)
    np.testing.assert_array_equal(remove_metal.predict(path, pixels, holes), pixels)
    assert calls == ["eager", "compiled", "eager", "eager"]


@pytest.mark.parametrize("failure", ["mismatch", "nonfinite", "runtime"])
def test_unsuccessful_probe_never_publishes_the_graph(compilation, monkeypatch, tmp_path, failure):
    pixels = np.full((512, 512, 3), .3, dtype=np.float32)
    holes = np.ones(pixels.shape[:2], bool)
    path = tmp_path / "weights.onnx"
    compiled_calls = []

    def compile_graph(graph):
        def compiled(features):
            compiled_calls.append(features.shape)
            if failure == "mismatch":
                return np.full_like(features[0, ..., :3], 20.25)
            if failure == "nonfinite":
                return np.full_like(features[0, ..., :3], np.nan)
            raise RuntimeError("Compilation failed")

        return compiled

    package = ModuleType("mlx")
    core = ModuleType("mlx.core")
    package.core = core
    core.gpu = object()
    core.new_stream = lambda device: object()
    core.stream = lambda stream: nullcontext()
    core.array = np.asarray
    core.compile = compile_graph
    monkeypatch.setitem(sys.modules, "mlx", package)
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    monkeypatch.setattr(remove_metal, "weights", lambda path: {})
    monkeypatch.setattr(remove_metal, "_graph", lambda features, params: np.full_like(features[0, ..., :3], 20))

    np.testing.assert_array_equal(remove_metal.predict(path, pixels, holes), np.full_like(pixels, 20))
    # Serialize behind the background probe so rejection is checked after it
    # has run, even on a host with slow scheduling.
    compilation._pool.submit(lambda: None).result(timeout=5)
    np.testing.assert_array_equal(remove_metal.predict(path, pixels, holes), np.full_like(pixels, 20))
    assert not compilation.ready.is_set()
    assert compiled_calls == [(1, 512, 512, 4)]


def test_executor_start_failure_keeps_successful_eager_result(compilation, monkeypatch, tmp_path):
    pixels = np.full((512, 512, 3), .3, dtype=np.float32)
    holes = np.zeros(pixels.shape[:2], bool)
    path = tmp_path / "weights.onnx"

    def cannot_start(**kwargs):
        raise RuntimeError("Cannot start background preparation")

    monkeypatch.setattr(remove_metal, "_eager", lambda path, pixels, holes: pixels)
    monkeypatch.setattr(remove_metal, "ThreadPoolExecutor", cannot_start)
    np.testing.assert_array_equal(remove_metal.predict(path, pixels, holes), pixels)
    assert not compilation.ready.is_set()
