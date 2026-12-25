"""MLX evaluation of the pinned LaMa export, using native real Fourier transforms."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from threading import Condition, Event
from time import monotonic

import numpy as np


@lru_cache(maxsize=1)
def weights(path):
    import mlx.core as mx
    import onnx

    graph = onnx.load(str(path), load_external_data=False).graph
    arrays = {t.name: onnx.numpy_helper.to_array(t) for t in graph.initializer}
    params = {}
    for node in graph.node:
        if node.op_type not in ("Conv", "ConvTranspose", "BatchNormalization"):
            continue
        key = node.name.split("/model.")[-1].rsplit("/", 1)[0]
        values = [arrays[name] for name in node.input[1:]]
        if node.op_type == "BatchNormalization":
            gamma, beta, mean, var = values
            scale = gamma / np.sqrt(var + 1.e-5)
            params[key] = (mx.array(scale), mx.array(beta - scale * mean))
        else:
            axes = (1, 2, 3, 0) if node.op_type == "ConvTranspose" else (0, 2, 3, 1)
            kernel = np.ascontiguousarray(values[0].transpose(axes), np.float32)
            params[key] = (mx.array(kernel), mx.array(values[1]) if len(values) > 1 else 0)
    return params


def _graph(features, params):
    import mlx.core as mx

    def conv(x, key, stride=1):
        kernel, bias = params[key]
        pad = kernel.shape[1] // 2
        if pad:
            x = mx.pad(x, [(0, 0), (pad, pad), (pad, pad), (0, 0)], mode="reflect")
        return mx.conv2d(x.astype(mx.float32), kernel, stride=stride).astype(mx.float32) + bias

    def activate(x, key):
        scale, shift = params[key]
        return mx.maximum(0, x * scale + shift)

    def frequency(x, key):
        # ONNX interleaves real and imaginary components per feature channel.
        spec = mx.fft.rfft2(x, axes=(1, 2)) / 64
        packed = mx.stack([spec.real, spec.imag], axis=-1).flatten(-2)
        features = mx.maximum(conv(packed, key + "/fu/conv_layer"), 0)
        spectrum = features[..., ::2] + 1j * features[..., 1::2]
        return mx.fft.irfft2(spectrum, axes=(1, 2)) * 64

    for i in range(1, 4):
        features = mx.maximum(0, conv(features, f"{i}/ffc/convl2l", 1 if i == 1 else 2))
    local = mx.maximum(0, conv(features, "4/ffc/convl2l", 2))
    global_ = mx.maximum(0, conv(features, "4/ffc/convl2g", 2))
    for i in range(5, 23):
        l0, g0 = local, global_
        for step in (1, 2):
            prefix = f"{i}/conv{step}"
            ffc = prefix + "/ffc/conv"
            branch = ffc + "g2g"
            x = mx.maximum(0, conv(global_, branch + "/conv1/conv1.0"))
            spectral = conv(x + frequency(x, branch), branch + "/conv2")
            lo = conv(local, ffc + "l2l") + conv(global_, ffc + "g2l")
            hi = conv(local, ffc + "l2g") + spectral
            local = activate(lo, prefix + "/bn_l")
            global_ = activate(hi, prefix + "/bn_g")
        local, global_ = local + l0, global_ + g0
    x = mx.concatenate([local, global_], axis=-1)
    for i in (24, 27, 30):
        kernel, bias = params[str(i)]
        x = mx.conv_transpose2d(x.astype(mx.float32), kernel, stride=2, padding=1, output_padding=1)
        x = activate(x.astype(mx.float32) + bias, str(i + 1))
    return mx.sigmoid(conv(x, "34"))[0] * 255


def _features(mx, pixels, holes):
    return mx.array(np.concatenate([pixels, holes[..., None]], -1)[None])


def _composite(result, pixels, holes):
    return np.where(holes[..., None], np.asarray(result), pixels * 255)


def _eager(path, pixels, holes):
    import mlx.core as mx
    params = weights(path)
    return _composite(_graph(_features(mx, pixels, holes), params), pixels, holes)


def _compile_graph(path):
    import mlx.core as mx

    # The executor thread owns the stream and evaluates every use of the graph.
    stream = mx.new_stream(mx.gpu)
    params = weights(path)

    def graph(features):
        return _graph(features, params)

    # Exercise color gradients, local detail and distinct repair boundaries
    # without holding on to a photograph or its model input.
    y, x = np.indices((512, 512), dtype=np.float32)
    pixels = np.stack((.1 + x / 700, .2 + y / 900, .3 + (x + y) % 29 / 110), axis=-1)
    holes = ((x - 172) / 47)**2 + ((y - 259) / 23)**2 < 1
    holes |= (x >= 293) & (x < 366) & (y >= 146) & (y < 171)
    pixels[holes] = 0
    with mx.stream(stream):
        features = _features(mx, pixels, holes)
        eager = np.asarray(graph(features))
        compiled = mx.compile(graph)
        candidate = np.asarray(compiled(features))

    if (candidate.dtype != np.float32 or eager.dtype != np.float32
            or not np.isfinite(candidate).all()
            or not np.array_equal(eager.view(np.uint32), candidate.view(np.uint32))):
        return None

    def run(pixels, holes):
        with mx.stream(stream):
            return _composite(compiled(_features(mx, pixels, holes)), pixels, holes)

    return run


_IDLE_SECONDS = 0.35


class _Compilation:
    """Prepare one model off the rendering thread and keep its Metal stream private."""

    def __init__(self):
        self.ready = Event()
        self._condition = Condition()
        self._pool = None
        self._path = None
        self._graph = None
        self._last_eager = 0
        self._eager_active = 0
        self._compiled_active = False

    def _prepare(self, path):
        # Consecutive eager calls defer preparation until there is a quiet gap.
        with self._condition:
            while self._eager_active or monotonic() < self._last_eager + _IDLE_SECONDS:
                delay = None if self._eager_active else self._last_eager + _IDLE_SECONDS - monotonic()
                self._condition.wait(delay)
        try:
            graph = _compile_graph(path)
        except Exception:
            return
        if graph is not None:
            with self._condition:
                self._graph = graph
                self.ready.set()

    def predict(self, path, pixels, holes):
        supported = (pixels.shape == (512, 512, 3) and pixels.dtype == np.float32
                     and holes.shape == (512, 512) and holes.dtype == np.bool_)
        with self._condition:
            graph = self._graph if supported and path == self._path and not self._compiled_active else None
            if graph is None:
                self._eager_active += 1
            else:
                self._compiled_active = True
        if graph is not None:
            usable = False
            try:
                result = self._pool.submit(graph, pixels, holes).result()
                usable = (isinstance(result, np.ndarray) and result.shape == pixels.shape
                          and result.dtype == np.float32 and np.isfinite(result).all())
                if usable:
                    return result
            except Exception:
                pass
            finally:
                with self._condition:
                    self._compiled_active = False
                    if not usable:
                        self._graph = None
                        self.ready.clear()
            return _eager(path, pixels, holes)

        success = False
        try:
            result = _eager(path, pixels, holes)
            success = supported and np.isfinite(result).all()
            return result
        finally:
            with self._condition:
                self._eager_active -= 1
                self._last_eager = monotonic()
                self._condition.notify_all()
                if success and self._path is None:
                    # Executors join their worker before interpreter teardown.
                    self._path = path
                    try:
                        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="RemoveMetal")
                        self._pool.submit(self._prepare, path)
                    except (RuntimeError, MemoryError, OSError):
                        # Eager output is already complete if scheduling fails.
                        pass


_compilation = _Compilation()


def predict(path, pixels, holes):
    return _compilation.predict(path, pixels, holes)
