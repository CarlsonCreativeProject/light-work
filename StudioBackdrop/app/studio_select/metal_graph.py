"""MLX evaluator for the two fixed 1024 BiRefNet ONNX exports after ORT basic folding."""

import sys

import mlx.core as mx
import numpy as np
import onnx


def resize(x, shape):
    for ax in [2, 3]:
        n = x.shape[ax]
        if n == shape[ax]:
            continue
        u = mx.linspace(0, n - 1, shape[ax])
        j = u.astype(mx.int32)
        weight = (u - j).reshape([-1 if i == ax else 1 for i in range(4)])
        lo = mx.take(x, j, axis=ax)
        x = lo + weight * (mx.take(x, mx.minimum(j + 1, n - 1), axis=ax) - lo)
    return x


def op(kind, a, inputs, raw):
    x = inputs[0]
    y = inputs[1] if len(inputs) > 1 else None
    if kind == "Conv":
        pad = a.get("pads", [0, 0, 0, 0])
        assert pad[:2] == pad[2:]
        stride = tuple(a.get("strides", [1, 1]))
        if stride == y.shape[2:] and not any(pad) and a["group"] == 1:
            b, c, h, w = x.shape
            u, v = stride
            tiles = (
                x.reshape(b, c, h // u, u, w // v, v)
                .transpose(0, 2, 4, 1, 3, 5)
                .flatten(3)
            )
            return (
                (tiles.astype(mx.float16) @ y.flatten(1).astype(mx.float16).T).astype(
                    mx.float32
                )
                + inputs[2]
            ).transpose(0, 3, 1, 2)
        v = mx.conv2d(
            x.transpose(0, 2, 3, 1).astype(mx.float16),
            y.transpose(0, 2, 3, 1).astype(mx.float16),
            stride=tuple(a.get("strides", [1, 1])),
            padding=tuple(pad[:2]),
            dilation=tuple(a.get("dilations", [1, 1])),
            groups=a["group"],
        )
        return (v.astype(mx.float32) + inputs[2]).transpose(0, 3, 1, 2)
    if kind == "Reshape":
        return x.reshape(raw[1])
    if kind == "Mul":
        return x * y
    if kind == "Add":
        return x + y
    if kind == "Sub":
        return x - y
    if kind == "Div":
        return x / y
    if kind == "MatMul":
        return x @ y
    if kind == "Gemm":
        return (x.astype(mx.float16) @ y.astype(mx.float16)).astype(
            mx.float32
        ) + inputs[2]
    if kind == "Transpose":
        return x.transpose(*a["perm"])
    if kind == "LayerNormalization":
        return mx.fast.layer_norm(x, y, inputs[2], a["epsilon"])
    if kind == "Erf":
        return mx.erf(x)
    if kind == "Softmax":
        return mx.softmax(x, axis=a["axis"])
    if kind == "Relu":
        return mx.maximum(x, 0)
    if kind == "Sigmoid":
        return mx.sigmoid(x)
    if kind == "Floor":
        return mx.floor(x)
    if kind == "Cast":
        return x.astype(mx.int32)
    if kind == "Clip":
        return mx.clip(x, raw[1], raw[2])
    if kind == "Concat":
        return mx.concatenate(inputs, axis=a["axis"])
    if kind == "Split":
        return mx.split(x, np.cumsum(raw[1])[:-1].tolist(), axis=a["axis"])
    if kind == "Gather":
        return mx.take(x, y, axis=a["axis"])
    if kind == "GatherND":
        assert x.shape[:2] == (1, 1) and x.ndim == 5 and y.shape[-1] == 2
        ij = y[..., 0] * x.shape[3] + y[..., 1]
        return mx.take(x.reshape(-1, x.shape[-1]), ij, axis=0)
    if kind == "Pad":
        return mx.pad(x, list(zip(raw[1][: x.ndim], raw[1][x.ndim :])))
    if kind == "Slice":
        index = [slice(None)] * x.ndim
        for j, axis in enumerate(raw[3]):
            index[axis] = slice(raw[1][j], raw[2][j], raw[4][j] if len(raw) > 4 else 1)
        return x[tuple(index)]
    if kind == "Resize":
        return resize(x, raw[3])
    if kind == "Sum":
        return sum(inputs)
    if kind == "GlobalAveragePool":
        return x.mean(axis=(2, 3), keepdims=True)
    if kind == "Unsqueeze":
        return mx.expand_dims(x, axis=raw[1][0])
    raise ValueError(kind)


class Network:
    def __init__(self, path):
        g = onnx.load(path).graph
        # Bound reusable GPU buffers to reduce latency spikes under unified memory pressure.
        mx.set_cache_limit(1536 * 1024**2)
        self.input = g.input[0].name
        self.output = g.output[-1].name
        self.tensors = {"": None}
        constants = {}
        for t in g.initializer:
            v = onnx.numpy_helper.to_array(t)
            if v.dtype == np.int64:
                v = v.clip(-2147483647, 2147483647).astype("i")
            self.tensors[t.name] = mx.array(v)
            if v.size < 5000:
                constants[t.name] = v.tolist()
        self.ops = [
            (
                n.op_type,
                {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute},
                list(n.input),
                [constants.get(k) for k in n.input],
                list(n.output),
            )
            for n in g.node
        ]
        self.last = {
            k: i for i, (_, _, keys, _, _) in enumerate(self.ops) for k in keys
        }

    def __call__(self, z):
        values = self.tensors.copy()
        values[self.input] = mx.array(z)
        for i, (kind, a, keys, raw, out) in enumerate(self.ops):
            xs = [values[k] for k in keys]
            for k in keys:
                if self.last[k] == i:
                    values.pop(k, None)
            try:
                r = op(kind, a, xs, raw)
            except Exception:
                print(
                    kind,
                    out[0],
                    [v.shape if v is not None else None for v in xs],
                    file=sys.stderr,
                )
                raise
            if kind == "Split":
                values.update(zip(out, r, strict=True))
            else:
                values[out[0]] = r
        return np.asarray(values[self.output]).squeeze()
