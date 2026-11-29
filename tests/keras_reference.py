"""
Independent pure-numpy forward pass of a Keras .h5 model (NHWC, Keras semantics).

Used only by the tests to verify that tools/keras_to_onnx.py produces a graph
that matches the original Keras model — without needing TensorFlow installed.
"""

from __future__ import annotations

import json
import math

import h5py
import numpy as np


def _weights(f, name):
    out = {}
    g = f["model_weights"].get(name)
    if g is None:
        return out
    g.visititems(lambda n, o: out.__setitem__(n.split("/")[-1].split(":")[0], np.array(o))
                 if isinstance(o, h5py.Dataset) else None)
    return out


def _inbound(layer):
    names = []

    def walk(o):
        if isinstance(o, dict):
            if o.get("class_name") == "__keras_tensor__":
                names.append(o["config"]["keras_history"][0])
                return
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    for n in layer.get("inbound_nodes", []):
        walk(n)
    return names


def _pad_same(x, k, s):
    H, W = x.shape[1:3]
    pads = []
    for i, n in enumerate((H, W)):
        out = math.ceil(n / s[i])
        tot = max((out - 1) * s[i] + k[i] - n, 0)
        pads.append((tot // 2, tot - tot // 2))
    return np.pad(x, ((0, 0), pads[0], pads[1], (0, 0)))


def _windows(x, k, s):
    """Yield (i, j, strided slice) for each kernel offset."""
    N, H, W, C = x.shape
    oh = (H - k[0]) // s[0] + 1
    ow = (W - k[1]) // s[1] + 1
    for i in range(k[0]):
        for j in range(k[1]):
            yield i, j, x[:, i:i + s[0] * oh:s[0], j:j + s[1] * ow:s[1], :]


def forward(h5_path: str, x_nhwc_preprocessed: np.ndarray) -> np.ndarray:
    f = h5py.File(h5_path, "r")
    layers = json.loads(f.attrs["model_config"])["config"]["layers"]
    t = {}
    for layer in layers:
        cls, c = layer["class_name"], layer["config"]
        name = layer.get("name") or c["name"]
        if cls == "InputLayer":
            t[name] = x_nhwc_preprocessed.astype(np.float64)
            continue
        src = _inbound(layer)
        x = t[src[0]]
        w = _weights(f, name)
        if cls in ("Conv2D", "DepthwiseConv2D"):
            k, s = c["kernel_size"], c["strides"]
            if c["padding"] == "same":
                x = _pad_same(x, k, s)
            kern = w["kernel"].astype(np.float64)
            out = None
            for i, j, win in _windows(x, k, s):
                if cls == "Conv2D":
                    part = win @ kern[i, j]  # (N,oh,ow,C) @ (C,O)
                else:
                    part = win * kern[i, j, :, 0]
                out = part if out is None else out + part
            if "bias" in w:
                out = out + w["bias"]
            x = out
        elif cls == "BatchNormalization":
            eps = c.get("epsilon", 1e-3)
            x = (x - w["moving_mean"]) / np.sqrt(w["moving_variance"] + eps) * w.get("gamma", 1) + w.get("beta", 0)
        elif cls == "ReLU":
            x = np.maximum(x, 0)
            if c.get("max_value") is not None:
                x = np.minimum(x, c["max_value"])
        elif cls == "Add":
            x = sum(t[s_] for s_ in src)
        elif cls == "ZeroPadding2D":
            (a, b), (l, r) = c["padding"]
            x = np.pad(x, ((0, 0), (a, b), (l, r), (0, 0)))
        elif cls == "AveragePooling2D":
            k = c["pool_size"]
            s = c.get("strides") or k
            acc = sum(win for _, _, win in _windows(x, k, s))
            x = acc / (k[0] * k[1])
        elif cls == "GlobalAveragePooling2D":
            x = x.mean(axis=(1, 2))
        elif cls == "Flatten":
            x = x.reshape(x.shape[0], -1)
        elif cls == "Dense":
            x = x @ w["kernel"] + w["bias"]
            act = c.get("activation")
            if act == "relu":
                x = np.maximum(x, 0)
            elif act == "sigmoid":
                x = 1 / (1 + np.exp(-x))
            elif act == "softmax":
                e = np.exp(x - x.max(-1, keepdims=True))
                x = e / e.sum(-1, keepdims=True)
        elif cls == "Dropout":
            pass
        else:
            raise NotImplementedError(cls)
        t[name] = x
    return x
