"""
Keras (.h5) -> ONNX converter for MaskGuard — no TensorFlow required.

Reads a Keras 3 functional model saved as legacy HDF5 (the format produced by
`model.save("x.h5")`) using only h5py + numpy, and writes an optimised ONNX graph:

* Preprocessing is baked in: the model takes raw RGB pixels (0..255, NHWC)
  and applies MobileNetV2 scaling (x / 127.5 - 1) internally.
* BatchNorm layers are folded into the preceding convolution.
* ZeroPadding2D layers are folded into the next convolution's pads.
* Weights are stored as float16 (half the download size) and cast back to
  float32 when the runtime loads the graph, so inference runs in full precision.
* A single binary sigmoid output is expanded to two class probabilities.

Supported layers: InputLayer, Conv2D, DepthwiseConv2D, BatchNormalization, ReLU,
Activation, Add, ZeroPadding2D, AveragePooling2D, MaxPooling2D,
GlobalAveragePooling2D, Flatten, Dense, Dropout — enough for MobileNetV2-style
classifiers trained with training/train.py.

Usage:
    python tools/keras_to_onnx.py legacy/mask_detector_best.h5 models/mask_classifier.onnx \
        --labels mask no_mask
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import h5py
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

OPSET = 17


class Converter:
    def __init__(self, h5_path: str, fp16: bool = True):
        self.f = h5py.File(h5_path, "r")
        self.cfg = json.loads(self.f.attrs["model_config"])
        self.layers = self.cfg["config"]["layers"]
        self.by_name = {l["name"] if "name" in l else l["config"]["name"]: l for l in self.layers}
        self.fp16 = fp16
        self.nodes: list[onnx.NodeProto] = []
        self.inits: list[onnx.TensorProto] = []
        self.uid = 0
        # keras layer name -> onnx tensor name (NCHW layout for 4-D tensors)
        self.tensor: dict[str, str] = {}
        # keras layer name -> pending spatial pads [top, left, bottom, right]
        self.pending_pad: dict[str, list[int]] = {}
        # keras layer name -> keras output shape (NHWC)
        self.shape: dict[str, list] = {}
        self.consumers: dict[str, list[str]] = {}
        for l in self.layers:
            for src in self._inbound(l):
                self.consumers.setdefault(src, []).append(self._name(l))

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _name(layer) -> str:
        return layer.get("name") or layer["config"]["name"]

    @staticmethod
    def _inbound(layer) -> list[str]:
        out = []

        def walk(obj):
            if isinstance(obj, dict):
                if obj.get("class_name") == "__keras_tensor__":
                    out.append(obj["config"]["keras_history"][0])
                    return
                for v in obj.values():
                    walk(v)
            elif isinstance(obj, list):
                # Keras 2 style: [["name", 0, 0, {}], ...]
                if len(obj) >= 3 and isinstance(obj[0], str) and isinstance(obj[1], int):
                    out.append(obj[0])
                    return
                for v in obj:
                    walk(v)

        for node in layer.get("inbound_nodes", []):
            walk(node)
        return out

    def _inbound_shape(self, layer) -> list | None:
        found = []

        def walk(obj):
            if isinstance(obj, dict):
                if obj.get("class_name") == "__keras_tensor__":
                    found.append(obj["config"]["shape"])
                    return
                for v in obj.values():
                    walk(v)
            elif isinstance(obj, list):
                for v in obj:
                    walk(v)

        for node in layer.get("inbound_nodes", []):
            walk(node)
        return found[0] if found else None

    def _new(self, base: str) -> str:
        self.uid += 1
        return f"{base}_{self.uid}"

    def _weights(self, lname: str) -> dict[str, np.ndarray]:
        g = self.f["model_weights"].get(lname)
        out: dict[str, np.ndarray] = {}
        if g is None:
            return out

        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                out[name.split("/")[-1].split(":")[0]] = np.array(obj)

        g.visititems(visit)
        return out

    def _const(self, base: str, arr: np.ndarray, store_half: bool | None = None) -> str:
        """Add an initializer; float weights are optionally stored as fp16 + Cast."""
        arr = np.ascontiguousarray(arr)
        half = self.fp16 if store_half is None else store_half
        name = self._new(base)
        if half and arr.dtype == np.float32 and arr.size > 64:
            self.inits.append(numpy_helper.from_array(arr.astype(np.float16), name + "_h"))
            self.nodes.append(helper.make_node("Cast", [name + "_h"], [name], to=TensorProto.FLOAT))
        else:
            self.inits.append(numpy_helper.from_array(arr, name))
        return name

    @staticmethod
    def _same_pads(in_hw, k, s, d) -> list[int]:
        pads_begin, pads_end = [], []
        for i in range(2):
            inp = in_hw[i]
            out = math.ceil(inp / s[i])
            total = max((out - 1) * s[i] + (k[i] - 1) * d[i] + 1 - inp, 0)
            pads_begin.append(total // 2)
            pads_end.append(total - total // 2)
        return pads_begin + pads_end  # [top, left, bottom, right]

    def _bn_params(self, bn_layer):
        w = self._weights(self._name(bn_layer))
        c = bn_layer["config"]
        eps = c.get("epsilon", 1e-3)
        n = w["moving_mean"].shape[0]
        gamma = w.get("gamma", np.ones(n, np.float32))
        beta = w.get("beta", np.zeros(n, np.float32))
        scale = gamma / np.sqrt(w["moving_variance"] + eps)
        shift = beta - w["moving_mean"] * scale
        return scale.astype(np.float32), shift.astype(np.float32)

    def _activation(self, name: str, x: str, act: str | None) -> str:
        if act in (None, "linear"):
            return x
        y = self._new(name + "_act")
        if act == "relu":
            self.nodes.append(helper.make_node("Relu", [x], [y]))
        elif act == "relu6":
            lo = self._const("zero", np.array(0, np.float32), False)
            hi = self._const("six", np.array(6, np.float32), False)
            self.nodes.append(helper.make_node("Clip", [x, lo, hi], [y]))
        elif act == "sigmoid":
            self.nodes.append(helper.make_node("Sigmoid", [x], [y]))
        elif act == "softmax":
            self.nodes.append(helper.make_node("Softmax", [x], [y], axis=-1))
        elif act == "swish" or act == "silu":
            s = self._new(name + "_sig")
            self.nodes.append(helper.make_node("Sigmoid", [x], [s]))
            self.nodes.append(helper.make_node("Mul", [x, s], [y]))
        elif act == "hard_sigmoid":
            self.nodes.append(helper.make_node("HardSigmoid", [x], [y], alpha=1 / 6, beta=0.5))
        else:
            raise NotImplementedError(f"activation {act}")
        return y

    # ------------------------------------------------------------- conversion
    def convert(self, labels: list[str], meta: dict) -> onnx.ModelProto:
        in_layer = self.layers[0]
        assert in_layer["class_name"] == "InputLayer", "first layer must be InputLayer"
        shp = in_layer["config"].get("batch_shape") or in_layer["config"].get("batch_input_shape")
        H, W, C = shp[1], shp[2], shp[3]

        # raw RGB 0..255 NHWC  ->  MobileNet scaling  ->  NCHW
        x_in = "pixels"
        scaled = self._new("scaled")
        self.nodes.append(helper.make_node(
            "Mul", [x_in, self._const("inv127", np.array(1 / 127.5, np.float32), False)], [scaled + "_m"]))
        self.nodes.append(helper.make_node(
            "Sub", [scaled + "_m", self._const("one", np.array(1.0, np.float32), False)], [scaled]))
        nchw = self._new("nchw")
        self.nodes.append(helper.make_node("Transpose", [scaled], [nchw], perm=[0, 3, 1, 2]))
        self.tensor[self._name(in_layer)] = nchw
        self.shape[self._name(in_layer)] = [None, H, W, C]
        layout = {self._name(in_layer): "NCHW"}

        skip_bn: set[str] = set()
        final = None
        for layer in self.layers[1:]:
            cls = layer["class_name"]
            name = self._name(layer)
            c = layer["config"]
            srcs = self._inbound(layer)
            src = srcs[0]
            x = self.tensor[src]
            in_shape = self.shape.get(src) or self._inbound_shape(layer)

            if cls in ("Dropout", "SpatialDropout2D", "GaussianNoise", "RandomFlip",
                       "RandomRotation", "RandomZoom", "RandomContrast", "RandomTranslation"):
                self.tensor[name], self.shape[name] = x, in_shape
                layout[name] = layout[src]
                if src in self.pending_pad:
                    self.pending_pad[name] = self.pending_pad[src]
                continue

            if cls == "ZeroPadding2D":
                p = c["padding"]
                if isinstance(p, int):
                    p = [[p, p], [p, p]]
                (t, b), (l, r) = p
                self.tensor[name] = x
                self.pending_pad[name] = [t, l, b, r]
                layout[name] = layout[src]
                self.shape[name] = [None, in_shape[1] + t + b, in_shape[2] + l + r, in_shape[3]]
                continue

            pad_extra = self.pending_pad.get(src)
            if pad_extra is not None and cls not in ("Conv2D", "DepthwiseConv2D"):
                # materialise padding for non-conv consumers
                padded = self._new(name + "_pad")
                t, l_, b, r = pad_extra
                pads = self._const("pads", np.array([0, 0, t, l_, 0, 0, b, r], np.int64), False)
                self.nodes.append(helper.make_node("Pad", [x, pads], [padded]))
                x, pad_extra = padded, None
                in_shape = self.shape[src]

            if cls in ("Conv2D", "DepthwiseConv2D"):
                w = self._weights(name)
                k = c["kernel_size"]
                s = c["strides"]
                d = c.get("dilation_rate", [1, 1])
                kernel = w["kernel"]
                if cls == "Conv2D":
                    groups = c.get("groups", 1)
                    wk = kernel.transpose(3, 2, 0, 1)  # (kh,kw,in,out)->(out,in,kh,kw)
                    out_c = wk.shape[0]
                else:
                    kh, kw, cin, mult = kernel.shape
                    groups = cin
                    wk = kernel.transpose(2, 3, 0, 1).reshape(cin * mult, 1, kh, kw)
                    out_c = cin * mult
                bias = w.get("bias", np.zeros(out_c, np.float32)).astype(np.float32)

                # fold following BatchNorm when it is the only consumer
                cons = self.consumers.get(name, [])
                if len(cons) == 1 and self.by_name[cons[0]]["class_name"] == "BatchNormalization" \
                        and c.get("activation", "linear") in ("linear", None):
                    bn = self.by_name[cons[0]]
                    sc, sh = self._bn_params(bn)
                    wk = wk * sc[:, None, None, None]
                    bias = bias * sc + sh
                    skip_bn.add(cons[0])

                pin_hw = [in_shape[1], in_shape[2]]
                if c["padding"] == "same":
                    pads = self._same_pads(pin_hw, k, s, d)
                else:
                    pads = [0, 0, 0, 0]
                if pad_extra is not None:
                    t, l_, b, r = pad_extra
                    pads = [pads[0] + t, pads[1] + l_, pads[2] + b, pads[3] + r]
                y = self._new(name)
                self.nodes.append(helper.make_node(
                    "Conv", [x, self._const(name + "_W", wk.astype(np.float32)),
                             self._const(name + "_B", bias, False)],
                    [y], kernel_shape=list(k), strides=list(s), dilations=list(d),
                    pads=pads, group=groups))
                y = self._activation(name, y, c.get("activation"))
                oh, ow = pin_hw  # already includes any folded ZeroPadding2D
                if c["padding"] == "same":
                    oh, ow = math.ceil(oh / s[0]), math.ceil(ow / s[1])
                else:
                    oh = (oh - (k[0] - 1) * d[0] - 1) // s[0] + 1
                    ow = (ow - (k[1] - 1) * d[1] - 1) // s[1] + 1
                self.tensor[name], self.shape[name] = y, [None, oh, ow, out_c]
                layout[name] = "NCHW"
                # map folded BN to conv output
                for bn_name in list(skip_bn):
                    if bn_name in self.consumers.get(name, []):
                        self.tensor[bn_name], self.shape[bn_name] = y, self.shape[name]
                        layout[bn_name] = "NCHW"
                continue

            if cls == "BatchNormalization":
                if name in skip_bn:
                    continue
                sc, sh = self._bn_params(layer)
                y = self._new(name)
                shape = [1, -1, 1, 1] if layout[src] == "NCHW" else [1, -1]
                self.nodes.append(helper.make_node(
                    "Mul", [x, self._const(name + "_s", sc.reshape(shape) if len(shape) == 2 else sc.reshape(1, -1, 1, 1), False)],
                    [y + "_m"]))
                self.nodes.append(helper.make_node(
                    "Add", [y + "_m", self._const(name + "_b", sh.reshape(1, -1, 1, 1) if layout[src] == "NCHW" else sh.reshape(1, -1), False)],
                    [y]))
                self.tensor[name], self.shape[name], layout[name] = y, in_shape, layout[src]
                continue

            if cls == "ReLU":
                mv = c.get("max_value")
                slope = c.get("negative_slope", 0.0) or 0.0
                thr = c.get("threshold", 0.0) or 0.0
                if slope or thr:
                    raise NotImplementedError("ReLU with negative_slope/threshold")
                y = self._new(name)
                if mv is not None:
                    lo = self._const("zero", np.array(0, np.float32), False)
                    hi = self._const("max", np.array(mv, np.float32), False)
                    self.nodes.append(helper.make_node("Clip", [x, lo, hi], [y]))
                else:
                    self.nodes.append(helper.make_node("Relu", [x], [y]))
                self.tensor[name], self.shape[name], layout[name] = y, in_shape, layout[src]
                continue

            if cls == "Activation":
                y = self._activation(name, x, c["activation"])
                self.tensor[name], self.shape[name], layout[name] = y, in_shape, layout[src]
                continue

            if cls == "Add":
                ins = [self.tensor[s_] for s_ in srcs]
                y = self._new(name)
                acc = ins[0]
                for i, other in enumerate(ins[1:]):
                    out = y if i == len(ins) - 2 else self._new(name + "_p")
                    self.nodes.append(helper.make_node("Add", [acc, other], [out]))
                    acc = out
                self.tensor[name], self.shape[name], layout[name] = y, in_shape, layout[src]
                continue

            if cls in ("AveragePooling2D", "MaxPooling2D"):
                ps = c["pool_size"]
                st = c.get("strides") or ps
                pads = self._same_pads([in_shape[1], in_shape[2]], ps, st, [1, 1]) \
                    if c.get("padding") == "same" else [0, 0, 0, 0]
                op = "AveragePool" if cls.startswith("Average") else "MaxPool"
                y = self._new(name)
                kw = dict(kernel_shape=list(ps), strides=list(st), pads=pads)
                if op == "AveragePool":
                    kw["count_include_pad"] = 0
                self.nodes.append(helper.make_node(op, [x], [y], **kw))
                if c.get("padding") == "same":
                    oh, ow = math.ceil(in_shape[1] / st[0]), math.ceil(in_shape[2] / st[1])
                else:
                    oh = (in_shape[1] - ps[0]) // st[0] + 1
                    ow = (in_shape[2] - ps[1]) // st[1] + 1
                self.tensor[name], self.shape[name], layout[name] = y, [None, oh, ow, in_shape[3]], "NCHW"
                continue

            if cls == "GlobalAveragePooling2D":
                y = self._new(name)
                self.nodes.append(helper.make_node("GlobalAveragePool", [x], [y + "_g"]))
                self.nodes.append(helper.make_node("Flatten", [y + "_g"], [y], axis=1))
                self.tensor[name], self.shape[name], layout[name] = y, [None, in_shape[3]], "NC"
                continue

            if cls == "Flatten":
                y = self._new(name)
                if layout[src] == "NCHW":
                    nhwc = self._new(name + "_nhwc")
                    self.nodes.append(helper.make_node("Transpose", [x], [nhwc], perm=[0, 2, 3, 1]))
                    x = nhwc
                self.nodes.append(helper.make_node("Flatten", [x], [y], axis=1))
                n = int(np.prod([v for v in in_shape[1:]]))
                self.tensor[name], self.shape[name], layout[name] = y, [None, n], "NC"
                continue

            if cls == "Dense":
                w = self._weights(name)
                y = self._new(name)
                bias = w.get("bias", np.zeros(w["kernel"].shape[1], np.float32))
                self.nodes.append(helper.make_node(
                    "Gemm", [x, self._const(name + "_W", w["kernel"].astype(np.float32)),
                             self._const(name + "_B", bias.astype(np.float32), False)], [y]))
                y = self._activation(name, y, c.get("activation"))
                self.tensor[name], self.shape[name], layout[name] = y, [None, c["units"]], "NC"
                final = name
                continue

            raise NotImplementedError(f"Layer type {cls} ({name}) is not supported yet")

        outs = self.cfg["config"]["output_layers"]
        out_layer = outs[0] if isinstance(outs[0], str) else outs[0][0]
        logits = self.tensor[out_layer]
        units = self.shape[out_layer][-1]
        probs = "probs"
        if units == 1:
            one = self._const("one_b", np.array(1.0, np.float32), False)
            inv = self._new("inv")
            self.nodes.append(helper.make_node("Sub", [one, logits], [inv]))
            self.nodes.append(helper.make_node("Concat", [inv, logits], [probs], axis=1))
            n_classes = 2
        else:
            self.nodes.append(helper.make_node("Identity", [logits], [probs]))
            n_classes = units
        if len(labels) != n_classes:
            raise SystemExit(f"--labels needs {n_classes} names, got {labels}")

        graph = helper.make_graph(
            self.nodes, "maskguard_classifier",
            [helper.make_tensor_value_info(x_in, TensorProto.FLOAT, ["batch", H, W, C])],
            [helper.make_tensor_value_info(probs, TensorProto.FLOAT, ["batch", n_classes])],
            self.inits)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)],
                                  producer_name="maskguard-keras-to-onnx", producer_version="2.0")
        model.ir_version = 8
        md = {"labels": json.dumps(labels), "input_size": json.dumps([H, W]),
              "input_format": "RGB uint8 range 0..255, NHWC float32", **meta}
        for k, v in md.items():
            p = model.metadata_props.add()
            p.key, p.value = k, str(v)
        onnx.checker.check_model(model)
        return model


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("h5")
    ap.add_argument("out")
    ap.add_argument("--labels", nargs="+", default=["mask", "no_mask"],
                    help="class names in output order (for sigmoid models: [class0, class1])")
    ap.add_argument("--fp32", action="store_true", help="store weights as float32 (bigger file)")
    ap.add_argument("--meta", default="{}", help="extra JSON metadata to embed")
    a = ap.parse_args()
    conv = Converter(a.h5, fp16=not a.fp32)
    model = conv.convert(a.labels, json.loads(a.meta))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, a.out)
    size = Path(a.out).stat().st_size / 1e6
    print(f"saved {a.out}  ({size:.2f} MB, {len(conv.nodes)} nodes, labels={a.labels})")


if __name__ == "__main__":
    main()
