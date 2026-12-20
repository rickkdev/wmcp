import base64
import binascii
import json
import math
from dataclasses import asdict, dataclass

import numpy as np

VERSION = "0.1"
OPTIONAL = ("decode", "reset", "sample_actions")
REQUIRED = ("initialize", "encode", "predict", "score")
DTYPES = {"float32": np.dtype("<f4"), "float64": np.dtype("<f8")}


class RPCError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def dumps(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":"))


def loads(raw):
    def reject_constant(token):
        raise ValueError(f"not a JSON number: {token}")

    return json.loads(raw.decode("utf-8"), parse_constant=reject_constant)


def positive(value):
    return type(value) is int and value > 0


def number(value):
    return type(value) in (float, int)


@dataclass(frozen=True)
class Space:
    shape: tuple[int, ...]
    dtype: str = "float32"
    low: float | None = None
    high: float | None = None

    def __post_init__(self):
        if (not isinstance(self.shape, (list, tuple)) or not self.shape
                or not all(positive(n) for n in self.shape)):
            raise ValueError("space shape must contain positive integers")
        object.__setattr__(self, "shape", tuple(self.shape))
        if self.dtype not in DTYPES:
            raise ValueError("unsupported space dtype")
        with np.errstate(over="ignore"):
            if any(bound is not None and (
                not number(bound) or not np.isfinite(DTYPES[self.dtype].type(bound))
            ) for bound in (self.low, self.high)):
                raise ValueError("space bounds must be finite in the declared dtype")
        if self.low is not None and self.high is not None and self.low > self.high:
            raise ValueError("space low exceeds high")

    def wire(self):
        return {key: value for key, value in asdict(self).items() if value is not None}

    @classmethod
    def from_wire(cls, value):
        if not isinstance(value, dict) or not isinstance(value.get("shape"), list):
            raise ValueError("invalid space")
        if not isinstance(value.get("dtype"), str):
            raise ValueError("missing or invalid space dtype")
        for key in ("low", "high"):
            if key in value and not number(value[key]):
                raise ValueError("invalid space bound")
        return cls(tuple(value["shape"]), value["dtype"], value.get("low"), value.get("high"))


def _numeric_tree(value):
    if isinstance(value, list):
        return bool(value) and all(_numeric_tree(item) for item in value)
    return number(value)


def _contains_bool(value):
    if isinstance(value, (list, tuple)):
        return any(_contains_bool(item) for item in value)
    if isinstance(value, np.ndarray):
        return value.dtype.kind == "b"
    return isinstance(value, (bool, np.bool_))


def tensor(value, dtype, *, model_output=False):
    target = DTYPES[dtype]
    if isinstance(value, dict) and not model_output:
        if value.keys() != {"encoding", "dtype", "shape", "data"}:
            raise ValueError("invalid binary tensor fields")
        if value["encoding"] != "base64" or value["dtype"] != dtype:
            raise ValueError("invalid binary encoding or dtype")
        shape = value["shape"]
        if not isinstance(shape, list) or not shape or not all(positive(n) for n in shape):
            raise ValueError("invalid binary tensor shape")
        if not isinstance(value["data"], str):
            raise ValueError("binary tensor data must be a string")
        try:
            data = base64.b64decode(value["data"], validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ValueError("invalid base64") from exc
        if (len(data) != math.prod(shape) * target.itemsize
                or base64.b64encode(data).decode("ascii") != value["data"]):
            raise ValueError("binary tensor byte length or padding is invalid")
        arr = np.frombuffer(data, dtype=target).reshape(shape).copy()
    else:
        if model_output:
            if _contains_bool(value):
                raise ValueError("booleans are not tensor numbers")
            value = np.asarray(value)
            if value.dtype.kind not in "iuf":
                raise ValueError("expected a numeric tensor")
        elif not isinstance(value, list) or not _numeric_tree(value):
            raise ValueError("expected nested arrays of numbers")
        with np.errstate(over="ignore", invalid="ignore"):
            arr = np.asarray(value, dtype=target)
    if not arr.size or not np.isfinite(arr).all():
        raise ValueError("tensor values must be nonempty and finite")
    return arr


def wire_tensor(value, dtype, binary=False):
    arr = tensor(value, dtype, model_output=True)
    if not binary:
        return arr.tolist()
    return {
        "encoding": "base64",
        "shape": list(arr.shape),
        "dtype": dtype,
        "data": base64.b64encode(arr.tobytes(order="C")).decode("ascii"),
    }


class Contract:
    def __init__(self, name, spaces, max_batch, max_horizon, optional_methods):
        if (not isinstance(name, str) or not positive(max_batch)
                or not positive(max_horizon)):
            raise ValueError("invalid model capabilities")
        if (spaces.keys() != {"observation", "action", "latent"}
                or not all(isinstance(space, Space) for space in spaces.values())):
            raise ValueError("expected observation, action and latent spaces")
        if (not isinstance(optional_methods, (list, tuple))
                or any(method not in OPTIONAL for method in optional_methods)
                or len(set(optional_methods)) != len(optional_methods)):
            raise ValueError("invalid optional methods")
        self.name = name
        self.spaces = spaces
        self.max_batch = max_batch
        self.max_horizon = max_horizon
        self.optional_methods = tuple(optional_methods)

    @classmethod
    def from_wire(cls, value):
        if value["version"] != VERSION:
            raise ValueError("server returned an incompatible protocol version")
        spaces = {key: Space.from_wire(value["spaces"][key])
                  for key in ("observation", "action", "latent")}
        return cls(value["name"], spaces, value["max_batch"], value["max_horizon"],
                   value["optional_methods"])

    def wire(self):
        return {
            "version": VERSION,
            "name": self.name,
            "spaces": {key: space.wire() for key, space in self.spaces.items()},
            "max_batch": self.max_batch,
            "max_horizon": self.max_horizon,
            "optional_methods": list(self.optional_methods),
        }

    def _array(self, value, space, prefix, model_output=False):
        feature_shape = self.spaces[space].shape if space else ()
        dtype = self.spaces[space].dtype if space else "float64"
        arr = tensor(value, dtype, model_output=model_output)
        if (arr.ndim != len(prefix) + len(feature_shape)
                or arr.shape[len(prefix):] != feature_shape
                or any(n is not None and n != size for n, size in zip(prefix, arr.shape))):
            raise ValueError("tensor does not match the required shape")
        if arr.shape[0] > self.max_batch or (len(prefix) == 2 and arr.shape[1] > self.max_horizon):
            raise ValueError("batch or horizon exceeds capability limits")
        if space:
            bounds = self.spaces[space]
            scalar = DTYPES[dtype].type
            if ((bounds.low is not None and (arr < scalar(bounds.low)).any())
                    or (bounds.high is not None and (arr > scalar(bounds.high)).any())):
                raise ValueError("tensor values exceed space bounds")
        return arr

    def inputs(self, method, params):
        required = {
            "encode": ("observation",), "predict": ("latent", "actions"),
            "score": ("latent", "goal"), "decode": ("latent",),
            "reset": (), "sample_actions": ("batch", "horizon"),
        }[method]
        if params.keys() != set(required):
            raise ValueError("unexpected or missing params")
        if method == "sample_actions":
            b, h = params["batch"], params["horizon"]
            if not positive(b) or b > self.max_batch or not positive(h) or h > self.max_horizon:
                raise ValueError("invalid sample batch or horizon")
            return {"batch": b, "horizon": h}, ("actions", "action", (b, h))
        if method == "reset":
            return {}, ("observation", "observation", (1,))
        first = required[0]
        args = {first: self._array(params[first], first, (None,))}
        batch = args[first].shape[0]
        if method == "predict":
            args["actions"] = self._array(params["actions"], "action", (batch, None))
            output = ("latents", "latent", (batch, args["actions"].shape[1]))
        elif method == "score":
            args["goal"] = self._array(params["goal"], "latent", (batch,))
            output = ("cost", None, (batch,))
        elif method == "encode":
            output = ("latent", "latent", (batch,))
        else:
            output = ("observation", "observation", (batch,))
        return args, output

    def output(self, value, target, *, model_output=False):
        _, space, prefix = target
        return self._array(value, space, prefix, model_output)
