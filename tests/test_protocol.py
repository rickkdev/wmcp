import json
from pathlib import Path

import numpy as np
import pytest
from jsonschema import Draft202012Validator

from wmcp import Server, Space, WorldModel
from wmcp.models import PointModel
from wmcp.protocol import dumps, loads, tensor, wire_tensor


def request(method, params, rpc_id="abc"):
    return {"jsonrpc": "2.0", "id": rpc_id, "method": method, "params": params}


@pytest.fixture
def rpc():
    server = Server(PointModel())
    return lambda method, **params: loads(server.handle(dumps(request(method, params)).encode()))


@pytest.mark.parametrize("binary", [False, True])
def test_schema_and_all_methods(binary):
    schema = json.loads((Path(__file__).resolve().parents[1] /
                         "schema/messages.schema.json").read_text())
    Draft202012Validator.check_schema(schema)
    validate = Draft202012Validator(schema)
    core = Server(PointModel(), binary=binary)
    obs = wire_tensor([[0.25, 0.5]], "float32", binary)
    actions = [[[1, -1], [1, -1]]]
    for method, params in [
        ("initialize", {"version": "0.1"}),
        ("encode", {"observation": obs}),
        ("predict", {"latent": obs, "actions": actions}),
        ("score", {"latent": obs, "goal": obs}),
        ("decode", {"latent": obs}),
        ("reset", {}),
        ("sample_actions", {"batch": 1, "horizon": 2}),
    ]:
        message = request(method, params)
        validate.validate(message)
        reply = loads(core.handle(dumps(message).encode()))
        validate.validate(reply)
        assert reply["id"] == message["id"]
        validate.evolve(schema={"$ref": f"#/$defs/results/{method}"}).validate(reply["result"])
        if method == "predict":
            np.testing.assert_allclose(tensor(reply["result"]["latents"], "float32"),
                                       [[[0.5, 0.25], [0.75, 0.0]]])
    error = loads(core.handle(b"{"))
    validate.validate(error)
    assert not validate.is_valid({**error, "id": 1, "result": {"latent": obs}})


@pytest.mark.parametrize("observation", [
    [0, 0], [], [[True, 0]], [[1, 2], [3]], [[1e80, 0]],
    {"encoding": "base64", "dtype": "float64", "shape": [1, 2], "data": "AAAAAAAAAAA="},
    {"encoding": "base64", "dtype": "float32", "shape": [True, 2], "data": "AAAAAAAAAAA="},
    {"encoding": "base64", "dtype": "float32", "shape": [1, 2], "data": "AAAAAAAAAAA==="},
    {"encoding": "base64", "dtype": "float32", "shape": [1, 2], "data": "AAAA"},
])
def test_invalid_tensors(rpc, observation):
    assert rpc("encode", observation=observation)["error"]["code"] == -32602


def test_bounds_batch_and_horizon(rpc):
    for actions in ([[[2, 0]]], [[[0, 0]]] * 2, [[[0, 0]] * 65]):
        assert rpc("predict", latent=[[0, 0]], actions=actions)["error"]["code"] == -32602
    assert rpc("encode", observation=[[0, 0]] * 257)["error"]["code"] == -32602
    assert rpc("sample_actions", batch=True, horizon=1)["error"]["code"] == -32602
    assert rpc("score", latent=[[0, 0]], goal=[[0, 0], [0, 0]])["error"]["code"] == -32602


def test_errors(rpc):
    assert rpc("initialize", version="9.9")["error"]["code"] == -32001
    assert rpc("initialize")["error"]["code"] == -32602
    assert rpc("decode", latent=[[0, 0]], unused=True)["error"]["code"] == -32602
    assert rpc("__init__")["error"]["code"] == -32601
    handle = Server(PointModel()).handle
    for raw, code in [(b"\xff", -32700), (b"[]", -32600),
                      (b'{"jsonrpc":"2.0","method":"reset"}', -32600),
                      (b'{"jsonrpc":"2.0","id":true,"method":"reset"}', -32600)]:
        reply = loads(handle(raw))
        assert reply["jsonrpc"] == "2.0"
        assert reply["id"] is None
        assert reply["error"]["code"] == code


def test_binary_is_little_endian():
    encoded = wire_tensor(np.array([[1.0, -2.0]], dtype=">f4"), "float32", True)
    assert encoded["data"] == "AACAPwAAAMA="
    np.testing.assert_array_equal(tensor(encoded, "float32"), [[1, -2]])


@pytest.mark.parametrize("binary", [False, True])
@pytest.mark.parametrize("values", [
    [[True, 1]],
    ((1, np.bool_(False)),),
    [np.array([True, False]), [1, 2]],
])
def test_tensor_serialization_rejects_mixed_booleans(values, binary):
    with pytest.raises(ValueError, match="booleans are not tensor numbers"):
        wire_tensor(values, "float32", binary)


@pytest.mark.parametrize("binary", [False, True])
def test_server_passes_writable_tensors_to_models(binary):
    class InPlaceModel(PointModel):
        def encode(self, observation):
            observation += 1
            return observation

    server = Server(InPlaceModel())
    value = wire_tensor([[0, 1]], "float32", binary)
    response = server.handle(dumps(request("encode", {"observation": value})).encode())
    assert loads(response)["result"]["latent"] == [[1, 2]]


class MinimalModel(WorldModel):
    name = "minimal"
    spaces = {"observation": Space((1,), low=0.1, high=0.1),
              "action": Space((1,), low=0, high=1), "latent": Space((1,))}

    def encode(self, observation):
        return observation

    def predict(self, latent, actions):
        return latent[:, None] + np.cumsum(actions, axis=1)

    def score(self, latent, goal):
        return np.nan * latent[:, 0]


def test_optional_methods_and_invalid_model_output():
    server = Server(MinimalModel())

    def call(method, **params):
        return loads(server.handle(dumps(request(method, params)).encode()))

    assert call("initialize", version="0.1")["result"]["optional_methods"] == []
    assert call("reset")["error"]["code"] == -32601
    assert call("encode", observation=[[0.1]])["result"]["latent"][0][0] == float(np.float32(0.1))
    assert call("score", latent=[[1]], goal=[[1]])["error"]["code"] == -32603
