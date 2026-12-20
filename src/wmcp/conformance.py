import numpy as np

from .protocol import DTYPES, RPCError, wire_tensor


def _expect_error(client, code, method, **params):
    try:
        client.call(method, **params)
    except RPCError as error:
        if error.code == code:
            return
        raise ValueError(f"{method}: expected RPC error {code}, got {error.code}") from error
    raise ValueError(f"{method}: expected RPC error {code}, got success")


def _probe_tensor(space, prefix):
    value = 0
    if space.low is not None:
        value = max(space.low, value)
    if space.high is not None:
        value = min(space.high, value)
    return np.full((*prefix, *space.shape), value, dtype=DTYPES[space.dtype])


def check(client):
    """Raise on failure; return the names of the completed checks."""
    contract = client.contract
    batch, horizon = min(2, contract.max_batch), min(2, contract.max_horizon)
    observation, action_space = (contract.spaces[key] for key in ("observation", "action"))
    data = _probe_tensor(observation, (batch,))
    actions = _probe_tensor(action_space, (batch, horizon))
    checks = ["initialize"]
    for binary in (False, True):
        client.binary = binary
        latent = client.encode(data)
        predicted = client.predict(latent, actions)
        client.score(predicted[:, -1], latent)
        checks.append("encode, predict, score (" + ("base64" if binary else "JSON") + ")")
    latent_dtype = contract.spaces["latent"].dtype
    result = client.call("predict", latent=wire_tensor(latent, latent_dtype, True),
                         actions=wire_tensor(actions, action_space.dtype))
    contract.output(result["latents"], ("latents", "latent", (batch, horizon)))
    checks.append("mixed input encodings")

    probes = {
        "decode": lambda: client.decode(latent),
        "reset": client.reset,
        "sample_actions": lambda: client.sample_actions(batch, horizon),
    }
    for name, probe in probes.items():
        if name in contract.optional_methods:
            probe()
            checks.append(name)
        else:
            params = {"decode": {"latent": wire_tensor(latent, latent_dtype)},
                      "reset": {}, "sample_actions": {"batch": batch, "horizon": horizon}}
            _expect_error(client, -32601, name, **params[name])

    _expect_error(client, -32001, "initialize", version="unsupported")
    _expect_error(client, -32601, "wmcp.nonexistent")
    _expect_error(client, -32602, "encode", observation=[])
    _expect_error(client, -32602, "encode", observation={
        "encoding": "base64", "shape": list(data.shape),
        "dtype": observation.dtype, "data": "AA==",
    })
    if "sample_actions" in contract.optional_methods:
        _expect_error(client, -32602, "sample_actions", batch=0, horizon=horizon)
        _expect_error(client, -32602, "sample_actions", batch=batch,
                      horizon=contract.max_horizon + 1)
    for raw, code in ((b"{", -32700), (b"[]", -32600)):
        reply = client.exchange(raw)
        if (not isinstance(reply, dict) or reply.get("jsonrpc") != "2.0"
                or "id" not in reply or reply["id"] is not None or "result" in reply
                or not isinstance(reply.get("error"), dict)
                or reply["error"].get("code") != code
                or not isinstance(reply["error"].get("message"), str)):
            raise ValueError(f"invalid error reply to {raw!r}")
    return checks + ["error handling"]
