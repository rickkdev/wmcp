# WMCP — World Model Context Protocol

WMCP is an open protocol for asking a world model what would happen if you
took some actions. A planner can search through possible futures without
knowing the model's architecture, training framework, or latent layout.

```text
              initialize · encode · predict · score
  Planner  ─────────────── JSON-RPC ─────────────────►  World model
           ◄──────────────────────────────────────────
             capabilities · latents · rollout · costs
                       stdio or HTTP
```

The [v0.1 spec](SPEC.md) and [message schema](schema/messages.schema.json)
are language-independent; the Python implementation is a CPU-only reference
with NumPy as its only runtime dependency.

## Quickstart

From a clone, with Python 3.10+ (activate the venv via
`.venv\Scripts\Activate.ps1` in PowerShell):

```sh
python3 -m venv .venv && . .venv/bin/activate && python -m pip install -e .
```

Run **the same** cross-entropy method (CEM) planner against two different
servers. The planner repeatedly plans a horizon, takes its first action in
the model, and replans with a shorter horizon as the step budget runs out
(model predictive control):

```sh
wmcp plan 'wmcp serve --model point'
wmcp plan 'wmcp serve --model inertial'
wmcp conformance 'wmcp serve --model inertial --binary'
```

The first model has a two-dimensional position latent and instantaneous
motion. The second has a four-dimensional position-and-velocity latent with
damped inertia. Both accept 2D observations and actions. They're analytic
teaching models, not trained JEPAs: `encode` maps observations to latents,
`predict` performs action-conditioned latent rollouts, and `score` compares
latents. The demo reports **simulated** costs, not physical robot performance.
The reference planner needs bounded actions; the demo needs either a server
with `reset` or an explicit `--start`, and takes a JSON `--goal` observation.

To run over HTTP, start a server in one terminal and connect from another:

```sh
wmcp serve --model inertial --transport http
```

```sh
wmcp conformance http://127.0.0.1:8765/wmcp
wmcp plan http://127.0.0.1:8765/wmcp
```

Both transports are for trusted local use. The stdio client starts its
command directly, without a shell; only pass commands you trust.

## Implement a model

Subclass `wmcp.WorldModel`, set a `name` and `spaces` with `wmcp.Space`
entries for `observation`, `action`, and `latent`, and implement
`encode(observation)`, `predict(latent, actions)`, and `score(latent, goal)`.
Each method takes NumPy arrays and returns a NumPy array. See the
[reference models](src/wmcp/models.py) for examples. Add optional methods
only if supported. Run `wmcp.Server(MyModel()).serve_stdio()` or use
`Server.http_server()` as a context manager and call `serve_forever()`.

Use `wmcp.Client(url_or_argv)` as a context manager on the planner side.
On Windows the CLI passes server command lines through without POSIX splitting.
It initializes on connect and exposes advertised shapes, dtypes and limits
via `client.contract`. Use `binary=True` to send tensors as Base64;
both output encodings are accepted regardless of that setting.
The stdio client closes the connection on an RPC timeout.

## Development

```sh
python -m pip install -e '.[test]' && python -m pytest
```

MIT licensed.
