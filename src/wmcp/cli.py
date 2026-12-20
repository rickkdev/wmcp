import argparse
import json
import os
import shlex
import sys

import numpy as np

from .client import Client
from .conformance import check
from .models import InertialModel, PointModel
from .planner import plan
from .protocol import RPCError
from .server import Server

MODELS = {"point": PointModel, "inertial": InertialModel}


def _target(value):
    if value.startswith(("http://", "https://")):
        return value
    command = value if os.name == "nt" else shlex.split(value)
    if not command or (isinstance(command, str) and not command.strip()):
        raise ValueError("empty server command")
    return command


def _demo(client, start, goal, steps):
    if steps < 1:
        raise ValueError("steps must be positive")
    observation = client.reset() if start is None else [start]
    state = client.encode(observation)
    destination = client.encode([goal])
    initial = client.score(state, destination)[0]
    rng = np.random.default_rng(7)
    for remaining in range(steps, 0, -1):
        actions = plan(client, state, destination, rng, horizon=min(8, remaining))
        state = client.predict(state, actions[None, :1])[:, 0]
    final = client.score(state, destination)[0]
    print(f"{client.contract.name}: simulated cost {initial:.6f} -> {final:.6f}")
    if "decode" in client.contract.optional_methods:
        print(f"final observation: {client.decode(state)[0].tolist()}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="wmcp")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="serve a reference model")
    serve.add_argument("--model", choices=MODELS, default="point")
    serve.add_argument("--transport", choices=("stdio", "http"), default="stdio")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--binary", action="store_true", help="send tensor results as base64")
    for name, help_text in (("conformance", "check a server"), ("plan", "run the CEM/MPC demo")):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("target", help="quoted stdio server command or HTTP URL")
        if name == "plan":
            command.add_argument("--start", type=json.loads, help="initial observation as JSON")
            command.add_argument("--goal", type=json.loads, default=[1.0, -0.75])
            command.add_argument("--steps", type=int, default=10)
    args = parser.parse_args(argv)
    try:
        if args.command == "serve":
            server = Server(MODELS[args.model](), binary=args.binary)
            if args.transport == "stdio":
                server.serve_stdio()
            else:
                with server.http_server(args.host, args.port) as http:
                    print(f"WMCP server listening on http://{args.host}:{http.server_port}/wmcp",
                          file=sys.stderr, flush=True)
                    http.serve_forever()
        else:
            with Client(_target(args.target)) as client:
                if args.command == "conformance":
                    print(f"PASS {client.contract.name}: " + "; ".join(check(client)))
                else:
                    _demo(client, args.start, args.goal, args.steps)
    except KeyboardInterrupt:
        return 130
    except (ValueError, TypeError, KeyError, OSError, RPCError) as exc:
        print(f"wmcp: {exc}", file=sys.stderr)
        return 1
    return 0
