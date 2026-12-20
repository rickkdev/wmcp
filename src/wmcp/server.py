import logging
import sys
from abc import ABC, abstractmethod
from http.server import BaseHTTPRequestHandler, HTTPServer

from .protocol import OPTIONAL, REQUIRED, VERSION, Contract, dumps, loads, wire_tensor

logger = logging.getLogger(__name__)


class WorldModel(ABC):
    """Implement required methods on NumPy arrays with explicit batch axes."""

    name: str
    spaces: dict
    max_batch = 256
    max_horizon = 64

    @abstractmethod
    def encode(self, observation):
        """Return one latent per observation."""

    @abstractmethod
    def predict(self, latent, actions):
        """Return the predicted latent after each action."""

    @abstractmethod
    def score(self, latent, goal):
        """Return one cost per pair, with lower values preferred."""


class Server:
    def __init__(self, model, *, binary=False):
        self.model = model
        optional = [name for name in OPTIONAL if callable(getattr(model, name, None))]
        self.contract = Contract(model.name, model.spaces, model.max_batch,
                                 model.max_horizon, optional)
        self.binary = binary

    def handle(self, raw):
        """Handle one UTF-8 JSON-RPC message, returning UTF-8 response bytes."""
        response = {"jsonrpc": "2.0", "id": None}

        def error(code, message):
            return dumps({**response, "error": {"code": code, "message": message}}).encode()

        try:
            request = loads(raw)
        except (ValueError, RecursionError):
            return error(-32700, "Parse error")
        if not isinstance(request, dict):
            return error(-32600, "Invalid request")
        rpc_id = request.get("id")
        if type(rpc_id) not in (str, int):
            return error(-32600, "Invalid request ID")
        response["id"] = rpc_id
        method = request.get("method")
        if request.get("jsonrpc") != "2.0" or not isinstance(method, str):
            return error(-32600, "Invalid request")
        if method not in REQUIRED and method not in self.contract.optional_methods:
            return error(-32601, "Method not found")
        params = request.get("params", {})
        if not isinstance(params, dict):
            return error(-32602, "Params must be an object")
        if method == "initialize":
            if params.keys() != {"version"} or not isinstance(params["version"], str):
                return error(-32602, "Expected a version string")
            if params["version"] != VERSION:
                return error(-32001, "Unsupported WMCP version")
            result = self.contract.wire()
        else:
            try:
                args, target = self.contract.inputs(method, params)
            except (ValueError, TypeError, OverflowError, RecursionError) as exc:
                return error(-32602, str(exc))
            try:
                value = self.contract.output(getattr(self.model, method)(**args), target,
                                             model_output=True)
                key, space, _ = target
                dtype = self.contract.spaces[space].dtype if space else "float64"
                result = {key: wire_tensor(value, dtype, self.binary)}
            except Exception:
                logger.exception("Model failed during %s", method)
                return error(-32603, "Internal error")
        return dumps({**response, "result": result}).encode()

    def serve_stdio(self):
        for line in sys.stdin.buffer:
            sys.stdout.buffer.write(self.handle(line) + b"\n")
            sys.stdout.buffer.flush()

    def http_server(self, host="127.0.0.1", port=8765, *, request_timeout=5):
        rpc = self

        class Handler(BaseHTTPRequestHandler):
            timeout = request_timeout

            def do_POST(self):
                if self.path != "/wmcp":
                    self.send_error(404)
                    return
                if self.headers.get_content_type() != "application/json":
                    self.send_error(415)
                    return
                length = self.headers.get("Content-Length", "")
                if not length.isascii() or not length.isdecimal():
                    self.send_error(411)
                    return
                raw = self.rfile.read(int(length))
                if len(raw) != int(length):
                    self.send_error(400)
                    return
                body = rpc.handle(raw)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format, *args):
                logger.debug(format, *args)

        return HTTPServer((host, port), Handler)
