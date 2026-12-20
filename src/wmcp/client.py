import os
import signal
import subprocess
from queue import Empty, Queue
from threading import Thread
from urllib.request import Request, urlopen

from .protocol import VERSION, Contract, RPCError, dumps, loads, wire_tensor


def is_http_url(value):
    return isinstance(value, str) and value.lower().startswith(("http://", "https://"))


class Client:
    """Connect by HTTP URL, stdio argv, or a native Windows command line."""

    def __init__(self, target, *, binary=False, timeout=10):
        self.binary = binary
        self.timeout = timeout
        self.url = target if is_http_url(target) else None
        self.process = None if self.url else subprocess.Popen(
            target, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            start_new_session=os.name == "posix",
        )
        if self.process is not None:
            self._requests = Queue()
            self._replies = Queue()
            self._worker = Thread(
                target=self._stdio_io, args=(self.process, self._requests, self._replies),
                daemon=True,
            )
            self._worker.start()
        self.next_id = 0
        try:
            self.contract = Contract.from_wire(self.call("initialize", version=VERSION))
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @staticmethod
    def _stdio_io(process, requests, replies):
        with process.stdin, process.stdout:
            for line in iter(requests.get, None):
                try:
                    process.stdin.write(line)
                    process.stdin.flush()
                    replies.put(process.stdout.readline())
                except OSError as exc:
                    replies.put(exc)

    @staticmethod
    def _kill_stdio(process):
        if os.name == "posix":
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            process.kill()

    def close(self):
        if self.process is not None:
            process, self.process = self.process, None
            self._requests.put(None)
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self._kill_stdio(process)
                process.wait()
            self._worker.join(timeout=1)

    def exchange(self, raw):
        """Send raw bytes (without a stdio newline) and parse the reply."""
        if self.url:
            request = Request(self.url, data=raw, headers={"Content-Type": "application/json"})
            with urlopen(request, timeout=self.timeout) as response:
                if response.status != 200 or response.headers.get_content_type() != "application/json":
                    raise ValueError("invalid HTTP RPC response")
                body = response.read()
        else:
            if self.process is None:
                raise ValueError("client is closed")
            self._requests.put(raw + b"\n")
            try:
                body = self._replies.get(timeout=self.timeout)
            except Empty:
                self._kill_stdio(self.process)
                self.close()
                raise TimeoutError("stdio RPC response timed out") from None
            if isinstance(body, OSError):
                raise body
            if not body.endswith(b"\n"):
                raise ValueError("server closed stdout without a complete reply")
        return loads(body)

    def call(self, method, **params):
        self.next_id += 1
        rpc_id = self.next_id
        request = {"jsonrpc": "2.0", "id": rpc_id, "method": method, "params": params}
        reply = self.exchange(dumps(request).encode())
        if (not isinstance(reply, dict) or reply.get("jsonrpc") != "2.0"
                or type(reply.get("id")) is not int or reply["id"] != rpc_id
                or ("error" in reply) == ("result" in reply)):
            raise ValueError("invalid JSON-RPC reply")
        if "error" in reply:
            error = reply["error"]
            if (not isinstance(error, dict) or type(error.get("code")) is not int
                    or not isinstance(error.get("message"), str)):
                raise ValueError("invalid JSON-RPC error")
            raise RPCError(error["code"], error["message"])
        if not isinstance(reply["result"], dict):
            raise ValueError("result must be an object")
        return reply["result"]

    def _tensor(self, value, space):
        return wire_tensor(value, self.contract.spaces[space].dtype, self.binary)

    def _model_call(self, method, **params):
        _, target = self.contract.inputs(method, params)
        result = self.call(method, **params)
        return self.contract.output(result[target[0]], target)

    def encode(self, observation):
        return self._model_call("encode", observation=self._tensor(observation, "observation"))

    def predict(self, latent, actions):
        return self._model_call("predict", latent=self._tensor(latent, "latent"),
                                actions=self._tensor(actions, "action"))

    def score(self, latent, goal):
        return self._model_call("score", latent=self._tensor(latent, "latent"),
                                goal=self._tensor(goal, "latent"))

    def decode(self, latent):
        return self._model_call("decode", latent=self._tensor(latent, "latent"))

    def reset(self):
        return self._model_call("reset")

    def sample_actions(self, batch, horizon):
        return self._model_call("sample_actions", batch=batch, horizon=horizon)
