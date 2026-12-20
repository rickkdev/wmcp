import os
import re
import socket
import subprocess
import sys
from threading import Thread
from types import SimpleNamespace

import pytest

from wmcp import Client, Server
from wmcp import cli
from wmcp.conformance import check
from wmcp.models import InertialModel


def test_windows_stdio_command_keeps_original_quoting(monkeypatch):
    monkeypatch.setattr(cli, "os", SimpleNamespace(name="nt"))
    command = r'"C:\Program Files\Python\python.exe" "C:\local models\server.py"'
    assert cli._target(command) == command
    with pytest.raises(ValueError, match="empty server command"):
        cli._target("  ")


def test_https_target_is_case_insensitive():
    assert cli._target("HTTPS://localhost/wmcp") == "HTTPS://localhost/wmcp"


@pytest.mark.parametrize(("model", "latent_shape"), [("point", (2,)), ("inertial", (4,))])
def test_stdio(model, latent_shape):
    with Client(["wmcp", "serve", "--model", model, "--binary"]) as client:
        assert client.contract.spaces["latent"].shape == latent_shape
        assert check(client)[-1] == "error handling"


def test_stdio_times_out_waiting_for_complete_reply():
    script = """
import sys
import time
from wmcp import Server
from wmcp.models import PointModel

print(Server(PointModel()).handle(sys.stdin.buffer.readline()).decode(), flush=True)
sys.stdin.buffer.readline()
print("{", end="", flush=True)
time.sleep(30)
"""
    with Client([sys.executable, "-c", script]) as client:
        client.timeout = 0.1
        process = client.process
        with pytest.raises(TimeoutError, match="stdio RPC response timed out"):
            client.reset()
        assert process.poll() is not None


@pytest.mark.skipif(os.name != "posix", reason="uses POSIX process groups")
def test_stdio_timeout_closes_pipes_inherited_by_descendants():
    script = """
import subprocess
import sys
from wmcp import Server
from wmcp.models import PointModel

subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
print(Server(PointModel()).handle(sys.stdin.buffer.readline()).decode(), flush=True)
sys.stdin.buffer.readline()
"""
    with Client([sys.executable, "-c", script]) as client:
        client.timeout = 0.1
        process = client.process
        with pytest.raises(TimeoutError, match="stdio RPC response timed out"):
            client.reset()
        assert process.stdin.closed and process.stdout.closed


def test_http():
    with Server(InertialModel()).http_server(port=0) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            with Client(cli._target(f"HtTp://127.0.0.1:{server.server_port}/wmcp")) as client:
                assert check(client)[-1] == "error handling"
        finally:
            server.shutdown()
            thread.join()


def test_http_closes_idle_request():
    with Server(InertialModel()).http_server(port=0, request_timeout=0.1) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            with socket.create_connection(server.server_address, timeout=2) as connection:
                connection.sendall(b"POST /wmcp HTTP/1.1\r\n")
                assert connection.recv(1) == b""
            with Client(f"http://127.0.0.1:{server.server_port}/wmcp") as client:
                assert client.contract.name == "inertial"
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("model", ["point", "inertial"])
def test_same_planner_reduces_cost(model):
    result = subprocess.run(["wmcp", "plan", f"wmcp serve --model {model}"],
                            capture_output=True, text=True, check=True, timeout=30)
    match = re.search(r"simulated cost (\d+\.\d+) -> (\d+\.\d+)", result.stdout)
    initial, final = map(float, match.groups())
    assert initial > 1
    assert final < 0.02
