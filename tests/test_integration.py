import re
import socket
import subprocess
from threading import Thread

import pytest

from wmcp import Client, Server
from wmcp.conformance import check
from wmcp.models import InertialModel


@pytest.mark.parametrize(("model", "latent_shape"), [("point", (2,)), ("inertial", (4,))])
def test_stdio(model, latent_shape):
    with Client(["wmcp", "serve", "--model", model, "--binary"]) as client:
        assert client.contract.spaces["latent"].shape == latent_shape
        assert check(client)[-1] == "error handling"


def test_http():
    with Server(InertialModel()).http_server(port=0) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            with Client(f"http://127.0.0.1:{server.server_port}/wmcp") as client:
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
