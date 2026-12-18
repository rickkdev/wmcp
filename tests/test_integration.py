import re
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


@pytest.mark.parametrize("model", ["point", "inertial"])
def test_same_planner_reduces_cost(model):
    result = subprocess.run(["wmcp", "plan", f"wmcp serve --model {model}"],
                            capture_output=True, text=True, check=True, timeout=30)
    match = re.search(r"simulated cost (\d+\.\d+) -> (\d+\.\d+)", result.stdout)
    initial, final = map(float, match.groups())
    assert initial > 1
    assert final < 0.02
