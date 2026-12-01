import importlib.util
import os
from pathlib import Path
from unittest.mock import patch
import pytest


@pytest.fixture
def service():
    spec = importlib.util.spec_from_file_location(
        "checkout_service", Path(__file__).parents[1] / "microservice/service.py"
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(os.environ, {"SERVICE_ROLE": "ledger"}):
        spec.loader.exec_module(module)
    return module


def test_pool_retirement_closes_idle_connections(service):
    class Conn:
        closed = False

        def close(self):
            self.closed = True

    service.apply({})
    old = service.POOL
    conn = Conn()
    old.idle.put(conn)
    service.apply({"pool_size": 2})
    assert old.retired and conn.closed


def test_admission_caps_server_work_and_keeps_metrics_available(service):
    import concurrent.futures
    import http.server
    import json
    import threading
    import urllib.request
    import urllib.error

    entered = threading.Event()
    release = threading.Event()

    class BlockingPool:
        def query(self, hold):
            entered.set()
            assert release.wait(3)
            return 0, 0

    service.apply({"max_active": 1})
    service.POOL = BlockingPool()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), service.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = "http://127.0.0.1:" + str(server.server_port)

    def fetch(path):
        with urllib.request.urlopen(url + path, timeout=3) as r:
            return json.load(r)

    try:
        with concurrent.futures.ThreadPoolExecutor() as executor:
            first = executor.submit(fetch, "/request")
            assert entered.wait(2)
            with pytest.raises(urllib.error.HTTPError) as e:
                fetch("/request")
            assert e.value.code == 503
            counts = fetch("/metrics")["counters"]
            assert (
                counts["active_requests"] == 1 and counts["admission_rejections"] == 1
            )
            release.set()
            first.result()
        counts = fetch("/metrics")["counters"]
        assert counts["active_requests"] == 0 and counts["completed_requests"] == 2
        assert counts["failed_requests"] == 1
        assert fetch("/request")["trace"][0]["error"] is False
    finally:
        release.set()
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("limit", [0, 65, True])
def test_admission_limit_is_bounded(service, limit):
    with pytest.raises(ValueError):
        service.apply({"max_active": limit})
