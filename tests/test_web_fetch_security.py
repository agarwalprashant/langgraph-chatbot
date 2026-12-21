"""The web-page tool must never reach a private or local address."""

import importlib.util
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

SERVER_FILE = Path(__file__).resolve().parents[1] / "mcp-servers" / "web_research_server.py"
PUBLIC = "93.184.215.14"
BLOCKED = {"error": "Private or local network addresses cannot be fetched."}


@pytest.fixture
def web():
    spec = importlib.util.spec_from_file_location("web_research_server", SERVER_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def internal():
    """A local web server standing in for a private service, recording what reaches it."""
    hosts = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            hosts.append(self.headers["Host"])
            if self.path == "/redirect":
                self.send_response(302)
                self.send_header("Location", "http://rebind.test/secret")
                self.end_headers()
                return
            body = b"<title>Internal</title>secret page"
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_port, hosts
    server.shutdown()
    server.server_close()


def fake_dns(monkeypatch, answers):
    """Answer each lookup of a .test name with the next address, repeating the last one."""
    real, lookups = socket.getaddrinfo, []

    def getaddrinfo(host, port, *args, **kwargs):
        if not str(host).endswith(".test"):
            return real(host, port, *args, **kwargs)
        address = answers[min(len(lookups), len(answers) - 1)]
        lookups.append(host)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port or 0))]

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    return lookups


def test_dns_change_after_the_first_check_is_blocked(web, internal, monkeypatch):
    port, hosts = internal
    lookups = fake_dns(monkeypatch, [PUBLIC, "127.0.0.1"])

    # The early check sees the public address; the connection would see the private one.
    page = web.fetch_public_page(f"http://rebind.test:{port}/", resolver=lambda *a, **k: socket.getaddrinfo(*a, **k))

    assert page == BLOCKED
    assert len(lookups) == 2
    assert hosts == []


def test_connection_uses_the_address_that_was_checked(web, monkeypatch):
    lookups = fake_dns(monkeypatch, [PUBLIC, "127.0.0.1"])
    connected = []

    def create_connection(address, *_args, **_kwargs):
        connected.append(address)
        raise OSError("stop here")

    monkeypatch.setattr(web, "create_connection", create_connection)
    with pytest.raises(web.requests.ConnectionError):
        web.public_get("http://rebind.test/")

    assert connected == [(PUBLIC, 80)]
    assert len(lookups) == 1


def test_redirect_to_a_private_address_is_blocked(web, internal, monkeypatch):
    port, hosts = internal
    fake_dns(monkeypatch, ["127.0.0.1"])
    # Allow only the first hop, so the redirect target faces the real check.
    real_check, calls = web.is_public_address, []

    def first_hop_only(address):
        calls.append(address)
        return len(calls) <= 2 or real_check(address)

    monkeypatch.setattr(web, "is_public_address", first_hop_only)
    page = web.fetch_public_page(f"http://start.test:{port}/redirect", resolver=lambda *a, **k: socket.getaddrinfo(*a, **k))

    assert page == BLOCKED
    assert hosts == [f"start.test:{port}"]


def test_allowed_page_is_read_with_its_own_hostname(web, internal, monkeypatch):
    port, hosts = internal
    fake_dns(monkeypatch, ["127.0.0.1"])
    monkeypatch.setattr(web, "is_public_address", lambda _address: True)

    page = web.fetch_public_page(f"http://site.test:{port}/", resolver=lambda *a, **k: socket.getaddrinfo(*a, **k))

    assert page["title"] == "Internal"
    assert hosts == [f"site.test:{port}"]


def test_proxy_settings_cannot_bypass_the_check(web, internal, monkeypatch):
    port, hosts = internal
    monkeypatch.setenv("HTTP_PROXY", f"http://127.0.0.1:{port}")
    monkeypatch.setenv("http_proxy", f"http://127.0.0.1:{port}")

    with pytest.raises(web.PrivateAddressError):
        web.public_get("http://127.0.0.1/")
    assert hosts == []


@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1", "10.0.0.5", "172.17.0.1", "192.168.1.1", "100.64.0.1", "0.0.0.0",
        "169.254.169.254", "224.0.0.1", "::1", "fd00::1", "fe80::1", "ff02::1",
        "::ffff:127.0.0.1", "64:ff9b::7f00:1", "2002:7f00:1::",
    ],
)
def test_private_addresses(web, address):
    assert not web.is_public_address(address)


@pytest.mark.parametrize("address", [PUBLIC, "8.8.8.8", "2606:4700::1111", "64:ff9b::808:808"])
def test_public_addresses(web, address):
    assert web.is_public_address(address)
