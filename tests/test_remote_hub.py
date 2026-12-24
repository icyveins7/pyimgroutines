"""Loopback TCP tests for the remote plotting relay hub.

These tests bind :class:`RemotePlotHub` on ``127.0.0.1:0`` and drive it with
minimal fake viewer and fake client sockets. They check the routing rules
that later ``viewer.py`` and ``proxy.py`` will depend on: fail-fast when no
viewer is connected, raw NumPy buffer round-trips, concurrent ``req_id``
correlation, viewer disconnects that must not hang scripts, and clean
viewer reconnects after a dropped laptop session.
"""

import socket
import threading
import time
import unittest

import numpy as np

from pyimgroutines.plots.remote.hub import RemotePlotHub
from pyimgroutines.plots.remote.protocol import (
    decode_value,
    encode_value,
    recv_message,
    send_message,
)

_TIMEOUT = 5.0


def _connect(address):
    """Open a loopback TCP socket to the hub and apply a test timeout."""
    sock = socket.create_connection(address, timeout=_TIMEOUT)
    sock.settimeout(_TIMEOUT)
    return sock


def _close_sock(sock):
    """Unblock a peer recv with ``shutdown``, then close the socket.

    Closing a socket from another thread does not always wake ``recv`` on
    Linux, so tests shut the connection down first.
    """
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    try:
        sock.close()
    except OSError:
        pass


def _handshake(sock, role):
    """Send the role hello that ``viewer.py`` / ``proxy.py`` will send first."""
    send_message(sock, {"type": "hello", "role": role})
    header, _buffers = recv_message(sock)
    return header


class _FakeViewer:
    """Minimal viewer peer: handshake, then reply to RPCs until stopped.

    ``handler(header, buffers)`` returns the reply ``(header, buffers)``.
    A handler may close the socket to simulate a laptop disconnect mid-RPC.
    """

    def __init__(self, address, handler):
        """Connect as role ``viewer`` and start the reply loop on a thread."""
        self.sock = _connect(address)
        hello = _handshake(self.sock, "viewer")
        if hello.get("type") != "hello_ok":
            raise AssertionError(f"viewer handshake failed: {hello}")
        self._handler = handler
        self._stop = threading.Event()
        self._write_lock = threading.Lock()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        """Receive forwarded RPCs and dispatch each reply on its own thread.

        Concurrent replies let the hub tests prove that out-of-order viewer
        answers still land on the originating client.
        """
        try:
            while not self._stop.is_set():
                header, buffers = recv_message(self.sock)
                worker = threading.Thread(
                    target=self._reply, args=(header, buffers), daemon=True
                )
                worker.start()
        except (EOFError, OSError):
            pass

    def _reply(self, header, buffers):
        """Run the test handler and write one reply, or drop the socket."""
        try:
            reply = self._handler(header, buffers)
            if reply is None:
                _close_sock(self.sock)
                return
            reply_header, reply_buffers = reply
            with self._write_lock:
                send_message(self.sock, reply_header, reply_buffers)
        except (EOFError, OSError):
            pass

    def close(self):
        """Stop the reply loop and close the viewer socket."""
        self._stop.set()
        _close_sock(self.sock)
        self._thread.join(timeout=_TIMEOUT)


class _FakeClient:
    """Minimal proxy peer: handshake as ``client`` and perform blocking RPCs."""

    def __init__(self, address):
        """Connect as role ``client`` and complete the hub hello handshake."""
        self.sock = _connect(address)
        hello = _handshake(self.sock, "client")
        if hello.get("type") != "hello_ok":
            raise AssertionError(f"client handshake failed: {hello}")

    def rpc(self, req_id, payload, buffers=()):
        """Send one RPC with ``req_id`` and return the hub's reply frame."""
        send_message(
            self.sock,
            {"type": "rpc", "req_id": req_id, "payload": payload},
            buffers,
        )
        return recv_message(self.sock)

    def close(self):
        """Close the client socket."""
        _close_sock(self.sock)


def _echo_handler(header, buffers):
    """Echo the request payload and raw buffers back as an ``rpc_result``."""
    return (
        {
            "type": "rpc_result",
            "req_id": header["req_id"],
            "payload": header.get("payload"),
        },
        buffers,
    )


class RemoteHubTests(unittest.TestCase):
    """Verify hub handshake, RPC routing, correlation, and disconnect handling."""

    def setUp(self):
        """Start a hub on an ephemeral loopback port for each test."""
        self.hub = RemotePlotHub(port=0)
        self.hub.start()
        self.address = self.hub.address

    def tearDown(self):
        """Close the hub so peer threads and sockets do not leak across tests."""
        self.hub.close()

    def test_client_fails_fast_when_no_viewer_connected(self):
        """A client RPC with no viewer returns ``rpc_error`` immediately.

        Headless scripts must not hang waiting for a laptop viewer that was
        never started or whose SSH tunnel is down.
        """
        client = _FakeClient(self.address)
        try:
            started = time.monotonic()
            header, buffers = client.rpc(1, {"op": "show"})
            elapsed = time.monotonic() - started
        finally:
            client.close()
        self.assertEqual(header["type"], "rpc_error")
        self.assertEqual(header["req_id"], 1)
        self.assertIn("no remote plotting viewer connected", header["error"])
        self.assertEqual(buffers, [])
        self.assertLess(elapsed, 1.0)

    def test_rpc_and_numpy_buffers_round_trip_through_hub(self):
        """An RPC plus raw NumPy buffers travels client → viewer → client intact.

        Image arrays must stay as the same bytes the protocol framed; the hub
        is a relay and must not decode or re-encode those buffers.
        """
        viewer = _FakeViewer(self.address, _echo_handler)
        client = _FakeClient(self.address)
        try:
            array = np.arange(12, dtype=np.float32).reshape(3, 4)[::2]
            encoded, buffers = encode_value(array)
            header, reply_buffers = client.rpc(7, encoded, buffers)
            decoded = decode_value(header["payload"], reply_buffers)
        finally:
            client.close()
            viewer.close()
        self.assertEqual(header["type"], "rpc_result")
        self.assertEqual(header["req_id"], 7)
        np.testing.assert_array_equal(decoded, array)
        self.assertEqual(decoded.dtype, array.dtype)
        self.assertEqual(decoded.shape, array.shape)
        self.assertEqual(len(reply_buffers), 1)
        self.assertEqual(reply_buffers[0], buffers[0])

    def test_concurrent_clients_get_correlated_replies(self):
        """Two clients that reuse ``req_id`` still receive their own replies.

        Independent scripts can pick the same local ids. The hub must assign
        routing ids so a delayed reply cannot be delivered to the wrong client,
        even when the viewer answers out of order.
        """
        def delayed_echo(header, buffers):
            payload = header.get("payload") or {}
            delay = float(payload.get("delay", 0.0))
            if delay:
                time.sleep(delay)
            return _echo_handler(header, buffers)

        viewer = _FakeViewer(self.address, delayed_echo)
        results = {}
        errors = []

        def run_client(name, delay):
            client = _FakeClient(self.address)
            try:
                header, _buffers = client.rpc(1, {"name": name, "delay": delay})
                results[name] = header
            except Exception as exc:  # pragma: no cover - surfaced below
                errors.append(exc)
            finally:
                client.close()

        threads = [
            threading.Thread(target=run_client, args=("slow", 0.25)),
            threading.Thread(target=run_client, args=("fast", 0.0)),
        ]
        try:
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=_TIMEOUT)
        finally:
            viewer.close()
        self.assertEqual(errors, [])
        self.assertEqual(results["slow"]["type"], "rpc_result")
        self.assertEqual(results["fast"]["type"], "rpc_result")
        self.assertEqual(results["slow"]["req_id"], 1)
        self.assertEqual(results["fast"]["req_id"], 1)
        self.assertEqual(results["slow"]["payload"]["name"], "slow")
        self.assertEqual(results["fast"]["payload"]["name"], "fast")

    def test_viewer_disconnect_unblocks_waiting_client(self):
        """If the viewer drops mid-RPC, the waiting client gets ``rpc_error``.

        A closed laptop window or broken SSH forward must wake the script
        instead of leaving it blocked on a reply that will never come.
        """
        received = threading.Event()

        def drop_after_request(header, buffers):
            received.set()
            return None

        viewer = _FakeViewer(self.address, drop_after_request)
        client = _FakeClient(self.address)
        try:
            started = time.monotonic()
            header, _buffers = client.rpc(3, {"op": "draw"})
            elapsed = time.monotonic() - started
            self.assertTrue(received.wait(timeout=_TIMEOUT))
        finally:
            client.close()
            viewer.close()
        self.assertEqual(header["type"], "rpc_error")
        self.assertEqual(header["req_id"], 3)
        self.assertIn("viewer", header["error"])
        self.assertLess(elapsed, _TIMEOUT)

    def test_new_viewer_reconnect_after_disconnect(self):
        """A replacement viewer can serve RPCs after the previous one disconnects.

        SSH sessions drop and laptops reconnect. After the old viewer is gone,
        a new viewer handshake must restore routing without restarting the hub.
        """
        first = _FakeViewer(self.address, _echo_handler)
        first.close()

        client = _FakeClient(self.address)
        try:
            deadline = time.monotonic() + _TIMEOUT
            saw_error = False
            while time.monotonic() < deadline:
                header, _buffers = client.rpc(1, {"op": "ping"})
                if header["type"] == "rpc_error":
                    saw_error = True
                    break
                time.sleep(0.05)
            self.assertTrue(saw_error, "hub kept routing after the viewer disconnected")

            second = _FakeViewer(self.address, _echo_handler)
            try:
                header, _buffers = client.rpc(2, {"op": "pong"})
            finally:
                second.close()
        finally:
            client.close()
        self.assertEqual(header["type"], "rpc_result")
        self.assertEqual(header["req_id"], 2)
        self.assertEqual(header["payload"], {"op": "pong"})


if __name__ == "__main__":
    unittest.main()
