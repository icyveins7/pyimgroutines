"""Offscreen Qt tests for the laptop-side remote plotting viewer.

These tests bind a real :class:`RemotePlotHub` on ``127.0.0.1:0``, start a
real :class:`RemotePlotViewer`, and drive it with a minimal client socket
that stands in for future ``proxy.py``. They check the behaviours a
headless script will depend on: creating live ``PgFigure`` windows,
plotting NumPy image data, reading Qt-computed values, indexing subplots,
passing ``RemoteRef`` handles back into later calls, surviving a bad RPC,
and shutting down without leaked threads.

RPC requests run on a worker thread while the test thread pumps Qt events,
because the viewer executes every operation on the GUI main thread.
"""

from __future__ import annotations

import socket
import threading
import time
import unittest
from typing import Any

import numpy as np
from PySide6.QtWidgets import QApplication

from pyimgroutines.plots.remote.hub import RemotePlotHub
from pyimgroutines.plots.remote.protocol import (
    RemoteRef,
    decode_value,
    encode_value,
    recv_message,
    send_message,
)
from pyimgroutines.plots.remote.viewer import RemotePlotViewer

_TIMEOUT = 5.0


def _ensure_app() -> QApplication:
    """Return the process ``QApplication``, creating one for offscreen tests."""
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _connect(address: tuple[str, int]) -> socket.socket:
    """Open a loopback TCP socket to the hub and apply a test timeout."""
    sock = socket.create_connection(address, timeout=_TIMEOUT)
    sock.settimeout(_TIMEOUT)
    return sock


def _close_sock(sock: socket.socket) -> None:
    """Unblock a peer recv with ``shutdown``, then close the socket."""
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    try:
        sock.close()
    except OSError:
        pass


def _handshake_client(sock: socket.socket) -> None:
    """Send the client hello that future ``proxy.py`` will send first."""
    send_message(sock, {"type": "hello", "role": "client"})
    header, _buffers = recv_message(sock)
    if header.get("type") != "hello_ok":
        raise AssertionError(f"client handshake failed: {header}")


def _encode_rpc_fields(**fields: Any) -> tuple[dict, list[bytes]]:
    """Encode RPC argument fields into one header tree plus shared buffers.

    ``args``, ``kwargs``, ``key``, and ``value`` use the protocol serializer
    so NumPy arrays and nested ``RemoteRef`` handles travel the same way
    ``proxy.py`` will send them.
    """
    buffers: list[bytes] = []
    encoded: dict[str, Any] = {}
    for name, value in fields.items():
        tree, field_buffers = encode_value(value)
        # Buffer indices are local to each encode_value() call; shift them
        # so every field shares the frame-level buffer list.
        encoded[name] = _shift_buffer_indices(tree, len(buffers))
        buffers.extend(field_buffers)
    return encoded, buffers


def _shift_buffer_indices(value: Any, offset: int) -> Any:
    """Add ``offset`` to protocol buffer indices inside an encoded tree."""
    if isinstance(value, list):
        return [_shift_buffer_indices(item, offset) for item in value]
    if not isinstance(value, dict) or "$" not in value:
        return value
    shifted = dict(value)
    tag = shifted["$"]
    if tag in ("bytes", "ndarray", "npscalar"):
        shifted["i"] = int(shifted["i"]) + offset
        return shifted
    if tag == "tuple":
        shifted["v"] = [_shift_buffer_indices(item, offset) for item in shifted["v"]]
        return shifted
    if tag == "slice":
        shifted["start"] = _shift_buffer_indices(shifted["start"], offset)
        shifted["stop"] = _shift_buffer_indices(shifted["stop"], offset)
        shifted["step"] = _shift_buffer_indices(shifted["step"], offset)
        return shifted
    if tag == "dict":
        shifted["items"] = [
            [_shift_buffer_indices(key, offset), _shift_buffer_indices(item, offset)]
            for key, item in shifted["items"]
        ]
        return shifted
    return shifted


class _RpcClient:
    """Minimal proxy stand-in: handshake as ``client`` and perform blocking RPCs."""

    def __init__(self, address: tuple[str, int]) -> None:
        """Connect as role ``client`` and complete the hub hello handshake."""
        self.sock = _connect(address)
        _handshake_client(self.sock)
        self._next_id = 1

    def rpc(self, op: str, **fields: Any) -> Any:
        """Send one RPC ``op`` and return the decoded result, or raise on error.

        The hub restores this client's ``req_id``. An ``rpc_error`` reply is
        turned into ``RuntimeError`` so tests can assert on the viewer
        exception type and message.
        """
        req_id = self._next_id
        self._next_id += 1
        encoded, buffers = _encode_rpc_fields(**fields)
        header = {"type": "rpc", "req_id": req_id, "op": op}
        header.update(encoded)
        send_message(self.sock, header, buffers)
        reply, reply_buffers = recv_message(self.sock)
        if reply.get("type") == "rpc_error":
            raise RuntimeError(
                f"{reply.get('error_type', 'Error')}: {reply.get('error', '')}"
            )
        if reply.get("type") != "rpc_result":
            raise AssertionError(f"unexpected viewer reply: {reply}")
        if "value" not in reply:
            return None
        return decode_value(reply["value"], reply_buffers)

    def rpc_raw(self, op: str, **fields: Any) -> tuple[dict, list[bytes]]:
        """Send one RPC and return the raw reply frame without raising.

        Error-path tests use this to inspect ``rpc_error`` without converting
        it into an exception.
        """
        req_id = self._next_id
        self._next_id += 1
        encoded, buffers = _encode_rpc_fields(**fields)
        header = {"type": "rpc", "req_id": req_id, "op": op}
        header.update(encoded)
        send_message(self.sock, header, buffers)
        return recv_message(self.sock)

    def close(self) -> None:
        """Close the client socket."""
        _close_sock(self.sock)


class RemoteViewerTests(unittest.TestCase):
    """Verify live Qt RPC execution, handle passing, errors, and shutdown."""

    def setUp(self) -> None:
        """Start a hub and viewer, then connect a client stand-in."""
        self.app = _ensure_app()
        self.hub = RemotePlotHub(port=0)
        self.hub.start()
        self.viewer = RemotePlotViewer(*self.hub.address)
        self.viewer.start()
        self.client = _RpcClient(self.hub.address)

    def tearDown(self) -> None:
        """Close the client, viewer, and hub so threads do not leak."""
        try:
            self.client.close()
        except OSError:
            pass
        self.viewer.close()
        self.hub.close()
        self.app.processEvents()

    def _call(self, op: str, **fields: Any) -> Any:
        """Run one blocking RPC on a worker thread while pumping Qt events.

        The viewer marshals work onto the GUI thread. If the test thread
        blocked in ``recv`` without ``processEvents``, the RPC would hang.
        """
        box: dict[str, Any] = {}

        def worker() -> None:
            try:
                box["result"] = self.client.rpc(op, **fields)
            except BaseException as exc:
                box["error"] = exc

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        deadline = time.monotonic() + _TIMEOUT
        while thread.is_alive() and time.monotonic() < deadline:
            self.app.processEvents()
            thread.join(timeout=0.01)
        if thread.is_alive():
            raise TimeoutError(f"remote plotting RPC {op!r} timed out")
        if "error" in box:
            raise box["error"]
        return box.get("result")

    def _call_raw(self, op: str, **fields: Any) -> tuple[dict, list[bytes]]:
        """Run one RPC and return the raw reply while pumping Qt events."""
        box: dict[str, Any] = {}

        def worker() -> None:
            try:
                box["result"] = self.client.rpc_raw(op, **fields)
            except BaseException as exc:
                box["error"] = exc

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        deadline = time.monotonic() + _TIMEOUT
        while thread.is_alive() and time.monotonic() < deadline:
            self.app.processEvents()
            thread.join(timeout=0.01)
        if thread.is_alive():
            raise TimeoutError(f"remote plotting RPC {op!r} timed out")
        if "error" in box:
            raise box["error"]
        return box["result"]

    def test_create_figure_and_plot_image_returns_remote_ref(self) -> None:
        """A real ``PgFigure`` can be created and ``plt.image(arr)`` can run remotely.

        The proxy never receives the Qt window; it gets a ``RemoteRef``.
        Plotting a 2D array is the core laptop-side operation later scripts
        will issue, and the resulting image item must also come back as a
        handle rather than a serialized widget.
        """
        fig = self._call("create_figure", kwargs={"title": "remote-image"})
        self.assertIsInstance(fig, RemoteRef)
        plt = self._call("getattr", obj_id=fig.obj_id, attr="plt")
        self.assertIsInstance(plt, RemoteRef)
        array = np.arange(12, dtype=np.float32).reshape(3, 4)
        plotted = self._call("call", obj_id=plt.obj_id, attr="image", args=(array,))
        self.assertIsNone(plotted)
        image = self._call("getattr", obj_id=plt.obj_id, attr="im")
        self.assertIsInstance(image, RemoteRef)

    def test_qt_computed_values_return_as_plain_python(self) -> None:
        """Colorbar levels and view ranges come back as serializable values.

        Headless scripts need numeric results, not Qt objects, after a plot
        has been drawn. ``cbar.levels()`` is computed by the live viewer.
        """
        fig = self._call("create_figure")
        plt = self._call("getattr", obj_id=fig.obj_id, attr="plt")
        array = np.arange(12, dtype=np.float32).reshape(3, 4)
        self._call("call", obj_id=plt.obj_id, attr="image", args=(array,))
        cbar = self._call("getattr", obj_id=plt.obj_id, attr="cbar")
        self.assertIsInstance(cbar, RemoteRef)
        levels = self._call("call", obj_id=cbar.obj_id, attr="levels")
        self.assertIsInstance(levels, tuple)
        self.assertEqual(len(levels), 2)
        self.assertEqual(float(levels[0]), 0.0)
        self.assertEqual(float(levels[1]), 11.0)
        view_range = self._call("call", obj_id=plt.obj_id, attr="viewRange")
        self.assertIsInstance(view_range, list)
        self.assertEqual(len(view_range), 2)

    def test_getitem_subplot_and_pass_remote_ref_into_call(self) -> None:
        """``fig[0, 0]`` returns a plot handle that can be passed into another call.

        Multi-subplot scripts index figures and then link or compare those
        plots. The viewer must resolve ``RemoteRef`` arguments back to the
        live ``PgPlotItem`` before invoking the method.
        """
        fig = self._call("create_figure")
        self._call("call", obj_id=fig.obj_id, attr="setPlotGrid", args=(1, 2))
        left = self._call("getitem", obj_id=fig.obj_id, key=(0, 0))
        right = self._call("getitem", obj_id=fig.obj_id, key=(0, 1))
        self.assertIsInstance(left, RemoteRef)
        self.assertIsInstance(right, RemoteRef)
        self.assertNotEqual(left.obj_id, right.obj_id)
        linked = self._call("call", obj_id=left.obj_id, attr="setXLink", args=(right,))
        self.assertIsNone(linked)
        array = np.arange(6, dtype=np.float32).reshape(2, 3)
        self._call("call", obj_id=right.obj_id, attr="image", args=(array,))
        image = self._call("getattr", obj_id=right.obj_id, attr="im")
        self.assertIsInstance(image, RemoteRef)

    def test_setattr_and_getattr_round_trip(self) -> None:
        """Attribute writes and reads on a live figure survive the RPC path.

        ``proxy.py`` will implement Python attribute syntax with these two
        operations, so a value stored on the viewer object must be readable
        on a later call.
        """
        fig = self._call("create_figure")
        self._call(
            "setattr",
            obj_id=fig.obj_id,
            attr="_remote_viewer_label",
            value="from-rpc",
        )
        label = self._call("getattr", obj_id=fig.obj_id, attr="_remote_viewer_label")
        self.assertEqual(label, "from-rpc")

    def test_rpc_error_keeps_viewer_alive(self) -> None:
        """A bad attribute or invalid argument returns ``rpc_error`` without dying.

        Interactive sessions will send mistaken calls. The viewer must
        report the failure to that request and still serve the next RPC.
        """
        fig = self._call("create_figure")
        header, _buffers = self._call_raw(
            "getattr", obj_id=fig.obj_id, attr="definitely_missing_attr"
        )
        self.assertEqual(header["type"], "rpc_error")
        self.assertEqual(header["error_type"], "AttributeError")
        self.assertIn("definitely_missing_attr", header["error"])

        plt = self._call("getattr", obj_id=fig.obj_id, attr="plt")
        header, _buffers = self._call_raw(
            "call", obj_id=plt.obj_id, attr="image", args=("not-an-array",)
        )
        self.assertEqual(header["type"], "rpc_error")
        self.assertTrue(header.get("error"))

        title = self._call("call", obj_id=fig.obj_id, attr="windowTitle")
        self.assertIsInstance(title, str)

    def test_clean_shutdown_does_not_leak_threads(self) -> None:
        """Closing the viewer stops its I/O thread and leaves no hung workers.

        Offscreen unittest runs and laptop CLI exits both need ``close()``
        to unblock the hub socket and join the background thread.
        """
        fig = self._call("create_figure")
        self._call("call", obj_id=fig.obj_id, attr="show")
        self._call("release", obj_id=fig.obj_id)
        io_thread = self.viewer._io_thread
        self.assertIsNotNone(io_thread)
        self.assertTrue(io_thread.is_alive())
        self.client.close()
        self.viewer.close()
        self.hub.close()
        self.assertFalse(io_thread.is_alive())
        leaked = [
            thread
            for thread in threading.enumerate()
            if thread.name == "remote-plot-viewer" and thread.is_alive()
        ]
        self.assertEqual(leaked, [])


if __name__ == "__main__":
    unittest.main()
