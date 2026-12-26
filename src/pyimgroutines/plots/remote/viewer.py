"""Laptop-side Qt viewer that executes remote plotting RPCs on live objects.

``viewer.py`` runs on the local laptop. It connects to a server-side
:class:`~pyimgroutines.plots.remote.hub.RemotePlotHub`, usually through
``ssh -L <port>:127.0.0.1:<port>``, handshakes as role ``"viewer"``, and
owns the real ``PgFigure`` windows. Future ``proxy.py`` on the headless
host sends ``{"type": "rpc", "op": ...}`` frames; the hub forwards those
frames here and returns this process's ``rpc_result`` / ``rpc_error``
replies to the waiting script.

Socket I/O runs on a background thread. Every RPC that touches Qt is
marshaled onto the GUI main thread, because ``PgFigure`` and pyqtgraph
widgets are not thread-safe. Live objects stay in an integer registry;
the proxy only ever sees :class:`~pyimgroutines.plots.remote.protocol.RemoteRef`
handles.

Standalone ``pyqtgraph`` / Qt objects created outside a figure, such as
``pg.mkPen(...)`` and ``pg.InfiniteLine(...)``, are not yet supported and
are intentionally deferred for later.
"""

from __future__ import annotations

import socket
import threading
from typing import Any, Callable, Optional

import pyqtgraph as pg
import shiboken6
from PySide6.QtCore import QObject, QThread, Qt, Signal, Slot
from PySide6.QtWidgets import QApplication

from pyimgroutines.plots.core import PgFigure
from pyimgroutines.plots.remote import protocol
from pyimgroutines.plots.remote.protocol import RemoteRef

_DEFAULT_HOST = "127.0.0.1"
_DEFAULT_PORT = 9876
_JOIN_TIMEOUT = 2.0


def _close_socket(sock: Optional[socket.socket]) -> None:
    """Shut down and close ``sock``, ignoring errors from an already-dead peer.

    :meth:`RemotePlotViewer.close` and the I/O loop both drop the hub
    socket. Swallowing errors keeps shutdown from raising into tests or a
    CLI ``finally`` block after the SSH tunnel has already gone away.
    """
    if sock is None:
        return
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    try:
        sock.close()
    except OSError:
        pass


def _rpc_error(req_id: Any, exc: BaseException) -> dict:
    """Build the ``rpc_error`` reply for an exception raised while serving one RPC.

    Future ``proxy.py`` will re-raise this on the headless host. ``req_id``
    is echoed so the hub can match the failure to the waiting client.
    """
    header = {
        "type": "rpc_error",
        "error_type": type(exc).__name__,
        "error": str(exc),
    }
    if req_id is not None:
        header["req_id"] = req_id
    return header


class _GuiJob:
    """One callable waiting to run on the Qt GUI thread.

    The I/O thread fills ``fn``, emits the dispatcher signal, and blocks on
    ``done``. The GUI slot stores ``result`` or ``error`` and wakes the
    waiter so the socket thread never touches Qt widgets itself.
    """

    def __init__(self, fn: Callable[[], Any]) -> None:
        """Store ``fn`` and start with no result yet."""
        self.fn = fn
        self.done = threading.Event()
        self.result: Any = None
        self.error: Optional[BaseException] = None


class _GuiDispatcher(QObject):
    """Qt-thread worker that runs RPC callables posted from the socket thread.

    A queued signal is required: Qt widgets may only be created and mutated
    on the thread that owns ``QApplication``. The hub I/O thread therefore
    never calls ``PgFigure`` methods directly.
    """

    requested = Signal(object)

    def __init__(self) -> None:
        """Bind the queued slot so posts from the I/O thread run on the GUI thread."""
        super().__init__()
        self.requested.connect(self._execute, Qt.ConnectionType.QueuedConnection)

    @Slot(object)
    def _execute(self, job: _GuiJob) -> None:
        """Run ``job.fn`` on the GUI thread and wake the waiting I/O thread."""
        try:
            job.result = job.fn()
        except BaseException as exc:
            job.error = exc
        finally:
            job.done.set()


class RemotePlotViewer:
    """Laptop process that owns live ``PgFigure`` objects and serves hub RPCs.

    Connect to a running :class:`~pyimgroutines.plots.remote.hub.RemotePlotHub`
    at ``(host, port)``. :meth:`start` performs the viewer hello handshake
    and begins reading RPC frames on a background thread. Each operation
    runs on the Qt main thread against objects in the live registry.
    Future ``proxy.py`` will send those operations; this class never
    imports the proxy.
    """

    def __init__(self, host: str = _DEFAULT_HOST, port: int = _DEFAULT_PORT) -> None:
        """Store the hub address; call :meth:`start` before serving RPCs."""
        self._host = host
        self._port = port
        self._sock: Optional[socket.socket] = None
        self._io_thread: Optional[threading.Thread] = None
        self._closed = threading.Event()
        self._write_lock = threading.Lock()
        self._dispatcher: Optional[_GuiDispatcher] = None
        self._app: Optional[QApplication] = None
        self._serving_forever = False
        self._objects: dict[int, Any] = {}
        self._ids: dict[int, int] = {}
        self._next_id = 1
        # Shown figures stay referenced after ``release`` so a finished script
        # does not destroy windows the user is still inspecting.
        self._pinned_figures: dict[int, PgFigure] = {}

    def start(self) -> None:
        """Create the Qt app if needed, connect to the hub, and serve RPCs.

        Must be called on the Qt GUI thread so ``QApplication`` and the
        dispatcher live there. Safe to call more than once. Tests and CLI
        wrappers use this so the caller can keep running the Qt event loop.
        """
        if self._sock is not None:
            return
        self._app = pg.mkQApp()
        self._dispatcher = _GuiDispatcher()
        sock = socket.create_connection((self._host, self._port))
        try:
            protocol.send_message(sock, {"type": "hello", "role": "viewer"})
            header, _buffers = protocol.recv_message(sock)
            if header.get("type") != "hello_ok":
                raise ConnectionError(
                    f"remote plotting viewer handshake failed: {header!r}"
                )
        except Exception:
            _close_socket(sock)
            raise
        self._closed.clear()
        self._sock = sock
        self._io_thread = threading.Thread(
            target=self._serve_loop, name="remote-plot-viewer", daemon=True
        )
        self._io_thread.start()

    def serve_forever(self) -> None:
        """Start the viewer if needed and run the Qt event loop until :meth:`close`.

        A laptop CLI can use this as its main loop while the SSH-forwarded
        hub delivers RPCs from headless scripts.
        """
        self.start()
        app = self._app if self._app is not None else QApplication.instance()
        if app is None:
            raise RuntimeError("remote plotting viewer has no QApplication")
        self._serving_forever = True
        try:
            app.exec()
        finally:
            self._serving_forever = False

    def close(self) -> None:
        """Stop serving, drop the hub socket, and dispose remaining figures.

        Closing the socket unblocks ``recv`` on the I/O thread. Remaining
        ``PgFigure`` windows are disposed on the Qt thread so offscreen
        tests and CLI exits do not leak widgets or hanging threads.
        """
        self._closed.set()
        sock = self._sock
        self._sock = None
        _close_socket(sock)
        thread = self._io_thread
        if thread is not None and thread is not threading.current_thread():
            self._join_io_thread(thread)
        self._io_thread = None
        self._run_on_gui(self._dispose_all_figures)
        dispatcher = self._dispatcher
        self._dispatcher = None
        if dispatcher is not None:
            dispatcher.deleteLater()
        app = QApplication.instance()
        if app is not None:
            app.processEvents()
            if self._serving_forever and QThread.currentThread() == app.thread():
                # serve_forever() blocks in exec(); quit so a CLI close can return.
                app.quit()

    def __enter__(self) -> RemotePlotViewer:
        """Start the viewer so ``with RemotePlotViewer(...) as viewer`` can serve RPCs."""
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        """Close the viewer when the ``with`` block ends, including on error."""
        self.close()

    def _join_io_thread(self, thread: threading.Thread) -> None:
        """Join the I/O thread, pumping Qt events if close() runs on the GUI thread.

        An in-flight RPC may be waiting for a queued GUI job. Joining
        without ``processEvents`` would deadlock the main thread against
        that job.
        """
        app = QApplication.instance()
        on_gui = app is not None and QThread.currentThread() == app.thread()
        if not on_gui:
            thread.join(timeout=_JOIN_TIMEOUT)
            return
        remaining = _JOIN_TIMEOUT
        slice_s = 0.01
        while thread.is_alive() and remaining > 0:
            app.processEvents()
            thread.join(timeout=slice_s)
            remaining -= slice_s

    def _serve_loop(self) -> None:
        """Read hub RPC frames until disconnect or :meth:`close`.

        Decoding, Qt work, and reply encoding happen one request at a time.
        Exceptions become ``rpc_error`` replies so a bad attribute cannot
        kill the viewer loop.
        """
        sock = self._sock
        if sock is None:
            return
        try:
            while not self._closed.is_set():
                header, buffers = protocol.recv_message(sock)
                reply, reply_buffers = self._handle_message(header, buffers)
                with self._write_lock:
                    if self._sock is sock:
                        protocol.send_message(sock, reply, reply_buffers)
        except (EOFError, protocol.ProtocolError, OSError):
            pass
        finally:
            self._closed.set()

    def _handle_message(self, header: dict, buffers: list[bytes]) -> tuple[dict, list[bytes]]:
        """Execute one hub frame and return the reply header plus buffers.

        Non-RPC frames are rejected. RPC failures are caught here so the
        serve loop stays alive for later proxy calls.
        """
        req_id = header.get("req_id")
        try:
            if header.get("type") != "rpc":
                raise ValueError("remote plotting viewer expects type 'rpc'")
            result = self._run_on_gui(lambda: self._execute_rpc(header, buffers))
            prepared = self._run_on_gui(lambda: self._prepare_result(result))
            encoded, reply_buffers = protocol.encode_value(prepared)
            reply = {"type": "rpc_result", "value": encoded}
            if req_id is not None:
                reply["req_id"] = req_id
            return reply, reply_buffers
        except BaseException as exc:
            return _rpc_error(req_id, exc), []

    def _run_on_gui(self, fn: Callable[[], Any]) -> Any:
        """Run ``fn`` on the Qt GUI thread and return its result.

        If the caller is already on that thread, ``fn`` runs inline.
        Otherwise the I/O thread posts a queued job and waits, which is
        what keeps widget access on the main thread.
        """
        dispatcher = self._dispatcher
        if dispatcher is None:
            return fn()
        if QThread.currentThread() == dispatcher.thread():
            return fn()
        job = _GuiJob(fn)
        dispatcher.requested.emit(job)
        job.done.wait()
        if job.error is not None:
            raise job.error
        return job.result

    def _execute_rpc(self, header: dict, buffers: list[bytes]) -> Any:
        """Dispatch one decoded RPC operation against the live object registry.

        ``RemoteRef`` values nested in ``args``, ``kwargs``, ``key``, or
        ``value`` are resolved to live objects before the Qt call runs.
        """
        op = header.get("op")
        args = self._resolve(self._decode_field(header, buffers, "args", ()))
        kwargs = self._resolve(self._decode_field(header, buffers, "kwargs", {}))
        if not isinstance(args, tuple):
            args = tuple(args)
        if not isinstance(kwargs, dict):
            raise TypeError("remote plotting RPC kwargs must be a dict")
        if op == "create_figure":
            figure = PgFigure(*args, **kwargs)
            return self._register(figure)
        if op == "release":
            self._release(self._require_obj_id(header))
            return None
        obj = self._lookup(self._require_obj_id(header))
        if op == "getattr":
            return getattr(obj, self._require_attr(header))
        if op == "setattr":
            setattr(
                obj,
                self._require_attr(header),
                self._resolve(self._decode_field(header, buffers, "value", None)),
            )
            return None
        if op == "getitem":
            key = self._resolve(self._decode_field(header, buffers, "key", None))
            return obj[key]
        if op == "setitem":
            key = self._resolve(self._decode_field(header, buffers, "key", None))
            obj[key] = self._resolve(self._decode_field(header, buffers, "value", None))
            return None
        if op == "call":
            attr = header.get("attr")
            target = obj if attr is None else getattr(obj, attr)
            return target(*args, **kwargs)
        raise ValueError(f"unknown remote plotting RPC op {op!r}")

    def _decode_field(
        self, header: dict, buffers: list[bytes], name: str, default: Any
    ) -> Any:
        """Decode an optional protocol value from the RPC header.

        Missing fields use ``default`` so create/call requests can omit
        empty ``args`` or ``kwargs``.
        """
        if name not in header:
            return default
        return protocol.decode_value(header[name], buffers)

    def _require_obj_id(self, header: dict) -> int:
        """Return the target ``obj_id`` or raise if the RPC omitted it."""
        obj_id = header.get("obj_id")
        if obj_id is None:
            raise ValueError("remote plotting RPC requires obj_id")
        return int(obj_id)

    def _require_attr(self, header: dict) -> str:
        """Return the attribute name for getattr/setattr RPCs."""
        attr = header.get("attr")
        if not isinstance(attr, str) or not attr:
            raise ValueError("remote plotting RPC requires attr")
        return attr

    def _lookup(self, obj_id: int) -> Any:
        """Return the live object for ``obj_id`` or raise ``KeyError``."""
        try:
            return self._objects[obj_id]
        except KeyError as exc:
            raise KeyError(f"unknown remote plotting object id {obj_id}") from exc

    def _register(self, obj: Any) -> RemoteRef:
        """Store ``obj`` in the live registry and return its ``RemoteRef``.

        The same Python object keeps one id so repeated ``getattr`` calls
        such as ``fig.plt`` hand the proxy a stable handle.
        """
        existing = self._ids.get(id(obj))
        if existing is not None and self._objects.get(existing) is obj:
            return RemoteRef(existing)
        obj_id = self._next_id
        self._next_id += 1
        self._objects[obj_id] = obj
        self._ids[id(obj)] = obj_id
        return RemoteRef(obj_id)

    def _release(self, obj_id: int) -> None:
        """Drop ``obj_id`` from the registry used by later proxy RPCs.

        A still-visible top-level ``PgFigure`` stays pinned so the user can
        keep interacting with the window after the headless script exits.
        """
        obj = self._objects.pop(obj_id, None)
        if obj is None:
            return
        if self._ids.get(id(obj)) == obj_id:
            self._ids.pop(id(obj), None)
        if self._is_shown_figure(obj):
            self._pin_figure(obj)

    def _is_shown_figure(self, obj: Any) -> bool:
        """Return True if ``obj`` is a live, currently visible ``PgFigure``."""
        return (
            isinstance(obj, PgFigure)
            and shiboken6.isValid(obj)
            and bool(obj.isVisible())
        )

    def _pin_figure(self, figure: PgFigure) -> None:
        """Keep a shown figure alive after its registry id is released.

        The pin is dropped when Qt destroys the window, so a user close
        still frees the figure.
        """
        key = id(figure)
        if key in self._pinned_figures:
            return
        self._pinned_figures[key] = figure
        figure.destroyed.connect(lambda *_args, pin=key: self._pinned_figures.pop(pin, None))

    def _resolve(self, value: Any) -> Any:
        """Replace nested ``RemoteRef`` handles with the live objects they name.

        Incoming RPC arguments travel as handles because the proxy never
        owns Qt widgets. Resolution happens on the GUI thread immediately
        before getattr/call/setitem.
        """
        if isinstance(value, RemoteRef):
            return self._lookup(value.obj_id)
        if isinstance(value, tuple):
            return tuple(self._resolve(item) for item in value)
        if isinstance(value, list):
            return [self._resolve(item) for item in value]
        if isinstance(value, dict):
            return {self._resolve(key): self._resolve(item) for key, item in value.items()}
        return value

    def _prepare_result(self, value: Any) -> Any:
        """Convert a Qt return value into something ``protocol.encode_value`` can send.

        Primitives, containers of serializables, arrays, and ``RemoteRef``
        pass through. Live Qt objects are registered and replaced with
        handles. Nested containers wrap only the live elements.
        """
        if self._is_serializable(value):
            return value
        if isinstance(value, tuple):
            return tuple(self._prepare_result(item) for item in value)
        if isinstance(value, list):
            return [self._prepare_result(item) for item in value]
        if isinstance(value, dict):
            return {
                self._prepare_result(key): self._prepare_result(item)
                for key, item in value.items()
            }
        return self._register(value)

    def _is_serializable(self, value: Any) -> bool:
        """Return True if ``protocol.encode_value`` can send ``value`` as-is."""
        try:
            protocol.encode_value(value)
        except TypeError:
            return False
        return True

    def _dispose_all_figures(self) -> None:
        """Dispose every registered or pinned ``PgFigure`` and clear the registry.

        Called from :meth:`close` on the Qt thread so tests do not leave
        offscreen windows behind.
        """
        figures: list[PgFigure] = []
        seen: set[int] = set()
        for obj in list(self._objects.values()) + list(self._pinned_figures.values()):
            if isinstance(obj, PgFigure) and id(obj) not in seen:
                seen.add(id(obj))
                figures.append(obj)
        self._objects.clear()
        self._ids.clear()
        self._pinned_figures.clear()
        for figure in figures:
            if shiboken6.isValid(figure):
                figure.dispose()
