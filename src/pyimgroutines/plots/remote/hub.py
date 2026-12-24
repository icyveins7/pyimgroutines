"""TCP relay hub for live-RPC remote plotting.

``hub.py`` runs on the headless server and listens on ``127.0.0.1:<port>``.
Future ``proxy.py`` clients in server-side scripts connect locally as role
``"client"``. Future ``viewer.py`` on the laptop connects outbound through
``ssh -L <port>:127.0.0.1:<port> server`` as role ``"viewer"``.

The hub does not decode RPC payloads. It handshakes each peer with
:func:`protocol.send_message` / :func:`protocol.recv_message`, forwards
``(header, buffers)`` between clients and the single active viewer, rewrites
``req_id`` so independent clients cannot collide, and fails waiting clients
immediately if no viewer is connected or the viewer disconnects.

Standalone ``pyqtgraph`` / Qt objects created outside a figure, such as
``pg.mkPen(...)`` and ``pg.InfiniteLine(...)``, are not yet supported and
are intentionally deferred for later.
"""

from __future__ import annotations

import socket
import threading
from typing import Any, Optional

from pyimgroutines.plots.remote import protocol

_VALID_ROLES = ("viewer", "client")


def _close_socket(sock: Optional[socket.socket]) -> None:
    """Shut down and close ``sock``, ignoring errors from an already-dead peer.

    Viewer replacement, disconnect cleanup, and :meth:`RemotePlotHub.close`
    all close sockets from more than one thread. Swallowing errors keeps
    those paths from raising into the accept loop or a waiting proxy.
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


def _rpc_error(req_id: Any, message: str) -> dict:
    """Build the fail-fast reply a waiting proxy receives when routing fails.

    Future ``proxy.py`` will treat ``{"type": "rpc_error", ...}`` as a raised
    error. ``req_id`` is the client's original id so the proxy can match the
    failure to the call it is blocked on.
    """
    header = {"type": "rpc_error", "error": message}
    if req_id is not None:
        header["req_id"] = req_id
    return header


class _PendingRpc:
    """One in-flight client RPC waiting for the viewer to reply.

    The client handler stores the proxy's original ``req_id``, blocks on
    ``event``, then writes ``header`` / ``buffers`` back to that client.
    The viewer loop fills those fields when the matching hub-scoped reply
    arrives; :meth:`RemotePlotHub._fail_pending` fills them with an
    ``rpc_error`` if the viewer disappears first.
    """

    def __init__(self, req_id: Any) -> None:
        """Record the client's ``req_id`` and start with no reply yet."""
        self.req_id = req_id
        self.event = threading.Event()
        self.header: Optional[dict] = None
        self.buffers: list[bytes] = []


class RemotePlotHub:
    """Local TCP relay between headless plotting scripts and one laptop viewer.

    Bind on the headless host (default ``127.0.0.1:9876``). ``proxy.py`` will
    connect as ``"client"`` and send RPC frames with a ``req_id``. ``viewer.py``
    will connect as ``"viewer"``, execute those calls on real ``PgFigure``
    objects, and send replies that echo the hub-scoped ``req_id``. Use
    ``port=0`` in tests so the OS assigns a free loopback port.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 9876) -> None:
        """Store bind address; call :meth:`start` before accepting peers."""
        self._host = host
        self._port = port
        self._listen: Optional[socket.socket] = None
        self._accept_thread: Optional[threading.Thread] = None
        self._closed = threading.Event()
        self._lock = threading.Lock()
        self._viewer_write_lock = threading.Lock()
        self._viewer: Optional[socket.socket] = None
        self._peers: set[socket.socket] = set()
        self._pending: dict[int, _PendingRpc] = {}
        self._next_id = 0

    @property
    def address(self) -> tuple[str, int]:
        """Return the bound ``(host, port)`` after :meth:`start`.

        Tests bind with ``port=0`` and read this to learn the assigned port.
        ``proxy.py`` and ``viewer.py`` will connect to this address, usually
        through an SSH local forward on the laptop side.
        """
        if self._listen is None:
            raise RuntimeError("remote plotting hub is not started")
        host, port = self._listen.getsockname()[:2]
        return str(host), int(port)

    def start(self) -> None:
        """Bind, listen, and accept peers on a background thread.

        Safe to call more than once. Context-manager use and tests call this
        so clients can connect without blocking the caller in
        :meth:`serve_forever`.
        """
        if self._listen is not None:
            return
        listen = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listen.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listen.bind((self._host, self._port))
        listen.listen()
        self._closed.clear()
        self._listen = listen
        self._accept_thread = threading.Thread(
            target=self._accept_loop, name="remote-plot-hub", daemon=True
        )
        self._accept_thread.start()

    def serve_forever(self) -> None:
        """Start the hub if needed and block until :meth:`close`.

        A headless-server process can run this as its main loop while
        ``proxy.py`` scripts and the forwarded ``viewer.py`` connect.
        """
        self.start()
        self._closed.wait()

    def close(self) -> None:
        """Stop accepting, drop every peer, and wake any waiting clients.

        Closing the listen and peer sockets unblocks ``accept`` / ``recv``.
        In-flight RPCs receive ``rpc_error`` so scripts never hang on shutdown.
        """
        self._closed.set()
        listen = self._listen
        self._listen = None
        _close_socket(listen)
        with self._lock:
            viewer = self._viewer
            self._viewer = None
            peers = list(self._peers)
            self._peers.clear()
        _close_socket(viewer)
        for peer in peers:
            _close_socket(peer)
        self._fail_pending("remote plotting hub closed")
        thread = self._accept_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        self._accept_thread = None

    def __enter__(self) -> RemotePlotHub:
        """Start the hub so ``with RemotePlotHub(...) as hub`` can accept peers."""
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        """Close the hub when the ``with`` block ends, including on error."""
        self.close()

    def _accept_loop(self) -> None:
        """Accept TCP peers until :meth:`close` shuts the listen socket.

        Each accepted socket is handed to :meth:`_handle_peer` on its own
        thread so one slow client cannot stall the viewer or other clients.
        """
        listen = self._listen
        if listen is None:
            return
        while not self._closed.is_set():
            try:
                conn, _addr = listen.accept()
            except OSError:
                break
            with self._lock:
                self._peers.add(conn)
            thread = threading.Thread(
                target=self._handle_peer, args=(conn,), daemon=True
            )
            thread.start()

    def _handle_peer(self, sock: socket.socket) -> None:
        """Handshake one peer, then run the viewer or client message loop.

        ``viewer.py`` and ``proxy.py`` both send ``{"type": "hello", "role": ...}``
        as their first frame. After ``hello_ok``, a viewer only sends RPC
        replies; a client only sends RPC requests.
        """
        try:
            role = self._handshake(sock)
            if role == "viewer":
                self._attach_viewer(sock)
                protocol.send_message(sock, {"type": "hello_ok"})
                self._serve_viewer(sock)
            elif role == "client":
                protocol.send_message(sock, {"type": "hello_ok"})
                self._serve_client(sock)
        except (EOFError, protocol.ProtocolError, OSError, TypeError, ValueError):
            pass
        finally:
            with self._lock:
                self._peers.discard(sock)
                lost_viewer = self._viewer is sock
                if lost_viewer:
                    self._viewer = None
            _close_socket(sock)
            if lost_viewer:
                self._fail_pending("remote plotting viewer disconnected")

    def _handshake(self, sock: socket.socket) -> Optional[str]:
        """Read the peer hello and return ``"viewer"``, ``"client"``, or ``None``.

        An invalid role or a non-hello first frame gets ``{"type": "error"}``
        and the socket is closed by :meth:`_handle_peer`. The viewer is
        attached *before* ``hello_ok`` so a proxy that RPCs immediately after
        the viewer handshake cannot race a missing viewer.
        """
        header, _buffers = protocol.recv_message(sock)
        role = header.get("role")
        if header.get("type") != "hello" or role not in _VALID_ROLES:
            protocol.send_message(
                sock,
                {"type": "error", "error": "remote plotting hello requires role 'viewer' or 'client'"},
            )
            return None
        return str(role)

    def _attach_viewer(self, sock: socket.socket) -> None:
        """Make ``sock`` the active viewer, replacing any previous viewer.

        Laptop reconnects over SSH are expected to open a new viewer socket.
        In-flight RPCs sent to the old viewer are failed immediately so
        waiting scripts do not hang for a reply that will never arrive.
        """
        with self._lock:
            old = self._viewer
            self._viewer = sock
        if old is not None and old is not sock:
            _close_socket(old)
            self._fail_pending("remote plotting viewer was replaced")

    def _serve_viewer(self, sock: socket.socket) -> None:
        """Read viewer replies and deliver each one to the waiting client.

        ``viewer.py`` must echo the hub-scoped ``req_id`` the hub wrote onto
        the forwarded request. Buffers are passed through unchanged so NumPy
        payloads never get decoded on the server.
        """
        while not self._closed.is_set():
            header, buffers = protocol.recv_message(sock)
            self._dispatch_reply(header, buffers)

    def _serve_client(self, sock: socket.socket) -> None:
        """Read client RPC requests, forward them, and write the matching reply.

        Future ``proxy.py`` sends one request and waits for one reply on this
        socket. The hub assigns a unique routing id, waits for the viewer,
        then restores the client's original ``req_id`` on the reply.
        """
        while not self._closed.is_set():
            header, buffers = protocol.recv_message(sock)
            reply, reply_buffers = self._route_rpc(header, buffers)
            protocol.send_message(sock, reply, reply_buffers)

    def _route_rpc(self, header: dict, buffers: list[bytes]) -> tuple[dict, list[bytes]]:
        """Forward one client RPC to the viewer and wait for the correlated reply.

        Returns an ``rpc_error`` immediately when ``req_id`` is missing or no
        viewer is connected. Otherwise the request header is copied, ``req_id``
        is replaced with a hub-scoped id, and raw ``buffers`` are forwarded
        without decode/re-encode.
        """
        req_id = header.get("req_id")
        if req_id is None:
            return _rpc_error(None, "remote plotting RPC requires req_id"), []
        pending = _PendingRpc(req_id)
        with self._lock:
            viewer = self._viewer
            if viewer is None:
                return _rpc_error(req_id, "no remote plotting viewer connected"), []
            self._next_id += 1
            hub_id = self._next_id
            self._pending[hub_id] = pending
        forwarded = dict(header)
        forwarded["req_id"] = hub_id
        try:
            with self._viewer_write_lock:
                with self._lock:
                    current = self._viewer
                if current is not viewer:
                    raise OSError("viewer replaced")
                protocol.send_message(viewer, forwarded, buffers)
        except OSError:
            with self._lock:
                self._pending.pop(hub_id, None)
            return _rpc_error(req_id, "remote plotting viewer disconnected"), []
        pending.event.wait()
        reply = pending.header if pending.header is not None else _rpc_error(
            req_id, "remote plotting viewer disconnected"
        )
        return reply, pending.buffers

    def _dispatch_reply(self, header: dict, buffers: list[bytes]) -> None:
        """Match a viewer reply to its pending client RPC and wake that client.

        Unknown ``req_id`` values are dropped: they belong to a client that
        already disconnected or to an RPC that was failed on viewer loss.
        The original client ``req_id`` is restored before the waiter sees it.
        """
        hub_id = header.get("req_id")
        with self._lock:
            pending = self._pending.pop(hub_id, None) if hub_id is not None else None
        if pending is None:
            return
        reply = dict(header)
        reply["req_id"] = pending.req_id
        pending.header = reply
        pending.buffers = buffers
        pending.event.set()

    def _fail_pending(self, message: str) -> None:
        """Wake every waiting client with ``rpc_error`` after viewer or hub loss.

        Without this, a proxy blocked in :meth:`_route_rpc` would hang forever
        when the laptop viewer or SSH tunnel drops mid-call.
        """
        with self._lock:
            pending_items = list(self._pending.values())
            self._pending.clear()
        for pending in pending_items:
            pending.header = _rpc_error(pending.req_id, message)
            pending.buffers = []
            pending.event.set()
