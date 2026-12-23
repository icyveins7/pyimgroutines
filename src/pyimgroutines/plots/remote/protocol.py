"""Wire protocol, TCP framing, and value serializer for remote plotting.

``protocol.py`` is the shared layer under the later ``hub``, ``viewer``, and
``proxy`` modules. The proxy (headless scripts) and viewer (live Qt windows)
encode RPC arguments and return values here; the hub only forwards framed
messages and does not interpret payloads.

Each TCP message is one length-prefixed frame::

    [4B header_len][JSON header][4B n_buffers]([8B buf_len][buf_bytes])*

``header_len`` and ``n_buffers`` are big-endian uint32; each ``buf_len`` is a
big-endian uint64. The JSON header carries RPC metadata and a tagged value
tree. Raw buffers sit beside JSON so ``bytes`` and ``numpy`` arrays travel
as exact bytes, without Base64 or a JSON copy of every pixel.

JSON cannot represent ``tuple``, ``slice``, non-string ``dict`` keys,
``bytes``, ``ndarray``, numpy scalars, or ``RemoteRef``, so those values are
tagged in the header. ``RemoteRef.obj_id`` names a live Qt object that only
the viewer owns; the proxy stores the handle and sends it back on later calls.

Standalone ``pyqtgraph`` / Qt objects created outside a figure, such as
``pg.mkPen(...)`` and ``pg.InfiniteLine(...)``, are not yet supported and
are intentionally deferred for later.
"""

from __future__ import annotations

import json
import socket
import struct
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

# Big-endian length prefixes used by the frame layout in the module docstring.
_LEN = struct.Struct("!I")
_BUF_LEN = struct.Struct("!Q")
# Marker key for values JSON cannot carry directly. Lists stay untagged arrays.
_TAG = "$"


@dataclass(frozen=True)
class RemoteRef:
    """Integer handle for a live Qt object owned by the viewer.

    The viewer allocates ``obj_id`` when it creates a figure, plot, or other
    Qt object, and looks the id up on later RPC calls. The proxy never sees
    the real object; it stores this handle and sends it back as an argument
    or call target. The hub forwards the handle unchanged.
    """

    obj_id: int


class ProtocolError(Exception):
    """Raised on either peer when a frame is truncated or a value cannot be decoded.

    The proxy, hub, and viewer all read frames with :func:`recv_message`, so
    any of them may raise this if the SSH tunnel drops mid-message or a peer
    sends a malformed header.
    """


def encode_value(value: Any) -> tuple[Any, list[bytes]]:
    """Encode ``value`` into a JSON-safe tree plus raw binary buffers.

    Called by the proxy for RPC arguments and by the viewer for return
    values. The JSON tree can go in the frame header; ``bytes`` and numpy
    payloads stay in ``buffers`` so large arrays are not copied into JSON.
    """
    buffers: list[bytes] = []
    return _encode(value, buffers), buffers


def decode_value(encoded: Any, buffers: Sequence[bytes] = ()) -> Any:
    """Decode a tree produced by :func:`encode_value`.

    Called by the viewer to recover RPC arguments, and by the proxy to
    recover return values. ``buffers`` must be the same list that travelled
    with the matching header.
    """
    return _decode(encoded, buffers)


def send_message(
    sock: socket.socket,
    header: dict,
    buffers: Sequence[bytes] = (),
) -> None:
    """Send one framed message: JSON ``header`` followed by raw ``buffers``.

    Used by the proxy to send RPC requests, by the viewer to send replies,
    and by the hub to forward either direction. ``sendall`` retries until
    every byte is written, which TCP sockets may split across packets.
    """
    payload = json.dumps(header, separators=(",", ":"), allow_nan=True).encode("utf-8")
    sock.sendall(_LEN.pack(len(payload)))
    sock.sendall(payload)
    sock.sendall(_LEN.pack(len(buffers)))
    for buf in buffers:
        sock.sendall(_BUF_LEN.pack(len(buf)))
        if buf:
            sock.sendall(buf)


def recv_message(sock: socket.socket) -> tuple[dict, list[bytes]]:
    """Receive one framed message as ``(header, buffers)``.

    Used by the hub, viewer, and proxy on the accepted or forwarded socket.
    Raises ``EOFError`` if the peer closed cleanly before a new frame began,
    and :class:`ProtocolError` if the connection drops mid-frame.
    """
    header_len_bytes = _recv_exact(sock, _LEN.size, clean_eof=True)
    (header_len,) = _LEN.unpack(header_len_bytes)
    header = json.loads(_recv_exact(sock, header_len).decode("utf-8"))
    if not isinstance(header, dict):
        raise ProtocolError("remote plotting message header must be a JSON object")
    (n_buffers,) = _LEN.unpack(_recv_exact(sock, _LEN.size))
    buffers = []
    for _ in range(n_buffers):
        (nbytes,) = _BUF_LEN.unpack(_recv_exact(sock, _BUF_LEN.size))
        buffers.append(_recv_exact(sock, nbytes) if nbytes else b"")
    return header, buffers


def _recv_exact(sock: socket.socket, n: int, *, clean_eof: bool = False) -> bytes:
    """Read exactly ``n`` bytes from ``sock``, looping over partial TCP reads.

    ``recv_message`` uses this for every length prefix, header, and buffer.
    A zero-length read before any byte of a new frame is a clean disconnect
    when ``clean_eof`` is true; a short read after a frame has started is a
    truncated message.
    """
    chunks = bytearray()
    while len(chunks) < n:
        chunk = sock.recv(n - len(chunks))
        if not chunk:
            if clean_eof and not chunks:
                raise EOFError("remote plotting connection closed")
            raise ProtocolError("remote plotting connection closed mid-message")
        chunks.extend(chunk)
    return bytes(chunks)


def _encode(value: Any, buffers: list[bytes]) -> Any:
    """Recursively encode one RPC value, appending raw payloads to ``buffers``.

    JSON primitives pass through. Other supported types need tags because
    JSON would otherwise collapse tuples to lists, drop slice objects, require
    string dict keys, or be unable to carry bytes, arrays, or ``RemoteRef``.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, RemoteRef):
        # The viewer owns the live Qt object; only the integer id crosses the wire.
        return {_TAG: "ref", "id": value.obj_id}
    if isinstance(value, bytes):
        buffers.append(value)
        return {_TAG: "bytes", "i": len(buffers) - 1}
    if isinstance(value, slice):
        return {
            _TAG: "slice",
            "start": _encode(value.start, buffers),
            "stop": _encode(value.stop, buffers),
            "step": _encode(value.step, buffers),
        }
    if isinstance(value, tuple):
        # JSON arrays decode as lists, so tuples must be tagged to round-trip.
        return {_TAG: "tuple", "v": [_encode(item, buffers) for item in value]}
    if isinstance(value, list):
        return [_encode(item, buffers) for item in value]
    if isinstance(value, dict):
        # Item pairs preserve non-string keys, which JSON objects cannot.
        return {
            _TAG: "dict",
            "items": [[_encode(k, buffers), _encode(v, buffers)] for k, v in value.items()],
        }
    if isinstance(value, np.ndarray):
        # ascontiguousarray() promotes 0-d arrays to shape (1,); keep the original shape.
        buffers.append(np.ascontiguousarray(value).tobytes())
        return {
            _TAG: "ndarray",
            "dtype": value.dtype.str,
            "shape": list(value.shape),
            "i": len(buffers) - 1,
        }
    if isinstance(value, np.generic):
        array = np.asarray(value)
        buffers.append(array.tobytes())
        return {_TAG: "npscalar", "dtype": array.dtype.str, "i": len(buffers) - 1}
    raise TypeError(
        f"unsupported type {type(value).__name__!r} for remote plotting serialization; "
        "standalone pyqtgraph/Qt objects such as pg.mkPen(...) and pg.InfiniteLine(...) "
        "are not yet supported"
    )


def _decode(value: Any, buffers: Sequence[bytes]) -> Any:
    """Recursively rebuild one RPC value from a tagged JSON tree and ``buffers``.

    Untagged JSON objects are treated as primitives or already-decoded data.
    Buffer indices in ``bytes``, ``ndarray``, and numpy-scalar tags refer to
    the raw payloads that followed the JSON header on the wire.
    """
    if isinstance(value, list):
        return [_decode(item, buffers) for item in value]
    if not isinstance(value, dict) or _TAG not in value:
        return value
    tag = value[_TAG]
    if tag == "ref":
        return RemoteRef(int(value["id"]))
    if tag == "bytes":
        return bytes(buffers[value["i"]])
    if tag == "slice":
        return slice(
            _decode(value["start"], buffers),
            _decode(value["stop"], buffers),
            _decode(value["step"], buffers),
        )
    if tag == "tuple":
        return tuple(_decode(item, buffers) for item in value["v"])
    if tag == "dict":
        return {_decode(k, buffers): _decode(v, buffers) for k, v in value["items"]}
    if tag == "ndarray":
        dtype = np.dtype(value["dtype"])
        shape = tuple(value["shape"])
        data = buffers[value["i"]]
        array = np.frombuffer(data, dtype=dtype)
        return array.reshape(shape).copy()
    if tag == "npscalar":
        dtype = np.dtype(value["dtype"])
        return np.frombuffer(buffers[value["i"]], dtype=dtype)[0]
    raise ProtocolError(f"unknown remote plotting value tag {tag!r}")
