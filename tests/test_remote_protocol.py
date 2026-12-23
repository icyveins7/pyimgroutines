"""Round-trip tests for the remote plotting wire protocol.

These tests send encoded RPC values over ``socket.socketpair()`` and check
that the proxy/viewer serializer and TCP framing preserve types that later
remote plotting calls will depend on: containers, ``RemoteRef`` handles,
NumPy arrays as raw buffers, partial reads, and disconnect handling.
"""

import socket
import unittest

import numpy as np

from pyimgroutines.plots.remote.protocol import (
    ProtocolError,
    RemoteRef,
    decode_value,
    encode_value,
    recv_message,
    send_message,
)


def _roundtrip(value):
    """Encode ``value``, send it as one framed message, and decode the receive side."""
    left, right = socket.socketpair()
    try:
        encoded, buffers = encode_value(value)
        send_message(left, {"value": encoded}, buffers)
        header, recv_buffers = recv_message(right)
        return decode_value(header["value"], recv_buffers), buffers
    finally:
        left.close()
        right.close()


class RemoteProtocolTests(unittest.TestCase):
    """Verify value serialization, raw-buffer framing, and socket edge cases."""

    def test_primitives_and_containers_round_trip(self):
        """JSON primitives, nested containers, slices, bytes, and RemoteRef survive the wire.

        Tuple vs list identity matters because plot APIs use both. Nested dicts
        mix handles and binary payloads the way later RPC argument lists will.
        """
        values = [
            None, True, False, 0, -3, 1.5, "plot",
            [1, "a", None],
            (1, 2, "x"),
            {"k": [1, 2], "nested": {"t": (3, 4)}},
            slice(1, 10, 2),
            slice(None, None, None),
            b"abc\x00\xff",
            RemoteRef(7),
            {"arr": [1, 2], "ref": RemoteRef(1), "blob": b"xy"},
        ]
        for value in values:
            with self.subTest(value=value):
                decoded, _ = _roundtrip(value)
                self.assertEqual(decoded, value)
                self.assertIs(type(decoded), type(value))

    def test_numpy_arrays_keep_dtype_shape_and_raw_bytes(self):
        """Arrays keep dtype/shape, including complex, 0-d, empty, and non-contiguous views.

        Image and curve data often arrive as sliced or transposed views. The
        payload must stay raw bytes whose length matches the contiguous buffer,
        not a JSON or Base64 copy.
        """
        arrays = [
            np.array([1, 2, 3], dtype=np.int16),
            np.array([[1.5, 2.5], [3.5, 4.5]], dtype=np.float32),
            np.array([1 + 2j, 3 + 4j], dtype=np.complex128),
            np.array(9.0),
            np.zeros((0, 3), dtype=np.uint8),
            np.arange(12, dtype=np.float64).reshape(3, 4)[::2, ::2],
            np.arange(6, dtype=np.int32).reshape(2, 3).T,
        ]
        for array in arrays:
            with self.subTest(dtype=array.dtype, shape=array.shape, flags=array.flags.c_contiguous):
                decoded, buffers = _roundtrip(array)
                np.testing.assert_array_equal(decoded, array)
                self.assertEqual(decoded.dtype, array.dtype)
                self.assertEqual(decoded.shape, array.shape)
                self.assertEqual(len(buffers), 1)
                self.assertEqual(len(buffers[0]), np.ascontiguousarray(array).nbytes)

    def test_numpy_generic_scalars_round_trip(self):
        """NumPy scalar types round-trip as ``np.generic``, not plain Python numbers.

        Cursor readouts and ROI values are often numpy scalars; losing dtype
        would change later viewer-side arithmetic.
        """
        scalars = [np.int16(-4), np.float32(1.25), np.complex64(1 + 2j), np.bool_(True)]
        for scalar in scalars:
            with self.subTest(scalar=scalar):
                decoded, _ = _roundtrip(scalar)
                self.assertEqual(decoded, scalar)
                self.assertEqual(decoded.dtype, scalar.dtype)
                self.assertIsInstance(decoded, np.generic)

    def test_unsupported_type_raises_clear_error(self):
        """Unsupported objects fail with a message that names deferred Qt/pyqtgraph types.

        Standalone ``pg.mkPen(...)`` and ``pg.InfiniteLine(...)`` are not
        serializable yet; the error should say so instead of failing later.
        """
        with self.assertRaises(TypeError) as ctx:
            encode_value(object())
        message = str(ctx.exception)
        self.assertIn("unsupported type", message)
        self.assertIn("pg.mkPen", message)
        self.assertIn("pg.InfiniteLine", message)

    def test_partial_reads_reassemble_message(self):
        """A receiver that gets one byte at a time still rebuilds the full frame.

        SSH tunnels and TCP sockets routinely split length prefixes, JSON, and
        array buffers across reads.
        """
        class OneByteSocket:
            def __init__(self, sock):
                self._sock = sock

            def recv(self, n):
                return self._sock.recv(1)

        left, right = socket.socketpair()
        try:
            array = np.arange(8, dtype=np.float64)
            encoded, buffers = encode_value(array)
            send_message(left, {"value": encoded}, buffers)
            header, recv_buffers = recv_message(OneByteSocket(right))
            np.testing.assert_array_equal(decode_value(header["value"], recv_buffers), array)
        finally:
            left.close()
            right.close()

    def test_clean_eof_and_truncated_message(self):
        """A clean peer close raises EOFError; a close mid-frame raises ProtocolError.

        The hub and viewer need to tell a normal disconnect from a dropped
        SSH tunnel that cut a message in half.
        """
        left, right = socket.socketpair()
        try:
            left.close()
            with self.assertRaises(EOFError):
                recv_message(right)
        finally:
            right.close()

        left, right = socket.socketpair()
        try:
            left.sendall(b"\x00\x00")
            left.close()
            with self.assertRaises(ProtocolError):
                recv_message(right)
        finally:
            right.close()


if __name__ == "__main__":
    unittest.main()
