"""Live-RPC remote plotting subsystem.

This package is kept separate from the normal plotting API in
``pyimgroutines.plots``. Scripts on a headless host will drive real
``PgFigure`` windows on a local viewer over an outbound SSH port forward.

The planned layout is four modules:

- ``protocol.py``: shared TCP framing and value serializer used by every peer.
  This is the only module in the first change.
- ``hub.py``: local connection hub that accepts the forwarded socket and
  routes framed RPC messages between the proxy and the viewer.
- ``viewer.py``: laptop-side owner of live Qt / ``PgFigure`` objects. It
  executes decoded RPC calls and returns results plus ``RemoteRef`` handles.
- ``proxy.py``: headless-side stand-in imported by scripts and agents. It
  encodes calls, sends them through the hub, and exposes ``RemoteRef``
  handles in place of real Qt objects.

Standalone ``pyqtgraph`` / Qt objects created outside a figure, such as
``pg.mkPen(...)`` and ``pg.InfiniteLine(...)``, are not yet supported and
are intentionally deferred for later.
"""
