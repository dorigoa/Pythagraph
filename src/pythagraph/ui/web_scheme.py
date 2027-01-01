"""Local URL scheme for the visual panel (phase 13b).

From ``file://`` Chromium blocks modules and fonts, so the web panel is
served from a custom scheme, ``pythagraph://``:

- :func:`register_scheme` registers it with ``QWebEngineUrlScheme`` and
  must run **before** the ``QApplication`` is created (in ``__main__``);
- :func:`make_scheme_handler` serves every ``pythagraph://app/...``
  request with a file inside ``ui/web/`` — the path is normalized, no
  ``..`` ever escapes the folder, and the MIME type is explicit;
- :func:`make_network_blocker` aborts any request whose scheme is not
  one of the local ones, so the page can never reach the network.

``qwebchannel.js`` is not a file of ours: the handler reads it from the Qt
resource ``:/qtwebchannel/qwebchannel.js`` and serves it under the same
scheme, so the page never needs ``qrc:``.

The WebEngine classes only exist when the optional module is installed,
so the handler and interceptor subclasses are built lazily.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6 import QtCore

SCHEME = "pythagraph"
#: The one host of the scheme.
HOST = "app"
#: Every URL of the panel starts with ``pythagraph://app/``; the path is
#: relative to this folder.
WEB_ROOT = Path(__file__).resolve().parent / "web"

_CHANNEL_JS = "/qwebchannel.js"
_CHANNEL_RESOURCE = ":/qtwebchannel/qwebchannel.js"

_MIME = {
    ".html": "text/html",
    ".js": "text/javascript",
    ".css": "text/css",
    ".woff2": "font/woff2",
}

_registered = False


def register_scheme() -> None:
    """Register ``pythagraph://`` — call before creating the QApplication.

    Raises ``ImportError`` when Qt WebEngine is not available: the caller
    (``__main__``) then disables the visual editor and starts with the
    text panel.
    """
    global _registered
    if _registered:
        return
    from PySide6.QtWebEngineCore import QWebEngineUrlScheme

    scheme = QWebEngineUrlScheme(SCHEME.encode("ascii"))
    # With a host in the syntax the page has a real origin: relative
    # addresses resolve and the fonts (always requested with CORS) load.
    scheme.setSyntax(QWebEngineUrlScheme.Syntax.Host)
    scheme.setFlags(
        QWebEngineUrlScheme.Flag.SecureScheme
        | QWebEngineUrlScheme.Flag.CorsEnabled
    )
    QWebEngineUrlScheme.registerScheme(scheme)
    _registered = True


def webengine_available() -> bool:
    """True when the custom scheme was registered (WebEngine present)."""
    return _registered


def _safe_path(url_path: str) -> Path | None:
    """File under :data:`WEB_ROOT` for a URL path, or ``None`` when the
    path tries to escape the folder (``..``, absolute tricks, symlinks)."""
    parts = [p for p in url_path.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        return None
    candidate = WEB_ROOT.joinpath(*parts) if parts else WEB_ROOT / "index.html"
    try:
        resolved = candidate.resolve()
        root = WEB_ROOT.resolve()
    except OSError:
        return None
    if resolved != root and root not in resolved.parents:
        return None
    return resolved


def _read(url: QtCore.QUrl) -> tuple[bytes, str] | None:
    """``(data, MIME type)`` of a panel URL, ``None`` when not served."""
    if url.host() != HOST:
        return None
    if url.path() == _CHANNEL_JS:
        resource = QtCore.QFile(_CHANNEL_RESOURCE)
        if not resource.open(QtCore.QIODevice.OpenModeFlag.ReadOnly):
            return None
        data = bytes(resource.readAll().data())
        resource.close()
        return data, _MIME[".js"]
    path = _safe_path(url.path())
    if path is None:
        return None
    try:
        data = path.read_bytes()
    except OSError:  # missing file, or a folder
        return None
    return data, _MIME.get(path.suffix.lower(), "application/octet-stream")


def make_scheme_handler() -> Any:
    """A ``QWebEngineUrlSchemeHandler`` serving :data:`WEB_ROOT`."""
    from PySide6.QtWebEngineCore import (
        QWebEngineUrlRequestJob,
        QWebEngineUrlSchemeHandler,
    )

    class _Handler(QWebEngineUrlSchemeHandler):
        def requestStarted(self, job: QWebEngineUrlRequestJob) -> None:
            found = _read(job.requestUrl())
            if found is None:
                job.fail(QWebEngineUrlRequestJob.Error.UrlNotFound)
                return
            data, mime = found
            # The answer is read after this method returns: the buffer
            # belongs to the job, or Python would free it too early.
            buffer = QtCore.QBuffer(job)
            buffer.setData(data)
            buffer.open(QtCore.QIODevice.OpenModeFlag.ReadOnly)
            job.reply(mime.encode("ascii"), buffer)

    return _Handler()


def make_network_blocker() -> Any:
    """A ``QWebEngineUrlRequestInterceptor`` that blocks every request
    whose scheme is not ``pythagraph``, ``data`` or ``blob``.

    The panel can only ever load its own files (the ``pythagraph`` host
    is fixed) or inline resources, so no navigation, link or download
    can leave the page; the window-opening and context-menu behaviors
    are disabled on the widget side (``ui/web_panel.py``)."""
    from PySide6.QtWebEngineCore import QWebEngineUrlRequestInterceptor

    allowed = frozenset({SCHEME, "data", "blob"})

    class _Blocker(QWebEngineUrlRequestInterceptor):
        def interceptRequest(self, info: Any) -> None:
            if info.requestUrl().scheme().lower() not in allowed:
                info.block(True)  # never reach the network

    return _Blocker()
