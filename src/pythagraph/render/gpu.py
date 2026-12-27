"""One adapter and one device shared by the whole application, made lazily."""

from __future__ import annotations

import sys

import wgpu

_adapter: wgpu.GPUAdapter | None = None
_device: wgpu.GPUDevice | None = None
_adapter_tried: bool = False


def get_adapter() -> wgpu.GPUAdapter | None:
    """Return the application-wide adapter, or ``None`` if there is none.

    The adapter is requested once and cached together with the result.
    """
    global _adapter, _adapter_tried
    if not _adapter_tried:
        _adapter_tried = True
        try:
            _adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        except Exception:
            _adapter = None
    return _adapter


def get_device() -> wgpu.GPUDevice:
    """Return the shared device, creating it on first use.

    Raises ``RuntimeError`` when no adapter is available: callers must check
    :func:`get_adapter` first and show an error instead of letting the app die.
    """
    global _device
    adapter = get_adapter()
    if adapter is None:
        raise RuntimeError("no GPU adapter available")
    if _device is None:
        _device = adapter.request_device_sync(label="pythagraph")
        print(f"[pythagraph] GPU: {_adapter_name(adapter)}", file=sys.stderr)
    return _device


def _adapter_name(adapter: wgpu.GPUAdapter) -> str:
    try:
        info = adapter.info
    except Exception:
        return "sconosciuto"
    name = info.get("device") or info.get("description") or info.get("adapter_type") or "?"
    backend = info.get("backend_type")
    if backend:
        return f"{name} ({backend})"
    return str(name)
