"""Compile-check generated expression shaders on the GPU (phase 12a).

``check_shader`` appends a minimal fragment entry point to the generated
text, creates the shader module **and** a pipeline (which validates the
entry point and its bindings), and returns the driver error or ``None``.
Call it only from the interface thread.
"""

from __future__ import annotations

import wgpu

# A render pipeline always needs a vertex stage, even if nothing is drawn.
_VERTEX = """
@vertex
fn _vertex(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(f32(i), 0.0, 0.0, 1.0);
}
"""

# The generated text has no entry point on purpose; the check adds one.
_ENTRY_EXPR = """
@fragment
fn _check() -> @location(0) vec4f {
    let r = f(1.0, 0.0, 0.0);
    return vec4f(r.x, r.y, 0.0, 1.0);
}
"""

_ENTRY_COND = """
@fragment
fn _check() -> @location(0) vec4f {
    let c = cond(1.0, 0.0, 0.0);
    return vec4f(select(0.0, 1.0, c), 0.0, 0.0, 1.0);
}
"""


def check_shader(device: wgpu.GPUDevice, source: str) -> str | None:
    """Compile ``source`` (runtime + generated functions) on this device.

    Returns ``None`` when the driver accepts module and pipeline, else the
    error message from wgpu.
    """
    if "fn cond(" in source:
        entry = _ENTRY_COND
    elif "fn f(" in source:
        entry = _ENTRY_EXPR
    else:
        return "il testo generato non contiene nessuna funzione da provare"
    try:
        shader = device.create_shader_module(label="shader_check", code=source + _VERTEX + entry)
        device.create_render_pipeline(
            label="shader_check",
            layout="auto",
            vertex={"module": shader, "entry_point": "_vertex", "buffers": []},
            primitive={"topology": "triangle-list"},
            fragment={
                "module": shader,
                "entry_point": "_check",
                "targets": [{"format": "bgra8unorm"}],
            },
        )
    except Exception as exc:  # the driver reports WGSL errors this way
        return str(exc)
    return None
