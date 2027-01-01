"""Expression-to-WGSL translation (phase 12a).

Only ``core/`` is imported from this package: the generated text is plain
WGSL, handed to ``render/shader_check.py`` for the compile check and, in
the later phases, to the GPU pipelines.  No Qt, no wgpu, no NumPy beyond
types.
"""
