"""WGSL support functions shared by every generated shader (phase 12a).

The text is plain WGSL, like the shaders in ``render/``: the generator
prepends it to the functions it emits.  ``params`` holds the slider values,
one float per slider packed four per ``vec4f`` (16 rows, 64 sliders).

WGSL may assume that NaN and infinities do not exist, so every generated
operation uses safe arguments and replaces results beyond 1e30 with 0.0
(see the ``kN`` validity flags the generator emits next to each value).
"""

from __future__ import annotations

RUNTIME = """\
// Pythagraph: supporto per le funzioni tradotte dalle espressioni.
// NaN e infinito non devono comparire: ogni operazione usa argomenti
// sicuri e sostituisce con 0.0 i risultati oltre 1e30.

@group(0) @binding(1)
var<uniform> params: array<vec4f, 16>;

// Valido quando il valore resta dentro 1e30 (niente inf, niente NaN).
fn _ok(v: f32) -> bool {
    return abs(v) <= 1.0e30;
}

// Il valore da usare nei calcoli: 0.0 quando non e valido.
fn _fin(v: f32) -> f32 {
    return select(0.0f, v, _ok(v));
}

// Valore dello slider i-esimo (quattro per vec4f).
fn _slider(i: u32) -> f32 {
    return params[i / 4u][i % 4u];
}

// Arrotondamento con meta lontano dallo zero (WGSL arrotonda al pari).
fn _round(v: f32) -> f32 {
    return select(floor(v + 0.5f), ceil(v - 0.5f), v < 0.0f);
}

// Potenza con base positiva. L'esponente in base 2 e limitato: il risultato
// resta finito, e oltre 1e30 lo scarta _ok. Base zero: la gestisce chi chiama.
fn _pow(base: f32, e: f32) -> f32 {
    return exp2(clamp(e * log2(max(base, 1.0e-37f)), -120.0f, 120.0f));
}
"""