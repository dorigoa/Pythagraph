# Fase 1: fondamenta, finestra, piano cartesiano

> **NOTA PER L'UTENTE (l'agente la ignori)**
> Modello: **Qwen4 è sufficiente**. Struttura standard e codice grafico di riferimento già fornito.

Leggi `CLAUDE.md`. Nessun test: vedi la sezione dedicata.

## Obiettivo

Applicazione avviabile con `python -m pythagraph`: finestra con pannello vuoto a sinistra e piano cartesiano a destra, con griglia, assi, etichette, trascinamento e zoom.

## File da creare

- `pyproject.toml` (layout `src/`, dipendenze di `CLAUDE.md`, comando `pythagraph`), `.gitignore`, `README.md` breve con installazione in virtualenv e avvio.
- `src/pythagraph/__main__.py`
- `core/errors.py`: `MathError`
- `render/gpu.py`: device condiviso
- `render/lines2d.py`: linee spesse con bordi sfumati
- `render/view2d.py`: `View2D` (camera, senza GPU)
- `render/grid2d.py`: calcolo di griglia e tacche
- `ui/strings.py`, `ui/main_window.py`, `ui/canvas2d.py`
- `docs/STATE.md`

## Codice di riferimento

Schema provato con `wgpu` 0.33.0, `rendercanvas` 3.1.2 e `PySide6` 6.12.1. Usa queste chiamate esattamente in questa forma.

```python
import numpy as np
import wgpu
from rendercanvas.qt import QRenderWidget

WGSL = """
struct Globals { size_px: vec2f, pad: vec2f };
struct Style { color: vec4f, width_px: f32, p0: f32, p1: f32, p2: f32 };
@group(0) @binding(0) var<uniform> g: Globals;
@group(0) @binding(1) var<uniform> style: Style;
@group(0) @binding(2) var<storage, read> pts: array<vec2f>;

struct VOut { @builtin(position) pos: vec4f, @location(0) p: vec2f,
              @location(1) @interpolate(flat) a: vec2f,
              @location(2) @interpolate(flat) b: vec2f };

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
    let a = pts[2u * ii];
    let b = pts[2u * ii + 1u];
    let r = 0.5 * style.width_px + 1.0;
    let d = b - a;
    let len = max(length(d), 1e-6);
    let t = select(vec2f(1.0, 0.0), d / len, len > 1e-5);
    let n = vec2f(-t.y, t.x);
    let ends = select(a - t * r, b + t * r, (vi & 1u) == 1u);
    let p = ends + n * select(-r, r, (vi & 2u) == 2u);
    var o: VOut;
    o.pos = vec4f(p.x / g.size_px.x * 2.0 - 1.0, 1.0 - p.y / g.size_px.y * 2.0, 0.0, 1.0);
    o.p = p; o.a = a; o.b = b;
    return o;
}

@fragment
fn fs(i: VOut) -> @location(0) vec4f {
    let ab = i.b - i.a;
    let h = clamp(dot(i.p - i.a, ab) / max(dot(ab, ab), 1e-12), 0.0, 1.0);
    let dist = length(i.p - i.a - ab * h);
    let alpha = style.color.a * clamp(0.5 * style.width_px + 0.5 - dist, 0.0, 1.0);
    return vec4f(style.color.rgb * alpha, alpha);
}
"""

class Canvas(QRenderWidget):
    def __init__(self, parent=None):
        super().__init__(parent, update_mode="ondemand")
        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        self.device = adapter.request_device_sync()
        self.ctx = self.get_wgpu_context()
        self.fmt = self.ctx.get_preferred_format(adapter).removesuffix("-srgb")
        self.ctx.configure(device=self.device, format=self.fmt)
        shader = self.device.create_shader_module(code=WGSL)
        comp = {"src_factor": "one", "dst_factor": "one-minus-src-alpha", "operation": "add"}
        self.pipe = self.device.create_render_pipeline(
            layout="auto",
            vertex={"module": shader, "entry_point": "vs", "buffers": []},
            primitive={"topology": "triangle-strip"},
            fragment={"module": shader, "entry_point": "fs",
                      "targets": [{"format": self.fmt, "blend": {"color": comp, "alpha": comp}}]})
        self.request_draw(self.draw)

    def draw(self):
        # segs: float32, shape (n, 2, 2) = (segment, endpoint, xy) in physical pixels
        mk = self.device.create_buffer_with_data
        b0 = mk(data=globals_f32, usage=wgpu.BufferUsage.UNIFORM)   # 4 floats
        b1 = mk(data=style_f32, usage=wgpu.BufferUsage.UNIFORM)     # 8 floats
        b2 = mk(data=segs, usage=wgpu.BufferUsage.STORAGE)
        bg = self.device.create_bind_group(
            layout=self.pipe.get_bind_group_layout(0),
            entries=[{"binding": i, "resource": {"buffer": b}} for i, b in enumerate((b0, b1, b2))])
        enc = self.device.create_command_encoder()
        rp = enc.begin_render_pass(color_attachments=[{
            "view": self.ctx.get_current_texture().create_view(),
            "load_op": "clear", "store_op": "store", "clear_value": (1, 1, 1, 1)}])
        rp.set_pipeline(self.pipe)
        rp.set_bind_group(0, bg)
        rp.draw(4, len(segs))
        rp.end()
        self.device.queue.submit([enc.finish()])
```

Eventi: `canvas.add_event_handler(callback, "wheel", "pointer_down", "pointer_move", "pointer_up", "double_click", "resize")`. Il callback riceve un dizionario con `event_type`, `x`, `y` (pixel logici), `dx`/`dy` per la rotella, `button`, `buttons`, `modifiers`.

Se `ui` importa `rendercanvas.qt`, importa **prima** `PySide6`.

## Specifiche

### render/gpu.py
Un solo adapter e un solo device per tutta l'applicazione, creati alla prima richiesta. Stampa su stderr il nome dell'adapter all'avvio. Se manca un adapter, mostra una finestra di errore chiara e termina.

### render/lines2d.py
Classe `LineRenderer`: `draw(render_pass, segs, color, width_px)`. Riusa i buffer finché la capienza basta e raddoppiala quando non basta; una pipeline sola. Più chiamate nello stesso render pass devono usare buffer distinti: scrivere due volte lo stesso buffer prima del submit cambia anche il primo disegno.

### render/view2d.py
`View2D` con centro `(cx, cy)` e unità per pixel `(sx, sy)` in `float64`:
- `world_to_px(points)`, `px_to_world(points)`, `bounds()`;
- `pan(dx_px, dy_px)`;
- `zoom_at(px, py, factor, axis="both"|"x"|"y")`: il punto sotto il cursore resta fermo;
- `resize(w, h)`: mantiene centro e unità per pixel;
- limiti: unità per pixel tra 1e-13 e 1e13 volte il valore iniziale.

Calcola in pixel **fisici**: coordinate logiche moltiplicate per `get_pixel_ratio()`.

### render/grid2d.py
- Passo principale nella serie 1, 2, 5 × 10^k, con almeno 80 px logici tra due linee; suddivisioni: 5 per i passi 1 e 5, 4 per il passo 2.
- Genera le tacche come `k * passo` con `k` intero, mai per somme successive.
- Formato etichette: decimali coerenti col passo, niente `-0`, notazione scientifica fuori da 1e-4 ... 1e6.

### ui/canvas2d.py
- Ordine di disegno: griglia secondaria, griglia principale, assi, (curve, fasi successive), etichette.
- Etichette: usa un `QLabel`/widget trasparente **sovrapposto** al canvas, trasparente agli eventi del mouse, che disegna con `QPainter`. Se un asse esce dalla vista, le sue etichette restano agganciate al bordo.
- Trascinamento per spostare, rotella per lo zoom sul cursore, Shift+rotella solo asse x, Ctrl+rotella solo asse y, doppio clic su zona vuota per ripristinare la vista.
- Fattore di zoom esponenziale in `dy`, così è fluido anche con il trackpad.
- Ridisegna solo su richiesta (`request_draw()`), mai in ciclo continuo.

### ui/main_window.py
`QSplitter` orizzontale: pannello sinistro vuoto (360 px, richiudibile) e canvas. Menu File > Esci e Vista > Ripristina vista. Chiudere la finestra deve terminare il processo.

## Fuori ambito
Espressioni, curve, 3D, tema scuro.
