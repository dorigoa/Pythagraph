# Stato del progetto

## Fasi completate

- Fase 1: progetto impacchettato (`src/`), finestra con pannello e piano
  cartesiano 2D: griglia, assi, etichette, pan, zoom, vista iniziale.
- Fase 2: linguaggio in `core/`: lexer con posizioni, parser a discesa
  ricorsiva, AST, nomi riservati, printer AST→testo.
- Fase 3: valutazione vettoriale su NumPy, workspace con simboli, dipendenze,
  cache, classificazione di ogni riga.
- Fase 4: pannello espressioni (righe trascinabili, stile, slider), documento
  `core/document.py`, campionamento uniforme e disegno curve su GPU.
- Fase 5: campionamento adattivo `sampling/adaptive.py`, parametriche e
  polari, punti (forme, congiunzione, riempimento, etichette), maniglie,
  trace, calcolo in thread di lavoro con snapshot per riga.
- Fase 6: curve implicite in `sampling/implicit.py` (marching squares +
  regula falsi + Gauss-Newton) e disequazioni in `sampling/regions.py`
  (strisce, maschera r8unorm, restrizioni `{...}`, stati "sempre vera" ecc.).

## Interfacce pubbliche

### core/errors.py · lexer · parser · printer · names · ast
- `MathError(message, start=None, end=None)` (+ `missing`); fase 2 invariata:
  `tokenize`, `parse(text) -> Node`, `to_text`, nodi frozen con `walk`.

### core/values.py · core/builtins.py · core/evaluator.py · core/calculus.py
- Come in fase 3: `BUILTINS`, `evaluate`, `Env(samples, globals)`,
  `SAMPLED_NAMES`, `expect_number` (numeri `(S,)`, liste `(k, S)`, punti tuple).

### core/classify.py
- `LineKind`, `ClassResult(kind, plot_as, inequality, slider)`, `classify(node,
  defined)`, `free_names(node)`; fase 6: una riga con `Restrict` in testa è
  classificata dal nodo interno (curva `{y>0}` → IMPLICIT, confronto → INEQUALITY).

### core/workspace.py
- `Workspace`: `set_line`, `remove_line`, `set_order`, `set_number`,
  `update() -> set[int]`, `info(id)`, `value(id, samples=None)`,
  `plot_value(id, samples)`, `order()`, `symbols`,
  `value_node(id) -> Node | None`, `params(id) -> tuple[str, ...]`;
  `LineInfo(id, text, kind, node, error, missing, depends_on, result, slider)`.

### core/document.py
- `LineStyle(color, width, opacity, dash, visible, point_shape, point_join,
  point_fill)`; `ExpressionItem(id, text, style, slider, t_min, t_max, label)`;
  `View2DState`, `Document` invariati.

### sampling/adaptive.py · explicit · parametric · triangulate (fase 5, nessun Qt)
- `refine(f, t0, sx, sy, *, extend=None, param_is_x=True, cancel=None) ->
  (segs (n,2,2) float64 mondo, groups (n,) int32, t (m,))`: raffina solo gli
  intervalli "cattivi"; `cancel()` solleva `SamplingCancelled`. Costanti:
  `PX_PER_SAMPLE=2`, `MARGIN_PX=2`, `MAX_LEVELS=8`, `MAX_SAMPLES=200_000`.
- `sample_explicit_y(f, x_lo, x_hi, sx, sy, ymin, ymax, anchors=(), cancel=None)`
  e `sample_explicit_x(...)` simmetrico; `anchors` = discontinuità note.
- `sample_parametric(fx, gy, t_lo, t_hi, sx, sy, cancel=None)`,
  `sample_polar(rf, ...)`, `polar_period(rf, samples=64)`, `INITIAL_SAMPLES=512`;
  `triangulate_polygon(vertices) -> (m,3) int32`, `MAX_VERTICES = 2000`.

### sampling/implicit.py (fase 6, nessun Qt)
- `sample_implicit(F, xmin, ymin, xmax, ymax, sx, sy, *, target_px, cancel=None)
  -> (segs (n,2,2) f64 mondo, groups (n,) int32, points (p,2) f64,
  status)` con `status` = "ok" | "identity" | "undefined": `F(xs, ys)` =
  sinistro−destro (NaN = non definito); griglia 8px ancorata + margine, 3
  livelli, valuta solo i vertici nuovi; casi degeneri senza cambio di segno
  (`(x-y)^2=0`) con Gauss-Newton, i punti isolati finiscono in `points`.
  Costanti: `CELL_PX0=8`, `FINAL_CELL_PX=1`, `DRAG_CELL_PX=2`,
  `MAX_FINAL_CELLS=400_000`, `MAX_GRID_POINTS=12_000_000`.

### sampling/regions.py (fase 6, nessun Qt)
- `bands(segs, groups, axis, edge) -> (m,3,2)` triangoli curva→bordo vista
  (disequazioni esplicite; `axis=1` per bande in y).
- `mask_grid(cond, cx, cy, sx, sy, width_px, height_px) -> uint8 (h,w)*255`
  valutata nei centri di celle 2px (riga 0 = in alto).
- `clip_segments(segs, groups, cond, steps=10)`: toglie i segmenti falsi,
  bisezione vettoriale per quelli che attraversano (restrizioni `{...}`).
- `border_keep(segs, cond, F, sx, sy, offset_px=1.5)`: tiene i tratti di
  bordo con la regione adiacente da almeno un lato.

### render/fill2d.py (fase 6)
- `RegionSpec(tri (m,3,2) f64 | None, mask uint8 | None, snap, color,
  opacity=0.25)`; `snap = (cx, cy, sx, sy, width_px, height_px)` = vista al
  momento del campionamento della maschera.
- `RegionRenderer`: `begin_frame()`, `create_mask_texture(w,h)`, `draw_mask
  (pass, texture, base, slope, color)`: quad a tutto schermo che campiona la
  maschera r8unorm (lineare, alpha premoltiplicato);
  `mask_uv_transform(snap, cx, cy, sx, sy, width_px, height_px) -> (base,
  slope)`: la maschera segue pan/zoom senza ricostruirla.

### render/lines2d · composite2d · view2d · points2d (invariati dalla fase 5)
- `LineRenderer`, `CurveSpec`, `Composite2D`, `View2D`, `PointRenderer`, `FillRenderer`, `PointSpec` come prima.

### ui/compute.py (collante worker)
- `CurveResult(segs, groups, t)`, `PointResult(points)`, `ImplicitResult(segs,
  groups, points, status)`, `RegionResult(tri, mask, snap, borders:
  list[(segs, groups, strict)], status)`, `Job(id, seq, compute)`,
  `TraceInfo(kind, var, world)`, `Built(job, trace)`; `build_job(ws, item,
  info, seq, view, coarse=False)`, `view = (xmin, ymin, xmax, ymax, sx, sy)`.
- `ComputeWorker(QThread)`: `result_ready(int id, int seq, object)`,
  `submit(job)` (scarta i vecchi), `forget(id)`, `stop()`; non tocca Qt.

### ui/ (fasi 5–6)
- `Canvas2D`: + `set_regions(list[RegionSpec])`, disegnate in un pass
  separato con `load` fra griglia e curve; texture maschera cachate per riga
  (`write_texture` con `bytes_per_row` reale, senza allineamento a 256).
  Fase 5 invariata: punti, maniglie, trace, priorità del puntatore.
- `Controller`: `DRAWABLE` += IMPLICIT, INEQUALITY; celle 2px durante il
  trascinamento, 1px dopo `FINE_DELAY_MS=180`; punti degeneri = puntini
  raggio 2.5px; bordi `<`/`>` tratteggiati, `<=`/`>=` continui; stato
  "sempre vera" / "non definita" accanto alla riga (info, non errori).

## Decisioni

- Fase 1–4: invariate. Branch `fase-6` creato da `fase-5` (perché `fase-4` e
  `fase-5` non erano ancora in `main`).
- Implicite: invece di un quadtree reale, una griglia fitta float64 per
  livello (8px→2px→1px): valuta solo i vertici nuovi delle celle selezionate
  ma resta tutto vettoriale; il tetto ferma il raffinamento a `4*celle >
  MAX_FINAL_CELLS` (il piano: "celle più grandi").
- Rifiuto dei poli: se |F| nel punto trovato supera min(|F|) degli estremi il
  salto è di un polo, non uno zero (`1/x = y`): segmento scartato.
- Gruppi marching squares per componenti connesse (`scipy.ndimage.label`,
  8-connettività, `argsort` stabile): ogni gruppo è un blocco contiguo, come
  richiede il tratteggio.
- Identità `x = x` → "sempre vera" accanto alla riga, nulla disegnato; F
  ovunque indefinito → "non definita". Mai errori.
- Disequazioni esplicite: strisce curva→bordo (economiche, esatte); forma
  generale e catene con maschera 2px; con restrizione `{...}` sempre maschera.
  La maschera è uno snapshot della vista: si sposta con la geometria via
  uniform `base/slope` finché non viene sostituita.
- Valutazione a chunk (`_EVAL_CHUNK = 1_000_000`, `Env` nuovo per chunk): il
  `MAX_OPS` di `Env` abortirebbe le maschere su schermi grandi. Cancellazione
  verificata fra i livelli (coarse/fine).
- Righe IMPLICIT/INEQUALITY: `build_job` usa `info.node`, non `value_node`
  (che per le definizioni sfila il sinistro di ogni `Equation`).
- Sinistro con funzione riservata (`sin(x y)=cos(x)`): relazione, non
  definizione. Gauss-Newton a 12 passi (non 5: a radice doppia la distanza
  dimezza a ogni passo).

## Problemi noti

- Nessun salvataggio su file: `to_dict`/`from_dict` pronti, manca il menu.
- Opzioni punto nella barra della riga, non nel popup stile.
- Trace/maniglie: solo la prima riga di una famiglia; liste non trascinabili.
- `triangulate_polygon`: O(n²·n) nel peggiore dei casi (2000 vertici).
- Zoom estremo: sopra ~1e13 la conversione float32 dei pixel perde dettaglio.
- `controller.py` 977, `canvas2d.py` 707, `compute.py` 626 righe: da dividere.
- Implicite: possibili sottili crepe ai confini fra celle di livelli diversi
  (mitiga la dilatazione); le griglie per livello allocano l'intero dominio.
- Le strisce delle esplicite restano ancorate al bordo vecchio fino al
  ricampionamento.
- Disequazione senza zona vera: nulla disegnato, nessun messaggio.
- `Piecewise` dentro la F di un'implicita può interferire con `{...}`.
- I tasti freccia dentro l'editor cambiano sempre riga (fase 13).
