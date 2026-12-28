# Stato del progetto

## Fasi completate

- Fase 1: progetto impacchettato (`src/`), finestra con pannello e piano
  cartesiano 2D: griglia, assi, etichette, trascinamento, zoom, vista iniziale.
- Fase 2: linguaggio matematico in `core/`: lexer con posizioni, parser a
  discesa ricorsiva, AST, nomi riservati, printer AST→testo.
- Fase 3: valutazione numerica vettoriale su NumPy, workspace con simboli,
  dipendenze, cache, e classificazione di ogni riga.
- Fase 4: pannello espressioni (righe trascinabili, pastiglia stile, slider),
  documento salvabile in `core/document.py`, controller, campionamento
  uniforme e disegno curve (tratteggi, opacità) su GPU.
- Fase 5: campionamento adattivo per livelli in `sampling/adaptive.py`, curve
  parametriche e polari, punti (forme instanziate, linee di congiunzione,
  riempimento poligono, etichette), punti trascinabili, trace sulla curva,
  calcolo in un thread di lavoro con snapshot per riga.

## Interfacce pubbliche

### core/errors.py · lexer · parser · printer · names · ast
- `MathError(message, start=None, end=None)` (+ `missing: list[str]` per nomi
  sconosciuti); fase 2 invariata: `tokenize`, `parse(text) -> Node`, `to_text`,
  insiemi di nomi, nodi dataclass frozen con `walk` / `transform`.

### core/values.py · core/builtins.py · core/evaluator.py · core/calculus.py
- Come in fase 3 (numeri `(S,)`, liste `(k, S)`, punti tuple, colori tuple;
  `BUILTINS`; `evaluate`; `Env(samples, globals)`; `SAMPLED_NAMES`; `expect_number`).

### core/classify.py
- `LineKind`, `ClassResult(kind, plot_as, inequality, slider)`,
  `classify(node, defined)`, `free_names(node)`.

### core/workspace.py
- `Workspace`: `set_line`, `remove_line`, `set_order`, `set_number`,
  `update() -> set[int]`, `info(id)`, `value(id, samples=None)`,
  `plot_value(id, samples)`, `order()`, `symbols`; fase 5:
  `value_node(id) -> Node | None` (nodo con l'override dello slider già
  applicato) e `params(id) -> tuple[str, ...]`.
- `LineInfo(id, text, kind, node, error, missing, depends_on, result, slider)`.

### core/document.py
- `LineStyle(color, width, opacity, dash, visible)` + fase 5: `point_shape`
  ("circle"|"ring"|"cross"|"square"|"diamond"), `point_join`, `point_fill`.
- `ExpressionItem(id, text, style, slider)` + fase 5: `t_min`, `t_max`
  (testi di espressione; `None` = default) e `label` (con segnaposto
  `${nome}`).
- `View2DState`, `Document` invariati.

### sampling/adaptive.py (fase 5, nessun Qt)
- `refine(f, t0, sx, sy, *, extend=None, param_is_x=True, cancel=None) ->
  (segs (n,2,2) float64 mondo, groups (n,) int32, t (m,))`: `f(t) -> (k,2,S)`;
  `t0` griglia ancorata (mutabile, estesa in place). Livelli vettoriali: a
  ogni livello vengono raffinati solo gli intervalli "cattivi" (distanza
  corda/pixel > `FLAT_TOL_PX` o cambio di definizione). `cancel()` solleva
  `SamplingCancelled`. Costanti: `PX_PER_SAMPLE=2`, `MARGIN_PX=2`,
  `MAX_LEVELS=8`, `MAX_SAMPLES=200_000`, `EDGE_BISECTIONS=20`.
- Il motore classifica salti/asintoti/pendenze ripide con sonde ai quarti;
  ai bordi definito/non definito fa 20 bisezioni vettoriali sul parametro
  (`sqrt(x)` tocca lo 0); asintoti prolungati fino al bordo vista (`extend =
  (asse, lo, hi)`); intervalli ancora attivi al livello massimo diventano
  bande verticali per colonna di pixel (oscillazione).

### sampling/explicit.py (fase 5)
- `sample_explicit_y(f, x_lo, x_hi, sx, sy, ymin, ymax, anchors=(), cancel=None)`
  e `sample_explicit_x(...)` simmetrico; `anchors` = discontinuità note da
  mettere in griglia. Ritorno come fase 4.

### sampling/parametric.py (fase 5)
- `sample_parametric(fx, gy, t_lo, t_hi, sx, sy, cancel=None)`;
  `sample_polar(rf, ...)` -> `(x, y) = (r cosθ, r sinθ)`;
  `polar_period(rf, samples=64) -> 2π | 4π | None`. `INITIAL_SAMPLES=512`.

### sampling/triangulate.py (fase 5)
- `triangulate_polygon(vertices (n,2) float64) -> (m,3) int32` (orecchie, CCW
  forzato; se non trova un orecchio tiene il parziale), `MAX_VERTICES = 2000`.

### render/points2d.py (fase 5)
- `SHAPES`, `shape_id(name)`; `PointSpec(points (n,2) mondo f64, shape,
  color rgb, opacity, radius_px=4, tri (m,3) int32|None, join CurveSpec|None)`.
- `PointRenderer.draw(pass, centers_px f32 (n,2), shape int, color rgba,
  radius_px)`: triangoli instanziati, SDF per forma, bordi morbidi, alpha
  premoltiplicato. `FillRenderer.draw(pass, tri_px (m*3,2) f32, color rgba)`.

### render/lines2d · composite2d · view2d (invariati dalla fase 4)
- `LineRenderer.draw`, `CurveSpec`, `Composite2D`, `View2D` come prima.

### ui/compute.py (fase 5, collante worker)
- `CurveResult(segs, groups, t)`, `PointResult(points)`,
  `Job(id, seq, compute)`, `TraceInfo(kind, var, world)`, `Built(job, trace)`;
  `build_job(ws, item, info, seq, view) -> Job` con
  `view = (xmin, ymin, xmax, ymax, sx, sy)`; `constant_bounds(node, var)`.
- `ComputeWorker(QThread)`: segnale `result_ready(int id, int seq, object)`;
  `submit(job)` (scarta i job vecchi della stessa riga), `forget(id)`,
  `stop()` (annulla e `wait(1000)`). Il thread non tocca `Workspace` né Qt.

### ui/ (fase 5)
- `Canvas2D`: + `set_points(list[PointSpec])`, `set_point_labels`,
  `set_handles(list[Handle])`, `set_trace(px|None, py, text)`; segnali
  `handle_grabbed/moved/released`; callback impostati dal controller:
  `press_fn`, `trace_fn`, `trace_end_fn`. Priorità puntatore: maniglia
  (raggio `GRAB_PX=12` px logici) > pressione lunga trace (`HOLD_MS=350`) >
  pan. `Handle(key, x, y)` in coordinate mondo.
- `ExpressionRow`/`ExpressionPanel`: + segnali `t_range_changed`,
  `label_changed`, `point_options_changed` e metodo `set_options(...,
  t_hint=("0","1"))` (hint nei campi vuoti, mai inviato).
- `Controller`: `DRAWABLE` ora include PARAMETRIC, POLAR, POINT,
  FUNCTION_DEF; `start()` avvia il `ComputeWorker` (arresto su
  `aboutToQuit`); geometrie vecchie ridisegnate ritrasformate durante pan/zoom,
  ricampionamento dopo `VIEW_DEBOUNCE_MS=60`; maniglie per righe POINT a
  punto singolo con coordinate letterali o slider; trace ricalcolato con la
  funzione (mai interpolato).

## Decisioni

- Fase 1–4: invariate.
- Branch `fase-5` creato da `fase-4` perché `fase-4` non era ancora in `main`.
- Il motore adattivo decide in pixel (sx, sy = mondo/px) ma restituisce mondo
  float64: pan/zoom ridisegna la geometria vecchia ritrasformandola.
- Bisezione dei bordi sul PARAMETRO, non sulle coordinate mondo: funziona
  uguale per parametriche e polari.
- Segmenti aggiuntivi (bordi, prolungamenti, bande) ricevono un gruppo id
  proprio contiguo: i tratteggi ripartono lì.
- Snapshot per riga: variabili numero/valore inlineate nell'AST (punto fisso
  con `transform`, max 6 passaggi, tetto `MAX_INLINE_NODES`); funzioni utente
  come `Value` nel globals snapshot (se citano variabili campionate: riga saltata).
- `STEP_FRACTION = 0.3` (non 0.5) per distinguere salto da pendenza ripida:
  con 0.5 `atan(1000x)` sembrava un gradino. Euristica documentata nel codice.
- Polare senza `t_max`: il periodo (2π/4π) è verificato su 64 campioni; se
  nulla torna, si disegna `0..12π`.
- Trace: per parametriche/polari si cerca il punto più vicino sulla griglia
  cached e si usa il suo `t`, poi la coordinata è ricalcolata con la funzione.
- Intervalli completamente indefiniti da entrambi i lati non vengono più
  raffinati (il bordo vive nell'intervallo misto vicino): evita lavoro
  enorme su `sqrt(x)` fuori dominio.

## Problemi noti

- Nessun salvataggio su file: `to_dict`/`from_dict` pronti, manca il menu.
- Le opzioni punto (forma, congiungi, riempi) sono nella barra della riga,
  non nel popup stile.
- Trace e maniglie: solo la prima riga di una famiglia; le liste di punti
  non sono trascinabili (solo il punto singolo).
- `triangulate_polygon` nel peggiore dei casi è O(n²·n): 2000 vertici
  auto-intersecati possono rallentare il worker.
- Famiglie k > 1 condividono un solo budget di 200k campioni.
- Zoom estremo: sopra ~1e13 la conversione float32 dei pixel perde dettaglio.
- `controller.py` (858 righe) e `canvas2d.py` (627) sopra i 500: da
  dividere (trace/maniglie fuori dal canvas) se crescono ancora.
- I tasti freccia dentro l'editor cambiano sempre riga (fase 13).
