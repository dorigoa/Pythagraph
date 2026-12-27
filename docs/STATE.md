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

## Interfacce pubbliche

### core/errors.py
- `MathError(message, start=None, end=None)`; per nomi sconosciuti l'errore ha
  anche l'attributo `missing: list[str]`.

### core/lexer.py · core/parser.py · core/printer.py · core/names.py · core/ast.py
- Come in fase 2: `tokenize`, `parse(text) -> Node`, `to_text`, insiemi di nomi,
  nodi dataclass frozen con `walk` / `transform`.

### core/values.py · core/builtins.py · core/evaluator.py · core/calculus.py
- Come in fase 3 (numeri `(S,)`, liste `(n, S)`, punti tuple, colori tuple;
  `BUILTINS`; `evaluate`; `Env`; `SAMPLED_NAMES`; `central_derivative`,
  `gauss_integral` provvisori).

### core/classify.py
- `LineKind`, `ClassResult(kind, plot_as, inequality, slider)`,
  `classify(node, defined)`, `free_names(node)`.

### core/workspace.py
- `Workspace`: `set_line`, `remove_line`, `set_order`, `set_number`,
  `update() -> set[int]`, `info(id) -> LineInfo | None`,
  `value(id, samples=None)`, `plot_value(id, samples) -> Value` (valore
  campionato: per una `FUNCTION_DEF` valuta il corpo con il parametro
  nell'ambiente dei campioni), `order()`, `symbols`.
- `LineInfo(id, text, kind, node, error, missing, depends_on, result, slider)`.

### core/document.py (fase 4, nessun Qt)
- `LineStyle(color "#rrggbb", width=2.5, opacity=1.0, dash="solid"|"dashed"|
  "dotted", visible=True)`; `SliderSpec(min=-10, max=10, step=None, playing,
  mode="bounce"|"loop"|"once", speed=1.0)`; `ExpressionItem(id, text, style,
  slider)`; `Item = ExpressionItem` (unione: nuovi tipi = nuove dataclass con
  `id`; tutto il resto lavora su `id`).
- `View2DState(cx, cy, sx, sy)`; `Document(items, view2d, next_id)` con
  `add_expression`, `item`, `remove`, `index`, `ids`, `move`,
  `to_dict`/`from_dict`.

### sampling/explicit.py (fase 4)
- `sample_uniform_y(f, x_lo, x_hi, n)` e `sample_uniform_x(f, y_lo, y_hi, n)`:
  `f` riceve i campioni uniformi e restituisce `(S,)` o `(k, S)`; restituisce
  `(segs (n,2,2) float64 in coordinate mondo, groups (n,) int32)`; segmenti
  consecutivi con lo stesso gruppo formano una polilinea; segmento scartato
  se un estremo è NaN/inf. Costanti `SAMPLES_PER_PX = 2`, `MARGIN_PX = 2`.

### render/ (aggiornamenti fase 4)
- `LineRenderer.draw(pass, segs, color, width_px, arc=None, dash_on=0,
  dash_off=0)`: `arc` è la lunghezza d'arco cumulata in pixel `(n, 2)` float32;
  il frammento taglia i tratteggi con `mod(s, dash_on+dash_off)`.
- `CurveSpec(segs, groups, color rgb, width_px, opacity, dash_on, dash_off)`
  in `render/lines2d.py` (coordinate mondo float64).
- `Composite2D(device, fmt)` in `render/composite2d.py`: texture offscreen
  canvas-size; `begin_frame`, `ensure_size`, `begin_pass(encoder)` (pass
  offscreen trasparente), `blit(pass, opacity)` (quad a schermo intero premoltiplicato).
- `View2D.world_to_px/px_to_world/bounds` invariati.

### ui/ (fase 4)
- `Canvas2D`: segnale `view_changed` (pan, zoom, resize, reset),
  `set_curves(list[CurveSpec])`; disegno: conversione in pixel float64, taglio
  dei segmenti oltre 1 schermo fuori vista, poi float32; pass separati perché
  i render pass wgpu non si possono annidare.
- `ExpressionPanel` (segnali con id di riga), `ExpressionRow` (interfaccia
  `FormulaEditor` per l'editor: `text`, `set_text`, `focus_end`, segnali
  `changed`, `enter`, `backspace_empty`, `move_up`, `move_down`; fase 13
  sostituisce l'implementazione), `SliderRow`, `StylePopup`,
  `PALETTE` (8 colori Okabe-Ito adattati).
- `Controller(document, workspace, panel, canvas)`: `start()` avvia;
  digitazione aggiornata dopo 60 ms, slider al massimo un ridisegno per
  fotogramma, riproduzione con un solo `QTimer` a passo temporale.

## Decisioni

- Fase 1–3: invariate (parser a discesa; NaN vince, `inf`→NaN; potenze
  negative frazionarie; cicli Tarjan; `CallOrMul` risolto in `update()`;
  slider = override del lato destro senza parsing).
- Fase 4: `plot_value` aggiunto a `Workspace` perché `value()` su una
  `FUNCTION_DEF` restituisce il valore funzione, non il corpo valutato.
- Famiglie da liste: una riga produce k polilinee (gruppi); i tratteggi
  ripartono a ogni polilinea perché l'arco cumulato riparte a inizio gruppo.
- Opacità < 1: curva disegnata opaca in texture offscreen poi composta; le
  curve semitrasparenti sono disegnate dopo tutte le opache (z-order tra
  opache e trasparenti approssimato).
- Slider: il trascinamento aggiorna il testo della riga e chiama
  `Workspace.set_number` (niente parsing); se il valore esce dai limiti, i
  limiti si allargano. Cifre decimali: da `step` o da corsa/1000.
- Riproduzione: un solo `QTimer` (16 ms) per tutti gli slider, passo da
  `tempo trascorso × velocità`, corsa completa in 3 s a velocità 1.
- Riordino: `QDrag` con mime proprietario; le righe accettano il rilascio
  (indicatore sopra/sotto), lo spazio vuoto sotto le riga accoda.
- I passi di rendering del canvas sono sequenziali (clear+griglia, poi un
  pass di "load" per ogni curva) perché wgpu non ammette pass annidati.

## Problemi noti

- Nessun salvataggio su file: `to_dict`/`from_dict` pronti, manca il menu.
- I render pass per singola curva (necessari ai semitrasparenti) costano un
  poco quando le curve sono molte: si potrà raggruppare le opache.
- Zoom estremo: sopra ~1e13 la conversione in float32 dei pixel perde
  dettaglio; il taglio a 1 schermo mitizza.
- Slider con passi non binari: la posizione interna è 0..divisions, il
  valore ricreato può discostare dall'ultimo decimale.
- Trascinamento riga: l'anteprima è uno screenshot statico (nessun indicatore
  animato); su touch la pressione lunga apre lo stile ma non il riordino.
- `calculus.py` provvisorio; disuguaglianze non esplicite e tipi oltre le
  curve (parametriche, polari, implicite, punti) mostrano "tipo non ancora
  disegnato".
- I tasti freccia dentro l'editor cambiano sempre riga (niente navigazione
  intra-riga finché l'editor non cresce, fase 13).
