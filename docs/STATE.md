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
- Fase 5: campionamento adattivo, parametriche e polari, punti, maniglie,
  trace, calcolo in thread con snapshot per riga.
- Fase 6: implicite (marching squares + regula falsi + Gauss-Newton) e
  disequazioni (strisce, maschera r8unorm, `{...}`).
- Fase 7: tabelle, regressioni con R²/RMSE e residui; istogrammi/
  dotplot/boxplot, distribuzioni `.pdf`/`.cdf`, `random(dist, n)`.
- Fase 8: documenti `.pygraph` (salva/apri/recenti/autosave/recupero),
  annulla/ripeti a istantanee, esportazione PNG/SVG/CSV/appunti,
  impostazioni del grafico (limiti, passi, π, log, polare, unità angoli,
  tema chiaro/scuro, scale testo/spessore).

## Interfacce pubbliche (solo le aggiunte della fase 8)

### core/document.py
- `GraphSettings` (dataclass, dentro `Document`): `show_grid`, `show_numbers`,
  `show_axes`, `show_arrows`, `x_label`, `y_label`, `x_min/x_max/y_min/y_max`
  (testi di espressione, vuoti = automatici), `same_scale`, `lock_view`,
  `step_x/step_y` (testi, vuoti = automatico), `log_x`, `log_y`, `polar`,
  `polar_deg`, `angle_unit` ("rad"|"deg"), `text_scale`, `width_scale`.
- `Document`: + `settings: GraphSettings`, `reserved: dict` (chiavi JSON
  sconosciute da riscrivere), `item_extras: dict[id, dict]`, `foreign_items:
  list[dict]`; `adopt(other)` copia i dati in posto (usata da undo/apri).

### core/serialize.py (nessun Qt)
- `FORMAT`, `VERSION=1`, `SUFFIX=".pygraph"`, `FILE_FILTER`,
  `SerializeError(message)`; `dump_payload(doc)`, `dump_text(doc,
  autosave_of=None)`, `save(doc, path, autosave_of=None)` (atomico:
  `mkstemp` stessa cartella + `os.replace`), `apply_payload(payload, doc) ->
  str|None` (avviso versione), `load(path) -> (Document, avviso)`,
  `autosave_of(payload)`. NaN/inf → `null`; numeri = `repr` Python.

### core/builtins.py
- `set_angle_unit("rad"|"deg")` (globale, letto a ogni chiamata) e
  `angle_scale()` → radianti per unità utente; trig e archinverse avvolte.

### render/view2d.py
- `to_axis(value, log)` / `from_axis(value, log)`; `View2D`: + `log_x`,
  `log_y`, `set_log(a, b)`, `axis_cx()/axis_cy()`, `clone_size(w, h)`,
  `set_window(xmin, xmax, ymin, ymax)`, `force_same_scale()`; pan/zoom/
  conversioni in spazio-asse (log10).

### render/grid2d.py
- `log_major/log_minor/log_label`, `pi_fraction(value) -> Fraction|None`,
  `pi_label(value)`.

### render/scene2d.py (nessun Qt)
- `SceneOptions`, `Label(x, y, text, halign, valign, kind)`, costanti
  LEFT/CENTER/RIGHT, TOP/MIDDLE/BOTTOM, `KIND_POINT/KIND_TRACE`;
  `build_scene(view, ratio, opts, extra_labels=None) -> Scene(minor, major,
  axes, labels)` — griglia cartesiana/polare, log, passi manuali con π,
  frecce, etichette.

### ui/
- `theme.py`: `LIGHT/DARK/SYSTEM`, `system_is_dark(app)`, `apply_theme(app,
  mode) -> bool (dark)`, `lighten_hex(color, amount=0.22)`.
- `history.py`: `History` (`MAX_STEPS=200`, `GROUP_SECONDS=1.0`), `before(doc,
  key=None)`, `end_group()`, `undo(doc)/redo(doc) -> Document|None`,
  `can_undo/can_redo/clear`.
- `canvas2d.py`: `set_dark`, `set_display_options(options, text_scale,
  width_scale, same_scale, lock_view)`, `apply_view(cx, cy, sx, sy)`,
  `render_offscreen(width_px, height_px, ratio, transparent) -> QImage`,
  `theme_colors()`, proprietà `text_scale`, `width_scale`, attributo
  `options: SceneOptions`.
- `controller.py`: segnali + `document_modified`; `undo()/redo()`,
  `apply_settings()`, `sync_settings()`, `update_settings(settings)`,
  `load_document(doc)`, `new_document()`, `capture_view()`, `set_dark(dark)`,
  `export_data()`, `export_targets()`, `csv_text(target)`.
- `export.py`: `export_png(canvas, parent)`, `export_svg(canvas, controller,
  parent)`, `copy_image(canvas)`, `export_csv(controller, parent, base)`,
  `build_svg(canvas, controller)`.
- `settings_dialog.py`: `SettingsDialog(settings, parent)` → `settings()`.
- `compute.build_job(..., axes=(log_x, log_y), angle_scale=...)`;
  sampling: `sample_explicit_y/x(..., log_x, log_y)`,
  `sample_parametric(..., log_x, log_y)`, `sample_polar(..., angle_scale,
  log_x, log_y)`, `polar_period(rf, samples=64, angle_scale=1.0)`,
  `mask_grid(..., log_x, log_y)`.

## Decisioni

- Branch `fase-8` creato da `fase-7` (`main` è ferma alla fase 3).
- Spazio-asse = coordinate log10 quando l'asse è log: `View2D` converte,
  i sampler ricevono bordi/àncore in spazio-asse (passi uniformi = uniformi
  in pixel), la funzione è valutata in mondo e l'output convertito in log;
  coordinate non positive → NaN (regioni vuote). Il trace resta in mondo.
- Gli snap delle maschere (disequazioni) sono salvati in spazio-asse; il
  canvas passa `view.axis_cx()/axis_cy()` alla trasformativa della maschera.
- Undo a istantanee (deepcopy del documento) con raggruppamento per
  (chiave-operazione, 1 s): digitazione stessa riga, trascinamento slider o
  punto (passo unico: `sliderPressed`/`sliderReleased`, maniglia
  grabbed/released); l'animazione slider non chiama `before()`; la vista non
  è nella cronologia. `Ctrl+Z` dell'app vince sugli editor (scorciatoia a
  livello finestra + undo interno disattivato nei widget).
- File: elementi con `type` esplicito; chiavi ignote → `reserved`, campi
  ignoti → `item_extras`, tipi sconosciuti → `foreign_items` (accodati al
  riscrittura). L'`autosave` è una chiave `{"path": ...}` scartata in lettura.
- Recupero: il file di autosave viene cancellato alla chiusura pulita; se
  esiste all'avvio si propone il ripristino (CLAUDE: niente test, solo
  rilevazione da file residuo).
- Tema: palette Fusion; i colori curva sono schiariti solo in
  visualizzazione (`Controller._color`), il documento tiene l'hex originale.
  Tema e geometria finestra in `QSettings`, impostazioni grafiche nel
  documento.
- PNG: readback wgpu 0.33 `map_sync("READ")/read_mapped()/unmap()`,
  `bytes_per_row` multiplo di 256, limiti a `max_texture_dimension_2d`;
  etichette QPainter sull'immagine letta dalla GPU.
- SVG: `path` per le curve, triangoli delle disequazioni come `path` di
  triangoli, maschere incorporate come PNG base64 `<image>`; l'export usa
  la vista corrente.

## Problemi noti

- `controller.py` ~1650 righe, `compute.py` ~900, `canvas2d.py` ~770: da
  dividere in una fase successiva.
- SVG: le maschera incorporata è posizionata con lo snap della vista al
  campionamento; se la vista è cambiata senza ricampionamento la regione
  può essere spostata rispetto allo schermo.
- Etichette dei punti e trace non finiscono nell'SVG (overlay, non scena).
- Limiti manuali non validi: ignorati in silenzio (la casella resta nel file).
- Scala log: zeri/poli sulle frontiere log producono segmenti lunghi; le
  potenze di 10 oltre 1e±280 non sono rappresentabili (LOG_FLOOR).
- Il passo griglia in π vale solo su assi lineari; griglia polare con assi
  log non disponibile (la polare sostituisce la griglia solo lineare).
- L'avviso "versione più recente" confronta solo il numero intero `version`.
- Nessun test automatico (regola del progetto): tutto da provare a mano.
