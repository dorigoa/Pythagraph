# Stato del progetto

## Fasi completate

- Fase 1: pacchetto `src/`, finestra, pannello e piano cartesiano 2D.
- Fase 2: `core/`: lexer con posizioni, parser, AST, nomi riservati, printer.
- Fase 3: valutazione vettoriale NumPy, workspace, cache, classificazione.
- Fase 4: pannello espressioni, `core/document.py`, disegno curve.
- Fase 5: campionamento adattivo, parametriche/polari, punti, maniglie,
  trace, calcolo in thread.
- Fase 6: implicite (marching squares + regula falsi), disequazioni.
- Fase 7: tabelle, regressioni R²/RMSE, istogrammi/dotplot/boxplot,
  distribuzioni, `random(dist, n)`.
- Fase 8: `.pygraph`, undo/redo, export PNG/SVG/CSV/appunti, tema.
- Fase 9: derivate simboliche, integrali Gauss-Kronrod, punti notevoli.
- Fase 10: spazio 3D: telecamera orbitale, superfici, parametriche `u,v`,
  curve 3D, punti 3D, segmenti, maglia OKLab, modalità 2D/3D.
- Fase 11: implicite 3D (marching tetrahedra), disequazioni 3D, WBOIT,
  `sphere`/`triangle`, cilindriche/sferiche, restrizioni `{...}`, piano
  di sezione, export STL.
- Fase 12a: AST→WGSL in `codegen/`, controllo in `render/shader_check.py`,
  menu Aiuto → «Calcolo della riga…».
- Fase 12b: disequazioni 2D colmate per pixel (`render/fill2d`), menu
  Impostazioni → «Accelerazione del calcolo».
- Fase 12c: griglie su GPU (`render/compute.py`, `ui/gpu_bridge.py`),
  «Calcolo della riga…» con scarto GPU/CPU.
- Fase 13a: `core/latex_out.py`, `core/latex_lexer.py`+`latex_in.py`,
  finestra «Formula in LaTeX…» (solo verifica).
- Fase 13b: pannello visuale: `QWebEngineView` + MathLive 0.111.4
  vendored, schema `pythagraph://`, ponte QWebChannel con revisioni,
  formule incomplete, `--present bitmap`.
- Fase 13c: pannello visuale completo e predefinito: slider, opzioni,
  stile (`StylePopup` Qt), riordino, tabelle virtualizzate, tastiera;
  `core/slider_math.py` e `core/table_ops.py` condivisi.
- Fase 14a: oggetti geometrici come righe: `KIND_GEOMETRY`,
  `core/geometry.py` (oggetti, costruzioni, misure, trasformazioni,
  intersezioni), `LineKind.GEOMETRY`, disegno diretto nel controller.

## Interfacce pubbliche (principali; fase 14a in cima)

### core/values.py
- `KIND_GEOMETRY`; `GeometrySpec(shape, coords, extra)` immutabile:
  `segment`/`line`/`ray`/`vector` → `(x1, y1, x2, y2)`; `circle` →
  `(cx, cy)` + `extra=(r,)`; `arc` (da P a R per Q) →
  `(px, py, qx, qy, rx, ry, cx, cy)` + `extra=(r,)`; `polygon` →
  `(xs, ys)` (unica geometria a lista). Ogni `NaN` = oggetto non
  definito. `geometry(shape, coords, extra) -> Value`,
  `expect_geometry(v)`. `sample_count`/`combine`/`divide`/`power` su un
  oggetto danno `MathError`.

### core/geometry.py
- `GEOMETRY_FNS: dict[str, BuiltinFn]` registrato in `BUILTINS` (dalla
  fine di `builtins.py`; sovrascrive `segment`, `vector`, `midpoint`,
  `length`). `LINE_LIKE`, `CIRCLE_LIKE`, `INTERSECTABLE`, `_TOL = 1e-12`
  (tangenza/degenerazione, relative alla scala). Gli errori sono
  `MathError`; un solo numero `NaN` rende `NaN` tutto l'oggetto
  (`values.geometry`). `arc_angles(spec)` -> (inizio, ampiezza, raggio).
  `_one`: durante il campionamento un letterale arriva ripetuto; valori
  diversi tra loro = l'oggetto dipende da `x`, errore.

### core/names.py, core/classify.py, core/workspace.py
- `GEOMETRY_NAMES` (nome nuovo per lexer/LaTeX/MathLive): oggetti
  `segment vector line ray circle arc polygon`, costruzioni `midpoint
  parallel perpendicular bisector intersection glider`, misure `angle
  perimeter area radius slope` (numeri, restano valori), trasformazioni
  `translate rotate reflect dilate`.
- `LineKind.GEOMETRY`: RHS (o riga intera) = chiamata a un nome di
  `GEOMETRY_NAMES`. `Workspace.geometry(id)`: il valore se è un oggetto;
  per `angle(P, V, Q)` i tre punti in lista (il disegno arriva dopo).

### sampling/geometry.py
- `geometry_segments(spec, bounds) -> (segs (n,2,2), groups)`:
  segmenti/lati così come sono (poligoni chiusi), rette e semirette
  tagliate ai `bounds` (float64), circonferenze e archi a 256 segmenti.
  `ARC_SEGMENTS = 256`.

### ui/controller.py, ui/compute3d.py, ui/strings.py
- `DRAWABLE` include `GEOMETRY` e `SEGMENT_3D`; `_GEOMETRY_KINDS`:
  `_resample` calcola quelle righe nel thread dell'interfaccia con `ws.value` (come
  `STAT_PLOT`): `_geometry_payload` → `CurveResult` (oggetti) o
  `PointResult` (punti, senza maniglia); `_geometry_text`: coordinate,
  niente, «non definito». `_is_geometry(info)`: anche `c = f((1,2))` se
  il valore è un oggetto. `Workspace.clear_values()` quando cambia
  l'unità degli angoli. `strings.ROW_GEOMETRY_UNDEFINED`,
  `ROW_GEOMETRY_3D` («si disegna solo nel piano»). `compute3d`:
  `_geometry3_payload` disegna `segment`/`vector` su `z = 0`.

### ui/panel_api.py, ui/web_panel.py (invariati dalla 13c)
- `PanelApi` e il contratto del ponte sono quelli della 13c; le righe
  geometriche viaggiano come espressioni normali (nessun campo nuovo).

## Decisioni

- `main` contiene le fasi 1-13c; la 14a è sul branch `fase-14a`, poi 14b.
- (14a) **Nessun motore separato**: ogni oggetto è una riga; il
  risultato (punto o oggetto) decide il disegno, non la sintassi.
  `segment`/`vector` senza nome restano `SEGMENT_3D` ma disegnabili
  anche nel piano; con punti 3D restano l'elenco di due punti di prima.
- (14a) **Intersezioni sul supporto**: soluzioni calcolate su retta o
  circonferenza intera, ordinate (retta: lungo la sua direzione; due
  circonferenze: a sinistra del vettore tra i centri), poi scelta la
  `n` e solo dopo il controllo di appartenenza a segmento/semiretta/arco.
- (14a) Le righe `GEOMETRY` si calcolano nel controller (sono veloci e
  seguono il mouse); le figure si rifanno a ogni cambio di vista, con
  le rette tagliate alla vista allargata di una schermata per lato.
- (13c) Tabella: Python è l'unica fonte, `table_ops` + `table_will_change`
  prima / `table_changed` dopo; slider: passo a `divisions` gradini.
- (13b, invariate) Controller senza widget (`PanelApi`); `_synced`/`rev`;
  `latex_invalid` dopo 1 s; ponte a un solo oggetto; schema registrato
  prima della QApplication.
- Incolla di più righe: `lines_pasted(id, righe)` in `PanelApi`, una riga
  del pannello per ogni riga del testo (la prima va nella riga attiva).

## Problemi noti

- Mancano la 14b (disegno fine, selezione, trascinamento dei punti
  vincolati, etichette) e la 14c (strumenti da disegno).
- `y = length(segment((0,0),(x,1)))`: un oggetto non può dipendere da
  `x`; la curva non si disegna e la riga non mostra l'errore.
- `angle` mostra solo il numero: `Workspace.geometry` restituisce i tre
  punti ma il disegno dell'angolo non c'è ancora.
- Nomi nuovi riservati: un documento vecchio con `area`, `slope`,
  `angle`, `line`, `ray`, `arc`, `circle`, `polygon`, `radius`,
  `perimeter`, `parallel`, `perpendicular`, `bisector`, `intersection`,
  `glider`, `translate`, `rotate`, `reflect`, `dilate` letto come
  prodotto (es. `a·r·e·a`) ora cambia significato.
- `r`, `t`, `u`, `v` sono nomi riservati: per un raggio usare `R` o
  `r_1`.
- `web_panel.py` (~1060 righe), `controller.py` (~2700) e `panel.js`
  (~600): da dividere.
- I limiti degli slider non hanno un passo di annullamento proprio.
- Incolla: una sola colonna con la virgola decimale ("1,5" per riga)
  viene letta come due colonne separate da virgola.
- `latex_in.py` (~970 righe) ripete la grammatica di `parser.py`.
- Se la pagina non arriva a `ready()` in 10 s o il processo web muore,
  si torna al testo con un avviso (l'impostazione resta «visuale»).
- Le curve 2D/3D restano su CPU: solo griglie e riempimenti passano da
  GPU. Parametriche e coordinate cilindriche/sferiche non si traducono
  in WGSL; `compile_expr` gira al thread dell'interfaccia.
- Lo scarto GPU/CPU del menu Aiuto usa una griglia 100×100; con
  «Automatica», uno zoom sotto la soglia fa sparire il riempimento per
  i ~60 ms del debounce.
- «sempre vera» vale per la sola vista corrente; risultati oltre 1e30
  non validi su GPU ma definiti su CPU. `f'(x)` con `f` definita
  dall'utente: nel traduttore è `Unsupported`. `check_shader` usa
  `bgra8unorm`.
- WBOIT senza sorting esatto; implicite sempre opacità 0,55; coperchi
  3D a griglia fissa; STL senza verifica di manifold; `z` in liste resta
  `IMPLICIT_3D`.
- Nessun test automatico (regola del progetto): tutto da provare a mano.