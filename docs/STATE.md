# Stato del progetto

## Fasi completate

- Fase 1: progetto impacchettato (`src/`), finestra con pannello e piano
  cartesiano 2D: griglia, assi, etichette, pan, zoom, vista iniziale.
- Fase 2: linguaggio in `core/`: lexer con posizioni, parser a discesa
  ricorsiva, AST, nomi riservati, printer AST→testo.
- Fase 3: valutazione vettoriale su NumPy, workspace con simboli, dipendenze,
  cache, classificazione di ogni riga.
- Fase 4: pannello espressioni, documento `core/document.py`, disegno curve.
- Fase 5: campionamento adattivo, parametriche/polari, punti, maniglie,
  trace, calcolo in thread con snapshot per riga.
- Fase 6: implicite (marching squares + regula falsi) e disequazioni.
- Fase 7: tabelle, regressioni R²/RMSE, istogrammi/dotplot/boxplot,
  distribuzioni `.pdf`/`.cdf`, `random(dist, n)`.
- Fase 8: `.pygraph` (salva/apri/recenti/autosave), undo/redo, export
  PNG/SVG/CSV/appunti, impostazioni, tema.
- Fase 9: derivate simboliche con ripiego numerico, integrali Gauss-Kronrod
  7-15, punti notevoli con etichette fissabili.
- Fase 10: spazio 3D: telecamera orbitale, scatole, superfici `z=…`/`x=…`/
  `y=…`, parametriche `u,v`, curve 3D, punti 3D, segmenti, maglia OKLab,
  inerzia, PNG, modalità 2D/3D nel menu Vista.
- Fase 11: superfici implicite 3D (marching tetrahedra), disequazioni 3D
  con coperchi, trasparenza WBOIT con MSAA, `sphere`/`triangle`, coordinate
  cilindriche/sferiche, restrizioni `{...}` con taglio delle triangoli,
  piano di sezione trascinabile, export STL binario.
- Fase 12a: traduttore AST→WGSL in `codegen/` (SSA valore+validità, slider
  dall'uniform, costanti in float64), controllo di compilazione in
  `render/shader_check.py`, menu Aiuto → «Calcolo della riga…».
- Fase 12b: disequazioni 2D generali colmate da uno shader per pixel
  (`render/fill2d.ShaderFillRenderer` + cache pipeline LRU), stato e bordi
  ancora su CPU, menu Impostazioni → «Accelerazione del calcolo».
- Fase 12c: griglie di calcolo su GPU: `render/compute.py`, ponte
  `ui/gpu_bridge.py`, griglie di implicite 2D/3D e superfici esplicite
  accelerate con ricontrollo CPU dei punti vicini allo zero, «Calcolo della
  riga…» con scarto GPU/CPU su 10.000 punti della vista.
- Fase 13a: conversione AST↔LaTeX: `core/latex_out.py` (AST→LaTeX) e
  `core/latex_lexer.py`+`core/latex_in.py` (LaTeX→AST), correzioni di
  fedeltà a `core/printer.py`, finestra «Formula in LaTeX…» nel menu Aiuto
  (solo verifica: non tocca mai il documento).

## Interfacce pubbliche (principali; fase 13a in cima)

### core/latex_out.py, core/latex_in.py, core/latex_lexer.py
- `to_latex(node) -> str`; `parse_latex(text) -> Node` (solleva
  `MathError`, come `parse`). Testo vuoto → `Empty()`.
- Il lexer LaTeX produce `Token` con gli offset nel testo LaTeX; comandi
  noti → `NAME`/`CMD`/`DIFF`/`ROW`/`BEGIN`/`END`; i pedici (`a_{12}`,
  `\log_{2}`) confluiscono nel nome come nel lexer testuale.
- `core/lexer.py`: `longest_name` è ora pubblica (la riusa il lexer LaTeX).

### ui/latex_dialog.py, ui/controller.py
- `LatexDialog(initial_text, parent)`: caselle «Testo»/«LaTeX», pulsanti
  «Testo → LaTeX» e «LaTeX → Testo», riga di esito («Conversione fedele»,
  «Conversione NON fedele» o il messaggio dell'errore).
- `Controller.focused_row_text()`: testo dell'ultima riga che ha avuto il
  fuoco (`panel.last_focus()`), "" se non c'è.

### render/compute.py, ui/gpu_bridge.py (invariati dalla 12c)
- `GpuCompute(device)`: `rejected(source)`; `evaluate(source, params,
  coords) -> (n,) float64 | None` (solo thread dell'interfaccia; sentinella
  `> 1e38` tradotta in `NaN`; layout: 0 punti, 1 params, 2 risultati, 3
  conteggio).
- `GpuSpec(source, params)`; `make_grid_spec(node, variables, ws)`;
  `get_bridge()`; `GpuBridge.evaluate/evaluate_here/close`;
  `GpuWrap(spec, cpu_fn, arg_axes, limits, step, recheck)`;
  `set_grid_accel(auto)` / `grid_accel_enabled()`.

### codegen/wgsl.py, render/pipeline_cache.py, ui/compute.py, ui/compute3d.py
- `compile_expr(node, variables, ws) -> CompiledShader | Unsupported`;
  `uniform_values(compiled, ws)`; variabili del traduttore solo `x,y,z`.
- `build_job` / `build_job3d`: dentro usano `GpuWrap` per le griglie di
  `F` e delle superfici esplicite; le shader si compongono qui, sul thread
  dell'interfaccia, dalla riga com'è scritta.

### ui/controller.py, ui/canvas2d.py
- `_shutdown()`: chiude il ponte prima di `worker.stop()`;
  `set_region_accel(auto)`; `check_row_shader`; `focused_row_text()`.
- `gpu_shader_rejected(source)`; `_render_target(..., target_format)`.

## Decisioni

- `main` contiene le fasi 1-12c; il branch `fase-13a` porta la 13a.
- (13a) Regola di fedeltà: `parse_latex(to_latex(n)) == n` e
  `parse(to_text(n)) == n`; unica eccezione `√x` (`Unary("√")`) che
  diventa `\sqrt{x}` e si rilegge `sqrt(x)`: la finestra la tollera
  normalizzando `Unary("√")` in `Call(sqrt)`.
- (13a) Correzioni a `printer.py`: `sin(x)^(-1)` (basi di `_ARC_BASE`)
  si scrive `(sin(x)) ^ (-1)`, e una `Derivative` fattore sinistro di
  `*` o `/` va tra parentesi.
- (13a) Corpo di `\sum`/`\prod` e di `\frac{d}{dx}` letto goloso al
  livello prodotto: parentesi se la precedenza è più bassa, e parentesi
  esplicite quando somma/derivata sono fattore sinistro (a destra le
  pare già la precedenza). Corpo di `\int` goloso ma chiuso dalla
  differenziale: il primo `d` (\mathrm{d}, \differentialD o `d` nudo
  seguito da un nome) dopo gli integrali annidati.
- (13a) Argomenti nudi prendono un solo token: `x^23` è `x^2 \cdot 3` e
  `\frac12` è 1/2; a dividere il numero è il parser, non il lexer.
- (13a) `\sin^{-1}(x)` = asin(x) solo per le basi di `_ARC_BASE`: con
  esponente -1 `to_latex` scrive la potenza tra parentesi.
- (13a) Numeri in LaTeX mai in notazione esponenziale:
  `format(Decimal(repr(v)), "f")` (inf/NaN → `MathError`).
- (13a) Estremi di somme e integrali in qualunque ordine; `\begin{cases}`
  con celle «valore & condizione»; `{...}` dopo un'espressione è sempre
  `Restrict` (a tratti è solo `cases`).
- Solo `x`, `y`, `z` si traducono in WGSL: parametriche `u,v` e
  cilindriche/sferiche restano su CPU; assi logaritmici escludono le
  griglie GPU. Lo shader si compila dalla riga com'è scritta, con gli
  slider congelati quando il job si crea (`GpuSpec.params`).
- Array storage dimensionati + uniform di conteggio: un solo sentinel
  `3.0e38` per «non valido». Ponte: risposta ignorata dopo la rinuncia;
  in chiusura il ponte si chiude prima del lavoratore. wgpu: un buffer
  `MAP_READ` ammette solo `COPY_DST`; il bind group usa il `bind_layout`
  della cache. Job superato: `SamplingCancelled`; altri errori → CPU.
- Vertici, bisezioni e raffinamenti restano su CPU in `float64`: la GPU
  vede solo la griglia (≥ 100.000 punti, precisione `> 1e-5`).
- Superfici con bordo del dominio: vertici aggiunti a blocchi in
  `sampling/surfaces.py`; maglia senza fessure, normali mancanti = media
  delle facce. Implicite: dopo la GPU si rivalutano su CPU i punti con
  `|F| < 1e-4 · mediana(|F|)`.
- `expect_point` restituisce una tupla di coordinate, non un `Value`. Il
  lavoratore stampa la traccia dei `ValueError`: quelli dell'utente sono
  `MathError`.
- (12b) Bordi continui per `<=`/`>=`, tratteggiati 9/6 per `<`/`>`; fill
  GPU solo per disequazioni generali non log, con `region_precision_ok`.
  (12a) NaN/inf nel modello WGSL: coppia `vN`/`kN`; oltre 1e30 non valido.
  (11) Trasmissività in `rgba8unorm`; WBOIT con fallback; normali delle
  implicite in spazio cubo; taglio restrizioni per bisezione.

## Problemi noti

- Mancano la 13b (pannello web con l'editor visuale) e la 13c (pannello
  completo): «Formula in LaTeX…» è solo un controllo. `latex_in.py` ~910
  righe rispecchia `parser.py` per costruzione: da dividere se cresce.
- Le curve 2D/3D restano su CPU: solo griglie e riempimenti passano da GPU.
- Parametriche e coordinate cilindriche/sferiche non si traducono in WGSL;
  `compile_expr` gira al thread dell'interfaccia a ogni ricampionamento.
- Lo scarto GPU/CPU del menu Aiuto usa una griglia di confronto 100×100;
  con «Automatica», uno zoom sotto la soglia fa sparire il riempimento
  per i ~60 ms del debounce.
- «sempre vera» vale per la sola vista corrente; i risultati oltre 1e30
  sono non validi su GPU ma definiti su CPU.
- `f'(x)` con `f` definita dall'utente: nel traduttore è `Unsupported`.
  `check_shader` usa il formato `bgra8unorm`. Nessun test automatico
  (regola del progetto): tutto da provare a mano.
- WBOIT non ha sorting esatto; `compose` somma `accum` senza dividerlo.
  Le equazioni implicite usano sempre opacità 0,55. Coperchi delle
  disequazioni 3D a griglia fissa: bordi un po' rugosi. STL senza verifica
  di manifold; funzioni con `z` in liste restano `IMPLICIT_3D`.
  `controller.py` ~2510 righe e `compute.py` ~1110: da dividere.