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
- Fase 12c: griglie di calcolo su GPU: `render/compute.py` (compute shader,
  workgroup 64, sentinella 3e38), ponte `ui/gpu_bridge.py` tra thread di
  calcolo e interfaccia (blocchi ≤ 250k punti, attesa a passi di 50 ms,
  rinuncia a 2 s), griglie di implicite 2D/3D e superfici esplicite
  accelerate con ricontrollo CPU dei punti vicini allo zero, «Calcolo della
  riga…» con scarto GPU/CPU su 10.000 punti della vista.

## Interfacce pubbliche (principali; fase 12c in cima)

### render/compute.py
- `GpuCompute(device)`: `rejected(source)`;
  `evaluate(source, params, coords (n,3)) -> (n,) float64 | None` (solo
  thread dell'interfaccia; sentinella `> 1e38` tradotta in `NaN`).
  Pipeline dalla cache 12b con chiave `(testo, "compute")`, layout
  esplicito: 0 punti `vec4f`, 1 `params` (runtime), 2 risultati `f32`,
  3 conteggio; array dimensionati sulla capacità del dispositivo.

### ui/gpu_bridge.py
- `GpuSpec(source, params)`; `make_grid_spec(node, variables, ws)` e
  `get_bridge()` (singleton, creato sul thread dell'interfaccia).
- `GpuBridge.evaluate(source, params, coords, cancel)` (thread di calcolo:
  blocchi ≤ 250k, attesa 50 ms, timeout 2 s, `None` = ripiego CPU);
  `evaluate_here(...)` (thread interfaccia, menu Aiuto); `close()`.
- `GpuWrap(spec, cpu_fn, arg_axes, limits, step, recheck)`: stessa firma
  di `_xy_fn`/`_grid_fn`/`_grid3_fn`; GPU solo con ≥ 100.000 punti e
  `step / max(|limiti|) > 1e-5`; attributo `cancel_fn` dal job.
- `set_grid_accel(auto)` / `grid_accel_enabled()`: stato di
  «Accelerazione del calcolo», condiviso con i riempimenti 12b.

### codegen/wgsl.py, render/pipeline_cache.py (invariati dalla 12b)
- `compile_expr(node, variables, ws) -> CompiledShader | Unsupported`;
  `uniform_values(compiled, ws)`; RUNTIME con `params` al binding 1.
- Le variabili del traduttore sono solo `x`, `y`, `z`.

### ui/compute.py, ui/compute3d.py
- `build_job` / `build_job3d`: firme invariate; dentro usano `GpuWrap`
  per le griglie di `F` (implicite 2D/3D, bordi delle disequazioni 2D) e
  delle superfici esplicite `z=`/`x=`/`y=`; le shader si compongono qui,
  sul thread dell'interfaccia, dalla riga com'è scritta.

### ui/controller.py
- `_shutdown()`: chiude il ponte prima di `worker.stop()`.
- `set_region_accel(auto)`: guida anche `gpu_bridge.set_grid_accel`.
- `check_row_shader`: per superfici e implicite usa `_check_grid_row`
  (stato reale + scarto GPU/CPU su ~10.000 punti della vista).

### ui/canvas2d.py (invariato dalla 12b)
- `gpu_shader_rejected(source)`; `_render_target(..., target_format)`.

## Decisioni

- `main` contiene le fasi 1-12b; il branch `fase-12c` aggiunge le griglie GPU.
- Solo le variabili `x`, `y`, `z` si traducono: parametriche `u,v` e
  cilindriche/sferiche `theta,phi` restano su CPU (la firma del traduttore
  è `f(x, y, z)`); gli assi logaritmici escludono le griglie GPU.
- Lo shader si compila dalla riga com'è scritta, non dalla copia con le
  variabili sostituite: lì gli slider sono già numeri (scelta 12b, estesa).
- Valori degli slider congelati quando il job si crea (`GpuSpec.params`): il
  lavoratore non vede mai il `Workspace`; pan e zoom ricreano il job.
- Array storage dimensionati + uniform di conteggio: un solo valore
  sentinel `3.0e38` per "non valido"; niente array runtime-sized, così la
  pipeline non dipende dalla dimensione del blocco.
- Ponte: risposta ignorata se arrivata dopo la rinuncia; in chiusura il
  ponte si chiude prima di fermare il lavoratore, che così si sblocca.
- Implicite: dopo la GPU si rivalutano su CPU i punti non validi e con
  `|F| < 1e-4 · mediana(|F|)`: in `float32` il segno vicino alla
  superficie può essere sbagliato e aprire buchi. La mediana è quella della
  prima griglia del job: nei raffinamenti tutti i punti sono vicini a zero.
- wgpu: un buffer `MAP_READ` ammette solo `COPY_DST`, quindi i risultati si
  copiano prima di leggerli; il bind group usa il `bind_layout` tenuto in
  cache (`GPUPipelineLayout` non ha `get_bind_group_layout`). Fino a questa
  correzione anche il riempimento 12b ripiegava sempre sulla maschera CPU.
- Job superato o applicazione in chiusura: `GpuWrap` solleva
  `SamplingCancelled`; ogni altro errore della GPU ripiega sulla CPU.
- Vertici, bisezioni e raffinamenti restano su CPU in `float64`: la GPU
  vede solo la griglia (≥ 100.000 punti, precisione `> 1e-5`).
- Superfici con bordo del dominio (`sqrt(4-x^2-y^2)`): vertici aggiunti a
  blocchi in `sampling/surfaces.py`; prima (dalla fase 10) un `ValueError`
  taciuto cancellava la riga. Le normali mancanti sono la media delle facce.
  Maglia senza fessure: nessun vertice a metà di un lato valido, e le celle
  con un solo angolo definito danno un triangolo.
- `expect_point` restituisce una tupla di coordinate, non un `Value`.
- Il lavoratore stampa la traccia dei `ValueError`: sono errori del codice,
  quelli dell'utente sono `MathError`.
- (12b) Bordi continui per `<=`/`>=`, tratteggiati 9/6 per `<`/`>`;
  `chain_segments` rimette in ordine i segmenti; fill GPU solo per
  disequazioni generali non log, con `region_precision_ok` a ogni frame;
  uniform `color` al byte 32; rifiuti di shader ricordati per solo testo.
- (12a) NaN/inf nel modello WGSL: argomenti sicuri e coppia `vN`/`kN`;
  oltre 1e30 non valido; slider in uniform, massimo 64.
- (11) Trasmissività in `rgba8unorm`; WBOIT con fallback; normali delle
  implicite in spazio cubo; taglio restrizioni per bisezione.

## Problemi noti

- Le curve 2D/3D restano su CPU: solo griglie e riempimenti passano da GPU.
- Parametriche e coordinate cilindriche/sferiche non si traducono
  (variabili `u,v`, `theta,phi`): griglie sempre su CPU.
- `compile_expr` gira al thread dell'interfaccia a ogni ricampionamento
  (nessuna cache per testo): espressioni grandi costano per ogni pan/zoom.
- Lo scarto GPU/CPU del menu Aiuto usa una griglia di confronto 100×100
  (o 22³), non la griglia reale del campionatore.
- Con «Automatica», uno zoom sotto la soglia di precisione fa sparire il
  riempimento per i ~60 ms del debounce (riempimento 12b).
- «sempre vera» vale per la sola vista corrente, non per tutto il piano.
- I risultati oltre 1e30 sono non validi su GPU ma definiti su CPU.
- `f'(x)` con `f` definita dall'utente: nel traduttore è `Unsupported`.
- `check_shader` usa il formato `bgra8unorm` per la pipeline di controllo.
- Nessun test automatico (regola del progetto): tutto da provare a mano.
- WBOIT non ha sorting esatto; `compose` somma `accum` senza dividerlo.
- Le equazioni implicite usano sempre opacità 0,55.
- Coperchi delle disequazioni 3D a griglia fissa: bordi un po' rugosi.
- STL senza verifica di manifold; funzioni con `z` in liste restano
  `IMPLICIT_3D`.
- `controller.py` ~2470 righe e `compute.py` ~1110: da dividere in una
  fase successiva.