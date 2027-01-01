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
  ancora su CPU, menu Impostazioni → «Accelerazione del calcolo»,
  «Calcolo della riga…» dice se la riga è davvero su GPU e perché.

## Interfacce pubbliche (principali; fase 12b in cima)

### render/pipeline_cache.py
- `PipelineCache`: `get/put` per chiave `(testo WGSL, formato target)`,
  max 128 pipeline (LRU); `rejected/reject(source)` per i testi rifiutati.

### render/fill2d.py
- `RegionSpec(tri, mask, snap, color, opacity, shader, sliders, param_fn)`:
  con `shader` il riempimento è per pixel; `param_fn()` rilegge gli slider
  dal workspace a ogni disegno.
- `ShaderFillRenderer(device)`: `begin_frame()`, `rejected(source)`,
  `draw(rp, source, center, step, screen, color, params, target_format)
  -> bool` (False = rifiutato, già su stderr, ripiego CPU).
- `region_precision_ok(sx, sy, bounds) -> bool`: soglia `1e-5` del piano.

### codegen/wgsl.py, codegen/runtime.py (invariati dalla 12a)
- `compile_condition(atomics, variables, ws) -> CompiledShader | Unsupported`;
  `uniform_values(compiled, ws)`; RUNTIME con `params` al binding 1.

### ui/compute.py
- `RegionResult(..., status, shader=None, sliders=())`: con `shader` non c'è
  `mask`; lo stato usa `mask_grid(cell_px=8)` confermato a 2 px.
- `build_job(..., region_shader=(source, sliders) | None)`.

### ui/canvas2d.py
- `gpu_shader_rejected(source) -> bool`; `_render_target(..., target_format)`
  (schermo: formato della superficie, export PNG: `rgba8unorm`).

### ui/controller.py
- `set_region_accel(auto)`: effetto immediato (impostazione in QSettings).
- `_region_translation(info) -> (CompiledShader | None, motivo | None)`.
- `export_data()`: per le regioni shader produce una maschera 2 px solo
  all'esportazione SVG (`_export_region_mask`).

### sampling/chains.py
- `chain_segments(ends) -> (order, flip, groups)`: ordine lungo la curva
  dalle chiavi intere dei lati; `split_groups(groups, keep)`: nuovo gruppo
  dopo ogni segmento scartato.

### sampling/regions.py
- `mask_grid(..., cell_px=2.0)`: celle più larghe per lo stato (8 px).

## Decisioni

- `main` contiene le fasi 1-12a; la 12b è su `fase-12b`.
- Bordi delle disequazioni: continui per `<=`/`>=`, tratteggiati 9/6 px per
  `<`/`>` (PLAN-6). I segmenti delle implicite escono in ordine di cella:
  `chain_segments` li rimette in ordine lungo la curva, altrimenti il
  tratteggio è irregolare e i percorsi SVG vanno a zig-zag.
- Tratteggio nello shader delle linee: la lunghezza d'arco prosegue oltre le
  estremità del segmento, così le punte tonde non riempiono i vuoti.
- Un vertice della griglia con `F = 0` esatto conta come negativo se intorno
  ci sono entrambi i segni: `x^2 >= y^2` non perde più segmenti.
- Lo shader si traduce dalla riga com'è scritta, non dalla copia con le
  variabili sostituite: lì gli slider sono già numeri e ogni passo
  ricompilerebbe.
- Vista tutta dentro la regione («sempre vera»): si riempie, senza bordi.
- Fill GPU solo per disequazioni generali lineari: fasce esplicite, assi
  log, zoom oltre `1e-5`, impostazione «Solo CPU» e shader rifiutato
  restano su CPU; la precisione è verificata a ogni fotogramma
  (`region_precision_ok`), sotto soglia il riempimento salta finché il
  worker non rimanda la maschera CPU.
- Layout dei binding **esplicito** (binding 0 vista, 1 `params`): senza
  slider il binding `params` resterebbe fuori con `layout="auto"` e il bind
  group verrebbe rifiutato.
- Uniform dei fill: `color: vec4f` sempre al byte 32 (doppio pad f32),
  perché un vec4f in uniform richiede allineamento a 16: con `_pad: f32`
  lo shader leggeva `color.a` da zero e il riempimento era invisibile.
  Corretto anche `struct U` della maschera CPU (fase 6), stesso difetto.
- Uno shader di riempimento rifiutato dalla scheda fa ricampionare la riga
  (callback `region_fill_failed`): la maschera CPU torna al fotogramma
  successivo, senza intervento dell'utente.
- Cache pipeline per `(testo, formato)` (l'export usa `rgba8unorm`); i
  rifiuti sono ricordati per solo testo, mai ritentati.
- Stato «sempre vera/mai vera»: celle da 8 px (4 volte le celle da 2 px),
  conferma a 2 px prima di dichiararlo.
- Valori degli slider riletti dal workspace a ogni disegno (`param_fn`):
  zoom, pan e slider cambiano solo l'uniform, niente ricompilazione né
  lavoro in thread.
- NaN/inf nel modello WGSL (12a): argomenti sicuri e coppia `vN`/`kN`;
  oltre 1e30 non valido. Costanti calcolate in float64 da `core/evaluator`.
- Slider: uniform con solo gli usati, in ordine di primo uso; `uniform`
  massimo 64.
- Derivate solo simboliche per la GPU; righe con errore: «Calcolata su
  CPU: » + messaggio.
- Trasmissività in `rgba8unorm`; WBOIT con fallback; curve di sezione su
  CPU; taglio restrizioni per bisezione; normali delle implicite in spazio
  cubo; cilindriche/sferiche come superficie parametrica (fase 11).
- Zoom e pan 3D: `_remap_specs` cambia solo `SurfaceSpec.offset/scale`; i
  buffer si ricaricano solo se gli array cambiano.

## Problemi noti

- Mancano la 12c (griglie su GPU) e l'uso GPU delle curve: solo il
  riempimento delle disequazioni 2D passa dalla GPU.
- Con «Automatica», uno zoom che scende sotto la soglia di precisione fa
  sparire il riempimento per i ~60 ms del debounce (poi torna la maschera
  CPU); nessuna maschera CPU viene tenuta come ripiego temporaneo.
- `compile_condition` gira al thread dell'interfaccia a ogni ricampionamento
  della riga (nessuna cache per testo): espressioni grandi possono
  costare qualcosina per ogni pan/zoom.
- «sempre vera» vale per la sola vista corrente, non per tutto il piano.
- I segmenti dei casi degeneri (`(x-y)^2 = 0`) non sono ordinati lungo la
  curva: con un tratto tratteggiato il passo può essere irregolare.
- I risultati oltre 1e30 sono non validi su GPU ma definiti su CPU.
- `f'(x)` con `f` definita dall'utente: nel traduttore è `Unsupported`.
- `check_shader` usa il formato `bgra8unorm` per la pipeline di controllo.
- Nessun test automatico (regola del progetto): tutto da provare a mano.
- WBOIT non ha sorting esatto; `compose` somma `accum` senza dividerlo.
- Le equazioni implicite usano sempre opacità 0,55.
- Coperchi delle disequazioni 3D a griglia fissa: bordi un po' rugosi.
- STL senza verifica di manifold; funzioni con `z` in liste restano
  `IMPLICIT_3D`.
- `controller.py` ~2240 righe e `compute.py` ~1080: da dividere in una
  fase successiva.