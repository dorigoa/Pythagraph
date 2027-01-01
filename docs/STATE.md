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
  dall'uniform, costi costanti in float64), controllo di compilazione in
  `render/shader_check.py`, menu Aiuto → «Calcolo della riga…». Nessun
  disegno cambia: il codice generato non viene ancora usato per calcolare.

## Interfacce pubbliche (principali; fase 12a in cima)

### codegen/wgsl.py (importa solo core/, niente Qt/wgpu/NumPy)
- `CompiledShader(source, uniforms, node_count)` / `Unsupported(reason)`.
- `compile_expr(node, variables, ws) -> CompiledShader | Unsupported`:
  genera `fn f(x,y,z) -> vec2f` (valore e validità 1.0/0.0).
- `compile_condition(atomics, variables, ws)`: terne di
  `ui/compute._atomic_comparisons` → `fn cond(x,y,z) -> bool`, congiunzione;
  un lato non valido rende il confronto falso.
- `uniform_values(compiled, ws) -> list[float]`: valori attuali degli
  slider, nell'ordine dell'uniform buffer.
- Slider (`NUMBER_DEF`) letti da `params: array<vec4f, 16>`
  (`@group(0) @binding(1)`, max 64); mai scritti nel testo. Righe accettate
  dal menu: `y=f(x)`, `z=f(x,y)`, implicite 2D/3D, disequazioni 2D.

### codegen/runtime.py
- `RUNTIME`: WGSL di supporto (`_ok`, `_fin`, `_slider`, `_round`) + la
  dichiarazione dell'uniform `params`; precede sempre il testo generato.

### render/shader_check.py
- `check_shader(device, source) -> str | None`: aggiunge un entry point
  frammento minimo, crea modulo e pipeline, restituisce l'errore o `None`.
  Solo dal thread dell'interfaccia.

### ui/expression_panel.py
- `last_focus() -> int | None`: id della riga il cui editor ha avuto il
  fuoco per ultimo (focus track via event filter sul widget editor).

### ui/controller.py
- `check_row_shader()`: azione del menu Aiuto; mostra WGSL in sola lettura,
  «Calcolata su CPU: » + motivo, o «Shader rifiutato dalla scheda» (il testo
  WGSL va su stderr). Helper di modulo `_unwrap_restrict` /
  `_rebuild_restrict` per le righe con restrizioni `{...}`.

### sampling/implicit3d.py (puro, senza Qt)
- `sample_implicit3d(F, bounds, coarse, grad, cancel) -> Implicit3DMesh`:
  marching tetrahedra, griglia due livelli 48³→192³, regula falsi.
- `sample_caps(cond, bounds, grid, cancel)`, `clip_triangles(...)`.

### render/transparency.py (wgpu/WGSL)
- `TransparentRenderer`: WBOIT con fallback alpha blending (`draw_blended`);
  `draw_oit(rp, spec)` / `compose(rp, scene, accum, trans)`.

### ui/compute3d.py, ui/controller3d.py, ui/export.py
- `build_job3d(ws, item, info, seq, view, coarse, angle_scale=1.0)`;
  `Controller3D.stl_meshes()`, `mark_coarse()`; `export.export_stl(...)`.

### core (aggiunte fase 11)
- `LineKind`: `INEQUALITY_3D`, `CYL_R`, `CYL_Z`, `SPH_RHO`, `SPHERE_3D`,
  `TRIANGLE_3D`; `SOLID_NAMES = {"sphere", "triangle"}`.

## Decisioni

- `main` contiene le fasi 1-11; il branch `fase-12a` aggiunge il codegen.
- NaN/inf nel modello WGSL: ogni operazione usa argomenti sicuri
  (`max`, `select`, `clamp`) e la coppia `vN`/`kN`; risultati oltre 1e30
  diventano non validi con valore 0.0 (`_fin`/`_ok`), così un inf non viene
  mai consumato da un confronto o da una moltiplicazione per zero.
- I sottoalberi di soli numeri (e `pi`/`e`/`tau`) si calcolano in Python in
  float64 (`_const`): nel testo non compaiono divisioni costanti per zero;
  oltre 1e30 o `infinity` → `Unsupported`.
- La memoizzazione SSA tiene conto dello scope (`gen`): stessi nodi in
  contesti con binding diversi vengono rigenerati, mai riusati per errore.
- Slider: l'uniform contiene tutti gli slider del workspace in ordine di
  riga (indici globali stabili); `uniform_values` legge i valori dal
  workspace, non dal testo.
- Derivate solo simboliche (`ws.deriver()`); il ripiego numerico resta su
  CPU (`Unsupported`). Righe con errore: «Calcolata su CPU: » + messaggio.
- Trasmissività in `rgba8unorm`; WBOIT con fallback; curve di sezione su
  CPU; taglio restrizioni per bisezione; normali delle implicite in spazio
  cubo; cilindriche/sferiche come superficie parametrica a tempo di job
  (vedi fase 11, invariate).
- Zoom e pan 3D: `_remap_specs` cambia solo `SurfaceSpec.offset/scale`;
  i buffer si ricaricano solo se gli array cambiano (`_Slot.upload`).
- Raffinamento 3D: si esaminano solo i figli delle celle scelte; entrando
  in 3D si azzerano i numeri di sequenza del worker 2D.

## Problemi noti

- Mancano la 12b (disequazioni calcolate su GPU) e la 12c (griglie su GPU):
  il codice generato della 12a non viene ancora usato per calcolare.
- Piccole deviazioni CPU/GPU agli estremi: `acot(0)` e `nthroot` con base 0
  e ordine negativo escono non validi su GPU (su CPU sono definiti); i
  risultati oltre 1e30 sono non validi su GPU ma definiti su CPU.
- `check_shader` usa il formato `bgra8unorm` per la pipeline di controllo,
  non il formato reale della superficie.
- Nessun test automatico (regola del progetto): tutto da provare a mano.
- WBOIT non ha sorting esatto; `compose` somma `accum` senza dividerlo.
- Le equazioni implicite usano sempre opacità 0,55.
- `sampling/implicit.py` (2D) tratta allo stesso modo i punti non valutati.
- Coperchi delle disequazioni a griglia fissa: bordi un po' rugosi.
- STL senza verifica di manifold; funzioni con `z` in liste restano
  `IMPLICIT_3D`.
- `controller.py` ~2050 righe: da dividere in una fase successiva.