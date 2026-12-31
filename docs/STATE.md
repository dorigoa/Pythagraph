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
- Fase 10: spazio 3D: telecamera orbitale, scatole con spigoli/assi/griglia,
  superfici `z=…`/`x=…`/`y=…`, parametriche `u,v`, curve 3D adattive,
  punti 3D, segmenti, maglia e scala di colori OKLab, inerzia, esportazione
  PNG, modalità 2D/3D nel menu Vista.

## Interfacce pubbliche (principali; fase 10 in cima)

### render/view3d.py (puro NumPy)
- `View3D(width_px, height_px)`: campi `azimuth/elevation/distance/fov`,
  limiti `xmin..zmax` (mondo). `state() -> dict`, `apply_state(dict)`,
  `reset()`, `resize`, `clone_size(w,h,ratio)`, `center`, `half_extents`,
  `world_to_box(arr)` / `box_to_world(arr)` (scatola = cubo [-1,1]³),
  `camera_basis()`, `mvp()`, `units_per_px()`, `project(world) ->
  (px, depth, vis)`, `project_box`, `orbit(dx,dy)`, `set_view(az,el)`,
  `pan(dx,dy)`, `zoom(factor)`, `camera_uniform() -> float32[52]`
  (view+proj trasposte, matrice normale 3×3, box_min, box_size).
- **WGSL, wgpu 0.33/naga**: il prodotto matrice×vettore usa `*`, non `@`
  (questo build rifiuta `@` come operatore); il tipo è `mat4x4<f32>`/
  `mat3x3<f32>`, non gli alias `mat4x4f`/`mat3x3f`; la matrice normale è
  `mat3x3<f32>` (stride uniform 16/colonna = 12 float, compatibile con
  `camera_uniform`). Nell'attacco di profondità del render pass la chiave
  è `depth_clear_value` (`clear_value` vale solo negli attacchi colore).
  In `lines3d` i pixel di `to_px` hanno l'origine in alto (come
  `@builtin(position)`): la inversione y va fatta UNA volta sola,
  altrimenti la scena GPU risulta speculare rispetto alle etichette CPU.

### render/box3d.py (puro NumPy)
- `build_box3d(view, ratio, show_grid=True, show_numbers=True) -> Scene3D`
  con `edges/axes/grid/ticks` (pezzi in coordinate del cubo) e `labels`
  (`Label(x,y,text,halign,valign)` in pixel logici); `plane_steps(view,
  ratio) -> (step_x, step_y)`: passi della griglia sul piano z=0.

### sampling/surfaces.py (puro, senza Qt)
- `surface_mesh(position(u,v)->(3,n), u_lo,u_hi,v_lo,v_hi, nu,nv, center,
  half, cancel) -> (verts, norms, params, idx)`; `norms` da differenze
  centrali in coordinate normalizzate; quad con salti scartate, bordi del
  dominio riempiti con 10 bisezioni; `SurfaceCancelled(SamplingCancelled)`.
- `sample_curve3d(position(t)->(3,n), project->(px,vis), t_lo,t_hi, cancel)
  -> (segs (m,2,3), groups int32)`: suddivisione adattiva sulla proiezione
  (soglia 2 px, 6 livelli).

### render/lines3d.py, render/mesh3d.py (wgpu/WGSL)
- `Line3DSpec(segs (n,2,3) cubo f32, color rgba, width_px)` con
  `Line3DRenderer`: larghezza costante in pixel (offset in spazio schermo),
  depth test senza scrittura; `Point3DSpec/Point3DRenderer`: quads rivolti
  alla camera, profondità corretta nel frammento.
- `SurfaceSpec(pos,nrm,col,idx,color,opacity,mesh,step)` con
  `SurfaceRenderer`: luce doppia fissa sulla camera + ambiente, facce
  bidirezionali, linee di maglia dai passi del mondo (`fwidth`), `discard`
  fuori scatola; multisample 4, `depth32float`. `colormap_z(z, lo, hi)`:
  OKLab su 5 fermi percettivi.

### ui/compute3d.py
- payload `SurfacePayload(verts,norms,idx)`, `Curve3DPayload(segs,groups)`,
  `Point3DPayload(pts)` (mondo, float64); `build_job3d(ws, item, info, seq,
  view, coarse) -> Job|None` (griglia 128² in interazione, 384² a riposo).

### ui/canvas3d.py
- `Canvas3D(QRenderWidget)`: segnali `view_changed`, `interaction(bool)`;
  `set_surfaces/set_curves/set_points`, `set_dark`, `set_display_options
  (text_scale, width_scale)`, `set_grid_visible`, `set_numbers_visible`,
  `set_inertia`, `reset_view`, `apply_view(dict)`, `set_preset(front|side|
  top)`, `render_offscreen(...) -> QImage`. Trascina = orbita, Shift = pan,
  rotella = zoom, doppio clic = reset, tasti F/L/A. `draw()` non fa nulla
  se il widget è nascosto.

### ui/controller3d.py
- `DRAWABLE3D` (insieme di `LineKind`); `Controller3D(doc, ws, panel,
  canvas, worker)`: `set_active`, `resample_row/resample_all`, `rebuild(id)`,
  `forget/forget_all/clear_scene`, `set_uv_range`, `set_surface_options`,
  `sync_options`, `set_dark`. Il worker è lo stesso del 2D: "l'ultimo job
  per riga vince" vale su entrambe le modalità; i payload si distinguono
  dal tipo.

### ui/controller.py, ui/main_window.py (modalità)
- `Controller(doc, ws, panel, canvas, canvas3d, parent)`, segnale
  `mode_changed(str)`; `set_mode("2d"|"3d")`, `capture_view()` salva anche
  la camera 3D; `_resample/_resample_all/_is_drawable/_kind_text` delegano
  al companions 3D quando `doc.mode == "3d"`. `MainWindow`: `QStackedWidget`
  dei due canvas, menu Vista (modalità, frontale/laterale/alto, inerzia in
  `QSettings`), PNG/appunti dal canvas attivo, SVG bloccato in 3D.

### core (aggiunte fase 10)
- `LineKind.SURFACE_X/Y/Z`, `PARAMETRIC_SURFACE`, `PARAMETRIC_CURVE_3D`,
  `POINT_3D`, `SEGMENT_3D`, `IMPLICIT_3D`; `segment(a,b)`/`vector(a,b)`
  nomi riservati; `ExpressionItem.v_min/v_max`; `LineStyle.mesh/colormap`;
  `View3DState` e `Document.mode/view3d` (serializzati).

## Decisioni

- `main` contiene le fasi 1-9; la fase 10 è sul branch `fase-10`.
- La camera 3D, come la vista 2D, non è uno step di history: viene salva-
  ta nel documento al salvataggio e al cambio di modalità (`capture_view`).
- `y = f(x)` in 3D diventa un cilindro lungo z; i `POINT` 2D si disegnano
  su z=0; `IMPLICIT_3D` e le disequazioni non sono disegnabili (la riga
  dice «non viene disegnata»).
- Quad con salti: deviazione del centro valutato sui vertici; ≤0.15 trian-
  goli semplici, ≤0.5 ventaglio attraverso il centro, altrimenti quad
  scartata.
  I bordi del dominio (es. `sqrt(4-x²-y²)`) si riempiono con punti bise-
  zionati sul bordo (pentagoni/quad), max 20 000 ventagli per mesh.
- Valutazione dei centri quad vettorizzata: a 384² un ciclo Python costa ~15 s.
- `SurfaceCancelled` deriva da `SamplingCancelled`: niente traceback nel worker.
- MSAA: texture proprie 4x con `resolve_target` sul canvas, offscreen a 1
  campione. Pipeline e bind group per conteggio: il layout `auto` è
  esclusivo della pipeline che lo crea. Tacche e numeri all'altezza del
  piano z=0 sul bordo vicino: così sono allineati ai grigliati.
- Buffer di archiviazione: `array<vec3f>` ha stride 16 in WGSL, `lines3d`
  carica vec4. In wgpu-py `draw_indexed(n, instance_count, ...)`: 0 = nulla.
- Telecamera: righe view (destra, su, direzione) destrorse (`det = +1`,
  `right = forward x z_up`, altrimenti la scena è speculare): guarda
  `-z_view`, quindi `w = -z_view > 0`. La proiezione CPU (`project`,
  `project_box`) usa la forma a riga `p @ mvp[:, :3].T + mvp[:, 3]` (i
  tagli giusti sono le COLONNE di mvp); gli 8 vertici hanno `w > 0`.
- La maglia della superficie è calcolata dagli shader dalle coordinate del
  mondo (`fract(world/step)` / `fwidth`): nessuna geometria extra per le
  linee.
- Switch di modalità: `canvas3d.apply_view(doc.view3d)` (fermo) poi
  `set_active(True)` (un solo ricampionamento completo); `load/undo/new`
  mettono 3D in pausa (`_hold_3d`) e riallineano con `_apply_mode`.

## Problemi noti

- Nessun test automatico (regola del progetto): tutto da provare a mano.
- Curve/superfici parametriche con componenti multiple (def a più righe)
  usano la prima riga anche in 3D.
- Segmenti con un estremo non definito sono scartati interi.
- SVG non disponibile in 3D; l'export CSV non dipende dalla modalità.
- Le funzioni con `z` dentro funzioni a più variabili o liste restano
  `IMPLICIT_3D` (non disegnate).
- L'inerzia della rotazione è attiva di default, si disattiva dal menu
  Vista (valore memorizzato in `QSettings`).
- `controller.py` ~1900 righe: da dividere in una fase successiva.
