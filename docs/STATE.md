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

## Interfacce pubbliche (principali; fase 11 in cima)

### sampling/implicit3d.py (puro, senza Qt)
- `sample_implicit3d(F, bounds, coarse, grad, cancel) -> Implicit3DMesh`:
  marching tetrahedra (6 tetra/cubo, tabella 16 casi), griglia due livelli
  48³→192³, vertici unici con chiavi int64 sugli spigoli, regula falsi,
  `bounds = (xmin,xmax,ymin,ymax,zmin,zmax)` come `View3D.box_limits()`.
- `Implicit3DMesh(verts, norms, idx, status)` (mondo, float64).
- `sample_caps(cond, bounds, grid, cancel)`: coperchi 2D sulle facce della
  scatola (`CAP_GRID = 160`).
- `clip_triangles(verts, idx, normal, offset)`: mezzotono per il piano di
  sezione (curve evidenziata).

### sampling/surfaces.py
- `surface_mesh(..., clip: Callable[[pts], bool] | None = None)`: il
  parametro `clip` taglia la griglia per triangolo con 12 bisezioni per
  spigolo (niente triangoli buttati); max 20 000 tagli "speciali" per mesh.

### render/transparency.py (wgpu/WGSL)
- `TransparentRenderer`: WBOIT. Pass opaco con depth-write; pass
  trasparente depth-test senza write verso accumulation `rgba16float`
  (blend one/one) + trasmissività `rgba8unorm` (zero/one-minus-src-alpha);
  compose a schermo intero `accum + scene*transmittance`. 4x MSAA con
  resolve prima del compose; se `rgba16float` multisample non è creato si
  ripiega su alpha blending semplice (`draw_blended`). Entrambe le facce
  disegnate, effetto raggio (alpha cresce quando la normale ⟂ vista),
  linee di maglia più opache. `draw_oit(rp, spec)` / `draw_blended(rp,
  spec)` / `compose(rp, scene, accum, trans)`.

### ui/canvas3d_gpu.py
- `Scene3DGpu`: renderer 3D + renderer trasparenza; texture MSAA e
  resolve; `render(enc, target, w, h, ratio, view, frame)`,
  `render_texture(w_px, h_px, ratio, view, frame, transparent_bg) ->
  ndarray RGBA (1-sample, per l'export PNG)`. `Frame3D(colors, scene,
  surfaces, transparent, curves, points)`.

### ui/canvas3d.py
- Aggiunti: segnale `section_moved(str, float)`; `set_section(axis, t)`
  con `section_axis`/`section_t`; Ctrl+trascina sposta il piano;
  `set_transparent(specs)`. Piano di sezione: quad traslucido + contorno.

### ui/compute3d.py
- Payload `Implicit3DPayload(surfaces: list[SurfacePayload], caps, status)`.
- `build_job3d(ws, item, info, seq, view, coarse, angle_scale=1.0)`:
  gestisce `IMPLICIT_3D`, `INEQUALITY_3D` (un mesh per confronto atomico,
  filtrato dagli altri + coperchi), `SPHERE_3D`/`TRIANGLE_3D`,
  `CYL_R`/`CYL_Z`/`SPH_RHO` (mappati nel job, `angle_scale` da
  `builtins.angle_scale()`); le restrizioni `{...}` delle superfici
  diventano `clip` per `surface_mesh`. Normale delle implicite: derivata
  simbolica (`core/differentiate`), ripiego numerico.

### ui/controller3d.py, ui/export.py, ui/main_window.py
- `Controller3D.stl_meshes() -> [(verts_mondo, idx)]`; curve di sezione
  ricalcolate con `clip_triangles` a ogni movimento del piano; spec
  trasparenti separate da `set_transparent` (opacità < 1).
- `Controller3D.mark_coarse()`: griglia grossolana finché uno slider si
  muove (lo chiama `Controller._on_slider_value` in modalità 3D).
- `export.export_stl(c3d, parent)`: STL binario, coordinate del mondo,
  80 byte header + uint32 + record (normale, 3 vertici, attr uint16).
- `Controller.controller3d` (property). Menu Vista → «Piano di sezione»
  (nessuno/x/y/z, `QSettings "view3d/section"`); menu Esporta → «Mesh STL…».
- `builtins`: nomi riservati `sphere(p, r)`, `triangle(p, q, r)`.

### core (aggiunte fase 11)
- `LineKind`: `INEQUALITY_3D`, `CYL_R`, `CYL_Z`, `SPH_RHO`, `SPHERE_3D`,
  `TRIANGLE_3D`; `SOLID_NAMES = {"sphere", "triangle"}`.

## Decisioni

- `main` contiene le fasi 1-9; fase 10 su `fase-10`, fase 11 su `fase-11`.
- Trasmissività in `rgba8unorm` invece di `r8unorm` del piano: un target a
  un canale non porta l'alpha usato dal blend `one-minus-src-alpha`; si
  scrivono/campiona solo il rosso.
- WBOIT con fallback: se la texture `rgba16float` 4x non viene creata si
  passa all'alpha blending classico (`supports_msaa` è un probe reale).
- Curve di sezione calcolate su CPU (`clip_triangles` sui mesh mondo) e
  disegnate come `Line3DSpec`: niente geometria GPU dedicata.
- Taglio delle restrizioni `{...}` per triangolo con bisezione sugli
  spigoli (12 passi): il bordo resta continuo invece di scaletto.
- Normali delle implicite in spazio cubo: derivate del mondo moltiplicate
  per `half` e normalizzate (la mappa del box scala gli assi).
- Marching tetrahedra: i casi sono appiattiti per triangolo (tre triangoli
  per tetraedro); il raffinamento valuta spigoli, facce e centro di ogni
  cella selezionata, mantenendo i valori pari della griglia precedente.
  Gli offset dei tre assi formano un prodotto cartesiano di 27 punti: non
  sono combinati riga per riga lungo la sola diagonale della cella.
- Cilindriche/sferiche convertite in superficie parametrica a tempo di
  job: il campionatore non conosce gli angoli.
- Piano di sezione: posizione `t ∈ [0,1]` sulla scatola, persistita non
  (solo asse in `QSettings`); trascinamento con Ctrl proiettando l'asse.

- Zoom e pan 3D: `_remap_specs` cambia solo `SurfaceSpec.offset/scale`,
  applicati dal vertex shader; i buffer si ricaricano solo se gli array
  cambiano (`_Slot.upload`, per identità: mai modificarli sul posto).
  Il ricampionamento (CPU) segue, al più uno ogni 40 ms e mai mentre un
  calcolo grossolano è in corso, o ogni scatto annullerebbe il precedente.
- Raffinamento 3D: si esaminano solo i figli delle celle scelte. I punti
  mai valutati sono `NaN` e, letti come «non definiti», facevano
  selezionare quasi tutta la griglia 192³.
- Entrando in 3D si azzerano nel worker condiviso i numeri di sequenza del
  2D: con quelli vecchi i primi lavori 3D verrebbero scartati.
- Export PNG 3D (1 campione): i pass scrivono con `store`, e senza
  superfici trasparenti disegnano direttamente nella texture di export.

## Problemi noti

- Nessun test automatico (regola del progetto): tutto da provare a mano.
- WBOIT non ha sorting esatto: sovrapposizioni dense possono sbagliare.
- `compose` somma `accum` senza dividerlo per il peso: due strati
  sovrapposti risultano più chiari del dovuto.
- Le equazioni implicite usano sempre opacità 0,55 e ignorano quella
  scelta nello stile della riga.
- `sampling/implicit.py` (2D) tratta allo stesso modo i punti non ancora
  valutati: probabile stesso spreco nel raffinamento, da correggere.
- Coperchi delle disequazioni a griglia fissa: bordi un po' rugosi.
- `z = f(x,y) {…}` con dominio molto irregolare può produrre mesh pesanti.
- STL senza verifica di manifold: il file potrebbe non essere
  "pronto per la stampa".
- Funzioni con `z` in liste o più variabili restano `IMPLICIT_3D`.
- `controller.py` ~1900 righe: da dividere in una fase successiva.
- Se l'adapter rifiuta la pipeline OIT (il probe la crea subito) o il
  pass fallisce a runtime, si passa al blending semplice e il motivo
  viene stampato una sola volta nel terminale.
