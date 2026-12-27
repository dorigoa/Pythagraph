# Stato del progetto

## Fasi completate

- Fase 1: progetto impacchettato (`src/`), finestra con pannello vuoto e piano
  cartesiano 2D: griglia, assi, etichette, trascinamento, zoom, vista iniziale.

## Interfacce pubbliche

### core/errors.py
- `MathError(message: str, start: int | None = None, end: int | None = None)`
  — errore dell'utente con messaggio in italiano e posizione nel testo.

### render/gpu.py
- `get_adapter() -> wgpu.GPUAdapter | None` — adapter unico, richiesto una
  sola volta ad alto rendimento; `None` se assente (finestra di errore in
  `__main__.py`).
- `get_device() -> wgpu.GPUDevice` — device unico, creato alla prima
  richiesta; stampa il nome dell'adapter su stderr.

### render/lines2d.py
- `LineRenderer(device, target_format)`
- `LineRenderer.set_size(width_px: float, height_px: float) -> None`
- `LineRenderer.begin_frame() -> None` — da chiamare a inizio fotogramma:
  azzera l'indice degli slot di buffer.
- `LineRenderer.draw(render_pass, segs, color, width_px) -> None`
  — `segs` è `float32`, forma `(n, 2, 2)`, coordinate in pixel fisici.

### render/view2d.py
- `View2D(width_px, height_px, units_per_px=0.02, cx=0.0, cy=0.0)`
- `world_to_px(points) -> np.ndarray`, `px_to_world(points) -> np.ndarray`
- `bounds() -> tuple[float, float, float, float]`  # xmin, ymin, xmax, ymax
- `pan(dx_px, dy_px)`, `zoom_at(px, py, factor, axis="both"|"x"|"y")`
- `resize(width_px, height_px)`, `reset()`
  Tutte le dimensioni sono pixel **fisici**; valori `float64`.

### render/grid2d.py
- `nice_step(units_per_logical_px, min_px=80.0) -> float` — passo 1/2/5 × 10^k.
- `minor_divisions(step) -> int` — 5 per passi 1 e 5, 4 per il passo 2.
- `tick_values(lo, hi, step) -> np.ndarray` — tacche come `k * passo`.
- `format_number(value, step) -> str` — etichetta senza `-0`, scientifica
  fuori da [1e-4, 1e6).

### ui/canvas2d.py
- `Canvas2D(parent=None)` — widget `QRenderWidget`; metodo pubblico
  `reset_view()` per il menu Vista.

### ui/main_window.py
- `MainWindow()` — finestra con `QSplitter` (pannello 360 px richiudibile,
  pulsante di chiusura, canvas).

### ui/strings.py
- Costanti di testo dell'interfaccia (titolo, menu, errori).

## Decisioni

- Lo shader e le chiamate wgpu ricalcano esattamente lo schema di `PLAN-1.md`
  (verificato con `wgpu` 0.33.0, `rendercanvas` 3.1.2, PySide6).
- `LineRenderer` usa un elenco di slot di buffer con un indice azzerato da
  `begin_frame()` a inizio fotogramma: ogni `draw` dello stesso render pass
  prende lo slot successivo, così nessuno scrive su un buffer già usato nel
  fotogramma prima del submit; gli slot si riusano nei frame successivi e il
  buffer delle segmenti raddoppia quando serve.
- Gli enum Qt si prendono sempre da `QtCore.Qt.*` (es. `QtCore.Qt.FocusPolicy`):
  su macOS `QtCore.FocusPolicy` non esiste.
- Larghezze iniziali del `QSplitter` applicate una volta nello `showEvent`:
  impostarle prima della finestra viene scalato via da Qt e il pannello resta
  invisibile; il pulsante di richiusura ha policy verticale `Ignored` per non
  imporre l'altezza a tutto il splitter.
- Il passo della griglia usa le unità per **pixel logico** (sx × pixel ratio),
  la geometria va in pixel fisici: le linee restano sottili sugli schermi HiDPI.
- Le tacche minori escludono le posizioni delle maggiori (niente sovrapposizioni).
- Lo zoom è `exp(-dy * 0.002)`: una tacchetta del mouse vale ≈ 1,27×, il
  trackpad (dy piccoli) resta fluido.
- Etichette con widget `QWidget` trasparente (`WA_TransparentForMouseEvents`)
  figlio del canvas: il canvas non può disegnare testo con QPainter, e il
  widget non ruba gli eventi del mouse.
- `render/gpu.py` non importa Qt: l'eventuale finestra di errore è creata in
  `__main__.py`, unico punto che conosce entrambe le librerie.
- In `pyproject.toml` le dipendenze ammesse da `CLAUDE.md` sono già tutte
  elencate, `scipy` compresa (servirà alle fasi di campionamento).

## Problemi noti

- Fase 1 approvata dall'utente dopo le correzioni su macOS (enum Qt, layout,
  buffer); zoom, griglia ed etichette provati a mano e giudicati buoni.
- Gli eventi touch non sono gestiti (il backend Qt di rendercanvas non li
  invia).
- Il pannello sinistro è un `QWidget` vuoto: solo la colonna di pulsante lo
  richiude; niente animazioni.
- Con il pannello richiuso il pulsante di riapertura resta visibile, ma il
  canvas non riceve un doppio clic "su curva": in questa fase non ci sono
  curve, quindi il doppio clic ripristina sempre la vista.
