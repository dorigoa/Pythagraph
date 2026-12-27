# Fase 10: grafica 3D di base

> **NOTA PER L'UTENTE (l'agente la ignori)**
> Modello: **Qwen4 è sufficiente**. Camera, mesh e illuminazione sono problemi classici. Se il risultato è confuso dopo due correzioni, passa a Flash-Next.

Leggi `CLAUDE.md` e `docs/STATE.md`. Nessun test: vedi `CLAUDE.md`.

## Obiettivo

Una vista 3D con superfici `z = f(x, y)`, superfici e curve parametriche, punti, segmenti.

## File da creare o modificare

- `render/view3d.py` (camera, senza GPU), `render/mesh3d.py`, `render/lines3d.py`, `render/box3d.py`
- `sampling/surfaces.py`
- `ui/canvas3d.py`, `ui/main_window.py`, `ui/controller.py`

## Modalità

Il documento ha un campo `mode`: `"2d"` o `"3d"`, scelto alla creazione e modificabile dal menu Vista. Un `QStackedWidget` contiene i due canvas; quello nascosto non calcola e non disegna. In 3D una riga come `y = x^2` è una superficie (estesa lungo z).

## Spazio e camera

- La scena è una scatola con limiti x, y, z nel mondo (default -5..5), mappata in `float64` sul cubo [-1, 1]³. Solo le coordinate normalizzate vanno in `float32` sulla GPU.
- Camera orbitale: z verso l'alto, azimut ed elevazione (±89,9°), distanza. Proiezione prospettica o ortografica.
- Profondità di WebGPU: intervallo 0..1, non -1..1 come OpenGL. Matrici WGSL per colonne: trasponi gli array NumPy prima di caricarli.
- Trascina: ruota. Shift+trascina: sposta i limiti nel piano. Rotella: zoom della scatola attorno al centro. Doppio clic: ripristina. Tasti per viste frontale, laterale, dall'alto.
- Inerzia leggera della rotazione, disattivabile.

## Superfici

- `SURFACE_Z` e varianti `x = f(y,z)`, `y = f(x,z)`: griglia 128×128 durante il trascinamento, 384×384 a riposo.
- `PARAMETRIC_SURFACE` in `u, v`: intervalli modificabili sotto la riga, default 0..1.
- Normali da differenze centrali sulla griglia in coordinate normalizzate.
- Quadrilateri con vertici `NaN`: scartali; per i triangoli a cavallo del dominio, 10 bisezioni lungo il lato, così `sqrt(4-x^2-y^2)` arriva al bordo.
- Taglio alla scatola: nel fragment shader con `discard`, non spostando i vertici.
- Salti (`floor(x)`): scarta i quadrilateri con dislivello che non si riduce raffinando.
- Maglia di linee sulla superficie a passi regolari del mondo, calcolata nel fragment shader con `fwidth`. Attivabile per riga.
- Illuminazione: due luci fisse rispetto alla camera più luce ambientale, facce visibili da entrambi i lati (inverti la normale sul retro).
- Colore: tinta unita, oppure scala di colori in base a z, uniforme percettivamente e definita nel codice.

## Curve, punti, assi

- `PARAMETRIC_CURVE_3D`: campionamento adattivo della fase 5 sulla proiezione, tubi oppure linee a spessore costante in pixel.
- `POINT_3D` e liste: sfere simulate su quadrati rivolti alla camera, con profondità corretta. Segmenti e vettori: `segment((..),(..))`, `vector((..),(..))` come nuovi nomi riservati.
- Assi con frecce, bordi della scatola, griglia sul piano z=0, tacche e numeri sui bordi rivolti all'osservatore. Etichette con un widget sovrapposto, come in 2D.

## Resa

- Buffer di profondità `depth32float`, antialiasing multicampione 4x (`multisample={"count": 4}`), ricreati al ridimensionamento.
- In questa fase tutte le superfici sono opache: la trasparenza è nella fase 11.
- Le mesh restano in GPU: ruotare la camera aggiorna solo una matrice, senza ricalcolo.

Aggiorna salvataggio, cronologia ed esportazione PNG per la vista 3D.
