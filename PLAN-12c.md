# Fase 12c: griglie di calcolo sulla GPU

> **NOTA PER L'UTENTE (l'agente la ignori)**
> Modello: **serve Qwen3.8-Flash-Next**. Da iniziare solo dopo che la 12b è approvata e in `main`.
> È la tappa più saltabile: conviene solo se superfici e implicite con formule pesanti ti sembrano ancora lente.

Leggi `CLAUDE.md` e `docs/STATE.md`. Nessun test: vedi `CLAUDE.md`.
Branch: `fase-12c`, da `main` aggiornato. Non leggere gli altri piani.

## Obiettivo

Valutare sulla GPU le funzioni su molti punti: griglie di `z = f(x,y)` (e `x = …`, `y = …`), `F` per le implicite 2D e 3D. Selezione, estrazione e raffinamento dei vertici restano su CPU.

## File da creare o modificare

1. `render/compute.py`: esecuzione dei compute shader
2. `ui/gpu_bridge.py`: passaggio dal thread di calcolo al thread dell'interfaccia
3. `ui/compute.py`, `ui/compute3d.py`, `ui/controller.py`, `ui/main_window.py`, `ui/strings.py`

I campionatori in `sampling/` **non cambiano**: cambia solo la funzione che ricevono.

## Esecuzione (`render/compute.py`)

- `evaluate_points(source, params, coords) -> np.ndarray`: `coords` è `(n, 3)`, convertito in `float32`; l'uscita è `(n,)` in `float64`.
- Un solo formato per griglie e punti sparsi: storage buffer di punti in ingresso, storage buffer di `f32` in uscita, workgroup da 64.
- Nel buffer usa `vec4f`: `array<vec3f>` ha comunque passo di 16 byte.
- Valore sentinella `3.0e38` per "non valido", tradotto in `NaN` su CPU (soglia di lettura: `> 1e38`).
- Dividi in blocchi secondo `max-compute-workgroups-per-dimension` e `max-storage-buffer-binding-size` del dispositivo.
- Lettura con buffer `MAP_READ`: imita `render_texture` in `ui/canvas3d_gpu.py`.
- Pipeline dalla cache della 12b (`render/pipeline_cache.py`), con layout dei binding esplicito.

## Passaggio tra i thread (`ui/gpu_bridge.py`)

`wgpu` va usato da un solo thread. Il thread di calcolo prepara la richiesta, la invia con un segnale Qt e attende; il thread dell'interfaccia esegue e risponde.

- Attesa a passi di 50 ms, controllando annullamento del lavoro e chiusura dell'applicazione. Oltre 2 secondi: si rinuncia e si calcola su CPU.
- `ComputeWorker.stop()` viene chiamato dal thread dell'interfaccia e aspetta il lavoratore: il ponte deve sbloccarsi subito, altrimenti la chiusura si ferma.
- Una risposta arrivata dopo la rinuncia va ignorata.
- Blocchi da al massimo 250.000 punti per richiesta, per non fermare l'interfaccia.

## Funzione accelerata

Un involucro attorno alle funzioni esistenti (`_xy_fn`, `_grid_fn`, `_grid3_fn`), con la stessa firma. Usa la GPU solo se:

- i punti sono almeno 100.000: sotto, il trasferimento costa più del calcolo. Vertici, bisezioni e raffinamenti restano così su CPU in `float64`;
- `compile_expr` non restituisce `Unsupported`, l'impostazione è «Automatica» e lo shader non è stato rifiutato;
- precisione sufficiente: passo della griglia diviso `max(|limiti|)` maggiore di `1e-5`.

In ogni altro caso, o in caso di errore, chiama la funzione CPU. Il chiamante non si accorge della differenza.

**Implicite, punti vicini allo zero.** Con `float32` il segno di `F` vicino alla superficie può essere sbagliato e aprire buchi. Dopo il calcolo su GPU, rivaluta su CPU i punti non validi e quelli con `|F| < 1e-4 * mediana(|F|)`.

La compilazione e la lettura degli slider avvengono nel thread dell'interfaccia, quando si crea il lavoro: il lavoratore non riceve mai il `Workspace`.

## Menu Aiuto

«Calcolo della riga…» copre anche superfici e implicite. Per una riga su GPU mostra anche lo **scarto massimo tra GPU e CPU** su 10.000 punti della vista, relativo al valore, e quanti punti sono validi solo da una parte. Serve all'utente per scoprire errori di traduzione che a occhio non si vedono.

## Fine della tappa

Aggiorna `docs/STATE.md`. Nei test manuali includi: una superficie pesante con slider, una sfera implicita senza buchi a più livelli di zoom, una funzione con zone non definite, chiusura dell'applicazione durante un calcolo, confronto con «Solo CPU», scarto GPU/CPU nel menu Aiuto.
