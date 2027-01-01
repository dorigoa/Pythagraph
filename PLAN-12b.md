# Fase 12b: disequazioni 2D sulla GPU

> **NOTA PER L'UTENTE (l'agente la ignori)**
> Modello: **serve Qwen3.8-Flash-Next**. Da iniziare solo dopo che la 12a è approvata e in `main`.
> È la tappa con il vantaggio più visibile: bordi netti e zoom immediato.

Leggi `CLAUDE.md` e `docs/STATE.md`. Nessun test: vedi `CLAUDE.md`.
Branch: `fase-12b`, da `main` aggiornato. Non leggere gli altri piani.

## Obiettivo

Riempire le disequazioni 2D generali con un fragment shader valutato per pixel, al posto della maschera calcolata su CPU. La CPU resta il riferimento e il ripiego.

## File da creare o modificare

1. `render/pipeline_cache.py`: cache delle pipeline
2. `render/fill2d.py`: nuovo renderer accanto a `RegionRenderer`
3. `ui/compute.py`, `ui/controller.py`, `ui/canvas2d.py`
4. `ui/export.py`, `ui/main_window.py`, `ui/strings.py`

## Quando si usa la GPU

Tutte queste condizioni, altrimenti il percorso attuale **senza modifiche**:

- disequazione generale: le fasce esplicite (`tri`) restano come sono;
- assi lineari: con un asse logaritmico si usa la CPU;
- `compile_condition` non restituisce `Unsupported`;
- precisione sufficiente: `min(sx, sy) / max(|limiti della vista|) > 1e-5`, verificata a ogni fotogramma;
- impostazione su «Automatica» e shader non già rifiutato.

`float32` ha circa 7 cifre: la condizione sulla precisione è l'unica eccezione ammessa alla regola di `CLAUDE.md` sulle coordinate del mondo 2D.

## Shader

- Rettangolo a schermo intero. Nel fragment: `mondo = centro + (pixel - metà schermo) * passo`, con il segno di y invertito.
- 4 campioni per pixel, a posizioni fisse dentro il pixel: l'opacità è la frazione di campioni in cui `cond` è vera. Colore premoltiplicato come nel renderer esistente.
- `@binding(0)`: vista e colore. `@binding(1)`: slider (`params`, vedi `codegen/wgsl.py`).
- Layout dei binding **esplicito**: con `layout="auto"` un binding che lo shader non usa (per esempio `params` senza slider) sparisce e il bind group viene rifiutato.
- Zoom, pan e slider cambiano solo gli uniform: nessuna ricompilazione e nessun lavoro in thread per il riempimento.

## Dati

- `RegionSpec` e `RegionResult` ricevono `shader: str | None` e i nomi degli slider. I valori si rileggono dal workspace quando uno slider si muove.
- **Stato** («sempre vera», «mai vera»): `mask_grid` su CPU con celle 4 volte più larghe. Solo se il risultato è uniforme, ripeti a 2 pixel prima di dichiararlo.
- **Bordi**: restano calcolati da `sample_implicit`, nel thread, come ora.
- **Esportazione SVG**: usa `spec.mask`, che qui manca. Calcola la maschera a 2 pixel solo al momento dell'esportazione.
- **Esportazione PNG**: passa da `render_offscreen`; verifica che usi la dimensione e il passo dell'immagine esportata.

## Robustezza

- Cache per testo WGSL **e formato del target**, perché l'esportazione può usare un formato diverso dallo schermo: massimo 128 pipeline, con eliminazione delle meno usate. Ricorda anche i testi rifiutati, per non riprovarli a ogni fotogramma.
- Errore di compilazione o di validazione: stderr con il testo WGSL, la riga torna alla maschera CPU, nessun messaggio all'utente. Il fotogramma deve comunque essere disegnato.

## Impostazione e menu

- Impostazioni → «Accelerazione del calcolo»: «Automatica» o «Solo CPU». Come il tema, va in `QSettings` e non nel documento. Il cambio ha effetto subito.
- «Calcolo della riga…» (menu Aiuto) ora dice se la riga è **davvero** calcolata su GPU o CPU, e perché: tipo di riga, asse logaritmico, zoom troppo elevato, impostazione, shader rifiutato.

## Fine della tappa

Aggiorna `docs/STATE.md`. Nei test manuali includi: confronto visivo tra «Automatica» e «Solo CPU» sulla stessa disequazione, slider, zoom oltre la soglia di precisione, asse logaritmico, esportazione SVG e PNG.
