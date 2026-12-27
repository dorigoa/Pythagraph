# Fase 8: salvataggio, annulla/ripeti, esportazione, impostazioni

> **NOTA PER L'UTENTE (l'agente la ignori)**
> Modello: **Qwen4 è sufficiente**.

Leggi `CLAUDE.md` e `docs/STATE.md`. Nessun test: vedi `CLAUDE.md`.

## Obiettivo

Lavorare su documenti veri: salvare, riaprire, annullare, esportare immagini, configurare il grafico.

## File da creare o modificare

- `core/serialize.py`
- `ui/history.py`, `ui/export.py`, `ui/settings_dialog.py`, `ui/theme.py`
- `ui/main_window.py`, `render/grid2d.py`

## Formato file

- Estensione `.pygraph`, contenuto JSON leggibile: `{"format": "pythagraph", "version": 1, "items": [...], "view2d": {...}, "settings": {...}}`.
- Ogni elemento ha un campo `type`. Elementi o campi sconosciuti: conservali e riscrivili, non eliminarli.
- Numeri: `repr` di Python, nessuna perdita di precisione. `NaN` e infiniti non sono JSON valido: usa `null`.
- Validazione in lettura con messaggi chiari. Versione più recente: avvisa e apri comunque.
- Scrittura atomica: file temporaneo nella stessa cartella, poi `os.replace`.
- Salvataggio automatico ogni 30 secondi, se ci sono modifiche, nella cartella dati dell'utente (`QStandardPaths`); alla riapertura dopo una chiusura anomala proponi il recupero.
- Menu: Nuovo, Apri, Recenti, Salva, Salva con nome. Asterisco nel titolo se ci sono modifiche. Conferma prima di perdere lavoro.

## Annulla e ripeti

- Istantanee del documento (dataclass copiate), non comandi inversi: più semplice e robusto. Massimo 200.
- Raggruppa: digitazione nella stessa riga entro 1 secondo, trascinamento di uno slider o di un punto (un solo passo al rilascio). L'animazione degli slider non crea passi.
- La vista non entra nella cronologia.
- Ripristinando, aggiorna solo le righe diverse e conserva il fuoco dove possibile.
- Ctrl/Cmd+Z deve agire sulla cronologia dell'applicazione anche con il cursore in un editor: disattiva quella interna del widget.

## Esportazione

- PNG: ridisegna in una texture fuori schermo alla dimensione scelta (fino al limite `max-texture-dimension-2d` del device), sfondo trasparente opzionale, moltiplicatore 1x-4x. Le etichette si disegnano con `QPainter` sull'immagine letta dalla GPU. Attenzione all'allineamento di `bytes_per_row` a 256 nella copia texture → buffer.
- SVG: da geometria campionata, con le curve come `path`; le regioni piene generali come immagine incorporata.
- CSV della curva selezionata o della tabella.
- Copia immagine negli appunti.

## Impostazioni del grafico

- Griglia, numeri e assi visibili o no; etichette degli assi; frecce.
- Limiti di x e y scritti a mano (con espressioni); "stessa scala sui due assi"; blocco della vista.
- Passo della griglia manuale, anche come multiplo di π, con etichette `π/2`, `π`, `3π/2`.
- Scala **logaritmica** per asse: la trasformazione sta in `View2D`; i campionatori devono lavorare a passi uniformi in **pixel**. Etichette alle potenze di 10. Regioni con coordinate non positive: vuote.
- Griglia polare: cerchi e raggi, angoli in radianti o gradi.
- Unità degli angoli: radianti o gradi, valida per le funzioni trigonometriche, le loro inverse e `theta`.
- Tema chiaro, scuro o di sistema; colori delle curve leggermente schiariti sul tema scuro solo in visualizzazione, non nel file.
- Dimensione del testo e spessore globale per proiezione.

Impostazioni del grafico nel documento; tema e finestra in `QSettings`.
