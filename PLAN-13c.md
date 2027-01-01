# Fase 13c: pannello visuale completo

> **NOTA PER L'UTENTE (l'agente la ignori)**
> Modello: **serve Qwen3.8-Flash-Next**. Da iniziare solo dopo che la 13b è approvata e in `main`.
> Alla fine l'editor visuale fa tutto ciò che fa quello testuale e diventa il predefinito.

Leggi `CLAUDE.md` e `docs/STATE.md`. Nessun test: vedi `CLAUDE.md`.
Branch: `fase-13c`, da `main` aggiornato. Non leggere gli altri piani.

## Obiettivo

Portare nel pannello web tutto ciò che ancora manca rispetto a `ExpressionPanel`. Il contratto è `ui/panel_api.py`: a fine tappa nessun suo metodo deve restare vuoto in `WebPanel`.

Segui l'ordine dei blocchi e fai **commit e push dopo ognuno**: se la sessione si interrompe, il lavoro fatto resta valido.

## File

`ui/web_panel.py`, `ui/web/panel.js`, `ui/web/panel.css`, `ui/controller.py`, `ui/main_window.py`, `ui/strings.py`. Se `panel.js` supera 500 righe dividilo: `slider.js`, `options.js`, `table.js`, `keypad.js`. Aspetto e colori coerenti con il pannello della 13b; testi sempre da `ui/strings.py`, inviati alla pagina all'avvio.

Valgono le regole del ponte già scritte in `STATE.md`: niente `innerHTML`, revisioni, nessuna riscrittura del campo che ha il fuoco.

## Blocco 1: slider

- Stessi comandi di `ui/slider_row.py`: maniglia, minimo, massimo, passo, avvio e pausa, modo, velocità.
- Messaggi `slider(id, valore, fase)` con fase `inizio`, `mossa`, `fine`: un trascinamento è **un solo** passo di annullamento (`slider_drag`).
- Invia al massimo un messaggio per fotogramma (`requestAnimationFrame`).
- Durante trascinamento e animazione il LaTeX della riga si aggiorna anche se il campo ha il fuoco. Python non rimanda la posizione della maniglia mentre l'utente la tiene.
- I calcoli (arrotondamento al passo, decimali) restano in Python: sposta le funzioni pure di `slider_row.py` in `core/` o in un modulo senza widget e usale da entrambi i pannelli.
- Pulsanti «crea slider» per i nomi mancanti.

## Blocco 2: opzioni della riga

Gli stessi campi e le stesse condizioni di comparsa di `ExpressionRow.set_options`: intervallo di `t`, intervalli di `u` e `v`, maglia, scala di colori, etichetta, forma dei punti, unisci, riempi; risultato della regressione con il pulsante dei residui. Sono campi di testo semplice, non MathLive. Inviano il valore quando perdono il fuoco o con Invio.

## Blocco 3: stile e ordine

- Clic sul pallino: mostra o nasconde. Clic destro o pressione lunga: apre il `StylePopup` Qt che esiste già, nella posizione inviata dalla pagina. Non riscriverlo in HTML.
- Trascinamento delle righe con la maniglia, usando gli eventi `pointer` e non il drag and drop del browser; linea che mostra dove cadrà la riga; scorrimento automatico ai bordi. Alla fine un solo messaggio `reorder(ids)`.

## Blocco 4: tabelle

Le stesse funzioni di `ui/table_row.py`: intestazioni, celle, riga e colonna nuove scrivendo ai bordi, tipo di grafico e blocco della colonna, celle calcolate non modificabili, errori in rosso con il messaggio, limite `MAX_TABLE_ROWS`, incollare da un foglio di calcolo, frecce, Tab e Invio per spostarsi.

- Le celle sono testo semplice. Crea gli elementi solo per le righe visibili: una tabella può averne migliaia.
- La logica che modifica `TableItem` (celle, colonne, incolla) va in un modulo senza widget, usato da entrambi i pannelli.
- **Errore da correggere in entrambi**: oggi la cella viene modificata **prima** che il controller registri lo stato per l'annullamento (`_on_table_changed` chiama `_before` dopo la modifica), quindi la prima modifica non si annulla. Aggiungi un segnale che precede la modifica e chiama `_before` lì.

## Blocco 5: tastiera su schermo

Pulsante in fondo al pannello che apre una tastiera propria, semplice: cifre, operatori, `x y z t θ π e`, frazione, potenza, radice, valore assoluto, parentesi, confronti, e una seconda pagina con funzioni, somma, prodotto, integrale, derivata, tratti. Inserisce nel campo che ha avuto per ultimo il fuoco, con `insert()` di MathLive, senza togliergli il fuoco. Disposizione e aspetto originali: vedi «Originalità» in `CLAUDE.md`.

## Blocco 6: predefinito

L'editor visuale diventa il predefinito se `QtWebEngine` è disponibile; chi ha già scelto «Testo» lo conserva. Togli «(in prova)» dal menu. L'editor testuale resta, completo.

## Fine della tappa

Aggiorna `docs/STATE.md`, compreso il formato dei messaggi del ponte: le fasi 14 e 15 aggiungeranno nuovi tipi di riga, quindi spiega in poche righe come si aggiunge un tipo di riga ai due pannelli.
Nei test manuali, passo per passo, includi: slider trascinato e animato mentre il cursore è nella riga, un solo annullamento per trascinamento, una curva 3D con intervallo di `t`, riordino di righe, una tabella incollata da un foglio di calcolo con regressione, annullamento di una sola cella, tabella di 1.000 righe, tastiera su schermo, tema scuro, stesso documento aperto con i due editor.
