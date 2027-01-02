# Fase 14c: strumenti da disegno

> **NOTA PER L'UTENTE (l'agente la ignori)**
> Modello: **serve Qwen3.8-Flash-Next**: tocca anche l'editor visuale. Da iniziare solo dopo che la 14b è approvata e in `main`.

Leggi `CLAUDE.md` e `docs/STATE.md`. Nessun test: vedi `CLAUDE.md`.
Branch: `fase-14c`, da `main` aggiornato. Non leggere gli altri piani.

## Obiettivo

Costruire le figure con il mouse. Uno strumento non disegna nulla di suo: **crea righe** con le funzioni della 14a. Lo strumento «circonferenza» aggiunge `c_1 = circle(P_1, P_2)`.

Segui l'ordine dei blocchi e fai **commit e push dopo ognuno**: se la sessione si interrompe, il lavoro fatto resta valido.

## File da creare o modificare

- nuovi: `ui/tools.py` (stati degli strumenti, senza widget), `ui/toolbar.py` (barra e icone)
- `core/document.py`, `core/serialize.py`, `ui/canvas2d.py`, `ui/controller.py`, `ui/main_window.py`, `ui/panel_api.py`, `ui/expression_panel.py`, `ui/web_panel.py`, `ui/web/panel.js`, `ui/web/panel.css`, `ui/strings.py`

La logica nuova va in `tools.py` o in `geometry_rows.py` (14b), non in `controller.py`. Il JavaScript della cartella va in un file nuovo, `folder.js`, perché `panel.js` supera già le 500 righe.

## Blocco 1: barra e primi strumenti

- Barra verticale tra il pannello e il grafico, nascosta all'inizio. Voce di menu Vista → «Strumenti di geometria»; la scelta si ricorda in `QSettings`. Mettila in un contenitore insieme a `_stack`, **non** come nuovo elemento di `_splitter`: le larghezze salvate e `_toggle_panel` contano tre elementi.
- Solo nel piano 2D: nello spazio 3D la barra sparisce.
- Icone originali, disegnate nel codice con `QPainter`, leggibili nei due temi; nome dello strumento come suggerimento.
- Primi strumenti: selezione (predefinito), punto, segmento, retta, semiretta, vettore, circonferenza (centro e punto).
- In `canvas2d.py` lo strumento riceve gli eventi del mouse prima del resto. Con uno strumento attivo: trascinare su zona vuota sposta ancora la vista, trascinare un punto lo muove, e il **doppio clic non riporta la vista all'inizio**.

Cosa succede a ogni clic, in quest'ordine:

1. su un punto esistente: lo riusa;
2. vicino all'incrocio di due oggetti: crea `intersection(a, b, n)` con la `n` della soluzione più vicina;
3. su un oggetto: crea un `glider` in quel punto;
4. su zona vuota: crea un punto con coordinate letterali, arrotondate a un decimo di pixel.

Gli oggetti **senza nome** (per esempio `circle((0,0), 2)`) non si possono citare in un'altra riga: se servono, lo strumento riscrive la riga dando un nome, nello stesso passo di annullamento.

## Blocco 2: righe, nomi, annullamento

- Un'operazione = **un solo** annullamento, anche se crea tre righe: una sola `_before()`, poi tutte le righe, un solo `ws.update()`, un solo `panel.sync_rows()`.
- Nomi automatici liberi, controllati su `ws.symbols`: punti `P_1, P_2, ...`; segmenti `s_1`, rette `l_1`, semirette `h_1`, vettori `v_1`, circonferenze `c_1`, archi `a_1`, poligoni `p_1`, angoli `w_1`.
- I punti nuovi ricevono l'etichetta uguale al nome con il pedice vero: `P₁`.
- La riga vuota in fondo al pannello resta l'ultima. Il fuoco resta al grafico.

## Blocco 3: anteprima e comandi

- Mentre si costruisce, la figura segue il mouse, più chiara. È solo disegno: non tocca documento, workspace e cronologia.
- Evidenzia il punto o l'oggetto che il clic userebbe.
- Una riga di aiuto in basso sul grafico dice cosa fare: «Scegli il secondo punto».
- Esc annulla la costruzione; un secondo Esc torna alla selezione. Dopo una figura lo strumento resta attivo.
- Cambiare strumento, documento o modalità 2D/3D, o premere annulla, interrompe la costruzione.
- Aggancio alla griglia: interruttore nella barra. Aggancia alle linee visibili, e non ha effetto su punti e oggetti esistenti.

## Blocco 4: altri strumenti

- Arco (3 punti), poligono (si chiude sul primo punto o con Invio, minimo 3), angolo (3 punti), punto medio, parallela, perpendicolare, bisettrice, intersezione (due oggetti).
- Trasformazioni, in un solo pulsante con menu: trasla, ruota, rifletti, dilata. Prima l'oggetto, poi il resto; angolo e fattore si chiedono in una piccola finestra che accetta anche espressioni e nomi di slider.
- Testo: crea un punto con l'etichetta scritta dall'utente e il segno nascosto. Aggiungi la forma «nessuno» ai punti: il segno non si disegna, l'etichetta sì.

## Blocco 5: selezione multipla ed eliminazione

- Con lo strumento selezione: Shift e clic aggiunge o toglie; Shift e trascina su zona vuota disegna un riquadro che sceglie ciò che contiene per intero. Senza Shift il trascinamento sposta la vista, come oggi.
- Canc o Backspace, con il fuoco sul grafico, elimina gli oggetti scelti. Se altre righe ne dipendono chiedi conferma con il loro numero, contando anche quelle indirette; sì elimina tutto, no non elimina nulla. Un solo annullamento.
- Aggiungi `Workspace.dependents(id)`, che usa `_parents`. Il pulsante × nel pannello resta com'è.

## Blocco 6: cartella «Geometria»

Un'intestazione richiudibile, che la fase 15 completerà. Le righe create dagli strumenti vanno lì.

- `FolderItem(id, title, collapsed)` in `core/document.py`, e un campo `folder: int | None` su `ExpressionItem`. Le righe della cartella sono sempre di seguito, subito dopo l'intestazione. Salvataggio in `serialize.py`; i file vecchi si aprono come prima.
- **Attenzione**: il codice contiene molti `isinstance(item, TableItem)` con il significato «altrimenti è un'espressione». Con un terzo tipo è falso. Cercali **tutti** con `grep` in `ui/` e `core/` e correggili, compresi `_play_tick`, `_refresh_all_infos`, `_push_all`, `_on_order_changed` e `_ensure_trailing_blank`.
- Cartella chiusa: le righe non si vedono nel pannello ma restano attive e disegnate. Portare in vista una riga nascosta apre la cartella.
- Eliminare l'intestazione conserva le righe. Trascinare l'intestazione sposta tutta la cartella; una riga trascinata fuori ne esce, una lasciata tra due righe della cartella ci entra.
- **Entrambi i pannelli**: segui «Aggiungere un tipo di riga ai due pannelli» in `STATE.md`. Frecce su e giù saltano le righe nascoste.
- Aprire e chiudere si annulla, ed è salvato nel file.

## Fine della tappa

Aggiorna `docs/STATE.md`, compresi i messaggi nuovi del ponte e come si aggiunge uno strumento.
Nei test manuali, passo per passo (dove cliccare, cosa deve comparire nel pannello), includi: triangolo con la circonferenza circoscritta costruita da due assi; un solo annullamento dopo una circonferenza con due punti nuovi; clic su un incrocio; punto su una circonferenza; Esc a metà costruzione; poligono chiuso sul primo punto; aggancio alla griglia; spostare la vista con uno strumento attivo; doppio clic con uno strumento attivo; eliminazione con conferma e annullamento; cartella chiusa, salvata e riaperta; riga trascinata fuori dalla cartella; passaggio tra editor visuale e testuale; slider animato e tabella nello stesso documento della cartella; passaggio allo spazio 3D durante una costruzione.
