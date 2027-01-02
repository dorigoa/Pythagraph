# Fase 14b: disegno geometrico e mouse

> **NOTA PER L'UTENTE (l'agente la ignori)**
> Modello: **Qwen4 è sufficiente**. Da iniziare solo dopo che la 14a è approvata e in `main`.

Leggi `CLAUDE.md` e `docs/STATE.md`. Nessun test: vedi `CLAUDE.md`.
Branch: `fase-14b`, da `main` aggiornato. Non leggere gli altri piani.

## Obiettivo

Figure disegnate bene a ogni zoom, e mouse che le riconosce: selezionare un oggetto, trascinare un punto vincolato, mostrare le etichette.

Segui l'ordine dei blocchi e fai **commit e push dopo ognuno**.

## File da creare o modificare

- nuovo: `ui/picking.py` (quale riga sta sotto il mouse; niente widget)
- `sampling/geometry.py`, `core/geometry.py`, `ui/controller.py`, `ui/canvas2d.py`, `ui/export.py`, `ui/strings.py`

`controller.py` supera 2.600 righe: la parte nuova va in un modulo `ui/geometry_rows.py` a cui il controller delega, non dentro il controller.

## Blocco 1: disegno

- **Circonferenze e archi**: 1 segmento ogni 3 pixel di arco, tra 32 e 4.096. Se il raggio supera 100 schermate campiona solo la parte visibile, calcolando in `float64` rispetto al punto della curva più vicino al centro della vista: a zoom elevato deve restare liscia.
- **Rette e semirette**: restano tagliate ai bordi come nella 14a.
- **Assi logaritmici**: una retta non è più dritta. Taglia prima, poi suddividi in 256 parti; le parti con coordinate ≤ 0 non si disegnano.
- **Poligoni**: interno colorato semitrasparente con `triangulate_polygon`, come fanno già i punti con «riempi», e lo stesso limite di punti.
- **Vettori**: punta di freccia di 10 pixel, costruita in pixel.
- **Angoli**: archetto di raggio 24 pixel tra i due lati, con il valore accanto; quadratino se l'angolo è retto (tolleranza 1e-9). Costruisci in pixel anche questo, seguendo le direzioni dei lati sullo schermo, perché i due assi possono avere scale diverse.
- Colore, spessore, trattino, opacità e visibilità vengono dallo stile della riga. Controlla che anche l'esportazione PNG e SVG disegni tutto.

## Blocco 2: riconoscere l'oggetto sotto il mouse

- `picking.py`: date le figure disegnate in pixel e la posizione del mouse, restituisce la riga più vicina. **Distanza punto-segmento**, non distanza dai vertici: `_pick_curve` oggi guarda solo i vertici, quindi una retta con due soli vertici non si prenderebbe mai.
- Entro 10 pixel logici. I punti hanno la precedenza sulle linee anche se la linea è più vicina. L'interno di un poligono conta solo se non c'è altro.
- Usa la stessa funzione per le curve normali. Il comportamento di oggi non cambia: clic su una curva mostra i punti notevoli, pressione lunga avvia il tracciamento. Sugli oggetti geometrici la pressione lunga non fa nulla (non hanno un `TraceInfo`).

## Blocco 3: selezione di un oggetto

- Clic su un oggetto geometrico o su un punto: si evidenzia con un contorno più largo e chiaro sotto la figura, e il pannello porta in vista la sua riga **senza** togliere il fuoco al grafico. Se al contratto `PanelApi` manca un metodo per questo, aggiungilo a **entrambi** i pannelli.
- Clic su zona vuota: nessuna selezione.
- La selezione non è una modifica: niente passo di annullamento, niente nel file salvato.

## Blocco 4: trascinare

- **Punto vincolato**: una riga `G = glider(oggetto, numero)` o `glider(oggetto, slider)` si trascina. Aggiungi in `core/geometry.py` la funzione inversa, che proietta il mouse sull'oggetto e restituisce `t`; il controller riscrive il numero o muove lo slider, come fa già per le coordinate di un punto (`_coord_mode`, `_replace_literal`). Un trascinamento è un solo annullamento.
- Su una circonferenza il punto non deve saltare quando passa da 1 a 0 giri.
- Su un oggetto non definito non c'è maniglia.
- **Punti calcolati** (intersezioni, punti medi): non si trascinano. Il cursore del mouse diventa una mano solo su ciò che si può trascinare.
- Se un punto trascinato passa vicino a un altro, continua a muoversi quello preso all'inizio.

## Blocco 5: etichette

- Il campo «etichetta» delle opzioni, oggi solo per `LineKind.POINT`, compare anche per i punti calcolati e per gli oggetti (accanto al centro del segmento, al bordo della circonferenza, al baricentro del poligono).
- L'etichetta è separata dal nome della riga e resta quando l'oggetto torna a essere definito.

## Fine della tappa

Aggiorna `docs/STATE.md`: interfacce di `picking.py` e `geometry_rows.py`, e tra i problemi noti che manca la 14c (strumenti).
Nei test manuali, passo per passo, con le righe esatte da scrivere, includi: circonferenza di raggio 1 ingrandita moltissimo sul bordo; circonferenza di raggio un milione vista da vicino; retta spostando la vista velocemente; angolo che passa da 89 a 90 gradi; assi con scale diverse; assi logaritmici; clic su una retta lontano dai suoi due punti; punto sopra una linea; punto vincolato fatto girare più volte sulla circonferenza, poi un solo annullamento; oggetto che sparisce e ritorna con la sua etichetta; esportazione SVG; clic e pressione lunga su una curva normale, che devono fare quello che facevano prima.
