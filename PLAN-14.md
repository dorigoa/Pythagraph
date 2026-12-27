# Fase 14: geometria dinamica

> **NOTA PER L'UTENTE (l'agente la ignori)**
> Modello: **Qwen4 è sufficiente**. Tanti casi, ma ognuno semplice.

Leggi `CLAUDE.md` e `docs/STATE.md`. Nessun test: vedi `CLAUDE.md`.

## Obiettivo

Costruire figure con strumenti da disegno, in cui trascinare un punto aggiorna tutto ciò che ne dipende.

## Principio

Nessun motore separato: **ogni oggetto geometrico è una riga** del documento. Lo strumento "circonferenza" crea la riga `c_1 = circle(P_1, P_2)`. Dipendenze, cronologia, salvataggio e trascinamento sono già risolti dal workspace.

## File da creare o modificare

- `core/geometry.py`: tipi e costruzioni
- `core/names.py`, `core/values.py`, `core/evaluator.py`, `core/classify.py`
- `sampling/geometry.py`
- `ui/tools.py`, `ui/toolbar.py`, `ui/canvas2d.py`

## Nuovi valori e funzioni

- Oggetti: `segment(P, Q)`, `line(P, Q)`, `ray(P, Q)`, `vector(P, Q)`, `circle(C, P)`, `circle(C, r)`, `arc(P, Q, R)`, `polygon(P, Q, ...)`, `polygon(L)`, `angle(P, V, Q)`.
- Costruzioni: `midpoint`, `parallel(l, P)`, `perpendicular(l, P)`, `bisector(P, V, Q)`, `intersection(a, b, n)`, `glider(oggetto, t)`.
- Misure: `length`, `area`, `perimeter`, `radius`, `slope`, `distance`, valore di `angle` nell'unità impostata.
- Trasformazioni: `translate(o, v)`, `rotate(o, C, angolo)`, `reflect(o, l)`, `dilate(o, C, k)`.

`length` esiste già per le liste: distingui in base al tipo dell'argomento.

## Intersezioni

- Tutte le coppie tra segmenti, rette, semirette, circonferenze e archi. `n` sceglie quale soluzione.
- L'ordine delle soluzioni deve essere **stabile**: lungo la direzione della retta, oppure, per due circonferenze, secondo il segno del prodotto vettoriale rispetto alla linea dei centri. Mai per coordinata x: i punti si scambierebbero durante il trascinamento.
- Nessuna intersezione: valore non definito. Il punto e i suoi dipendenti spariscono e ritornano quando la soluzione esiste di nuovo.
- Tangenza: tolleranza relativa 1e-12 sul discriminante.

## Strumenti

Barra a sinistra del grafico, visibile a richiesta: selezione, punto, segmento, retta, semiretta, circonferenza, arco, poligono, angolo, punto medio, parallela, perpendicolare, bisettrice, intersezione, trasformazioni, testo.

- Clic su zona vuota: crea un punto. Clic su un punto esistente: lo riusa. Clic su un oggetto: crea un `glider` vincolato. Clic vicino all'incrocio di due oggetti: crea l'intersezione.
- Anteprima dell'oggetto durante la costruzione, Esc annulla.
- Un'operazione dello strumento = un solo passo di annullamento, anche se crea più righe.
- Aggancio opzionale alla griglia.
- Selezione multipla con Shift e con riquadro. Eliminando un oggetto con dipendenti chiedi conferma e indica quanti sono.
- Nomi automatici: punti `P_1, P_2...`, altri oggetti con lettera propria. L'etichetta mostrata sul grafico è separata dal nome.
- Le righe create dagli strumenti finiscono in una cartella "Geometria" (tipo di elemento nuovo, che la fase 15 completerà): per ora basta un'intestazione richiudibile.

## Disegno

- Rette e semirette tagliate ai bordi della vista in `float64`.
- Circonferenze: 1 segmento ogni 3 px di arco, tra 32 e 4.096; se il raggio supera 100 schermi campiona solo l'arco visibile.
- Angoli: archetto con valore, quadratino per l'angolo retto (tolleranza 1e-9).
- Presa del mouse: distanza in pixel dall'oggetto; i punti hanno precedenza sulle linee.
