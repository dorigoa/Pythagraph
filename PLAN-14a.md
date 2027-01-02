# Fase 14a: oggetti geometrici e calcolo

> **NOTA PER L'UTENTE (l'agente la ignori)**
> Modello: **Qwen4 è sufficiente**. È la prima di tre tappe (14a, 14b, 14c), una sessione ciascuna.
> Alla fine le figure si costruiscono scrivendo le formule nelle righe. Gli strumenti da disegno arrivano nella 14c.

Leggi `CLAUDE.md` e `docs/STATE.md`. Nessun test: vedi `CLAUDE.md`.
Branch: `fase-14a`, da `main` aggiornato. Non leggere gli altri piani.

## Obiettivo

Nessun motore separato: **ogni oggetto geometrico è una riga**, per esempio `c_1 = circle(P_1, P_2)`. Dipendenze, cronologia, salvataggio e trascinamento dei punti letterali sono già risolti dal workspace e dal controller: non riscriverli.

Segui l'ordine dei blocchi e fai **commit e push dopo ognuno**.

## File da creare o modificare

- nuovi: `core/geometry.py` (calcolo puro), `sampling/geometry.py` (da oggetto a segmenti)
- `core/names.py`, `core/values.py`, `core/builtins.py`, `core/classify.py`, `core/workspace.py`, `core/differentiate.py`, `ui/controller.py`, `ui/compute3d.py`, `ui/strings.py`

`builtins.py` è già lungo: le funzioni nuove stanno in `core/geometry.py` e vengono solo registrate in `BUILTINS`.

## Blocco 1: correzione di un errore esistente

In `core/builtins.py`, `expect_point` restituisce già la tupla delle coordinate, ma `_distance`, `_midpoint`, `_segment` e `_triangle` scrivono `pa.data`, `pa.is_list` e `p.data`: ogni chiamata solleva `AttributeError`. Usa la tupla per le coordinate e `args[i].is_list` per sapere se è una lista.
L'errore è grave anche per le altre righe: `_globals_snapshot` in `ui/compute.py` intercetta solo `MathError`.

## Blocco 2: il nuovo tipo di valore

- `KIND_GEOMETRY` in `core/values.py`, con un `GeometrySpec` immutabile: `shape` (`segment`, `line`, `ray`, `vector`, `circle`, `arc`, `polygon`, `angle`) e i numeri `float64` che servono. Solo piano: punti 2D.
- Un oggetto è **uno solo**: punti in lista o coordinate che dipendono da `x`, `y`, `t` danno una `MathError` chiara. Unica eccezione: `polygon(L)` con una lista di punti.
- Una coordinata non definita (`NaN`) rende non definito l'oggetto, e così tutto ciò che ne dipende: nessun errore rosso, la figura sparisce e poi ritorna.
- Controlla **ogni** punto che legge `Value.data` senza guardare `kind`: `sample_count`, `_size` e `_stack` in `core/evaluator.py`, `.x`, indici, `combine`, `_format_value` nel controller. Con un oggetto geometrico devono dare una `MathError`, mai un'altra eccezione. Un oggetto deve poter passare come argomento di una funzione dell'utente: `f(P) = circle(P, 1)`.

## Blocco 3: funzioni

I nomi nuovi vanno in `core/names.py` (insieme `GEOMETRY_NAMES`), e in `_NOT_DIFFERENTIABLE` di `core/differentiate.py`. Lexer, LaTeX e scorciatoie di MathLive li ricavano da lì: non toccarli.

**Oggetti**
- `segment(P, Q)`, `line(P, Q)`, `ray(P, Q)`, `vector(P, Q)`. Con `P = Q`: non definito.
- `circle(C, P)` oppure `circle(C, r)`, secondo il tipo del secondo argomento. Raggio ≤ 0: non definito.
- `arc(P, Q, R)`: arco da `P` a `R` che passa per `Q`. Punti allineati: non definito.
- `polygon(P, Q, R, ...)` o `polygon(L)`: almeno 3 punti.
- `angle(P, V, Q)`: il valore è un **numero**, l'angolo convesso da 0 a π in `V`, nell'unità impostata (`builtins.angle_scale()`), così si può usare nei calcoli.

`segment` e `vector` con punti **3D** restano come oggi (elenco di due punti). Con punti 2D diventano `KIND_GEOMETRY`: adegua `compute_points` in `ui/compute3d.py`, che nello spazio 3D deve continuare a disegnarli sul piano `z = 0`.

**Costruzioni**
- `midpoint(P, Q)` (esiste) e `midpoint(s)` di un segmento.
- `parallel(l, P)`, `perpendicular(l, P)`: rette; `l` può essere retta, segmento, semiretta o vettore.
- `bisector(P, V, Q)`: retta per `V` che divide a metà l'angolo.
- `intersection(a, b)` e `intersection(a, b, n)`: punto, `n` vale 1 se manca.
- `glider(oggetto, t)`: punto vincolato. Segmento, vettore, arco: `t` da 0 a 1, limitato agli estremi. Retta: `P + t(Q-P)`. Semiretta: come la retta con `t ≥ 0`. Circonferenza: `t` in giri, a partire dalla direzione `+x`. Poligono: frazione del perimetro.

**Misure** (numeri): `length` di segmento, vettore o arco (per le **liste** resta com'è: scegli in base a `args[0].kind`), `perimeter` e `area` di circonferenza e poligono, `radius` di circonferenza e arco, `slope` di retta, segmento, semiretta o vettore (verticale: non definito), `distance` (esiste). Tipo sbagliato: `MathError` che dice cosa serve.

**Trasformazioni** di un punto o di un oggetto: `translate(o, v)` con `v` vettore o punto, `rotate(o, C, angolo)` nell'unità impostata, antioraria, `reflect(o, l)`, `dilate(o, C, k)`. Il risultato ha la stessa forma dell'argomento. `k` negativo è ammesso; `k = 0`: non definito per gli oggetti.

## Blocco 4: intersezioni

- Tutte le coppie tra segmenti, vettori, rette, semirette, circonferenze e archi. Con un poligono: `MathError`.
- Calcola le soluzioni sul **supporto** (la retta o la circonferenza intera), numerale, scegli la `n`, e solo dopo controlla che stia dentro il segmento, la semiretta o l'arco. Se è fuori, non è definita. Così un punto non si scambia mai con l'altro durante il trascinamento.
- Ordine con retta e circonferenza: lungo la direzione della retta. Con due circonferenze: prima quella a sinistra del vettore dal centro di `a` al centro di `b`. Mai per coordinata x.
- Parallele o coincidenti: non definito. Tangenza: discriminante entro 1e-12 **relativo** alla scala dei dati vale zero, e le due soluzioni coincidono.
- `n` diverso da 1 e 2: `MathError`.

## Blocco 5: disegno semplice

- Nuovo `LineKind.GEOMETRY` in `core/classify.py`: riga il cui lato destro (o l'intera riga) è una chiamata a un oggetto, una costruzione o una trasformazione. Le misure restano valori. `segment` e `vector` scritti **senza nome** hanno già `SEGMENT_3D`: lascialo e rendilo disegnabile anche nel piano.
- Il risultato può essere un punto (`midpoint`, `intersection`, `glider`, `translate` di un punto) o un oggetto: decide il **valore**, non la sintassi.
- Calcola queste righe direttamente nel controller con `ws.value(id)`, come fa già `STAT_PLOT` in `_resample`, non nel thread: sono veloci e così seguono il mouse.
- Per `angle` il valore è un numero, mentre il disegno ha bisogno dei tre punti: aggiungi a `Workspace` un metodo `geometry(id)` che in quel caso valuta gli argomenti. In questa tappa `angle` mostra solo il numero.
- `sampling/geometry.py`: segmenti e lati dei poligoni così come sono; rette e semirette tagliate in `float64` ai bordi della vista allargata di una schermata per lato; circonferenze e archi con 256 segmenti. Le figure si rifanno quando cambia la vista.
- I punti calcolati si disegnano come gli altri punti ma non si trascinano.
- Testo sotto la riga: coordinate per i punti, niente per gli oggetti, «non definito» se manca la soluzione.
- Spazio 3D: a parte `segment` e `vector`, la riga dice che si disegna solo nel piano.

## Fine della tappa

Aggiorna `docs/STATE.md`: interfacce nuove, elenco dei nomi riservati aggiunti (un documento vecchio con `area` letto come `a·r·e·a` ora cambia significato), e tra i problemi noti che mancano 14b (disegno fine e mouse) e 14c (strumenti).
Nei test manuali, passo per passo, dai le righe esatte da scrivere. Includi: `distance((0,0),(3,4))` uguale a 5; triangolo con tre punti letterali, punto medio e perpendicolare che seguono un punto trascinato; circonferenza e retta che si separano e si ritrovano; due circonferenze con entrambe le intersezioni, trascinando un centro tutto intorno all'altro; `area` e `perimeter`; `rotate` in gradi e in radianti; `length` di una lista e di un segmento; un errore voluto (`radius` di un segmento); le stesse righe nell'editor visuale e in quello testuale; salvataggio e riapertura. Avvisa che `r`, `t`, `u`, `v` sono nomi riservati: per un raggio usa `R` o `r_1`.
