# Fase 5: campionamento adattivo, parametriche, polari, punti

> **NOTA PER L'UTENTE (l'agente la ignori)**
> Modello: **serve Qwen3.8-Flash-Next**. Asintoti, discontinuità e calcolo in un thread separato sono i punti delicati.

Leggi `CLAUDE.md` e `docs/STATE.md`. Nessun test: vedi `CLAUDE.md`.

## Obiettivo

Curve corrette e fluide anche in presenza di asintoti e oscillazioni; curve parametriche, polari e punti trascinabili.

## File da creare o modificare

- `sampling/explicit.py` (riscrittura), `sampling/parametric.py`
- `render/points2d.py`
- `ui/compute.py`: calcolo in background
- `ui/canvas2d.py`, `ui/controller.py`

## Campionamento adattivo

Vettoriale, a livelli. Mai ricorsione punto per punto in Python.

1. Griglia iniziale: 1 campione ogni 2 px, ancorata a multipli interi del passo nel mondo, così la curva non "trema" durante lo spostamento. Aggiungi gli estremi delle restrizioni costanti.
2. A ogni livello valuta **in una sola chiamata** i punti medi di tutti gli intervalli attivi.
3. Un intervallo resta attivo se il punto medio dista dalla corda più di 0,25 px, oppure se la definizione cambia tra gli estremi (un `NaN` e un valore).
4. Massimo 8 livelli e 200.000 campioni per curva; al limite tieni quello che hai.
5. Intervallo definito/non definito: 20 bisezioni vettoriali per trovare il bordo, poi termina la curva lì. `sqrt(x)` deve toccare lo zero.

Rilevazione dei salti: dopo il raffinamento, un intervallo largo meno di 0,02 px con salto superiore a 2 px è sospetto.
- **Salto** (`floor(x)`): il salto non si riduce dimezzando l'intervallo → interrompi.
- **Asintoto** (`1/x`, `tan(x)`): i valori crescono in modulo avvicinandosi, con segni opposti → interrompi e prolunga ogni ramo in verticale fino al bordo della vista.
- **Curva ripida ma continua** (`atan(1000x)`): il salto si riduce → unisci.

Oscillazioni più fitte del pixel (`sin(1/x)`, `sin(1000x)` da lontano): se un gruppo di intervalli contigui raggiunge il limite dei livelli, disegna per ogni colonna di pixel un segmento verticale da minimo a massimo.

## Parametriche e polari

- `(f(t), g(t))`: intervallo di `t` nel modello della riga (campo nuovo in `ExpressionItem`, default 0..1, modificabile sotto la riga, estremi con espressioni come `2pi`).
- `r = f(theta)`: intervallo default 0..12π; se la funzione ha periodo 2π o 4π (confronto su 64 valori) fermati lì.
- Stesso raffinamento, con distanza dalla corda misurata in pixel nel piano. Griglia iniziale di 512 valori.
- Interrompi anche dove `f` o `g` hanno un salto, con lo stesso criterio.

## Punti

- `POINT` e liste di punti, limite 50.000. Disegno istanziato: cerchio pieno, cerchio vuoto, croce, quadrato, rombo; bordi sfumati nello shader.
- Opzione "unisci con linee" e "riempi poligono" per le liste. Il riempimento di poligoni concavi richiede triangolazione: implementa ear clipping per poligoni semplici fino a 2.000 vertici.
- Etichetta opzionale: testo con segnaposto `${a}` sostituito dal valore.
- **Trascinamento**: un punto è trascinabile se ogni coordinata è un letterale oppure uno slider. Trascinando aggiorni il testo della riga o lo slider. Se una coordinata è bloccata, si muove solo nell'altra direzione. Area di presa: 12 px logici. Ha precedenza sullo spostamento della vista.

## Traccia

Tenendo premuto su una curva compare un punto con le coordinate, che segue il cursore lungo la curva. Il valore si ricalcola con la funzione, non si interpola dai segmenti.

## Calcolo in background

- Un solo thread di lavoro. Il thread dell'interfaccia prepara un'**istantanea immutabile** (AST risolti e valori delle variabili) e la invia; il lavoratore non tocca mai `Workspace` né Qt.
- Ogni richiesta ha un numero crescente per riga. Il lavoratore scarta le richieste superate prima di iniziarle e controlla l'annullamento a ogni livello di raffinamento.
- I risultati arrivano al thread dell'interfaccia con un segnale Qt. Scarta quelli con numero vecchio.
- Durante spostamento e zoom, disegna subito la geometria vecchia trasformata con la nuova vista, poi sostituiscila.
- Alla chiusura il thread termina entro 1 secondo.

## Trappole

- Confronta le distanze in **pixel**, non nel mondo: gli assi possono avere scale diverse.
- `NaN` nei confronti è sempre falso: scrivi i test come "non (d <= soglia)" dove serve.
- Una funzione costante a tratti come `sign(x)` ha un punto isolato in 0: non deve bloccare il raffinamento.
