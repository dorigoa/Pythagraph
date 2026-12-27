# Fase 9: derivate, integrali, punti notevoli

> **NOTA PER L'UTENTE (l'agente la ignori)**
> Modello: **serve Qwen3.8-Flash-Next**. Derivazione automatica e ricerca robusta di zeri ed estremi.

Leggi `CLAUDE.md` e `docs/STATE.md`. Nessun test: vedi `CLAUDE.md`.

## Obiettivo

Sostituire i metodi provvisori della fase 3 con metodi precisi e mostrare zeri, estremi e intersezioni.

## File da creare o modificare

- `core/calculus.py`, `core/differentiate.py`, `core/simplify.py`
- `sampling/features.py`
- `ui/canvas2d.py`, `ui/controller.py`

## Derivate

Derivazione **simbolica** sull'AST, con ripiego numerico.

- `differentiate(node, var, workspace) -> Node | None`: regole di somma, prodotto, quoziente, potenza (i tre casi: esponente costante, base costante, generale), catena, tutte le funzioni riservate derivabili, funzioni utente (per sostituzione), tratti (ramo per ramo), restrizioni, sommatorie, `with`, componenti dei punti.
- `abs` → `sign`; `floor`, `ceil`, `round`, `sign` → 0 dove definite.
- `d/dx int(t=a(x), b(x), f(x,t))`: regola di Leibniz.
- Con gradi attivi, le trigonometriche portano il fattore π/180.
- `None` (ricorsione, casualità, funzioni di lista): differenze centrali con estrapolazione di Richardson.
- Semplificazione **leggera** e sicura: costanti, `0+a`, `1*a`, `0*a`, `a^1`. `0*a → 0` cambia il dominio: conserva le restrizioni avvolgendo il risultato nel dominio di `a`, se `a` può essere non definito.
- Cache per (nodo, variabile). Derivate fino al quarto ordine; oltre 5.000 nodi passa al metodo numerico.

## Integrali

- Gauss-Kronrod 7-15 adattivo, vettoriale sugli intervalli **e** sui campioni: gli estremi possono dipendere da `x`, un array.
- Tolleranza relativa 1e-10, assoluta 1e-12, massimo 2.000 suddivisioni in totale per campione.
- Estremi infiniti: sostituzione `t = u/(1-u^2)`. Estremi scambiati: cambio di segno.
- Singolarità integrabili agli estremi (`1/sqrt(t)` da 0): i nodi non toccano gli estremi; se la convergenza è lenta passa alla trasformazione tanh-sinh.
- Integrale divergente o non convergente: `NaN` e avviso sulla riga, **mai** un numero sbagliato mostrato come buono.
- Disegnando `y = int(t=0, x, f(t))` con estremo inferiore costante, somma gli integrali tra campioni consecutivi invece di ripartire ogni volta da zero.

## Punti notevoli

Per ogni curva `EXPLICIT_Y`/`EXPLICIT_X` visibile, nella vista corrente:
- intersezioni con gli assi, massimi e minimi locali, estremi di dominio e buchi (`(x^2-1)/(x-1)` in 1);
- intersezioni tra due curve, quando una è selezionata.

Metodo:
1. Parti dai campioni della fase 5: cambi di segno di `f`, di `f'`, di `f-g`.
2. Raffina con bisezione e Newton combinati, in `float64`, fino alla precisione macchina.
3. Radici doppie (`x^2`): cerca i minimi di `|f|`, poi verifica `|f|` sotto `1e-12 * scala`.
4. Scarta i cambi di segno sui poli: come nella fase 6, `|f|` deve diminuire.
5. Fondi i punti più vicini di 3 px. Massimo 100 per curva.

Visualizzazione: cerchietti grigi solo sulla curva selezionata o sotto il mouse; il clic fissa l'etichetta con le coordinate. Se il valore dista meno di 1e-12 relativo da un intero, da una frazione con denominatore fino a 100 o da un multiplo semplice di π, mostra anche quella forma preceduta da `≈`: è un riconoscimento numerico, non una dimostrazione.

Calcolo nel thread di lavoro, a priorità inferiore rispetto alle curve.
