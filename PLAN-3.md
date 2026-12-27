# Fase 3: valutazione numerica, dipendenze, classificazione

> **NOTA PER L'UTENTE (l'agente la ignori)**
> Modello: **serve Qwen3.8-Flash-Next**. Semantica di liste, tratti e ricorsione vettoriale: facile sbagliare in modo silenzioso.

Leggi `CLAUDE.md` e `docs/STATE.md`. Nessun test: vedi `CLAUDE.md`.

## Obiettivo

Dato un insieme di righe, sapere per ciascuna cosa rappresenta e poterla calcolare su array NumPy. Solo `core/`.

## File da creare

- `core/values.py`: rappresentazione dei valori
- `core/builtins.py`: funzioni riservate su NumPy
- `core/evaluator.py`: valutazione vettoriale
- `core/workspace.py`: insieme delle righe, simboli, dipendenze
- `core/classify.py`: tipo di ogni riga

## Valori

Convenzione unica, da rispettare ovunque. `S` è l'asse dei campioni (1 oppure N):

- numero: array `(S,)`
- lista: array `(n, S)`, asse 0 = elementi
- punto: tupla di 2 o 3 valori numerici; lista di punti: tupla di array `(n, S)`
- booleano: come il numero, `dtype=bool`
- colore: tupla r, g, b in 0..1

`@dataclass Value(kind, data, is_list)`. Un numero `(S,)` si combina con una lista `(n, S)` per broadcasting naturale. Due liste di lunghezza diversa si troncano alla più corta.

Regole:
- Fuori dominio → `NaN`. Mai numeri complessi.
- Un confronto con `NaN` è falso.
- `a^b` con `a<0`: definito se `b` è intero, oppure se nell'AST l'esponente è una frazione costante `p/q` con `q` dispari (`x^(1/3)` di -8 è -2).
- `0^0 = 1`. `x/0` è non definito. `mod(a,b)` ha il segno di `b`.
- `!` usa la funzione gamma, non definito sugli interi negativi.
- Punti: somma, differenza, prodotto per scalare; altrimenti errore con messaggio chiaro.

## Evaluator

```python
def evaluate(node: Node, env: Env) -> Value
```

`Env` contiene: variabili campionate (`x`, `y`, `z`, `t`, `u`, `v`, `r`, `theta`), variabili locali, accesso al workspace.

- **Tratti**: porta con te una maschera `active` dei campioni vivi. Un ramo si valuta solo se almeno un campione attivo lo sceglie. Questo permette la **ricorsione**: `f(n) = {n<=1: 1, n f(n-1)}` termina quando nessun campione è più attivo.
- Limite di ricorsione: 500 chiamate, poi `MathError`. Alza `sys.setrecursionlimit` una sola volta, all'avvio, quanto serve.
- **Liste per comprensione**: ciclo Python sugli elementi, limite totale 10.000 elementi. Il primo indice è quello che varia più velocemente.
- **Sommatorie**: estremi arrotondati all'intero; se gli estremi non dipendono dai campioni, vettorizza a blocchi; limite 1.000.000 di termini. Estremo superiore minore dell'inferiore: 0 per `sum`, 1 per `prod`.
- `with`: ambiente locale che copre i nomi globali.
- `Derivative`, `Prime`, `Integral`: per ora differenze centrali con passo `h = cbrt(eps) * max(1, |x|)` e quadratura di Gauss-Legendre a 32 nodi. La fase 9 li sostituirà: isola le due funzioni in `core/calculus.py`.
- Il costo totale è limitato: un contatore di operazioni nell'`Env` interrompe la valutazione oltre una soglia, con errore "espressione troppo pesante".

## Workspace

Righe identificate da `id` intero stabile.

```python
class Workspace:
    def set_line(self, id: int, text: str) -> None
    def remove_line(self, id: int) -> None
    def set_order(self, ids: list[int]) -> None
    def update(self) -> set[int]          # id delle righe cambiate, dipendenti inclusi
    def info(self, id: int) -> LineInfo   # kind, node risolto, errore, dipendenze
    def set_number(self, id: int, value: float) -> None   # slider: evita il parsing
```

- Un nome definito due volte: errore su **entrambe** le righe, che nomina l'altra.
- Dipendenze circolari tra variabili: errore su tutte le righe del ciclo. Una funzione che richiama sé stessa è ammessa.
- Nome sconosciuto: errore con attributo `missing: list[str]`, così l'interfaccia può proporre di creare lo slider.
- Risolvi `CallOrMul` ora che i simboli sono noti: chiamata se il nome è una funzione, prodotto se è una variabile. Con più argomenti e nome non-funzione: errore.
- `x, y, z, r, theta, t` non si possono definire come variabili. I parametri di funzione possono avere qualunque nome e coprono i globali.
- Mantieni in cache i valori delle righe che non dipendono da variabili campionate; invalida solo i dipendenti.

## Classificazione

`LineKind`: `EMPTY, NUMBER_DEF` (slider se il lato destro è un letterale, anche negativo), `VALUE_DEF, FUNCTION_DEF, VALUE, EXPLICIT_Y, EXPLICIT_X, POLAR, PARAMETRIC, POINT, IMPLICIT, INEQUALITY, REGRESSION, ACTION, SURFACE_Z, PARAMETRIC_CURVE_3D, PARAMETRIC_SURFACE, IMPLICIT_3D, POINT_3D, ERROR`.

Regole principali:
- `y = g(x)` ed espressione nuda in `x` → `EXPLICIT_Y`; `x = g(y)` → `EXPLICIT_X`; `r = g(theta)` → `POLAR`.
- `f(x) = ...` con un solo parametro di nome `x` → `FUNCTION_DEF` con `plot_as=EXPLICIT_Y`.
- `y = ...` con `y` anche a destra → `IMPLICIT`.
- Punto con `t` libera → parametrica; punto senza variabili libere → `POINT`.
- Confronto con `x` o `y` → `INEQUALITY`. `x^2+y^2=1` → `IMPLICIT`.
- `z` presente, oppure punto a 3 coordinate → tipi 3D. `u` e `v` libere in un punto 3D → superficie parametrica.
- Per le disuguaglianze esplicite (`y < g(x)`) conserva l'informazione: serve alla fase 6.
- Se il risultato è una lista, resta lo stesso tipo: si disegna una famiglia di curve.

## Test manuali

Come nella fase 2: comandi `python -c "..."` pronti da incollare, con risultato atteso.
