# Fase 2: linguaggio matematico (lexer, parser, AST)

> **NOTA PER L'UTENTE (l'agente la ignori)**
> Modello: **serve Qwen3.8-Flash-Next**. È la base di tutto: un errore di grammatica qui si paga in ogni fase successiva.

Leggi `CLAUDE.md` e `docs/STATE.md`. Nessun test: vedi `CLAUDE.md`.

## Obiettivo

Trasformare una riga di testo in un AST con posizioni nel sorgente. Solo `core/`: nessuna interfaccia, nessun calcolo.

## File da creare

- `core/lexer.py`, `core/ast.py`, `core/parser.py`
- `core/names.py`: elenco di funzioni e costanti riservate
- `core/printer.py`: da AST a testo, con il minimo di parentesi

## Token

- Numeri: `12`, `.5`, `3.`, `1e-3`. Attenzione: `2e` seguito da un non-numero è `2 * e`; `1...5` è un intervallo, non `1.` seguito da `..5`.
- Operatori: `+ - * / ^ = < > <= >= ~ -> ! ' , : ; . ... ( ) [ ] { } |`
- Alias Unicode: `·` `×` → `*`, `÷` → `/`, `−` → `-`, `≤` `≥`, `→`, `π`, `θ`, `√`, `∞`, `²` `³`.
- Nomi: **una lettera** (latina o greca) con pedice opzionale: `a`, `x_1`, `v_max`, `θ_0`. Il pedice prende tutte le lettere e cifre consecutive dopo `_`.
- Una sequenza di lettere si divide con la regola della corrispondenza più lunga tra nomi riservati e lettere singole: `xy` → `x`, `y`; `asin` → `asin`; `xsin(x)` → `x`, `sin`. I nomi greci per esteso (`theta`, `alpha`, ...) valgono come lettera.

Ogni token porta `start` e `end`.

## Grammatica, dalla precedenza più bassa

1. Riga: `espr -> espr` (azione), `espr ~ espr` (regressione), `espr = espr`, catena di confronti, espressione.
2. Confronti a catena: `0 < x <= 1` → `Compare([0, x, 1], ["<", "<="])`.
3. `+ -`
4. `* /` e **moltiplicazione implicita**, stessa precedenza, associativi a sinistra: `1/2x` vale `(1/2)*x`.
5. Meno unario: `-x^2` vale `-(x^2)`.
6. `^`, associativo a destra, esponente con segno ammesso: `2^-x`, `x^2^3 = x^(2^3)`.
7. Postfissi: `!`, `[indice]`, `.x` `.y` `.z`, `{restrizione}`, chiamata.
8. Primari.

La moltiplicazione implicita scatta tra due fattori adiacenti quando il secondo inizia con numero, nome, `(`, `[` o `|` di apertura. Un `[` attaccato a un'espressione è un indice, non un prodotto.

### Costrutti

| Sintassi | Significato |
|---|---|
| `sin(x)` | funzione riservata; parentesi obbligatorie |
| `sin^2(x)` | `(sin(x))^2`; `sin^-1(x)` è l'arcoseno; altri esponenti: potenza del risultato |
| `log_2(x)`, `log(x)`, `ln(x)` | base 2, base 10, naturale |
| `f(x)` | nodo `CallOrMul`: chiamata se `f` è una funzione, altrimenti prodotto. Si decide nella fase 3 |
| `f'(x)`, `f''(x)` | derivata prima, seconda |
| `d/dx expr` | derivata; prende il termine moltiplicativo che segue |
| `(a, b)`, `(a, b, c)` | punti |
| `[1, 2, 3]`, `[1...10]`, `[0, 0.5...5]` | liste e intervalli |
| `[i^2 for i=[1...5], j=L]` | lista per comprensione |
| `L[2]`, `L[1...3]`, `L[L>2]` | indice da 1, sottolista, filtro |
| `{x>0: x, x<-1: 2, 3}` | funzione a tratti; l'ultimo ramo senza condizione è "altrimenti" |
| `{x>0}` da solo | 1 se vero, altrimenti non definito |
| `x^2 {0<x<2}` | restrizione di dominio; più restrizioni accostate si combinano con "e" |
| `abs(x)` e `\|x\|` | valore assoluto |
| `sum(n=1, 10, n^2)`, `prod(...)`, `int(t=0, x, t^2)` | sommatoria, produttoria, integrale |
| `f(a) with a=3` | sostituzione locale |

Per `|...|`: un `|` è di apertura se il parser aspetta un fattore, di chiusura se ne ha appena concluso uno e c'è un `|` aperto. I casi ambigui annidati richiedono `abs()`.

`{` dopo un'espressione completa è una restrizione se il contenuto è solo un confronto; se contiene `:` è un prodotto implicito per una funzione a tratti.

## AST

`@dataclass(frozen=True, slots=True)`, tutti con `start`, `end` esclusi dal confronto (`field(compare=False)`):

`Num, Name, Unary, Binary, Compare, Call, CallOrMul, Prime, Derivative, Point, ListLit, ListRange, ListComp, Index, Member, Piecewise, Restrict, Reduce (sum/prod), Integral, With, Factorial, Equation, Regression, Action, ActionList`.

Aggiungi `walk(node)` e `transform(node, fn)`.

`ActionList`: `a->a+1, b->0`.

## Nomi riservati

- Trigonometriche, inverse e iperboliche: `sin cos tan sec csc cot`, versioni `a...`/`arc...`, `...h`.
- `exp ln log sqrt cbrt nthroot abs sign floor ceil round mod gcd lcm min max nCr nPr`
- Liste: `mean median total length stdev stdevp var quantile sort unique join shuffle random count corr`
- Punti e colori: `distance midpoint rgb hsv`
- Costanti: `pi e tau infinity`; `i` è un nome normale.

## API

```python
def parse(text: str) -> Node: ...        # solleva MathError
def to_text(node: Node) -> str: ...      # parse(to_text(n)) == n
```

## Trappole

- Parser a discesa ricorsiva scritto a mano (Pratt per gli operatori), nessuna libreria di parsing.
- Limita l'annidamento a 200 livelli con un `MathError`, non con un `RecursionError`.
- I messaggi devono aiutare: "manca una parentesi chiusa", "atteso un valore dopo +", non "unexpected token".
- `x` e `×` sono caratteri diversi.
- Testo vuoto o di soli spazi: nodo `Empty`, non errore.

## Test manuali

Questa fase non ha interfaccia: suggerisci all'utente comandi `python -c "..."` pronti da incollare, con il risultato atteso.
