# Fase 12a: traduttore da espressioni a WGSL

> **NOTA PER L'UTENTE (l'agente la ignori)**
> Modello: **serve Qwen3.8-Flash-Next**. È la prima di tre tappe (12a, 12b, 12c), una sessione ciascuna.
> Tutta la fase 12 è facoltativa: se questa tappa non converge, passa alla 13.

Leggi `CLAUDE.md` e `docs/STATE.md`. Nessun test: vedi `CLAUDE.md`.
Branch: `fase-12a`, da `main` aggiornato. Non leggere gli altri piani.

## Obiettivo

Tradurre l'AST in codice WGSL e mostrare all'utente se una riga è traducibile. In questa tappa **nessun disegno cambia**: il codice generato non viene ancora usato per calcolare.

Scrivi i file man mano, nell'ordine elencato. Non progettare tutto prima di scrivere.

## File da creare o modificare

1. `codegen/__init__.py`, `codegen/runtime.py`: funzioni WGSL di supporto, in una stringa Python come gli altri shader
2. `codegen/wgsl.py`: generatore
3. `render/shader_check.py`: compilazione di controllo
4. `ui/main_window.py`, `ui/controller.py`, `ui/strings.py`: menu Aiuto

`codegen/` importa solo `core/`: né Qt, né wgpu, né NumPy oltre ai tipi. `render/` riceve solo testo WGSL.

## Interfaccia di `codegen/wgsl.py`

```python
@dataclass(frozen=True)
class CompiledShader:
    source: str                 # runtime necessario + funzioni generate, senza entry point
    uniforms: tuple[str, ...]   # nomi degli slider, nell'ordine dell'uniform buffer
    node_count: int

@dataclass(frozen=True)
class Unsupported:
    reason: str                 # italiano, per l'utente

compile_expr(node, variables, ws) -> CompiledShader | Unsupported
compile_condition(atomics, variables, ws) -> CompiledShader | Unsupported
uniform_values(compiled, ws) -> list[float]
```

- `variables`: sottoinsieme ordinato di `("x", "y", "z")`.
- `compile_expr` genera `fn f(x: f32, y: f32, z: f32) -> vec2f`: valore, e validità `1.0` o `0.0`.
- `compile_condition` riceve le terne di `_atomic_comparisons` (`ui/compute.py`) e genera `fn cond(x: f32, y: f32, z: f32) -> bool`, congiunzione di tutte. Un confronto con un lato non valido è falso, come in `core/values.compare`.
- Le funzioni leggono gli slider da `params: array<vec4f, 16>`, dichiarato come uniform in `@group(0) @binding(1)`. Massimo 64 slider, altrimenti `Unsupported`.

## Il problema del NaN

WGSL può assumere che `NaN` e infiniti **non esistano**: `x != x` può essere eliminato. Ogni sottoespressione genera quindi **due** variabili, valore e validità:

```wgsl
// sqrt(x) + 1/y
let v1 = x;                                  let k1 = true;
let v2 = sqrt(max(v1, 0.0));                 let k2 = k1 && (v1 >= 0.0);
let v3 = y;                                  let k3 = true;
let v4 = 1.0 / select(v3, 1.0, v3 == 0.0);   let k4 = k3 && (v3 != 0.0);
let v5 = v2 + v4;                            let k5 = k2 && k4;
```

- Ogni operazione rischiosa riceve sempre un argomento sicuro (`max`, `select`, `clamp`).
- Un risultato con `abs(v) > 1e30` diventa non valido, e il valore va sostituito con `0.0`.
- Argomento di `exp`, `sinh`, `cosh` limitato a ±80 (oltre +80: non valido). Argomento di `tanh` limitato a ±20.

## Regole del generatore

- Forma SSA: una coppia `vN`, `kN` per nodo, con riuso delle sottoespressioni uguali. Nessun nome dell'utente compare nel testo WGSL.
- **Slider** (`LineKind.NUMBER_DEF`): letti dall'uniform, mai scritti nel testo. Perciò **non** usare `_inline_variables`, che li sostituisce con numeri. Le altre definizioni (`VALUE_DEF`) si espandono in linea.
- **Costanti**: una sottoespressione di soli numeri si calcola in Python in `float64`, così nel testo non compaiono divisioni costanti per zero. Si scrivono con esponente e suffisso (`1.5e0f`). Oltre `1e30`, o `infinity`: `Unsupported`.
- **Funzioni utente** (`ws.function_defs()`, che contiene anche le variabili, con parametri vuoti): espansione in linea; ricorsione o più di 20.000 nodi: `Unsupported`.
- **`CallOrMul`**: chiamata se il nome è una funzione, altrimenti prodotto, come `_call_or_mul` in `core/evaluator.py`.
- **Potenze**: stesse regole di `core/values.power` e `_odd_fraction`. Esponente intero costante fino a 16: moltiplicazioni ripetute. Frazione con denominatore dispari: gestione del segno. Altrimenti `pow` con base positiva; base negativa valida solo con esponente intero. `0^0 = 1`; zero con esponente negativo non è valido.
- **`mod`**: `a - b * floor(a / b)`, non l'operatore `%`.
- **`round`**: metà lontano dallo zero, come `core/builtins.py`. Il `round` di WGSL arrotonda al pari.
- **Angoli**: applica `builtins.angle_scale()` agli ingressi e alle uscite elencati in `_ANGLE_INPUT` e `_ANGLE_OUTPUT`.
- **`log`** è in base 10; `ln` naturale; `log_2`, `log_a` come `_log_base`.
- **Tratti** (`Piecewise`, `Restrict`): `select` annidati, vince il primo ramo vero. WGSL valuta tutti i rami, quindi tutti devono essere sicuri. Nessun ramo vero: non valido.
- **Sommatorie e prodotti** con estremi costanti: ciclo, massimo 256 termini (1024 in totale se annidati). Estremi invertiti: elemento neutro.
- **Derivate**: usa `ws.deriver()`; se restituisce `None`, `Unsupported`.

`Unsupported` con il motivo per tutto il resto: liste, punti, `Member`, integrali, fattoriale, casualità, distribuzioni, `gcd`, `lcm`, `nCr`, `nPr`, `random`.

## Controllo visibile all'utente

- `render/shader_check.py`: `check_shader(device, source) -> str | None`. Aggiunge un entry point minimo, crea modulo **e** pipeline, e restituisce l'errore oppure `None`. Da chiamare solo dal thread dell'interfaccia.
- Nuovo menu **Aiuto** con la voce «Calcolo della riga…». Agisce sulla riga che ha avuto per ultima il fuoco (oggi non viene ricordata: aggiungilo nel pannello) e mostra una finestra con uno di questi esiti:
  - «Traducibile per la GPU», con il testo WGSL in sola lettura;
  - «Calcolata su CPU: » e il motivo di `Unsupported`;
  - «Shader rifiutato dalla scheda», con il messaggio; su stderr anche il testo WGSL.
- Righe accettate: `y = f(x)`, `z = f(x,y)`, implicite 2D e 3D, disequazioni 2D. Per le altre: «Questo tipo di riga si calcola sempre su CPU».

## Fine della tappa

In `docs/STATE.md`: interfaccia di `codegen/` e, tra i problemi noti, che mancano 12b (disequazioni) e 12c (griglie). Nei test manuali includi una riga per ogni regola qui sopra che può produrre WGSL non valido: potenza con base negativa, tratti, sommatoria, slider, funzione utente, divisione per zero costante.
