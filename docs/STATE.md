# Stato del progetto

## Fasi completate

- Fase 1: progetto impacchettato (`src/`), finestra con pannello vuoto e piano
  cartesiano 2D: griglia, assi, etichette, trascinamento, zoom, vista iniziale.
- Fase 2: linguaggio matematico in `core/` (solo matematica): lexer con
  posizioni, parser a discesa ricorsiva, AST, nomi riservati, printer AST→testo.
- Fase 3: valutazione numerica vettoriale su NumPy (`values/builtins/evaluator`),
  workspace con simboli, dipendenze, cache, e classificazione di ogni riga.

## Interfacce pubbliche

### core/errors.py
- `MathError(message, start=None, end=None)`; per nomi sconosciuti l'errore ha
  anche l'attributo `missing: list[str]`.

### core/lexer.py · core/parser.py · core/printer.py · core/names.py · core/ast.py
- Come in fase 2: `tokenize`, `parse(text) -> Node`, `to_text`, insiemi di nomi,
  nodi dataclass frozen con `walk` / `transform`.

### core/values.py (fase 3)
- `Value(kind, data, is_list)`; kind `NUMBER | POINT | COLOR | FUNCTION`.
  Numeri `(S,)`, liste `(n, S)`, punti tuple di 2-3 array (`(n, S)` se
  `is_list`), colori tuple `(r, g, b)`. `FunctionSpec(params, body)` interno.
- Costruttori `number/boolean/numeric/point/color/function`;
  `expect_number/expect_point/truth/sample_count/align`;
  `combine(a, b, op, fn)`, `divide`, `power(a, b, fraction)`, `compare`.

### core/builtins.py
- `BUILTINS: dict[str, BuiltinFn]`, `BuiltinFn(list[Value], BuiltinCtx) -> Value`;
  `BuiltinCtx(size, rng)`. Tutte le funzioni riservate di `names.FUNCTIONS`
  tranne `sum/prod/int` (forme speciali) implementate su NumPy.

### core/evaluator.py
- `evaluate(node, env) -> Value`; `Env(samples, globals, local, active, state,
  rng)` con `child/with_active/spend/enter_call/lookup`;
  `SAMPLED_NAMES = (x,y,z,t,u,v,r,theta)`; limiti `MAX_CALLS=500`,
  `MAX_OPS`, `MAX_REDUCE_TERMS=1e6`, `MAX_LIST_ELEMENTS=10_000`.
- `sys.setrecursionlimit(30000)` una sola volta all'import.

### core/calculus.py (provvisorio, sostituito in fase 9)
- `central_derivative(evaluate, body, var, env, order)` (ordine 1-2);
  `gauss_integral(evaluate, body, var, env, low, high)` (32 nodi).

### core/classify.py
- `LineKind` (enum con i tipi del piano), `ClassResult(kind, plot_as,
  inequality, slider)`; `classify(node, defined) -> ClassResult` con
  `defined: nome -> "variable"|"function"`; `free_names(node) -> set[str]`
  (nomi esterni, già depurati dai vincoli locali di `with/sum/prod/int/for`).

### core/workspace.py
- `Workspace`: `set_line(id, text)`, `remove_line(id)`, `set_order(ids)`,
  `set_number(id, value)` (slider, niente parsing), `update() -> set[int]`,
  `info(id) -> LineInfo | None`, `value(id, samples=None) -> Value`,
  `order()`, `symbols: dict[str, int]`.
- `LineInfo(id, text, kind, node, error, missing, depends_on, result, slider)`.

### render/ · ui/ (fase 1)
- Invariati: `LineRenderer`, `View2D`, `grid2d`, `Canvas2D`, `MainWindow`.

## Decisioni

### Fase 1
- `wgpu` 0.33.0 + `rendercanvas` 3.1.2 + PySide6; pixel fisici float64; enum Qt
  da `QtCore.Qt.*`; etichette come `QWidget` figli del canvas.

### Fase 2
- Parser a discesa scritto a mano; `[` dopo fattore = indice; `d/dx` token
  unico; `sin^-1` → `asin` in parse; pedici con greco in ASCII; round-trip
  sull'AST.

### Fase 3
- Convenzione forme unica del piano: `(S,)`, `(n, S)`, punti tuple. Il tipo
  booleano è un numero con `dtype=bool`; la NaN vince: ogni operazione
  aritmetica converte `inf` in `NaN`, `x/0` è `NaN`, `0^0 = 1`.
- `a^b` con base negativa: definito se l'esponente runtime è intero, o se
  l'AST è una frazione costante `p/q` con `q` dispari (dopo riduzione); valore
  `sign(a)^p · |a|^(p/q)` (quindi `(-8)^(2/3) = 4`).
- Ricorsione dei `{ }`: `Env.active` arriva invariato; dentro ogni `Piecewise`
  la maschera `remaining` si restringe ramo per ramo. Un ramo si valuta solo
  se un campione ancora libero lo sceglie: `f(n) = {n<=1: 1, n f(n-1)}`
  termina perché ai livelli profondi il ramo base copre tutti i campioni;
  altrove scatta `MAX_CALLS` → "ricorsione troppo profonda".
- `CallOrMul` risolto in `Workspace.update()` (i simboli sono noti): chiamata
  se nome-funzione, prodotto esplicito se variabile/campione; l'evaluator ha
  una risoluzione dinamica equivalente per l'uso diretto.
- Archi di dipendenza: gli spigoli "chiamata di funzione" non contano per le
  ciclicità (auto-ricorsione ammessa) ma contano per invalidare la cache.
  Cicli tra variabili: `MathError` su tutte le righe del ciclo (Tarjan
  iterativo). Definizioni duplicate: errore su entrambe.
- Parametri di funzione possono chiamarsi `x` o `t`: la lookup è
  locali → campioni → globali, quindi i locali coprono i campioni (serve
  anche a `d/dx`).
- `y/x/z/r` a sinistra di `=` sono assi della curva, mai definizioni di
  simbolo: `y = sin(x)` non dà errore; definire `t/theta/u/v` è errore.
- Un nome multi-lettera non riservato viene spezzato dal lexer (`zzz` =
  `z·z·z`): l'errore "nome sconosciuto" scatta solo per lettere singole o
  nomi con pedice (`p_1`).
- Slider: `set_number` riusa il parsing in cache del testo e sostituisce solo
  il lato destro (`Equation(left, Num)`), così il simbolo resta definito.
- `sum/prod`: estremi arrotondati; sempre vettorizzati a blocchi di indice
  (funziona anche con estremi dipendenti dai campioni), limite 1e6 termini;
  estremo alto < basso → 0 per `sum`, 1 per `prod`.
- Liste per comprensione: cicli Python, limite 10.000 elementi, il primo
  indice varia più velocemente; `[a...c]` usa lo stesso limite (NaN di
  riempimento). Indici 1-based, filtro booleano compattato con NaN.
- `log_b`/`ln_b`: base da lettera/cifre nel pedice, letterale o nome di una
  variabile numerica. `join` non ha senso numerico → `MathError`.
- `scipy` usata per `gamma` (fattoriale), `gammaln` (nCr/nPr), `leggauss`.

## Problemi noti

- Nessun'interfaccia usa ancora il workspace (fase 4+); i test di fase 3 sono
  comandi `python -c`: eseguiti su richiesta dell'utente, 12/12 passati.
- `calculus.py` provvisorio: differenze centrali (ordine 1-2, oltre → errore)
  e Gauss-Legendre fissa a 32 nodi.
- Disuguaglianze non esplicite (`x^2 < y`) sono `INEQUALITY` senza operatore
  canonico; conservato solo il tipo.
- `unique/sort/shuffle/quantile/corr/random` girano per campione (lento con
  S grande); le liste di lunghezza variabile sono riempite di NaN.
- `sum/prod` con estremi variabili calcolano il numero massimo di termini su
  tutti i campioni (lavoro in più oltre al limite).
- Nei rami dei `{ }` il valore deve essere un numero, non un punto.
- Fase 1: niente touch; pannello sinistro vuoto; doppio clic sempre
  "ripristina vista".
