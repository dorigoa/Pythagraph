# Stato del progetto

## Fasi completate

- Fase 1: progetto impacchettato (`src/`), finestra con pannello vuoto e piano
  cartesiano 2D: griglia, assi, etichette, trascinamento, zoom, vista iniziale.
- Fase 2: linguaggio matematico in `core/` (solo matematica, nessuna
  interfaccia): lexer con posizioni, parser a discesa ricorsiva, AST, nomi
  riservati, printer AST→testo.

## Interfacce pubbliche

### core/errors.py
- `MathError(message: str, start: int | None = None, end: int | None = None)`
  — errore dell'utente con messaggio in italiano e posizione nel testo.

### core/lexer.py
- `Token(kind, value, start, end)` con `kind` in `NUM | NAME | OP | DERIV`
  (`DERIV` è il token `d/dx`, `value` = nome della variabile già ASCII).
- `tokenize(text: str) -> list[Token]` — alias Unicode (`× ≤ → √ ² …`),
  pedici, lettere grece convertite nel nome ASCII.

### core/ast.py
- Nodi `@dataclass(frozen=True, slots=True)`, tutti con `start`/`end`
  esclusi dal confronto (`compare=False`): `Empty, Num, Name, Unary, Binary,
  Compare, Call, CallOrMul, Prime, Derivative, Point, ListLit, ListRange,
  ListComp, Index, Member, Piecewise, Restrict, Reduce, Integral, With,
  Factorial, Equation, Regression, Action, ActionList`; unione `Node`.
- `walk(node) -> Iterator[Node]` — nodo e discendenti, ordine sorgente.
- `transform(node, fn) -> Node` — `fn` applicata dal basso verso l'alto.

### core/names.py
- Insiemi: `FUNCTIONS`, `CONSTANTS`, `SPECIAL_FORMS` (`sum/prod/int`),
  `CONTROL_WORDS` (`for/with`), `GREEK_LOWER/UPPER/WORDS`, `RESERVED_NAMES`.
- `is_function_name(name: str) -> bool` — riservate callable, `log_2` e `ln_2`
  comprese.

### core/parser.py
- `parse(text: str) -> Node` — solleva `MathError`; limite 200 livelli di
  annidamento (poi `MathError`, non `RecursionError`); testo vuoto → `Empty`.

### core/printer.py
- `to_text(node: Node) -> str` — con il minimo di parentesi; garantisce
  `parse(to_text(parse(t))) == parse(t)`.

### render/ (fase 1)
- `gpu.py`: `get_adapter() -> wgpu.GPUAdapter | None`, `get_device()`.
- `lines2d.py`: `LineRenderer(device, target_format)`, `set_size`,
  `begin_frame()`, `draw(render_pass, segs, color, width_px)`.
- `view2d.py`: `View2D`, `world_to_px`, `px_to_world`, `bounds`, `pan`,
  `zoom_at`, `resize`, `reset` (pixel fisici, float64).
- `grid2d.py`: `nice_step`, `minor_divisions`, `tick_values`, `format_number`.

### ui/ (fase 1)
- `Canvas2D(parent=None)` (con `reset_view()`); `MainWindow()`;
  `strings.py` con tutti i testi italiani.

## Decisioni

### Fase 1
- Shader e chiamate wgpu seguono lo schema di `PLAN-1.md` (`wgpu` 0.33.0,
  `rendercanvas` 3.1.2, PySide6). `LineRenderer` usa slot di buffer riusati
  nei frame; larghezze `QSplitter` nello `showEvent`; passo griglia in pixel
  logici, geometria in pixel fisici.
- Enum Qt sempre da `QtCore.Qt.*`; nel canvas il click chiama
  `setFocus(QtCore.Qt.FocusReason.MouseFocusReason)` (era `FocusPolicy.MouseFocus`,
  inesistente: crash al primo click). Il `setFocus` però resta inerte finché il
  canvas non ha una `setFocusPolicy`: si aggiungerà quando servirà la tastiera.
- Etichette con `QWidget` trasparente figlio del canvas (`render/gpu.py` non
  importa Qt).

### Fase 2
- Parser a discesa ricorsiva scritto a mano, una funzione per livello di
  precedenza; niente librerie di parsing.
- `[` dopo un fattore completo è sempre indice, mai prodotto implicito: le
  due regole del piano sono in conflitto, prevale la trappola dichiarata.
- `d/dx x` è una trappola ambigua sciolta nel lexer: il sequence `d/dx`
  diventa un solo token `DERIV` (variabile = lettera+pedice, non preceduto
  da lettere/cifre); il corpo è il termine moltiplicativo successivo.
- `sin^-1(x)` → `Call(asin, ...)` già in fase di parse: il printer deve
  fare round-trip e `asin(x)` ristampa identico.
- Pedice = tutte le lettere e cifre consecutive dopo `_`, greco compreso,
  convertito in ASCII (`v_θ` → `v_theta`).
- Spezzamento delle sequenze di lettere con corrispondenza più lunga su
  `RESERVED_NAMES`; le parole greche per esteso (`theta`, `pi`, ...) sono
  riservate; `e` e `pi` sono nomi normali nel parser (classifica fase 3).
- `|...|` diventa sempre `Call(Name("abs"), ...)`; l'apertura è decisa dal
  punto di parse, i casi annidati ambigui richiedono `abs()`.
- `{` dopo un fattore: `Restrict` se senza `:` a profondità 1, altrimenti
  prodotto implicito con `Piecewise` (prodotto stampato con `*`).
- `{x>0}` da solo: ramo `(condizione, None)`; valore finale senza condizioni:
  `(None, expr)`. Euristica: un confronto nudo nell'ultimo ramo è una
  condizione.
- `[a, b...c]`: in `ListRange` il campo `step_node` è il SECONDO elemento
  scritto (non `b - a`); l'interpretazione numerica spetta alla fase 3.
- Numeri: l'esponente `e` è consumato solo se seguito da cifre (`2e` = `2·e`);
  `1...5` mantiene il `1` intero (`1..5` non è previsto); `²`/`³` diventano
  `^` + `2`/`3` con la posizione del apice.
- Limite di annidamento: `MathError` a 200 livelli; `parse()` alza temporaneamente
  il limite di ricorsione dell'interprete così che il `MathError` arrivi prima
  di un `RecursionError`.
- Printer: moltiplicazioni sempre esplicite con `*`; range stampati `[a...c]`,
  ma dentro `L[...]` si condivide la parentesi (`L[1...3]`).

## Problemi noti

- Fase 2 senza interfaccia: i test sono comandi `python -c` (vedi messaggio
  di fine fase); il piano lo chiede esplicitamente.
- `for` e `with` sono parole di controllo e non possono essere variabili.
- Oltre a `²` `³` non ci sono apici; `√` è solo prefisso unario (`√2x` non
  è `√(2x)`: servono le parentesi).
- Il printer non riproduce lo stile originale (spazi, `*` espliciti): il
  round-trip è sull'AST, non sul testo.
- Fase 1: niente touch; pannello sinistro vuoto; doppio clic sempre "ripristina
  vista".
