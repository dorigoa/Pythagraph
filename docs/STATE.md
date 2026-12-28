# Stato del progetto

## Fasi completate

- Fase 1: progetto impacchettato (`src/`), finestra con pannello e piano
  cartesiano 2D: griglia, assi, etichette, pan, zoom, vista iniziale.
- Fase 2: linguaggio in `core/`: lexer con posizioni, parser a discesa
  ricorsiva, AST, nomi riservati, printer AST→testo.
- Fase 3: valutazione vettoriale su NumPy, workspace con simboli, dipendenze,
  cache, classificazione di ogni riga.
- Fase 4: pannello espressioni (righe trascinabili, stile, slider), documento
  `core/document.py`, campionamento uniforme e disegno curve su GPU.
- Fase 5: campionamento adattivo, parametriche e polari, punti, maniglie,
  trace, calcolo in thread con snapshot per riga.
- Fase 6: implicite (marching squares + regula falsi + Gauss-Newton) e
  disequazioni (strisce, maschera r8unorm, `{...}`).
- Fase 7: tabelle (modello Qt, incolla, CSV, colonne per nome o espressione,
  punti trascinabili con blocco), regressioni `y_1 ~ m x_1 + b` con R²/RMSE e
  residui; `histogram`/`dotplot`/`boxplot`, distribuzioni con `.pdf`/`.cdf`/
  `random(dist, n)` e seme salvato nel documento.

## Interfacce pubbliche

### core/errors.py · lexer · parser · printer · ast · names
- Grammatica invariata dalla fase 2, eccetto: dopo il punto si accettano
  `pdf` e `cdf` (nodo `Member`); in `names`: `DIST_NAMES` (normal, uniform,
  binomial, poisson, tdist), `STAT_PLOT_NAMES` (histogram, dotplot, boxplot),
  `DIST_MEMBERS` {pdf, cdf}, tutti dentro `FUNCTIONS`.

### core/values.py · builtins.py · evaluator.py
- `Value` ha due nuovi tipi: `KIND_DIST` (`DistSpec(name, params)`,
  `params` tuple di (nome, ndarray 0-d); `keywords()` → dict) e
  `KIND_STATPLOT` (`StatPlotSpec(points (n,2), segs (n,2,2), groups, kind)`).
  `distribution()`, `statplot()`, `expect_dist`, `expect_statplot`.
- `builtins`: `random(dist, n)` (≤1e6 valori, rng dell'Env), le cinque
  distribuzioni come funzioni riservate che restituiscono `DistSpec`,
  `histogram(L, w)` / `dotplot(L)` / `boxplot(L)` restituiscono `StatPlotSpec`;
  `_join` concatena liste, usato per i residui.
- `evaluator`: `d.pdf(t)` / `d.cdf(t)` gestiti in `_call`/`_call_or_mul`.

### core/stats.py (nessun Qt, scipy)
- `DIST_FUNCTIONS`: nome → (generatore scipy, parole chiave), es.
  `uniform(a, b)` → `uniform(loc=a, scale=b-a)`.
- `dist_pdf(name, params, x)`, `dist_cdf(...)`, `dist_random(name, params,
  n, rng) -> (n, k)`; `histogram_geometry(data, width)`, `dotplot_geometry`,
  `boxplot_geometry -> StatPlotSpec` (whisker 1.5·IQR, outlier come punti);
  `PLOT_FUNCTIONS`.

### core/regression.py (nessun Qt)
- `strip_restrictions(node)` (toglie `{...}`), `is_linear(node, params)`,
  `parameter_bounds(node, params, const) -> (lo, hi)` dai vincoli,
  `fit(model, param_names, y, model_fn, bounds, raise_cancel) ->
  RegressionFit(params, r2, rmse, linear)`: lineare → base ai vettori unitari
  + `lstsq` (test rango); non lineare → `least_squares` da 1 + 20 partenze
  (seme 20251228, `±10^U(-3,3)`); R² solo se lineare con colonna dei costi
  costante; errori MathError (dati insufficienti, singolare, non converge).

### core/tables.py (nessun Qt)
- `split_header(text) -> ((("name", n) | ("expr", text) | None), errore)`.
- `ColumnResult(id, values (k,) f64 | None, error, cell_errors {riga},
  is_expression, name)` + `fingerprint()`.
- `TableEngine.compute(tables, provider, rng) -> {col_id: ColumnResult}`,
  `column_value(col_id) -> Value` pigro con guardia cicli; `Env` nuovo per
  cella (budget `MAX_OPS`), celle vuote = NaN, colonne espressione ricalcolate
  con le colonne in scope, lunghezza = max delle righe.

### core/workspace.py
- `Workspace`: + `set_table(id, item)`, `set_seed`/`seed()`,
  `set_external(name, value) -> bool` (valori iniettati, es. parametri di
  fit), `column_result(col_id)`; `remove_line` pulisce anche le tabelle;
  `update()` include i `col_id` cambiati (fingerprint) e i simboli delle
  intestazioni (la prima colonna vince, duplicati → errore).
- `LineInfo` + `regression_params`: i nomi a destra di `~` non definiti
  altrove sono esentati dal check "nome sconosciuto".

### core/document.py
- `TableColumn(id, header, plot, lock, style)`, `TableItem(id, columns, rows)`
  (`cell`, `set_cell`, `add_column`), `Item = ExpressionItem | TableItem`;
  `Document.add_table(index, columns, rows)`, `new_column_id()`, `column(id)`,
  `table_of_column(id)`, `random_seed`. JSON: tabelle riconosciute da
  `columns`, `random_seed` salvato.

### core/classify.py · sampling/ · render/fill2d.py
- `LineKind.REGRESSION`, `DISTRIBUTION`, `STAT_PLOT`; sampling e fill2d
  immutati dalle fasi 5–6.

### ui/compute.py
- + `RegressionResult(params, r2, rmse, linear, curve: CurveResult|None,
  message)`; `build_job` gestisce REGRESSION (fit nel worker, curva del
  modello se il dato è `x_1`) e DISTRIBUTION (curva `y = pdf(x)`).

### ui/table_row.py · regression_view.py
- `parse_paste(text)` (tab → `;` → `,`, virgola decimale se il separatore non
  è virgola), `split_csv(text) -> (headers, rows)`, `MAX_TABLE_ROWS=10_000`.
- `TableValueModel(item, column_id_factory)`: riga 0 = intestazione, sempre
  una riga e una colonna vuote in più, colonne espressione read-only, errori
  in rosso. `TableRow`: `QTableView` + barra (elimina, + riga, + colonna,
  colonna, disegna, blocca), Ctrl+V, drag per riordinare. `RegressionView`:
  risultato + pulsante "mostra i residui".

### ui/expression_panel.py · controller.py · main_window.py
- Pannello: `ExpressionPanel(document=...)`, segnali `table_changed`,
  `regression_residuals`, metodi `table_row`, `set_regression`,
  `set_table_errors`.
- `Controller`: comandi pubblici `new_table()`, `randomize_numbers()`,
  `import_csv(text)`; `DRAWABLE` += REGRESSION, DISTRIBUTION, STAT_PLOT;
  `MAX_TABLE_HANDLES=500` maniglie per colonna; tabelle e grafici statistici
  calcolati nel thread UI, regressioni e distribuzioni nel worker.
- Menu: File → Importa CSV; Tabella → Nuova tabella (Ctrl+T); Dati → Nuovi
  numeri casuali (Ctrl+Shift+R).

## Decisioni

- Branch `fase-7` creato da `fase-6` (`main` è ferma alla fase 3).
- Le colonne sono simboli del workspace col proprio `id` (contatore condiviso
  con le righe): righe e colonne possono richiamarsi, il ciclo è bloccato
  dall'engine.
- Cambio-valore delle colonne propagato con `fingerprint()` (NaN inclusi),
  così `changed` di `update()` resta l'unico canale di ricalcolo.
- `random(dist, n)` deterministico: rng = `default_rng(document.random_seed)`,
  il comando "nuovi numeri casuali" aumenta il seme (è nei dati, non nel
  codice generato).
- Fit lineare senza jacobian numerico: base f(0), f(unità)−f(0); non lineare
  → multi-start fisso (stesso seme: risultati riproducibili).
- Parametri del fit iniettati con `set_external` che dice se è cambiato
  qualcosa: il secondo giro inietta gli stessi valori e si ferma.
- `.pdf`/`.cdf` riusano il nodo `Member` (già usato per `v.x`), niente nuova
  grammatica.
- Grafici statistici e punti delle tabelle: geometria leggera, calcolata nel
  thread UI; regressioni e curve di densità nel worker con cancellazione.

## Problemi noti

- Nessun salvataggio su file: `to_dict`/`from_dict` pronti (tabelle incluse),
  manca il menu.
- `controller.py` ~1350, `compute.py` ~700 righe: da dividere.
- Celle valutate nel thread UI: 10.000 righe con espressioni pesanti possono
  rallentare la finestra.
- Se un fit fallisce, i parametri esterni del fit precedente restano visibili
  alle altre righe.
- Istogrammi/boxplot in coordinate mondo: le altezze (conteggi) non seguono
  lo zoom.
- Maniglie delle tabelle: massimo 500 punti trascinabili per colonna; colonne
  con intestazione-espressione non trascinabili.
- `d.pdf(x)` con parametri che dipendono da x non supportato (parametri
  scalari).
- "mostra i residui" due volte → riga `e_1` duplicata con errore (brusco ma
  coerente).
- Zoom estremo: sopra ~1e13 la conversione float32 dei pixel perde dettaglio.
- I tasti freccia dentro l'editor cambiano sempre riga (fase 13).
