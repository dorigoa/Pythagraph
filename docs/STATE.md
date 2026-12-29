# Stato del progetto

## Fasi completate

- Fase 1: progetto impacchettato (`src/`), finestra con pannello e piano
  cartesiano 2D: griglia, assi, etichette, pan, zoom, vista iniziale.
- Fase 2: linguaggio in `core/`: lexer con posizioni, parser a discesa
  ricorsiva, AST, nomi riservati, printer AST→testo.
- Fase 3: valutazione vettoriale su NumPy, workspace con simboli, dipendenze,
  cache, classificazione di ogni riga.
- Fase 4: pannello espressioni, documento `core/document.py`, disegno curve.
- Fase 5: campionamento adattivo, parametriche/polari, punti, maniglie,
  trace, calcolo in thread con snapshot per riga.
- Fase 6: implicite (marching squares + regula falsi) e disequazioni.
- Fase 7: tabelle, regressioni R²/RMSE, istogrammi/dotplot/boxplot,
  distribuzioni `.pdf`/`.cdf`, `random(dist, n)`.
- Fase 8: `.pygraph` (salva/apri/recenti/autosave), undo/redo, export
  PNG/SVG/CSV/appunti, impostazioni, tema.
- Fase 9: derivate simboliche con ripiego numerico, integrali Gauss-Kronrod
  7-15 (tanh-sinh di riserva, somma cumulativa per `int(t=0,x,·)`), punti
  notevoli con cerchietti grigi ed etichette fissabili con le coordinate.

## Interfacce pubbliche (principali; fase 9 in cima)

### core/differentiate.py
- `differentiate(node, var, context=None, order=1) -> Node|None`: derivata
  `order`-esima (1–4); `context` = defs `nome → (parami, corpo)` o
  `Workspace`; `None` = ripiego numerico. Cache per (nodo, var, ordine, defs,
  unità angoli); oltre 5 000 nodi → `None`.

### core/simplify.py
- `simplify(node)`, `node_count(node)`, `fold_constant(node) -> float|None`,
  `is_constant(node)`. `0*a → 0` solo se `a` sempre definito, altrimenti
  `Restrict(0, a<=a)`.

### core/calculus.py
- `kronrod_integral(evaluate, body, var, env, low, high) -> Value`: GK7-15
  adattivo (tol 1e-10 rel / 1e-12 abs, max 2 000 suddivisioni per campione),
  estremi infiniti con `t=u/(1-u²)`, ordine scambiato → segno, tanh-sinh per
  campioni lenti, `NaN` se non converge, `MathError` se nessun campione
  converge; percorso cumulativo quando `low` è costante, `high` ordinato e
  l'integranda dipende solo da `var`.
- `numerical_derivative(evaluate, body, var, env, order)`: stencil centrali
  + Richardson, ordini 1–4.

### core/evaluator.py, core/workspace.py
- `Env(..., deriver=None)`: gancio `Deriver = (Node, var, order) → Node|None`
  propagato da `child()`; `Derivative`/`Prime` → `_derive` (simbolico poi
  numerico; `Prime` oltre ordine 4 → `MathError`).
- `Workspace.function_defs() -> {nome: (parami, corpo)}`,
  `Workspace.deriver()` installato negli `Env` di `value/plot_value`.

### sampling/features.py (puro, senza Qt)
- `Feature(kind, x, y, text)`, costanti `ZERO/YINT/MAXIMUM/MINIMUM/END/
  HOLE/CROSS`; `find_curve_features(f, df, tmin, tmax, px, to_xy)`,
  `find_intersections(f, g, ...)`, `format_number`, `point_text`,
  `identity_xy`/`swap_xy`. Fusione <3 px, max 100 per curva.

### ui/
- `compute.build_feature_job(ws, info, seq, view, axes, partners) -> Job|None`
  (id = `FEATURE_ID_BASE + id`), `ComputeWorker.submit(job, low=False)`:
  i job a priorità bassa girano solo a coda curve vuota.
- `controller`: selezione curva (`_selected_id`), `_request_features`,
  etichette fissate `_pins`; `canvas2d`: `set_features(pts)`,
  `set_feature_labels(labels)`, `feature_at(px, py)` (px fisici), anelli
  grigi disegnati dopo le curve.
- Fase 8 (in uso): `serialize`, `GraphSettings`, `View2D` log/assi,
  `scene2d.build_scene`, `theme`, `History`, `export`, `SettingsDialog`,
  `controller.undo/redo/update_settings/export_*`.

## Decisioni

- `main` contiene ora le fasi 1-9 (merge rapido di `fase-9`, creato da
  `fase-8`).
- Derivata: definita dalla fase 9. Il gancio `deriver` arriva dal
  `Workspace`, che passa le definizioni utente (variabili = parami vuoti):
  la sostituzione delle definizioni rende correta la derivata anche quando
  `x` dipende da variabili; i parametri di regressione restano costanti.
  Lo spazio delle funzioni ricorsive/casuali/liste torna `None` →
  Richardson sul posto.
- Gradi: `sin` ecc. producono `k·cos(u)·u'` (il `cos` resta in unità
  utente); le arcinverse `F'(u)/k`; le iperboliche non hanno fattore `k`
  (coerente con `builtins._ANGLE_INPUT/_ANGLE_OUTPUT`).
- Integrali: l'integranda è valutata in blocchi di 8 campioni; il
  raffinamento è vettoriale sugli intervalli (matrici `(m,B)` con NaN di
  riempimento). Un campione che non accumula nulla dopo 4 round è passato
  subito al tanh-sinh (poli/frontiere). I nodi GK non toccano gli estremi:
  singolarità integrabili convergono.
- Integrale divergente: NaN per i campioni che non convergono; messaggio
  `l'integrale non converge` solo se nessuno converge.
- Percorso cumulativo: `free_names(body) ⊆ {var} ∪ costanti`, `low`
  costante, `high` strettamente monotono (la griglia dei campioni di
  `EXPLICIT_Y` lo è).
- Punti notevoli: cercati in spazio-asse (assi log inclusi; gli zeri e gli
  estremi sono preservati dal cambio monotono di variabile), valori y in
  mondo; su asse log l'intercetta `x=1` dell'asse log non è mostrata come
  `YINT`. Il parametro `upp` di `features` è ciò che `View2D.sx` è: unità
  mondo per pixel (non larghezza in pixel); griglia ~2 px, fusione ~3 px.
  Cerchietti solo sulla curva selezionata; un clic breve su una curva la
  seleziona (`click_fn` del canvas), un clic su un cerchietto fissa/libera
  l'etichetta, la pressione lunga 350 ms resta il gesto del trace;
  l'etichetta `"(x, y)"` aggiunge `≈ forma esatta` quando il valore
  coincide entro 1e-12 relativo con intero, frazione (den ≤ 100) o
  multiplo semplice di π.
- Intersezioni curva-curva: solo tra curve con lo stesso parametro
  (due `EXPLICIT_Y` o due `EXPLICIT_X`), calcolate dal job della curva
  selezionata contro le `TraceInfo` delle altre.

## Problemi noti

- Nessun test automatico (regola del progetto): tutto da provare a mano.
- `0*a → 0` usa `a<=a` come dominio: `a=inf` resta definito (già vero nel
  prodotto), `a` che segnala un errore propaga comunque l'errore.
- `log_b`/`ln_b` con base da una variabile: `differentiate` riconosce solo
  basi numeriche, altrimenti ripiego numerico (corretto ma meno preciso).
- Sommatorie con `prod` non derivabili simbolicamente → numerico.
- Integrali parzialmente divergenti: i campioni NaN non mostrano un avviso
  di riga (solo il messaggio quando nessuno converge).
- Buchi rilevati solo se il punto non definito cade su un campione della
  griglia (~2 px).
- Richiesta feature: `builtins.angle_scale()` è letta nel thread di lavoro;
  se l'unità angoli cambia durante un job in coda, il simbolo può nascere
  con il fattore vecchio (il job successivo lo corregge).
- `controller.py` ~1800 righe, `compute.py` ~1080, `canvas2d.py` ~860: da
  dividere in una fase successiva. Le etichette fissate non finiscono
  nell'SVG (overlay come i trace).
