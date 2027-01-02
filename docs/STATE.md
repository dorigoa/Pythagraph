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
  7-15, punti notevoli con etichette fissabili.
- Fase 10: spazio 3D: telecamera orbitale, scatole, superfici `z=…`/`x=…`/
  `y=…`, parametriche `u,v`, curve 3D, punti 3D, segmenti, maglia OKLab,
  inerzia, PNG, modalità 2D/3D nel menu Vista.
- Fase 11: superfici implicite 3D (marching tetrahedra), disequazioni 3D
  con coperchi, trasparenza WBOIT con MSAA, `sphere`/`triangle`, coordinate
  cilindriche/sferiche, restrizioni `{...}` con taglio delle triangoli,
  piano di sezione trascinabile, export STL binario.
- Fase 12a: traduttore AST→WGSL in `codegen/` (SSA valore+validità, slider
  dall'uniform, costanti in float64), controllo di compilazione in
  `render/shader_check.py`, menu Aiuto → «Calcolo della riga…».
- Fase 12b: disequazioni 2D generali colmate da uno shader per pixel
  (`render/fill2d.ShaderFillRenderer` + cache pipeline LRU), stato e bordi
  ancora su CPU, menu Impostazioni → «Accelerazione del calcolo».
- Fase 12c: griglie di calcolo su GPU: `render/compute.py`, ponte
  `ui/gpu_bridge.py`, griglie di implicite 2D/3D e superfici esplicite
  accelerate con ricontrollo CPU dei punti vicini allo zero, «Calcolo della
  riga…» con scarto GPU/CPU su 10.000 punti della vista.
- Fase 13a: conversione AST↔LaTeX: `core/latex_out.py` (AST→LaTeX) e
  `core/latex_lexer.py`+`core/latex_in.py` (LaTeX→AST), correzioni di
  fedeltà a `core/printer.py`, finestra «Formula in LaTeX…» nel menu Aiuto
  (solo verifica: non tocca mai il documento).
- Fase 13b: pannello visuale (in prova): un solo `QWebEngineView` con
  MathLive 0.111.4 vendored, schema locale `pythagraph://` con blocco
  della rete, ponte QWebChannel con revisioni, formule incomplete
  (`ExpressionItem.latex`), menu Impostazioni → «Editor», `--present
  bitmap`. Il testo resta l'editor predefinito fino alla 13c.

## Interfacce pubbliche (principali; fase 13b in cima)

### ui/panel_api.py, ui/web_panel.py, ui/web_scheme.py
- `PanelApi` (Protocol): tutti i segnali e i metodi che `Controller` e
  `Controller3D` usano del pannello. `edits_latex`: se è falso il
  controller scarta le formule incomplete e vale l'ultimo testo valido.
- `WebPanel(parent)`: sostituisce `ExpressionPanel` (contratto
  `PanelApi`). Segnali extra: `command(str)` («undo»/«redo» digitati in
  un campo) e `web_failed(str)`. Metodi: `theme(nome)`, `flush()`
  (consegna subito le formule incomplete: salvataggio, annulla). Metodi di
  slider, tabelle, intervalli, etichette, opzioni, regressioni, stile e
  trascinamento: esistono ma non fanno nulla (13c).
- `web_scheme`: `register_scheme()` (prima della QApplication),
  `webengine_available()`, `make_scheme_handler()`,
  `make_network_blocker()`; blocca ogni schema tranne `pythagraph`,
  `data`, `blob`. `qwebchannel.js` è servito dallo stesso schema, letto
  dalla risorsa Qt.

### core/document.py, core/serialize.py, core/workspace.py
- `ExpressionItem.latex: str | None`: LaTeX presente solo quando
  `parse_latex` fallisce; `text` conserva l'ultima formula valida.
- `serialize`: chiave `latex` scritta solo se presente, in
  `_EXPRESSION_KEYS`; i file vecchi si aprono come prima.
- `Workspace.set_line_error(id, error)`: riga in errore senza `parse`;
  `set_line` lo cancella.

### ui/controller.py, ui/expression_panel.py
- `Controller.switch_panel(panel)`: scollega il vecchio pannello, collega
  il nuovo (`_connect_panel`) e gli rimanda ogni riga, senza toccare
  documento e cronologia.
- `Controller._on_latex_invalid(id, latex, messaggio)`: `item.latex =
  latex`; `_push_all` sceglie tra `set_line` e `set_line_error`, con il
  messaggio di `parse_latex`.
- «Riga vuota» = `text == ""` e `latex is None` (`_is_blank`).
- `ExpressionPanel`: `focused_id`, `open_style`, `format_slider`,
  `set_slider_playing`, `refresh_table`; tabelle seguite da
  `focused_id`/`last_focus` come gli editor.
- `MainWindow(present_method)`: `_set_editor("text"|"visual")`,
  `_editor_mode()` in QSettings (`ui/editor`), `_on_web_failed`.
- `Canvas2D`/`Canvas3D(parent, present_method)`: `--present bitmap`.

### render/compute.py, ui/gpu_bridge.py, codegen/, ui/latex_*.py
- Invariati dalla 12c/13a (vedi commit precedenti).

## Decisioni

- `main` contiene le fasi 1-13a; il branch `fase-13b` aggiunge la 13b.
- (13b) Il controller non vede mai i widget del pannello: contratto
  `PanelApi` in `ui/panel_api.py`; i widget restano dentro i pannelli.
- (13b) Le formule incomplete vivono in `ExpressionItem.latex` (salvata
  e annullata con il documento). Il pannello web emette
  `latex_invalid` **dopo 1 secondo**, così la curva precedente resta.
- (13b) Ponte: un solo oggetto QWebChannel (`bridge`). I suoi metodi
  devono avere `@Slot`, o la pagina non li vede. Python→JS con
  `runJavaScript`; ciò che precede `ready()` va in coda. Una `patch`
  tocca solo i campi che contiene.
- (13b) `_synced[id]` = `(text, latex)` del documento che il campo già
  mostra: Python riscrive il campo solo se il documento ne differisce.
  Ogni riscrittura alza `rev`; JS ignora quelle non più nuove dell'ultima
  modifica locale, Python ignora le modifiche precedenti la riscrittura.
- (13b) MathLive: script in fondo a `<body>` (i font usano
  `document.body`); `menuItems` e `inlineShortcuts` solo **dopo** aver
  inserito il campo nella pagina; l'evento delle modifiche è `input`
  (`change` scatta solo con Invio o perdendo il fuoco).
- (13b) Incollato: se `parse` lo legge, il suo LaTeX entra al cursore;
  altrimenti lo inserisce MathLive. Testo non valido: riga `<input>`, che
  torna MathLive se è valida quando perde il fuoco (`blur_text`).
- (13b) `int`, `sum`, `prod` inseriscono un modello completo di caselle:
  estremi, corpo e, per l'integrale, `\mathrm{d}x`.
- (9, corretto in 13b) Integrali: intervalli in lista piatta con colonna;
  dopo 24 dimezzamenti il resto passa a tanh-sinh, altrimenti `NaN`.
- (13b) Undo/redo dei campi: intercettati in JS in fase di cattura e
  inviati come `command`, mai la cronologia interna di MathLive.
- (13b) Schema `pythagraph://` registrato prima della QApplication;
  percorso normalizzato senza `..`, MIME espliciti; profilo off-the-
  record (niente disco), download ignorati, menu contestuale disattivato.
- (13a) e precedenti: vedi commit; regola di fedeltà
  `parse_latex(to_latex(n)) == n` ed errori `MathError` in italiano.

## Problemi noti

- La 13b è «in prova»: nel pannello visuale mancano slider, tabelle
  (riga bloccata «Tabella: usa l'editor di testo»), intervalli,
  etichette, opzioni, regressioni, pulsanti «crea slider», stile,
  trascinamento — arrivano con la 13c. `latex_in.py` (~970 righe)
  ripete la grammatica di `parser.py`.
- Se la pagina non arriva a `ready()` in 10 s o il processo web muore,
  si torna al testo con un avviso (l'impostazione resta «visuale»).
- Le curve 2D/3D restano su CPU: solo griglie e riempimenti passano da GPU.
- Parametriche e coordinate cilindriche/sferiche non si traducono in WGSL;
  `compile_expr` gira al thread dell'interfaccia a ogni ricampionamento.
- Lo scarto GPU/CPU del menu Aiuto usa una griglia di confronto 100×100;
  con «Automatica», uno zoom sotto la soglia fa sparire il riempimento
  per i ~60 ms del debounce.
- «sempre vera» vale per la sola vista corrente; i risultati oltre 1e30
  sono non validi su GPU ma definiti su CPU.
- `f'(x)` con `f` definita dall'utente: nel traduttore è `Unsupported`.
  `check_shader` usa il formato `bgra8unorm`. Nessun test automatico
  (regola del progetto): tutto da provare a mano.
- WBOIT non ha sorting esatto; `compose` somma `accum` senza dividerlo.
  Le equazioni implicite usano sempre opacità 0,55. Coperchi delle
  disequazioni 3D a griglia fissa: bordi un po' rugosi. STL senza verifica
  di manifold; funzioni con `z` in liste restano `IMPLICIT_3D`.
  `controller.py` ~2560 righe e `compute.py` ~1110: da dividere.