# Stato del progetto

## Fasi completate

- Fase 1: pacchetto `src/`, finestra, pannello e piano cartesiano 2D.
- Fase 2: `core/`: lexer con posizioni, parser, AST, nomi riservati, printer.
- Fase 3: valutazione vettoriale NumPy, workspace, cache, classificazione.
- Fase 4: pannello espressioni, `core/document.py`, disegno curve.
- Fase 5: campionamento adattivo, parametriche/polari, punti, maniglie,
  trace, calcolo in thread.
- Fase 6: implicite (marching squares + regula falsi), disequazioni.
- Fase 7: tabelle, regressioni R²/RMSE, istogrammi/dotplot/boxplot,
  distribuzioni, `random(dist, n)`.
- Fase 8: `.pygraph`, undo/redo, export PNG/SVG/CSV/appunti, tema.
- Fase 9: derivate simboliche, integrali Gauss-Kronrod, punti notevoli.
- Fase 10: spazio 3D: telecamera orbitale, superfici, parametriche `u,v`,
  curve 3D, punti 3D, segmenti, maglia OKLab, modalità 2D/3D.
- Fase 11: implicite 3D (marching tetrahedra), disequazioni 3D, WBOIT,
  `sphere`/`triangle`, cilindriche/sferiche, restrizioni `{...}`, piano
  di sezione, export STL.
- Fase 12a: AST→WGSL in `codegen/`, controllo in `render/shader_check.py`,
  menu Aiuto → «Calcolo della riga…».
- Fase 12b: disequazioni 2D colmate per pixel (`render/fill2d`), menu
  Impostazioni → «Accelerazione del calcolo».
- Fase 12c: griglie su GPU (`render/compute.py`, `ui/gpu_bridge.py`),
  «Calcolo della riga…» con scarto GPU/CPU.
- Fase 13a: `core/latex_out.py`, `core/latex_lexer.py`+`latex_in.py`,
  finestra «Formula in LaTeX…» (solo verifica).
- Fase 13b: pannello visuale: `QWebEngineView` + MathLive
  0.111.4 vendored, schema `pythagraph://`, ponte QWebChannel con
  revisioni, formule incomplete (`ExpressionItem.latex`), `--present
  bitmap`.
- Fase 13c: pannello visuale completo e predefinito: slider, opzioni
  della riga, stile (`StylePopup` Qt), riordino con eventi pointer,
  tabelle (render virtualizzato), tastiera su schermo; `core/slider_math.py`
  e `core/table_ops.py` condivisi dai due pannelli; annullamento della
  prima modifica di una cella corretto in entrambi (`table_will_change`).

## Interfacce pubbliche (principali; fase 13c in cima)

### core/slider_math.py, core/table_ops.py
- `slider_math`: `travel`, `divisions`, `suggest_decimals`,
  `value_to_pos`, `pos_to_value`, `fmt`, `parse_number`,
  `edit_limits(spec, field, text, decimals) -> (accettato, eco)`.
- `table_ops`: `MAX_TABLE_ROWS`, `parse_paste`, `looks_numeric`,
  `split_csv`, `is_expression_header`, `add_row`, `add_column`,
  `remove_row(item, row)`, `remove_column(item, col)` (-1 = l'ultima),
  `edit_cell(item, row, col, text, factory) -> (accettato, struttura)`,
  `paste_grid`, `set_column_options`, `table_payload(...) -> dict`.
  Row 0 = intestazione; una riga di dati `r` è `item.rows[r-1]`.

### ui/panel_api.py
- `PanelApi`: come 13b più `table_will_change(id)`, emesso **prima**
  della modifica (lo snapshot dell'annullamento vive lì; a
  `table_changed` il gruppo si chiude: una cella = un annullamento), e
  `move_slider(id, valore)`: la maniglia segue l'animazione.

### ui/web_panel.py, ui/web/
- `WebPanel(document=None)`: il documento genera gli id delle colonne
  nuove. Tutti i metodi del contratto sono implementati.
- Ponte (JS→Python): 13b (`ready`, `changed`, `changed_text`,
  `blur_text`, `enter`, `backspace_empty`, `remove`, `move`, `focused`,
  `toggle`, `command`, `paste`) più 13c:
  - slider: `slider(id, valore, fase)` con fase `inizio` (al primo
    movimento, non al clic)/`mossa` (la sola che porta il valore)/`fine`
    (un trascinamento = un passo di annullamento via `slider_drag`; al
    massimo un messaggio per `requestAnimationFrame`), `slider_limits(id,
    campo, testo)`, `slider_play(id, playing)`, `slider_mode(id, modo)`,
    `slider_speed(id, velocità)`;
  - opzioni: `t_range`, `uv_range`, `surface_options`, `label`,
    `point_options`, `residuals`, `create_slider(id, nome)`,
    `create_slider_all(id)`;
  - stile/ordine: `style_menu(id, x, y)` (apre lo `StylePopup` Qt lì),
    `reorder(ids_json)` (un solo messaggio per trascinamento);
  - tabelle: `table_cell(id, row, col, testo)`, `table_paste(id, row,
    col, testo)` (testo grezzo: lo analizza `table_ops`), `table_add_row`,
    `table_add_column`, `table_remove_row(id, row)`,
    `table_remove_column(id, col)`, `table_column_options(id, col, plot,
    lock)`.
- Python→JS: `config`, `load`, `patch(id, campi)`, `focus`, `theme`.
  Campi nuovi di un patch: `slider` (null nasconde), `options`,
  `regression`, `missing`, `table` (intera, rev crescente), `tableErrors`.
- JavaScript diviso: `panel.js` (nucleo, righe, campi, riordino),
  `slider.js`, `options.js`, `table.js`, `keypad.js`; ogni modulo si
  registra in `handlers`, `appliers`, `boxHooks`; il ponte parte a
  `DOMContentLoaded`, quando tutti sono registrati. I campi piccoli
  (limiti, opzioni, celle) si scrivono solo con `setInputValue`, che non
  tocca quello in cui l'utente sta scrivendo.

### ui/controller.py, ui/expression_panel.py, ui/main_window.py
- `Controller._push_rows()`: dopo annulla/apri rimanda slider e opzioni
  di ogni riga (gli oggetti del documento sono nuovi).
- `ExpressionPanel.table_will_change`: collega `TableRow.about_to_change`.
- `MainWindow._editor_mode`: senza voce salvata il predefinito è
  «visuale» se Qt WebEngine c'è; «Testo» scelto resta.

## Decisioni

- `main` contiene le fasi 1-13c; la prossima è la 14a (fase 14 divisa
  in 14a, 14b, 14c).
- (13c) **Aggiungere un tipo di riga ai due pannelli**: 1) nuova classe
  in `core/document.py` + chiavi in `core/serialize.py`; 2) il
  controller sposta lo stato della riga nei metodi già del contratto
  (`set_slider`, `set_options`, `set_regression`, …) o aggiunge un metodo
  a `PanelApi` e lo implementa in entrambi i pannelli; 3) nel pannello
  testuale: widget in `ExpressionRow`/`ExpressionPanel`; nel visuale:
  campo nel payload di `_item_payload` + un applier in `panel.js`
  (campo → funzione in `appliers`, chiamata in `applyItem`) + slot sul `_Bridge` se serve un
  messaggio nuovo.
- (13c) Slider: i calcoli puri stanno in `core/slider_math.py`;
  l'arrotondamento al passo vive nella pista a `divisions` gradini,
  come nel `QSlider` testuale. Durante il trascinamento la pagina
  ignora il `value` dei patch.
- (13c) Tabella: Python è l'unica fonte; ogni modifica passa da
  `table_ops` e annuncia `table_will_change` prima, `table_changed`
  dopo. La pagina renderizza solo le righe visibili (finestra around
  scroll) e sostituisce la sua copia a ogni payload `table`.
- (13c) Stile: clic destro/pressione lunga → `style_menu` con le
  coordinate della pagina; lo `StylePopup` Qt esiste già e non è
  riscritto in HTML.
- (13b, invariate) Controller senza widget (`PanelApi`); `_synced`/`rev`
  contro le riscritture; `latex_invalid` dopo 1 s; ponte a un solo
  oggetto; MathLive montato prima di `menuItems`/`inlineShortcuts`;
  schema registrato prima della QApplication.

## Problemi noti

- `web_panel.py` (~1060 righe), `controller.py` (~2620) e `panel.js`
  (~600): da dividere.
- `distance`, `midpoint`, `segment`, `vector`, `triangle` sollevano
  `AttributeError` (`core/builtins.py`): da correggere nella 14a.
- I limiti degli slider non hanno un passo di annullamento proprio.
- Incolla: una sola colonna con la virgola decimale ("1,5" per riga)
  viene letta come due colonne separate da virgola.
- `latex_in.py` (~970 righe) ripete la grammatica di `parser.py`.
- Se la pagina non arriva a `ready()` in 10 s o il processo web muore,
  si torna al testo con un avviso (l'impostazione resta «visuale»).
- Le curve 2D/3D restano su CPU: solo griglie e riempimenti passano da
  GPU. Parametriche e coordinate cilindriche/sferiche non si traducono
  in WGSL; `compile_expr` gira al thread dell'interfaccia.
- Lo scarto GPU/CPU del menu Aiuto usa una griglia 100×100; con
  «Automatica», uno zoom sotto la soglia fa sparire il riempimento per
  i ~60 ms del debounce.
- «sempre vera» vale per la sola vista corrente; risultati oltre 1e30
  non validi su GPU ma definiti su CPU. `f'(x)` con `f` definita
  dall'utente: nel traduttore è `Unsupported`. `check_shader` usa
  `bgra8unorm`.
- WBOIT senza sorting esatto; implicite sempre opacità 0,55; coperchi
  3D a griglia fissa; STL senza verifica di manifold; `z` in liste resta
  `IMPLICIT_3D`.
- Nessun test automatico (regola del progetto): tutto da provare a mano.