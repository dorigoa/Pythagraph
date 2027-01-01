# Fase 13b: pannello visuale, le formule

> **NOTA PER L'UTENTE (l'agente la ignori)**
> Modello: **serve Qwen3.8-Flash-Next**. Da iniziare solo dopo che la 13a è approvata e in `main`.
> Serve la rete: l'agente deve scaricare MathLive 0.111.4 (licenza MIT) da npm.
> Alla fine l'editor visuale si attiva dal menu Impostazioni ed è ancora incompleto: quello testuale resta il predefinito fino alla 13c.

Leggi `CLAUDE.md` e `docs/STATE.md`. Nessun test: vedi `CLAUDE.md`.
Branch: `fase-13b`, da `main` aggiornato. Non leggere gli altri piani.

## Obiettivo

Un secondo pannello, alternativo a quello attuale, in cui ogni riga è un campo MathLive. In questa tappa: scrivere, aggiungere, eliminare e percorrere le righe, vedere valori ed errori, nascondere una curva, annullare e ripetere. **Una sola** `QWebEngineView` per tutto il pannello, non una per riga.

Python resta l'unico proprietario dei dati. Fai commit dopo ogni punto dell'elenco.

## File da creare o modificare

1. `ui/controller.py`, `ui/expression_panel.py`: separazione dal tipo di pannello
2. `core/document.py`, `core/serialize.py`, `core/workspace.py`: formule incomplete
3. `ui/web/vendor/mathlive/`: dal pacchetto npm `mathlive@0.111.4` solo `mathlive.min.js`, `fonts/`, `LICENSE.txt`, inclusi nel repo
4. `ui/web_scheme.py`: schema locale e blocco della rete
5. `ui/web/index.html`, `ui/web/panel.js`, `ui/web/panel.css`
6. `ui/web_panel.py`: vista e ponte
7. `__main__.py`, `ui/main_window.py`, `ui/strings.py`: avvio e impostazione

Per scaricare: `npm pack mathlive@0.111.4`, oppure l'archivio `.tgz` dal registro npm. Niente `node_modules` e niente passaggi di compilazione nel repo. Hatchling include già i file dentro `src/pythagraph`: controlla che `.gitignore` non li escluda.

## 1. Il controller non deve conoscere i widget

Oggi `ui/controller.py` prende i widget delle righe con `panel.row(id)`, `panel.table_row(id)` e `panel.slider_row(id)`. Sostituisci ogni uso con metodi del pannello, e implementali in `ExpressionPanel` senza cambiarne il comportamento:

- `focused_id() -> int | None` (usato in `_restore`);
- `open_style(id, style)`;
- `format_slider(id, value) -> str`, `set_slider_playing(id, playing)`; per `set_spec` basta `set_slider`, che esiste;
- `slider_limits` porta con sé i valori scritti dall'utente, così il controller non li legge dal widget;
- `refresh_table(id)`, al posto di `widget.model.dataChanged`; il fuoco di una tabella passa da `focus_row`.

Scrivi il contratto come `Protocol` in `ui/panel_api.py`: tutti i segnali e i metodi usati da `controller.py` e `controller3d.py`.

## 2. Formule incomplete

Mentre si scrive, quasi ogni stato intermedio non è valido (`x+`, `\frac{1}{\placeholder{}}`) e non ha una forma testuale. Non va perso, né salvando né annullando.

- `ExpressionItem.latex: str | None = None`: contiene il LaTeX **solo** quando `parse_latex` fallisce. In quel caso `text` conserva l'ultima formula valida. Appena la formula torna valida, `latex` diventa `None` e `text` è `to_text(ast)`.
- `serialize.py`: chiave `latex` scritta solo se presente, e aggiunta a `_EXPRESSION_KEYS`. I file vecchi si aprono come prima.
- `Workspace.set_line_error(id, error)`: la riga risulta in errore senza passare da `parse`. `set_line` lo cancella. `_push_all` sceglie tra i due.
- «Riga vuota» significa `text == ""` **e** `latex is None`: correggi `_ensure_trailing_blank`, `_clear_line` e gli altri punti che guardano solo `text`.
- `_on_text` oggi esce subito se il testo non cambia: deve comunque azzerare `latex`.
- Formula incompleta: la curva precedente resta per 1 secondo, poi la riga va in errore. Il messaggio «completa la formula» compare con lo stesso ritardo.
- Passando all'editor testuale, `latex` si azzera e si vede l'ultima formula valida.

Nuovo segnale `latex_invalid(id, latex, errore)`, emesso solo dal pannello web.

## 4. Schema locale

Da `file://` Chromium blocca moduli e font. Usa uno schema proprio, `pythagraph:`, registrato con `QWebEngineUrlScheme` **prima** di creare la `QApplication`, e un `QWebEngineUrlSchemeHandler` che serve solo i file dentro `ui/web/`: percorso normalizzato, nessun `..`, tipo MIME esplicito per `.html .js .css .woff2`. `qwebchannel.js` si legge dalla risorsa Qt `:/qtwebchannel/qwebchannel.js`.

Un `QWebEngineUrlRequestInterceptor` blocca ogni richiesta con schema diverso da `pythagraph`, `data`, `blob`. Navigazione, finestre nuove, download e menu contestuale del browser disattivati. Profilo senza salvataggio su disco.

Carica MathLive con uno `<script>` normale (`mathlive.min.js`), non come modulo.

## 5-6. Ponte Python e JavaScript

`QWebChannel` con un oggetto solo. Messaggi in JSON:

- JS → Python: `ready()`, `changed(id, rev, latex)`, `changed_text(id, rev, testo)`, `enter(id)`, `backspace_empty(id)`, `remove(id)`, `move(id, dir)`, `focused(id)`, `toggle(id)`, `command(nome)`.
- Python → JS: `load(items)`, `patch(id, campi)`, `insert(index, item)`, `remove(id)`, `focus(id)`, `theme(nome)`.

Regole:

- Ciò che arriva prima di `ready()` va accodato.
- `WebPanel` riceve LaTeX, chiama `parse_latex` e `to_text`, ed emette `text_changed` o `latex_invalid`. Il controller non vede mai LaTeX valido.
- Python non riscrive mai il campo che ha il fuoco, salvo annulla, ripeti e slider: altrimenti il cursore salta. `sync_rows` viene chiamato spesso: confronta con l'ultimo testo **ricevuto** da quella riga, non con il LaTeX.
- `changed` porta un numero di revisione; Python lo rimanda nelle `patch` del contenuto, e JS ignora quelle più vecchie dell'ultima modifica locale.
- Scritture da Python con `setValue(latex, {silenceNotifications: true})`, così non tornano indietro come modifiche.
- I dati dell'utente entrano nella pagina solo con `textContent` o con le proprietà di MathLive, mai con `innerHTML`.
- **Testo non valido** scritto con l'editor testuale: non ha LaTeX. Mostra quella riga come `<input>` di testo semplice, che usa `changed_text`; quando il testo è valido e il campo perde il fuoco, torna un campo MathLive.
- `last_focus()` e `focused_id()` rispondono dai messaggi `focused`: «Calcolo della riga…» e «Formula in LaTeX…» devono continuare a funzionare.

## Comportamento dei campi

Leggi nomi e opzioni nei file `types/` del pacchetto npm, non andare a memoria.

- `mathVirtualKeyboardPolicy = "manual"`, `menuItems = []`, `MathfieldElement.soundsDirectory = null`, `MathfieldElement.plonkSound = null`; nascondi i pulsanti della tastiera e del menu con `::part(...)`.
- `inlineShortcuts`: sostituisci l'elenco predefinito con uno tuo, generato da Python a partire da `core/names.py` (funzioni, costanti, greche, `for`, `with`), più `sqrt`, `cbrt`, `sum`, `prod`, `int`, `abs`, `<=`, `>=`, `->`. Così nessuna scorciatoia di MathLive contrasta con i nomi dell'applicazione.
- `smartMode = false`, `smartFence = true`, `smartSuperscript = false`: `x^23` deve poter essere scritto per intero nell'esponente.
- `/` crea una frazione con il fattore precedente, `^` apre l'esponente, freccia destra esce: è il comportamento di MathLive, non riscriverlo.
- Invio, Backspace su campo vuoto, frecce su e giù (evento `move-out`): come nel pannello testuale. Annulla la riproduzione del suono con `preventDefault()`.
- **Annulla e ripeti** sono quelli dell'applicazione, non di MathLive: intercetta i tasti in JS, in fase di cattura, e invia `command("undo")` o `command("redo")`. Attenzione a non eseguirli due volte insieme alla scorciatoia del menu. Le altre scorciatoie dei menu (salva, apri, nuovo) devono funzionare anche con il fuoco nella pagina.
- Incollare testo semplice passa da `parse` in Python; se fallisce, lascia fare a MathLive.

## Avvio, impostazione, grafica

- Menu Impostazioni → «Editor»: «Testo» (predefinito) e «Visuale (in prova)», in `QSettings`, con effetto immediato. Il cambio sostituisce il pannello senza toccare documento e cronologia.
- In `__main__.py` importa `QtWebEngineWidgets` prima di creare la `QApplication`. Se l'import fallisce, la voce «Visuale» è disattivata e l'applicazione parte con il testo.
- Se la pagina non arriva a `ready()` entro 10 secondi, o il processo web termina, torna al pannello testuale con un avviso. Nessun dato va perso.
- `QtWebEngine` e il canvas `wgpu` stanno nella stessa finestra. Aggiungi l'opzione di avvio `--present bitmap`, passata a `present_method` di `Canvas2D` e `Canvas3D`, per i sistemi dove il grafico risulta nero o sfarfalla.
- Tema chiaro e scuro con variabili CSS, con i colori di `ui/theme.py`.

## Non ancora in questa tappa

Slider, tabelle, intervalli, etichette, opzioni, regressioni, pulsanti «crea slider», stile, trascinamento. Nel pannello visuale le tabelle si mostrano come riga bloccata «Tabella: usa l'editor di testo»; `WebPanel` ha comunque tutti i metodi di `ui/panel_api.py`, e quelli di queste parti non fanno nulla finché non arriva la 13c. Dillo in `STATE.md`.

## Fine della tappa

Aggiorna `docs/STATE.md`. Nei test manuali, passo per passo, includi: attivare l'editor visuale, una frazione, una radice, un integrale, una formula lasciata a metà e poi salvata e riaperta, annulla e ripeti dentro un campo, scrittura veloce senza salti del cursore, passaggio da visuale a testo e ritorno, un file della fase precedente, il grafico 2D e 3D accanto al pannello web, avvio senza rete.
