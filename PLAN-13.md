# Fase 13: editor visuale delle formule

> **NOTA PER L'UTENTE (l'agente la ignori)**
> Modello: **serve Qwen3.8-Flash-Next**. Integrazione tra tre mondi (Qt, JavaScript, parser), piena di dettagli.
> Prima di iniziare: l'agente dovrà scaricare MathLive 0.111.4 (licenza MIT) da npm. Serve la rete sul Raspberry.

Leggi `CLAUDE.md` e `docs/STATE.md`. Nessun test: vedi `CLAUDE.md`.

## Obiettivo

Scrivere frazioni, radici, esponenti e integrali in forma tipografica, al posto del testo semplice, che resta disponibile come opzione.

## Scelta tecnica

**Una sola** `QWebEngineView` per l'intero pannello, non una per riga: ogni vista web costa decine di MB. La lista delle righe diventa una pagina HTML locale con campi MathLive; Python resta l'unico proprietario dei dati.

## File da creare o modificare

- `ui/web/index.html`, `ui/web/panel.js`, `ui/web/panel.css`
- `ui/web/vendor/mathlive/`: `mathlive.min.mjs`, `fonts/`, `LICENSE.txt` dal pacchetto npm `mathlive@0.111.4`, inclusi nel repo
- `ui/web_panel.py`: vista e ponte
- `core/latex_in.py`, `core/latex_out.py`
- `pyproject.toml`: includi i file web nel pacchetto

## Ponte Python e JavaScript

`QWebChannel` con un oggetto solo. Messaggi in JSON:

- JS → Python: `changed(id, latex)`, `enter(id)`, `backspace_empty(id)`, `move(id, dir)`, `reorder(ids)`, `slider(id, value, finale)`, `toggle(id)`, `style(id)`, `create_sliders(names)`.
- Python → JS: `load(items)`, `patch(id, campi)`, `insert(index, item)`, `remove(id)`, `focus(id)`, `theme(nome)`.

Regole:
- Python non riscrive mai il contenuto del campo che ha il fuoco, salvo annulla/ripeti e slider: altrimenti il cursore salta.
- Ogni messaggio da JS porta un numero di revisione; Python lo rimanda nelle `patch`, e JS ignora quelle più vecchie dell'ultima modifica locale.
- I dati dell'utente entrano nella pagina solo con `textContent` o con le proprietà di MathLive, mai con `innerHTML`.
- Nessun accesso alla rete dalla pagina: blocca ogni richiesta non locale con un `QWebEngineUrlRequestInterceptor`.

## Conversione LaTeX

Il formato salvato resta il **testo** della fase 2. Il LaTeX è solo la forma visiva.

`latex_in.py`: tokenizzatore e parser dedicati che producono **lo stesso AST**; non sostituzioni con espressioni regolari. Copri: `\frac`, `\dfrac`, `\sqrt[n]`, `^`, `_`, con e senza graffe (`x^23` in LaTeX è `x^2 3`), `\left \right`, `\cdot`, `\times`, `\sum`, `\prod`, `\int` con estremi, `\frac{d}{dx}`, `\begin{cases}`, `\operatorname{...}`, funzioni con barra, greche, `\le \ge \lt \gt`, `\to`, `\sim`, `\lbrace \rbrace`, `|`, `\placeholder`, spazi (`\,` `\:` `\ `).

- Per `\int ... dt` trova il `dt` corrispondente tenendo conto dell'annidamento.
- Segnaposto vuoto: errore "completa la formula", senza cancellare la curva precedente per 1 secondo.
- Gli errori vanno mostrati sotto la riga; la posizione nel LaTeX non è necessaria.

`latex_out.py`: da AST a LaTeX, per aprire documenti e righe scritte come testo. Deve valere: `latex_in(latex_out(ast)) == ast`.

## Comportamento dell'editor

- Scorciatoie in linea: `sqrt`, `pi`, `theta`, `sum`, `int`, `prod`, `abs` si trasformano digitando. Disattiva quelle predefinite di MathLive in conflitto con i nomi riservati.
- `/` crea una frazione con il fattore precedente, `^` l'esponente, freccia destra esce.
- `(` si chiude da sola. Incollare testo semplice passa dal parser della fase 2.
- Disattiva i suoni e la tastiera virtuale di MathLive; aggiungi una tastiera propria, semplice, apribile con un pulsante.
- Tabelle, slider, errori e valori restano funzionanti nel nuovo pannello: riscrivili in HTML con lo stesso aspetto.

## Convivenza con la grafica

`QtWebEngine` e il canvas `wgpu` stanno nella stessa finestra. Importa `QtWebEngineWidgets` **prima** di creare la `QApplication`. Se il canvas risulta nero o sfarfalla su qualche piattaforma, prevedi il ripiego: opzione `--present bitmap`, passata a `QRenderWidget(present_method="bitmap")`.

Impostazione "Editor": visuale o testo. Se `QtWebEngine` non è disponibile, usa il pannello testuale della fase 4.
