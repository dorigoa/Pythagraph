# Fase 13a: conversione tra formule e LaTeX

> **NOTA PER L'UTENTE (l'agente la ignori)**
> Modello: **serve Qwen3.8-Flash-Next**. È la prima di tre tappe (13a, 13b, 13c), una sessione ciascuna.
> In questa tappa il pannello non cambia: si aggiunge solo una finestra di controllo nel menu Aiuto. Non serve la rete.

Leggi `CLAUDE.md` e `docs/STATE.md`. Nessun test: vedi `CLAUDE.md`.
Branch: `fase-13a`, da `main` aggiornato. Non leggere gli altri piani.

## Obiettivo

Passare dall'AST al LaTeX e dal LaTeX **allo stesso AST**, per l'editor visuale della tappa successiva. Il formato salvato resta il **testo** della fase 2: il LaTeX è solo la forma visiva.

Scrivi i file man mano, nell'ordine elencato. Non progettare tutto prima di scrivere.

## File da creare o modificare

1. `core/printer.py`: due correzioni (sotto)
2. `core/latex_out.py`: da AST a LaTeX
3. `core/latex_lexer.py`, `core/latex_in.py`: da LaTeX ad AST
4. `ui/latex_dialog.py`, `ui/main_window.py`, `ui/controller.py`, `ui/strings.py`: menu Aiuto

`core/` non importa Qt né wgpu. Interfaccia pubblica: `to_latex(node) -> str` e `parse_latex(text) -> Node` (solleva `MathError`, come `parse`).

## Correzioni a `core/printer.py`

`to_text` diventa il modo in cui si salva ciò che l'utente scrive nell'editor visuale, quindi deve essere fedele. Oggi sbaglia in due casi:

- `sin(x)^(-1)` viene scritto `sin^(-1)(x)`, che riletto significa `asin(x)`. Con esponente uguale a -1 e funzione in `_ARC_BASE` (`core/parser.py`) scrivi `(sin(x)) ^ (-1)`.
- `(d/dx x) * 2` viene scritto `d/dx x * 2`, che riletto deriva anche il 2. Una `Derivative` come fattore sinistro di `*` o `/` va tra parentesi.

## Regola di fedeltà

Per ogni `n = parse(testo)` valido: `parse_latex(to_latex(n)) == n` e `parse(to_text(n)) == n`.
Unica eccezione: `√x` e `sqrt(x)` sono nodi diversi (`Unary("√", …)` e `Call(sqrt)`) ma lo stesso disegno. `parse_latex` produce sempre `Call(Name("sqrt"), …)`.

## Da AST a LaTeX

Stessa struttura di `core/printer.py`, con i livelli di precedenza. Le parentesi sono `\left( … \right)`.

- **Quoziente**: `\frac{a}{b}`, senza parentesi attorno ad `a` e `b`. Come base di una potenza va tra parentesi.
- **Prodotto**: `\cdot`, tranne un numero seguito da un nome, una funzione, una radice o una potenza con base un nome: `2x`, `3\sin\left(x\right)`. Mai accostare due lettere: `s`, `i`, `n` diventerebbero `\sin`. Mai accostare un nome e una parentesi: diventerebbe una chiamata.
- **Potenza**: `a^{b}`, esponente sempre tra graffe e senza parentesi. `\sin^{2}\left(x\right)` per `Binary("^", Call(sin), 2)`; con esponente -1 scrivi `\left(\sin\left(x\right)\right)^{-1}`.
- **Radici**: `\sqrt{x}`; `nthroot` diventa `\sqrt[n]{x}` (l'indice è il **primo** argomento, vedi `_nthroot` in `core/builtins.py`); `cbrt` resta `\operatorname{cbrt}`.
- **`abs`** con un argomento: `\left|x\right|`.
- **Funzioni**: comando LaTeX quando il nome coincide (`\sin`, `\arcsin`, `\sinh`, `\ln`, `\log`, `\exp`, `\min`, `\max`), altrimenti `\operatorname{nome}`. `asin` e `arcsin` sono nomi diversi: non scambiarli. `log_2` diventa `\log_{2}`.
- **Nomi**: greche con il loro comando minuscolo (`\theta`; `Γ` e `γ` sono già lo stesso nome nel lexer, quindi `parse_latex` legge `\Gamma` come `gamma`), pedici tra graffe `a_{12}`, `pi` `\pi`, `infinity` `\infty`, `tau` `\tau`.
- **Numeri**: mai notazione con esponente, perché `1e-7` in LaTeX è un prodotto per `e`. Usa `format(Decimal(repr(v)), "f")`.
- **Somme**: `\sum_{n=1}^{10}`, `\prod`. Corpo tra parentesi se ha precedenza più bassa del prodotto. Una somma, un prodotto o una derivata come fattore sinistro vanno tra parentesi.
- **Integrali**: `\int_{a}^{b} corpo\,\mathrm{d}t`. **Derivate**: `\frac{d}{dx}` con la stessa regola delle somme per il corpo.
- **Tratti**: `\begin{cases} valore & condizione \\ … \end{cases}`. Ramo finale senza condizione: seconda cella vuota. Condizione senza valore: prima cella vuota.
- **Restrizione** (`Restrict`): `\left\lbrace condizione\right\rbrace` dopo l'espressione. Un `Piecewise` moltiplicato usa sempre `\cdot`.
- **Resto**: `\le \ge < >`, `\to`, `\sim`, `\ldots`, `\operatorname{for}`, `\operatorname{with}`, `f'`, `!`, liste, indici, `.x`, `.\operatorname{pdf}`.

## Da LaTeX ad AST

Tokenizzatore e parser a discesa ricorsiva dedicati, **non** sostituzioni con espressioni regolari e **non** conversione in testo. Le regole di costruzione dei nodi sono quelle di `core/parser.py`: leggile prima e rispetta gli stessi casi, in particolare `CallOrMul`, `Restrict` contro `Piecewise`, `sin^{-1}(x)` = `asin(x)`, limite di annidamento.

Accetta tutto ciò che produce `to_latex`, più le varianti scritte da MathLive:

- argomenti senza graffe: `\frac12`, `\sqrt2`, `x^2`. Attenzione: `x^23` è `x^2 \cdot 3`;
- `\dfrac`, `\tfrac`, `\times`, `\div`, `/`, `*`, `\leq`, `\geq`, `\lt`, `\gt`, `\rightarrow`, `\lbrack`, `\rbrack`, `\lvert`, `\rvert`, `\vert`, `\{`, `\}`, `\dots`, `\cdots`, `...`;
- `\left`, `\right`, `\mleft`, `\mright`, `\bigl` e simili: il delimitatore che segue è ciò che conta;
- `\mathrm{…}`, `\operatorname{…}`, `\mathit{…}`, `\text{…}` con il nome di una funzione o di una parola chiave; `\mathrm{d}`, `\differentialD`, `\exponentialE`;
- `f^{\prime}`, `f^{\prime\prime}`, `f'`;
- spazi: `\,` `\:` `\;` `\!` `\ ` `\quad` `~`. Il carattere `~` in LaTeX è uno spazio: la regressione si scrive `\sim`;
- lettere consecutive (`mean`, `xy`): stessa divisione del lexer testuale. Rendi pubblica `_longest_name` di `core/lexer.py` e riusala.

`dt` dell'integrale: il primo `d` allo stesso livello di parentesi, dopo aver scartato quelli degli integrali annidati, seguito da un nome. `\mathrm{d}` ha precedenza sulla lettera `d`.
Estremi di somme e integrali in qualunque ordine (`^{b}_{a}` è valido).
`\placeholder{}` e gruppi vuoti `{}` dove serve un valore: errore «completa la formula». Comando sconosciuto: errore con il nome del comando.
Testo vuoto o di soli spazi: `Empty()`.

## Controllo visibile all'utente

Menu **Aiuto**, nuova voce «Formula in LaTeX…», sempre attiva. Apre una finestra con:

- casella «Testo», già riempita con la riga che ha avuto per ultima il fuoco (`panel.last_focus()`), o vuota se non c'è;
- casella «LaTeX», modificabile;
- pulsanti «Testo → LaTeX» e «LaTeX → Testo»;
- una riga di esito: «Conversione fedele» se `parse_latex(to_latex(n))` coincide con `n` (con l'eccezione della radice), altrimenti «Conversione NON fedele»; oppure il messaggio dell'errore.

La finestra non modifica mai il documento.

## Fine della tappa

Aggiorna `docs/STATE.md`: interfacce nuove e, tra i problemi noti, che mancano 13b (pannello web) e 13c (pannello completo).
Nei test manuali spiega passo per passo come aprire la finestra e dai **coppie precise** da copiare, con l'esito atteso: almeno una frazione con potenza, una radice ennesima, un integrale dentro un integrale, una sommatoria moltiplicata per un numero, una definizione a tratti, `sin(x)^(-1)`, `(d/dx x^2)*3`, `x^23` e `\frac12` dal lato LaTeX, una formula incompleta.
