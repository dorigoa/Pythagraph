# Fase 7: tabelle, regressioni, statistica

> **NOTA PER L'UTENTE (l'agente la ignori)**
> Modello: **Qwen4 è sufficiente**. Il calcolo delicato è affidato a SciPy.

Leggi `CLAUDE.md` e `docs/STATE.md`. Nessun test: vedi `CLAUDE.md`.

## Obiettivo

Tabelle di dati collegate alle espressioni, regressioni con `~`, grafici statistici.

## File da creare o modificare

- `core/document.py`: `TableItem`
- `core/regression.py`, `core/stats.py`
- `ui/table_row.py`, `ui/regression_view.py`
- `ui/controller.py`, `ui/expression_panel.py`

## Tabelle

- Le colonne hanno un'intestazione: un **nome** (`x_1`, `y_1`) che definisce una lista, oppure un'**espressione** (`x_1^2`, `f(x_1)`) che calcola una colonna in sola lettura.
- Le celle accettano espressioni (`pi/2`, `a+1`). Cella vuota → `NaN`, esclusa da grafici e regressioni.
- C'è sempre una riga e una colonna vuota in più. Tab, Invio e frecce spostano tra le celle.
- Incolla da foglio elettronico: separatori tabulazione, punto e virgola o virgola; riconosci la virgola decimale quando il separatore non è la virgola.
- Importazione di file CSV (testo con valori separati), con riconoscimento dell'intestazione.
- Ogni colonna dopo la prima si disegna contro la prima: punti, linee o entrambi. Stile per colonna.
- I punti di celle numeriche sono trascinabili, con opzione per bloccare x, y o entrambi.
- Limite di 10.000 righe: usa `QTableView` con un modello, non widget per cella.

Per il workspace ogni colonna è una definizione con un proprio `id`: riusa le regole su duplicati e dipendenze.

## Regressioni

`y_1 ~ m x_1 + b`: le liste sono i dati, i nomi non definiti altrove sono i **parametri**.

- Riconosci se il modello è lineare nei parametri, tramite AST: ogni parametro compare solo in somme e come fattore di termini senza altri parametri. In quel caso usa `numpy.linalg.lstsq`.
- Altrimenti `scipy.optimize.least_squares` da più punti di partenza: tutti 1, più 20 estrazioni log-uniformi con segno casuale e seme fisso. Tieni il residuo minore.
- Rispetta le restrizioni sui parametri, se sono intervalli costanti (`{b>0}`), con `bounds`.
- Mostra: valori dei parametri, R² (coefficiente di determinazione) per modelli lineari con termine costante, altrimenti RMSE (radice dell'errore quadratico medio), e un pulsante per disegnare i residui, che crea la lista `e_1`.
- I parametri trovati sono visibili alle altre righe come variabili. Un parametro definito altrove è fisso.
- Se `x_1` è la prima variabile, disegna la curva del modello sostituendo `x_1` con `x`.
- Dati insufficienti, matrice singolare o mancata convergenza: messaggio chiaro.
- Calcolo nel thread di lavoro, con annullamento.

## Statistica

Funzioni sulle liste già in `core/names.py`: completa quelle mancanti. `quantile` usa interpolazione lineare; `stdev` divide per n-1, `stdevp` per n.

Grafici, come funzioni nuove riservate:
- `histogram(L, larghezza)`, `dotplot(L)`, `boxplot(L)`.
- Distribuzioni: `normal(m, s)`, `uniform(a, b)`, `binomial(n, p)`, `poisson(l)`, `tdist(gl)`. La riga disegna la densità; `.pdf(x)`, `.cdf(x)`, `random(dist, n)` funzionano come espressioni. Usa `scipy.stats`.
- `random` ha un seme salvato nel documento e un comando "nuovi numeri casuali".

Aggiorna lexer, nomi riservati e membri dopo il punto; un nome utente non deve cambiare significato a sorpresa: i nomi nuovi hanno più di una lettera, quindi non toccano le variabili.
