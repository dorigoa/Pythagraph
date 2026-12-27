# Fase 6: curve implicite e disequazioni

> **NOTA PER L'UTENTE (l'agente la ignori)**
> Modello: **serve Qwen3.8-Flash-Next**. È una delle fasi più difficili: qui i modelli piccoli tendono a bloccarsi.

Leggi `CLAUDE.md` e `docs/STATE.md`. Nessun test: vedi `CLAUDE.md`.

## Obiettivo

Disegnare `x^2 + y^2 = 1`, `sin(x y) = cos(x)`, `y > x^2`, `1 < x^2+y^2 < 4`, su CPU in `float64`. L'accelerazione su GPU arriva nella fase 12.

## File da creare o modificare

- `sampling/implicit.py`, `sampling/regions.py`
- `render/fill2d.py`
- `ui/canvas2d.py`, `ui/controller.py`

## Curve implicite

Sia `F(x, y) = sinistra - destra`.

1. Griglia iniziale con celle di 8 px, ancorata a multipli interi del passo, con margine di una cella. Una sola valutazione vettoriale.
2. Seleziona le celle con cambio di segno, oppure con vertici sia definiti sia `NaN`, oppure "vicine allo zero": `min|F|` ai vertici minore della variazione massima di `F` nella cella. Aggiungi le celle adiacenti a quelle selezionate.
3. Suddividi in 4 le selezionate e rivaluta solo i vertici nuovi. Ripeti fino a celle di 1 px (3 livelli).
4. Marching squares (estrazione della linea di livello cella per cella) sulle celle finali. Per i due casi ambigui usa il segno di `F` al centro.
5. Posizione sul lato: interpolazione lineare, poi 3 passi di regula falsi vettoriale.
6. **Falsi zeri**: in `1/x = y`, `F` cambia segno anche sull'asintoto. Rivaluta `|F|` nel punto trovato: se è maggiore del minimo dei due estremi del lato, è un polo e va scartato.
7. Limite: 400.000 celle finali. Oltre, fermati a celle più grandi.

Vettorizza con tabelle dei 16 casi, nessun ciclo Python sulle celle. Riduci i vertici duplicati con chiavi intere, non con confronti tra float.

Casi degeneri:
- `(x-y)^2 = 0` e `x^2+y^2 = 0` non cambiano segno. Per le celle vicine allo zero senza cambio di segno, cerca il minimo di `|F|` con 5 passi di Gauss-Newton dal centro usando il gradiente numerico; accetta il punto se `|F|` scende sotto `1e-9 * scala` e resta entro la cella. Unisci i punti accettati di celle adiacenti; quelli isolati diventano puntini.
- Identità come `x = x`: se `F` è zero ovunque, mostra "sempre vera" e non disegnare.
- `F` ovunque non definita: messaggio, non errore.

## Disequazioni

- Due forme: esplicita (`y < g(x)`, `x >= g(y)`) e generale. Le catene e le restrizioni si combinano con "e".
- **Esplicita**: riempi con strisce tra la curva campionata (fase 5) e il bordo della vista. Più nitida e veloce.
- **Generale**: valuta la condizione al centro di celle di 2 px fisici, carica una maschera `r8unorm` come texture e disegnala su tutto lo schermo con campionamento lineare. Opacità 0,25 del colore della riga.
- **Bordo**: disegnato con il metodo delle curve implicite; continuo per `<=` e `>=`, tratteggiato per `<` e `>`. Tratti di bordo dove la regione non è adiacente non vanno disegnati: verifica la condizione a ±1,5 px lungo la normale.
- La maschera è un'istantanea della vista: durante lo spostamento va traslata e scalata come la geometria (fase 5), poi sostituita.
- `r8unorm` richiede righe allineate a 256 byte solo per le copie da buffer; con `queue.write_texture` indica `bytes_per_row` reale.

## Restrizioni

`x^2+y^2=4 {y>0}`: valuta la restrizione nei vertici trovati e taglia i segmenti a cavallo con 10 bisezioni.

## Prestazioni

Durante il trascinamento di slider o vista usa celle finali di 2 px; al rilascio, 1 px. Controlla l'annullamento tra un livello e il successivo.
