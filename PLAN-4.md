# Fase 4: pannello delle espressioni, slider, prime curve

> **NOTA PER L'UTENTE (l'agente la ignori)**
> Modello: **Qwen4 è sufficiente**. Lavoro di interfaccia Qt, senza matematica delicata.

Leggi `CLAUDE.md` e `docs/STATE.md`. Nessun test: vedi `CLAUDE.md`.

## Obiettivo

Prima versione utilizzabile: scrivo `y = a sin(x)`, compare la curva, creo lo slider `a` e la curva si muove.

## File da creare o modificare

- `core/document.py`: modello dei dati salvabili (nessun Qt)
- `ui/expression_panel.py`, `ui/expression_row.py`, `ui/slider_row.py`
- `ui/controller.py`: collega documento, workspace, campionamento e canvas
- `sampling/explicit.py`: campionamento **uniforme** (la fase 5 lo renderà adattivo)
- `ui/canvas2d.py`: disegno delle curve

## Documento

```python
@dataclass
class LineStyle: color: str; width: float = 2.5; opacity: float = 1.0; dash: str = "solid"; visible: bool = True
@dataclass
class SliderSpec: min: float = -10; max: float = 10; step: float | None = None; playing: bool = False; mode: str = "bounce"; speed: float = 1.0
@dataclass
class ExpressionItem: id: int; text: str; style: LineStyle; slider: SliderSpec | None
@dataclass
class Document: items: list[Item]; view2d: ...; next_id: int
```

`Item` è l'unione dei tipi di riga; altre fasi aggiungeranno tabelle, note e cartelle: scrivi il codice in modo che un nuovo tipo si aggiunga senza toccare quelli esistenti.

## Pannello

- Lista verticale scorrevole di righe. Ogni riga: pastiglia colorata (clic = mostra/nascondi, clic destro o pressione lunga = stile), editor di testo, pulsante di eliminazione visibile al passaggio del mouse.
- Editor: `QPlainTextEdit` su una riga che va a capo e cresce in altezza. L'editor sta dietro l'interfaccia `FormulaEditor` (metodi `text()`, `set_text()`, `focus_end()`, segnali `changed`, `enter`, `backspace_empty`, `move_up`, `move_down`): la fase 13 lo sostituirà.
- Invio: nuova riga sotto. Backspace su riga vuota: la elimina e va alla precedente. Frecce su/giù: cambia riga.
- C'è sempre una riga vuota in fondo.
- Riordino trascinando la maniglia a sinistra.
- Sotto l'editor: errore in rosso, oppure il valore calcolato (`= 3.1416`) per le righe `VALUE` e `VALUE_DEF`. Per le liste mostra i primi 10 elementi e la lunghezza.
- Se l'errore ha `missing`: pulsanti "crea slider: a, b, tutti".

## Slider

- Una riga `NUMBER_DEF` mostra lo slider con minimo, massimo e passo modificabili. Se il valore scritto esce dai limiti, allarga i limiti.
- Trascinando si aggiorna il testo con un numero di cifre sensato rispetto alla corsa dello slider, tramite `workspace.set_number` (niente parsing).
- Riproduzione: modi avanti-indietro, ciclo, una volta sola; velocità regolabile. Un solo `QTimer` per tutti gli slider, passo basato sul **tempo trascorso**, non sul numero di fotogrammi.

## Aggiornamento

- Digitazione: aggiornamento dopo 60 ms di pausa. Slider: immediato, al massimo uno per fotogramma.
- Ricalcola solo gli id restituiti da `workspace.update()`. Spostamento e zoom ricampionano tutte le curve visibili.
- Se una riga diventa errata mentre scrivi, la sua curva sparisce, le altre restano.

## Curve

- Disegna `EXPLICIT_Y`, `EXPLICIT_X` e `FUNCTION_DEF` con `plot_as`, incluse le famiglie da liste.
- Campionamento uniforme: 2 campioni per pixel fisico, più un margine di 2 px ai lati. Interrompi la curva se un estremo è `NaN` o infinito.
- Restituisce segmenti `(n, 2, 2)` in coordinate mondo; conversione in pixel in `float64`, taglio dei segmenti fuori vista di oltre 1 schermo, poi `float32`.
- Tratteggi: realizzati nello shader con la lunghezza d'arco cumulata in pixel, passata come attributo per segmento.
- Curve con opacità < 1: i giunti tra segmenti si sovrappongono e appaiono più scuri. Disegna la curva opaca in una texture intermedia e componila con l'opacità. Fallo solo quando l'opacità è < 1.

## Stile

Finestrella con palette originale di 8 colori ben distinguibili anche da daltonici, spessore, opacità, tratto continuo/tratteggiato/punteggiato. Le nuove righe prendono il colore successivo.

## Fuori ambito

Parametriche, polari, implicite, punti: per ora la riga mostra "tipo non ancora disegnato".
