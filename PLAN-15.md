# Fase 15: azioni, organizzazione, rifinitura, pacchetti

> **NOTA PER L'UTENTE (l'agente la ignori)**
> Modello: **Qwen4 è sufficiente**.
> I pacchetti si costruiscono solo sulla piattaforma di destinazione: Linux sul PC, macOS sul Mac.

Leggi `CLAUDE.md` e `docs/STATE.md`. Nessun test: vedi `CLAUDE.md`.

## Obiettivo

Completare le funzioni interattive e rendere l'applicazione installabile.

## File da creare o modificare

- `core/actions.py`
- `core/document.py`: `NoteItem`, `FolderItem`, `ImageItem`
- `ui/ticker.py`, `ui/examples.py`, `ui/shortcuts.py`
- `examples/*.pygraph`
- `packaging/`

## Azioni

La sintassi `a -> a + 1, b -> 0` è già riconosciuta (fase 2).

- Un'azione valuta **prima** tutti i lati destri con i valori correnti, poi assegna: `a -> b, b -> a` scambia i valori.
- Bersagli ammessi: righe `NUMBER_DEF` e definizioni di lista o punto letterali. Altri bersagli: errore chiaro.
- Azioni con nome: `S = a -> a+1`; con parametri: `S(k) = a -> a+k`. Azioni condizionate con i tratti: `{a<10: a -> a+1}`.
- Esecuzione: pulsante nella riga, clic su un punto o poligono (campo "al clic" nello stile), ticker.
- **Ticker**: un'azione ripetuta ogni N millisecondi, con avvio e arresto; la variabile `dt` contiene i millisecondi trascorsi. Se l'azione richiede più tempo dell'intervallo, salta i passi arretrati.
- Un clic crea un passo di annullamento; il ticker ne crea uno solo, all'arresto.
- Riscrivi il testo della riga bersaglio con `repr` del numero, senza perdere precisione.

## Organizzazione

- **Note**: testo libero su più righe.
- **Cartelle**: richiudibili, con visibilità complessiva; trascinamento dentro e fuori. Una cartella chiusa mantiene attive le definizioni. Sostituisci l'intestazione provvisoria della fase 14.
- **Immagini**: PNG o JPEG con centro, larghezza, altezza, angolo e opacità come espressioni; incorporate nel file in base64, con avviso oltre 5 MB. Angoli trascinabili quando i valori sono letterali o slider.
- **Colori calcolati**: campo colore di una riga con espressione `rgb(...)` o `hsv(...)`, anche liste per colorare famiglie di curve e punti.
- Duplica riga, copia e incolla tra documenti, ricerca nel pannello.

## Rifinitura

- Scorciatoie da tastiera con finestra di riepilogo; usa le sequenze standard di Qt, così Cmd e Ctrl sono corretti ovunque.
- Guida integrata: sintassi e funzioni disponibili, generata da `core/names.py` con una descrizione e un esempio per ogni nome.
- 8 documenti di esempio **originali**, almeno: famiglia di sinusoidi, serpentina di Newton con slider, curva implicita, regressione su tabella, superficie esplicita 3D, superficie implicita 3D, costruzione geometrica, simulazione con ticker.
- Accessibilità di base: ordine di tabulazione, nomi accessibili dei controlli, contrasto sufficiente nei due temi.
- Schermata informazioni: versione, GPU in uso, licenze delle dipendenze (PySide6 è LGPL; MathLive è MIT).
- Icona originale, disegnata in SVG: un serpente stilizzato che forma una sinusoide.

## Pacchetti

- `pyside6-deploy` oppure PyInstaller, con i file web di MathLive, gli esempi e le librerie native di `wgpu` incluse. Scrivi configurazione e istruzioni in `packaging/README.md`; **non** eseguire la costruzione.
- Linux: AppImage o cartella con file `.desktop`; associazione dell'estensione `.pygraph`. macOS: `.app` non firmata, con istruzioni per il primo avvio. Windows: cartella eseguibile.

## Chiusura

In `docs/STATE.md` aggiungi una sezione **Non coperto**: numeri complessi, matrici, suoni, braille e lettura vocale delle formule, collaborazione in rete. Aggiorna `README.md` con installazione, funzioni e limiti.
