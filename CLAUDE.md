# Pythagraph: regole comuni a tutte le fasi

Calcolatrice grafica desktop 2D/3D in Python, accelerata su GPU.
Il lavoro è diviso in fasi: `PLAN-1.md` ... `PLAN-15.md`. Una sessione = una fase.

## Procedura di ogni sessione

1. Leggi `docs/STATE.md` (dalla fase 2 in poi) e il solo `PLAN-N.md` indicato dall'utente. Non leggere gli altri piani.
2. Parti da `main` aggiornato e crea il branch `fase-N`.
3. Leggi i file esistenti che devi modificare, poi scrivi il codice.
4. Aggiorna `docs/STATE.md` (formato sotto).
5. Fai commit e push del branch `fase-N`.
6. Rispondi con: cosa hai fatto (massimo 5 righe), eventuali parti incomplete, elenco dei **test manuali** per l'utente. Poi fermati.
7. Se l'utente segnala errori, correggili sullo stesso branch. Fai il merge in `main` solo quando l'utente scrive che la fase va bene.

## NESSUN TEST DA PARTE DELL'AGENTE

Non va perso tempo per i test. In concreto:

- NON scrivere test automatici, NON creare una cartella `tests/`, NON installare pytest o simili.
- NON eseguire test, NON lanciare l'applicazione, NON scrivere script di prova, benchmark o demo.
- NON simulare schermi (xvfb, offscreen) e NON catturare screenshot.
- I test li fa l'utente, a mano, a fine fase, su un altro computer con schermo e GPU.

A fine fase scrivi tu l'elenco dei test manuali: da 5 a 12 voci, ognuna con **azione precisa** (cosa digitare o cliccare) e **risultato atteso**. Includi almeno due casi limite. Non dichiarare mai "funziona" o "verificato": scrivi "implementato, da provare".

## Vincoli tecnici

- Python >= 3.12, type hint ovunque, `from __future__ import annotations`.
- Dipendenze ammesse: `PySide6`, `wgpu`, `rendercanvas`, `numpy`, `scipy`. Altre solo se un piano le nomina.
- Grafica: solo `wgpu` con shader WGSL. Vietati OpenGL, matplotlib, pyqtgraph, vispy, pygfx.
- Piattaforme: Linux (x86_64, aarch64), macOS, Windows. Nessun percorso o comando specifico di un sistema.
- `wgpu` cambia spesso interfaccia: imita il codice già presente in `render/`, non andare a memoria. In caso di dubbio leggi il sorgente installato nel virtualenv.
- Mai `eval`, `exec` o `pickle` su testo o file dell'utente.
- Commenti e identificatori in inglese. Testi dell'interfaccia in italiano, tutti in `ui/strings.py`.

## Originalità

Nessun codice, testo, icona, logo, palette o layout copiato da Desmos o da altri prodotti. Il nome Desmos non compare nell'applicazione.

## Architettura

```
src/pythagraph/
  __main__.py        avvio
  core/              matematica pura: NON importa Qt né wgpu
  sampling/          da espressioni a geometria (array NumPy): NON importa Qt né wgpu
  render/            pipeline wgpu e shader: NON importa core/
  ui/                finestre e widget Qt; collega i tre livelli sopra
docs/STATE.md
```

Flusso: testo -> token -> AST -> classificazione -> campionamento -> geometria -> GPU.

(AST = albero sintattico astratto: la formula rappresentata come albero di nodi.)

### Regole numeriche

- Tutto il calcolo su CPU è in `float64`. La conversione a `float32` avviene solo al momento di caricare i dati sulla GPU, **dopo** aver trasformato le coordinate in pixel (2D) o in coordinate normalizzate della scatola (3D). Mai passare coordinate del mondo 2D in `float32`: a zoom elevato si perde precisione.
- `NaN` significa "non definito" e interrompe una curva. `inf` va trattato come non definito quando si disegna.
- Le operazioni NumPy sui dati utente girano dentro `np.errstate(all="ignore")`.

### Errori

Ogni errore dovuto all'utente è una `MathError(message, start, end)` definita in `core/errors.py`: messaggio in italiano e posizione nel testo. L'interfaccia lo mostra accanto alla riga; l'applicazione non deve mai chiudersi per una formula sbagliata.

## Formato di docs/STATE.md

Massimo 150 righe, riscritto (non accodato) a ogni fase:

- **Fasi completate**: una riga ciascuna.
- **Interfacce pubbliche**: per ogni modulo, firme di classi e funzioni usate da altri moduli.
- **Decisioni**: scelte non ovvie, con il motivo.
- **Problemi noti**: limiti e parti incomplete.

## Stile di lavoro

- Fai solo ciò che chiede la fase. Le idee extra vanno in "Problemi noti", non nel codice.
- Se il piano contraddice il codice esistente, prevale il codice: adegua i nomi e annotalo in `STATE.md`.
- File sotto le 500 righe circa; se crescono, dividili per responsabilità.
- Niente segnaposto: nessun `TODO`, `pass` o `NotImplementedError` in funzioni che la fase richiede.
