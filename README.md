# Pythagraph

Calcolatrice grafica desktop 2D/3D, accelerata su GPU (wgpu + PySide6).

## Installazione

Serve Python >= 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate   # su Windows: .venv\Scripts\activate
pip install -e .
```

## Avvio

```bash
pythagraph
```

oppure, senza installare il pacchetto, dalla cartella del progetto:

```bash
PYTHONPATH=src python -m pythagraph
```

## Comandi nel piano cartesiano

- Trascina con il mouse: sposta la vista.
- Rotella: zoom sul cursore; Shift+rotella solo asse x, Ctrl+rotella solo asse y.
- Doppio clic su zona vuota: ripristina la vista.
