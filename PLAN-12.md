# Fase 12: compilatore da espressioni a shader GPU

> **NOTA PER L'UTENTE (l'agente la ignori)**
> Modello: **serve Qwen3.8-Flash-Next**. È la fase più difficile. È anche **facoltativa**: senza, tutto funziona su CPU. Se dopo alcuni tentativi non converge, saltala e passa alla 13.

Leggi `CLAUDE.md` e `docs/STATE.md`. Nessun test: vedi `CLAUDE.md`.

## Obiettivo

Generare codice WGSL dall'AST per accelerare: riempimento di disequazioni 2D, griglie di `z = f(x,y)`, valutazione di `F` per le implicite 2D e 3D. La CPU resta il riferimento e il ripiego.

## File da creare o modificare

- `codegen/wgsl.py`: da AST a WGSL. Nuovo pacchetto: importa solo `core/`
- `codegen/runtime.wgsl`: funzioni di supporto
- `render/compute.py`: esecuzione dei compute shader
- `render/fill2d.py`, `ui/compute.py`

## Il problema del NaN

WGSL permette al compilatore di assumere che `NaN` e infiniti **non esistano**: `x != x` può essere eliminato. Quindi non propagare `NaN`: ogni sottoespressione genera **due** variabili, valore e validità.

```wgsl
// sqrt(x) + 1/y
let v1 = x;               let k1 = true;
let v2 = sqrt(max(v1, 0.0)); let k2 = k1 && (v1 >= 0.0);
let v3 = y;               let k3 = true;
let v4 = 1.0 / select(v3, 1.0, v3 == 0.0); let k4 = k3 && (v3 != 0.0);
let v5 = v2 + v4;         let k5 = k2 && k4;
```

Regole:
- Ogni operazione rischiosa riceve sempre un argomento sicuro (`max`, `select`, `clamp`).
- Risultati con `abs(v) > 1e30` diventano non validi. Limita l'argomento di `exp` a 80 e quello di `sinh`/`cosh` a 80.
- L'uscita dei compute shader usa un valore sentinella (`3.0e38`) per "non valido", tradotto in `NaN` su CPU.

## Generatore

- `compile_expr(node, variables, workspace) -> CompiledShader | Unsupported`. Forma SSA (una variabile per nodo) con riuso delle sottoespressioni uguali.
- Le variabili utente numeriche (slider) sono in un **uniform buffer**, non nel testo: muovere uno slider non ricompila.
- Le costanti si scrivono con esponente e suffisso (`1.5e0f`). WGSL non converte da intero a float in automatico e segnala errore per costanti fuori intervallo o divisioni costanti per zero.
- Funzioni utente non ricorsive: espansione in linea, massimo 20.000 nodi.
- Potenze: esponente intero costante fino a 16 con moltiplicazioni ripetute; razionale con denominatore dispari con gestione del segno; altrimenti `pow` con base positiva. `pow(x, y)` di WGSL non è definita per `x < 0`.
- `mod`: `a - b * floor(a / b)`, non l'operatore `%`.
- Tratti: `select` annidati; WGSL valuta entrambi i rami, quindi entrambi devono essere sicuri.
- Sommatorie con estremi costanti e massimo 256 termini: ciclo. Derivate: AST già derivato (fase 9).
- `Unsupported`, con ripiego automatico su CPU: ricorsione, liste, integrali, casualità, gamma, distribuzioni.

## Precisione

`float32` ha circa 7 cifre. Prima di usare la GPU in 2D verifica:

`dimensione del pixel nel mondo / max(|limiti della vista|) > 1e-5`

Sotto questa soglia usa la CPU. Per la griglia passa origine e passo e calcola `origine + indice * passo` nello shader. I vertici trovati dalla GPU si raffinano sempre su CPU in `float64`.

## Usi

1. **Disequazioni 2D**: fragment shader a schermo intero, valutato per pixel, 4 campioni per il bordo. Niente più maschera CPU.
2. **Superfici esplicite 3D**: compute shader su griglia, poi il percorso CPU esistente.
3. **Implicite 2D e 3D**: solo valutazione di `F` sulla griglia; selezione ed estrazione restano su CPU.

Dispatch a blocchi (`max-compute-workgroups-per-dimension`), workgroup 8×8 in 2D e 64 in 1D. Lettura dei risultati con buffer `MAP_READ`: imita le interfacce presenti nella versione installata di `wgpu`.

`wgpu` va usato da un solo thread: il lavoratore prepara, il thread dell'interfaccia esegue.

## Robustezza

- Cache delle pipeline per testo WGSL, massimo 128, con eliminazione delle meno usate.
- Errore di compilazione o di validazione: registralo su stderr con il testo WGSL, passa alla CPU, non mostrare nulla all'utente.
- Impostazione "Accelerazione del calcolo": automatica o solo CPU, più una voce del menu Aiuto che indica, per la riga selezionata, se è calcolata su CPU o GPU e perché.
