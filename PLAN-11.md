# Fase 11: superfici implicite 3D, trasparenza, solidi

> **NOTA PER L'UTENTE (l'agente la ignori)**
> Modello: **serve Qwen3.8-Flash-Next**. Estrazione di superfici e trasparenza corretta sono delicate.

Leggi `CLAUDE.md` e `docs/STATE.md`. Nessun test: vedi `CLAUDE.md`.

## Obiettivo

Disegnare `x^2+y^2+z^2 = 9`, superfici con singolarità, disequazioni 3D, e rendere trasparenti le superfici.

## File da creare o modificare

- `sampling/implicit3d.py`
- `render/transparency.py`, `render/mesh3d.py`
- `ui/canvas3d.py`, `ui/controller.py`

## Superfici implicite

`F(x, y, z) = 0` sulla scatola visibile.

- Metodo: **marching tetrahedra**, con ogni cubo diviso in 6 tetraedri attorno alla stessa diagonale. Non ha casi ambigui e richiede una tabella di soli 16 casi: evita le tabelle a 256 casi di marching cubes, facili da sbagliare a memoria.
- Struttura a due livelli: griglia grossolana 48³; seleziona i blocchi con cambio di segno o vicini allo zero (criterio della fase 6) e i loro adiacenti; suddividi solo quelli per 4, fino a 192³ equivalenti. Durante il trascinamento di uno slider resta alla griglia grossolana per 2.
- Tutto vettoriale, a blocchi di al massimo 2 milioni di valutazioni, con controllo di annullamento tra i blocchi.
- Vertici unici per lato tramite chiavi intere (`np.unique` su indici di lato codificati in `int64`), poi 2 passi di regula falsi.
- Normali dal **gradiente** di `F` (simbolico, fase 9; numerico come ripiego), non dalle facce. Gradiente quasi nullo: usa la normale della faccia.
- Scarta i poli con il criterio di `|F|` della fase 6.
- Orientamento coerente dei triangoli secondo il gradiente.

## Disequazioni e restrizioni 3D

- `x^2+y^2+z^2 < 9`: superficie di bordo semitrasparente più **tappi** sulle facce della scatola, dove la condizione è vera. I tappi si calcolano in 2D con la fase 6 sulle 6 facce.
- `z = f(x,y) {x^2+y^2<4}`: taglio per triangolo con bisezione lungo i lati, non solo scarto dei triangoli.
- Catene (`1 < x^2+y^2+z^2 < 4`): una superficie per confronto, filtrata dalle altre condizioni.

## Trasparenza

Trasparenza indipendente dall'ordine, pesata e miscelata (weighted blended order-independent transparency):
1. Superfici opache con scrittura della profondità.
2. Superfici trasparenti: test di profondità attivo, scrittura disattiva, su due texture: accumulo `rgba16float` (somma) e trasmittanza `r8unorm` (moltiplicazione `zero` / `one-minus-src`).
3. Composizione a schermo intero.

- Anche queste texture sono multicampione 4x e vanno risolte prima della composizione. Se `rgba16float` multicampione non è disponibile sull'adapter, usa la trasparenza senza antialiasing.
- Disegna entrambe le facce, con un leggero effetto di bordo (più opaco dove la normale è perpendicolare alla vista) per leggere la forma.
- Le linee della maglia restano leggermente più opache della superficie.

## Extra 3D

- `sphere(centro, raggio)`, `triangle(p, q, r)` come nomi riservati.
- Coordinate cilindriche: `r = f(theta, z)`, `z = f(r, theta)`; sferiche: `rho = f(theta, phi)`. Conversione in superficie parametrica nella classificazione.
- Piano di sezione trascinabile lungo x, y o z, con la curva di intersezione evidenziata.
- Esportazione della mesh in STL binario, in coordinate del mondo.
