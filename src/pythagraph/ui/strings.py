"""All user-visible Italian texts of the interface."""

from __future__ import annotations

APP_TITLE = "Pythagraph"

MENU_FILE = "&File"
MENU_EXIT = "&Esci"
MENU_IMPORT_CSV = "Importa &CSV…"
MENU_DATA = "&Dati"
MENU_NEW_RANDOM = "&Nuovi numeri casuali"
MENU_TABLE = "&Tabella"
MENU_NEW_TABLE = "&Nuova tabella"
MENU_VIEW = "&Vista"
MENU_RESET_VIEW = "&Ripristina vista"

# -- documents and menus (phase 8) ----------------------------------------------
FILE_NEW = "&Nuovo"
FILE_OPEN = "&Apri…"
FILE_RECENT = "Documenti &recenti"
FILE_RECENT_CLEAR = "Svuota l’elenco"
FILE_SAVE = "&Salva"
FILE_SAVE_AS = "Salva con &nome…"

MENU_EDIT = "&Modifica"
EDIT_UNDO = "&Annulla"
EDIT_REDO = "&Ripeti"

MENU_EXPORT = "&Esporta"
EXPORT_PNG = "&Immagine PNG…"
EXPORT_SVG = "Immagine &SVG…"
EXPORT_CSV = "Dati &CSV…"
EXPORT_CLIPBOARD = "&Copia immagine negli appunti"

MENU_SETTINGS = "I&mpostazioni"
SETTINGS_GRAPH = "&Grafico…"
MENU_THEME = "&Tema"
THEME_SYSTEM = "di &sistema"
THEME_LIGHT = "&chiaro"
THEME_DARK = "&scuro"
MENU_ACCEL = "Acce&lerazione del calcolo"
ACCEL_AUTO = "&Automatica"
ACCEL_CPU = "S&olo CPU"

TITLE_FORMAT = "{name} — Pythagraph"
TITLE_MODIFIED_FORMAT = "{name} * — Pythagraph"
UNTITLED_NAME = "Senza nome"

CONFIRM_DISCARD_TITLE = "Modifiche non salvate"
CONFIRM_DISCARD_TEXT = (
    "Il documento ha modifiche non salvate.\n"
    "Vuoi continuare perdendo le modifiche?"
)
CANNOT_OPEN_TITLE = "Impossibile aprire il file"
CANNOT_SAVE_TITLE = "Impossibile salvare il file"
VERSION_WARNING_TEXT = (
    "Il file è stato salvato con una versione più recente di Pythagraph:\n"
    "alcune parti potrebbero non essere state caricate."
)
RECOVER_TITLE = "Ripristino dopo un errore"
RECOVER_FAILED = "La copia di salvataggio automatico non è leggibile."
RECOVER_TEXT = (
    "Pythagraph risulta chiuso in modo anomalo.\n"
    "Vuoi ripristinare l’ultima copia di salvataggio automatico?"
)
AUTOSAVE_NAME = "autosave.pygraph"
RECENT_MAX = 8

PANEL_TOGGLE_SHOW = "Mostra il pannello"
PANEL_TOGGLE_HIDE = "Nascondi il pannello"

# -- expression panel ---------------------------------------------------------
ROW_DELETE = "Elimina la riga"
ROW_HANDLE = "Trascina per riordinare"
ROW_PILL_SHOW = "Mostra la curva"
ROW_PILL_HIDE = "Nascondi la curva"
ROW_PILL_STYLE = "cambia lo stile (tasto destro o pressione lunga)"
ROW_NOT_DRAWN = "tipo non ancora disegnato"
ROW_CALC_FAILED = "errore interno nel calcolo di questa riga"
ROW_ALWAYS_TRUE = "sempre vera"
ROW_UNDEFINED = "non definita"
# -- geometric objects (phase 14a) ---------------------------------------------
ROW_GEOMETRY_UNDEFINED = "non definito"
ROW_GEOMETRY_3D = "si disegna solo nel piano"
ROW_CREATE_SLIDER = "crea slider"
ROW_CREATE_SLIDER_ALL = "tutti"
# -- visual editor (phase 13b) ------------------------------------------------
ROW_INCOMPLETE = "Completa la formula"
WEB_FAILED_TITLE = "Editor visuale"
WEB_FAILED_TEXT = (
    "L’editor visuale non ha risposto: si torna all’editor di testo.\n"
    "Nessun dato è andato perso."
)
WEB_CANNOT_START = "L’editor visuale non si avvia: resta l’editor di testo."
MENU_EDITOR = "&Editor"
EDITOR_TEXT = "&Testo"
EDITOR_VISUAL = "&Visuale"
ROW_T_RANGE = "intervallo di t"
ROW_LABEL = "etichetta"
# -- on-screen keyboard (phase 13c) --------------------------------------------
KEYPAD_TOGGLE = "Tastiera su schermo"
KEYPAD_CLOSE = "Chiudi la tastiera"
KEYPAD_PAGE2 = "altre funzioni"
KEYPAD_PAGE1 = "tasti base"
KEYPAD_PIECEWISE = "a tratti"

# -- 3D mode (phase 10) ---------------------------------------------------------
MODE_2D = "Piano &2D"
MODE_3D = "Spazio &3D"
MENU_VIEW_FRONT = "Vista &frontale"
MENU_VIEW_SIDE = "Vista &laterale"
MENU_VIEW_TOP = "Vista &dall’alto"
MENU_INERTIA = "&Rotazione con inerzia"
EXPORT_SVG_NOT_3D = "L’immagine SVG non è disponibile nella vista 3D."
ROW_U_RANGE = "intervallo di u"
ROW_V_RANGE = "intervallo di v"
SURFACE_MESH = "maglia"
SURFACE_COLORMAP = "scala di colori"

# -- 3D mode (phase 11) ---------------------------------------------------------
MENU_SECTION = "Piano di sezione"
SECTION_NONE = "Nessuno"
SECTION_X = "Asse x"
SECTION_Y = "Asse y"
SECTION_Z = "Asse z"
SECTION_HINT = "Trascina con Ctrl+trascinamento per spostare il piano"
EXPORT_STL = "Mesh &STL…"
EXPORT_STL_TITLE = "Esporta mesh STL"
STL_NOT_3D = "L’esportazione STL è disponibile solo nella vista 3D."
STL_EMPTY = "Nessuna superficie 3D da esportare."
STL_FILTER = "File STL (*.stl)"

POINT_JOIN = "unisci con linee"
POINT_FILL = "riempi poligono"
POINT_SHAPES: tuple[tuple[str, str], ...] = (
    ("circle", "pieno"),
    ("ring", "vuoto"),
    ("cross", "croce"),
    ("square", "quadrato"),
    ("diamond", "rombo"),
)

TRACE_FORMAT = "({x}, {y})"

# -- tables (phase 7) -----------------------------------------------------------
TABLE_DELETE = "Elimina la tabella"
TABLE_ADD_ROW = "Aggiungi riga"
TABLE_ADD_COLUMN = "Aggiungi colonna"
# -- visual editor tables (phase 13c) ------------------------------------------
TABLE_ROW_ADD = "+ riga"
TABLE_COLUMN_ADD = "+ colonna"
TABLE_ROW_REMOVE = "− riga"
TABLE_COLUMN_REMOVE = "− colonna"
TABLE_ROW_REMOVE_TIP = "Elimina la riga della cella attiva, oppure l'ultima"
TABLE_COLUMN_REMOVE_TIP = (
    "Elimina la colonna della cella attiva o quella scelta nell'elenco, "
    "oppure l'ultima"
)
TABLE_ERRORS_COUNT = "{n} celle con errore"
TABLE_COLUMN_CAPTION = "colonna:"
TABLE_PLOT_CAPTION = "disegna:"
TABLE_LOCK_CAPTION = "blocca:"
TABLE_PLOT_MODES: tuple[tuple[str, str], ...] = (
    ("none", "niente"),
    ("points", "punti"),
    ("lines", "linee"),
    ("both", "punti e linee"),
)
TABLE_LOCKS: tuple[tuple[str, str], ...] = (
    ("none", "nulla"),
    ("x", "x"),
    ("y", "y"),
    ("both", "x e y"),
)
TABLE_NO_COLUMN = "(nessuna)"
TABLE_IMPORT_FILTER = "File CSV (*.csv *.txt)"

# -- regression view ------------------------------------------------------------
REG_RESIDUALS_BUTTON = "mostra i residui"
REG_RESIDUALS_NAME = "e_1"
REG_R2_FORMAT = "R² = {value}"
REG_RMSE_FORMAT = "RMSE = {value}"
REG_PARAM_FORMAT = "{name} = {value}"
REG_SEP = " · "

# -- values shown for new line kinds ----------------------------------------------
ROW_RESIDUAL_NOTE = "elenco di valori"

STYLE_TITLE = "Stile della riga"
STYLE_COLOR = "Colore"
STYLE_WIDTH = "Spessore"
STYLE_OPACITY = "Opacità"
STYLE_DASH = "Tratto"
STYLE_DASH_SOLID = "continuo"
STYLE_DASH_DASHED = "tratteggiato"
STYLE_DASH_DOTTED = "punteggiato"
STYLE_CLOSE = "Chiudi"

SLIDER_MIN = "min"
SLIDER_MAX = "max"
SLIDER_STEP = "passo"
SLIDER_PLAY = "Riproduci"
SLIDER_PAUSE = "Pausa"
SLIDER_SPEED = "velocità"
MODE_BOUNCE = "avanti e indietro"
MODE_LOOP = "ciclo"
MODE_ONCE = "una volta sola"

# -- export ---------------------------------------------------------------------
EXPORT_PNG_TITLE = "Esporta immagine PNG"
EXPORT_SVG_TITLE = "Esporta immagine SVG"
EXPORT_CSV_TITLE = "Esporta dati CSV"
EXPORT_CSV_PICK = "Cosa vuoi esportare?"
EXPORT_CSV_EMPTY = "Niente da esportare: nessuna curva o tabella con dati."
EXPORT_FAILED_TITLE = "Esportazione non riuscita"
EXPORT_FAILED = "Impossibile creare l’immagine."
EXPORT_SIZE = "Dimensione"
EXPORT_SCALE_FORMAT = "{n}×"
EXPORT_TRANSPARENT = "Sfondo trasparente"
EXPORT_TARGET_TABLE = "Tabella {n}"
EXPORT_TARGET_CURVE = "Riga {n}: {text}"

# -- graph settings dialog --------------------------------------------------------
SETTINGS_TITLE = "Impostazioni del grafico"
SET_SHOW_GRID = "Mostra la griglia"
SET_SHOW_NUMBERS = "Mostra i numeri sugli assi"
SET_SHOW_AXES = "Mostra gli assi"
SET_SHOW_ARROWS = "Frecce agli estremi degli assi"
SET_X_LABEL = "Etichetta asse x"
SET_Y_LABEL = "Etichetta asse y"
SET_LIMITS_GROUP = "Limiti manuali (espressioni, vuoti = automatici)"
SET_X_MIN = "min x"
SET_X_MAX = "max x"
SET_Y_MIN = "min y"
SET_Y_MAX = "max y"
SET_SAME_SCALE = "Stessa scala su x e y"
SET_LOCK_VIEW = "Blocca la vista (niente pan o zoom)"
SET_STEP_GROUP = "Passo della griglia (vuoto = automatico)"
SET_STEP_X = "Passo su x"
SET_STEP_Y = "Passo su y"
SET_LOG_X = "Scala logaritmica su x"
SET_LOG_Y = "Scala logaritmica su y"
SET_POLAR = "Griglia polare"
SET_POLAR_DEG = "Gradi sulla griglia polare"
SET_ANGLE_UNIT = "Unità degli angoli:"
SET_ANGLE_RAD = "radianti"
SET_ANGLE_DEG = "gradi"
SET_TEXT_SCALE = "Dimensione del testo"
SET_WIDTH_SCALE = "Spessore delle linee"
SET_CLOSE = "Chiudi"
SET_OK = "Applica"

# -- GPU translation of the focused row (phase 12a) -----------------------------
MENU_HELP = "&Aiuto"
HELP_ROW_SHADER = "Calcolo della riga…"
SHADER_DIALOG_TITLE = "Calcolo della riga"
SHADER_OK = "Traducibile per la GPU"
SHADER_CPU = "Calcolata su CPU: "
SHADER_REJECTED = "Shader rifiutato dalla scheda"
SHADER_CPU_ROW = "Questo tipo di riga si calcola sempre su CPU"
SHADER_NO_ROW = "Fai clic prima su una riga del pannello."
SHADER_CLOSE = "Chiudi"

# -- per-pixel fill of 2D inequalities (phase 12b) -----------------------------
SHADER_GPU_ROW = "Calcolata su GPU: il riempimento usa lo shader per pixel."
SHADER_REASON_SETTING = "l’impostazione «Accelerazione del calcolo» è su «Solo CPU»."
SHADER_REASON_NO_GPU = "la grafica GPU non è disponibile."
SHADER_REASON_LOG = "c’è un asse logaritmico."
SHADER_REASON_ZOOM = "lo zoom è troppo elevato per la precisione della GPU."
SHADER_REASON_REJECTED = "lo shader è stato rifiutato dalla scheda."
SHADER_REASON_EXPLICIT = "la disequazione è una fascia esplicita, riempita con triangoli su CPU."

# -- compute grids on the GPU (phase 12c) -------------------------------------
SHADER_REASON_FEW_POINTS = (
    "in questa vista la griglia ha meno di 100.000 punti:"
    " il calcolo su GPU non conviene."
)
SHADER_GPU_DIFF = (
    "Scarto massimo tra GPU e CPU: {err} (relativo al valore)."
    " Punti validi solo da una parte: {one}."
)

ERROR_NO_GPU = (
    "Impossibile avviare la grafica: la scheda video o i driver GPU non sono "
    "disponibili.\n\nProva ad aggiornare i driver della scheda video, poi "
    "riavvia il programma."
)

# -- formula / LaTeX conversion (phase 13a) ----------------------------------
HELP_LATEX = "Formula in LaTeX…"
LATEX_TITLE = "Formula in LaTeX"
LATEX_TEXT = "Testo"
LATEX_LATEX = "LaTeX"
LATEX_TO_LATEX = "Testo → LaTeX"
LATEX_TO_TEXT = "LaTeX → Testo"
LATEX_FIDEL = "Conversione fedele"
LATEX_NOT_FIDEL = "Conversione NON fedele"
LATEX_CLOSE = "Chiudi"
