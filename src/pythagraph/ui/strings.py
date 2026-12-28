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

PANEL_TOGGLE_SHOW = "Mostra il pannello"
PANEL_TOGGLE_HIDE = "Nascondi il pannello"

# -- expression panel ---------------------------------------------------------
ROW_DELETE = "Elimina la riga"
ROW_HANDLE = "Trascina per riordinare"
ROW_PILL_SHOW = "Mostra la curva"
ROW_PILL_HIDE = "Nascondi la curva"
ROW_PILL_STYLE = "cambia lo stile (tasto destro o pressione lunga)"
ROW_NOT_DRAWN = "tipo non ancora disegnato"
ROW_ALWAYS_TRUE = "sempre vera"
ROW_UNDEFINED = "non definita"
ROW_CREATE_SLIDER = "crea slider"
ROW_CREATE_SLIDER_ALL = "tutti"
ROW_T_RANGE = "intervallo di t"
ROW_LABEL = "etichetta"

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

ERROR_NO_GPU = (
    "Impossibile avviare la grafica: la scheda video o i driver GPU non sono "
    "disponibili.\n\nProva ad aggiornare i driver della scheda video, poi "
    "riavvia il programma."
)
