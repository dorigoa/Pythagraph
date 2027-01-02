"use strict";
/* Table row of the visual panel (phase 13c).
 *
 * The same grid as ui/table_row.py: row 0 is the header, one spare row
 * and one spare column at the edges create new cells, computed columns
 * are read-only, errors paint the cell red with the message, Ctrl+V
 * pastes from a spreadsheet, Tab/Enter/arrows move through the cells.
 * Python (core/table_ops.py) owns the data: every edit is sent on
 * commit and the canonical table comes back as a payload.
 *
 * Only the visible rows exist in the DOM: a table can have thousands
 * of them, so the grid renders a window around the scroll position.
 */

const TABLE_ROW_H = 24;
const TABLE_COL_W = 96;

appliers.tableBuild = tableBuild;
appliers.table = applyTable;
appliers.tableErrors = applyTableErrors;

function tableBuild(state) {
  const el = state.el;
  el.className = "row tablerow";
  el.replaceChildren();
  const ui = {
    model: null,
    errors: { header: {}, cells: {} },
    maxRows: 0,
    selCol: null,
    editCell: null,
    rendered: new Map(), // grid row -> element
    scrollFrame: 0,
  };

  const handle = makeButton("handle", () => {});
  handle.textContent = "⋮⋮";
  handle.title = labels.handle;
  handle.addEventListener("pointerdown", (event) => startDrag(state, event));
  el.appendChild(handle);

  const toolbar = document.createElement("div");
  toolbar.className = "ttoolbar";

  const del = makeButton("tdel", () => send("remove", state.id));
  del.textContent = "×";
  del.title = labels.table_delete;

  const addRow = makeButton("tbtn", () => send("table_add_row", state.id));
  addRow.textContent = labels.table_add_row;
  const addCol = makeButton("tbtn", () => send("table_add_column", state.id));
  addCol.textContent = labels.table_add_column;

  ui.colSel = document.createElement("select");
  ui.colSel.className = "tsel";
  ui.colSel.tabIndex = -1;
  ui.colSel.title = labels.table_column;
  ui.colSel.addEventListener("change", () => syncColumnOptions(state));

  ui.plotSel = document.createElement("select");
  ui.plotSel.className = "tsel";
  ui.plotSel.tabIndex = -1;
  for (const [key, text] of labels.plot_modes) addOption(ui.plotSel, key, text);
  ui.plotSel.addEventListener("change", () => sendColumnOptions(state));

  ui.lockSel = document.createElement("select");
  ui.lockSel.className = "tsel";
  ui.lockSel.tabIndex = -1;
  for (const [key, text] of labels.locks) addOption(ui.lockSel, key, text);
  ui.lockSel.addEventListener("change", () => sendColumnOptions(state));

  toolbar.append(del, addRow, addCol, ui.colSel, ui.plotSel, ui.lockSel);
  el.appendChild(toolbar);

  ui.scroll = document.createElement("div");
  ui.scroll.className = "tscroll";
  ui.sizer = document.createElement("div");
  ui.sizer.className = "tsizer";
  ui.scroll.appendChild(ui.sizer);
  ui.scroll.addEventListener("scroll", () => scheduleRender(state));
  // Pasting from a spreadsheet: Python parses the text (core.table_ops).
  ui.scroll.addEventListener(
    "paste",
    (event) => {
      const text = event.clipboardData
        ? event.clipboardData.getData("text/plain")
        : "";
      if (!text) return;
      event.preventDefault();
      event.stopPropagation();
      const cell = ui.editCell || [0, 0];
      send("table_paste", state.id, cell[0], cell[1], text);
    },
    true
  );
  el.appendChild(ui.scroll);

  ui.errorsEl = document.createElement("div");
  ui.errorsEl.className = "terrors";
  el.appendChild(ui.errorsEl);

  wireCellEvents(state);
  state.tableBox = ui;
}

function addOption(select, value, text) {
  const option = document.createElement("option");
  option.value = value;
  option.textContent = text;
  select.appendChild(option);
}

function wireCellEvents(state) {
  const ui = state.tableBox;

  ui.sizer.addEventListener("focusin", (event) => {
    const input = event.target;
    if (!input.classList || !input.classList.contains("tcell")) return;
    ui.editCell = [Number(input.dataset.row), Number(input.dataset.col)];
    send("focused", state.id);
  });

  ui.sizer.addEventListener("focusout", (event) => {
    const input = event.target;
    if (!input.classList || !input.classList.contains("tcell")) return;
    commitCell(state, input);
  });

  ui.sizer.addEventListener("keydown", (event) => {
    const input = event.target;
    if (!input.classList || !input.classList.contains("tcell")) return;
    const row = Number(input.dataset.row);
    const col = Number(input.dataset.col);
    if (event.key === "Enter") {
      event.preventDefault();
      commitCell(state, input);
      focusCell(state, row + 1, col);
    } else if (event.key === "ArrowUp" || event.key === "ArrowDown") {
      event.preventDefault();
      focusCell(state, row + (event.key === "ArrowUp" ? -1 : 1), col);
    } else if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
      // The caret moves inside the text, unless it sits at the edge.
      const atEdge =
        event.key === "ArrowLeft"
          ? input.selectionStart === 0
          : input.selectionStart === input.value.length;
      if (!atEdge) return;
      event.preventDefault();
      focusCell(state, row, col + (event.key === "ArrowLeft" ? -1 : 1));
    }
  });
}

function cellText(state, row, col) {
  const model = state.tableBox.model;
  if (!model) return "";
  if (row === 0) {
    const column = model.columns[col];
    return column ? column.header : "";
  }
  const dataRow = model.rows[row - 1];
  return dataRow && col < dataRow.length ? dataRow[col] : "";
}

function commitCell(state, input) {
  const row = Number(input.dataset.row);
  const col = Number(input.dataset.col);
  if (input.value === cellText(state, row, col)) return;
  send("table_cell", state.id, row, col, input.value);
}

function focusCell(state, row, col) {
  const ui = state.tableBox;
  const model = ui.model;
  if (!model) return;
  const totalRows = model.rows.length + 2;
  const totalCols = model.columns.length + 1;
  if (row < 0 || col < 0 || row >= totalRows || col >= totalCols) return;
  const top = row * TABLE_ROW_H;
  const st = ui.scroll.scrollTop;
  const height = ui.scroll.clientHeight;
  if (top < st) ui.scroll.scrollTop = top;
  else if (top + TABLE_ROW_H > st + height) ui.scroll.scrollTop = top + TABLE_ROW_H - height;
  renderTable(state);
  const input = ui.sizer.querySelector(
    `input.tcell[data-row="${row}"][data-col="${col}"]`
  );
  if (input) input.focus();
}

function scheduleRender(state) {
  const ui = state.tableBox;
  if (ui.scrollFrame) return;
  ui.scrollFrame = window.requestAnimationFrame(() => {
    ui.scrollFrame = 0;
    renderTable(state);
  });
}

/* Renders only the rows around the scroll position: thousands of rows
 * must never become thousands of elements. */
function renderTable(state) {
  const ui = state.tableBox;
  const model = ui.model;
  if (!model) return;
  const totalRows = model.rows.length + 2; // header, data, one spare
  const totalCols = model.columns.length + 1; // one spare column
  ui.sizer.style.height = `${totalRows * TABLE_ROW_H}px`;
  ui.sizer.style.minWidth = `${totalCols * TABLE_COL_W}px`;

  const st = ui.scroll.scrollTop;
  const viewH = ui.scroll.clientHeight || 200;
  const first = Math.max(0, Math.floor(st / TABLE_ROW_H) - 2);
  const last = Math.min(totalRows - 1, Math.ceil((st + viewH) / TABLE_ROW_H) + 2);

  for (const [key, el] of Array.from(ui.rendered)) {
    const row = Number(key);
    if (row < first || row > last) {
      el.remove();
      ui.rendered.delete(key);
    }
  }
  for (let row = first; row <= last; row++) {
    if (ui.rendered.has(String(row))) continue;
    const rowEl = document.createElement("div");
    rowEl.className = row === 0 ? "trow trow-header" : "trow";
    rowEl.style.top = `${row * TABLE_ROW_H}px`;
    for (let col = 0; col < totalCols; col++) {
      const input = document.createElement("input");
      input.className = "tcell";
      input.type = "text";
      input.spellcheck = false;
      input.dataset.row = String(row);
      input.dataset.col = String(col);
      input.value = cellText(state, row, col);
      if (row > 0 && col < model.columns.length && model.columns[col].computed) {
        input.readOnly = true; // computed column: the workspace decides
        input.classList.add("tcomputed");
      }
      decorateError(state, input, row, col);
      rowEl.appendChild(input);
    }
    ui.sizer.appendChild(rowEl);
    ui.rendered.set(String(row), rowEl);
  }
}

function errorAt(state, row, col) {
  const ui = state.tableBox;
  const model = ui.model;
  if (!model || col >= model.columns.length) return null;
  const columnId = String(model.columns[col].id);
  if (row === 0) return ui.errors.header[columnId] || null;
  return ui.errors.cells[`${columnId}:${row - 1}`] || null;
}

function decorateError(state, input, row, col) {
  const message = errorAt(state, row, col);
  input.classList.toggle("tcell-err", message !== null);
  input.title = message || "";
}

/* The whole table from Python: the canonical copy replaces the local one
 * (edits, pastes, undo, points dragged on the canvas). */
function applyTable(state, payload) {
  const ui = state.tableBox;
  if (!ui) return;
  const hadFocus = ui.scroll.contains(document.activeElement);
  ui.model = { columns: payload.columns, rows: payload.rows };
  ui.errors = payload.errors || { header: {}, cells: {} };
  ui.maxRows = payload.max_rows || 0;
  rebuildColumnSelect(state);
  // Values come back from Python; the cell under the cursor keeps what
  // the user is typing (it has not been committed yet).
  for (const [, rowEl] of ui.rendered) {
    for (const input of rowEl.querySelectorAll("input.tcell")) {
      if (input === document.activeElement) continue;
      const row = Number(input.dataset.row);
      const col = Number(input.dataset.col);
      const text = cellText(state, row, col);
      if (input.value !== text) input.value = text;
    }
  }
  renderTable(state);
  updateErrorLabel(state);
  if (hadFocus && ui.editCell) {
    focusCell(state, ui.editCell[0], ui.editCell[1]);
  }
}

function applyTableErrors(state, errors) {
  const ui = state.tableBox;
  if (!ui) return;
  ui.errors = errors || { header: {}, cells: {} };
  for (const [, rowEl] of ui.rendered) {
    for (const input of rowEl.querySelectorAll("input.tcell")) {
      decorateError(state, input, Number(input.dataset.row),
        Number(input.dataset.col));
    }
  }
  updateErrorLabel(state);
}

function updateErrorLabel(state) {
  const ui = state.tableBox;
  const headerErrors = Object.values(ui.errors.header || {});
  const cellErrors = Object.keys(ui.errors.cells || {});
  let text = "";
  if (headerErrors.length > 0) text = headerErrors[0];
  else if (cellErrors.length > 0) {
    text = labels.cells_error.replace("{n}", String(cellErrors.length));
  }
  ui.errorsEl.textContent = text;
}

function rebuildColumnSelect(state) {
  const ui = state.tableBox;
  const model = ui.model;
  const current = ui.selCol;
  ui.colSel.replaceChildren();
  addOption(ui.colSel, "", labels.table_no_column);
  for (const column of model.columns) {
    addOption(
      ui.colSel,
      String(column.id),
      column.header.trim() || `#${column.id}`
    );
  }
  let selected = "";
  if (current !== null && model.columns.some((c) => String(c.id) === current)) {
    selected = current;
  }
  ui.colSel.value = selected;
  syncColumnOptions(state);
}

function selectedColumn(state) {
  const ui = state.tableBox;
  const value = ui.colSel.value;
  if (value === "") return null;
  return ui.model.columns.find((c) => String(c.id) === value) || null;
}

function syncColumnOptions(state) {
  const ui = state.tableBox;
  ui.selCol = ui.colSel.value === "" ? null : ui.colSel.value;
  const column = selectedColumn(state);
  for (const [select, value] of [
    [ui.plotSel, column ? column.plot : "points"],
    [ui.lockSel, column ? column.lock : "none"],
  ]) {
    select.value = value;
    select.disabled = column === null;
  }
}

function sendColumnOptions(state) {
  const ui = state.tableBox;
  const column = selectedColumn(state);
  if (column === null) return;
  send(
    "table_column_options",
    state.id,
    column.id,
    ui.plotSel.value,
    ui.lockSel.value
  );
}