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
appliers.tableFocus = focusTable;

function tableBuild(state) {
  const el = state.el;
  el.className = "row tablerow";
  el.replaceChildren();
  const ui = {
    model: null,
    errors: { header: {}, cells: {} },
    selCol: null,
    editCell: null, // the cell that had the focus last
    wantCell: null, // Enter on the spare row: the cell below comes later
    rendered: new Map(), // grid row -> element
    scrollFrame: 0,
  };

  const handle = makeButton("handle", () => {});
  handle.textContent = "⋮⋮";
  handle.title = labels.handle;
  handle.addEventListener("pointerdown", (event) => startDrag(state, event));
  state.handle = handle; // startDrag listens on it

  const toolbar = document.createElement("div");
  toolbar.className = "ttoolbar";

  const del = makeButton("tdel", () => send("remove", state.id));
  del.textContent = "×";
  del.title = labels.table_delete;

  const addRow = makeButton("tbtn", () => send("table_add_row", state.id));
  addRow.textContent = labels.table_add_row;
  const addCol = makeButton("tbtn", () => send("table_add_column", state.id));
  addCol.textContent = labels.table_add_column;
  ui.delRow = makeButton("tbtn", () => removeRow(state));
  ui.delRow.textContent = labels.table_remove_row;
  ui.delRow.title = labels.table_remove_row_tip;
  ui.delCol = makeButton("tbtn", () => removeColumn(state));
  ui.delCol.textContent = labels.table_remove_column;
  ui.delCol.title = labels.table_remove_column_tip;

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

  toolbar.append(handle, del, addRow, ui.delRow, addCol, ui.delCol,
    ui.colSel, ui.plotSel, ui.lockSel);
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
      const input = document.activeElement;
      const inCell = ui.sizer.contains(input);
      // A single value is ordinary typing, at the caret.
      if (inCell && !/[\t\r\n;,]/.test(text)) {
        const from = input.selectionStart;
        if (!input.readOnly) {
          input.setRangeText(text, from, input.selectionEnd, "end");
        }
        return;
      }
      // What was being typed in the cell gives way to the pasted text.
      if (inCell) cleanValue.set(input, input.value);
      const cell = ui.editCell || [0, 0];
      send("table_paste", state.id, cell[0], cell[1], text);
    },
    true
  );
  el.appendChild(ui.scroll);

  ui.errorsEl = document.createElement("div");
  ui.errorsEl.className = "terrors";
  el.appendChild(ui.errorsEl);

  state.tableBox = ui;
  wireCellEvents(state);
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
    if (!ui.sizer.contains(event.relatedTarget)) send("focused", -1);
  });

  ui.sizer.addEventListener("keydown", (event) => {
    const input = event.target;
    if (!input.classList || !input.classList.contains("tcell")) return;
    const row = Number(input.dataset.row);
    const col = Number(input.dataset.col);
    if (event.key === "Enter") {
      event.preventDefault();
      const sent = commitCell(state, input);
      // On the spare row the next one exists only when Python answers.
      if (!focusCell(state, row + 1, col) && sent) ui.wantCell = [row + 1, col];
    } else if (event.key === "ArrowUp" || event.key === "ArrowDown") {
      event.preventDefault();
      const up = event.key === "ArrowUp";
      // Nowhere to go inside the table: the neighbouring row.
      if (!focusCell(state, row + (up ? -1 : 1), col)) {
        send("move", state.id, up ? "up" : "down");
      }
    } else if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
      // The caret moves inside the text, unless it sits at the edge.
      const atEdge =
        event.key === "ArrowLeft"
          ? input.selectionStart === 0
          : input.selectionEnd === input.value.length;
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

/* Sends the cell when it was edited; true when something left.  The page
 * keeps its own copy up to date: Python answers only when the shape of the
 * table changes. */
function commitCell(state, input) {
  const row = Number(input.dataset.row);
  const col = Number(input.dataset.col);
  const text = input.value;
  if (!cleanValue.has(input) || text === cleanValue.get(input)) return false;
  cleanValue.set(input, text);
  const model = state.tableBox.model;
  if (col < model.columns.length) {
    if (row === 0) model.columns[col].header = text;
    else if (row <= model.rows.length) {
      const cells = model.rows[row - 1];
      while (cells.length <= col) cells.push("");
      cells[col] = text;
    }
  }
  send("table_cell", state.id, row, col, text);
  return true;
}

/* The cell with the cursor, or null. */
function activeCell(state) {
  const input = document.activeElement;
  return input && state.tableBox.sizer.contains(input) ? input : null;
}

/* Both remove commands send what is being typed first: undo brings it
 * back together with the row or the column. */
function removeRow(state) {
  const input = activeCell(state);
  if (input) commitCell(state, input);
  send("table_remove_row", state.id, input ? Number(input.dataset.row) : -1);
}

function removeColumn(state) {
  const input = activeCell(state);
  let col = -1;
  if (input) {
    commitCell(state, input);
    col = Number(input.dataset.col);
  } else {
    const column = selectedColumn(state);
    if (column !== null) col = state.tableBox.model.columns.indexOf(column);
  }
  send("table_remove_column", state.id, col);
}

/* The controller asks for the focus on the whole table (new table, arrows
 * from a neighbouring row). */
function focusTable(state) {
  const ui = state.tableBox;
  if (ui.sizer.contains(document.activeElement)) return;
  const cell = ui.editCell || [0, 0];
  if (!focusCell(state, cell[0], cell[1])) focusCell(state, 0, 0);
}

function focusCell(state, row, col) {
  const ui = state.tableBox;
  const model = ui.model;
  if (!model) return false;
  const totalRows = model.rows.length + 2;
  const totalCols = model.columns.length + 1;
  if (row < 0 || col < 0 || row >= totalRows || col >= totalCols) return false;
  const top = row * TABLE_ROW_H;
  const st = ui.scroll.scrollTop;
  const height = ui.scroll.clientHeight;
  if (top < st) ui.scroll.scrollTop = top;
  else if (top + TABLE_ROW_H > st + height) ui.scroll.scrollTop = top + TABLE_ROW_H - height;
  renderTable(state);
  const input = ui.sizer.querySelector(
    `input.tcell[data-row="${row}"][data-col="${col}"]`
  );
  if (!input) return false;
  input.focus();
  input.select(); // typing replaces the cell, as in a spreadsheet
  return true;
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

  for (const [row, el] of Array.from(ui.rendered)) {
    if (row >= first && row <= last) continue;
    // The cell being edited stays, even when it scrolls out of sight.
    if (row < totalRows && el.contains(document.activeElement)) continue;
    el.remove();
    ui.rendered.delete(row);
  }
  for (let row = first; row <= last; row++) {
    if (ui.rendered.has(row)) continue;
    const rowEl = document.createElement("div");
    rowEl.className = row === 0 ? "trow trow-header" : "trow";
    rowEl.style.top = `${row * TABLE_ROW_H}px`;
    rowEl.dataset.row = String(row);
    fillRow(state, rowEl, row);
    // In order, because Tab follows the order of the elements.
    let next = ui.sizer.firstElementChild;
    while (next && Number(next.dataset.row) < row) next = next.nextElementSibling;
    ui.sizer.insertBefore(rowEl, next);
    ui.rendered.set(row, rowEl);
  }
}

/* Brings a rendered row in line with the model: number of cells (the
 * columns may have changed), values, read-only columns, errors. */
function fillRow(state, rowEl, row) {
  const columns = state.tableBox.model.columns;
  const totalCols = columns.length + 1;
  while (rowEl.children.length > totalCols) rowEl.lastElementChild.remove();
  while (rowEl.children.length < totalCols) {
    const input = document.createElement("input");
    input.className = "tcell";
    input.type = "text";
    input.spellcheck = false;
    input.dataset.row = String(row);
    input.dataset.col = String(rowEl.children.length);
    rowEl.appendChild(input);
  }
  for (let col = 0; col < totalCols; col++) {
    const input = rowEl.children[col];
    setInputValue(input, cellText(state, row, col));
    // Computed column: the workspace decides.
    const computed = row > 0 && col < columns.length && columns[col].computed;
    input.readOnly = computed;
    input.classList.toggle("tcomputed", computed);
    decorateError(state, input, row, col);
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
  ui.model = { columns: payload.columns, rows: payload.rows };
  ui.errors = payload.errors || { header: {}, cells: {} };
  ui.delRow.disabled = ui.model.rows.length === 0;
  ui.delCol.disabled = ui.model.columns.length <= 1;
  const active = activeCell(state);
  const cell = active
    ? [Number(active.dataset.row), Number(active.dataset.col)]
    : null;
  rebuildColumnSelect(state);
  renderTable(state);
  for (const [row, rowEl] of ui.rendered) fillRow(state, rowEl, row);
  updateErrorLabel(state);
  const want = ui.wantCell;
  ui.wantCell = null;
  if (want && activeCell(state)) {
    focusCell(state, want[0], want[1]);
  } else if (cell && !activeCell(state)) {
    // The cell with the cursor was deleted: the nearest one left.
    focusCell(
      state,
      Math.min(cell[0], ui.model.rows.length + 1),
      Math.min(cell[1], ui.model.columns.length)
    );
  } else if (
    ui.editCell &&
    (ui.editCell[0] > ui.model.rows.length + 1 ||
      ui.editCell[1] > ui.model.columns.length)
  ) {
    ui.editCell = null; // a paste must not land outside the grid
  }
}

function applyTableErrors(state, errors) {
  const ui = state.tableBox;
  if (!ui) return;
  ui.errors = errors || { header: {}, cells: {} };
  for (const [, rowEl] of ui.rendered) {
    for (const input of rowEl.children) {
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