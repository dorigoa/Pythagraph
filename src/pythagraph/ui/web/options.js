"use strict";
/* Row options block (phase 13c): t interval, u/v intervals, mesh and
 * colormap, label, point shape/join/fill — the same fields and the same
 * show conditions as ExpressionRow.set_options.  Plain text inputs (never
 * MathLive); they send their value when they lose the focus or with Enter
 * ("change" is exactly that).  Plus the regression summary with its
 * residuals button and the "create slider" buttons of the info row. */

boxHooks.push(initOptionsBox);
boxHooks.push(initRegBox);
appliers.options = applyOptions;
appliers.regression = applyRegression;
appliers.missing = applyMissing;

function initOptionsBox(state) {
  const box = document.createElement("div");
  box.className = "optionsbox";
  box.hidden = true;
  const ui = { box };

  // t interval (parametric and polar rows)
  ui.t = group(box, labels.t_range);
  ui.tMin = textField("0");
  ui.tMax = textField("1");
  ui.t.group.append(ui.tMin, dash(), ui.tMax);
  ui.tMin.addEventListener("change", () => sendRange(state));
  ui.tMax.addEventListener("change", () => sendRange(state));

  // u and v intervals (3D surfaces)
  ui.uv = document.createElement("span");
  ui.uv.className = "optgroup";
  ui.uv.hidden = true;
  const uCap = caption(labels.u_range);
  ui.uMin = textField("0");
  ui.uMax = textField("1");
  const vCap = caption(labels.v_range);
  ui.vMin = textField("0");
  ui.vMax = textField("1");
  const mesh = check(labels.mesh, () => sendSurface(state));
  const colormap = check(labels.colormap, () => sendSurface(state));
  ui.mesh = mesh.input;
  ui.colormap = colormap.input;
  ui.uv.append(
    uCap, ui.uMin, dash(), ui.uMax,
    vCap, ui.vMin, dash(), ui.vMax,
    mesh.lab, colormap.lab
  );
  box.appendChild(ui.uv);
  for (const input of [ui.uMin, ui.uMax, ui.vMin, ui.vMax]) {
    input.addEventListener("change", () => sendUv(state));
  }

  // label (points)
  ui.labelGroup = group(box, labels.label);
  ui.labelIn = textField("${a}");
  ui.labelGroup.group.appendChild(ui.labelIn);
  ui.labelIn.addEventListener("change", () => {
    send("label", state.id, ui.labelIn.value);
  });

  // point options (points)
  ui.pointGroup = group(box, "");
  const join = check(labels.point_join, () => sendPoint(state));
  const fill = check(labels.point_fill, () => sendPoint(state));
  ui.join = join.input;
  ui.fill = fill.input;
  ui.shape = document.createElement("select");
  ui.shape.className = "pshape";
  ui.shape.tabIndex = -1;
  for (const [key, text] of labels.shapes) {
    const option = document.createElement("option");
    option.value = key;
    option.textContent = text;
    ui.shape.appendChild(option);
  }
  ui.shape.addEventListener("change", () => sendPoint(state));
  ui.pointGroup.group.append(join.lab, fill.lab, ui.shape);

  state.el.appendChild(box);
  state.optionsBox = ui;
}

function initRegBox(state) {
  const box = document.createElement("div");
  box.className = "regbox";
  box.hidden = true;
  const text = document.createElement("span");
  text.className = "regtxt";
  const button = makeButton("regbtn", () => send("residuals", state.id));
  button.textContent = labels.residuals;
  box.append(text, button);
  state.el.appendChild(box);
  state.regBox = { box, text, button };
}

function group(box, captionText) {
  const wrap = document.createElement("span");
  wrap.className = "optgroup";
  wrap.hidden = true;
  if (captionText) wrap.appendChild(caption(captionText));
  box.appendChild(wrap);
  return { group: wrap };
}

function caption(text) {
  const span = document.createElement("span");
  span.className = "optcap";
  span.textContent = text;
  return span;
}

function dash() {
  const span = document.createElement("span");
  span.className = "optdash";
  span.textContent = "…";
  return span;
}

function textField(placeholder) {
  const input = document.createElement("input");
  input.className = "optinput";
  input.type = "text";
  input.placeholder = placeholder;
  input.spellcheck = false;
  return input;
}

function check(text, onToggle) {
  const lab = document.createElement("label");
  lab.className = "optcheck";
  const input = document.createElement("input");
  input.type = "checkbox";
  input.tabIndex = -1;
  input.addEventListener("change", onToggle);
  lab.append(input, document.createTextNode(text));
  return { lab, input };
}

function sendRange(state) {
  send("t_range", state.id, state.optionsBox.tMin.value,
    state.optionsBox.tMax.value);
}

function sendUv(state) {
  const ui = state.optionsBox;
  send("uv_range", state.id, ui.uMin.value, ui.uMax.value,
    ui.vMin.value, ui.vMax.value);
}

function sendSurface(state) {
  const ui = state.optionsBox;
  send("surface_options", state.id, ui.mesh.checked, ui.colormap.checked);
}

function sendPoint(state) {
  const ui = state.optionsBox;
  send("point_options", state.id, ui.shape.value, ui.join.checked,
    ui.fill.checked);
}

/* One group per key; a key present with null hides its group.  A field
 * being typed in is never rewritten (setInputValue in panel.js). */
function applyOptions(state, patch) {
  const ui = state.optionsBox;
  if (!ui) return;
  if ("t" in patch) {
    ui.t.group.hidden = patch.t === null || patch.t === undefined;
    if (patch.t) {
      ui.tMin.placeholder = patch.t_hint ? patch.t_hint[0] : "0";
      ui.tMax.placeholder = patch.t_hint ? patch.t_hint[1] : "1";
      setInputValue(ui.tMin, patch.t[0]);
      setInputValue(ui.tMax, patch.t[1]);
    }
  }
  if ("surface" in patch) {
    ui.uv.hidden = patch.surface === null || patch.surface === undefined;
    if (patch.surface) {
      setInputValue(ui.uMin, patch.surface.umin);
      setInputValue(ui.uMax, patch.surface.umax);
      setInputValue(ui.vMin, patch.surface.vmin);
      setInputValue(ui.vMax, patch.surface.vmax);
      ui.mesh.checked = patch.surface.mesh;
      ui.colormap.checked = patch.surface.colormap;
    }
  }
  if ("label" in patch) {
    ui.labelGroup.group.hidden = patch.label === null || patch.label === undefined;
    if (patch.label !== null && patch.label !== undefined) {
      setInputValue(ui.labelIn, patch.label);
    }
  }
  if ("point" in patch) {
    ui.pointGroup.group.hidden = patch.point === null || patch.point === undefined;
    if (patch.point) {
      ui.shape.value = patch.point.shape;
      ui.join.checked = patch.point.join;
      ui.fill.checked = patch.point.fill;
    }
  }
  const anyVisible =
    !ui.t.group.hidden || !ui.uv.hidden ||
    !ui.labelGroup.group.hidden || !ui.pointGroup.group.hidden;
  ui.box.hidden = !anyVisible;
}

function applyRegression(state, patch) {
  const ui = state.regBox;
  if (!ui) return;
  if (patch === null || patch === undefined) {
    ui.box.hidden = true;
    return;
  }
  ui.text.textContent = patch.text;
  ui.text.classList.toggle("error", Boolean(patch.error));
  ui.button.hidden = !patch.button;
  ui.box.hidden = false;
}

/* "create slider" buttons for the names the row is missing. */
function applyMissing(state, names) {
  const bar = state.missingEl;
  bar.replaceChildren();
  if (!names || names.length === 0) return;
  const captionText = document.createElement("span");
  captionText.textContent = `${labels.create_slider}:`;
  bar.appendChild(captionText);
  for (const name of names) {
    const button = makeButton("", () => send("create_slider", state.id, name));
    button.textContent = name;
    bar.appendChild(button);
  }
  if (names.length > 1) {
    const all = makeButton("", () => send("create_slider_all", state.id));
    all.textContent = labels.create_slider_all;
    bar.appendChild(all);
  }
}