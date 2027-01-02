"use strict";
/* Slider block of a row (phase 13c): handle, limits, step, playback.
 *
 * The arithmetic mirrors core/slider_math.py: the track has
 * `divisions` steps between min and max, and the step rounding lives in
 * the track itself.  A drag sends slider(id, value, phase) with phase
 * "inizio"/"mossa"/"fine" — one undo step — and at most one message per
 * animation frame.  "inizio" leaves at the first movement: a click that
 * moves nothing changes nothing.  The arrow keys do the same, one step
 * each.  Python never moves the handle while the user holds
 * it: the "value" of a patch is ignored during the drag.
 */

boxHooks.push(initSliderBox);
appliers.slider = applySlider;

function initSliderBox(state) {
  const box = document.createElement("div");
  box.className = "sliderbox";
  box.hidden = true; // until Python says the row is a slider
  const ui = { box, data: null, dragging: false, raf: 0, pending: null };

  const line = document.createElement("div");
  line.className = "sline";

  ui.minIn = limitInput(labels.slider_min);
  ui.maxIn = limitInput(labels.slider_max);
  ui.stepIn = limitInput(labels.slider_step);
  for (const [input, field] of [
    [ui.minIn, "min"],
    [ui.maxIn, "max"],
    [ui.stepIn, "step"],
  ]) {
    input.addEventListener("change", () => {
      send("slider_limits", state.id, field, input.value);
    });
    line.appendChild(input);
  }

  ui.playBtn = makeButton("splay", () => {
    if (!ui.data) return;
    const playing = !ui.data.playing;
    ui.data.playing = playing; // Python sends no echo of it
    ui.playBtn.textContent = playing ? "⏸" : "▶";
    ui.playBtn.title = playing ? labels.slider_pause : labels.slider_play;
    send("slider_play", state.id, playing);
  });
  ui.playBtn.textContent = "▶";
  line.appendChild(ui.playBtn);

  ui.modeSel = document.createElement("select");
  ui.modeSel.className = "smode";
  ui.modeSel.tabIndex = -1;
  for (const key of ["bounce", "loop", "once"]) {
    const option = document.createElement("option");
    option.value = key;
    option.textContent = labels.modes[key];
    ui.modeSel.appendChild(option);
  }
  ui.modeSel.addEventListener("change", () => {
    if (ui.data) ui.data.mode = ui.modeSel.value;
    send("slider_mode", state.id, ui.modeSel.value);
  });
  line.appendChild(ui.modeSel);

  ui.speedIn = document.createElement("input");
  ui.speedIn.className = "sspeed";
  ui.speedIn.type = "number";
  ui.speedIn.min = "0.1";
  ui.speedIn.max = "20";
  ui.speedIn.step = "0.1";
  ui.speedIn.title = labels.slider_speed;
  ui.speedIn.addEventListener("change", () => {
    let value = Number.parseFloat(ui.speedIn.value);
    if (!Number.isFinite(value)) value = 1;
    value = Math.min(Math.max(value, 0.1), 20);
    ui.speedIn.value = String(value);
    if (ui.data) ui.data.speed = value;
    send("slider_speed", state.id, value);
  });
  line.appendChild(ui.speedIn);

  ui.track = document.createElement("input");
  ui.track.className = "strack";
  ui.track.type = "range";
  ui.track.min = "0";
  ui.track.max = "1000";
  ui.track.value = "0";
  const flush = () => {
    ui.raf = 0;
    if (ui.pending === null) return;
    const pos = ui.pending;
    ui.pending = null;
    send("slider", state.id, posToValue(ui, pos), "mossa");
  };
  const finish = () => {
    if (!ui.dragging) return;
    if (ui.raf) window.cancelAnimationFrame(ui.raf);
    flush(); // the last position, when its frame has not come yet
    ui.dragging = false;
    window.removeEventListener("pointerup", finish);
    window.removeEventListener("pointercancel", finish);
    send("slider", state.id, posToValue(ui, Number(ui.track.value)), "fine");
  };
  ui.track.addEventListener("input", () => {
    const pos = Number(ui.track.value);
    if (!ui.dragging) {
      ui.dragging = true;
      window.addEventListener("pointerup", finish);
      window.addEventListener("pointercancel", finish);
      send("slider", state.id, posToValue(ui, pos), "inizio");
    }
    ui.pending = pos;
    if (!ui.raf) ui.raf = window.requestAnimationFrame(flush);
  });
  ui.track.addEventListener("change", finish); // released, or a key

  box.append(line, ui.track);
  state.el.appendChild(box);
  state.sliderBox = ui;
}

function limitInput(placeholder) {
  const input = document.createElement("input");
  input.className = "slimit";
  input.type = "text";
  input.placeholder = placeholder;
  input.spellcheck = false;
  return input;
}

function posToValue(ui, pos) {
  const data = ui.data;
  if (!data) return 0;
  const track = Math.max(Number(ui.track.max), 1);
  const run = Math.max(data.max - data.min, 1e-12);
  return data.min + (pos / track) * run;
}

function valueToPos(ui, value) {
  const data = ui.data;
  const track = Math.max(Number(ui.track.max), 1);
  const run = Math.max(data.max - data.min, 1e-12);
  const frac = Math.min(Math.max((value - data.min) / run, 0), 1);
  return Math.round(frac * track);
}

/* Short text of a slider number, like slider_math.fmt in Python. */
function fmtNumber(value, decimals) {
  if (!Number.isFinite(value)) return String(value);
  if (Math.abs(value) >= 1e6 || (value !== 0 && Math.abs(value) < 1e-6)) {
    return String(Number(value.toPrecision(4)));
  }
  const text = value.toFixed(decimals);
  return (text.includes(".") ? text.replace(/\.?0+$/, "") : text) || "0";
}

function applySlider(state, patch) {
  const ui = state.sliderBox;
  if (!ui) return;
  if (patch === null || patch === undefined) {
    ui.data = null;
    ui.box.hidden = true;
    return;
  }
  if (!ui.data && !("min" in patch)) return; // a late update of a gone slider
  ui.data = Object.assign(ui.data || {}, patch);
  const data = ui.data;
  ui.box.hidden = false;
  if ("value" in patch && !("min" in patch)) {
    moveHandle(ui, patch.value); // playback: only the handle
    return;
  }

  setInputValue(ui.minIn, fmtNumber(data.min, data.decimals));
  setInputValue(ui.maxIn, fmtNumber(data.max, data.decimals));
  setInputValue(
    ui.stepIn,
    data.step === null || data.step === undefined
      ? ""
      : fmtNumber(data.step, data.decimals)
  );
  ui.playBtn.textContent = data.playing ? "⏸" : "▶";
  ui.playBtn.title = data.playing ? labels.slider_pause : labels.slider_play;
  if (ui.modeSel.value !== data.mode) ui.modeSel.value = data.mode;
  setInputValue(ui.speedIn, String(data.speed));
  ui.track.max = String(Math.max(data.divisions, 1));
  if ("value" in patch) moveHandle(ui, patch.value);
}

function moveHandle(ui, value) {
  if (!ui.dragging) ui.track.value = String(valueToPos(ui, value));
}
