"use strict";
/* On-screen keyboard (phase 13c): a simple, original layout of its own.
 *
 * Page 1: digits, operators, x y z t θ π e, fraction, power, root,
 * absolute value, parentheses, comparisons.  Page 2: functions, sum,
 * product, integral, derivative, piecewise ("a tratti").  The keys go
 * into the field that had the focus last, through MathLive's insert()
 * (templates with #? placeholders, the same mechanism as the inline
 * shortcuts) and without ever taking the focus away — the buttons
 * swallow mousedown.  Into a plain <input> they insert text at the
 * caret.  The layout is original: no product's keyboard is copied
 * (see «Originalità» in CLAUDE.md).
 */

/* Built when the startup config arrives: the Italian texts of the keys
 * come from ui/strings.py through it. */
const baseConfigHandler = handlers.config;
handlers.config = function (config) {
  baseConfigHandler(config);
  if (!document.getElementById("keypadbar")) buildKeypad();
};

function buildKeypad() {
  const bar = document.createElement("div");
  bar.id = "keypadbar";
  const panel = document.createElement("div");
  panel.id = "keypad";
  panel.hidden = true;

  const page1 = document.createElement("div");
  page1.className = "kbpage";
  const page2 = document.createElement("div");
  page2.className = "kbpage";
  page2.hidden = true;

  let page2On = false;
  const swap = makeButton("kbswap", () => {
    page2On = !page2On;
    page1.hidden = page2On;
    page2.hidden = !page2On;
    swap.textContent = page2On ? labels.keypad_page1 : labels.keypad_page2;
  });
  swap.textContent = labels.keypad_page2;

  // One button at the bottom of the panel: it opens and closes it.
  const close = makeButton("kbclose", () => {
    panel.hidden = !panel.hidden;
    close.title = panel.hidden ? labels.keypad : labels.keypad_close;
  });
  close.textContent = "⌨";
  close.title = labels.keypad;

  // [displayed label, inserted content]
  const PAGE1 = [
    ["7", "7"], ["8", "8"], ["9", "9"],
    ["4", "4"], ["5", "5"], ["6", "6"],
    ["1", "1"], ["2", "2"], ["3", "3"],
    ["0", "0"], [".", "."],
    ["+", "+"], ["−", "-"], ["×", "\\cdot"], ["÷", "/"],
    ["x", "x"], ["y", "y"], ["z", "z"], ["t", "t"],
    ["θ", "\\theta"], ["π", "\\pi"], ["e", "e"],
    ["a⁄b", "\\frac{#?}{#?}"],
    ["^", "^{#?}"],
    ["√", "\\sqrt{#?}"],
    ["|▢|", "\\left|#?\\right|"],
    ["(", "("], [")", ")"],
    ["<", "<"], [">", ">"], ["=", "="],
    ["≠", "\\ne"], ["≤", "\\le"], ["≥", "\\ge"],
  ];
  const PAGE2 = [
    ["sin", "sin(#?)"], ["cos", "cos(#?)"], ["tan", "tan(#?)"],
    ["exp", "exp(#?)"], ["ln", "ln(#?)"], ["log", "log(#?)"],
    ["√", "\\sqrt{#?}"], ["|▢|", "\\left|#?\\right|"],
    ["∑", "\\sum_{n=#?}^{#?}#?"],
    ["∏", "\\prod_{n=#?}^{#?}#?"],
    ["∫", "\\int_{#?}^{#?}#?\\,\\mathrm{d}x"],
    ["d⁄dx", "\\frac{d}{dx}#?"],
    [labels.keypad_piecewise, "\\begin{cases} #? & #? \\\\ #? & #? \\end{cases}"],
  ];

  for (const [text, latex] of PAGE1) page1.appendChild(key(text, latex));
  for (const [text, latex] of PAGE2) page2.appendChild(key(text, latex));
  page1.appendChild(swap);
  page2.appendChild(swap);

  panel.append(page1, page2);
  document.body.append(panel, bar);
  bar.appendChild(close);

  function key(text, latex) {
    const button = makeButton("kbkey", () => insertIntoLastField(latex));
    button.textContent = text;
    return button;
  }
}

/* The field that had the focus last (panel.js remembers it); inserting
 * never moves the focus away from it. */
function insertIntoLastField(latex) {
  const state = lastField;
  if (!state) return;
  if (state.mf) {
    state.mf.insert(latex, {
      format: "latex",
      insertionMode: "replaceSelection",
      selectionMode: "after",
    });
  } else if (state.input) {
    const input = state.input;
    const start = input.selectionStart === null ? input.value.length : input.selectionStart;
    const end = input.selectionEnd === null ? start : input.selectionEnd;
    input.setRangeText(latex, start, end, "end");
    input.dispatchEvent(new Event("input", { bubbles: true }));
  }
}