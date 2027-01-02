"use strict";
/* On-screen keyboard (phase 13c): a simple, original layout of its own.
 *
 * Page 1: digits, operators, x y z t θ π e, fraction, power, root,
 * absolute value, parentheses, comparisons.  Page 2: functions, sum,
 * product, integral, derivative, piecewise ("a tratti").  The keys go
 * into the field that had the focus last, through MathLive's insert()
 * (templates with #? placeholders, the same mechanism as the inline
 * shortcuts: the first empty slot is selected) and without ever taking
 * the focus away — the buttons swallow mousedown.  Into a plain <input>
 * they insert, at the caret, the same thing in the text syntax.  The
 * layout is original: no product's keyboard is copied (see «Originalità»
 * in CLAUDE.md).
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
    keepRowsVisible();
  });
  swap.textContent = labels.keypad_page2;

  // One button at the bottom of the panel: it opens and closes it.
  const close = makeButton("kbclose", () => {
    panel.hidden = !panel.hidden;
    close.title = panel.hidden ? labels.keypad : labels.keypad_close;
    keepRowsVisible();
  });

  // The last rows must stay reachable above the open keyboard.
  function keepRowsVisible() {
    container.style.paddingBottom = panel.hidden
      ? ""
      : `${panel.offsetHeight + 50}px`;
  }
  close.textContent = "⌨";
  close.title = labels.keypad;

  // [displayed label, LaTeX, text syntax when it is not the LaTeX]
  const PAGE1 = [
    ["7", "7"], ["8", "8"], ["9", "9"],
    ["4", "4"], ["5", "5"], ["6", "6"],
    ["1", "1"], ["2", "2"], ["3", "3"],
    ["0", "0"], [".", "."],
    ["+", "+"], ["−", "-"], ["×", "\\cdot", "*"], ["÷", "/"],
    ["x", "x"], ["y", "y"], ["z", "z"], ["t", "t"],
    ["θ", "\\theta", "theta"], ["π", "\\pi", "pi"], ["e", "e"],
    ["a⁄b", "\\frac{#?}{#?}", "/"],
    ["^", "#@^{#?}", "^"],
    ["√", "\\sqrt{#?}", "sqrt("],
    ["|▢|", "\\left|#?\\right|", "abs("],
    ["(", "("], [")", ")"],
    ["<", "<"], [">", ">"], ["=", "="],
    ["≤", "\\le", "<="], ["≥", "\\ge", ">="],
  ];
  // The functions are the commands of the inline shortcuts.
  const PAGE2 = ["sin", "cos", "tan", "exp", "ln", "log"].map((name) => [
    name, `${shortcuts[name]}\\left(#?\\right)`, `${name}(`,
  ]);
  PAGE2.push(
    ["√", "\\sqrt{#?}", "sqrt("],
    ["|▢|", "\\left|#?\\right|", "abs("],
    ["∑", shortcuts.sum, "sum(n = "],
    ["∏", shortcuts.prod, "prod(n = "],
    ["∫", shortcuts.int, "int(x = "],
    ["d⁄dx", "\\frac{d}{dx}#?", "d/dx "],
    [
      labels.keypad_piecewise,
      "\\begin{cases}#? & #? \\\\ #? & #?\\end{cases}",
      "{",
    ]
  );

  for (const entry of PAGE1) page1.appendChild(key(...entry));
  for (const entry of PAGE2) page2.appendChild(key(...entry));

  panel.append(page1, page2, swap); // outside the pages: on both
  document.body.append(panel, bar);
  bar.appendChild(close);

  function key(text, latex, plain = latex) {
    const button = makeButton("kbkey", () => insertIntoLastField(latex, plain));
    button.textContent = text;
    return button;
  }
}

/* The field that had the focus last (panel.js remembers it).  It keeps
 * the focus, or gets it back: what is typed next goes on from there. */
function insertIntoLastField(latex, plain) {
  const field = lastField && (lastField.mf || lastField.input);
  if (!field || !field.isConnected) return; // none yet, or a deleted row
  if (document.activeElement !== field) field.focus();
  if (lastField.mf) {
    field.insert(latex, {
      format: "latex",
      insertionMode: "replaceSelection",
      selectionMode: "placeholder",
    });
  } else if (!field.readOnly) {
    field.setRangeText(plain, field.selectionStart, field.selectionEnd, "end");
    field.dispatchEvent(new Event("input", { bubbles: true }));
  }
}
