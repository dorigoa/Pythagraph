"""Aiuto → «Formula in LaTeX…»: convert a formula between text and LaTeX.

A checking window for phase 13a: the visual editor of phase 13b will replace
it.  The dialog never touches the document; it only shows the two forms of
one formula and whether the round trip through LaTeX is faithful.
"""

from __future__ import annotations

from PySide6 import QtWidgets

from ..core import ast as A
from ..core.errors import MathError
from ..core.latex_in import parse_latex
from ..core.latex_out import to_latex
from ..core.parser import parse
from ..core.printer import to_text
from . import strings


def _sqrt_normalized(node: A.Node) -> A.Node:
    """The one tolerated difference: ``√x`` (Unary) becomes ``sqrt(x)``."""
    if isinstance(node, A.Unary) and node.op == "√":
        return A.Call(A.Name("sqrt"), (node.operand,))
    return node


class LatexDialog(QtWidgets.QDialog):
    """Two boxes (text, LaTeX), two buttons and one outcome line."""

    def __init__(
        self, initial_text: str = "", parent: QtWidgets.QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(strings.LATEX_TITLE)
        self.resize(620, 260)

        layout = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()
        self.text_box = QtWidgets.QLineEdit(initial_text)
        self.latex_box = QtWidgets.QLineEdit()
        form.addRow(strings.LATEX_TEXT, self.text_box)
        form.addRow(strings.LATEX_LATEX, self.latex_box)
        layout.addLayout(form)

        buttons = QtWidgets.QHBoxLayout()
        buttons.addStretch(1)
        to_latex_button = QtWidgets.QPushButton(strings.LATEX_TO_LATEX)
        to_latex_button.clicked.connect(self._text_to_latex)
        to_text_button = QtWidgets.QPushButton(strings.LATEX_TO_TEXT)
        to_text_button.clicked.connect(self._latex_to_text)
        buttons.addWidget(to_latex_button)
        buttons.addWidget(to_text_button)
        layout.addLayout(buttons)

        self.outcome = QtWidgets.QLabel("")
        self.outcome.setWordWrap(True)
        layout.addWidget(self.outcome)
        layout.addStretch(1)

        close_row = QtWidgets.QHBoxLayout()
        close_row.addStretch(1)
        close_button = QtWidgets.QPushButton(strings.LATEX_CLOSE)
        close_button.clicked.connect(self.accept)
        close_row.addWidget(close_button)
        layout.addLayout(close_row)

    # -- conversions ----------------------------------------------------------

    def _text_to_latex(self) -> None:
        """Parse the text box, fill the LaTeX box, report the round trip."""
        try:
            node = parse(self.text_box.text())
            latex = to_latex(node)
        except MathError as error:
            self._report_error(error)
            return
        self.latex_box.setText(latex)
        self._report_fidelity(node)

    def _latex_to_text(self) -> None:
        """Parse the LaTeX box, fill the text box, report the round trip."""
        try:
            node = parse_latex(self.latex_box.text())
            text = to_text(node)
        except MathError as error:
            self._report_error(error)
            return
        self.text_box.setText(text)
        self._report_fidelity(node)

    # -- outcome ----------------------------------------------------------------

    def _report_fidelity(self, node: A.Node) -> None:
        """«Conversione fedele» when parse_latex(to_latex(n)) == n and
        parse(to_text(n)) == n: text is the form that gets saved.

        The only tolerated difference is the root: ``√x`` and ``sqrt(x)``
        are different nodes with the same drawing.
        """
        try:
            back = parse_latex(to_latex(node))
            saved = parse(to_text(node))
        except MathError as error:
            self._report_error(error)
            return
        normalized = A.transform(node, _sqrt_normalized)
        if back == normalized and saved == node:
            self.outcome.setText(strings.LATEX_FIDEL)
        else:
            self.outcome.setText(strings.LATEX_NOT_FIDEL)

    def _report_error(self, error: MathError) -> None:
        self.outcome.setText(error.message)