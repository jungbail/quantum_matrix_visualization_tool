"""Step-by-step matrix math for Qiskit circuits.

quantum_matrix_viz shows how a circuit's unitary is built: every gate's
matrix laid out like the circuit diagram, each layer's tensor-product matrix,
the product of the layers, and the resulting state vector. It renders in a
Jupyter notebook and exports to LaTeX.

Example:
    >>> from qiskit import QuantumCircuit
    >>> from quantum_matrix_viz import MatrixSteps
    >>> qc = QuantumCircuit(2)
    >>> qc.h(0)
    >>> qc.cx(0, 1)
    >>> steps = MatrixSteps(qc)
    >>> steps.render_steps()             # show it in the notebook
    >>> steps.export_tex("bell.tex")     # or write a standalone .tex file
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args
from enum import Enum
from qiskit import QuantumCircuit
from qiskit.circuit import Gate, ControlledGate
from qiskit.quantum_info import Statevector
from qiskit.visualization import array_to_latex
from qiskit.quantum_info import Operator
from IPython.display import Math, display
import numpy as np
import sympy as sp

class Role(Enum):
    """What a grid cell does at its time step: idle (identity), a gate acting
    on this qubit, or the control or target qubit of a controlled gate."""
    IDENTITY = "identity"
    GATE = "gate"
    CONTROL = "control"
    TARGET = "target"

@dataclass
class Cell:
    """One qubit at one layer of the circuit grid.

    Attributes:
        name: Display name for this qubit's part of the gate, e.g. "H", "●"
            for a control, or "X" for the target of a CX.
        role: What this qubit does in the layer (see Role).
        op: The Qiskit gate for this cell. A target cell holds only the base
            gate (X for CX); the full gate lives on the gate's first qubit.
            None for idle qubits.
        qargs: Indices of every qubit the gate acts on, in Qiskit's argument
            order (controls first). None for idle qubits.
        label: Name of the whole gate (e.g. "CX", "SWAP"), used to label
            multi-qubit gates as a single factor.
    """
    name: str
    role: Role = Role.IDENTITY
    op: Gate | None = None
    qargs: tuple[int, ...] | None = None
    label: str | None = None    # whole-gate name for multi-qubit gates, e.g. "CX"

Convention = Literal["textbook", "qiskit"]

class MatrixSteps:
    """Step-by-step matrix breakdown of a Qiskit circuit.

    The circuit is split into layers (gates that can run at the same time).
    Each layer's matrix is the tensor product of its gates, and the circuit's
    unitary is the product of the layer matrices, applied right to left.

    The circuit is captured when the object is created, so later changes to
    the circuit are not reflected; create a new MatrixSteps after editing it.

    Attributes:
        qc: A copy of the circuit being visualized, with barriers and final
            measurements removed.
        convention: Qubit ordering for matrices and states, "textbook"
            (qubit 0 is the leftmost tensor factor and most significant bit)
            or "qiskit" (qubit 0 is the rightmost factor and least
            significant bit).
        n_qubits: Number of qubits in the circuit.
        layers: The circuit's DAG layers, in time order.
        grid: The qubit-by-layer grid of Cells from layout_circuit.
    """

    I = np.eye(2, dtype=complex)

    def __init__(self, qc: QuantumCircuit, convention: Convention="textbook"):
        """Set up the breakdown for a circuit.

        Barriers are skipped, and measurements at the end of the circuit are
        dropped, since neither changes the circuit's unitary.

        Args:
            qc: The circuit to visualize.
            convention: "textbook" (default) or "qiskit" qubit ordering.

        Raises:
            ValueError: If convention is not "textbook" or "qiskit", or if the
                circuit measures or resets a qubit before its last gate
                (a mid-circuit measurement has no matrix).
        """
        allowed = get_args(Convention)
        if convention not in allowed:
            raise ValueError(f"Matrix output convention {convention} is incorrect. Convention can only be one of {allowed}")
        self.convention = convention
        self.qc = _unitary_part(qc)
        self.n_qubits = self.qc.num_qubits
        self.layers = list(self.qc.to_dag().layers())
        self.grid = self.layout_circuit()


    def __repr__(self):
        """Short summary showing the qubit and layer counts and convention."""
        return (f"MatrixSteps(qc=<{self.n_qubits} qubits, {len(self.layers)} layers>, "
                f"convention={self.convention!r})")

    def layout_circuit(self):
        """Build the circuit grid: one row per qubit, one column per layer.

        Each entry is a Cell describing what that qubit does at that layer,
        so grid[q][k] is qubit q at layer k. Idle qubits get an identity Cell.

        Returns:
            A list of n_qubits rows, each a list of Cells, one per layer.
        """
        n_layers = len(self.layers)
        grid = [[Cell("I") for _ in range(n_layers)] for _ in range(self.n_qubits)]

        for k, layer in enumerate(self.layers):
            for node in layer["graph"].op_nodes():
                qargs = [self.qc.find_bit(q).index for q in node.qargs]
                if isinstance(node.op, ControlledGate):
                    n_ctrl = node.op.num_ctrl_qubits
                    controls, targets = qargs[:n_ctrl], qargs[n_ctrl:]
                    label = node.op.name.upper()
                    for q in controls:
                        grid[q][k] = Cell("●", Role.CONTROL, node.op,
                                          tuple(qargs), label)
                    for q in targets:
                        base = node.op.base_gate
                        grid[q][k] = Cell(base.name.upper(), Role.TARGET, base,
                                          tuple(qargs), label)
                else:
                    for q in qargs:
                        grid[q][k] = Cell(node.op.name.upper(),
                                          Role.GATE,
                                          node.op,
                                          tuple(qargs),
                                          node.op.name.upper())
        return grid

    def layer_matrix(self, k):
        """Full 2^n x 2^n matrix of layer k, in the chosen convention.

        Args:
            k: Layer index, 0 for the first layer.

        Returns:
            The layer's Operator.
        """
        op = Operator(np.eye(2**self.n_qubits))
        for node in self.layers[k]["graph"].op_nodes():
            qargs = [self.qc.find_bit(q).index for q in node.qargs]
            op = op.compose(node.op, qargs=qargs)
        return self._apply_convention(op)

    def _apply_convention(self, obj):
        """Return an Operator (from a gate, circuit or Operator) or a
        Statevector in the chosen qubit-ordering convention."""
        if not isinstance(obj, Statevector):
            obj = Operator(obj)
        if self.convention == "textbook":
            obj = obj.reverse_qargs()
        return obj

    def _layer_factors(self, k):
        """(LaTeX label, matrix) for each tensor factor of layer k, in display order."""
        # vertical slice at layer k, keeping each cell's qubit index
        column = [(q, row[k]) for q, row in enumerate(self.grid)]
        if self.convention == "qiskit":
            column = column[::-1]

        factors = []
        seen = set()
        for q, cell in column:
            if cell.qargs is not None and len(cell.qargs) > 1:
                # multi-qubit gate (CX, SWAP, RZZ, ...): one factor, listed once
                if cell.qargs in seen:
                    continue
                seen.add(cell.qargs)
                subscript = ",".join(str(i) for i in cell.qargs)
                label = rf"{_name_latex(cell.label)}_{{{subscript}}}"
                # the cell on the gate's first qubit holds the full gate
                # (a target cell only holds the base gate, e.g. X for CX)
                gate = self.grid[cell.qargs[0]][k].op
                matrix = self._apply_convention(gate)
            else:
                label = _name_latex(cell.name)
                matrix = self.I if cell.op is None else Operator(cell.op)
            factors.append((label, matrix))
        return factors

    def _column_cells(self, k):
        """One grid entry per qubit for layer k, in display order, as
        (LaTeX, starts_new_factor). A multi-qubit gate shows its matrix on the
        first row it appears in; its other rows show only its name in
        parentheses, so no tensor product is drawn through the gate."""
        column = [(q, row[k]) for q, row in enumerate(self.grid)]
        if self.convention == "qiskit":
            column = column[::-1]

        entries = []
        seen = set()
        for q, cell in column:
            if cell.qargs is not None and len(cell.qargs) > 1:
                subscript = ",".join(str(i) for i in cell.qargs)
                name = rf"{_name_latex(cell.label)}_{{{subscript}}}"
                if cell.qargs in seen:
                    entries.append((rf"\left(\,{name}\,\right)", False))
                    continue
                seen.add(cell.qargs)
                # the cell on the gate's first qubit holds the full gate
                matrix = self._apply_convention(self.grid[cell.qargs[0]][k].op)
            else:
                name = _name_latex(cell.name)
                matrix = self.I if cell.op is None else Operator(cell.op)
            entries.append((rf"{name} = {_matrix_latex(matrix, factor_out=True)}", True))
        return entries

    def _gate_grid_latex(self):
        """Every gate matrix laid out like the circuit diagram: each row starts
        with the qubit's index and its input state |0> with its vector, then
        one column per layer (left to right in time), with tensor products
        between rows."""
        n_layers = len(self.layers)
        cols = [self._column_cells(k) for k in range(n_layers)]
        ket_vector = _matrix_latex(np.array([[1], [0]]))
        # display order of the qubits, matching _column_cells
        row_qubits = list(range(self.n_qubits))
        if self.convention == "qiskit":
            row_qubits.reverse()

        lines = [" & ".join([""] + [rf"L_{{{k}}}" for k in range(n_layers)])]
        for r in range(self.n_qubits):
            if r > 0:
                # the input state is always a full tensor product of kets
                lines.append(" & ".join([r"\otimes"]
                                        + [r"\otimes" if cols[k][r][1] else ""
                                           for k in range(n_layers)]))
            ket = rf"(q_{{{row_qubits[r]}}})\; |0\rangle = " + ket_vector
            lines.append(" & ".join([ket] + [cols[k][r][0] for k in range(n_layers)]))

        spec = r"@{\qquad}".join("c" * (n_layers + 1))
        return (r"\begin{array}{" + spec + "}"
                + r" \\[8pt] ".join(lines)
                + r"\end{array}")

    def _factor_stack(self, k):
        """LaTeX for layer k's factors stacked vertically, top to bottom like
        the circuit diagram, each with its matrix, joined by tensor products."""
        rows = [rf"{label} &= {_matrix_latex(matrix, factor_out=True)}"
                for label, matrix in self._layer_factors(k)]
        return (r"\begin{aligned}"
                + r" \\[6pt] \otimes \\[6pt] ".join(rows)
                + r"\end{aligned}")

    def _column_latex(self, k):
        """LaTeX for one column of the printout: the factor stack, with the
        tensored layer matrix underneath (skipped at 5+ qubits)."""
        stack = self._factor_stack(k)
        if self.n_qubits >= 5:
            return stack
        return (r"\begin{gathered}" + stack + r" \\[14pt] "
                + _matrix_latex(self.layer_matrix(k)) + r"\end{gathered}")

    def render_layer(self, k):
        """Show a single column (layer k) of the printout."""
        show(self._column_latex(k))

    def _steps_latex(self, time_order: bool = False) -> list[str]:
        """The printout as a list of LaTeX equations (no math delimiters):
        1. every gate matrix in a grid shaped like the circuit diagram,
        2. the tensored layer matrices in one line joined by matrix products,
        3. the circuit unitary and the output state from |0...0>: U times the
           input vector, which picks out U's first column, and the result
           written as a sum of basis kets.

        The product line runs L_last ... L_0 by default, because the matrix
        nearest the state acts first. time_order=True lists it L_0 ... L_last,
        matching the grid and the drawing, but that is not the order in which
        the matrices multiply. Step 2 and the unitary are skipped at 5+ qubits."""
        n_layers = len(self.layers)
        math_order = list(reversed(range(n_layers)))

        equations = [self._gate_grid_latex()]

        product = " ".join(rf"L_{{{k}}}" for k in math_order)
        unitary_part = self.qc   # barriers and final measurements already removed
        if self.n_qubits < 5:
            line_order = list(range(n_layers)) if time_order else math_order
            equations.append(r" \cdot ".join(
                rf"\underbrace{{{_matrix_latex(self.layer_matrix(k))}}}_{{L_{{{k}}}}}"
                for k in line_order))
            equations.append(_join_latex(
                r"U =", product, "=", self._apply_convention(unitary_part)))

        zeros = "0" * self.n_qubits
        dim = 2 ** self.n_qubits
        psi = self._apply_convention(Statevector(unitary_part))
        input_vector = np.zeros((dim, 1))
        input_vector[0, 0] = 1

        # U|0...0> is a weighted sum of U's columns with weights 1, 0, ..., 0,
        # so the result is U's first column
        shown = list(range(dim)) if dim <= 4 else [0, 1, dim - 1]
        if self.n_qubits < 5:
            u = self._apply_convention(unitary_part).data
            def term(j):
                weight = 1 if j == 0 else 0
                return rf"{weight} \cdot " + _matrix_latex(u[:, [j]])
            u_latex = _matrix_latex(u)
        else:
            # U is too big to print; name its columns instead
            def term(j):
                weight = 1 if j == 0 else 0
                return rf"{weight} \cdot \text{{col}}_{{{j}}}(U)"
            u_latex = "U"
        terms = [term(j) for j in shown]
        if dim > 4:
            terms.insert(2, r"\cdots")
        column_sum = " + ".join(terms)

        equations.append(_join_latex(
            r"|\psi\rangle = U", rf"|{zeros}\rangle", "=", u_latex, input_vector))
        equations.append(_join_latex(
            rf"U|{zeros}\rangle =", column_sum, "=", psi))
        equations.append(r"|\psi\rangle = " + _ket_sum_latex(psi.data, self.n_qubits))
        return equations

    def render_steps(self, time_order: bool = False):
        """Show the full printout in the notebook. See _steps_latex for what
        it contains and what time_order does."""
        for equation in self._steps_latex(time_order):
            show(equation)

    def to_latex(self, time_order: bool = False, document: bool = False,
                 fit_width: bool = False, landscape: bool = False) -> str:
        r"""The same printout as render_steps, as LaTeX source to paste into a
        document. Use print(steps.to_latex()) to copy it from the notebook.

        document=True returns a complete file that compiles on its own;
        otherwise you get just the equations, and your document needs
        \usepackage{amsmath}. fit_width=True shrinks each equation that is too
        big for the page to fit its width and height (needs
        \usepackage{adjustbox}), since the matrix lines are often wider than a
        page. landscape=True turns the page sideways (only
        with document=True, since otherwise your own document sets the page)."""
        blocks = []
        for equation in self._steps_latex(time_order):
            if fit_width:
                # shrink (never enlarge) to fit both the page width and height
                blocks.append(r"\[" + "\n"
                              + r"\begin{adjustbox}{max width=\linewidth, max totalheight=0.9\textheight}"
                              + "\n" + r"$\displaystyle " + equation + "$" + "\n"
                              + r"\end{adjustbox}" + "\n" + r"\]")
            else:
                blocks.append(r"\[" + "\n" + equation + "\n" + r"\]")
        body = "\n\n".join(blocks)

        if not document:
            packages = r"\usepackage{amsmath}" + (r", \usepackage{adjustbox}" if fit_width else "")
            return f"% requires {packages}\n" + body + "\n"

        return ("\\documentclass{article}\n"
                "\\usepackage{amsmath}\n"
                "\\usepackage{adjustbox}\n"
                "\\usepackage[" + ("landscape, " if landscape else "")
                + "margin=0.75in]{geometry}\n"
                "\\begin{document}\n\n"
                + body
                + "\n\n\\end{document}\n")


    def export_tex(self, path: str = "matrix_steps.tex", time_order: bool = False,
                   fit_width: bool = True, landscape: bool = True) -> Path:
        """Write the printout to a standalone .tex file that compiles on its
        own (open it in TeXShop or upload it to Overleaf). Returns the path.

        The file is written relative to the notebook's folder unless path is
        absolute. fit_width (on by default) shrinks equations that are too big
        to fit the page; landscape (on by default) turns the page sideways to give
        the wide matrix lines more room; time_order works as in render_steps."""
        out = Path(path).expanduser()
        if out.suffix != ".tex":
            out = out.with_suffix(".tex")
        out.write_text(self.to_latex(time_order=time_order, document=True,
                                     fit_width=fit_width, landscape=landscape),
                       encoding="utf-8")
        return out.resolve()


def _unitary_part(qc: QuantumCircuit) -> QuantumCircuit:
    """Copy of qc with barriers and final measurements removed.

    Raises:
        ValueError: If a measurement or reset is followed by more gates on
            any qubit, since the circuit then has no single unitary matrix.
    """
    cleaned = qc.copy_empty_like()
    for instruction in qc.data:
        if instruction.operation.name != "barrier":
            cleaned.append(instruction.operation, instruction.qubits,
                           instruction.clbits)
    cleaned = cleaned.remove_final_measurements(inplace=False)

    for instruction in cleaned.data:
        if instruction.operation.name in ("measure", "reset"):
            qubits = [cleaned.find_bit(q).index for q in instruction.qubits]
            kind = ("measurement" if instruction.operation.name == "measure"
                    else "reset")
            raise ValueError(
                f"Mid-circuit {kind} on qubit {qubits[0]}: MatrixSteps can only "
                "show circuits whose measurements all come at the end, because "
                "a measurement or reset followed by more gates has no matrix. "
                "Move measurements to the end, or visualize the part of the "
                "circuit before the measurement.")
    return cleaned


def _amplitude_latex(value: complex) -> str:
    """Exact-looking LaTeX for one amplitude, e.g. 1/2 or sqrt(2)/2."""
    value = complex(value)
    if abs(value.imag) < 1e-12:
        value = value.real
    return sp.latex(sp.nsimplify(value, tolerance=1e-10, rational=False))


def _ket_sum_latex(amplitudes, n_qubits: int) -> str:
    """A state vector written as a sum of basis kets, skipping zero amplitudes,
    e.g. 1/2|000> - 1/2|001> + 1/2|100>. Each ket is the binary form of its
    position in the vector, so it follows whichever convention the vector is in."""
    terms = []
    for index, amp in enumerate(amplitudes):
        if abs(amp) < 1e-10:
            continue
        ket = rf"|{index:0{n_qubits}b}\rangle"
        amp = complex(amp)
        negative = abs(amp.imag) < 1e-12 and amp.real < 0
        magnitude = -amp.real if negative else amp
        if abs(magnitude - 1) < 1e-10:
            coeff = ""
        else:
            coeff = _amplitude_latex(magnitude)
            if abs(complex(magnitude).imag) > 1e-12 and abs(complex(magnitude).real) > 1e-12:
                coeff = rf"\left({coeff}\right)"   # complex amplitudes like (1/2 + i/2)
        sign = "-" if negative else "+"
        if not terms:
            terms.append(("-" if negative else "") + coeff + ket)
        else:
            terms.append(f" {sign} " + coeff + ket)
    return "".join(terms) if terms else "0"

def _name_latex(name: str) -> str:
    """Gate name in math mode: single letters italic like H or X, longer
    names upright so RZZ is not read as R*Z*Z."""
    if name == "●":
        return r"\bullet"
    return name if len(name) == 1 else rf"\text{{{name}}}"


def _scalar_latex(c: float) -> str:
    """LaTeX for a positive scalar, preferring 1/sqrt(n) forms (e.g. 1/sqrt(2))."""
    inv_sq = 1 / c**2
    n = round(inv_sq)
    if np.isclose(inv_sq, n) and n > 0:
        root = round(np.sqrt(n))
        if root * root == n:
            return rf"\frac{{1}}{{{root}}}"
        return rf"\frac{{1}}{{\sqrt{{{n}}}}}"
    return sp.latex(sp.nsimplify(c))


def _matrix_latex(m, factor_out: bool = False) -> str:
    """LaTeX for a matrix. With factor_out, a scalar shared by every nonzero
    entry's magnitude is pulled out front, e.g. H = 1/sqrt(2) [[1, 1], [1, -1]]."""
    if isinstance(m, (Operator, Statevector)):
        m = m.data
    arr = np.asarray(m, dtype=complex)
    if factor_out:
        nonzero = np.abs(arr[np.abs(arr) > 1e-12])
        if nonzero.size and np.allclose(nonzero, nonzero[0]) and not np.isclose(nonzero[0], 1):
            c = nonzero[0]
            return _scalar_latex(c) + " " + array_to_latex(arr / c, source=True).strip()
    return array_to_latex(arr, source=True).strip()


def _to_latex(term) -> str:
    """LaTeX source for one term: a numpy array, sympy Matrix, Operator,
    Statevector, or a plain string (e.g. "H", "=", r"\\otimes", r"|0\\rangle")."""

    if isinstance(term, str):
        return term
    if isinstance(term, (sp.MatrixBase, sp.Expr)):
        return sp.latex(term, mat_delim="", mat_str="bmatrix")
    if isinstance(term, (Operator, Statevector)):
        term = term.data
    arr = np.asarray(term)
    if arr.ndim == 1:  # show state vectors as columns
        arr = arr.reshape(-1, 1)
    return array_to_latex(arr, source=True).strip()


def show(*terms):
    """Render terms side by side as one equation in Jupyter, e.g.
    show("H", "=", H_matrix) or show(H, r"\\cdot", ket0, "=", result)."""

    display(Math(_join_latex(*terms)))


def _join_latex(*terms) -> str:
    """LaTeX source for terms placed side by side, as show() renders them."""
    return " ".join(_to_latex(t) for t in terms)









