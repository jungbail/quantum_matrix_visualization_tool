# Quantum Matrix Visualization Tool

`quantum_matrix_viz` shows the matrix math behind simple quantum circuits, step by step, for educational purposes.

Qiskit's built-in `.draw()` method lays out a circuit nicely, but it doesn't show the matrix math going on behind the scenes. That's partly because Qiskit doesn't compute a state vector the way a person would by hand: writing out every gate as a full matrix takes $2^n \times 2^n$ entries for $n$ qubits, which quickly becomes too expensive and cumbersome on larger circuits.

This package takes a regular Qiskit circuit and expands the matrix math of each step the way you would on paper. You can view it in a Jupyter notebook or export it to LaTeX.

## What it shows

For a circuit, `quantum_matrix_viz` prints:

1. **Every gate matrix, laid out like the circuit diagram.** Each row is a qubit, starting with its input state $|0\rangle$, and each column is a layer of gates that run at the same time. Rows are joined by tensor products ($\otimes$).
2. **Each layer's full matrix**, the tensor product of that column, written out in one line and joined by matrix products.
3. **The circuit's unitary** $U$, the product of all the layer matrices.
4. **The output state**, computed as $U|0\cdots0\rangle$. The tool shows why that picks out the first column of $U$, then writes the result as a sum of basis kets, e.g. $\tfrac{1}{2}|000\rangle - \tfrac{1}{2}|001\rangle + \tfrac{1}{2}|100\rangle + \tfrac{1}{2}|101\rangle$.

Values are written exactly where possible: $\tfrac{1}{\sqrt{2}}$ instead of `0.7071067811865476`.

## Installation

Install from [PyPI](https://pypi.org/project/quantum-matrix-viz/):

```bash
pip install quantum-matrix-viz
```

Requires Python 3.10 or newer. This installs Qiskit 2.x, NumPy, SymPy and IPython.

## Quick start

```python
from qiskit import QuantumCircuit
from quantum_matrix_viz import MatrixSteps

qc = QuantumCircuit(3)
qc.h(0)
qc.cx(0, 2)
qc.x(2)
qc.cx(1, 2)
qc.h(2)

steps = MatrixSteps(qc)
steps.render_steps()          # show the full breakdown in a Jupyter notebook
steps.export_tex("qc.tex")    # or write it to a standalone LaTeX file
```

Open the `.tex` file in TeXShop, Overleaf, or any LaTeX editor, and compile it.

## Usage

### Viewing in a notebook

| Method | What it shows |
|---|---|
| `steps.render_steps()` | The full breakdown described above |
| `steps.render_layer(k)` | Just layer `k`: its gates stacked with their matrices, and the layer's full matrix |
| `steps.layer_matrix(k)` | Returns layer `k`'s matrix as a Qiskit `Operator`, for your own calculations |

### Exporting to LaTeX

| Method | What it gives you |
|---|---|
| `steps.export_tex(path)` | Writes a complete `.tex` file that compiles on its own. Landscape page, and equations shrink to fit the page. |
| `steps.to_latex()` | The same equations as a string, to paste into your own document |
| `steps.to_latex(document=True)` | A complete document as a string |

`export_tex` options:

- `landscape=False` for a portrait page
- `fit_width=False` to keep equations at full size, even if they run off the page

If you paste `to_latex()` output into your own document, add `\usepackage{amsmath}` to your preamble, plus `\usepackage{adjustbox}` if you use `fit_width=True`. Use `print(steps.to_latex())` to copy it, so the backslashes come out correctly.

### Qubit ordering

There are two common conventions for ordering qubits, and they produce different-looking (but equivalent) matrices:

- **Textbook** (default): qubit 0 is the leftmost tensor factor and the leftmost bit in a ket, so $|q_0 q_1 q_2\rangle$. This matches most textbooks and lecture notes.
- **Qiskit**: qubit 0 is the rightmost factor and bit, so $|q_2 q_1 q_0\rangle$. This matches what Qiskit itself prints.

```python
MatrixSteps(qc, convention="qiskit").render_steps()
```

### Product order

Matrices act on a state from right to left, so a circuit with layers $L_0, L_1, L_2$ has the unitary $U = L_2 L_1 L_0$, and the product line is printed in that order. To list the layers in the same left-to-right order as the circuit drawing instead, pass `time_order=True`:

```python
steps.render_steps(time_order=True)
```

## Large circuits

The full matrices for $n$ qubits are $2^n \times 2^n$, so at **5 or more qubits** the full layer matrices and $U$ are left out. You still get the gate layout, the tensor-product structure of each layer, and the output state.

## Limitations

- **Barriers** are ignored.
- **Measurements at the end** of a circuit are dropped, since they don't change the unitary.
- **Mid-circuit measurements and resets** raise a `ValueError`, because a circuit that measures and then keeps going doesn't have a single matrix.
- **Parameterized gates** need their parameters assigned first (for example with `qc.assign_parameters(...)`).
- Every qubit starts in $|0\rangle$.

## Author

Bailey Jung

## Acknowledgments

Parts of this package were developed with the help of Claude (Anthropic).

# quantum_matrix_visualization_tool
