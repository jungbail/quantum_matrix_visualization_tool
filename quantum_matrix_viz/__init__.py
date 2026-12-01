"""Step-by-step matrix math for Qiskit circuits.

    from quantum_matrix_viz import MatrixSteps
    MatrixSteps(circuit).render_steps()
"""

from importlib.metadata import PackageNotFoundError, version

from .q_matrix_viz import MatrixSteps, show

__all__ = ["MatrixSteps", "show", "__version__"]

try:
    __version__ = version("quantum_matrix_viz")
except PackageNotFoundError:   # running from a source folder that was never pip-installed
    __version__ = "0.0.0"
