"""Public API for matrix_square_root_tools.

Only the principal square root is exported because the Denman-Beavers
iteration converges to the principal branch for matrices whose eigenvalues
lie in the open right half-plane.  Anything else is out of scope for this
small library.
"""

from .core import (
    MatrixError,
    principal_sqrt,
    is_positive_stable,
)

__all__ = ["MatrixError", "principal_sqrt", "is_positive_stable"]
