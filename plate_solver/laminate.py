# =============================================================================
# laminate.py
# Classical Laminate Theory (CLT): A, B, D stiffness matrices
# for Region I (Silicon + Piezo) and Region II (Silicon only)
# =============================================================================

import numpy as np
from . import config as cfg


def _Q_matrix(E: float, nu: float) -> np.ndarray:
    """Plane-stress reduced stiffness matrix (2x2, rr/tt components)."""
    factor = E / (1.0 - nu**2)
    return np.array([[factor,      factor * nu],
                     [factor * nu, factor     ]])


def _ABD_integrals(Q: np.ndarray, z_bot: float, z_top: float):
    """
    Contribution of one layer [z_bot, z_top] to A, B, D.
    Returns (A_contrib, B_contrib, D_contrib) each (2x2).
    """
    dz  = z_top - z_bot
    dz2 = (z_top**2 - z_bot**2) / 2.0
    dz3 = (z_top**3 - z_bot**3) / 3.0
    return Q * dz, Q * dz2, Q * dz3


def build_region1(Em=cfg.Em, Ep=cfg.Ep, nu=cfg.nu,
                  Dm=cfg.Dm, Dp=cfg.Dp):
    """
    Region I: Silicon (bottom) + Piezo (top).
    Neutral surface at mid-plane of silicon layer.

    Returns A1, B1, D1  (each 2x2 numpy arrays)
    """
    Qm = _Q_matrix(Em, nu)
    Qp = _Q_matrix(Ep, nu)

    z0 = -Dm / 2.0          # bottom of silicon
    z1 =  Dm / 2.0          # top of silicon / bottom of piezo
    z2 =  Dm / 2.0 + Dp     # top of piezo

    A1m, B1m, D1m = _ABD_integrals(Qm, z0, z1)
    A1p, B1p, D1p = _ABD_integrals(Qp, z1, z2)

    return A1m + A1p, B1m + B1p, D1m + D1p


def build_region2(Em=cfg.Em, nu=cfg.nu, Dm=cfg.Dm):
    """
    Region II: Silicon only.

    Returns A2, B2, D2  (each 2x2 numpy arrays)
    """
    Qm = _Q_matrix(Em, nu)
    z0 = -Dm / 2.0
    z1 =  Dm / 2.0

    A2, B2, D2 = _ABD_integrals(Qm, z0, z1)
    return A2, B2, D2


def bending_stiffness(A, B, D):
    """
    Effective bending stiffness D* = D11 - B11²/A11.
    Scalar, used in the Prasad displacement ansatz.
    """
    return D[0, 0] - B[0, 0]**2 / A[0, 0]
