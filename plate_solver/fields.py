# =============================================================================
# fields.py
# Prasad displacement ansatz for axisymmetric laminated plate.
# Boundary / continuity conditions → 8 integration constants solved numerically.
# All field evaluations (w, Theta, u0, Mr, Nr, sigma_r) are returned as
# plain NumPy functions of r (and p as a parameter).
# =============================================================================

import numpy as np
from scipy.linalg import solve
from . import config as cfg
from .laminate import build_region1, build_region2, bending_stiffness


# ---------------------------------------------------------------------------
# Build stiffness matrices once at import time
# ---------------------------------------------------------------------------
A1, B1, D1 = build_region1()
A2, B2, D2 = build_region2()

Dstar1 = bending_stiffness(A1, B1, D1)
Dstar2 = bending_stiffness(A2, B2, D2)

# Neutral-surface z-coordinate (bottom of silicon)
_z0 = -cfg.Dm / 2.0


# ---------------------------------------------------------------------------
# Particular solutions (pressure-driven terms, Prasad)
# ---------------------------------------------------------------------------
def _u0_part1(r, p):
    return -(-p * r**3) / (16.0 * Dstar1) * (B1[0, 0] / A1[0, 0])

def _Theta_part1(r, p):
    return -(-p * r**3) / (16.0 * Dstar1)

def _u0_part2(r, p):
    return -(-p * r**3) / (16.0 * Dstar2) * (B2[0, 0] / A2[0, 0])

def _Theta_part2(r, p):
    return -(-p * r**3) / (16.0 * Dstar2)

def _w_part1(r, p):
    # integral of Theta_part1 w.r.t. r  → -p*r^4 / (64*Dstar1) + const (const captured by b31)
    return -p * r**4 / (64.0 * Dstar1)

def _w_part2(r, p):
    return -p * r**4 / (64.0 * Dstar2)


# ---------------------------------------------------------------------------
# Homogeneous basis functions
# Region I  (no r=0 singularity): c = [a11, b11, b31]
#   u0 = a11*r
#   Theta = b11*r            w = b11*r²/2 + b31
# Region II: c = [a12, a22, b12, b22, b32]
#   u0 = a12*r + a22/r
#   Theta = b12*r + b22/r    w = b12*r²/2 + b22*ln(r) + b32
# ---------------------------------------------------------------------------

def _assemble_system(p, R1=cfg.R1, R2=cfg.R2):
    """
    Build the 8×8 linear system  M @ c = rhs
    for constants c = [a11, b11, b31, a12, a22, b12, b22, b32].
    """
    r1 = R1
    r2 = R2

    # Particular-solution values at boundaries
    u0p1_r1  = _u0_part1(r1, p)
    u0p2_r1  = _u0_part2(r1, p)
    u0p2_r2  = _u0_part2(r2, p)

    Tp1_r1   = _Theta_part1(r1, p)
    Tp2_r1   = _Theta_part2(r1, p)
    Tp2_r2   = _Theta_part2(r2, p)

    wp1_r1   = _w_part1(r1, p)
    wp2_r1   = _w_part2(r1, p)
    wp2_r2   = _w_part2(r2, p)

    # Derivatives of particular solutions at r1
    du0p1_r1  = -3.0*p*r1**2/(16.0*Dstar1)*(B1[0,0]/A1[0,0])
    du0p2_r1  = -3.0*p*r1**2/(16.0*Dstar2)*(B2[0,0]/A2[0,0])
    dTp1_r1   = -3.0*p*r1**2/(16.0*Dstar1)
    dTp2_r1   = -3.0*p*r1**2/(16.0*Dstar2)

    # Moment/force resultants from particular solutions
    def _Mr(eps_rr, eps_tt, kap_rr, kap_tt, A, B, D):
        return (D[0,0]*kap_rr + D[0,1]*kap_tt
              + B[0,0]*eps_rr + B[0,1]*eps_tt)

    def _Nr(eps_rr, eps_tt, kap_rr, kap_tt, A, B, D):
        return (A[0,0]*eps_rr + A[0,1]*eps_tt
              + B[0,0]*kap_rr + B[0,1]*kap_tt)

    # Particular-solution resultants at r1 for regions 1 and 2
    def _part_resultants1(r):
        eps_rr = -3*p*r**2/(16*Dstar1)*(B1[0,0]/A1[0,0])
        eps_tt = -p*r**2/(16*Dstar1)*(B1[0,0]/A1[0,0])
        kap_rr =  3*p*r**2/(16*Dstar1)
        kap_tt =  p*r**2/(16*Dstar1)
        return (_Mr(eps_rr, eps_tt, kap_rr, kap_tt, A1, B1, D1),
                _Nr(eps_rr, eps_tt, kap_rr, kap_tt, A1, B1, D1))

    def _part_resultants2(r):
        eps_rr = -3*p*r**2/(16*Dstar2)*(B2[0,0]/A2[0,0])
        eps_tt = -p*r**2/(16*Dstar2)*(B2[0,0]/A2[0,0])
        kap_rr =  3*p*r**2/(16*Dstar2)
        kap_tt =  p*r**2/(16*Dstar2)
        return (_Mr(eps_rr, eps_tt, kap_rr, kap_tt, A2, B2, D2),
                _Nr(eps_rr, eps_tt, kap_rr, kap_tt, A2, B2, D2))

    Mr_p1, Nr_p1 = _part_resultants1(r1)
    Mr_p2, Nr_p2 = _part_resultants2(r1)

    # -----------------------------------------------------------------------
    # Coefficient matrices for homogeneous parts
    # c = [a11, b11, b31, a12, a22, b12, b22, b32]  (indices 0..7)
    # -----------------------------------------------------------------------

    # Helper: homogeneous resultants
    # Region 1: u0 = a11*r  →  eps_rr = a11,  eps_tt = a11
    #           Theta = b11*r → kap_rr = -b11, kap_tt = -b11
    def _hom_MrNr1_a11():
        eps_rr, eps_tt = 1.0, 1.0
        kap_rr, kap_tt = 0.0, 0.0
        return (_Mr(eps_rr, eps_tt, kap_rr, kap_tt, A1, B1, D1),
                _Nr(eps_rr, eps_tt, kap_rr, kap_tt, A1, B1, D1))

    def _hom_MrNr1_b11():
        eps_rr, eps_tt = 0.0, 0.0
        kap_rr, kap_tt = -1.0, -1.0
        return (_Mr(eps_rr, eps_tt, kap_rr, kap_tt, A1, B1, D1),
                _Nr(eps_rr, eps_tt, kap_rr, kap_tt, A1, B1, D1))

    # Region 2: u0 = a12*r + a22/r
    #   eps_rr(a12) = a12,        eps_tt(a12) = a12
    #   eps_rr(a22) = -a22/r²,    eps_tt(a22) = a22/r²
    #   Theta = b12*r + b22/r
    #   kap_rr(b12) = -b12,       kap_tt(b12) = -b12
    #   kap_rr(b22) = b22/r²,     kap_tt(b22) = -b22/r²   ← NOTE sign
    def _hom_MrNr2_a12():
        eps_rr, eps_tt = 1.0, 1.0
        kap_rr, kap_tt = 0.0, 0.0
        return (_Mr(eps_rr, eps_tt, kap_rr, kap_tt, A2, B2, D2),
                _Nr(eps_rr, eps_tt, kap_rr, kap_tt, A2, B2, D2))

    def _hom_MrNr2_a22(r):
        eps_rr =  -1.0/r**2
        eps_tt =   1.0/r**2
        kap_rr, kap_tt = 0.0, 0.0
        return (_Mr(eps_rr, eps_tt, kap_rr, kap_tt, A2, B2, D2),
                _Nr(eps_rr, eps_tt, kap_rr, kap_tt, A2, B2, D2))

    def _hom_MrNr2_b12():
        eps_rr, eps_tt = 0.0, 0.0
        kap_rr, kap_tt = -1.0, -1.0
        return (_Mr(eps_rr, eps_tt, kap_rr, kap_tt, A2, B2, D2),
                _Nr(eps_rr, eps_tt, kap_rr, kap_tt, A2, B2, D2))

    def _hom_MrNr2_b22(r):
        eps_rr, eps_tt = 0.0, 0.0
        kap_rr =  1.0/r**2
        kap_tt = -1.0/r**2
        return (_Mr(eps_rr, eps_tt, kap_rr, kap_tt, A2, B2, D2),
                _Nr(eps_rr, eps_tt, kap_rr, kap_tt, A2, B2, D2))

    M = np.zeros((8, 8))
    rhs = np.zeros(8)

    # eq 0: w2(R2) = 0
    #   b12*R2²/2 + b22*ln(R2) + b32 = -wp2_r2
    M[0, 5] = r2**2 / 2.0
    M[0, 6] = np.log(r2)
    M[0, 7] = 1.0
    rhs[0]  = -wp2_r2

    # eq 1: Theta2(R2) = 0
    #   b12*R2 + b22/R2 = -Tp2_r2
    M[1, 5] = r2
    M[1, 6] = 1.0 / r2
    rhs[1]  = -Tp2_r2

    # eq 2: u02(R2) = 0
    #   a12*R2 + a22/R2 = -u0p2_r2
    M[2, 3] = r2
    M[2, 4] = 1.0 / r2
    rhs[2]  = -u0p2_r2

    # eq 3: u02(R1) = u01(R1)
    #   a12*R1 + a22/R1 - a11*R1 = u0p1_r1 - u0p2_r1
    M[3, 0] = -r1
    M[3, 3] =  r1
    M[3, 4] =  1.0 / r1
    rhs[3]  = u0p1_r1 - u0p2_r1

    # eq 4: w2(R1) = w1(R1)
    #   b12*R1²/2 + b22*ln(R1) + b32 - b11*R1²/2 - b31 = wp1_r1 - wp2_r1
    M[4, 1] = -r1**2 / 2.0
    M[4, 2] = -1.0
    M[4, 5] =  r1**2 / 2.0
    M[4, 6] =  np.log(r1)
    M[4, 7] =  1.0
    rhs[4]  = wp1_r1 - wp2_r1

    # eq 5: Theta2(R1) = Theta1(R1)
    #   b12*R1 + b22/R1 - b11*R1 = Tp1_r1 - Tp2_r1
    M[5, 1] = -r1
    M[5, 5] =  r1
    M[5, 6] =  1.0 / r1
    rhs[5]  = Tp1_r1 - Tp2_r1

    # eq 6: Mr1(R1) = Mr2(R1)
    Mr1_a11, _ = _hom_MrNr1_a11()
    Mr1_b11, _ = _hom_MrNr1_b11()
    Mr2_a12, _ = _hom_MrNr2_a12()
    Mr2_a22, _ = _hom_MrNr2_a22(r1)
    Mr2_b12, _ = _hom_MrNr2_b12()
    Mr2_b22, _ = _hom_MrNr2_b22(r1)

    M[6, 0] =  Mr1_a11
    M[6, 1] =  Mr1_b11
    M[6, 3] = -Mr2_a12
    M[6, 4] = -Mr2_a22
    M[6, 5] = -Mr2_b12
    M[6, 6] = -Mr2_b22
    rhs[6]  = Mr_p2 - Mr_p1

    # eq 7: Nr1(R1) = Nr2(R1)
    _, Nr1_a11 = _hom_MrNr1_a11()
    _, Nr1_b11 = _hom_MrNr1_b11()
    _, Nr2_a12 = _hom_MrNr2_a12()
    _, Nr2_a22 = _hom_MrNr2_a22(r1)
    _, Nr2_b12 = _hom_MrNr2_b12()
    _, Nr2_b22 = _hom_MrNr2_b22(r1)

    M[7, 0] =  Nr1_a11
    M[7, 1] =  Nr1_b11
    M[7, 3] = -Nr2_a12
    M[7, 4] = -Nr2_a22
    M[7, 5] = -Nr2_b12
    M[7, 6] = -Nr2_b22
    rhs[7]  = Nr_p2 - Nr_p1

    return M, rhs


def solve_constants(p, R1=cfg.R1, R2=cfg.R2):
    """
    Returns dict with keys a11, b11, b31, a12, a22, b12, b22, b32.
    Row-scaling is applied to improve conditioning of the mixed-unit system.
    """
    M, rhs = _assemble_system(p, R1, R2)
    # Row scaling: divide each equation by its max absolute coefficient
    scale = np.abs(M).max(axis=1)
    scale[scale == 0] = 1.0
    M_s   = M   / scale[:, None]
    rhs_s = rhs / scale
    c = solve(M_s, rhs_s)
    keys = ['a11', 'b11', 'b31', 'a12', 'a22', 'b12', 'b22', 'b32']
    return dict(zip(keys, c))


# ---------------------------------------------------------------------------
# Field evaluators
# ---------------------------------------------------------------------------

def w1(r, p, R1=cfg.R1, R2=cfg.R2):
    c = solve_constants(p, R1, R2)
    return c['b11']*r**2/2.0 + c['b31'] + _w_part1(r, p)

def w2(r, p, R1=cfg.R1, R2=cfg.R2):
    c = solve_constants(p, R1, R2)
    return c['b12']*r**2/2.0 + c['b22']*np.log(r) + c['b32'] + _w_part2(r, p)

def Theta1(r, p, R1=cfg.R1, R2=cfg.R2):
    c = solve_constants(p, R1, R2)
    return c['b11']*r + _Theta_part1(r, p)

def Theta2(r, p, R1=cfg.R1, R2=cfg.R2):
    c = solve_constants(p, R1, R2)
    return c['b12']*r + c['b22']/r + _Theta_part2(r, p)

def u01(r, p, R1=cfg.R1, R2=cfg.R2):
    c = solve_constants(p, R1, R2)
    return c['a11']*r + _u0_part1(r, p)

def u02(r, p, R1=cfg.R1, R2=cfg.R2):
    c = solve_constants(p, R1, R2)
    return c['a12']*r + c['a22']/r + _u0_part2(r, p)


def _strains_curvatures_1(r, p, c):
    eps_rr = c['a11'] + (-3.0*p*r**2)/(16.0*Dstar1)*(B1[0,0]/A1[0,0])
    eps_tt = (c['a11']*r + _u0_part1(r, p)) / r
    kap_rr = -(c['b11'] + 3.0*p*r**2/(16.0*Dstar1))
    kap_tt = -(c['b11']*r + _Theta_part1(r, p)) / r
    return eps_rr, eps_tt, kap_rr, kap_tt


def _strains_curvatures_2(r, p, c):
    eps_rr = c['a12'] - c['a22']/r**2 + (-3.0*p*r**2)/(16.0*Dstar2)*(B2[0,0]/A2[0,0])
    eps_tt = (c['a12']*r + c['a22']/r + _u0_part2(r, p)) / r
    kap_rr = -(c['b12'] - c['b22']/r**2 + 3.0*p*r**2/(16.0*Dstar2))
    kap_tt = -(c['b12']*r + c['b22']/r + _Theta_part2(r, p)) / r
    return eps_rr, eps_tt, kap_rr, kap_tt


def Mr1(r, p, R1=cfg.R1, R2=cfg.R2):
    c = solve_constants(p, R1, R2)
    er, et, kr, kt = _strains_curvatures_1(r, p, c)
    return D1[0,0]*kr + D1[0,1]*kt + B1[0,0]*er + B1[0,1]*et

def Nr1(r, p, R1=cfg.R1, R2=cfg.R2):
    c = solve_constants(p, R1, R2)
    er, et, kr, kt = _strains_curvatures_1(r, p, c)
    return A1[0,0]*er + A1[0,1]*et + B1[0,0]*kr + B1[0,1]*kt

def Mr2(r, p, R1=cfg.R1, R2=cfg.R2):
    c = solve_constants(p, R1, R2)
    er, et, kr, kt = _strains_curvatures_2(r, p, c)
    return D2[0,0]*kr + D2[0,1]*kt + B2[0,0]*er + B2[0,1]*et

def Nr2(r, p, R1=cfg.R1, R2=cfg.R2):
    c = solve_constants(p, R1, R2)
    er, et, kr, kt = _strains_curvatures_2(r, p, c)
    return A2[0,0]*er + A2[0,1]*et + B2[0,0]*kr + B2[0,1]*kt


def sigma_r1(r, p, R1=cfg.R1, R2=cfg.R2, z=None):
    """
    Radial stress in silicon, Region I.
    z: height [m].
    Default z = -Dm/2 (bottom of Si layer), matching the MATLAB convention.
    NOTE: for a bottom-loaded clamped plate the top face (z = +Dm/2) is in
    tension at the clamped edge and is the fracture-critical location.
    Pass z=cfg.Dm/2 to evaluate there instead.
    """
    if z is None:
        z = -cfg.Dm / 2.0
    c = solve_constants(p, R1, R2)
    er, et, kr, kt = _strains_curvatures_1(r, p, c)
    from .laminate import _Q_matrix
    Qm = _Q_matrix(cfg.Em, cfg.nu)
    return Qm[0,0]*(er + kr*z) + Qm[0,1]*(et + kt*z)

def sigma_r2(r, p, R1=cfg.R1, R2=cfg.R2, z=None):
    """
    Radial stress in silicon, Region II.
    z: height [m].
    Default z = -Dm/2 (bottom of Si layer), matching the MATLAB convention.
    NOTE: for a bottom-loaded clamped plate the top face (z = +Dm/2) is in
    tension at the clamped edge and is the fracture-critical location.
    Pass z=cfg.Dm/2 to evaluate there instead.
    """
    if z is None:
        z = -cfg.Dm / 2.0
    c = solve_constants(p, R1, R2)
    er, et, kr, kt = _strains_curvatures_2(r, p, c)
    from .laminate import _Q_matrix
    Qm = _Q_matrix(cfg.Em, cfg.nu)
    return Qm[0,0]*(er + kr*z) + Qm[0,1]*(et + kt*z)
