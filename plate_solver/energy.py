# =============================================================================
# energy.py
# Strain energy U, external work W, total potential Pi = U - W,
# and energy release rate G via virtual crack extension at r = R2.
# All integrals are computed numerically (scipy.integrate.quad).
# =============================================================================

import numpy as np
from scipy.integrate import quad
from . import config as cfg
from .laminate import build_region1, build_region2, _Q_matrix
from .fields import (solve_constants,
                     _strains_curvatures_1, _strains_curvatures_2,
                     _w_part1, _w_part2,
                     w1, w2)

A1, B1, D1 = build_region1()
A2, B2, D2 = build_region2()


# ---------------------------------------------------------------------------
# Energy density u (per unit area)
# ---------------------------------------------------------------------------

def _u_density_1(r, p, c):
    er, et, kr, kt = _strains_curvatures_1(r, p, c)
    Nr = A1[0,0]*er + A1[0,1]*et + B1[0,0]*kr + B1[0,1]*kt
    Nt = A1[0,1]*er + A1[1,1]*et + B1[0,1]*kr + B1[1,1]*kt
    Mr = D1[0,0]*kr + D1[0,1]*kt + B1[0,0]*er + B1[0,1]*et
    Mt = D1[0,1]*kr + D1[1,1]*kt + B1[0,1]*er + B1[1,1]*et
    return 0.5*(Nr*er + Nt*et + Mr*kr + Mt*kt)

def _u_density_2(r, p, c):
    er, et, kr, kt = _strains_curvatures_2(r, p, c)
    Nr = A2[0,0]*er + A2[0,1]*et + B2[0,0]*kr + B2[0,1]*kt
    Nt = A2[0,1]*er + A2[1,1]*et + B2[0,1]*kr + B2[1,1]*kt
    Mr = D2[0,0]*kr + D2[0,1]*kt + B2[0,0]*er + B2[0,1]*et
    Mt = D2[0,1]*kr + D2[1,1]*kt + B2[0,1]*er + B2[1,1]*et
    return 0.5*(Nr*er + Nt*et + Mr*kr + Mt*kt)


# ---------------------------------------------------------------------------
# Total strain energy and external work
# ---------------------------------------------------------------------------

def strain_energy(p, R1=cfg.R1, R2=cfg.R2):
    """U = 2π ∫₀^R1 u1·r dr + 2π ∫_R1^R2 u2·r dr"""
    c = solve_constants(p, R1, R2)
    I1, _ = quad(lambda r: _u_density_1(r, p, c) * r, 1e-9, R1)
    I2, _ = quad(lambda r: _u_density_2(r, p, c) * r, R1, R2)
    return 2.0 * np.pi * (I1 + I2)


def external_work(p, R1=cfg.R1, R2=cfg.R2):
    """W = 2π ∫₀^R1 p·w1·r dr + 2π ∫_R1^R2 p·w2·r dr"""
    c = solve_constants(p, R1, R2)
    I1, _ = quad(lambda r: p * w1(r, p, R1, R2) * r, 1e-9, R1)
    I2, _ = quad(lambda r: p * w2(r, p, R1, R2) * r, R1, R2)
    return 2.0 * np.pi * (I1 + I2)


def total_potential(p, R1=cfg.R1, R2=cfg.R2):
    """Pi = U - W"""
    return strain_energy(p, R1, R2) - external_work(p, R1, R2)


# ---------------------------------------------------------------------------
# Energy release rate G via virtual crack extension δ at R2
# G = -(Pi(R2+δ) - Pi(R2)) / (2π R2 δ)
# ---------------------------------------------------------------------------

def energy_release_rate(p, R1=cfg.R1, R2=cfg.R2,
                        delta=cfg.delta):
    """
    Scalar G [J/m²] for a single pressure value p.
    """
    Pi      = total_potential(p, R1, R2)
    Pi_d    = total_potential(p, R1, R2 + delta)
    G = -(Pi_d - Pi) / (2.0 * np.pi * R2 * delta)
    return G


def compute_G_sweep(p_vec, R1=cfg.R1, R2=cfg.R2,
                    delta=cfg.delta):
    """
    Vectorised wrapper: returns G array for all pressures in p_vec.
    """
    return np.array([energy_release_rate(p, R1, R2, delta)
                     for p in p_vec])
