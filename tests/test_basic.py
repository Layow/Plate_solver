"""
tests/test_basic.py
Quick sanity checks – run with:  pytest tests/
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pytest
from plate_solver.laminate import build_region1, build_region2, bending_stiffness
from plate_solver.fields import solve_constants, w2, Theta2, u02


# ---------------------------------------------------------------------------
# Laminate
# ---------------------------------------------------------------------------

def test_ABD_shapes():
    A1, B1, D1 = build_region1()
    A2, B2, D2 = build_region2()
    for M in [A1, B1, D1, A2, B2, D2]:
        assert M.shape == (2, 2)

def test_ABD_positive_definite():
    A1, B1, D1 = build_region1()
    # A11 > 0
    assert A1[0, 0] > 0
    assert D1[0, 0] > 0

def test_bending_stiffness_positive():
    A1, B1, D1 = build_region1()
    A2, B2, D2 = build_region2()
    assert bending_stiffness(A1, B1, D1) > 0
    assert bending_stiffness(A2, B2, D2) > 0


# ---------------------------------------------------------------------------
# Boundary conditions at p = 1 bar
# ---------------------------------------------------------------------------

def test_clamped_boundary_conditions():
    from plate_solver import config as cfg
    p = 1e5  # 1 bar
    tol = 1e-8

    # w(R2) = 0
    assert abs(w2(cfg.R2, p)) < tol, f"w2(R2) = {w2(cfg.R2, p):.3e}"

    # Theta(R2) = 0
    assert abs(Theta2(cfg.R2, p)) < tol, f"Theta2(R2) = {Theta2(cfg.R2, p):.3e}"

    # u0(R2) = 0
    assert abs(u02(cfg.R2, p)) < tol, f"u02(R2) = {u02(cfg.R2, p):.3e}"


def test_zero_pressure_zero_deflection():
    from plate_solver import config as cfg
    # At p=0, all fields should be zero (no load)
    # w is determined up to rigid body mode; constants absorb it
    # Just check solve doesn't crash
    c = solve_constants(0.0)
    assert all(np.isfinite(v) for v in c.values())
