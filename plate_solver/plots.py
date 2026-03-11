# =============================================================================
# plots.py
# All visualisations for the axisymmetric plate solver.
# =============================================================================

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os

from . import config as cfg
from .fields import (w1, w2, Theta1, Theta2,
                     u01, u02, Mr1, Mr2, Nr1, Nr2,
                     sigma_r1, sigma_r2)
from .energy import compute_G_sweep


# ---------------------------------------------------------------------------
# Colour scheme
# ---------------------------------------------------------------------------
C1 = '#1f77b4'   # Region I  (Si + Piezo)
C2 = '#d62728'   # Region II (Si only)


def _r_vecs(R1=cfg.R1, R2=cfg.R2):
    r1 = np.linspace(1e-9, R1,  cfg.N_radial_1)
    r2 = np.linspace(R1,   R2,  cfg.N_radial_2)
    return r1, r2


def _eval_field(fn, r_vec, p, R1=cfg.R1, R2=cfg.R2):
    return np.array([fn(r, p, R1, R2) for r in r_vec])


# ---------------------------------------------------------------------------
# Figure 1: Spatial field plots at p = p_max
# ---------------------------------------------------------------------------

def plot_fields(p=cfg.p_max, save_dir=None):
    r1, r2 = _r_vecs()

    fields = [
        ('Deflection  w  [µm]',
         _eval_field(w1, r1, p) * 1e6,
         _eval_field(w2, r2, p) * 1e6),
        ('Slope  Θ  [mrad]',
         _eval_field(Theta1, r1, p) * 1e3,
         _eval_field(Theta2, r2, p) * 1e3),
        ('In-plane displacement  u₀  [nm]',
         _eval_field(u01, r1, p) * 1e9,
         _eval_field(u02, r2, p) * 1e9),
        ('Bending moment  Mr  [N]',
         _eval_field(Mr1, r1, p),
         _eval_field(Mr2, r2, p)),
        ('Normal force  Nr  [N/m]',
         _eval_field(Nr1, r1, p),
         _eval_field(Nr2, r2, p)),
        ('Radial stress σr (bottom Si)  [MPa]',
         _eval_field(sigma_r1, r1, p) * 1e-6,
         _eval_field(sigma_r2, r2, p) * 1e-6),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    fig.suptitle(f'Field distributions at p = {p*1e-5:.1f} bar', fontsize=13)

    r1_mm = r1 * 1e3
    r2_mm = r2 * 1e3

    for ax, (title, f1, f2) in zip(axes.flat, fields):
        ax.plot(r1_mm, f1, color=C1, lw=2, label='Region I (Si+Piezo)')
        ax.plot(r2_mm, f2, color=C2, lw=2, label='Region II (Si)')
        ax.axvline(cfg.R1 * 1e3, color='k', lw=0.8, ls='--', alpha=0.5)
        ax.set_xlabel('r  [mm]')
        ax.set_ylabel(title.split('[')[-1].rstrip(']') if '[' in title else '')
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    _maybe_save(fig, 'field_distributions.png', save_dir)
    return fig


# ---------------------------------------------------------------------------
# Figure 2: Normalised stress and G vs pressure
# ---------------------------------------------------------------------------

def plot_failure_criteria(save_dir=None):
    p_vec = np.linspace(0, cfg.p_max, cfg.N_pressure)

    print('Computing σr at clamped edge vs. pressure …')
    sigma_norm = np.array([
        sigma_r2(cfg.R2, p) / cfg.sigma_frac for p in p_vec
    ])

    print('Computing G vs. pressure …')
    G_norm = compute_G_sweep(p_vec) / cfg.Gc

    p_bar = p_vec * 1e-5

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.suptitle('Failure criteria vs. applied pressure', fontsize=12)

    ax1.plot(p_bar, sigma_norm, color=C1, lw=2)
    ax1.axhline(1.0, color='k', ls='--', lw=1, label='σ_frac')
    ax1.set_xlabel('p  [bar]')
    ax1.set_ylabel('σr(R₂) / σ_frac  [-]')
    ax1.set_title('Normalised radial stress at clamped edge')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(p_bar, G_norm, color=C2, lw=2)
    ax2.axhline(1.0, color='k', ls='--', lw=1, label='Gc')
    ax2.set_xlabel('p  [bar]')
    ax2.set_ylabel('G / Gc  [-]')
    ax2.set_title('Normalised energy release rate')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    _maybe_save(fig, 'failure_criteria.png', save_dir)
    return fig


# ---------------------------------------------------------------------------
# Convenience: run all plots
# ---------------------------------------------------------------------------

def plot_all(save_dir=None):
    figs = []
    figs.append(plot_fields(save_dir=save_dir))
    figs.append(plot_failure_criteria(save_dir=save_dir))
    plt.show()
    return figs


# ---------------------------------------------------------------------------
# Internal helper
# ---------------------------------------------------------------------------

def _maybe_save(fig, filename, save_dir):
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, filename)
        fig.savefig(path, dpi=150, bbox_inches='tight')
        print(f'Saved → {path}')
