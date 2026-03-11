# =============================================================================
# config.py
# Material parameters, geometry, and physical constants
# =============================================================================

# --- Geometry ---
R1 = 3.0e-3       # [m] Radius of piezo / silicon interface
R2 = 3.35e-3      # [m] Outer radius (clamped edge)

# --- Layer thicknesses ---
Dm = 110e-6       # [m] Silicon membrane thickness
Dp = 199e-6       # [m] Piezo ceramic thickness

# --- Material: Silicon ---
Em  = 170e9       # [Pa] Young's modulus
nu  = 0.28        # [-]  Poisson's ratio

# --- Material: Piezo ceramic ---
Ep  = 66e9        # [Pa] Young's modulus (piezo)

# --- Loading ---
p_max = 10e5      # [Pa] Maximum pressure (10 bar)

# --- Fracture criteria ---
sigma_frac = 226e6   # [Pa] Tensile strength of silicon
Gc         = 3.31    # [J/m²] Critical energy release rate

# --- Virtual crack extension ---
delta = 1e-8      # [m] Virtual boundary shift for G computation

# --- Discretization ---
N_pressure = 50   # Number of pressure steps for G(p) and sigma(p) plots
N_radial_1 = 300  # Radial points in region I  (0 … R1)
N_radial_2 = 150  # Radial points in region II (R1 … R2)
