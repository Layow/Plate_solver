# Axisymmetrischer Laminatplatten-Solver

Analytische Lösung für eine eingespannte Kreisplatte unter gleichmäßigem Druck,
bestehend aus einer **Silizium-Membran** (Region II: R1 ≤ r ≤ R2) und einem
**Silizium + Piezokeramik-Laminat** (Region I: 0 ≤ r ≤ R1).

Basiert auf der klassischen Laminattheorie (CLT) und dem Prasad-Verschiebungsansatz.
Alle Integrationskonstanten werden **numerisch** gelöst (keine Symbolic Math Toolbox erforderlich).

---

## Physik

| Größe | Beschreibung |
|---|---|
| `w(r)` | Biegelinie (Durchbiegung) |
| `Θ(r)` | Neigung (Slope) |
| `u₀(r)` | Horizontales Verschiebungsfeld |
| `Mr(r)` | Radiales Biegemoment |
| `Nr(r)` | Radiale Normalkraft |
| `σr(r)` | Radialspannung an der Unterseite der Si-Schicht |
| `G` | Energiefreisetzungsrate (virtueller Rissfortschritt bei r = R2) |

Zwei Versagenskriterien werden über den Bereich 0 … p_max ausgewertet:

- **σr(R2) / σ_frac** — normierte Spannung an der Einspannung
- **G / Gc** — normierte Energiefreisetzungsrate

---

## Projektstruktur

```
plate_solver/
├── plate_solver/
│   ├── config.py     # Alle Parameter — hier anpassen
│   ├── laminate.py   # A/B/D-Steifigkeitsmatrizen (CLT)
│   ├── fields.py     # Verschiebungsansatz, RB-Lösung, Feldauswertung
│   ├── energy.py     # Dehnungsenergie U, Arbeit W, Potenzial Π, G
│   └── plots.py      # Alle Matplotlib-Grafiken
├── tests/
├── outputs/          # Erzeugte Plots (nicht im Git getrackt)
├── main.py
├── requirements.txt
└── .gitignore
```

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## Ausführung

```bash
# Plots interaktiv anzeigen
python main.py

# Plots als PNG in outputs/ speichern
python main.py --save
```

---

## Parameter

Alle Geometrie-, Material- und Solver-Parameter befinden sich in `plate_solver/config.py`:

```python
R1 = 3.0e-3       # [m] Übergangsradius (Piezo-Kante)
R2 = 3.35e-3      # [m] Außenradius (Einspannung)
Dm = 110e-6       # [m] Silizium-Schichtdicke
Dp = 199e-6       # [m] Piezo-Schichtdicke
Em = 170e9        # [Pa] E-Modul Silizium
Ep = 66e9         # [Pa] E-Modul Piezokeramik
nu = 0.28         # [-]  Querkontraktionszahl
p_max = 10e5      # [Pa] Maximaldruck (10 bar)
```

---

## Abhängigkeiten

- Python ≥ 3.9
- numpy, scipy, matplotlib
- Keine Symbolic Math Toolbox erforderlich

