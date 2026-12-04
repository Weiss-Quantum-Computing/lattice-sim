"""Physical constants and caesium ground-state data.

Atomic data: D. A. Steck, "Cesium D Line Data", rev. 2.1.6.
Fundamental constants: CODATA 2018 (exact SI values where defined).
"""

import numpy as np

# Fundamental constants (SI)
H = 6.626_070_15e-34          # J s (exact)
HBAR = H / (2 * np.pi)
KB = 1.380_649e-23            # J/K (exact)
AMU = 1.660_539_066_60e-27    # kg
A0 = 5.291_772_109_03e-11     # m, Bohr radius
MU_B_HZ_PER_G = 1.399_624_493_61e6   # mu_B / h in Hz per gauss

# Caesium-133
MASS_CS = 2.206_946_50e-25    # kg (Steck Table 1)
I_NUC = 3.5                   # nuclear spin
G_J = 2.002_540_32            # 6S_1/2 fine-structure Lande factor (Steck Table 7)
G_I = -0.000_398_853_95       # nuclear g-factor, Steck sign convention (Table 7)
A_HFS_HZ = 2.298_157_942_5e9  # 6S_1/2 magnetic-dipole constant A/h (Steck Table 5)
NU_HFS_HZ = 9.192_631_770e9   # ground hyperfine splitting (SI second definition)

# Lattice
LATTICE_WAVELENGTH_M = 843.222e-9

# EOM drive voltage scales (the one place these numbers live)
#
# NOMINAL_FULL_SCALE_V is the voltage unit of Transport-Optimizer ramp files
# and of every "voltage" this repo reports for a ramp or a stop point:
# theta = pi * V / NOMINAL_FULL_SCALE_V. It is NOT a calibration of the
# apparatus. 5400 V was a guess by the Transport-Optimizer's author (stated
# by M. de Haan, 2026-11-19); the measured
# quarter-turn voltages below are about 5 % lower. Only the shape theta(t)
# is physical. In the lab the shape is rescaled onto each channel's real
# rotation voltage (Trek-EOM-ILC targets, Supertime custom ramps), so a
# nominal voltage must go through nominal_to_eom_volts() before it is
# compared with, or played on, the hardware.
NOMINAL_FULL_SCALE_V = 5400.0

# Measured voltage at the Trek monitor for 90 deg from each of the two series
# EOMs of the x pair: theta = (pi/2) (V1/V90_1 + V2/V90_2). Trek-EOM-ILC
# REFERENCE.md sec. 10.1, optical campaign 31 Aug - 1 Sep 2026. It depends on
# alignment and can drift; a target file's own "V90 ... V" header overrides it.
V90_MEASURED_V = {"X1": 5128.3, "X2": 5137.4}


def nominal_to_theta(v_nominal):
    """Rotation angle (rad) of a voltage on the nominal file scale."""
    return np.pi * np.asarray(v_nominal, float) / NOMINAL_FULL_SCALE_V


def theta_to_nominal(theta):
    """Voltage on the nominal file scale for a rotation angle (rad)."""
    return NOMINAL_FULL_SCALE_V * np.asarray(theta, float) / np.pi


def nominal_to_eom_volts(v_nominal, v90=None):
    """Real volts on each series EOM for a voltage on the nominal file scale,
    with the rotation shared equally (each EOM takes theta/2).

    Returns a dict channel -> volts. v90 defaults to V90_MEASURED_V."""
    v90 = V90_MEASURED_V if v90 is None else v90
    share = np.asarray(v_nominal, float) / NOMINAL_FULL_SCALE_V     # theta / pi
    return {ch: share * v for ch, v in v90.items()}
