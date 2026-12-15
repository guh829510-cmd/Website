# Main landing gear drop-test model

Independent study model (Bharath R). It is not programme work and describes no specific aircraft: the gear is a generic advanced-jet-trainer main gear sized for this study.

`drop_model.py` holds the model, `run_all.py` reproduces every number and figure on the portfolio page (Case 5) and writes `results.json`.

```
pip install numpy scipy matplotlib pillow
python run_all.py            # full run including the metering-pin design (~2 min)
python run_all.py --no-opt   # reuse the stored pin profile
```

## Model

Seven mechanical degrees of freedom, integrated with LSODA (stiff/non-stiff switching, rtol 1e-8):

| DOF | Description |
|---|---|
| z1 | sprung mass: aircraft mass reacted by one main gear, less unsprung mass |
| z2 | unsprung mass: wheel, tyre, brake, axle, sliding tube |
| ω | wheel rotation (spin-up) |
| x | fore-aft bending of the gear leg (spring-back) |

The vertical system is the two-mass formulation of Milwitzky and Cook (NACA TR 1154). Strut force = polytropic air spring + orifice damping (quadratic in closure rate, separate recoil orifice) + seal and bearing friction. Bearing friction grows with leg bending load, so spin-up couples back into the vertical response. Ground friction follows a slip curve that saturates at μ = 0.8. The drop starts with the tyre touching and both masses at sink speed; lift equals weight throughout.

Five work integrals are carried as extra states so the energy audit is exact to integration error: gas, orifice, friction, tyre, external (gravity minus lift).

## Parameter sources

| Parameter | Value | Source |
|---|---|---|
| Limit descent velocity | 3.05 m/s (10 ft/s) | CS-25.473(a)(2) / 14 CFR 25.473(a)(2) |
| Reserve-energy descent velocity | 3.66 m/s (12 ft/s) | 14 CFR 25.723(b) |
| Lift during impact | L = W | 14 CFR 25.473(b), 25.723(b); K_L = 1 in NACA TR 1154 |
| Polytropic exponent | 1.12 | NACA TR 1154, drop-test comparison |
| Orifice discharge coefficient | 0.90 | NACA TR 1154 |
| Tyre law F = m′ z^r | r = 1.2 | form from NACA TR 1154; exponent assumed |
| Effective friction coefficient (spin-up) | 0.80 | 14 CFR Part 23 Appendix D, D23.1 |
| Spin-up / spring-back load reversal | reversed spin-up drag | 14 CFR Part 23 Appendix D, D23.1(c) |
| Minimum drag component | 25% of max vertical | 14 CFR 25.479(d)(1) |
| Hydraulic fluid density | 850 kg/m³ | MIL-PRF-5606, approximate |
| Oleo efficiency band (check) | 0.80–0.90 | commonly quoted design range for oleo-pneumatic struts |
| Tyre efficiency (check) | ≈ 0.47 | commonly quoted design value |

Design choices of this study (not taken from any aircraft): 5,000 kg design landing mass, 2,500 kg per main gear in a two-point landing, 65 mm piston, 260 mm stroke, 2.6 MPa extended inflation, 0.33 m equivalent gas column, 70 kg unsprung mass, 30 kN rated tyre at 45 mm, 1.1 kg m² wheel inertia, 18 Hz leg fore-aft frequency, bearing friction 0.10. The sensitivity study varies the uncertain ones.

## References

1. Milwitzky, B. and Cook, F. E., *Analysis of Landing-Gear Behavior*, NACA Report 1154, 1953.
2. EASA CS-25, 25.473 and 25.723; 14 CFR 25.473, 25.479, 25.723.
3. 14 CFR Part 23, Appendix D, *Wheel Spin-Up and Spring-Back Loads*.
4. Currey, N. S., *Aircraft Landing Gear Design: Principles and Practices*, AIAA, 1988.
