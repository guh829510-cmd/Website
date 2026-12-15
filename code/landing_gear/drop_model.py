"""
Main landing gear drop-test model: two vertical masses, oleo-pneumatic strut,
tyre, wheel spin-up and gear fore-aft (spring-back) dynamics.

Independent study model by Bharath R. The parameters describe a generic
advanced-jet-trainer main gear; they are not data for any specific aircraft.
Every value is either taken from a public source (see PARAMETER SOURCES in
README.md) or marked as an assumption.

States (SI, positive down for vertical, positive forward for fore-aft):
  z1, v1  sprung mass (airframe share carried by one main gear)
  z2, v2  unsprung mass (wheel, tyre, brake, axle, sliding tube)
  om      wheel angular speed [rad/s]
  x, vx   axle fore-aft deflection of the gear leg (drag-direction bending)
  Wg, Wh, Wf, Wt, Wx, Wslip   accumulated work terms for the energy audit

Strut force (Milwitzky and Cook, NACA TR 1154, eqs. 2-3):
  F_air = (p0 (V0/(V0 - Aa s))^n - p_atm) Aa
  F_hyd = rho Ah^3 sdot|sdot| / (2 Cd^2 Ao^2)
  F_fr  = (F_seal + mu_b * lever * |bending load|) * sign(sdot)   (smoothed)
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import numpy as np
from scipy.integrate import solve_ivp

G = 9.80665
P_ATM = 101_325.0


@dataclass(frozen=True)
class Gear:
    # --- masses -----------------------------------------------------------
    m_gear: float = 2500.0      # kg, aircraft mass reacted by one main gear in a two-point landing (5000 kg design landing mass / 2)
    m2: float = 70.0            # kg, unsprung mass (assumption)
    lift_ratio: float = 1.0     # L/W, CS-25.473(b): lift not exceeding weight may be assumed
    # --- touchdown ---------------------------------------------------------
    v_sink: float = 3.05        # m/s (10 ft/s), CS-25.473(a)(2) limit descent velocity
    v_ground: float = 62.0      # m/s, ~1.2 V_S0 (14 CFR 23 App. D approach speed basis); V_S0 ~ 52 m/s assumed
    # --- air spring --------------------------------------------------------
    d_piston: float = 0.065     # m, piston (air and hydraulic) diameter (design choice)
    stroke: float = 0.26        # m, available stroke (design choice)
    p0: float = 2.6e6           # Pa abs, fully-extended inflation pressure (design choice)
    l_gas: float = 0.33         # m, equivalent gas column length, V0 = Aa * l_gas (design choice)
    n_poly: float = 1.12        # polytropic exponent used by NACA TR 1154 for its drop-test comparison
    # --- hydraulics ----------------------------------------------------------
    rho: float = 850.0          # kg/m^3, MIL-PRF-5606 hydraulic fluid (approx.)
    cd: float = 0.90            # orifice discharge coefficient, NACA TR 1154
    d_orifice: float = 7.6e-3   # m, fixed compression orifice (tuned for ~90% stroke at limit sink)
    recoil_ratio: float = 0.35  # recoil (extension) orifice area / compression area (snubbing valve, assumption)
    pin: tuple | None = None    # optional metering pin: orifice area [m^2] at stroke stations 0, .25, .5, .75, 1 x stroke
    # --- friction -----------------------------------------------------------
    f_seal: float = 300.0       # N, seal friction (assumption)
    mu_b: float = 0.10          # bearing friction coefficient (assumption)
    lever: float = 2.0          # bearing normal load / drag load at axle (geometry assumption)
    # --- tyre ---------------------------------------------------------------
    f_rated: float = 30.0e3     # N, tyre rated load (assumption, ~1.4 x static gear load)
    d_rated: float = 0.045      # m, deflection at rated load (~1/3 of a 135 mm section height, assumption)
    r_exp: float = 1.20         # exponent of F = m' z^r tyre law (form used in NACA TR 1154)
    d_bottom: float = 0.105     # m, tyre deflection at which the rim contacts (assumption)
    c_tyre: float = 1500.0      # N s/m, tyre hysteresis damping (assumption)
    r_tyre: float = 0.28        # m, unloaded tyre radius (assumption)
    # --- spin-up / spring-back ------------------------------------------------
    i_wheel: float = 1.1        # kg m^2, wheel + tyre + brake rotor inertia (assumption)
    mu_max: float = 0.80        # effective friction coefficient, 14 CFR 23 App. D (D23.1)
    slip0: float = 0.08         # slip ratio at which mu reaches tanh(1) of mu_max (assumption)
    f_fore_aft: float = 18.0    # Hz, gear fore-aft (drag) bending frequency (assumption)
    zeta_x: float = 0.04        # fore-aft structural damping ratio (assumption)
    spin_up: bool = True

    # --- derived -----------------------------------------------------------
    @property
    def m1(self):
        return self.m_gear - self.m2

    @property
    def area(self):
        return np.pi / 4 * self.d_piston ** 2

    @property
    def v0(self):
        return self.area * self.l_gas

    @property
    def a_orifice(self):
        return np.pi / 4 * self.d_orifice ** 2

    @property
    def k_x(self):
        return self.m2 * (2 * np.pi * self.f_fore_aft) ** 2

    @property
    def c_x(self):
        return 2 * self.zeta_x * np.sqrt(self.k_x * self.m2)


# ---------------------------------------------------------------- force laws
def f_air(g: Gear, s):
    vol = g.v0 - g.area * np.clip(s, -0.0, g.stroke)
    return (g.p0 * (g.v0 / vol) ** g.n_poly - P_ATM) * g.area


def u_air(g: Gear, s):
    """Gas potential energy relative to s = 0 (closed form of the polytropic integral)."""
    n, a, v0, p0 = g.n_poly, g.area, g.v0, g.p0
    vol = v0 - a * s
    if abs(n - 1.0) < 1e-9:
        return p0 * v0 * np.log(v0 / vol) - P_ATM * a * s
    return p0 * v0 ** n * (vol ** (1 - n) - v0 ** (1 - n)) / (n - 1) - P_ATM * a * s


def orifice_area(g: Gear, s, sdot):
    if g.pin is None:
        a = g.a_orifice
    else:
        st = np.linspace(0.0, 1.0, len(g.pin)) * g.stroke
        a = np.interp(s, st, g.pin)
    return a if sdot >= 0 else a * g.recoil_ratio


def f_hyd(g: Gear, s, sdot):
    a_o = orifice_area(g, s, sdot)
    return g.rho * g.area ** 3 * sdot * abs(sdot) / (2 * g.cd ** 2 * a_o ** 2)


def f_tyre_static(g: Gear, d):
    """Tyre spring force F = m' d^r, stiffened by rim contact beyond d_bottom."""
    if d <= 0:
        return 0.0
    m_ = g.f_rated / g.d_rated ** g.r_exp
    f = m_ * d ** g.r_exp
    if d > g.d_bottom:
        f += 2.0e8 * (d - g.d_bottom)
    return f


def u_tyre(g: Gear, d):
    if d <= 0:
        return 0.0
    m_ = g.f_rated / g.d_rated ** g.r_exp
    u = m_ * d ** (g.r_exp + 1) / (g.r_exp + 1)
    if d > g.d_bottom:
        u += 0.5 * 2.0e8 * (d - g.d_bottom) ** 2
    return u


def mu_slip(g: Gear, sigma):
    return g.mu_max * np.tanh(sigma / g.slip0)


# ---------------------------------------------------------------- dynamics
K_STOP = 5.0e7          # N/m, top-out and bottoming stops
V_FRIC = 0.01           # m/s, smoothing width of the Coulomb friction sign


def forces(g: Gear, y):
    z1, v1, z2, v2, om, x, vx = y[:7]
    s, sdot = z1 - z2, v1 - v2
    d, ddot = z2, v2                          # ground at z = 0, tyre touches at t = 0

    fa = f_air(g, s)
    fh = f_hyd(g, s, sdot)
    fstop = K_STOP * min(s, 0.0) + K_STOP * max(s - g.stroke, 0.0)

    # tyre vertical
    if d > 0:
        fv = max(f_tyre_static(g, d) + g.c_tyre * ddot, 0.0)
    else:
        fv = 0.0

    # spin-up drag at the ground
    if g.spin_up and fv > 0:
        r_roll = g.r_tyre - d / 3.0
        v_slip = g.v_ground + vx - om * r_roll
        fx = mu_slip(g, v_slip / g.v_ground) * fv      # acts aft on the axle
    else:
        r_roll, v_slip, fx = g.r_tyre - max(d, 0) / 3.0, 0.0, 0.0

    f_bend = g.k_x * x                                # leg bending load reacted through the bearings
    ff = (g.f_seal + g.mu_b * g.lever * abs(f_bend)) * np.tanh(sdot / V_FRIC)
    fs = fa + fh + ff + fstop
    return dict(s=s, sdot=sdot, d=d, fa=fa, fh=fh, ff=ff, fstop=fstop, fs=fs,
                fv=fv, fx=fx, r_roll=r_roll, v_slip=v_slip, f_bend=f_bend)


def rhs(t, y, g: Gear):
    z1, v1, z2, v2, om, x, vx = y[:7]
    f = forces(g, y)
    lift = g.lift_ratio * g.m_gear * G
    a1 = (g.m1 * G - lift - f["fs"]) / g.m1
    a2 = (g.m2 * G + f["fs"] - f["fv"]) / g.m2
    om_dot = f["fx"] * f["r_roll"] / g.i_wheel
    ax = (-g.k_x * x - g.c_x * vx - f["fx"]) / g.m2
    # work audit (power terms)
    p_gas = f["fa"] * f["sdot"]
    p_hyd = f["fh"] * f["sdot"]
    p_fric = (f["ff"] + f["fstop"]) * f["sdot"]
    p_tyre = f["fv"] * v2
    p_ext = (g.m1 * G - lift) * v1 + g.m2 * G * v2
    return [v1, a1, v2, a2, om_dot, vx, ax, p_gas, p_hyd, p_fric, p_tyre, p_ext]


@dataclass
class Result:
    g: Gear
    t: np.ndarray
    y: np.ndarray
    out: dict = field(default_factory=dict)


def simulate(g: Gear, t_end=0.6, rtol=1e-8, atol=1e-10, max_step=2.5e-4, n_out=3001, method="LSODA") -> Result:
    y0 = np.zeros(12)
    y0[1] = y0[3] = g.v_sink      # both masses descending at sink speed, tyre just touching
    t_eval = np.linspace(0, t_end, n_out)
    sol = solve_ivp(rhs, (0, t_end), y0, args=(g,), method=method, t_eval=t_eval,
                    rtol=rtol, atol=atol, max_step=max_step)
    if not sol.success:
        raise RuntimeError(sol.message)
    res = Result(g, sol.t, sol.y)
    _post(res)
    return res


def _post(r: Result):
    g, y = r.g, r.y
    keys = ["s", "sdot", "d", "fa", "fh", "ff", "fs", "fv", "fx", "v_slip", "r_roll", "f_bend"]
    rows = [forces(g, y[:, i]) for i in range(y.shape[1])]
    o = {k: np.array([row[k] for row in rows]) for k in keys}
    o["om"] = y[4]
    o["x"] = y[5]
    # drag load carried by the leg, positive aft (spin-up), negative forward (spring-back)
    o["drag"] = -(g.k_x * y[5] + g.c_x * y[6])

    # energy audit
    ke = 0.5 * g.m1 * y[1] ** 2 + 0.5 * g.m2 * y[3] ** 2
    ke0 = ke[0]
    w_gas, w_hyd, w_fric, w_tyre, w_ext = y[7], y[8], y[9], y[10], y[11]
    o["ke"] = ke
    o["E_in"] = ke0 + w_ext
    o["E_resid"] = ke0 + w_ext - ke - w_gas - w_hyd - w_fric - w_tyre
    o["W_gas"], o["W_hyd"], o["W_fric"], o["W_tyre"], o["W_ext"] = w_gas, w_hyd, w_fric, w_tyre, w_ext
    o["U_gas"] = np.array([u_air(g, s) for s in o["s"]])
    o["U_tyre"] = np.array([u_tyre(g, d) for d in o["d"]])

    # first compression stroke
    i_smax = int(np.argmax(o["s"]))
    smax = o["s"][i_smax]
    fs_c = o["fs"][: i_smax + 1]
    s_c = o["s"][: i_smax + 1]
    w_strut = np.trapezoid(fs_c, s_c)
    eta_strut = w_strut / (fs_c.max() * smax)

    i_fv = int(np.argmax(o["fv"]))
    i_z1 = int(np.argmax(y[0]))
    z1max = y[0][i_z1]
    fv_c = o["fv"][: i_z1 + 1]
    w_gear = np.trapezoid(fv_c, y[0][: i_z1 + 1])
    eta_gear = w_gear / (fv_c.max() * z1max)
    dmax = o["d"].max()
    w_tyre_c = np.trapezoid(o["fv"][: int(np.argmax(o["d"])) + 1], o["d"][: int(np.argmax(o["d"])) + 1])
    eta_tyre = w_tyre_c / (o["fv"].max() * dmax)

    summ = dict(
        fv_max=o["fv"].max(), t_fv_max=r.t[i_fv],
        n_gear=o["fv"].max() / (g.m_gear * G),
        fs_max=o["fs"].max(), s_max=smax, s_frac=smax / g.stroke, d_max=dmax,
        eta_strut=eta_strut, eta_tyre=eta_tyre, eta_gear=eta_gear,
        z1_max=z1max, ke0=ke0,
        resid_max=np.abs(o["E_resid"]).max(),
        gas_check=np.abs(o["W_gas"] - o["U_gas"]).max(),
        drag_max=o["drag"].max(), drag_min=o["drag"].min(),
        bottomed=bool(smax > g.stroke * 0.999 or dmax > g.d_bottom),
    )
    if g.spin_up:
        rr = o["r_roll"]
        spun = np.where((o["fv"] > 0) & (np.abs(o["v_slip"]) < 0.02 * g.v_ground))[0]
        summ["t_spinup"] = r.t[spun[0]] if len(spun) else np.nan
        summ["drag_ratio"] = summ["drag_max"] / summ["fv_max"]
        summ["fx_max"] = o["fx"].max()
        summ["dmf"] = summ["drag_max"] / summ["fx_max"]          # dynamic magnification of the leg drag load
    r.out = o
    r.summary = summ


def static_stroke(g: Gear, f_static):
    """Isothermal static closure under a given static strut load (n = 1)."""
    gi = replace(g, n_poly=1.0)
    lo, hi = 0.0, g.stroke * 0.999
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if f_air(gi, mid) < f_static:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
