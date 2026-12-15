"""
Runs every case reported on the portfolio page and writes figures and results.json.

  python run_all.py            # full run, ~3 min (includes metering-pin optimisation)
  python run_all.py --no-opt   # reuse the stored pin profile in results.json
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image
from scipy.optimize import minimize

from drop_model import Gear, simulate, static_stroke, f_air, G

HERE = Path(__file__).parent
FIG = HERE.parents[1] / "fig"
V_LIMIT = 3.05      # m/s, CS-25.473(a)(2)
V_RESERVE = 3.66    # m/s (12 ft/s), CS-25.723(b) reserve energy drop

# ---------------------------------------------------------------- style (matches the page)
INK, TEXT, SUB, RULE, BLUE, RED, GREEN, GREY = "#0B2545", "#1C2B3A", "#3E5266", "#C8CFD6", "#1F5FA8", "#B83227", "#2C6E52", "#8A9BAD"
for f in font_manager.findSystemFonts():
    if "Carlito" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({
    "font.family": "Carlito", "font.size": 13, "axes.edgecolor": RULE, "axes.labelcolor": INK,
    "xtick.color": SUB, "ytick.color": SUB, "axes.grid": True, "grid.color": "#E3E6EA",
    "grid.linewidth": 1.0, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "savefig.transparent": True, "axes.titlesize": 13,
    "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def save(fig, name):
    png = FIG / f"{name}.png"
    fig.savefig(png, dpi=200, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    im = Image.open(png)
    im.save(FIG / f"{name}-light.webp", "WEBP", quality=88, method=6)
    w, h = im.size
    png.unlink()
    return w, h


# ---------------------------------------------------------------- designs
BASE = Gear()


def optimise_pin(g0: Gear):
    """Metering-pin design.

    The pin is five orifice areas at 0, 25, 50, 75 and 100% stroke. Its shape (four ratios)
    is optimised to minimise the limit-sink peak ground load. For every trial shape the
    overall size is solved so that the reserve-energy drop uses exactly 95% of the stroke,
    so every candidate meets the stroke constraint and the optimiser compares like with like.
    """
    a0 = g0.a_orifice
    kw = dict(t_end=0.25, rtol=1e-6, atol=1e-8, max_step=5e-4, n_out=501)

    def sized(shape):
        def frac(logk):
            g = replace(g0, v_sink=V_RESERVE, pin=tuple(a0 * np.exp(logk) * shape))
            return simulate(g, **kw).summary["s_frac"] - 0.95
        x0, x1 = 0.0, 0.05
        f0, f1 = frac(x0), frac(x1)
        for _ in range(8):                       # secant on log(scale)
            if abs(f1) < 2e-4 or f1 == f0:
                break
            step = float(np.clip(-f1 * (x1 - x0) / (f1 - f0), -0.5, 0.5))
            x0, f0, x1 = x1, f1, x1 + step
            f1 = frac(x1)
        return tuple(a0 * np.exp(x1) * shape)

    def obj(q):
        shape = np.exp(np.concatenate([[0.0], q]))
        try:
            pin = sized(shape)
            return simulate(replace(g0, v_sink=V_LIMIT, pin=pin), **kw).summary["fv_max"]
        except RuntimeError:
            return 1e6

    res = minimize(obj, np.zeros(4), method="Nelder-Mead",
                   options=dict(maxiter=90, xatol=2e-3, fatol=10, initial_simplex=np.vstack([np.zeros(4), 0.15 * np.eye(4)])))
    pin = sized(np.exp(np.concatenate([[0.0], res.x])))
    return tuple(float(a) for a in pin), int(res.nfev)


def summarise(r):
    return {k: (float(v) if not isinstance(v, bool) else v) for k, v in r.summary.items()}


def main():
    store = HERE / "results.json"
    old = json.loads(store.read_text()) if store.exists() else {}
    if "--no-opt" in sys.argv and "pin" in old:
        pin, nfev = tuple(old["pin"]), old.get("pin_nfev", 0)
    else:
        pin, nfev = optimise_pin(BASE)
    METER = replace(BASE, pin=pin)
    R = {"pin": list(pin), "pin_nfev": nfev,
         "pin_d_mm": [float(np.sqrt(4 * a / np.pi) * 1e3) for a in pin]}

    # ------------------------------------------------ design cases
    cases = {}
    runs = {}
    for name, g in [("fixed", BASE), ("metered", METER)]:
        for lab, v in [("limit", V_LIMIT), ("reserve", V_RESERVE)]:
            r = simulate(replace(g, v_sink=v))
            runs[(name, lab)] = r
            cases[f"{name}_{lab}"] = summarise(r)
    R["cases"] = cases

    # static closure (88% of 5000 kg on two mains)
    f_static = 0.88 * 5000 * G / 2
    R["static"] = {"f_static": f_static, "s_static": static_stroke(BASE, f_static),
                   "p_static_MPa": (f_static / BASE.area + 101325) / 1e6,
                   "p_full_MPa": (f_air(replace(BASE, n_poly=1.0), BASE.stroke) / BASE.area + 101325) / 1e6}

    # ------------------------------------------------ verification
    # (1) analytic limit case: strut locked, linear undamped tyre, no spin-up -> F = V sqrt(k M)
    lock = replace(BASE, p0=60e6, r_exp=1.0, c_tyre=0.0, spin_up=False, d_bottom=1.0)
    rl = simulate(lock, t_end=0.15)
    k_t = lock.f_rated / lock.d_rated
    f_exact = V_LIMIT * np.sqrt(k_t * lock.m_gear)
    R["analytic"] = {"k_tyre": k_t, "f_exact": f_exact, "f_model": float(rl.out["fv"].max()),
                     "err_pct": float(100 * (rl.out["fv"].max() / f_exact - 1))}
    # (2) integration convergence
    conv = []
    for rtol, ms in [(1e-5, 1e-3), (1e-6, 5e-4), (1e-8, 2.5e-4), (1e-10, 1e-4)]:
        r = simulate(replace(METER, v_sink=V_LIMIT), rtol=rtol, atol=rtol * 1e-2, max_step=ms)
        s = r.summary
        conv.append({"rtol": rtol, "max_step": ms, "fv_max": s["fv_max"], "s_max": s["s_max"],
                     "drag_max": s["drag_max"], "resid": s["resid_max"]})
    R["convergence"] = conv
    # (3) energy closure, hand formula: 1/2 m V^2 = N W (eta_s S + eta_t d_t)
    s = cases["metered_limit"]
    W = METER.m_gear * G
    n_hand = 0.5 * METER.m_gear * V_LIMIT ** 2 / (W * (s["eta_strut"] * s["s_max"] + s["eta_tyre"] * s["d_max"]))
    R["hand"] = {"n_hand": n_hand, "n_model": s["n_gear"], "diff_pct": 100 * (n_hand / s["n_gear"] - 1)}

    # ------------------------------------------------ sweeps
    vs = np.round(np.arange(1.5, 4.01, 0.25), 2)
    sweep = {"v": vs.tolist()}
    for name, g in [("fixed", BASE), ("metered", METER)]:
        rs = [simulate(replace(g, v_sink=v), t_end=0.45).summary for v in vs]
        sweep[name] = {k: [float(x[k]) for x in rs] for k in ("n_gear", "s_frac", "eta_strut", "eta_gear", "drag_max", "drag_min")}
    R["sweep"] = sweep

    sens_def = [
        ("Polytropic exponent n", "n_poly", 1.0, 1.35),
        ("Discharge coefficient C$_d$", "cd", 0.75, 0.95),
        ("Lift ratio L/W", "lift_ratio", 0.67, 1.0),
        ("Unsprung mass m$_2$ [kg]", "m2", 50.0, 100.0),
        ("Fore-aft frequency [Hz]", "f_fore_aft", 12.0, 25.0),
        ("Wheel inertia [kg m$^2$]", "i_wheel", 0.8, 1.5),
        ("Bearing friction μ$_b$", "mu_b", 0.05, 0.20),
    ]
    base_s = cases["metered_limit"]
    sens = []
    for lab, key, lo, hi in sens_def:
        out = {"label": lab, "key": key, "lo": lo, "hi": hi}
        for tag, val in [("lo", lo), ("hi", hi)]:
            ss = simulate(replace(METER, **{key: val}), t_end=0.45).summary
            out[tag + "_n"] = float(ss["n_gear"])
            out[tag + "_s"] = float(ss["s_frac"])
            out[tag + "_drag"] = float(ss["drag_max"])
            out[tag + "_back"] = float(-ss["drag_min"])
        sens.append(out)
    R["sensitivity"] = sens

    store.write_text(json.dumps(R, indent=1, default=float))
    figs = make_figures(BASE, METER, runs, R)
    R["figs"] = figs
    store.write_text(json.dumps(R, indent=1, default=float))
    print(json.dumps({k: R[k] for k in ("cases", "static", "analytic", "hand", "pin_d_mm")}, indent=1, default=float))


# ---------------------------------------------------------------- figures
def make_figures(BASE, METER, runs, R):
    sizes = {}
    rf, rm = runs[("fixed", "limit")], runs[("metered", "limit")]
    W = BASE.m_gear * G

    # Fig A: time history at limit sink, metered design
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw=dict(wspace=0.28))
    t = rm.t * 1e3
    o = rm.out
    ax[0].plot(t, o["fv"] / 1e3, color=INK, lw=2.2, label="vertical ground load")
    ax[0].plot(t, o["fs"] / 1e3, color=BLUE, lw=1.6, label="strut force")
    ax[0].plot(t, o["drag"] / 1e3, color=RED, lw=1.4, label="drag load in leg (+ aft)")
    ax[0].axhline(0, color=SUB, lw=0.8)
    ax[0].set_xlim(0, 400); ax[0].set_xlabel("time from touchdown [ms]"); ax[0].set_ylabel("load [kN]")
    ax[0].set_title("Loads")
    ax[0].legend(loc="upper right", fontsize=11)
    ax[1].plot(t, o["s"] * 1e3, color=BLUE, lw=2.2, label="strut stroke")
    ax[1].plot(t, o["d"] * 1e3, color=INK, lw=1.6, label="tyre deflection")
    ax[1].plot(t, rm.y[0] * 1e3, color=GREY, lw=1.4, ls="--", label="airframe travel")
    ax[1].axhline(BASE.stroke * 1e3, color=RED, lw=1, ls=":")
    ax[1].text(398, BASE.stroke * 1e3 + 4, "available stroke 260 mm", color=RED, ha="right", fontsize=11)
    ax[1].set_xlim(0, 400); ax[1].set_ylim(0, 300); ax[1].set_xlabel("time from touchdown [ms]"); ax[1].set_ylabel("displacement [mm]")
    ax[1].set_title("Travel")
    ax[1].legend(loc="lower right", fontsize=11)
    sizes["lg-time"] = save(fig, "lg-time")

    # Fig B: strut load-stroke, fixed vs metered
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    for r, col, lab in [(rf, GREY, "fixed orifice"), (rm, BLUE, "metering pin")]:
        o = r.out
        i = int(np.argmax(o["s"]))
        ax.plot(o["s"][: i + 1] * 1e3, o["fs"][: i + 1] / 1e3, color=col, lw=2.4,
                label=f"{lab}: η$_s$ = {r.summary['eta_strut']:.2f}, peak {r.summary['fs_max']/1e3:.1f} kN")
        ax.plot(o["s"][i:] * 1e3, o["fs"][i:] / 1e3, color=col, lw=1.0, ls="--")
    o = rm.out
    i = int(np.argmax(o["s"]))
    ax.plot(o["s"][: i + 1] * 1e3, o["fa"][: i + 1] / 1e3, color=INK, lw=1.3, ls=":", label="air spring (dynamic, n = 1.12)")
    ss = np.linspace(0, BASE.stroke * 0.98, 200)
    ax.plot(ss * 1e3, [f_air(replace(BASE, n_poly=1.0), s) / 1e3 for s in ss], color=GREEN, lw=1.2, ls="-.", label="air spring (static, isothermal)")
    st = R["static"]
    ax.plot(st["s_static"] * 1e3, st["f_static"] / 1e3, "o", color=GREEN, ms=6)
    ax.annotate(f"static {st['s_static']*1e3:.0f} mm", (st["s_static"] * 1e3, st["f_static"] / 1e3), (st["s_static"] * 1e3 - 70, st["f_static"] / 1e3 + 12),
                color=GREEN, fontsize=11, arrowprops=dict(arrowstyle="-", color=GREEN, lw=0.8))
    ax.set_xlim(0, 270); ax.set_ylim(0, 70)
    ax.set_xlabel("strut stroke [mm]"); ax.set_ylabel("strut force [kN]")
    ax.legend(loc="upper left", fontsize=11)
    sizes["lg-loadstroke"] = save(fig, "lg-loadstroke")

    # Fig C: spin-up and spring-back
    fig, ax = plt.subplots(figsize=(10.5, 3.9))
    o = rm.out
    t = rm.t * 1e3
    ax.plot(t, o["fv"] / 1e3, color=INK, lw=2.0, label="vertical ground load")
    ax.plot(t, o["fx"] / 1e3, color=GREY, lw=1.4, ls="--", label="tyre friction μ·F$_v$ at ground")
    ax.plot(t, o["drag"] / 1e3, color=RED, lw=2.0, label="drag load in leg (+ aft)")
    ax.axhline(0, color=SUB, lw=0.8)
    ts = rm.summary["t_spinup"] * 1e3
    ax.axvline(ts, color=SUB, lw=0.8, ls=":")
    ax.text(ts + 2, 58, f"wheel at ground speed, {ts:.0f} ms", color=SUB, fontsize=11)
    ax2 = ax.twinx()
    ax2.plot(t, o["om"] * o["r_roll"] / BASE.v_ground * 100, color=BLUE, lw=1.4)
    ax2.set_ylabel("wheel rim speed / ground speed [%]", color=BLUE)
    ax2.tick_params(axis="y", colors=BLUE); ax2.set_ylim(0, 140); ax2.grid(False)
    ax2.spines["right"].set_visible(True); ax2.spines["right"].set_color(RULE)
    ax.set_xlim(0, 150); ax.set_ylim(-65, 70)
    ax.set_xlabel("time from touchdown [ms]"); ax.set_ylabel("load [kN]")
    ax.legend(loc="lower left", fontsize=11)
    sizes["lg-spinup"] = save(fig, "lg-spinup")

    # Fig D: sink-rate sweep
    sw = R["sweep"]
    v = np.array(sw["v"])
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw=dict(wspace=0.28))
    for name, col, lab in [("fixed", GREY, "fixed orifice"), ("metered", BLUE, "metering pin")]:
        ax[0].plot(v, sw[name]["n_gear"], "o-", color=col, lw=2, ms=4, label=lab)
        ax[1].plot(v, np.array(sw[name]["s_frac"]) * 100, "o-", color=col, lw=2, ms=4, label=lab)
    for a in ax:
        a.axvline(V_LIMIT, color=INK, lw=1, ls=":"); a.axvline(V_RESERVE, color=RED, lw=1, ls=":")
        a.set_xlabel("sink speed [m/s]")
    ax[0].text(V_LIMIT - 0.04, 0.55, "limit\n3.05", ha="right", color=INK, fontsize=11)
    ax[0].text(V_RESERVE + 0.04, 0.55, "reserve\n3.66", ha="left", color=RED, fontsize=11)
    ax[0].set_ylabel("gear load factor N = F$_v$/W"); ax[0].set_title("Peak load"); ax[0].set_ylim(0, 3.6)
    ax[1].axhline(100, color=RED, lw=1)
    ax[1].set_ylabel("stroke used [% of 260 mm]"); ax[1].set_title("Stroke"); ax[1].set_ylim(0, 110)
    ax[0].legend(loc="upper left", fontsize=11)
    sizes["lg-sweep"] = save(fig, "lg-sweep")

    # Fig E: energy partition and residual
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.7), gridspec_kw=dict(wspace=0.3, width_ratios=[1.5, 1]))
    o = rm.out
    t = rm.t * 1e3
    stack = [o["ke"], o["W_gas"], o["W_hyd"], o["W_fric"], o["W_tyre"]]
    labs = ["kinetic", "air spring (stored)", "orifice (dissipated)", "friction (dissipated)", "tyre (net)"]
    cols = [GREY, GREEN, BLUE, "#7FA6D3", INK]
    ax[0].stackplot(t, *[s / 1e3 for s in stack], colors=cols, labels=labs, alpha=0.9)
    ax[0].plot(t, o["E_in"] / 1e3, color=RED, lw=1.4, ls="--", label="energy input")
    ax[0].set_xlim(0, 400); ax[0].set_xlabel("time from touchdown [ms]"); ax[0].set_ylabel("energy [kJ]")
    ax[0].set_title("Energy partition, metering pin, limit sink"); ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=10, ncol=3)
    ax[1].plot(t, o["E_resid"] / o["E_in"][0] * 100, color=INK, lw=1.4, label="energy residual")
    ax[1].plot(t, (o["W_gas"] - o["U_gas"]) / o["E_in"][0] * 100, color=BLUE, lw=1.2, label="∫F$_{air}$ds − closed form")
    ax[1].set_xlim(0, 400); ax[1].set_xlabel("time from touchdown [ms]"); ax[1].set_ylabel("% of touchdown energy")
    ax[1].set_title("Closure error"); ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=10)
    ax[1].ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    sizes["lg-energy"] = save(fig, "lg-energy")

    # Fig F: sensitivity (tornado on N and on spring-back)
    sens = R["sensitivity"]
    b = R["cases"]["metered_limit"]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw=dict(wspace=0.75))
    yy = np.arange(len(sens))[::-1]
    for a, key, base, title, unit in [(ax[0], "n", b["n_gear"], "Gear load factor N", ""),
                                      (ax[1], "drag", b["drag_max"] / 1e3, "Spin-up drag load in leg [kN]", "")]:
        for y_, s in zip(yy, sens):
            lo = s["lo_" + key] / (1e3 if key == "drag" else 1)
            hi = s["hi_" + key] / (1e3 if key == "drag" else 1)
            a.barh(y_, lo - base, left=base, color=GREY, height=0.55)
            a.barh(y_, hi - base, left=base, color=BLUE, height=0.55)
        a.axvline(base, color=INK, lw=1)
        a.set_yticks(yy)
        a.set_title(title)
        a.grid(axis="y", visible=False)
    ax[0].set_yticklabels([f"{s['label']}  {s['lo']:.2f} / {s['hi']:.2f}".replace(".00", "") for s in sens], fontsize=11)
    ax[1].set_yticklabels([])
    from matplotlib.patches import Patch
    ax[1].legend(handles=[Patch(color=GREY, label="low value"), Patch(color=BLUE, label="high value")], loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=10)
    sizes["lg-sens"] = save(fig, "lg-sens")
    return sizes


if __name__ == "__main__":
    main()
