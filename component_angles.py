"""
component_angles.py

Component-angle / axis-cross analysis of the MEROLEMEZ azimuth record,
following G. Hohmuth, "Determining the Component Angles of Phono
Cartridges", radio fernsehen elektronik 34 (1985) 2, pp. 112-114 (method
shown there with the LB 209 record).

Mapping of the MEROLEMEZ bands onto the LB 209 scheme
-----------------------------------------------------
  Part 1 (bands  1-11): left groove wall, direction of modulation 50 -> 40 deg
        = record component angle eps_l.  Crosstalk appears in the RIGHT
        channel of the cartridge  ->  a_r
  Part 2 (bands 12-22): right groove wall, direction of modulation 40 -> 50 deg
        = record component angle eps_r.  Crosstalk appears in the LEFT
        channel of the cartridge  ->  a_l
  Tilt step of the record (article Table 1 convention):
        delta = eps_l - 45   (Part 1)        delta = 45 - eps_r   (Part 2)
  so both parts run from delta = +5 deg (first band) to -5 deg (last band),
  exactly like the LB 209 block (+8 ... -8 deg).

Calculation (article, Figs. 5/6)
--------------------------------
  At the crosstalk null of a_r the right transducer is perpendicular to the
  left-wall modulation:      eps_Ar = 90 - eps_l_opt
  At the crosstalk null of a_l:                                 eps_Al = 90 - eps_r_opt
  Cartridge axis-cross angle:  alpha_A = 180 - (eps_Al + eps_Ar) = eps_l_opt + eps_r_opt
  Record axis-cross angle that would null this cartridge:
                               alpha_P = 180 - alpha_A
  Tilt of the cartridge's axis cross (bisector vs. perpendicular):
                               delta_A = (eps_Al - eps_Ar) / 2 = (eps_l_opt - eps_r_opt) / 2
"""

from __future__ import annotations

import numpy as np

COLORS = {"a_r": "#4FC3F7", "a_l": "#FF8A65"}
NOMINAL_EPS = 45.0
LEAFLET_QUOTE = (
    "In general, with the particular pickup properly aligned, the traces indicating minimum "
    "crosstalk are located symmetrically, i.e., at the same distance from the first and last "
    "traces, respectively (Fig. 2). If both minima are shifted left relative to their "
    "symmetrical position, the pickup is to be tilted right when viewed from the front "
    "(and vice versa)."
)
PART1_BANDS = (1, 11)
PART2_BANDS = (12, 22)


# ----------------------------------------------------------------------
# Null finding
# ----------------------------------------------------------------------

def refine_null(eps, db, half=2):
    """Locate the crosstalk null along the component-angle axis.

    The discrete null is the lowest band (what the article reads off by
    counting steps).  The refined null fits a parabola to the crosstalk
    *power* (linear amplitude squared) of the bands around it.  Near a null
    the leakage is a complex-linear function of angle, |a + b*eps|^2, which
    is exactly a parabola in power -- so this also copes with a residual
    (electrical) crosstalk floor, unlike a parabola in dB.

    Returns dict(i0, eps_discrete, eps_refined, null_db, edge, refined).
    """
    eps = np.asarray(eps, float)
    db = np.asarray(db, float)
    n = len(eps)
    i0 = int(np.argmin(db))
    info = dict(i0=i0, eps_discrete=float(eps[i0]), eps_refined=float(eps[i0]),
                null_db=None, edge=(i0 in (0, n - 1)), refined=False)
    if info["edge"]:
        return info

    lo, hi = max(0, i0 - half), min(n, i0 + half + 1)
    x = eps[lo:hi] - eps[i0]
    p = 10.0 ** (db[lo:hi] / 10.0)
    scale = p.max()
    a, b, c = np.polyfit(x, p / scale, 2)
    if a <= 0:
        return info
    xv = -b / (2 * a)
    if abs(xv) > 1.0:          # vertex must lie within one step of the discrete null
        return info
    pv = (c - b * b / (4 * a)) * scale
    info.update(eps_refined=float(eps[i0] + xv), refined=True,
                null_db=float(10 * np.log10(pv)) if pv > 0 else None)
    return info


def derive_angles(eps_l_opt, eps_r_opt):
    """All angles of the article's calculation from the two null positions."""
    eps_Ar = 90.0 - eps_l_opt
    eps_Al = 90.0 - eps_r_opt
    alpha_A = 180.0 - (eps_Al + eps_Ar)
    return dict(
        eps_l_opt=eps_l_opt, eps_r_opt=eps_r_opt,
        delta1=eps_l_opt - NOMINAL_EPS,          # record tilt step at a_r null
        delta2=NOMINAL_EPS - eps_r_opt,          # record tilt step at a_l null
        eps_Ar=eps_Ar, eps_Al=eps_Al,
        alpha_A=alpha_A, alpha_dev=alpha_A - 90.0,
        alpha_P=180.0 - alpha_A,
        tilt=(eps_Al - eps_Ar) / 2.0,
    )


# ----------------------------------------------------------------------
# Full analysis
# ----------------------------------------------------------------------

def _pack(rows, part):
    eps = np.array([r["direction"] for r in rows], float)
    db = np.array([r["crosstalk_db"] for r in rows], float)
    delta = eps - NOMINAL_EPS if part == 1 else NOMINAL_EPS - eps
    ref = refine_null(eps, db)
    return dict(band=[r["band"] for r in rows], eps=eps, delta=delta, db=db,
                main=[r["main"] for r in rows], ref=ref)


def analyze_components(results, refine=True):
    """Component-angle analysis from the per-band results of azimuth_core.

    Returns None if the two parts are not (nearly) complete.
    """
    rows1 = sorted((r for r in results if PART1_BANDS[0] <= r["band"] <= PART1_BANDS[1]),
                   key=lambda r: r["band"])
    rows2 = sorted((r for r in results if PART2_BANDS[0] <= r["band"] <= PART2_BANDS[1]),
                   key=lambda r: r["band"])
    if len(rows1) < 11 or len(rows2) < 11:
        return None

    p1, p2 = _pack(rows1, 1), _pack(rows2, 2)
    key = "eps_refined" if refine else "eps_discrete"
    derived = derive_angles(p1["ref"][key], p2["ref"][key])
    discrete = derive_angles(p1["ref"]["eps_discrete"], p2["ref"]["eps_discrete"])

    warnings = []
    if any(m != "L" for m in p1["main"]) or any(m != "R" for m in p2["main"]):
        warnings.append("Part 1 should drive the left channel and Part 2 the right. "
                        "At least one band has the opposite main channel -- the channels "
                        "may be swapped, or bands were mis-detected. Check the burst envelope.")
    for name, p, sym in (("a_r (Part 1)", p1, "eps_l"), ("a_l (Part 2)", p2, "eps_r")):
        if p["ref"]["edge"]:
            e = p["eps"][p["ref"]["i0"]]
            warnings.append(f"The {name} minimum is at the edge of the measured range "
                            f"({sym} = {e:.0f} deg): the true null probably lies outside "
                            f"+/-5 deg, so the angles below are only a bound.")
        elif p["db"].min() > -20:
            warnings.append(f"The {name} sweep shows no clear null (best {p['db'].min():.1f} dB).")

    hint = measured_statement(derived)

    refined = derive_angles(p1["ref"]["eps_refined"], p2["ref"]["eps_refined"])
    return dict(part1=p1, part2=p2, derived=derived, discrete=discrete, refined=refined,
                refine=refine, warnings=warnings, tilt_hint=hint)


def _null_bands(p):
    """'band 5' or 'bands 15/16' when the runner-up is within 1 dB."""
    i0 = p["ref"]["i0"]
    order = np.argsort(p["db"])
    bands = [p["band"][i0]]
    if len(order) > 1 and order[0] == i0 and p["db"][order[1]] - p["db"][i0] < 1.0:
        bands.append(p["band"][order[1]])
    bands.sort()
    return ("bands " if len(bands) > 1 else "band ") + "/".join(str(b) for b in bands)


def summary_table(comp):
    """Rows (Quantity, Refined, Whole-step reading) for the results tab."""
    r, s = comp["refined"], comp["discrete"]
    b1, b2 = _null_bands(comp["part1"]), _null_bands(comp["part2"])
    fmt = lambda v, whole=False, sign=False: (f"{v:+.{0 if whole else 2}f}°" if sign
                                              else f"{v:.{0 if whole else 2}f}°")
    rows = [
        (f"ε_l,opt (Part 1, {b1})", "eps_l_opt", False),
        (f"ε_r,opt (Part 2, {b2})", "eps_r_opt", False),
        ("ε_Ar (right transducer)", "eps_Ar", False),
        ("ε_Al (left transducer)", "eps_Al", False),
        ("Axis-cross angle α_A", "alpha_A", False),
        ("Matching record angle α_P (mirror of α_A, not measured)", "alpha_P", False),
        ("Tilt δ_A", "tilt", True),
    ]
    out = []
    for label, k, sign in rows:
        whole = fmt(s[k], whole=True, sign=sign) if k != "tilt" else f"{s[k]:+.1f}°"
        out.append((label, fmt(r[k], sign=sign), whole))
    return out


def measured_statement(d):
    """Apply the leaflet's rule to the measured minima (shifts in bands, + = left)."""
    s1, s2 = d["delta1"], d["delta2"]          # Part 1 / Part 2 shift from band 6 / band 17
    tilt = (s1 + s2) / 2.0                     # common shift  -> tilt
    axis = (s1 - s2) / 2.0                     # mirror shift -> axis-cross deviation

    def where(s):
        if abs(s) < 0.05:
            return "at"
        n = abs(s)
        return f"{n:.2f} band{'s' if abs(n - 1) > 0.005 else ''} {'left' if s > 0 else 'right'} of"

    txt = (f"Measured: the Part 1 minimum lies {where(s1)} its symmetrical position (band 6), "
           f"the Part 2 minimum {where(s2)} its symmetrical position (band 17). ")
    if abs(tilt) < 0.1:
        txt += "The two shifts are mirror-symmetrical, so there is no common shift and no tilt correction."
    else:
        txt += (f"Both minima are shifted {'left' if tilt > 0 else 'right'} by about {abs(tilt):.2f} "
                f"bands on average, so the pickup is to be tilted {'right' if tilt > 0 else 'left'} when "
                f"viewed from the front, by about {abs(tilt):.2f} deg.")
    if abs(axis) >= 0.1:
        txt += (f" The remaining mirror-symmetrical part ({abs(axis):.2f}) is the axis-cross "
                f"deviation: alpha_A - 90 = {2 * axis:+.2f} deg.")
    return txt


def calc_table(comp):
    """Rows (step, formula, value) mirroring the article's worked example."""
    d = comp["derived"]
    key = "refined" if comp["refine"] else "discrete"
    dd = comp["discrete"]
    null1 = comp["part1"]["ref"]["null_db"]
    null2 = comp["part2"]["ref"]["null_db"]
    f = lambda v: f"{v:.2f} deg"
    rows = [
        ("1", f"a_r minimum (Part 1, left wall) -> eps_l,opt  [{key}]",
         f"{f(d['eps_l_opt'])}   (tilt step {d['delta1']:+.2f} deg)"),
        ("2", "eps_Ar = 90 - eps_l,opt   (right transducer, component angle)", f(d["eps_Ar"])),
        ("3", f"a_l minimum (Part 2, right wall) -> eps_r,opt  [{key}]",
         f"{f(d['eps_r_opt'])}   (tilt step {d['delta2']:+.2f} deg)"),
        ("4", "eps_Al = 90 - eps_r,opt   (left transducer, component angle)", f(d["eps_Al"])),
        ("5", "alpha_A = 180 - (eps_Al + eps_Ar)   cartridge axis-cross angle", f(d["alpha_A"])),
        ("6", "alpha_A - 90   (deviation from the nominal axis cross)", f"{d['alpha_dev']:+.2f} deg"),
        ("7", "alpha_P = 180 - alpha_A   matching record angle (mirror of alpha_A, not measured): the axis cross a hypothetical record would need to null this cartridge",
         f(d["alpha_P"])),
        ("8", "delta_A = (eps_Al - eps_Ar) / 2   tilt of the axis cross", f"{d['tilt']:+.2f} deg"),
    ]
    if comp["refine"]:
        rows.append(("9", "Whole-step reading (as the article counts steps)",
                     f"α_A {dd['alpha_A']:.0f}°, α_P {dd['alpha_P']:.0f}°, tilt {dd['tilt']:+.1f}°"))
    if null1 is not None and null2 is not None and comp["refine"]:
        rows.append(("10", "Fitted null depth (residual crosstalk floor)  a_r / a_l",
                     f"{null1:.1f} dB / {null2:.1f} dB"))
    return rows


# ----------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------

def _index_of(eps_val, eps_arr):
    """Fractional bar index of a component angle (eps_arr is monotonic)."""
    idx = np.arange(len(eps_arr), dtype=float)
    if eps_arr[0] > eps_arr[-1]:
        return float(np.interp(eps_val, eps_arr[::-1], idx[::-1]))
    return float(np.interp(eps_val, eps_arr, idx))


def make_bar_figure(comp, title_name="", description=""):
    """Level-recorder style plot after Fig. 5 of the article: 0 dB at the
    top, bar height = crosstalk level, so the shortest bar is the null."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    p1, p2 = comp["part1"], comp["part2"]
    allv = np.r_[p1["db"], p2["db"]]
    floor = 10.0 * np.floor((allv.min() - 3.0) / 10.0)
    gap = 1.8
    n1 = len(p1["db"])

    groups = (
        (p1, 0.0, "a_r", "a$_r$  (Part 1: left wall, crosstalk in right channel)", "$\\varepsilon_l$"),
        (p2, n1 + gap, "a_l", "a$_l$  (Part 2: right wall, crosstalk in left channel)", "$\\varepsilon_r$"),
    )
    d = comp["derived"]
    opt = {"a_r": d["eps_l_opt"], "a_l": d["eps_r_opt"]}

    with plt.style.context("dark_background"), plt.rc_context({
            "font.size": 12, "axes.titlesize": 14, "axes.labelsize": 12}):
        fig, ax = plt.subplots(figsize=(11, 5.8))
        xticks, xlabels = [], []
        for g, off, key, title, eps_sym in groups:
            x = off + np.arange(len(g["db"]))
            ax.bar(x, g["db"] - floor, bottom=floor, width=0.62, color=COLORS[key],
                   alpha=0.85, edgecolor="white", linewidth=0.4, zorder=3)
            i0 = g["ref"]["i0"]
            ax.bar(x[i0], g["db"][i0] - floor, bottom=floor, width=0.62,
                   color="#FFD54F", edgecolor="white", linewidth=0.6, zorder=4)
            ax.plot([off + (len(x) - 1) / 2.0] * 2, [floor, 0], color="white",
                    ls=":", lw=0.8, alpha=0.5, zorder=2)          # eps = 45 deg, delta = 0
            xr = off + _index_of(opt[key], g["eps"])
            ax.plot([xr, xr], [floor, 0], color="#FFD54F", ls="--", lw=1.4, zorder=5)
            ax.text(off + (len(x) - 1) / 2.0, 1.2,
                    f"{title}\nnull at {eps_sym} = {opt[key]:.2f}$^\\circ$   "
                    f"(min {g['db'][i0]:.1f} dB)",
                    ha="center", va="bottom", fontsize=11, color=COLORS[key])
            xticks += list(x)
            xlabels += [f"{b}\n{e:.0f}°" for b, e in zip(g["band"], g["eps"])]

        ax.set_xticks(xticks)
        ax.set_xticklabels(xlabels, fontsize=9.5)
        ax.set_xlim(-0.8, n1 + gap + len(p2["db"]) - 0.2)
        ax.set_ylim(floor, 0)
        ax.yaxis.set_major_locator(MultipleLocator(10))
        ax.yaxis.set_minor_locator(MultipleLocator(2))
        ax.grid(True, which="major", axis="y", alpha=0.35)
        ax.grid(True, which="minor", axis="y", alpha=0.12)
        ax.set_ylabel("Crosstalk level (dB re wanted signal)")
        sub = title_name + (f"\n{description}" if description and title_name else description or "")
        ax.set_title("MEROLEMEZ crosstalk vs. component angle (level-recorder view)"
                     + (f"\n{sub}" if sub else ""), pad=46)
        fig.text(0.5, 0.005,
                 "tick labels: band number (top) and direction of modulation from MEROLEMEZ Table 2 (bottom);  "
                 "yellow bar = lowest band,  dashed line = refined null",
                 ha="center", va="bottom", fontsize=9.5, color="#BBBBBB")
        fig.tight_layout(rect=[0, 0.03, 1, 1])
    return fig


def make_vector_figure(comp):
    """Vector diagrams after Fig. 6 of the article plus the resulting axis cross."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Arc

    d = comp["derived"]
    rec_c, cart_c = "#FFD54F", "#4FC3F7"

    def arrow(ax, ang, label, color, ls="-", ln=1.0, off=1.12):
        t = np.radians(ang)
        ax.annotate("", xy=(ln * np.cos(t), ln * np.sin(t)), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=2.2, ls=ls))
        ax.text(off * ln * np.cos(t), off * ln * np.sin(t), label, color=color,
                ha="center", va="center", fontsize=11, fontweight="bold")

    def arc(ax, a0, a1, r, label, color="white", below=None):
        ax.add_patch(Arc((0, 0), 2 * r, 2 * r, theta1=a0, theta2=a1, color=color, lw=1.2))
        if below is not None:                      # label under the surface line
            ax.text(below, -0.06, label, color=color, ha="center", va="top", fontsize=10.5)
            return
        m = np.radians((a0 + a1) / 2)
        ax.text((r + 0.13) * np.cos(m), (r + 0.13) * np.sin(m), label, color=color,
                ha="center", va="center", fontsize=10,
                bbox=dict(fc="black", ec="none", pad=1.5))

    def base(ax, title):
        ax.plot([-1.35, 1.35], [0, 0], color="#888888", lw=1.2)     # record surface
        ax.plot([0, 0], [0, 1.2], color="#666666", lw=0.8, ls=":")  # perpendicular
        ax.set_xlim(-1.5, 1.5)
        ax.set_ylim(-0.3, 1.32)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=11)

    with plt.style.context("dark_background"):
        fig, axs = plt.subplots(1, 3, figsize=(13, 4.0))

        ax = axs[0]
        base(ax, r"a$_r$ null: right transducer $\perp$ left-wall modulation")
        arrow(ax, d["eps_l_opt"], "P$_l$ opt", rec_c)
        arrow(ax, 180 - d["eps_Ar"], "W$_r$", cart_c)
        arc(ax, 0, d["eps_l_opt"], 0.45, f"ε$_l$ opt = {d['eps_l_opt']:.1f}°", rec_c, below=0.6)
        arc(ax, 180 - d["eps_Ar"], 180, 0.45, f"ε$_{{Ar}}$ = {d['eps_Ar']:.1f}°", cart_c, below=-0.6)

        ax = axs[1]
        base(ax, r"a$_l$ null: left transducer $\perp$ right-wall modulation")
        arrow(ax, 180 - d["eps_r_opt"], "P$_r$ opt", rec_c)
        arrow(ax, d["eps_Al"], "W$_l$", cart_c)
        arc(ax, 180 - d["eps_r_opt"], 180, 0.45, f"ε$_r$ opt = {d['eps_r_opt']:.1f}°", rec_c, below=-0.6)
        arc(ax, 0, d["eps_Al"], 0.45, f"ε$_{{Al}}$ = {d['eps_Al']:.1f}°", cart_c, below=0.6)

        ax = axs[2]
        base(ax, "Resulting cartridge axis cross")
        arrow(ax, 45, "", "#777777", ls="--", ln=0.95)
        arrow(ax, 135, "", "#777777", ls="--", ln=0.95)
        arrow(ax, d["eps_Al"], "W$_l$", cart_c)
        arrow(ax, 180 - d["eps_Ar"], "W$_r$", cart_c)
        arc(ax, d["eps_Al"], 180 - d["eps_Ar"], 0.62,
            f"α$_A$ = {d['alpha_A']:.1f}°", "white")
        bis = 90 + d["tilt"]
        t = np.radians(bis)
        ax.plot([0, 1.15 * np.cos(t)], [0, 1.15 * np.sin(t)], color="white", ls="-.", lw=1)
        ax.text(0, -0.06, f"tilt δ$_A$ = {d['tilt']:+.2f}°   (dashed grey = nominal 45°/135°)",
                ha="center", va="top", fontsize=9.5, color="#BBBBBB")
        fig.tight_layout()
    return fig
