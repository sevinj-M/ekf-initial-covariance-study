"""Build the paper's figures and table bodies from the full-grid summary CSV.

Needs pandas, numpy and reportlab. Run from anywhere:  python make_figures.py [--tables]
"""
import sys
from ast import literal_eval
from pathlib import Path

import numpy as np
import pandas as pd
from reportlab.lib.colors import HexColor
from reportlab.pdfgen import canvas

HERE = Path(__file__).resolve().parent
RUN = "2026-07-20_12-31-02"
CSV = HERE.parent / "Controlled_Back_and_forth_KF/src/grid_e_vs_c_results" / RUN / f"{RUN}_summary.csv"
FIG = HERE / "figures"
LEVELS = [-0.5, 0.0, 0.5, 2.0]
INK, MUTED, GRID = HexColor("#222222"), HexColor("#666666"), HexColor("#e4e4e4")
RED = HexColor("#dc3c3d")
SHADE = dict(zip(LEVELS, map(HexColor, ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])))
RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

s = pd.read_csv(CSV)
E = s["e"].map(literal_eval)
s["eX"], s["eS"], s["er"] = E.str[0], E.str[1], E.str[2]
best = s.loc[s.groupby("combo")["RMSE"].idxmin()].sort_values(["eX", "eS", "er"])
worst = s.groupby("combo")["RMSE"].max()
C = np.sort(s["c"].unique())


def lab(v):
    return f"{v:+g}".replace("-", "\u2212") if v else "0"


def text(cv, x, y, t, size=8, color=INK, anchor="l", bold=False):
    cv.setFillColor(color)
    cv.setFont("Helvetica-Bold" if bold else "Helvetica", size)
    {"l": cv.drawString, "c": cv.drawCentredString, "r": cv.drawRightString}[anchor](x, y, t)


def power(cv, x, y, k, anchor="c", size=7):
    """Draw 10^k with a raised exponent."""
    exp = str(k).replace("-", "\u2212")
    w1, w2 = cv.stringWidth("10", "Helvetica", size), cv.stringWidth(exp, "Helvetica", size - 2)
    x0 = x - (w1 + w2) / 2 if anchor == "c" else x - w1 - w2
    text(cv, x0, y, "10", size, MUTED)
    text(cv, x0 + w1, y + 2.6, exp, size - 2, MUTED)


def vtext(cv, x, y, t, size=8):
    cv.saveState(); cv.translate(x, y); cv.rotate(90)
    text(cv, 0, 0, t, size, anchor="c"); cv.restoreState()


def fig_rmse_vs_c():
    W, H, pw, ph = 460, 372, 190, 130
    cv = canvas.Canvas(str(FIG / "rmse_vs_c.pdf"), pagesize=(W, H))
    lo, hi = -3.2, 1.0
    for i, eX in enumerate(LEVELS):
        ox, oy = 46 + (i % 2) * (pw + 18), 200 - (i // 2) * (ph + 32)
        X = lambda c: ox + (np.log10(c) + 7) / 14 * pw
        Y = lambda v: oy + (np.log10(v) - lo) / (hi - lo) * ph
        for k in range(-3, 2):
            y = Y(10.0**k); cv.setStrokeColor(GRID); cv.setLineWidth(.5); cv.line(ox, y, ox + pw, y)
            if i % 2 == 0: power(cv, ox - 4, y - 2.5, k, "r")
        for k in range(-6, 7, 3): power(cv, X(10.0**k), oy - 10, k)
        text(cv, ox, oy + ph + 5, f"Biomass error eX = {lab(eX)}", 8.5, bold=True)
        cv.setDash(4, 2); cv.setStrokeColor(RED); cv.setLineWidth(1.3)
        y = Y(s["ols_RMSE"].mean()); cv.line(ox, y, ox + pw, y); cv.setDash()
        for (eS, _), g in s[s.eX == eX].groupby(["eS", "er"]):
            g = g.sort_values("c"); p = cv.beginPath()
            for j, (c, v) in enumerate(zip(g.c, g.RMSE)): (p.lineTo if j else p.moveTo)(X(c), Y(v))
            cv.setStrokeColor(SHADE[eS]); cv.setLineWidth(1.2); cv.setLineJoin(1); cv.drawPath(p)
    text(cv, 46 + pw + 9, 14, "Initial covariance multiplier c", 8.5, anchor="c")
    vtext(cv, 12, 190, "Growth-rate RMSE (mL/h)", 8.5)
    x, y = 46, H - 12
    text(cv, x, y, "Substrate error eS:", 8); x += 78
    for v in LEVELS:
        cv.setStrokeColor(SHADE[v]); cv.setLineWidth(2.2); cv.line(x, y + 3, x + 16, y + 3)
        text(cv, x + 20, y, lab(v), 8); x += 50
    cv.setDash(4, 2); cv.setStrokeColor(RED); cv.setLineWidth(1.3); cv.line(x, y + 3, x + 18, y + 3); cv.setDash()
    text(cv, x + 22, y, "Batch NLS", 8); cv.save()


def fig_best():
    W, H, ox, oy, pw, ph = 460, 235, 46, 42, 402, 160
    cv = canvas.Canvas(str(FIG / "ekf_vs_nls.pdf"), pagesize=(W, H))
    lo, hi = -3.2, 1.0
    Y = lambda v: oy + (np.log10(v) - lo) / (hi - lo) * ph
    for k in range(-3, 2):
        cv.setStrokeColor(GRID); cv.setLineWidth(.5); cv.line(ox, Y(10.0**k), ox + pw, Y(10.0**k))
        power(cv, ox - 4, Y(10.0**k) - 2.5, k, "r")
    gw = pw / 4
    for i, eX in enumerate(LEVELS):
        if i:
            cv.setStrokeColor(MUTED); cv.setLineWidth(.5); cv.line(ox + i * gw, oy, ox + i * gw, oy + ph)
        text(cv, ox + (i + .5) * gw, oy - 24, f"eX = {lab(eX)}", 8.5, anchor="c")
        for j, eS in enumerate(LEVELS):
            text(cv, ox + i * gw + (j + .5) * gw / 4, oy - 11, lab(eS), 7, MUTED, "c")
            for k, er in enumerate(LEVELS):
                r = best[(best.eX == eX) & (best.eS == eS) & (best.er == er)].iloc[0]
                x = ox + i * gw + j * gw / 4 + (k + .8) * gw / 18.4
                cv.setStrokeColor(SHADE[eS]); cv.setLineWidth(1.1); cv.line(x, Y(r.RMSE), x, Y(worst[r.combo]))
                cv.setFillColor(SHADE[eS]); cv.setStrokeColor(HexColor("#ffffff")); cv.setLineWidth(.4)
                cv.circle(x, Y(r.RMSE), 2.5, stroke=1, fill=1)
    cv.setDash(4, 2); cv.setStrokeColor(RED); cv.setLineWidth(1.3)
    y = Y(s["ols_RMSE"].mean()); cv.line(ox, y, ox + pw, y); cv.setDash()
    text(cv, ox + pw / 2, 4, "Substrate error eS (upper labels), grouped by biomass error eX", 8, anchor="c")
    vtext(cv, 12, oy + ph / 2, "Growth-rate RMSE (mL/h)", 8.5)
    y = H - 14
    cv.setFillColor(SHADE[0.5]); cv.circle(ox + 4, y + 3, 2.8, stroke=0, fill=1); text(cv, ox + 11, y, "EKF at best c")
    cv.setStrokeColor(SHADE[0.5]); cv.setLineWidth(1.2); cv.line(ox + 82, y - 1, ox + 82, y + 8)
    text(cv, ox + 88, y, "Range up to the worst c")
    cv.setDash(4, 2); cv.setStrokeColor(RED); cv.line(ox + 200, y + 3, ox + 218, y + 3); cv.setDash()
    text(cv, ox + 223, y, "Batch NLS"); cv.save()


def shade(f):
    t = f * (len(RAMP) - 1); i = min(int(t), len(RAMP) - 2); t -= i
    a, b = (np.array([int(RAMP[j][k:k + 2], 16) for k in (1, 3, 5)]) for j in (i, i + 1))
    return HexColor("#%02x%02x%02x" % tuple(int(round(v)) for v in a + (b - a) * t))


def fig_heat():
    W, H, oy, ph = 460, 440, 50, 352
    cv = canvas.Canvas(str(FIG / "outcome_heatmaps.pdf"), pagesize=(W, H))
    ch, pw = ph / 64, 176
    for ox, col, title in ((74, "n_converged", "Converged"), (270, "n_diverged", "Diverged")):
        text(cv, ox, oy + ph + 6, title, 9, bold=True)
        for a, eX in enumerate(LEVELS):
            for b, eS in enumerate(LEVELS):
                for d, er in enumerate(LEVELS):
                    row = 16 * a + 4 * b + d; y = oy + ph - (row + 1) * ch
                    g = s[(s.eX == eX) & (s.eS == eS) & (s.er == er)].sort_values("c")
                    for j, (n, tot) in enumerate(zip(g[col], g.n)):
                        cv.setFillColor(shade(n / tot)); cv.rect(ox + j * pw / 30, y, pw / 30, ch, stroke=0, fill=1)
                if ox == 74: text(cv, ox - 4, oy + ph - (16 * a + 4 * b + 2) * ch - 2.5, lab(eS), 7, MUTED, "r")
        for q in range(17):
            cv.setStrokeColor(MUTED if q % 4 == 0 else GRID); cv.setLineWidth(.7 if q % 4 == 0 else .4)
            y = oy + ph - 4 * q * ch; cv.line(ox, y, ox + pw, y)
        cv.setStrokeColor(MUTED); cv.setLineWidth(.7); cv.rect(ox, oy, pw, ph, stroke=1, fill=0)
        for k in range(-6, 7, 3): power(cv, ox + pw / 60 + (k + 7) / 14 * pw * 29 / 30, oy - 11, k)
        text(cv, ox + pw / 2, oy - 24, "Covariance multiplier c", 8, anchor="c")
    for a, eX in enumerate(LEVELS): text(cv, 46, oy + ph - (16 * a + 8) * ch - 3, lab(eX), 8.5, anchor="r", bold=True)
    text(cv, 46, oy + ph + 6, "eX", 8.5, anchor="r", bold=True); text(cv, 70, oy + ph + 6, "eS", 7.5, MUTED, "r")
    for i in range(60):
        cv.setFillColor(shade(i / 59)); cv.rect(180 + i * 2, 6, 2.2, 8, stroke=0, fill=1)
    cv.setStrokeColor(MUTED); cv.setLineWidth(.4); cv.rect(180, 6, 120, 8, stroke=1, fill=0)
    text(cv, 175, 7, "0 of 30 runs", 7.5, anchor="r"); text(cv, 306, 7, "30 of 30 runs", 7.5); cv.save()


def tables():
    m = lambda v: f"${v:g}$"
    rows, prev = [], None
    for _, r in best.iterrows():
        if prev is not None and r.eX != prev: rows.append(r"\midrule")
        prev = r.eX
        k = int(np.floor(np.log10(r.c) + 1e-9)); a = r.c / 10.0**k
        cs = f"10^{{{k}}}" if abs(a - 1) < 5e-3 else rf"{a:.1f}\times 10^{{{k}}}"
        edge = r"\rlap{\,\textdagger}" if r.c in (C[0], C[-1]) else ""
        rows.append(f"{m(r.eX)} & {m(r.eS)} & {m(r.er)} & ${cs}${edge} & {r.RMSE:.4f} & {worst[r.combo]/r.RMSE:.2f} & "
                    f"{r.RMSE/r.ols_RMSE:.1f} & {r.n_converged} & {r.n_diverged} & {r.n_inconclusive} \\\\")
    (HERE / "table_all_configurations.tex").write_text("\n".join(rows) + "\n")
    p = best.pivot_table(index="eX", columns="eS", values="RMSE", aggfunc="median")
    (HERE / "table_median_rmse.tex").write_text("\n".join(
        f"{m(i)} & " + " & ".join(f"{v:.4f}" for v in row) + r" \\" for i, row in zip(p.index, p.values)) + "\n")


fig_rmse_vs_c(); fig_best(); fig_heat()
if "--tables" in sys.argv:  # bodies already pasted into main.tex
    tables()
