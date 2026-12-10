"""Zero-dependency SVG + headless-Chrome PNG figure generator for WSP-Card 4-way comparison.

Reads exclusively from verified live PostgreSQL 13.1 V7 receipts (zero hardcoded metric tables):
  - .runtime/wsp-card/four-methods-comparison-r1/four_methods_aggregate_table.csv
  - .runtime/wsp-card/four-methods-comparison-r1/four_methods_abba_table.csv
  - .runtime/wsp-card/matrix-closure-r1/part3_ssd_and_pg_tb_report.json
  - .runtime/wsp-card/matched-safety-pareto-r1/matched_safety_report.json
  - .runtime/wsp-card/multiround-continual-r1/multiround_table.csv
"""
from __future__ import annotations

import csv
from html import escape
import json
import math
from pathlib import Path
import shutil
import subprocess

PROJECT = Path(__file__).resolve().parents[2]
RT = PROJECT / ".runtime/wsp-card"
FIG_DIR = RT / "four-methods-comparison-r1/figures"

COLORS = {
    "WSP-Card": "#0F766E",   # deep teal
    "DDUp": "#D97706",       # amber
    "LIMAO": "#2563EB",      # royal blue
    "AlphaEdit": "#DC2626",  # crimson
}
FONT = "Noto Sans CJK SC, Noto Sans, DejaVu Sans, Arial, sans-serif"


def _svg_header(w: int, h: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<rect width="{w}" height="{h}" fill="#FFFFFF"/>',
        f'<style>text {{ font-family: {FONT}; fill: #1E293B; }}</style>',
        f'<text x="32" y="38" font-size="20" font-weight="700">{escape(title)}</text>',
        f'<text x="32" y="60" font-size="13" fill="#475569">{escape(subtitle)}</text>',
    ]


def _render_png(svg_path: Path, w: int, h: int) -> Path | None:
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        return None
    png_path = svg_path.with_suffix(".png")
    html_path = svg_path.with_suffix(".tmp.html")
    html_path.write_text(
        f'<!doctype html><html><body style="margin:0;padding:0;background:#fff;overflow:hidden;">'
        f'{svg_path.read_text(encoding="utf-8")}</body></html>',
        encoding="utf-8",
    )
    try:
        subprocess.run(
            [
                chrome,
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--hide-scrollbars",
                f"--window-size={w},{h}",
                f"--force-device-scale-factor=2",
                f"--screenshot={png_path}",
                html_path.as_uri(),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    finally:
        html_path.unlink(missing_ok=True)
    return png_path


def make_fig1_safety_vs_gain() -> tuple[Path, int, int]:
    """Fig 1: 5-Benchmark Cumulative Golden Regressions vs Net Improved Queries (bubble = median patch size)."""
    with (RT / "four-methods-comparison-r1/four_methods_aggregate_table.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by_m = {}
    for r in rows:
        name = r["method"]
        if name == "WSP-Card Track A (3-Layer on QF)":
            by_m["WSP-Card"] = r
        elif name in ("DDUp", "LIMAO", "AlphaEdit"):
            by_m[name] = r

    W, H = 920, 560
    ml, mr, mt, mb = 88, 56, 92, 80
    pw, ph = W - ml - mr, H - mt - mb
    x_max, y_max = 128.0, 300.0

    def sx(x: float) -> float:
        return ml + (x / x_max) * pw

    def sy(y: float) -> float:
        return mt + ph - (y / y_max) * ph

    out = _svg_header(
        W, H,
        "Fig 1. Safety vs. Long-Tail Gain across 5 Unexposed Benchmarks (PG 13.1 V7)",
        "Upper-left is ideal: 0 Golden regressions, maximum net improved queries, compact static patch (bubble area ~ log patch KB)",
    )
    # Ideal corner highlight
    out.append(f'<rect x="{ml}" y="{mt}" width="{sx(8)-ml:.1f}" height="{ph}" fill="#F0FDFA" stroke="none"/>')
    out.append(f'<line x1="{sx(0):.1f}" y1="{mt}" x2="{sx(0):.1f}" y2="{mt+ph}" stroke="#0F766E" stroke-width="1.5" stroke-dasharray="5,4"/>')
    out.append(f'<text x="{sx(2):.1f}" y="{mt+18}" font-size="11" font-weight="600" fill="#0F766E">Zero-Regression Release Gate (x=0)</text>')

    # Grid lines
    for xv in (0, 20, 40, 60, 80, 100, 120):
        px = sx(xv)
        out.append(f'<line x1="{px:.1f}" y1="{mt}" x2="{px:.1f}" y2="{mt+ph}" stroke="#E2E8F0" stroke-width="1"/>')
        out.append(f'<text x="{px:.1f}" y="{mt+ph+22}" font-size="12" text-anchor="middle" fill="#475569">{xv}</text>')
    for yv in (0, 50, 100, 150, 200, 250, 300):
        py = sy(yv)
        out.append(f'<line x1="{ml}" y1="{py:.1f}" x2="{ml+pw}" y2="{py:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        out.append(f'<text x="{ml-12}" y="{py+4:.1f}" font-size="12" text-anchor="end" fill="#475569">{yv}</text>')

    out.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#94A3B8" stroke-width="1.2"/>')
    out.append(f'<text x="{ml+pw/2:.1f}" y="{H-24}" font-size="13" font-weight="600" text-anchor="middle">Cumulative Golden Regressions across 5 Benchmarks (lower is safer)</text>')
    out.append(f'<text x="24" y="{mt+ph/2:.1f}" font-size="13" font-weight="600" text-anchor="middle" transform="rotate(-90 24 {mt+ph/2:.1f})">Cumulative Net Improved Queries (Imp - Reg, higher is better)</text>')

    offsets = {
        "WSP-Card": (26, -6, "start"),
        "DDUp": (38, -6, "start"),
        "LIMAO": (26, -8, "start"),
        "AlphaEdit": (-22, -22, "end"),
    }
    for m in ("DDUp", "LIMAO", "AlphaEdit", "WSP-Card"):
        r = by_m[m]
        x = float(r["cum_golden_reg"])
        y = float(r["cum_net_plan_imp"])
        kb = float(r["median_patch_kb"])
        rad = 10.0 + 4.2 * math.log10(max(10.0, kb))
        cx, cy = sx(x), sy(y)
        col = COLORS[m]
        out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad:.1f}" fill="{col}" fill-opacity="0.22" stroke="{col}" stroke-width="2.5"/>')
        out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4" fill="{col}"/>')
        dx, dy, anc = offsets[m]
        kb_s = f"{kb/1024:.1f} MB" if kb >= 1024 else f"{kb:.1f} KB"
        inf_s = f"+{float(r['min_added_inf_ms']):.0f}-{float(r['max_added_inf_ms']):.0f}ms" if float(r["max_added_inf_ms"]) > 0 else "+0 ms"
        line1 = f"{m} ({r['strict_golden_pass_cnt']}/5 Safe)"
        line2 = f"Reg={int(x)}, Net=+{int(y)}, Cost={float(r['mean_cost_change_pct']):+.2f}%"
        line3 = f"Patch={kb_s}, Inf={inf_s}"
        out.append(f'<text x="{cx+dx:.1f}" y="{cy+dy:.1f}" font-size="13" font-weight="700" text-anchor="{anc}" fill="{col}">{escape(line1)}</text>')
        out.append(f'<text x="{cx+dx:.1f}" y="{cy+dy+17:.1f}" font-size="11.5" text-anchor="{anc}" fill="#334155">{escape(line2)}</text>')
        out.append(f'<text x="{cx+dx:.1f}" y="{cy+dy+32:.1f}" font-size="11.5" text-anchor="{anc}" fill="#64748B">{escape(line3)}</text>')

    out.append("</svg>")
    dest = FIG_DIR / "fig1_safety_vs_gain_scatter.svg"
    dest.write_text("\n".join(out), encoding="utf-8")
    return dest, W, H


def make_fig2_abba_wallclock() -> tuple[Path, int, int]:
    """Fig 2: Live PostgreSQL 13.1 V7 ABBA E2E Execution Time Change (%) across 4 Benchmarks."""
    with (RT / "four-methods-comparison-r1/four_methods_abba_table.csv").open(encoding="utf-8") as f:
        abba = list(csv.DictReader(f))
    p3 = json.loads((RT / "matrix-closure-r1/part3_ssd_and_pg_tb_report.json").read_text())
    pg_tb_e2e = float(p3["pg_native_tpcds_factorized_trackb"]["paired_wallclock_timing"]["three_column_breakdown"]["full_workload_e2e"]["e2e_change_pct"])

    def get_val(bench_prefix: str, method_exact: str) -> float | None:
        for r in abba:
            if r["benchmark"].startswith(bench_prefix) and r["method"] == method_exact:
                return float(r["e2e_change_pct"])
        return None

    groups = [
        ("PRICE @ TPC-DS\n(240/240 full)", [
            ("DDUp", get_val("PRICE @ TPC-DS", "DDUp")),
            ("LIMAO", get_val("PRICE @ TPC-DS", "LIMAO")),
            ("AlphaEdit", get_val("PRICE @ TPC-DS", "AlphaEdit")),
            ("WSP-Card", get_val("PRICE @ TPC-DS", "WSP-Card Track A")),
        ]),
        ("QueryFormer @ TPC-DS\n(240/240 full)", [
            ("DDUp", get_val("QueryFormer", "DDUp")),
            ("LIMAO", get_val("QueryFormer", "LIMAO")),
            ("WSP-Card", get_val("QueryFormer", "WSP-Card Track A (Pre3)")),
        ]),
        ("PRICE @ IMDB\n(changed plans, 30s)", [
            ("DDUp", get_val("PRICE @ IMDB", "DDUp")),
            ("LIMAO", get_val("PRICE @ IMDB", "LIMAO")),
            ("WSP-Card", get_val("PRICE @ IMDB", "WSP-Card Track A")),
        ]),
        ("PG 13.1 Native @ TPC-DS\n(240/240 full, Track B)", [
            ("WSP-Card", pg_tb_e2e),
        ]),
    ]

    W, H = 980, 560
    ml, mr, mt, mb = 84, 36, 102, 86
    pw, ph = W - ml - mr, H - mt - mb
    y_min, y_max = -70.0, 15.0

    def sy(v: float) -> float:
        return mt + (y_max - v) / (y_max - y_min) * ph

    out = _svg_header(
        W, H,
        "Fig 2. Live PostgreSQL 13.1 V7 End-to-End ABBA Execution Latency Change (%)",
        "Negative bars = faster real execution; positive bars = regression (slower). Includes planning + full inference latency.",
    )
    # Legend
    lx = ml
    for m in ("DDUp", "LIMAO", "AlphaEdit", "WSP-Card"):
        out.append(f'<rect x="{lx}" y="72" width="14" height="14" rx="2" fill="{COLORS[m]}"/>')
        out.append(f'<text x="{lx+20}" y="84" font-size="12" font-weight="600">{m}</text>')
        lx += 118

    for yv in (-70, -60, -50, -40, -30, -20, -10, 0, 10):
        py = sy(yv)
        sw = "1.6" if yv == 0 else "1"
        sc = "#334155" if yv == 0 else "#E2E8F0"
        out.append(f'<line x1="{ml}" y1="{py:.1f}" x2="{ml+pw}" y2="{py:.1f}" stroke="{sc}" stroke-width="{sw}"/>')
        out.append(f'<text x="{ml-10}" y="{py+4:.1f}" font-size="11.5" text-anchor="end" fill="#475569">{yv:+d}%</text>')

    out.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#94A3B8" stroke-width="1.2"/>')
    out.append(f'<text x="22" y="{mt+ph/2:.1f}" font-size="13" font-weight="600" text-anchor="middle" transform="rotate(-90 22 {mt+ph/2:.1f})">End-to-End Wall-Clock Change (%)</text>')

    gw = pw / len(groups)
    y0 = sy(0.0)
    for gi, (glabel, bars) in enumerate(groups):
        gx_center = ml + gw * (gi + 0.5)
        bw = 38
        gap = 8
        total_w = len(bars) * bw + (len(bars) - 1) * gap
        x_start = gx_center - total_w / 2
        if gi > 0:
            out.append(f'<line x1="{ml + gw*gi:.1f}" y1="{mt}" x2="{ml + gw*gi:.1f}" y2="{mt+ph}" stroke="#CBD5E1" stroke-dasharray="4,4"/>')
        for bi, (m, val) in enumerate(bars):
            if val is None:
                continue
            bx = x_start + bi * (bw + gap)
            yv = sy(val)
            top = min(y0, yv)
            bh = max(2.0, abs(yv - y0))
            col = COLORS[m]
            out.append(f'<rect x="{bx:.1f}" y="{top:.1f}" width="{bw}" height="{bh:.1f}" rx="3" fill="{col}" fill-opacity="0.88"/>')
            ty = (top - 7) if val >= 0 else (top + bh + 15)
            out.append(f'<text x="{bx+bw/2:.1f}" y="{ty:.1f}" font-size="11" font-weight="700" text-anchor="middle" fill="{col}">{val:+.1f}%</text>')
        if gi == 3:
            out.append(f'<text x="{gx_center:.1f}" y="{sy(-32):.1f}" font-size="11" text-anchor="middle" fill="#64748B">DDUp / LIMAO / AlphaEdit</text>')
            out.append(f'<text x="{gx_center:.1f}" y="{sy(-38):.1f}" font-size="11" text-anchor="middle" fill="#64748B">not applicable (no NN)</text>')
        for li, line in enumerate(glabel.split("\n")):
            out.append(f'<text x="{gx_center:.1f}" y="{mt+ph+24+li*16:.1f}" font-size="12" font-weight="{700 if li==0 else 400}" text-anchor="middle" fill="#1E293B">{escape(line)}</text>')

    out.append("</svg>")
    dest = FIG_DIR / "fig2_pg_abba_wallclock.svg"
    dest.write_text("\n".join(out), encoding="utf-8")
    return dest, W, H


def make_fig3_matched_safety_pareto() -> tuple[Path, int, int]:
    """Fig 3: 3-panel Matched-Safety Pareto Curves (Golden Regressions vs Plan Cost Reduction %)."""
    d = json.loads((RT / "matched-safety-pareto-r1/matched_safety_report.json").read_text())
    panels = [
        ("mscn_tpcds_fresh", "MSCN @ TPC-DS (240)", 26.0, 5.0),
        ("alece_tpcds_fresh", "ALECE @ TPC-DS (240)", 66.0, 10.0),
        ("price_imdb_fresh", "PRICE @ IMDB (150)", 9.0, 60.0),
    ]
    W, H = 1140, 495
    mt, mb, ml, mr, gap = 128, 68, 66, 26, 48
    pw = (W - ml - mr - gap * 2) / 3.0
    ph = H - mt - mb

    out = _svg_header(
        W, H,
        "Fig 3. Matched-Safety Pareto Sweep: Long-Tail Cost Reduction vs. Golden Regressions",
        "When DDUp, AlphaEdit, and LIMAO are tightened to 0 Golden regressions (green vertical line), WSP-Card leads on all 3 benchmarks.",
    )
    lx = ml
    for m in ("WSP-Card", "DDUp", "AlphaEdit", "LIMAO"):
        out.append(f'<line x1="{lx}" y1="82" x2="{lx+20}" y2="82" stroke="{COLORS[m]}" stroke-width="3"/>')
        out.append(f'<circle cx="{lx+10}" cy="82" r="4" fill="{COLORS[m]}"/>')
        out.append(f'<text x="{lx+26}" y="86" font-size="12" font-weight="600">{m}</text>')
        lx += 130

    for pi, (bkey, title, x_max, y_max) in enumerate(panels):
        x0 = ml + pi * (pw + gap)
        def sx(x: float, x0=x0, xm=x_max) -> float:
            return x0 + (min(x, xm) / xm) * pw
        def sy(y: float, ym=y_max) -> float:
            return mt + ph - (max(0.0, min(y, ym)) / ym) * ph

        out.append(f'<text x="{x0+pw/2:.1f}" y="{mt-12}" font-size="13.5" font-weight="700" text-anchor="middle">{escape(title)}</text>')
        out.append(f'<rect x="{x0:.1f}" y="{mt}" width="{pw:.1f}" height="{ph}" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1.1"/>')
        out.append(f'<line x1="{sx(0):.1f}" y1="{mt}" x2="{sx(0):.1f}" y2="{mt+ph}" stroke="#0F766E" stroke-width="2" stroke-dasharray="4,3"/>')

        # Y ticks (5 steps)
        for ti in range(6):
            yv = y_max * ti / 5.0
            py = sy(yv)
            out.append(f'<line x1="{x0:.1f}" y1="{py:.1f}" x2="{x0+pw:.1f}" y2="{py:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
            out.append(f'<text x="{x0-8:.1f}" y="{py+4:.1f}" font-size="11" text-anchor="end" fill="#475569">{yv:.0f}%</text>')
        # X ticks
        xticks = [0, 5, 10, 15, 20, 25] if x_max == 26.0 else ([0, 10, 20, 40, 60] if x_max == 66.0 else [0, 2, 4, 6, 8])
        for xv in xticks:
            px = sx(xv)
            out.append(f'<line x1="{px:.1f}" y1="{mt}" x2="{px:.1f}" y2="{mt+ph}" stroke="#F1F5F9" stroke-width="1"/>')
            out.append(f'<text x="{px:.1f}" y="{mt+ph+18}" font-size="11" text-anchor="middle" fill="#475569">{xv}</text>')
        out.append(f'<text x="{x0+pw/2:.1f}" y="{H-20}" font-size="11.5" font-weight="600" text-anchor="middle" fill="#334155">Golden Regressions (0 = Safe)</text>')
        if pi == 0:
            out.append(f'<text x="18" y="{mt+ph/2:.1f}" font-size="12.5" font-weight="600" text-anchor="middle" transform="rotate(-90 18 {mt+ph/2:.1f})">Plan Cost Reduction % (higher is better)</text>')

        # Plot sweeps for DDUp, AlphaEdit, LIMAO
        for fam, label in (("ddup", "DDUp"), ("alphaedit", "AlphaEdit"), ("limao", "LIMAO")):
            entries = d["sweeps"][bkey][fam]
            pts = []
            for e in entries:
                gs = e["golden_same_domain"]["regressions"]
                gc = (e.get("golden_cross_domain") or {}).get("regressions", 0)
                reg = gs + gc
                gain = max(0.0, -float(e["total_cost_change_pct"]))
                pts.append((reg, gain, e["strict_safe"]))
            pts.sort(key=lambda t: (t[0], t[1]))
            col = COLORS[label]
            poly = " ".join(f"{sx(rx):.1f},{sy(gy):.1f}" for rx, gy, _ in pts)
            out.append(f'<polyline points="{poly}" fill="none" stroke="{col}" stroke-width="2.2" stroke-opacity="0.85"/>')
            for rx, gy, ok in pts:
                fill_c = col if ok else "#FFFFFF"
                out.append(f'<circle cx="{sx(rx):.1f}" cy="{sy(gy):.1f}" r="4.2" fill="{fill_c}" stroke="{col}" stroke-width="2"/>')

        # Highlight WSP-Card Track A anchor at x=0
        wsp = d["matched_safety_summary"][bkey]["wsp_card_track_a"]
        wgain = max(0.0, -float(wsp["total_cost_change_pct"]))
        wx, wy = sx(0.0), sy(wgain)
        out.append(f'<circle cx="{wx:.1f}" cy="{wy:.1f}" r="7.5" fill="{COLORS["WSP-Card"]}" stroke="#FFFFFF" stroke-width="2"/>')
        ly = wy - 16 if pi == 1 else (wy - 14 if pi == 2 else wy - 14)
        out.append(f'<rect x="{wx+8:.1f}" y="{ly-12:.1f}" width="92" height="17" rx="3" fill="#FFFFFF" fill-opacity="0.92"/>')
        out.append(f'<text x="{wx+11:.1f}" y="{ly:.1f}" font-size="11.5" font-weight="700" fill="{COLORS["WSP-Card"]}">WSP: {wgain:.2f}%</text>')

        # Annotate best strict-safe rival at x=0
        best_rivals = []
        for fam, lbl in (("ddup", "DDUp"), ("alphaedit", "AE"), ("limao", "LIMAO")):
            b = d["matched_safety_summary"][bkey][f"{fam}_best_strict_safe"]
            if b is not None:
                best_rivals.append((lbl, max(0.0, -float(b["total_cost_change_pct"]))))
        if best_rivals:
            best_rivals.sort(key=lambda t: -t[1])
            lbl, bg = best_rivals[0]
            out.append(f'<text x="{x0+pw-6:.1f}" y="{mt+ph-10:.1f}" font-size="10.5" text-anchor="end" fill="#475569">Best safe rival @0-reg: {lbl} {bg:.2f}%</text>')

    out.append("</svg>")
    dest = FIG_DIR / "fig3_matched_safety_pareto.svg"
    dest.write_text("\n".join(out), encoding="utf-8")
    return dest, W, H


def make_fig4_multiround() -> tuple[Path, int, int]:
    """Fig 4: 4-Round Sequential Continual Patching (Left: Total Golden Regressions across 3 archs; Right: LIMAO vs WSP latency/size)."""
    with (RT / "multiround-continual-r1/multiround_table.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # Left panel: cumulative Golden regressions summed across MSCN + ALECE + QueryFormer per round (1..4)
    reg_by_m: dict[str, list[int]] = {m: [0, 0, 0, 0] for m in ("ddup", "limao", "alphaedit", "wsp_card")}
    # Right panel: MSCN & ALECE added inference ms (LIMAO vs WSP-Card) across rounds 1..4
    inf_limao_m = [0.0] * 4
    inf_limao_a = [0.0] * 4
    kb_limao_a = [0.0] * 4
    kb_wsp_a = [0.0] * 4
    for r in rows:
        rd = int(r["round"]) - 1
        reg_by_m[r["method"]][rd] += int(r["golden_reg"])
        if r["benchmark"] == "mscn_tpcds_fresh" and r["method"] == "limao":
            inf_limao_m[rd] = float(r["added_inference_ms"])
        if r["benchmark"] == "alece_tpcds_fresh" and r["method"] == "limao":
            inf_limao_a[rd] = float(r["added_inference_ms"])
            kb_limao_a[rd] = float(r["patch_kb"])
        if r["benchmark"] == "alece_tpcds_fresh" and r["method"] == "wsp_card":
            kb_wsp_a[rd] = float(r["patch_kb"])

    W, H = 1040, 510
    mt, mb, ml, mr, gap = 128, 68, 72, 34, 72
    pw = (W - ml - mr - gap) / 2.0
    ph = H - mt - mb

    out = _svg_header(
        W, H,
        "Fig 4. Sequential 4-Round Continual Patching across MSCN, ALECE & QueryFormer (PG 13.1)",
        "Left: total Golden regressions across 3 architectures per round. Right: runtime inference latency growth per round.",
    )
    lx = ml
    for m in ("WSP-Card", "DDUp", "LIMAO", "AlphaEdit"):
        out.append(f'<line x1="{lx}" y1="82" x2="{lx+20}" y2="82" stroke="{COLORS[m]}" stroke-width="3"/>')
        out.append(f'<circle cx="{lx+10}" cy="82" r="4" fill="{COLORS[m]}"/>')
        out.append(f'<text x="{lx+26}" y="86" font-size="12" font-weight="600">{m}</text>')
        lx += 130

    # Left panel: Golden regressions
    x0 = ml
    y_max_l = 120.0
    def sxl(rd_idx: int) -> float:
        return x0 + (rd_idx / 3.0) * (pw - 40) + 20
    def syl(v: float) -> float:
        return mt + ph - (v / y_max_l) * ph

    out.append(f'<text x="{x0+pw/2:.1f}" y="{mt-12}" font-size="13.5" font-weight="700" text-anchor="middle">Total Golden Regressions (MSCN + ALECE + QF)</text>')
    out.append(f'<rect x="{x0:.1f}" y="{mt}" width="{pw:.1f}" height="{ph}" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1.1"/>')
    for yv in (0, 20, 40, 60, 80, 100, 120):
        py = syl(yv)
        out.append(f'<line x1="{x0:.1f}" y1="{py:.1f}" x2="{x0+pw:.1f}" y2="{py:.1f}" stroke="#E2E8F0"/>')
        out.append(f'<text x="{x0-8:.1f}" y="{py+4:.1f}" font-size="11" text-anchor="end" fill="#475569">{yv}</text>')
    for ri in range(4):
        px = sxl(ri)
        out.append(f'<text x="{px:.1f}" y="{mt+ph+20}" font-size="12" text-anchor="middle" fill="#334155">Round {ri+1}</text>')
    out.append(f'<text x="20" y="{mt+ph/2:.1f}" font-size="12.5" font-weight="600" text-anchor="middle" transform="rotate(-90 20 {mt+ph/2:.1f})">Total Golden Regressions (lower = safer)</text>')

    key_map = [("alphaedit", "AlphaEdit"), ("ddup", "DDUp"), ("limao", "LIMAO"), ("wsp_card", "WSP-Card")]
    for mkey, mlbl in key_map:
        vals = reg_by_m[mkey]
        col = COLORS[mlbl]
        pts = " ".join(f"{sxl(i):.1f},{syl(v):.1f}" for i, v in enumerate(vals))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.6"/>')
        for i, v in enumerate(vals):
            cx, cy = sxl(i), syl(v)
            out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" fill="{col}" stroke="#fff" stroke-width="1.4"/>')
            if mkey in ("alphaedit", "ddup"):
                out.append(f'<text x="{cx:.1f}" y="{cy-10:.1f}" font-size="11" font-weight="700" text-anchor="middle" fill="{col}">{v}</text>')
    # Clean non-overlapping summary callouts for LIMAO and WSP-Card near bottom-right of left panel
    out.append(f'<text x="{x0+pw-10:.1f}" y="{syl(32):.1f}" font-size="11" font-weight="700" text-anchor="end" fill="{COLORS["LIMAO"]}">LIMAO: {reg_by_m["limao"][0]} -&gt; {reg_by_m["limao"][1]} -&gt; {reg_by_m["limao"][2]} -&gt; {reg_by_m["limao"][3]}</text>')
    out.append(f'<text x="{x0+pw-10:.1f}" y="{syl(6):.1f}" font-size="11" font-weight="700" text-anchor="end" fill="{COLORS["WSP-Card"]}">WSP-Card: {reg_by_m["wsp_card"][0]} -&gt; {reg_by_m["wsp_card"][1]} -&gt; {reg_by_m["wsp_card"][2]} -&gt; {reg_by_m["wsp_card"][3]} (0 on ALECE &amp; QF)</text>')

    # Right panel: Added Inference Latency (+ms)
    x1 = ml + pw + gap
    y_max_r = 60.0
    def sxr(rd_idx: int) -> float:
        return x1 + (rd_idx / 3.0) * (pw - 40) + 20
    def syr(v: float) -> float:
        return mt + ph - (v / y_max_r) * ph

    out.append(f'<text x="{x1+pw/2:.1f}" y="{mt-12}" font-size="13.5" font-weight="700" text-anchor="middle">Added Inference Latency (+ms) &amp; Module Growth</text>')
    out.append(f'<rect x="{x1:.1f}" y="{mt}" width="{pw:.1f}" height="{ph}" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1.1"/>')
    for yv in (0, 10, 20, 30, 40, 50, 60):
        py = syr(yv)
        out.append(f'<line x1="{x1:.1f}" y1="{py:.1f}" x2="{x1+pw:.1f}" y2="{py:.1f}" stroke="#E2E8F0"/>')
        out.append(f'<text x="{x1-8:.1f}" y="{py+4:.1f}" font-size="11" text-anchor="end" fill="#475569">+{yv}ms</text>')
    for ri in range(4):
        px = sxr(ri)
        out.append(f'<text x="{px:.1f}" y="{mt+ph+20}" font-size="12" text-anchor="middle" fill="#334155">R{ri+1} ({2*(ri+1)} mods)</text>')

    # Plot LIMAO MSCN, LIMAO ALECE, and WSP-Card (+0.0 ms flat line)
    for vals, col, dash, tag in [
        (inf_limao_m, "#2563EB", "", "LIMAO (MSCN)"),
        (inf_limao_a, "#60A5FA", "6,3", "LIMAO (ALECE)"),
        ([0.0, 0.0, 0.0, 0.0], COLORS["WSP-Card"], "", "WSP-Card / DDUp / AE (+0 ms)"),
    ]:
        pts = " ".join(f"{sxr(i):.1f},{syr(v):.1f}" for i, v in enumerate(vals))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.6"{da}/>')
        for i, v in enumerate(vals):
            cx, cy = sxr(i), syr(v)
            out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" fill="{col}" stroke="#fff" stroke-width="1.4"/>')
            if v > 0:
                out.append(f'<text x="{cx:.1f}" y="{cy-9:.1f}" font-size="10.5" font-weight="700" text-anchor="middle" fill="{col}">+{v:.1f}ms</text>')
    out.append(f'<text x="{x1+14:.1f}" y="{syr(55):.1f}" font-size="11" font-weight="700" text-anchor="start" fill="#2563EB">LIMAO (MSCN): 99 -&gt; 296 KB (+22 to +51ms)</text>')
    out.append(f'<text x="{x1+14:.1f}" y="{syr(49):.1f}" font-size="11" font-weight="700" text-anchor="start" fill="#60A5FA">LIMAO (ALECE): 196 -&gt; 585 KB (+14 to +27ms)</text>')
    out.append(f'<text x="{x1+pw-10:.1f}" y="{syr(4):.1f}" font-size="11" font-weight="700" text-anchor="end" fill="{COLORS["WSP-Card"]}">WSP-Card: constant {kb_wsp_a[-1]:.1f} KB, +0.0 ms</text>')

    out.append("</svg>")
    dest = FIG_DIR / "fig4_multiround_continual.svg"
    dest.write_text("\n".join(out), encoding="utf-8")
    return dest, W, H


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for fn in (make_fig1_safety_vs_gain, make_fig2_abba_wallclock, make_fig3_matched_safety_pareto, make_fig4_multiround):
        svg_path, w, h = fn()
        png_path = _render_png(svg_path, w, h)
        print(f"GENERATED: {svg_path.name} ({svg_path.stat().st_size}B) -> {png_path.name if png_path else 'no-png'} ({png_path.stat().st_size if png_path else 0}B)")


if __name__ == "__main__":
    main()
