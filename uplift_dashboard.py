"""
Build a standalone HTML dashboard from Criteo uplift-model results.

Usage inside the notebook, after the evaluation cells have run:

    from uplift_dashboard import build_dashboard
    build_dashboard(
        outcome=OUTCOME, y_te=y_te, w_te=w_te,
        uplift=uplift_t, p_t=p_t, p_c=p_c,
        ate_rows={"visit": ate("visit"), "conversion": ate("conversion")},
        qini=(frac_m, q_m), qini_random=(frac_r, q_r),
        auuc_model=auuc(frac_m, q_m), auuc_random=auuc(frac_r, q_r),
        n_train=len(X_tr), n_total=len(df),
        out_path="uplift_dashboard.html",
    )

The result is one HTML file with no external dependencies. Open it locally,
or commit it to a GitHub Pages repo to get a shareable link.
"""

from __future__ import annotations

import datetime as _dt
import html as _html
import json as _json

import numpy as np
import pandas as pd

# Palette: validated reference instance (see dataviz/references/palette.md).
# Slot 1 blue = model, slot 2 orange = random baseline.
_TOKENS = {
    "light": {
        "surface": "#fcfcfb", "plane": "#f9f9f7",
        "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781",
        "grid": "#e1e0d9", "axis": "#c3c2b7", "border": "rgba(11,11,11,0.10)",
        "s1": "#2a78d6", "s2": "#eb6834",
        "pos": "#2a78d6", "neg": "#d03b3b", "mid": "#f0efec",
    },
    "dark": {
        "surface": "#1a1a19", "plane": "#0d0d0d",
        "ink": "#f0efec", "ink2": "#c3c2b7", "muted": "#898781",
        "grid": "#2c2c2a", "axis": "#383835", "border": "rgba(255,255,255,0.10)",
        "s1": "#3987e5", "s2": "#d95926",
        "pos": "#3987e5", "neg": "#d03b3b", "mid": "#383835",
    },
}


def _fmt(x, nd=0):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return f"{x:,.{nd}f}"


def _pct(x, nd=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return f"{100 * x:.{nd}f}%"


def _downsample(frac, q, n=400):
    idx = np.unique(np.linspace(0, len(frac) - 1, n).astype(int))
    return frac[idx], q[idx]


def _decile_table(y_te, w_te, uplift, n_bins=10):
    order = np.argsort(-uplift, kind="stable")
    binid = np.empty(len(uplift), dtype=int)
    binid[order] = np.arange(len(uplift)) * n_bins // len(uplift)

    d = pd.DataFrame({
        "bin": binid, "pred": uplift, "w": w_te,
        "yt": y_te * w_te, "yc": y_te * (1 - w_te),
    })
    g = d.groupby("bin")
    t = pd.DataFrame({"n": g.size(), "mean_pred": g["pred"].mean(), "n_t": g["w"].sum()})
    t["n_c"] = t["n"] - t["n_t"]
    t["treated_rate"] = g["yt"].sum() / t["n_t"]
    t["control_rate"] = g["yc"].sum() / t["n_c"]
    t["actual_uplift"] = t["treated_rate"] - t["control_rate"]
    t["incremental"] = g["yt"].sum() - g["yc"].sum() * (t["n_t"] / t["n_c"])
    return t.reset_index()


def _line_chart(series, width=720, height=340, pad=(48, 16, 44, 70)):
    """series: list of dicts {name, frac, q, color_role}."""
    pt, pr, pb, pl = pad
    iw, ih = width - pl - pr, height - pt - pb

    all_q = np.concatenate([s["q"] for s in series])
    ymin, ymax = min(0.0, float(all_q.min())), float(all_q.max())
    span = (ymax - ymin) or 1.0
    ymax += span * 0.08

    def X(f):
        return pl + f * iw

    def Y(v):
        return pt + ih - (v - ymin) / (ymax - ymin) * ih

    parts = []
    # gridlines + y ticks
    for i in range(5):
        v = ymin + (ymax - ymin) * i / 4
        y = Y(v)
        parts.append(
            f'<line x1="{pl}" y1="{y:.1f}" x2="{pl+iw}" y2="{y:.1f}" '
            f'stroke="var(--grid)" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pl-10}" y="{y+4:.1f}" text-anchor="end" class="tick">{_fmt(v)}</text>'
        )
    # x ticks
    for i in range(6):
        f = i / 5
        parts.append(
            f'<text x="{X(f):.1f}" y="{pt+ih+22}" text-anchor="middle" class="tick">'
            f'{int(f*100)}%</text>'
        )
    parts.append(
        f'<line x1="{pl}" y1="{pt+ih}" x2="{pl+iw}" y2="{pt+ih}" '
        f'stroke="var(--axis)" stroke-width="1"/>'
    )

    # random-targeting reference line
    end = max(float(s["q"][-1]) for s in series)
    parts.append(
        f'<line x1="{X(0):.1f}" y1="{Y(0):.1f}" x2="{X(1):.1f}" y2="{Y(end):.1f}" '
        f'stroke="var(--axis)" stroke-width="1.5" stroke-dasharray="5 4"/>'
    )

    for s in series:
        pts = " ".join(f"{X(f):.1f},{Y(v):.1f}" for f, v in zip(s["frac"], s["q"]))
        parts.append(
            f'<polyline points="{pts}" fill="none" stroke="var(--{s["color"]})" '
            f'stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>'
        )

    # Direct labels go where the curves are furthest apart, not at the end:
    # every Qini curve converges to the same point, so end-labels would collide.
    if len(series) == 2:
        a, b = series[0]["q"], series[1]["q"]
        n = min(len(a), len(b))
        j = int(np.argmax(np.abs(a[:n] - b[:n])))
        j = min(max(j, 2), n - 3)
        hi = 0 if a[j] >= b[j] else 1
        for k, s in enumerate(series):
            dy = -12 if k == hi else 20
            parts.append(
                f'<text x="{X(s["frac"][j])+8:.1f}" y="{Y(s["q"][j])+dy:.1f}" '
                f'class="direct" fill="var(--{s["color"]})">'
                f'{_html.escape(s["name"])}</text>'
            )

    # hover layer
    hover_data = [
        {"name": s["name"], "color": s["color"],
         "frac": [round(float(f), 5) for f in s["frac"]],
         "q": [round(float(v), 2) for v in s["q"]]}
        for s in series
    ]
    parts.append(
        f'<line class="crosshair" x1="0" y1="{pt}" x2="0" y2="{pt+ih}" '
        f'stroke="var(--axis)" stroke-width="1" opacity="0"/>'
    )
    parts.append(f'<g class="hoverdots"></g>')
    parts.append(
        f'<rect class="hitbox" x="{pl}" y="{pt}" width="{iw}" height="{ih}" fill="transparent"/>'
    )

    svg = (
        f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" '
        f'aria-label="Qini curve" '
        f'data-geom=\'{_json.dumps({"pl":pl,"pt":pt,"iw":iw,"ih":ih,"ymin":ymin,"ymax":ymax})}\' '
        f'data-series=\'{_json.dumps(hover_data)}\'>'
        + "".join(parts) + "</svg>"
    )
    return svg


def _decile_bars(tab, width=720, height=300, pad=(16, 16, 44, 70)):
    pt, pr, pb, pl = pad
    iw, ih = width - pl - pr, height - pt - pb
    vals = tab["actual_uplift"].values.astype(float)
    lo, hi = float(np.nanmin(vals)), float(np.nanmax(vals))
    lo = min(lo, 0.0)
    hi = max(hi, 0.0)
    span = (hi - lo) or 1.0
    hi += span * 0.1
    lo -= span * 0.1

    def Y(v):
        return pt + ih - (v - lo) / (hi - lo) * ih

    n = len(tab)
    slot = iw / n
    bw = slot * 0.62
    zero = Y(0.0)
    parts = []

    for i in range(5):
        v = lo + (hi - lo) * i / 4
        y = Y(v)
        parts.append(
            f'<line x1="{pl}" y1="{y:.1f}" x2="{pl+iw}" y2="{y:.1f}" '
            f'stroke="var(--grid)" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pl-10}" y="{y+4:.1f}" text-anchor="end" class="tick">{v*100:.2f}%</text>'
        )

    for i, row in tab.iterrows():
        v = float(row["actual_uplift"])
        x = pl + i * slot + (slot - bw) / 2
        y = min(Y(v), zero)
        h = max(abs(Y(v) - zero), 1.5)
        role = "pos" if v >= 0 else "neg"
        tip = (
            f'Decile {int(row["bin"])} · n={int(row["n"]):,} · '
            f'treated {row["treated_rate"]*100:.3f}% vs control {row["control_rate"]*100:.3f}% · '
            f'actual uplift {v*100:.3f} pp · {row["incremental"]:,.0f} incremental'
        )
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{h:.1f}" rx="3" '
            f'fill="var(--{role})" class="bar"><title>{_html.escape(tip)}</title></rect>'
        )
        parts.append(
            f'<text x="{x+bw/2:.1f}" y="{pt+ih+22}" text-anchor="middle" class="tick">'
            f'{int(row["bin"])}</text>'
        )

    parts.append(
        f'<line x1="{pl}" y1="{zero:.1f}" x2="{pl+iw}" y2="{zero:.1f}" '
        f'stroke="var(--axis)" stroke-width="1.5"/>'
    )
    return (
        f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" '
        f'aria-label="Actual uplift by predicted-uplift decile">' + "".join(parts) + "</svg>"
    )


_CSS = """
*{box-sizing:border-box}
body{margin:0;background:var(--plane);color:var(--ink);
 font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
.wrap{max-width:980px;margin:0 auto;padding:40px 16px 72px}
h1{font-size:26px;margin:0 0 6px;letter-spacing:-0.01em}
h2{font-size:17px;margin:0 0 4px;letter-spacing:-0.005em}
.sub{color:var(--ink2);font-size:14px;margin:0 0 28px}
.card{background:var(--surface);border:1px solid var(--border);border-radius:12px;
 padding:22px 24px;margin-bottom:20px}
.note{color:var(--muted);font-size:12.5px;margin:10px 0 0}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-bottom:20px}
.kpi{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:16px 18px}
.kpi .lbl{color:var(--ink2);font-size:12.5px;margin-bottom:6px}
.kpi .val{font-size:26px;letter-spacing:-0.02em}
.kpi .src{color:var(--muted);font-size:11.5px;margin-top:6px}
.chart{width:100%;height:auto;display:block;overflow:visible}
.tick{fill:var(--muted);font-size:11px}
.direct{font-size:12.5px;font-weight:600}
table{width:100%;border-collapse:collapse;font-size:13.5px;font-variant-numeric:tabular-nums}
th{text-align:right;color:var(--ink2);font-weight:600;padding:8px 10px;
 border-bottom:1px solid var(--axis);white-space:nowrap}
th:first-child,td:first-child{text-align:left}
td{padding:7px 10px;border-bottom:1px solid var(--grid);text-align:right}
tbody tr:hover{background:var(--grid)}
.tip{position:fixed;pointer-events:none;opacity:0;transition:opacity .08s;
 background:var(--surface);border:1px solid var(--border);border-radius:8px;
 padding:8px 11px;font-size:12.5px;box-shadow:0 6px 20px rgba(0,0,0,.14);z-index:9}
.tip .r{display:flex;gap:8px;align-items:center;white-space:nowrap}
.sw{width:9px;height:9px;border-radius:2px;flex:none}
.legend{display:flex;gap:18px;flex-wrap:wrap;margin:14px 0 2px;
 font-size:12.5px;color:var(--ink2)}
.legend span{display:flex;gap:7px;align-items:center}
.legend i.sw{display:block}
.legend i.dash{display:block;width:16px;height:0;flex:none;
 border-top:1.5px dashed var(--axis)}
ul{margin:8px 0 0;padding-left:20px;color:var(--ink2);font-size:13.5px}
li{margin-bottom:5px}
@media(max-width:620px){.wrap{padding:24px 12px 48px}h1{font-size:21px}}
"""


def _theme_css():
    out = [":root{color-scheme:light;"]
    out += [f"--{k}:{v};" for k, v in _TOKENS["light"].items()]
    out.append("}")
    dark = "".join(f"--{k}:{v};" for k, v in _TOKENS["dark"].items())
    out.append("@media(prefers-color-scheme:dark){:root:not([data-theme=\"light\"])"
               "{color-scheme:dark;" + dark + "}}")
    out.append(":root[data-theme=\"dark\"]{color-scheme:dark;" + dark + "}")
    return "".join(out)


_JS = """
(function(){
 var tip=document.querySelector('.tip');
 document.querySelectorAll('svg.chart[data-series]').forEach(function(svg){
  var geom=JSON.parse(svg.dataset.geom), series=JSON.parse(svg.dataset.series);
  var cross=svg.querySelector('.crosshair'), dots=svg.querySelector('.hoverdots');
  var hit=svg.querySelector('.hitbox');
  function toX(f){return geom.pl+f*geom.iw;}
  function toY(v){return geom.pt+geom.ih-(v-geom.ymin)/(geom.ymax-geom.ymin)*geom.ih;}
  hit.addEventListener('pointermove',function(e){
   var r=svg.getBoundingClientRect(), vb=svg.viewBox.baseVal;
   var sx=(e.clientX-r.left)/r.width*vb.width;
   var f=Math.min(1,Math.max(0,(sx-geom.pl)/geom.iw));
   cross.setAttribute('x1',toX(f));cross.setAttribute('x2',toX(f));
   cross.setAttribute('opacity','1');
   var rows='<div style="color:var(--ink2);margin-bottom:5px">Top '+
     (f*100).toFixed(1)+'% targeted</div>', marks='';
   series.forEach(function(s){
    var i=0,best=1e9;
    for(var k=0;k<s.frac.length;k++){var d=Math.abs(s.frac[k]-f);if(d<best){best=d;i=k;}}
    var v=s.q[i];
    marks+='<circle cx="'+toX(s.frac[i]).toFixed(1)+'" cy="'+toY(v).toFixed(1)+
      '" r="4.5" fill="var(--'+s.color+')" stroke="var(--surface)" stroke-width="2"/>';
    rows+='<div class="r"><span class="sw" style="background:var(--'+s.color+')"></span>'+
      s.name+' <b style="margin-left:auto">'+
      v.toLocaleString(undefined,{maximumFractionDigits:0})+'</b></div>';
   });
   dots.innerHTML=marks;
   tip.innerHTML=rows;tip.style.opacity='1';
   var tw=tip.offsetWidth||170;
   tip.style.left=Math.min(window.innerWidth-tw-12,e.clientX+14)+'px';
   tip.style.top=(e.clientY+14)+'px';
  });
  hit.addEventListener('pointerleave',function(){
   cross.setAttribute('opacity','0');dots.innerHTML='';tip.style.opacity='0';
  });
 });
})();
"""


def build_dashboard(
    outcome, y_te, w_te, uplift, p_t, p_c,
    ate_rows, qini, qini_random, auuc_model, auuc_random,
    n_train=None, n_total=None, out_path="uplift_dashboard.html",
    title="Criteo Uplift Model", policy_fracs=(0.05, 0.10, 0.20, 0.30, 0.50),
):
    y_te = np.asarray(y_te)
    w_te = np.asarray(w_te)
    uplift = np.asarray(uplift)

    frac_m, q_m = _downsample(np.asarray(qini[0]), np.asarray(qini[1]))
    frac_r, q_r = _downsample(np.asarray(qini_random[0]), np.asarray(qini_random[1]))
    total_inc = float(np.asarray(qini[1])[-1])

    tab = _decile_table(y_te, w_te, uplift)

    # targeting policy: incremental captured at each cut-off, on the full curve
    full_f, full_q = np.asarray(qini[0]), np.asarray(qini[1])
    policy = []
    for f in policy_fracs:
        i = min(len(full_f) - 1, int(f * len(full_f)) - 1)
        cap = float(full_q[i])
        policy.append({
            "frac": f, "users": int(f * len(y_te)),
            "incremental": cap,
            "share": cap / total_inc if total_inc else np.nan,
            "lift_vs_random": (cap / (f * total_inc)) if total_inc and f else np.nan,
        })

    ate_c = ate_rows.get(outcome, {})
    corr_pt = float(np.corrcoef(uplift, np.asarray(p_t))[0, 1])
    monotone = bool(np.all(np.diff(tab["actual_uplift"].values) <= 1e-9))

    kpis = [
        ("Average treatment effect",
         f'{ate_c.get("ATE_abs", float("nan"))*100:.3f} pp',
         f'{outcome}: {ate_c.get("treated_rate", float("nan"))*100:.3f}% treated vs '
         f'{ate_c.get("control_rate", float("nan"))*100:.3f}% control'),
        ("Relative lift", _pct(ate_c.get("relative_lift"), 1),
         "treated vs control, full dataset"),
        ("Model AUUC", _fmt(auuc_model),
         f"vs {_fmt(auuc_random)} for random targeting"),
        ("Incremental conversions", _fmt(total_inc),
         f"test set, n={len(y_te):,}"),
    ]
    kpi_html = "".join(
        f'<div class="kpi"><div class="lbl">{_html.escape(l)}</div>'
        f'<div class="val">{_html.escape(v)}</div>'
        f'<div class="src">{_html.escape(s)}</div></div>'
        for l, v, s in kpis
    )

    qini_svg = _line_chart([
        {"name": "Model", "frac": frac_m, "q": q_m, "color": "s1"},
        {"name": "Random", "frac": frac_r, "q": q_r, "color": "s2"},
    ])
    dec_svg = _decile_bars(tab)

    dec_rows = "".join(
        f'<tr><td>{int(r["bin"])}</td><td>{int(r["n"]):,}</td>'
        f'<td>{r["mean_pred"]*100:.4f}%</td>'
        f'<td>{r["treated_rate"]*100:.3f}%</td>'
        f'<td>{r["control_rate"]*100:.3f}%</td>'
        f'<td>{r["actual_uplift"]*100:.3f} pp</td>'
        f'<td>{r["incremental"]:,.0f}</td></tr>'
        for _, r in tab.iterrows()
    )
    pol_rows = "".join(
        f'<tr><td>Top {p["frac"]*100:.0f}%</td><td>{p["users"]:,}</td>'
        f'<td>{p["incremental"]:,.0f}</td><td>{_pct(p["share"], 1)}</td>'
        f'<td>{p["lift_vs_random"]:.2f}&times;</td></tr>'
        for p in policy
    )

    stamp = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    src = (f"Criteo Uplift Prediction v2.1 · {n_total:,} rows"
           if n_total else "Criteo Uplift Prediction v2.1")
    if n_train:
        src += f" · {n_train:,} train / {len(y_te):,} test"

    caveats = [
        f"Outcome is <code>{_html.escape(outcome)}</code>. "
        f"<code>exposure</code> is post-treatment and is excluded from the features.",
        f"Predicted uplift correlates {corr_pt:.2f} with P(convert | treated), so the "
        f"ranking is " + ("largely a conversion-propensity ranking rather than a pure "
                          "incrementality ranking." if abs(corr_pt) > 0.8 else
                          "not simply reproducing baseline conversion propensity."),
        ("Actual uplift falls monotonically across deciles."
         if monotone else
         "Actual uplift is <b>not</b> monotonic across deciles — the ranking is weaker "
         "than the Qini curve alone suggests."),
        "Conversion is rare, so decile estimates carry wide confidence intervals. "
        "Bootstrap the Qini curve before quoting these figures as precise.",
    ]
    cav_html = "".join(f"<li>{c}</li>" for c in caveats)

    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_html.escape(title)}</title>
<style>{_theme_css()}{_CSS}</style></head>
<body><div class="wrap">
<h1>{_html.escape(title)}</h1>
<p class="sub">{_html.escape(src)} · generated {stamp}</p>

<div class="kpis">{kpi_html}</div>

<div class="card">
  <h2>Qini curve</h2>
  <p class="note">Cumulative incremental conversions as users are targeted
  highest-predicted-uplift first. The dashed line is random targeting.</p>
  <div class="legend">
    <span><i class="sw" style="background:var(--s1)"></i>Model</span>
    <span><i class="sw" style="background:var(--s2)"></i>Random</span>
    <span><i class="dash"></i>Random-targeting line</span>
  </div>
  {qini_svg}
</div>

<div class="card">
  <h2>Actual uplift by predicted decile</h2>
  <p class="note">Measured treated-minus-control gap inside each decile of predicted
  uplift. Decile 0 is the highest predicted. A well-ordered model steps down from
  left to right.</p>
  {dec_svg}
  <table><thead><tr><th>Decile</th><th>n</th><th>Mean predicted</th>
  <th>Treated rate</th><th>Control rate</th><th>Actual uplift</th>
  <th>Incremental</th></tr></thead><tbody>{dec_rows}</tbody></table>
</div>

<div class="card">
  <h2>Targeting policy</h2>
  <p class="note">What each cut-off captures, read off the Qini curve.
  Lift is incremental conversions captured relative to targeting the same number
  of users at random.</p>
  <table><thead><tr><th>Policy</th><th>Users targeted</th>
  <th>Incremental conversions</th><th>Share of total</th>
  <th>Lift vs random</th></tr></thead><tbody>{pol_rows}</tbody></table>
</div>

<div class="card">
  <h2>Method and caveats</h2>
  <ul>{cav_html}</ul>
  <p class="note">T-learner: two LightGBM classifiers (treated, control);
  predicted uplift is the difference of their predicted probabilities.
  Dataset licensed CC BY-NC-SA 4.0; cite Diemert et al., AdKDD 2018.</p>
</div>

</div><div class="tip"></div><script>{_JS}</script></body></html>"""

    with open(out_path, "w") as f:
        f.write(doc)
    print(f"wrote {out_path} ({len(doc)/1024:.0f} KB)")
    return out_path
