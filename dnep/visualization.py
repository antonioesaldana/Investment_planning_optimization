"""
dnep.visualization
==================
Plotly interactive network visualisation for DNEP results.

Provides trace builders, slider frames, figure assembly, and HTML info panels.
"""

import math
import os

import plotly.graph_objects as go

from dnep.utils import loading_color, voltage_color, grid_name_from_file

# ─────────────────────────────────────────────────────────────────────────────
#  Style catalogues
# ─────────────────────────────────────────────────────────────────────────────

_LINE_STYLES = {
    "existing":  ("Existing line",              "#888888", "solid", 1.5),
    "upgraded":  ("Upgraded line (replacement)", "#2ca02c", "solid", 4.0),
    "parallel":  ("Parallel line added",         "#1f77b4", "dash",  3.0),
    "both":      ("Upgraded + parallel line",    "#17becf", "dot",   4.0),
}

_TRAFO_MARKER = {
    "existing": ("Existing transformer",           "#aaaaaa", "#555555", "hourglass", 18),
    "replaced": ("Replaced transformer (optimal)", "#ff7f0e", "#7f3f07", "hourglass", 26),
    "parallel": ("Parallel transformer (optimal)", "#9467bd", "#4a2f6d", "bowtie",    26),
    "both":     ("Replaced + parallel (optimal)",  "#d62728", "#7a0000", "bowtie",    28),
}

_ASSET_STYLE = {
    "dc": ("star-square",      "#7B3294", "#3B1854", "Data centre",         16),
    "ev": ("star-triangle-up", "#E66101", "#7E3501", "EV charging station", 16),
    "pv": ("hexagram",         "#FFC107", "#8B6914", "PV system",           16),
}


# ─────────────────────────────────────────────────────────────────────────────
#  Static edge traces
# ─────────────────────────────────────────────────────────────────────────────

def make_edge_traces(pos, dnep, results):
    """Return static Scatter traces for lines (legend only) and transformer markers."""
    traces = []

    line_types_present = {results["line_type"][br] for br in dnep.branches}
    for lt in ["existing", "upgraded", "parallel", "both"]:
        if lt not in line_types_present:
            continue
        name, _, dash, width = _LINE_STYLES[lt]
        traces.append(go.Scatter(
            x=[None], y=[None], mode="lines", name=name,
            legendgroup=name, showlegend=True,
            line=dict(color="#555", dash=dash, width=max(width, 2)),
            hoverinfo="skip",
        ))

    conn_xs, conn_ys = [], []
    for k in dnep.transformers:
        (i, j) = dnep.transformer_edges[k]
        xi, yi = pos[i]; xj, yj = pos[j]
        conn_xs += [xi, xj, None]; conn_ys += [yi, yj, None]
    if conn_xs:
        traces.append(go.Scatter(
            x=conn_xs, y=conn_ys, mode="lines",
            name="Transformer connection", legendgroup="Transformer connection",
            showlegend=False, line=dict(color="#555555", dash="solid", width=2.5),
            hoverinfo="skip",
        ))

    trafo_buckets = {}
    for k in dnep.transformers:
        trafo_buckets.setdefault(results["trafo_type"][k], []).append(k)
    for tt, ks in trafo_buckets.items():
        name, fill, border, symbol, size = _TRAFO_MARKER[tt]
        mx = []; my = []
        for k in ks:
            (i, j) = dnep.transformer_edges[k]
            mx.append((pos[i][0] + pos[j][0]) / 2.0)
            my.append((pos[i][1] + pos[j][1]) / 2.0)
        traces.append(go.Scatter(
            x=mx, y=my, mode="markers", name=name, legendgroup=name,
            marker=dict(symbol=symbol, size=size, color=fill,
                        line=dict(color=border, width=1.8)),
            hoverinfo="skip",
        ))
    return traces


# ─────────────────────────────────────────────────────────────────────────────
#  Static node traces
# ─────────────────────────────────────────────────────────────────────────────

def make_static_node_traces(pos, dnep, grid_name):
    """Return the slack-bus marker trace."""
    sb = dnep.slack_bus
    xs, ys = pos[sb]
    return [go.Scatter(
        x=[xs], y=[ys], mode="markers+text",
        name="External grid (slack)", legendgroup="External grid (slack)",
        text=[grid_name], textposition="top center",
        textfont=dict(color="#1a1a1a", size=12, family="Arial Black"),
        marker=dict(symbol="square-x", size=26, color="#FFD700",
                    line=dict(color="#8B6914", width=3)),
        hoverinfo="skip",
    )]


# ─────────────────────────────────────────────────────────────────────────────
#  Dynamic traces  (rebuilt per slider frame)
# ─────────────────────────────────────────────────────────────────────────────

def make_dynamic_bus_trace(pos, dnep, results, t):
    """Scatter for all non-slack, non-battery buses at hour *t*."""
    S = dnep.S_base
    bat_buses = results["bat_buses"]
    sb = dnep.slack_bus
    Vt = results["V_mag"].get(t, {})

    bus_list = [b for b in dnep.buses if b != sb and b not in bat_buses]
    if not bus_list:
        return go.Scatter(x=[], y=[], mode="markers",
                          name="Bus", legendgroup="Bus", showlegend=False)

    bx = [pos[b][0] for b in bus_list]
    by = [pos[b][1] for b in bus_list]

    p_base = {b: dnep.PD.get((b, t), 0.0) * S for b in bus_list}
    p_ev = {b: dnep.PEV_max.get(b, 0.0) * dnep.rho_norm.get(t, 0.0) * S for b in bus_list}
    p_tot = {b: p_base[b] + p_ev[b] for b in bus_list}
    q_load = {b: dnep.QD.get((b, t), 0.0) * S for b in bus_list}

    max_p = max(p_tot.values()) or 1.0
    sizes = [7 + 14 * (p_tot[b] / max_p) for b in bus_list]
    colors = [voltage_color(Vt.get(b, 1.0)) for b in bus_list]
    labels = [str(b) for b in bus_list]

    cd = [[b, Vt.get(b, 1.0), p_base[b], q_load[b], p_ev[b], p_tot[b],
           results["peak_load"].get(b, 0.0)] for b in bus_list]

    return go.Scatter(
        x=bx, y=by, mode="markers+text",
        name="Bus", legendgroup="Bus", showlegend=True,
        text=labels, textposition="top center",
        textfont=dict(size=8, color="#333", family="Arial"),
        marker=dict(symbol="circle", size=sizes, color=colors,
                    line=dict(color="#444", width=0.8)),
        customdata=cd,
        hovertemplate=(
            "<b>Bus %{customdata[0]}</b>  \u2014  H" + f"{t:02d}" + "<br>"
            "V = %{customdata[1]:.4f} p.u.<br>"
            "P_base = %{customdata[2]:.3f} MW<br>"
            "Q_load = %{customdata[3]:.3f} MVAr<br>"
            "P_EV   = %{customdata[4]:.3f} MW<br>"
            "P_total = %{customdata[5]:.3f} MW<br>"
            "Peak P = %{customdata[6]:.3f} MW<br><extra></extra>"
        ),
    )


def make_dynamic_battery_trace(pos, dnep, results, t):
    """Scatter for installed battery buses at hour *t*."""
    S = dnep.S_base
    E_b = getattr(dnep, "E_base", S)
    bat_buses = results["bat_buses"]
    Vt = results["V_mag"].get(t, {})

    bat_list = list(bat_buses.keys())
    if not bat_list:
        return go.Scatter(x=[], y=[], mode="markers+text",
                          name="Battery storage", legendgroup="Battery storage",
                          showlegend=False)

    bx = [pos[b][0] for b in bat_list]
    by = [pos[b][1] for b in bat_list]

    cd = []
    for b in bat_list:
        s = bat_buses[b]
        E_mwh = results["bat_energy"].get(t, {}).get(b, 0.0)
        Emax_mwh = dnep.Emax_b_sb.get((b, s), 1.0) * E_b
        soc = (E_mwh / max(Emax_mwh, 1e-9)) * 100.0
        pch = results["bat_pch"].get(t, {}).get(b, 0.0)
        pdis = results["bat_pdis"].get(t, {}).get(b, 0.0)
        p_load = (dnep.PD.get((b, t), 0.0) + dnep.PEV_max.get(b, 0.0) * dnep.rho_norm.get(t, 0.0)) * S
        q_load = dnep.QD.get((b, t), 0.0) * S
        v = Vt.get(b, 1.0)
        Emin_mwh = dnep.Emin_b_sb.get((b, s), 0.0) * E_b
        cd.append([b, s, v, E_mwh, Emax_mwh, Emin_mwh, soc, pch, pdis, p_load, q_load])

    return go.Scatter(
        x=bx, y=by, mode="markers+text",
        name="Battery storage", legendgroup="Battery storage", showlegend=True,
        text=[f"B{bat_buses[b]}" for b in bat_list],
        textposition="bottom center",
        textfont=dict(color="white", size=8, family="Arial Black"),
        marker=dict(symbol="square", size=14, color="#D62728",
                    line=dict(color="black", width=2)),
        customdata=cd,
        hovertemplate=(
            "<b>Battery @ Bus %{customdata[0]} (size opt. %{customdata[1]})</b>"
            "  \u2014  H" + f"{t:02d}" + "<br>"
            "V = %{customdata[2]:.4f} p.u.<br>"
            "Energy = %{customdata[3]:.2f} / %{customdata[4]:.2f} MWh"
            "  (min %{customdata[5]:.2f} MWh)<br>"
            "SOC = %{customdata[6]:.1f} %<br>"
            "P_charge    = %{customdata[7]:.3f} MW<br>"
            "P_discharge = %{customdata[8]:.3f} MW<br>"
            "P_load = %{customdata[9]:.3f} MW<br>"
            "Q_load = %{customdata[10]:.3f} MVAr<br><extra></extra>"
        ),
    )


def make_dynamic_slack_trace(pos, dnep, results, t, grid_name):
    """Invisible overlay on the slack bus for per-hour hover."""
    sb = dnep.slack_bus
    xs, ys = pos[sb]
    PG = results.get("PG_slack", {}).get(t, 0.0)
    QG = results.get("QG_slack", {}).get(t, 0.0)
    return go.Scatter(
        x=[xs], y=[ys], mode="markers",
        name="External grid (slack)", legendgroup="External grid (slack)",
        showlegend=False,
        marker=dict(symbol="square-x", size=28, opacity=0.0, color="#FFD700"),
        customdata=[[sb, PG, QG]],
        hovertemplate=(
            "<b>External Grid \u2014 " + grid_name + "</b>"
            "  \u2014  H" + f"{t:02d}" + "<br>"
            "P exported = %{customdata[1]:.3f} MW<br>"
            "Q exported = %{customdata[2]:.3f} MVAr<br><extra></extra>"
        ),
    )


def make_trafo_hover_trace(pos, dnep, results, t):
    """Invisible markers at transformer midpoints for per-hour hover."""
    S = dnep.S_base
    mx, my, cd = [], [], []
    for k in dnep.transformers:
        (i, j) = dnep.transformer_edges[k]
        mx.append((pos[i][0] + pos[j][0]) / 2.0)
        my.append((pos[i][1] + pos[j][1]) / 2.0)
        P = results["P_flow"].get(t, {}).get((i, j), 0.0)
        Q = results["Q_flow"].get(t, {}).get((i, j), 0.0)
        ld = results["loading_pct"].get(t, {}).get((i, j), 0.0)
        tt = results["trafo_type"].get(k, "existing")
        type_label = _TRAFO_MARKER[tt][0]
        capacity_mva = dnep.Ibase_k.get(k, 0.0) * S
        cd.append([i, j, P, Q, ld, type_label, capacity_mva])

    return go.Scatter(
        x=mx, y=my, mode="markers",
        name="Transformer flow", legendgroup="Transformer flow",
        showlegend=False,
        marker=dict(symbol="circle", size=20, opacity=0.0, color="#000000"),
        customdata=cd,
        hovertemplate=(
            "<b>Transformer %{customdata[0]} \u2192 %{customdata[1]}</b>"
            "  \u2014  H" + f"{t:02d}" + "<br>"
            "%{customdata[5]}<br>"
            "Capacity \u2248 %{customdata[6]:.1f} MVA<br>"
            "P = %{customdata[2]:.3f} MW  |  Q = %{customdata[3]:.3f} MVAr<br>"
            "Loading = %{customdata[4]:.1f} %<br><extra></extra>"
        ),
    )


def _make_asset_trace(asset_type, pos, dnep, scenario, t):
    """Return one Scatter trace for a specific expansion-asset type at hour *t*."""
    cfg = _ASSET_STYLE[asset_type]
    symbol, fill, border, legend_name, sz = cfg
    asset_dict = scenario.get(asset_type, {})
    buses = sorted(asset_dict.keys())
    S = dnep.S_base

    if not buses:
        return go.Scatter(
            x=[], y=[], mode="markers", name=legend_name,
            legendgroup=legend_name, showlegend=True,
            marker=dict(symbol=symbol, size=sz, color=fill,
                        line=dict(color=border, width=1.5)),
        )

    bx = [pos[b][0] for b in buses]
    by = [pos[b][1] for b in buses]

    cd = []
    for b in buses:
        info = asset_dict[b]
        cap = info["capacity_mw"]
        prof_val = info["profile"][t] if t < len(info["profile"]) else 0.0
        power_mw = cap * prof_val
        if asset_type == "pv":
            label = f"PV gen = {power_mw:.3f} MW"
        elif asset_type == "dc":
            label = f"DC load = {power_mw:.3f} MW"
        else:
            label = f"EV load = {power_mw:.3f} MW"
        cd.append([b, cap, power_mw, label])

    return go.Scatter(
        x=bx, y=by, mode="markers",
        name=legend_name, legendgroup=legend_name, showlegend=True,
        marker=dict(symbol=symbol, size=sz, color=fill,
                    line=dict(color=border, width=1.5)),
        customdata=cd,
        hovertemplate=(
            f"<b>{legend_name} @ Bus " + "%{customdata[0]}</b>"
            f"  \u2014  H{t:02d}<br>"
            "Installed: %{customdata[1]:.2f} MW<br>"
            "%{customdata[3]}<br><extra></extra>"
        ),
    )


def make_dynamic_asset_traces(pos, dnep, results, t, scenario):
    """Return three Scatter traces (DC, EV, PV) for hour *t*."""
    return [
        _make_asset_trace("dc", pos, dnep, scenario, t),
        _make_asset_trace("ev", pos, dnep, scenario, t),
        _make_asset_trace("pv", pos, dnep, scenario, t),
    ]


def make_dynamic_colored_lines(pos, dnep, results, t):
    """Return one Scatter per distribution branch, coloured by loading %."""
    loading = results["loading_pct"].get(t, {})
    traces = []

    for (i, j) in dnep.branches:
        xi, yi = pos[i]; xj, yj = pos[j]
        mx, my = (xi + xj) / 2.0, (yi + yj) / 2.0

        pct = loading.get((i, j), 0.0)
        col = loading_color(pct)

        lt = results["line_type"].get((i, j), "existing")
        type_name, _, dash, width = _LINE_STYLES[lt]
        width = max(width, 2.5)

        P = results["P_flow"].get(t, {}).get((i, j), 0.0)
        Q = results["Q_flow"].get(t, {}).get((i, j), 0.0)

        hover = (
            f"<b>Line {i} \u2192 {j}</b> \u2014 H{t:02d}<br>"
            f"Type: {type_name}<br>"
            f"P = {P:.3f} MW  |  Q = {Q:.3f} MVAr<br>"
            f"Loading = {pct:.1f}%"
        )
        traces.append(go.Scatter(
            x=[xi, mx, xj], y=[yi, my, yj], mode="lines",
            name=f"Line {i}\u2192{j}", legendgroup="Distribution lines",
            showlegend=False,
            line=dict(color=col, dash=dash, width=width),
            hoverinfo="text", hovertext=[hover, hover, hover],
        ))
    return traces


def make_loading_trafo_trace(pos, dnep, results, t):
    """Dynamic coloured transformer markers by loading at hour *t*."""
    S = dnep.S_base
    loading = results["loading_pct"].get(t, {})
    mx, my, fill_colors, symbols, sizes, cd = [], [], [], [], [], []

    for k in dnep.transformers:
        (i, j) = dnep.transformer_edges[k]
        mx.append((pos[i][0] + pos[j][0]) / 2.0)
        my.append((pos[i][1] + pos[j][1]) / 2.0)

        pct = loading.get((i, j), 0.0)
        fill_colors.append(loading_color(pct))

        tt = results["trafo_type"].get(k, "existing")
        _, _, _, symbol, size = _TRAFO_MARKER[tt]
        symbols.append(symbol); sizes.append(size)

        P = results["P_flow"].get(t, {}).get((i, j), 0.0)
        Q = results["Q_flow"].get(t, {}).get((i, j), 0.0)
        capacity_mva = dnep.Ibase_k.get(k, 0.0) * S
        cd.append([i, j, P, Q, pct, capacity_mva])

    return go.Scatter(
        x=mx, y=my, mode="markers",
        name="Trafo loading", legendgroup="Trafo loading", showlegend=False,
        marker=dict(symbol=symbols, size=sizes, color=fill_colors,
                    line=dict(color="rgba(0,0,0,0.6)", width=1.5)),
        customdata=cd,
        hovertemplate=(
            "<b>Trafo %{customdata[0]} \u2192 %{customdata[1]}</b>"
            "  \u2014  H" + f"{t:02d}" + "<br>"
            "P = %{customdata[2]:.3f} MW  |  Q = %{customdata[3]:.3f} MVAr<br>"
            "Loading = %{customdata[4]:.1f} %<br>"
            "Capacity \u2248 %{customdata[5]:.1f} MVA<br><extra></extra>"
        ),
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Slider frames
# ─────────────────────────────────────────────────────────────────────────────

def build_frames(pos, dnep, results, dyn_indices, grid_name, scenario=None):
    """Build one Plotly Frame per hour (0--23)."""
    if scenario is None:
        scenario = results.get("scenario", {"dc": {}, "ev": {}, "pv": {}})

    idx_bus = dyn_indices["idx_bus"]
    idx_bat = dyn_indices["idx_bat"]
    idx_slack = dyn_indices["idx_slack"]
    idx_trafo_hover = dyn_indices["idx_trafo_hover"]
    idx_load_trafos = dyn_indices["idx_load_trafos"]
    idx_dc = dyn_indices["idx_dc"]
    idx_ev = dyn_indices["idx_ev"]
    idx_pv = dyn_indices["idx_pv"]
    line_start = dyn_indices["line_start_idx"]
    n_branches = dyn_indices["n_branches"]

    core_indices = [idx_bus, idx_bat, idx_slack, idx_trafo_hover, idx_load_trafos]
    asset_indices = [idx_dc, idx_ev, idx_pv]
    line_indices = list(range(line_start, line_start + n_branches))
    all_indices = core_indices + asset_indices + line_indices

    frames = []
    for t in sorted(results["P_flow"].keys()):
        line_traces = make_dynamic_colored_lines(pos, dnep, results, t)
        asset_data = make_dynamic_asset_traces(pos, dnep, results, t, scenario)
        core_data = [
            make_dynamic_bus_trace(pos, dnep, results, t),
            make_dynamic_battery_trace(pos, dnep, results, t),
            make_dynamic_slack_trace(pos, dnep, results, t, grid_name),
            make_trafo_hover_trace(pos, dnep, results, t),
            make_loading_trafo_trace(pos, dnep, results, t),
        ]
        frames.append(go.Frame(
            name=f"frame_{t}", traces=all_indices,
            data=core_data + asset_data + line_traces,
        ))
    return frames


def build_slider(times, peak_t):
    """Return the Plotly slider dict controlling the hour frames."""
    steps = []
    for t in times:
        star = "\u2605" if t == peak_t else ""
        label = f"H{t:02d}{star}"
        steps.append(dict(
            label=label, method="animate",
            args=[[f"frame_{t}"],
                  dict(frame=dict(duration=0, redraw=True),
                       transition=dict(duration=0), mode="immediate")],
        ))
    return [dict(
        active=peak_t, steps=steps, x=0.05, len=0.90,
        xanchor="left", y=-0.04, yanchor="top",
        pad=dict(t=10, b=10),
        currentvalue=dict(prefix="Hour: ", visible=True,
                          xanchor="center", font=dict(size=14)),
        transition=dict(duration=0),
    )]


# ─────────────────────────────────────────────────────────────────────────────
#  Figure assembly
# ─────────────────────────────────────────────────────────────────────────────

def build_figure(pos, dnep, results, data_file, scenario=None):
    """Assemble the complete Plotly Figure."""
    times = dnep.times
    peak_t = results["peak_t"]
    if scenario is None:
        scenario = results.get("scenario", {"dc": {}, "ev": {}, "pv": {}})

    grid_name = grid_name_from_file(data_file)

    edge_traces = make_edge_traces(pos, dnep, results)
    static_nodes = make_static_node_traces(pos, dnep, grid_name)
    static_traces = edge_traces + static_nodes

    bus_trace = make_dynamic_bus_trace(pos, dnep, results, peak_t)
    bat_trace = make_dynamic_battery_trace(pos, dnep, results, peak_t)
    slack_trace = make_dynamic_slack_trace(pos, dnep, results, peak_t, grid_name)
    trafo_hover = make_trafo_hover_trace(pos, dnep, results, peak_t)
    load_trafos = make_loading_trafo_trace(pos, dnep, results, peak_t)
    asset_traces = make_dynamic_asset_traces(pos, dnep, results, peak_t, scenario)
    colored_lines = make_dynamic_colored_lines(pos, dnep, results, peak_t)

    n_static = len(static_traces)
    idx_bus = n_static
    idx_bat = n_static + 1
    idx_slack = n_static + 2
    idx_trafo_hover = n_static + 3
    idx_load_trafos = n_static + 4
    idx_dc = n_static + 5
    idx_ev = n_static + 6
    idx_pv = n_static + 7
    line_start_idx = n_static + 8
    n_branches = len(colored_lines)

    all_traces = (static_traces
                  + [bus_trace, bat_trace, slack_trace, trafo_hover, load_trafos]
                  + asset_traces + colored_lines)
    fig = go.Figure(data=all_traces)

    dyn_indices = dict(
        idx_bus=idx_bus, idx_bat=idx_bat, idx_slack=idx_slack,
        idx_trafo_hover=idx_trafo_hover, idx_load_trafos=idx_load_trafos,
        idx_dc=idx_dc, idx_ev=idx_ev, idx_pv=idx_pv,
        line_start_idx=line_start_idx, n_branches=n_branches,
    )
    fig.frames = build_frames(pos, dnep, results, dyn_indices, grid_name, scenario)
    fig.update_layout(sliders=build_slider(times, peak_t))

    # Summary annotation
    n_buses = len(dnep.buses)
    n_lines = len(dnep.branches)
    n_trafos = len(dnep.transformers)
    if results["obj_val"] is not None:
        cost_str = f"Cost: \u20ac{results['obj_val']:,.0f}"
        inv_str = (f"Bat: {results['n_bat']} | "
                   f"Lines: {results['n_lines_reinf']} | "
                   f"Trafos: {results['n_trafo_reinf']}")
    else:
        cost_str = "No optimisation results"
        inv_str = ""

    summary_text = (
        f"<b>{os.path.splitext(data_file)[0]}</b><br>"
        f"{n_buses} buses | {n_lines} lines | {n_trafos} trafos<br>"
        f"{cost_str}<br>{inv_str}"
    )
    fig.add_annotation(
        x=1.0, y=0.99, xref="paper", yref="paper",
        xanchor="left", yanchor="top", text=summary_text,
        showarrow=False, align="left",
        bgcolor="rgba(255,255,255,0.92)", bordercolor="#888",
        borderwidth=1, borderpad=5, font=dict(size=10),
    )

    # Post-OPF quality
    if results["obj_val"] is not None:
        all_v = [v for vd in results["V_mag"].values() for v in vd.values()]
        v_min = min(all_v) if all_v else 1.0
        v_max = max(all_v) if all_v else 1.0
        all_ld = max(results["max_loading"].values()) if results["max_loading"] else 0.0
        v_ok = "\u2714" if (v_min >= getattr(dnep, "Vmin", 0.95) and v_max <= getattr(dnep, "Vmax", 1.05)) else "\u2718"
        l_ok = "\u2714" if all_ld <= 100.0 else "\u2718"
        quality_text = (
            f"<b>Post-OPF Quality</b><br>"
            f"{v_ok} V: [{v_min:.4f}, {v_max:.4f}] p.u.<br>"
            f"{l_ok} Max load: {all_ld:.1f}%<br>"
            f"Losses: {results['total_P_loss_MWh']:.2f} MWh "
            f"({results['loss_pct']:.2f}%)"
        )
    else:
        quality_text = "<b>Post-OPF Quality</b><br>N/A"

    fig.add_annotation(
        x=1.0, y=0.62, xref="paper", yref="paper",
        xanchor="left", yanchor="top", text=quality_text,
        showarrow=False, align="left",
        bgcolor="rgba(255,255,255,0.92)", bordercolor="#666",
        borderwidth=1, borderpad=5,
        font=dict(size=9, family="Consolas, monospace"),
    )

    # Colormap legend
    colorbar_text = (
        "<b>Loading</b><br>"
        "<span style='color:rgb(26,150,65)'>\u25a0</span> 0\u201350%<br>"
        "<span style='color:rgb(166,217,106)'>\u25a0</span> 50\u201380%<br>"
        "<span style='color:rgb(253,174,97)'>\u25a0</span> 80\u2013100%<br>"
        "<span style='color:rgb(215,25,28)'>\u25a0</span> &gt;100%<br><br>"
        "<b>Voltage</b><br>"
        "<span style='color:rgb(26,150,65)'>\u25cf</span> |\u0394V|&lt;1.5%<br>"
        "<span style='color:rgb(166,217,106)'>\u25cf</span> |\u0394V|&lt;3%<br>"
        "<span style='color:rgb(253,174,97)'>\u25cf</span> |\u0394V|&lt;5%<br>"
        "<span style='color:rgb(215,25,28)'>\u25cf</span> violation"
    )
    fig.add_annotation(
        x=0.0, y=0.70, xref="paper", yref="paper",
        xanchor="right", yanchor="top", text=colorbar_text,
        showarrow=False, align="left",
        bgcolor="rgba(255,255,255,0.92)", bordercolor="#aaa",
        borderwidth=1, borderpad=4, font=dict(size=9),
    )

    # Peak hour label
    total_peak_mw = sum(dnep.PD.get((j, peak_t), 0.0) for j in dnep.buses) * dnep.S_base
    peak_label = f"\u2605 Peak: H{peak_t:02d} ({total_peak_mw:.1f} MW)"
    fig.add_annotation(
        x=0.0, y=0.28, xref="paper", yref="paper",
        xanchor="right", yanchor="top", text=peak_label,
        showarrow=False, font=dict(size=9, color="#333"),
        bgcolor="rgba(255,255,255,0.80)", bordercolor="#aaa",
        borderwidth=1, borderpad=4,
    )

    fig.update_layout(
        title=dict(
            text=(
                "SOCP Distribution Network Expansion Planning<br>"
                f"<sup>{os.path.splitext(data_file)[0]}   |   "
                "Drag the slider below to scrub through 24 hours  "
                "\u2014 hover over any element for details</sup>"
            ), x=0.5, xanchor="center", font=dict(size=15),
        ),
        legend=dict(
            title=dict(text="<b>Planning strategy</b>", font=dict(size=10)),
            x=0.0, y=1.0, xanchor="right", yanchor="top",
            bgcolor="rgba(255,255,255,0.85)", bordercolor="#aaa",
            borderwidth=1, font=dict(size=9), tracegroupgap=3,
        ),
        hovermode="closest", plot_bgcolor="#FAFBFC",
        paper_bgcolor="#F0F2F5",
        margin=dict(l=170, r=210, t=75, b=100),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False,
                   automargin=True, scaleanchor="y", scaleratio=1),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False,
                   automargin=True),
        height=880,
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
#  HTML info panels
# ─────────────────────────────────────────────────────────────────────────────

def build_info_html(results, dnep, data_file):
    """Return styled HTML panels for losses, assets, and planning KPIs."""
    if results["obj_val"] is None:
        return ""

    peak_t = results["peak_t"]
    S = dnep.S_base
    scenario = results.get("scenario", {"dc": {}, "ev": {}, "pv": {}})

    css = (
        '<style>'
        '.dnep-panels{display:flex;flex-wrap:wrap;gap:18px;padding:20px 30px;'
        'font-family:"Segoe UI",Arial,sans-serif;max-width:1600px;margin:0 auto}'
        '.dnep-panel{flex:1;min-width:320px;background:#fff;border:1px solid #ddd;'
        'border-radius:8px;padding:14px 16px;box-shadow:0 2px 4px rgba(0,0,0,.07)}'
        '.dnep-panel h3{margin:0 0 10px;color:#2c5f8a;font-size:13px;'
        'border-bottom:2px solid #4a90d9;padding-bottom:5px}'
        '.dt{width:100%;border-collapse:collapse;font-size:11px}'
        '.dt th{background:#f0f4f8;color:#333;padding:5px 7px;text-align:left;'
        'border-bottom:2px solid #ccc;font-weight:600}'
        '.dt td{padding:4px 7px;border-bottom:1px solid #eee}'
        '.dt tr:hover{background:#f8f9fa}'
        '.dt .num{text-align:right;font-family:Consolas,monospace}'
        '.kgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:10px}'
        '.kcard{background:linear-gradient(135deg,#f0f4f8,#fff);border:1px solid #ddd;'
        'border-radius:6px;padding:10px;text-align:center}'
        '.kval{font-size:20px;font-weight:700;color:#2c5f8a}'
        '.klab{font-size:10px;color:#666;margin-top:3px}'
        '.kgood{color:#1a9641}.kwarn{color:#e6a817}.kbad{color:#d7191c}'
        '</style>'
    )

    # Losses & Energy Metrics
    peak_loss = results["P_loss"].get(peak_t, 0.0)
    peak_q_loss = results["Q_loss"].get(peak_t, 0.0)
    peak_max_ld = results["max_loading"].get(peak_t, 0.0)

    losses_rows = (
        f'<tr><td>Total demand (24 h)</td><td class="num">{results["total_demand_MWh"]:.1f} MWh</td></tr>'
        f'<tr><td>  \u2514 Base demand</td><td class="num">{results["total_base_demand_MWh"]:.1f} MWh</td></tr>'
        f'<tr><td>  \u2514 EV demand (model)</td><td class="num">{results["total_ev_demand_MWh"]:.1f} MWh</td></tr>'
    )
    dc_mwh = results.get("total_dc_demand_MWh", 0.0)
    ev_s_mwh = results.get("total_ev_station_MWh", 0.0)
    pv_mwh = results.get("total_pv_gen_MWh", 0.0)
    if dc_mwh > 0:
        losses_rows += f'<tr><td>  \u2514 Data-centre demand</td><td class="num">{dc_mwh:.1f} MWh</td></tr>'
    if ev_s_mwh > 0:
        losses_rows += f'<tr><td>  \u2514 EV-station demand</td><td class="num">{ev_s_mwh:.1f} MWh</td></tr>'
    if pv_mwh > 0:
        losses_rows += f'<tr><td>  \u2514 PV generation</td><td class="num">{pv_mwh:.1f} MWh</td></tr>'
    losses_rows += f'<tr><td>EV penetration</td><td class="num">{results["ev_penetration_pct"]:.1f}%</td></tr>'
    ren_pct = results.get("renewable_penetration_pct", 0.0)
    if ren_pct > 0:
        losses_rows += f'<tr><td>Renewable penetration</td><td class="num">{ren_pct:.1f}%</td></tr>'
    losses_rows += (
        f'<tr><td>Active losses (24 h)</td><td class="num">{results["total_P_loss_MWh"]:.2f} MWh ({results["loss_pct"]:.2f}%)</td></tr>'
        f'<tr><td>Peak P loss (H{peak_t:02d})</td><td class="num">{peak_loss:.3f} MW</td></tr>'
        f'<tr><td>Peak Q loss (H{peak_t:02d})</td><td class="num">{peak_q_loss:.3f} MVAr</td></tr>'
        f'<tr><td>Peak max loading (H{peak_t:02d})</td><td class="num">{peak_max_ld:.1f}%</td></tr>'
    )
    losses_html = (
        '<div class="dnep-panel"><h3>\u26a1 Losses &amp; Energy Metrics</h3>'
        '<table class="dt"><tr><th>Metric</th><th style="text-align:right">Value</th></tr>'
        f'{losses_rows}</table></div>'
    )

    # Asset details
    assets = results.get("asset_details", [])
    total_capex = total_opex = 0.0
    if assets:
        asset_rows = ""
        for a in assets:
            capex, opex = a["capex"], a["opex"]
            total_capex += capex; total_opex += opex
            cap_str = f'{a["capacity_mva"]:.2f} MVA'
            if "emax_mwh" in a:
                cap_str += f' / {a["emax_mwh"]:.2f} MWh'
            asset_rows += (
                f'<tr><td>{a["category"]}</td><td>{a["element"]}</td>'
                f'<td class="num">{a["size"]}</td><td class="num">{cap_str}</td>'
                f'<td class="num">\u20ac{capex:,.0f}</td><td class="num">\u20ac{opex:,.0f}</td>'
                f'<td class="num">\u20ac{capex+opex:,.0f}</td></tr>'
            )
        asset_rows += (
            f'<tr style="font-weight:700;border-top:2px solid #888">'
            f'<td colspan="4"><b>Total</b></td>'
            f'<td class="num">\u20ac{total_capex:,.0f}</td>'
            f'<td class="num">\u20ac{total_opex:,.0f}</td>'
            f'<td class="num">\u20ac{total_capex+total_opex:,.0f}</td></tr>'
        )
        assets_html = (
            '<div class="dnep-panel" style="min-width:480px">'
            '<h3>\U0001f527 Reinforcement Asset Details</h3>'
            '<table class="dt"><tr><th>Type</th><th>Element</th><th>Size</th>'
            '<th>Capacity</th><th>CAPEX (\u20ac)</th><th>OPEX (\u20ac)</th>'
            '<th>Total (\u20ac)</th></tr>' + asset_rows + '</table></div>'
        )
    else:
        assets_html = (
            '<div class="dnep-panel"><h3>\U0001f527 Reinforcement Asset Details</h3>'
            '<p style="color:#888;font-size:12px">'
            'No reinforcement actions selected by the optimiser.</p></div>'
        )

    # KPIs
    total_overloaded_post = sum(results["overloaded"].values())
    baseline_total = results.get("baseline_overloaded_total", 0)
    avoided = max(baseline_total - total_overloaded_post, 0)
    bl_max = max(results["baseline_max_loading"].values()) if results.get("baseline_max_loading") else 0.0
    post_max = max(results["max_loading"].values()) if results["max_loading"] else 0.0

    all_v = [v for vd in results["V_mag"].values() for v in vd.values()]
    v_min = min(all_v) if all_v else 1.0
    v_max = max(all_v) if all_v else 1.0
    total_v_viol = sum(results["V_violations"].values())
    n_buses = len(dnep.buses)
    n_times = len(dnep.times)
    total_cost = total_capex + total_opex
    saifi_like = (total_v_viol / max(n_buses * n_times, 1)) * 100.0
    peak_demand_mw = sum(
        (dnep.PD.get((j, results["peak_t"]), 0.0)
         + dnep.PEV_max.get(j, 0.0) * dnep.rho_norm.get(results["peak_t"], 0.0)) * S
        for j in dnep.buses
    )
    cost_per_mw = total_cost / max(peak_demand_mw, 1e-9)
    cost_per_avoided = total_cost / max(avoided, 1) if avoided > 0 else 0.0
    demand_mwh = results.get("total_demand_MWh", 0.0)
    delivery_eff = ((demand_mwh - results.get("total_P_loss_MWh", 0.0)) / max(demand_mwh, 1e-9)) * 100.0

    def _kcls(ok): return "kgood" if ok else "kbad"
    def _kwcls(val, lo, hi):
        if val <= lo: return "kgood"
        if val <= hi: return "kwarn"
        return "kbad"

    kpi_html = (
        '<div class="dnep-panel" style="min-width:520px">'
        '<h3>\U0001f4ca Planning &amp; Economic KPIs</h3><div class="kgrid">'
        f'<div class="kcard"><div class="kval">\u20ac{total_capex:,.0f}</div><div class="klab">Total CAPEX</div></div>'
        f'<div class="kcard"><div class="kval">\u20ac{total_opex:,.0f}</div><div class="klab">Total OPEX</div></div>'
        f'<div class="kcard"><div class="kval">\u20ac{total_cost:,.0f}</div><div class="klab">Total Investment<br>(CAPEX + OPEX)</div></div>'
        f'<div class="kcard"><div class="kval {_kcls(avoided > 0 or baseline_total == 0)}">{avoided}</div><div class="klab">Overloads avoided<br>(edge\u00b7h, 24 h)</div></div>'
        f'<div class="kcard"><div class="kval {_kcls(total_overloaded_post == 0)}">{total_overloaded_post}</div><div class="klab">Post-planning overloads<br>(edge\u00b7h)</div></div>'
        f'<div class="kcard"><div class="kval {_kwcls(post_max, 90, 100)}">{post_max:.0f}%</div><div class="klab">Max loading<br>(post-planning)</div></div>'
        f'<div class="kcard"><div class="kval {_kcls(v_min >= getattr(dnep, "Vmin", 0.95))}">{v_min:.4f}</div><div class="klab">Min voltage (p.u.)<br>limit {getattr(dnep, "Vmin", 0.95)}</div></div>'
        f'<div class="kcard"><div class="kval {_kcls(v_max <= getattr(dnep, "Vmax", 1.05))}">{v_max:.4f}</div><div class="klab">Max voltage (p.u.)<br>limit {getattr(dnep, "Vmax", 1.05)}</div></div>'
        f'<div class="kcard"><div class="kval {_kwcls(saifi_like, 0.5, 2.0)}">{saifi_like:.2f}%</div><div class="klab">SAIFI-like index<br>(V-violation bus\u00b7h %)</div></div>'
        f'<div class="kcard"><div class="kval">\u20ac{cost_per_mw:,.0f}</div><div class="klab">Investment / MW<br>(peak demand served)</div></div>'
    )
    if avoided > 0:
        kpi_html += f'<div class="kcard"><div class="kval">\u20ac{cost_per_avoided:,.0f}</div><div class="klab">Cost / avoided overload<br>(\u20ac per edge\u00b7h)</div></div>'
    kpi_html += f'<div class="kcard"><div class="kval {_kwcls(100 - delivery_eff, 0, 3)}">{delivery_eff:.2f}%</div><div class="klab">Delivery efficiency<br>(demand \u2212 losses) / demand</div></div>'
    if ren_pct > 0:
        kpi_html += f'<div class="kcard"><div class="kval kgood">{ren_pct:.1f}%</div><div class="klab">Renewable share<br>(PV / total demand)</div></div>'
    kpi_html += '</div></div>'

    # Expansion scenario summary
    scenario_html = ""
    has_assets = any(scenario.get(k) for k in ("dc", "ev", "pv"))
    if has_assets:
        sc_rows = ""
        labels = {"dc": "Data centre", "ev": "EV charging station", "pv": "PV system"}
        for atype in ("dc", "ev", "pv"):
            for bus, info in sorted(scenario.get(atype, {}).items()):
                sc_rows += (
                    f'<tr><td>{labels[atype]}</td>'
                    f'<td class="num">Bus {bus}</td>'
                    f'<td class="num">{info["capacity_mw"]:.2f} MW</td></tr>'
                )
        scenario_html = (
            '<div class="dnep-panel"><h3>\U0001f3af Expansion Scenario</h3>'
            '<table class="dt"><tr><th>Asset type</th><th>Location</th>'
            '<th>Installed capacity</th></tr>' + sc_rows + '</table></div>'
        )

    return (
        css
        + '<div class="dnep-panels">' + losses_html + assets_html + scenario_html + '</div>'
        + '<div class="dnep-panels">' + kpi_html + '</div>'
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Static network plot (matplotlib)
# ─────────────────────────────────────────────────────────────────────────────

def print_network(dnep):
    """NetworkX/Matplotlib static network plot (from original DNEP.print_network)."""
    try:
        import networkx as nx
    except ImportError:
        print("Network plot skipped: networkx not installed.")
        return

    from pyomo.opt import TerminationCondition

    plot_format = None
    for backend, fmt in [('Agg', 'png'), ('pdf', 'pdf'), ('svg', 'svg')]:
        try:
            import matplotlib
            matplotlib.use(backend, force=True)
            import matplotlib.pyplot as plt
            from matplotlib.lines import Line2D
            import io as _io
            fig_test, ax_test = plt.subplots()
            ax_test.plot([0, 1], [0, 1])
            buf = _io.BytesIO()
            fig_test.savefig(buf, format=fmt)
            buf.close()
            plt.close(fig_test)
            plot_format = fmt
            break
        except Exception as e:
            plt_err = str(e)
            continue

    if plot_format is None:
        print(f"Network plot skipped: no working matplotlib backend found. Last error: {plt_err}")
        return

    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import pyomo.environ as pyo

    G = nx.Graph()
    G.add_nodes_from(dnep.buses)
    G.add_edges_from(dnep.branches)
    G.add_edges_from(dnep.trafo)
    pos = nx.spring_layout(G, seed=42)

    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    nx.draw(G, pos, ax=ax, with_labels=True, node_color='lightblue',
            node_size=500, font_size=9, edge_color='gray', width=1)

    battery_buses = []
    if (hasattr(dnep, 'results') and
            dnep.results.solver.termination_condition == TerminationCondition.optimal):
        installed_bat = [(b, s) for b, s in dnep.model.bat_size_pairs
                         if pyo.value(dnep.model.z[b, s], exception=False) >= 0.9]
        battery_buses = [b for b, _ in installed_bat]
        if battery_buses:
            nx.draw_networkx_nodes(G, pos, ax=ax, nodelist=battery_buses,
                                   node_color='red', node_shape='s', node_size=1000,
                                   edgecolors='black', linewidths=2)
            bat_labels = {b: f"B{s}" for b, s in installed_bat}
            nx.draw_networkx_labels(G, pos, bat_labels, ax=ax,
                                    font_color='white', font_size=8, font_weight='bold')

    reinforced = []
    for i, j, s in dnep.model.line_size_pairs:
        if (pyo.value(dnep.model.x[i, j, s], exception=False) >= 0.9 or
                pyo.value(dnep.model.p[i, j, s], exception=False) >= 0.9):
            reinforced.append((i, j))
    if reinforced:
        nx.draw_networkx_edges(G, pos, ax=ax, edgelist=reinforced,
                               edge_color='green', width=5, alpha=0.8)

    trf_edges = []
    for k, s in dnep.model.trf_size_pairs:
        if (pyo.value(dnep.model.y[k, s], exception=False) >= 0.9 or
                pyo.value(dnep.model.q[k, s], exception=False) >= 0.9):
            trf_edges.append(dnep.trafo[k])
    if trf_edges:
        nx.draw_networkx_edges(G, pos, ax=ax, edgelist=trf_edges,
                               edge_color='orange', width=6, style='dashed', alpha=0.9)

    legend_elements = [
        Line2D([0], [0], color='gray', lw=1, label='Existing line / transformer'),
        Line2D([0], [0], color='green', lw=5, label='New or parallel line'),
        Line2D([0], [0], color='orange', lw=6, linestyle='--', label='Replaced or parallel transformer'),
        Line2D([0], [0], marker='o', color='white', markerfacecolor='lightblue', markersize=10, label='Bus'),
        Line2D([0], [0], marker='s', color='white', markerfacecolor='red',
               markeredgecolor='black', markeredgewidth=2, markersize=12, label='New battery installed'),
    ]
    ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(0, 1),
              frameon=True, fancybox=True, shadow=True, ncol=1, fontsize=10)

    bat_text = f"{len(battery_buses)} battery(ies)" if battery_buses else "No batteries"
    ax.set_title(
        f"Optimal Distribution Network Expansion Plan\n"
        f"{bat_text} | {len(reinforced)} line reinforcement(s) | {len(trf_edges)} transformer upgrade(s)",
        fontsize=12, pad=20,
    )
    plt.tight_layout()
    plot_file = f'network_plot.{plot_format}'
    plt.savefig(plot_file, dpi=150)
    print(f"Network plot saved to {plot_file}")
    try:
        plt.show()
    except Exception as e:
        print(f"Interactive display unavailable ({e}). Plot saved to file.")
