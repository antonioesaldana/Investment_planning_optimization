"""
dnep.results
=============
Post-solve analysis: SOCP gap check, solution reports, result extraction,
and scenario-metrics export.
"""

import csv
import math
import os
from collections import defaultdict

import pyomo.environ as pyo


# ─────────────────────────────────────────────────────────────────────────────
#  SOCP relaxation tightness analysis
# ─────────────────────────────────────────────────────────────────────────────

def check_socp_relaxation(model, data, tol=1e-6, verbose=True, solve_time=None):
    """Check whether the SOCP relaxation is tight at the optimal solution.

    Returns a dict with aggregate and per-edge gap statistics.
    """
    m = model
    transformer_edges = data["transformer_edges"]
    case_name = data.get("test_case_name", "unknown")

    records = []

    for (i, j) in m.L:
        for t in m.T:
            P = pyo.value(m.Pij[i, j, t])
            Q = pyo.value(m.Qij[i, j, t])
            vi = pyo.value(m.v[i, t])
            ell = pyo.value(m.i_l[i, j, t])
            lhs = P ** 2 + Q ** 2
            rhs = vi * ell
            gap = max(rhs - lhs, 0.0)
            rel_gap = gap / rhs if rhs > 1e-12 else 0.0
            records.append((f"({i},{j})", "line", i, j, t, lhs, rhs, gap, rel_gap))

    for k in m.K:
        i, j = transformer_edges[k]
        for t in m.T:
            P = pyo.value(m.Pij[i, j, t])
            Q = pyo.value(m.Qij[i, j, t])
            vi = pyo.value(m.v[i, t])
            ell = pyo.value(m.i_l[i, j, t])
            lhs = P ** 2 + Q ** 2
            rhs = vi * ell
            gap = max(rhs - lhs, 0.0)
            rel_gap = gap / rhs if rhs > 1e-12 else 0.0
            records.append((f"T{k}({i},{j})", "trafo", i, j, t, lhs, rhs, gap, rel_gap))

    if not records:
        print("  No SOC constraints found — nothing to check.")
        return None

    all_gaps = [r[7] for r in records]
    all_rel = [r[8] for r in records]
    n_soc = len(records)
    n_tight = sum(1 for g in all_gaps if g <= tol)
    pct_tight = 100.0 * n_tight / n_soc
    max_gap = max(all_gaps)
    avg_gap = sum(all_gaps) / n_soc
    max_rel_gap = max(all_rel)

    loose = [(r[0], r[4], r[7]) for r in records if r[7] > tol]

    edge_gaps = defaultdict(list)
    for r in records:
        edge_gaps[(r[0], r[1])].append(r[7])

    per_edge = []
    for (edge_label, edge_type), gaps in sorted(edge_gaps.items()):
        e_max = max(gaps)
        e_avg = sum(gaps) / len(gaps)
        e_tight = sum(1 for g in gaps if g <= tol)
        per_edge.append({
            'edge': edge_label, 'type': edge_type,
            'max_gap': e_max, 'avg_gap': e_avg,
            'n_tight': e_tight, 'n_total': len(gaps),
            'pct_tight': 100.0 * e_tight / len(gaps),
        })

    if verbose:
        print("\n" + "=" * 72)
        print("   SOCP RELAXATION TIGHTNESS ANALYSIS")
        print("   Constraint:  P_ij(t)^2 + Q_ij(t)^2  <=  v_i(t) * l_ij(t)")
        print(f"   Tightness tolerance: {tol:.1e}")
        print("=" * 72)

        hdr = (f"  {'Edge':<16} {'Type':<6} {'Max gap':>12} {'Avg gap':>12} "
               f"{'Tight':>8} {'Total':>6} {'% Tight':>8}")
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))
        for pe in per_edge:
            print(f"  {pe['edge']:<16} {pe['type']:<6} "
                  f"{pe['max_gap']:>12.3e} {pe['avg_gap']:>12.3e} "
                  f"{pe['n_tight']:>8d} {pe['n_total']:>6d} "
                  f"{pe['pct_tight']:>7.1f}%")
        print("  " + "-" * (len(hdr) - 2))

        print(f"\n  {'Test case':<24} {'Max gap':>12} {'Avg gap':>12} "
              f"{'% Tight':>9} {'CPU [s]':>10}")
        print("  " + "-" * 69)
        cpu_str = f"{solve_time:>10.2f}" if solve_time is not None else "       N/A"
        print(f"  {case_name:<24} {max_gap:>12.3e} {avg_gap:>12.3e} "
              f"{pct_tight:>8.1f}% {cpu_str}")
        print("  " + "-" * 69)

        if n_tight == n_soc:
            print(f"\n  => Relaxation is EXACT (all {n_soc} SOC constraints tight "
                  f"within tol={tol:.0e}).")
        else:
            print(f"\n  => Relaxation is NOT exact: {n_soc - n_tight} of {n_soc} "
                  f"SOC constraints are loose (gap > {tol:.0e}).")
            print(f"     Largest absolute gap : {max_gap:.6e}")
            print(f"     Largest relative gap : {max_rel_gap:.6e}")
            loose_sorted = sorted(loose, key=lambda x: -x[2])
            n_show = min(5, len(loose_sorted))
            print(f"     Top {n_show} loosest constraints:")
            for edge_lbl, t_val, g in loose_sorted[:n_show]:
                print(f"       {edge_lbl}  t={t_val:>2d}  gap={g:.6e}")

        print("=" * 72)

    return {
        'test_case': case_name, 'n_soc': n_soc, 'n_tight': n_tight,
        'pct_tight': pct_tight, 'max_gap': max_gap, 'avg_gap': avg_gap,
        'max_rel_gap': max_rel_gap, 'solve_time': solve_time,
        'per_edge': per_edge, 'loose': loose,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Solution report writers
# ─────────────────────────────────────────────────────────────────────────────

def save_solution_report(model, path, solver_results=None):
    """Write a full solution report (variables + constraints) to *path*."""
    with open(path, "w") as f:
        f.write("=== SOLVER RESULTS ===\n")
        if solver_results is not None:
            f.write(f"Status: {solver_results.solver.status}\n")
            f.write(f"Termination: {solver_results.solver.termination_condition}\n")
        else:
            f.write("No results object found. Solver info unavailable.\n")

        f.write("\n=== OBJECTIVE ===\n")
        objs = list(model.component_objects(pyo.Objective, active=True))
        if objs:
            obj_val = pyo.value(objs[0], exception=False)
            if obj_val is None:
                f.write(f"{objs[0].name}: unavailable (no feasible primal solution)\n")
            else:
                f.write(f"{objs[0].name}: {obj_val}\n")
        else:
            f.write("Model has no active objective.\n")

        f.write("\n=== VARIABLES ===\n")
        for v in model.component_objects(pyo.Var, active=True):
            f.write(f"\n-- Variable: {v.name}\n")
            for idx in v:
                val = pyo.value(v[idx], exception=False)
                f.write(f"{str(idx)}: {val}\n")

        f.write("\n=== CONSTRAINTS ===\n")
        for c in model.component_objects(pyo.Constraint, active=True):
            f.write(f"\n-- Constraint: {c.name}\n")
            for idx in c:
                c_inst = c[idx]
                body = pyo.value(c_inst.body, exception=False)
                lb = pyo.value(c_inst.lower, exception=False) if c_inst.has_lb() else None
                ub = pyo.value(c_inst.upper, exception=False) if c_inst.has_ub() else None
                violation = 0
                if body is not None:
                    if lb is not None and body < lb:
                        violation = lb - body
                    if ub is not None and body > ub:
                        violation = body - ub
                else:
                    violation = "N/A"
                f.write(f"{idx}: body={body}, lb={lb}, ub={ub}, violation={violation}\n")

    print(f"Solution report saved to: {path}")


def print_gams(model, path):
    """Export the Pyomo model in GAMS format."""
    model.write(path, format="gams")
    print(f"Model saved in GAMS file {path}")


def print_txt(model, path):
    """Export the full Pyomo model description to a text file."""
    print(f"Model description saved on text file {path}")
    with open(path, "w") as f:
        model.pprint(ostream=f)


# ─────────────────────────────────────────────────────────────────────────────
#  Result extraction (for visualisation)
# ─────────────────────────────────────────────────────────────────────────────

def _safe_val(var_ref, default=0.0):
    """Read a Pyomo variable value; return *default* on any error."""
    try:
        v = pyo.value(var_ref, exception=False)
        return v if v is not None else default
    except Exception:
        return default


def extract_results(dnep, solved, scenario=None):
    """Pull every quantity needed by the visualisation from a solved *dnep* object.

    See ``plot_network_socp.py`` for the original implementation — this is
    the same logic, just importable as a module function.
    """
    m = dnep.model
    S = dnep.S_base
    E_b = getattr(dnep, "E_base", S)
    times = dnep.times

    peak_t = max(times, key=lambda t: sum(dnep.PD.get((j, t), 0.0) for j in dnep.buses))
    peak_load = {
        j: max(
            (dnep.PD.get((j, t), 0.0)
             + dnep.PEV_max.get(j, 0.0) * dnep.rho_norm.get(t, 0.0)) * S
            for t in times
        )
        for j in dnep.buses
    }

    if not solved:
        return dict(
            line_type={br: "existing" for br in dnep.branches},
            trafo_type={k: "existing" for k in dnep.transformers},
            bat_buses={}, P_flow={t: {} for t in times},
            Q_flow={t: {} for t in times},
            V_mag={t: {j: 1.0 for j in dnep.buses} for t in times},
            loading_pct={t: {} for t in times},
            bat_energy={t: {} for t in times},
            bat_pch={t: {} for t in times},
            bat_pdis={t: {} for t in times},
            PG_slack={t: 0.0 for t in times},
            QG_slack={t: 0.0 for t in times},
            peak_load=peak_load, obj_val=None,
            n_bat=0, n_lines_reinf=0, n_trafo_reinf=0, peak_t=peak_t,
            P_loss={t: 0.0 for t in times}, Q_loss={t: 0.0 for t in times},
            total_P_loss_MWh=0.0, total_demand_MWh=0.0, loss_pct=0.0,
            V_violations={t: 0 for t in times},
            overloaded={t: 0 for t in times},
            max_loading={t: 0.0 for t in times},
            ev_penetration_pct=0.0, total_ev_demand_MWh=0.0,
            total_base_demand_MWh=0.0, asset_details=[],
            baseline_overloaded={t: 0 for t in times},
            baseline_max_loading={t: 0.0 for t in times},
            baseline_overloaded_total=0,
            total_dc_demand_MWh=0.0, total_ev_station_MWh=0.0,
            total_pv_gen_MWh=0.0,
            scenario=scenario if scenario else {"dc": {}, "ev": {}, "pv": {}},
            renewable_penetration_pct=0.0,
        )

    # Investment decisions
    x_active = {(i, j, s) for (i, j, s) in m.line_size_pairs if _safe_val(m.x[i, j, s]) >= 0.5}
    p_active = {(i, j, s) for (i, j, s) in m.line_size_pairs if _safe_val(m.p[i, j, s]) >= 0.5}
    y_active = {(k, s) for (k, s) in m.trf_size_pairs if _safe_val(m.y[k, s]) >= 0.5}
    q_active = {(k, s) for (k, s) in m.trf_size_pairs if _safe_val(m.q[k, s]) >= 0.5}
    z_active = {(b, s): s for (b, s) in m.bat_size_pairs if _safe_val(m.z[b, s]) >= 0.5}

    line_type = {}
    for (i, j) in dnep.branches:
        upgraded = any((i, j, s) in x_active for s in dnep.line_sizes.get((i, j), []))
        paralleled = any((i, j, s) in p_active for s in dnep.line_sizes.get((i, j), []))
        if upgraded and paralleled:
            line_type[(i, j)] = "both"
        elif upgraded:
            line_type[(i, j)] = "upgraded"
        elif paralleled:
            line_type[(i, j)] = "parallel"
        else:
            line_type[(i, j)] = "existing"

    trafo_type = {}
    for k in dnep.transformers:
        replaced = any((k, s) in y_active for s in dnep.transformer_sizes.get(k, []))
        paralleled = any((k, s) in q_active for s in dnep.transformer_sizes.get(k, []))
        if replaced and paralleled:
            trafo_type[k] = "both"
        elif replaced:
            trafo_type[k] = "replaced"
        elif paralleled:
            trafo_type[k] = "parallel"
        else:
            trafo_type[k] = "existing"

    bat_buses = {}
    for (b, s), sz in z_active.items():
        bat_buses[b] = sz

    all_edges = list(dnep.branches) + [dnep.transformer_edges[k] for k in dnep.transformers]

    P_flow, Q_flow, V_mag, loading_pct = {}, {}, {}, {}
    bat_energy, bat_pch, bat_pdis = {}, {}, {}

    for t in times:
        P_flow[t], Q_flow[t], loading_pct[t] = {}, {}, {}
        for (i, j) in all_edges:
            try:
                P_flow[t][(i, j)] = _safe_val(m.Pij[i, j, t]) * S
                Q_flow[t][(i, j)] = _safe_val(m.Qij[i, j, t]) * S
            except Exception:
                P_flow[t][(i, j)] = Q_flow[t][(i, j)] = 0.0

        for (i, j) in dnep.branches:
            try:
                i_sq = max(_safe_val(m.i_l[i, j, t]), 0.0)
                i_mag = math.sqrt(i_sq)
                base_i = dnep.Ibase_l.get((i, j), 1e-9)
                size_list = dnep.line_sizes.get((i, j), [])
                upgrade = sum((dnep.Il_sl.get((i, j, s), base_i) - base_i) * _safe_val(m.x[i, j, s]) for s in size_list)
                prll = sum(dnep.Il_sl.get((i, j, s), 0.0) * _safe_val(m.p[i, j, s]) for s in size_list)
                eff_rating = base_i + upgrade + prll
                loading_pct[t][(i, j)] = (i_mag / max(eff_rating, 1e-9)) * 100.0
            except Exception:
                loading_pct[t][(i, j)] = 0.0

        for k in dnep.transformers:
            (i, j) = dnep.transformer_edges[k]
            try:
                i_sq = max(_safe_val(m.i_k[k, t]), 0.0)
                i_mag = math.sqrt(i_sq)
                base_k = dnep.Ibase_k.get(k, 1e-9)
                size_list = dnep.transformer_sizes.get(k, [])
                upgrade = sum((dnep.Ik_sk.get((k, s), base_k) - base_k) * _safe_val(m.y[k, s]) for s in size_list)
                prll = sum(dnep.Ik_sk.get((k, s), 0.0) * _safe_val(m.q[k, s]) for s in size_list)
                eff_rating = base_k + upgrade + prll
                loading_pct[t][(i, j)] = (i_mag / max(eff_rating, 1e-9)) * 100.0
            except Exception:
                loading_pct[t][(i, j)] = 0.0

        V_mag[t] = {j: math.sqrt(max(_safe_val(m.v[j, t]), 0.0)) for j in dnep.buses}

        bat_energy[t], bat_pch[t], bat_pdis[t] = {}, {}, {}
        for b in bat_buses:
            try:
                bat_energy[t][b] = _safe_val(m.E[b, t]) * E_b
                bat_pch[t][b] = _safe_val(m.Pch[b, t]) * S
                bat_pdis[t][b] = _safe_val(m.Pdis[b, t]) * S
            except Exception:
                bat_energy[t][b] = bat_pch[t][b] = bat_pdis[t][b] = 0.0

    n_bat = len(bat_buses)
    n_lines_reinf = sum(1 for v in line_type.values() if v != "existing")
    n_trafo_reinf = sum(1 for v in trafo_type.values() if v != "existing")
    obj_val = _safe_val(m.obj, default=None)

    PG_slack, QG_slack = {}, {}
    for t in times:
        try:
            PG_slack[t] = _safe_val(m.PG[dnep.slack_bus, t]) * S
            QG_slack[t] = _safe_val(m.QG[dnep.slack_bus, t]) * S
        except Exception:
            PG_slack[t] = QG_slack[t] = 0.0

    P_loss, Q_loss = {}, {}
    V_violations, overloaded, max_loading_t = {}, {}, {}
    for t in times:
        p_loss_t = q_loss_t = 0.0
        for (i, j) in all_edges:
            try:
                i_sq = max(_safe_val(m.i_l[i, j, t]), 0.0)
                r_ij = dnep.R.get((i, j), 0.0) if (i, j) in dnep.R else dnep.R_k.get((i, j), 0.0)
                x_ij = dnep.X.get((i, j), 0.0) if (i, j) in dnep.X else dnep.X_k.get((i, j), 0.0)
                p_loss_t += r_ij * i_sq * S
                q_loss_t += x_ij * i_sq * S
            except Exception:
                pass
        P_loss[t] = p_loss_t
        Q_loss[t] = q_loss_t
        V_violations[t] = sum(1 for j in dnep.buses if V_mag[t].get(j, 1.0) < dnep.Vmin or V_mag[t].get(j, 1.0) > dnep.Vmax)
        ldg_vals = list(loading_pct[t].values())
        overloaded[t] = sum(1 for v in ldg_vals if v > 100.0)
        max_loading_t[t] = max(ldg_vals) if ldg_vals else 0.0

    total_P_loss_MWh = sum(P_loss[t] * dnep.Delta_t for t in times)
    total_demand_MWh = sum(
        (dnep.PD.get((j, t), 0.0) + dnep.PEV_max.get(j, 0.0) * dnep.rho_norm.get(t, 0.0)) * S * dnep.Delta_t
        for j in dnep.buses for t in times
    )
    loss_pct = (total_P_loss_MWh / max(total_demand_MWh, 1e-9)) * 100.0
    total_base_demand_MWh = sum(dnep.PD.get((j, t), 0.0) * S * dnep.Delta_t for j in dnep.buses for t in times)
    total_ev_demand_MWh = total_demand_MWh - total_base_demand_MWh
    ev_penetration_pct = (total_ev_demand_MWh / max(total_base_demand_MWh, 1e-9)) * 100.0

    # Asset details
    asset_details = []
    for (i, j) in dnep.branches:
        lt = line_type[(i, j)]
        if lt == "existing":
            continue
        for s in dnep.line_sizes.get((i, j), []):
            if lt in ("upgraded", "both") and (i, j, s) in x_active:
                cap_mva = dnep.Il_sl.get((i, j, s), 0.0) * S
                asset_details.append(dict(category="Line upgrade", element=f"{i}\u2192{j}", size=s, capacity_mva=cap_mva,
                                          capex=dnep.Cinv_l_sl.get((i, j, s), 0.0), opex=dnep.Cop_l_sl.get((i, j, s), 0.0)))
            if lt in ("parallel", "both") and (i, j, s) in p_active:
                cap_mva = dnep.Il_sl.get((i, j, s), 0.0) * S
                asset_details.append(dict(category="Parallel line", element=f"{i}\u2192{j}", size=s, capacity_mva=cap_mva,
                                          capex=dnep.Cinv_prll_l_sl.get((i, j, s), 0.0), opex=dnep.Cop_prll_l_sl.get((i, j, s), 0.0)))
    for k in dnep.transformers:
        tt = trafo_type[k]
        if tt == "existing":
            continue
        (i, j) = dnep.transformer_edges[k]
        for s in dnep.transformer_sizes.get(k, []):
            if tt in ("replaced", "both") and (k, s) in y_active:
                cap_mva = dnep.Ik_sk.get((k, s), 0.0) * S
                asset_details.append(dict(category="Trafo replacement", element=f"{i}\u2192{j} (T{k})", size=s, capacity_mva=cap_mva,
                                          capex=dnep.Cinv_k_sk.get((k, s), 0.0), opex=dnep.Cop_k_sk.get((k, s), 0.0)))
            if tt in ("parallel", "both") and (k, s) in q_active:
                cap_mva = dnep.Ik_sk.get((k, s), 0.0) * S
                asset_details.append(dict(category="Parallel trafo", element=f"{i}\u2192{j} (T{k})", size=s, capacity_mva=cap_mva,
                                          capex=dnep.Cinv_prll_k_sk.get((k, s), 0.0), opex=dnep.Cop_prll_k_sk.get((k, s), 0.0)))
    for b, sz in bat_buses.items():
        emax_mwh = dnep.Emax_b_sb.get((b, sz), 0.0) * E_b
        pmax_mw = max(dnep.Pch_max_b_sb.get((b, sz), 0.0), dnep.Pdis_max_b_sb.get((b, sz), 0.0)) * S
        asset_details.append(dict(category="Battery", element=f"Bus {b}", size=sz, capacity_mva=pmax_mw, emax_mwh=emax_mwh,
                                  capex=dnep.Cinv_b_sb.get((b, sz), 0.0), opex=dnep.Cop_b_sb.get((b, sz), 0.0)))

    # Baseline overload analysis
    baseline_overloaded, baseline_max_loading = {}, {}
    for t in times:
        cnt = 0
        max_bl = 0.0
        for (i, j) in dnep.branches:
            try:
                i_sq = max(_safe_val(m.i_l[i, j, t]), 0.0)
                i_mag = math.sqrt(i_sq)
                orig = max(dnep.Ibase_l.get((i, j), 1e-9), 1e-9)
                bl = (i_mag / orig) * 100.0
            except Exception:
                bl = 0.0
            if bl > 100.0:
                cnt += 1
            max_bl = max(max_bl, bl)
        for k in dnep.transformers:
            try:
                i_sq = max(_safe_val(m.i_k[k, t]), 0.0)
                i_mag = math.sqrt(i_sq)
                orig = max(dnep.Ibase_k.get(k, 1e-9), 1e-9)
                bl = (i_mag / orig) * 100.0
            except Exception:
                bl = 0.0
            if bl > 100.0:
                cnt += 1
            max_bl = max(max_bl, bl)
        baseline_overloaded[t] = cnt
        baseline_max_loading[t] = max_bl

    rv = dict(
        line_type=line_type, trafo_type=trafo_type, bat_buses=bat_buses,
        P_flow=P_flow, Q_flow=Q_flow, V_mag=V_mag,
        loading_pct=loading_pct, bat_energy=bat_energy,
        bat_pch=bat_pch, bat_pdis=bat_pdis,
        PG_slack=PG_slack, QG_slack=QG_slack,
        peak_load=peak_load, obj_val=obj_val,
        n_bat=n_bat, n_lines_reinf=n_lines_reinf,
        n_trafo_reinf=n_trafo_reinf, peak_t=peak_t,
        P_loss=P_loss, Q_loss=Q_loss,
        total_P_loss_MWh=total_P_loss_MWh, total_demand_MWh=total_demand_MWh,
        loss_pct=loss_pct, V_violations=V_violations,
        overloaded=overloaded, max_loading=max_loading_t,
        ev_penetration_pct=ev_penetration_pct,
        total_ev_demand_MWh=total_ev_demand_MWh,
        total_base_demand_MWh=total_base_demand_MWh,
        asset_details=asset_details,
        baseline_overloaded=baseline_overloaded,
        baseline_max_loading=baseline_max_loading,
        baseline_overloaded_total=sum(baseline_overloaded.values()),
    )

    if scenario is None:
        scenario = {"dc": {}, "ev": {}, "pv": {}}
    total_dc = sum(s["capacity_mw"] * s["profile"][t] * dnep.Delta_t for s in scenario["dc"].values() for t in times)
    total_ev_s = sum(s["capacity_mw"] * s["profile"][t] * dnep.Delta_t for s in scenario["ev"].values() for t in times)
    total_pv = sum(s["capacity_mw"] * s["profile"][t] * dnep.Delta_t for s in scenario["pv"].values() for t in times)
    rv["total_dc_demand_MWh"] = total_dc
    rv["total_ev_station_MWh"] = total_ev_s
    rv["total_pv_gen_MWh"] = total_pv
    rv["scenario"] = scenario
    rv["renewable_penetration_pct"] = (total_pv / max(rv["total_demand_MWh"] + total_pv, 1e-9)) * 100.0

    return rv


# ─────────────────────────────────────────────────────────────────────────────
#  Scenario metrics export
# ─────────────────────────────────────────────────────────────────────────────

def export_scenario_metrics(results, dnep, data_file, out_csv=None):
    """Export a single-row CSV for scenario comparison."""
    if out_csv is None:
        base = os.path.splitext(os.path.basename(data_file))[0]
        out_csv = os.path.join(os.path.dirname(os.path.abspath(data_file)),
                               f"scenario_metrics_{base}.csv")

    peak_t = results["peak_t"]
    all_v = [v for vt in results["V_mag"].values() for v in vt.values()]
    min_v = min(all_v) if all_v else 1.0
    max_v = max(all_v) if all_v else 1.0

    row = {
        "scenario": os.path.splitext(os.path.basename(data_file))[0],
        "buses": len(dnep.buses),
        "lines": len(dnep.branches),
        "trafos": len(dnep.transformers),
        "obj_cost_EUR": results.get("obj_val", ""),
        "n_batteries": results["n_bat"],
        "n_lines_reinforced": results["n_lines_reinf"],
        "n_trafos_reinforced": results["n_trafo_reinf"],
        "total_demand_MWh": results.get("total_demand_MWh", 0.0),
        "total_losses_MWh": results.get("total_P_loss_MWh", 0.0),
        "loss_pct": results.get("loss_pct", 0.0),
        "ev_penetration_pct": results.get("ev_penetration_pct", 0.0),
        "peak_hour": peak_t,
        "peak_max_loading_pct": results.get("max_loading", {}).get(peak_t, 0.0),
        "peak_V_violations": results.get("V_violations", {}).get(peak_t, 0),
        "total_V_violations_busxh": sum(results.get("V_violations", {}).values()),
        "total_overloaded_edgexh": sum(results.get("overloaded", {}).values()),
        "min_voltage_pu": min_v,
        "max_voltage_pu": max_v,
    }

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        writer.writeheader()
        writer.writerow(row)

    print(f"[OK] Scenario metrics exported to:\n     {out_csv}")
    return out_csv
