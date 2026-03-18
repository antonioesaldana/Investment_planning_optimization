"""
dnep.solver
============
Run the optimisation, check feasibility, print diagnostics, and compute IIS.
"""

import time

import pyomo.environ as pyo
from pyomo.opt import TerminationCondition


def check_solution_feasibility(model, tol=1e-5, verbose=True):
    """Post-solve constraint-violation audit.

    Returns True when every constraint body is within *tol* of its bounds.
    """
    violated = []

    for constr in model.component_objects(pyo.Constraint, active=True):
        for index, c in constr.items():
            try:
                body_val = pyo.value(c.body, exception=False)
                lb_val = pyo.value(c.lower) if c.has_lb() else None
                ub_val = pyo.value(c.upper) if c.has_ub() else None
            except Exception:
                if verbose:
                    print(f"Could not evaluate constraint {constr.name}{index}")
                violated.append((constr.name, index, "EVALUATION ERROR"))
                continue

            if body_val is None:
                if verbose:
                    print(f"Skipping {constr.name}{index}: no primal value available")
                continue

            violation = 0.0
            if lb_val is not None and body_val < lb_val - tol:
                violation = max(violation, lb_val - body_val)
            if ub_val is not None and body_val > ub_val + tol:
                violation = max(violation, body_val - ub_val)

            if violation > tol:
                violated.append((constr.name, index, violation, body_val, lb_val, ub_val))
                if verbose:
                    print(f"VIOLATED -> {constr.name}{index}")
                    print(f"   body = {body_val:.10g} | lb = {lb_val} | ub = {ub_val} | violation = {violation:.10g}")

    if not violated and verbose:
        print(f"All constraints are satisfied (violations <= {tol:.1e})")

    return len(violated) == 0


def print_data_diagnostics(model, data):
    """Print key data ranges to help diagnose infeasibility."""
    m = model
    S_base = data["S_base"]
    times = data["times"]
    M_P = pyo.value(m.M_P)
    M_Q = pyo.value(m.M_Q)
    M_I = pyo.value(m.M_I)

    print("\n" + "=" * 60)
    print("   DATA DIAGNOSTICS")
    print("=" * 60)

    pd_vals = [pyo.value(m.PD[j, t]) for j in m.N for t in m.T]
    qd_vals = [pyo.value(m.QD[j, t]) for j in m.N for t in m.T]
    nonzero_pd = [v for v in pd_vals if abs(v) > 1e-10]
    nonzero_qd = [v for v in qd_vals if abs(v) > 1e-10]
    print(f"  PD range: [{min(pd_vals):.6f}, {max(pd_vals):.6f}] p.u. "
          f"({len(nonzero_pd)} non-zero entries)")
    print(f"  QD range: [{min(qd_vals):.6f}, {max(qd_vals):.6f}] p.u. "
          f"({len(nonzero_qd)} non-zero entries)")

    pev_vals = [pyo.value(m.PEV_max[j]) for j in m.N]
    rho_vals = [pyo.value(m.rho_norm[t]) for t in m.T]
    max_ev = max(pev_vals) * max(rho_vals)
    total_ev_peak = sum(pev_vals) * max(rho_vals)
    print(f"  PEV_max range: [{min(pev_vals):.6f}, {max(pev_vals):.6f}] p.u. "
          f"([{min(pev_vals)*S_base:.2f}, {max(pev_vals)*S_base:.2f}] MW)")
    print(f"  rho_norm range: [{min(rho_vals):.4f}, {max(rho_vals):.4f}]")
    print(f"  Peak EV load (single bus): {max_ev:.6f} p.u. ({max_ev * S_base:.2f} MW)")
    print(f"  Peak EV load (all buses):  {total_ev_peak:.6f} p.u. ({total_ev_peak * S_base:.2f} MW)")

    peak_t = max(times, key=lambda t: sum(
        pyo.value(m.PD[j, t]) + pyo.value(m.PEV_max[j]) * pyo.value(m.rho_norm[t])
        for j in m.N))
    total_peak = sum(
        pyo.value(m.PD[j, peak_t]) + pyo.value(m.PEV_max[j]) * pyo.value(m.rho_norm[peak_t])
        for j in m.N)
    print(f"  Peak total demand at t={peak_t}: {total_peak:.6f} p.u. ({total_peak * S_base:.2f} MW)")
    base_load_peak = sum(pyo.value(m.PD[j, peak_t]) for j in m.N)
    ev_load_peak = total_peak - base_load_peak
    if base_load_peak > 1e-8:
        print(f"    Base load: {base_load_peak:.6f} p.u. ({base_load_peak*S_base:.2f} MW) | "
              f"EV load: {ev_load_peak:.6f} p.u. ({ev_load_peak*S_base:.2f} MW) | "
              f"EV/Base ratio: {ev_load_peak/base_load_peak:.1f}x")
        if ev_load_peak / base_load_peak > 5.0:
            print(f"  WARNING: EV load is {ev_load_peak/base_load_peak:.0f}x the base load. "
                  f"PEV_max units may be wrong (kW treated as MW?).")

    ibase_vals = [pyo.value(m.Ibase_l[i, j]) for i, j in m.L]
    print(f"  Ibase_l range: [{min(ibase_vals):.6f}, {max(ibase_vals):.6f}] p.u.")
    ibase_k_vals = [pyo.value(m.Ibase_k[k]) for k in m.K]
    if ibase_k_vals:
        print(f"  Ibase_k range: [{min(ibase_k_vals):.6f}, {max(ibase_k_vals):.6f}] p.u.")

    print(f"  Big-M values: M_P={M_P}, M_Q={M_Q}, M_I={M_I}")
    if total_peak > M_P * 0.5:
        print(f"  WARNING: Peak demand ({total_peak:.4f}) is >50% of M_P ({M_P}). "
              f"Consider increasing M_P.")
    print("=" * 60 + "\n")


def compute_iis(model):
    """Compute an Irreducible Infeasible Subsystem using Gurobi."""
    try:
        import tempfile
        import os
        tmp_dir = tempfile.gettempdir()
        lp_path = os.path.join(tmp_dir, 'dnep_debug.lp')
        model.write(lp_path, io_options={'symbolic_solver_labels': True})

        try:
            import gurobipy as gp
            grb_model = gp.read(lp_path)
            grb_model.computeIIS()

            iis_path = os.path.join(tmp_dir, 'dnep_iis.ilp')
            grb_model.write(iis_path)
            print(f"  IIS file saved to: {iis_path}")

            from collections import defaultdict
            iis_families = defaultdict(list)
            for c in grb_model.getConstrs():
                if c.IISConstr:
                    name = c.ConstrName
                    family = name.split('(')[0].split('[')[0]
                    iis_families[family].append(name)

            iis_var_bounds = []
            for v in grb_model.getVars():
                if v.IISLB or v.IISUB:
                    bound_type = []
                    if v.IISLB:
                        bound_type.append(f"LB={v.LB:.6g}")
                    if v.IISUB:
                        bound_type.append(f"UB={v.UB:.6g}")
                    iis_var_bounds.append((v.VarName, ', '.join(bound_type)))

            total_iis = sum(len(v) for v in iis_families.values())
            print(f"\n  IIS Summary: {total_iis} constraints, {len(iis_var_bounds)} variable bounds")
            print(f"  {'Constraint Family':<45s} {'Count':>6s}  {'Example'}")
            print(f"  {'-'*45} {'-'*6}  {'-'*40}")
            for family in sorted(iis_families, key=lambda k: -len(iis_families[k])):
                members = iis_families[family]
                example = members[0] if members else ''
                print(f"  {family:<45s} {len(members):>6d}  {example}")

            if iis_var_bounds:
                print(f"\n  Variable bounds in IIS ({len(iis_var_bounds)}):")
                for vname, binfo in iis_var_bounds[:15]:
                    print(f"    {vname}: {binfo}")
                if len(iis_var_bounds) > 15:
                    print(f"    ... and {len(iis_var_bounds) - 15} more (see {iis_path})")

            print(f"\n  Tip: Open {iis_path} in a text editor for the full IIS.")

        except ImportError:
            print("  gurobipy not available for IIS. Install it or load the LP manually.")
            print(f"  LP file: {lp_path}")
        except Exception as e:
            print(f"  IIS computation failed: {e}")
    except Exception as e:
        print(f"  Could not write LP file for IIS: {e}")


def run_optimization(model, solver, data, planning_years=20,
                     transformer_edges=None):
    """Solve the model and print investment summary.

    Returns ``(results, solve_time, socp_stats)`` tuple.
    """
    model.solutions.clear()
    print("Cleared previous MIP start - forcing fresh solve")

    print_data_diagnostics(model, data)

    t_start = time.perf_counter()
    results = solver.solve(model, tee=True, symbolic_solver_labels=True)
    solve_time = time.perf_counter() - t_start

    term_cond = results.solver.termination_condition
    print(f"\nSolver termination condition: {term_cond}")

    socp_stats = None

    if term_cond != TerminationCondition.optimal:
        print("\n" + "!" * 60)
        if term_cond == TerminationCondition.infeasible:
            print("Model is infeasible. No primal solution available to validate.")
            print("Attempting to compute IIS (Irreducible Infeasible Subsystem)...")
            compute_iis(model)
        else:
            print(f"Solver did not reach an optimal solution (condition: {term_cond}).")
        print("!" * 60)
        return results, solve_time, socp_stats

    # Check numerical feasibility
    print("\n" + "=" * 60)
    print("   CHECKING SOLUTION FEASIBILITY")
    print("=" * 60)
    is_feasible = check_solution_feasibility(model, tol=1e-2, verbose=True)

    if is_feasible:
        optimal_cost = pyo.value(model.obj)
        print(f"\nOptimal Cost: {optimal_cost:,.2f} EUR")
        print("Solution found and numerically clean!\n")

        S_base = data["S_base"]

        # Batteries
        bat_installed = [(b, s) for (b, s) in model.bat_size_pairs
                         if pyo.value(model.z[b, s]) > 0.5]
        if bat_installed:
            print("Battery installations:")
            for b, s in bat_installed:
                print(f"   - Bus {b} - size option {s}")
        else:
            print("No new battery installations.")

        # Lines
        line_new = [(i, j, s) for (i, j, s) in model.line_size_pairs
                    if pyo.value(model.x[i, j, s]) > 0.5]
        line_par = [(i, j, s) for (i, j, s) in model.line_size_pairs
                    if pyo.value(model.p[i, j, s]) > 0.5]
        if line_new or line_par:
            print("Line reinforcements:")
            for i, j, s in line_new:
                print(f"   - New line     ({i} -> {j}) - size {s}")
            for i, j, s in line_par:
                print(f"   - Parallel line({i} -> {j}) - size {s}")
        else:
            print("No line reinforcements.")

        # Transformers
        if transformer_edges is None:
            transformer_edges = data["transformer_edges"]
        trf_replace = [(k, s) for (k, s) in model.trf_size_pairs
                       if pyo.value(model.y[k, s]) > 0.5]
        trf_parallel = [(k, s) for (k, s) in model.trf_size_pairs
                        if pyo.value(model.q[k, s]) > 0.5]
        if trf_replace or trf_parallel:
            print("Transformer reinforcements:")
            for k, s in trf_replace:
                i, j = transformer_edges[k]
                print(f"   - Replacement  {i} -> {j} (trafo {k}) - new size {s}")
            for k, s in trf_parallel:
                i, j = transformer_edges[k]
                print(f"   - Parallel     {i} -> {j} (trafo {k}) - added size {s}")
        else:
            print("No transformer reinforcements.")

        # Voltage
        v_values = [pyo.value(model.v[j, t]) for j in model.N for t in model.T]
        min_v = min(v_values) ** 0.5
        max_v = max(v_values) ** 0.5
        print(f"\nVoltage magnitude range: {min_v:.4f} - {max_v:.4f} p.u.")

        # Energy from slack
        slack_bus = data["slack_bus"]
        total_pg_mw = sum(pyo.value(model.PG[slack_bus, t]) for t in model.T)
        total_energy_mwh = total_pg_mw * S_base * pyo.value(model.Delta_t)
        print(f"Total energy supplied by slack bus: {total_energy_mwh:,.2f} MWh")

        # SOCP relaxation tightness
        from dnep.results import check_socp_relaxation
        socp_stats = check_socp_relaxation(model, data, solve_time=solve_time)

    else:
        print("\n" + "!" * 60)
        print("GUROBI SAYS 'OPTIMAL' BUT SOLUTION HAS BIG VIOLATIONS!")
        print("-> This is caused by bad input data (e.g. Ibase_k=0.0, missing params, etc.)")
        print("!" * 60)

    return results, solve_time, socp_stats
