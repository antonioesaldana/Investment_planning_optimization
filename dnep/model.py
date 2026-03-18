"""
dnep.model
==========
Build the Pyomo model skeleton: sets, parameters, variables, and objective.
"""

import pyomo.environ as pyo


def build_sets(model, data):
    """Create all Pyomo sets on *model* using data from ``load_network_from_excel``."""
    model.N = pyo.Set(initialize=data["buses"])
    model.L = pyo.Set(initialize=data["branches"], dimen=2)
    model.K = pyo.Set(initialize=data["transformers"])
    model.B = pyo.Set(initialize=data["battery_candidates"])
    model.T = pyo.Set(initialize=data["times"], ordered=True)
    model.L_K = pyo.Set(initialize=data["branches"] + data["trafo"], dimen=2)

    print("Creating derived sets...")

    line_size_pairs_list = []
    for (i, j) in data["branches"]:
        for s in data["line_sizes"].get((i, j), []):
            line_size_pairs_list.append((i, j, s))
    print(f"  Line size pairs: {len(line_size_pairs_list)}")
    model.line_size_pairs = pyo.Set(dimen=3, initialize=line_size_pairs_list)

    trf_size_pairs_list = [(k, s)
                           for k in data["transformers"]
                           for s in data["transformer_sizes"].get(k, [])]
    print(f"  Transformer size pairs: {len(trf_size_pairs_list)}")
    model.trf_size_pairs = pyo.Set(dimen=2, initialize=trf_size_pairs_list)

    bat_size_pairs_list = [(b, s)
                           for b in data["battery_candidates"]
                           for s in data["battery_sizes"].get(b, [])]
    print(f"  Battery size pairs: {len(bat_size_pairs_list)}")
    model.bat_size_pairs = pyo.Set(dimen=2, initialize=bat_size_pairs_list)


def build_parameters(model, data, M_P=100.0, M_Q=100.0, M_I=100.0):
    """Create all Pyomo parameters on *model*."""
    model.R = pyo.Param(model.L_K, initialize=data["R"] | data["R_k"])
    model.X = pyo.Param(model.L_K, initialize=data["X"] | data["X_k"])
    model.Ibase_l = pyo.Param(model.L, initialize=data["Ibase_l"])
    model.Ibase_k = pyo.Param(model.K, initialize=data["Ibase_k"])
    model.Il_sl = pyo.Param(model.line_size_pairs, initialize=data["Il_sl"])
    model.Ik_sk = pyo.Param(model.trf_size_pairs, initialize=data["Ik_sk"])
    model.Vmin = pyo.Param(initialize=data["Vmin"])
    model.Vmax = pyo.Param(initialize=data["Vmax"])
    model.Vref = pyo.Param(initialize=data["Vref"])
    model.PD = pyo.Param(model.N, model.T, initialize=data["PD"])
    model.QD = pyo.Param(model.N, model.T, initialize=data["QD"])
    model.PEV_max = pyo.Param(model.N, initialize=data["PEV_max"])
    model.rho_norm = pyo.Param(model.T, initialize=data["rho_norm"])
    model.eta_ch = pyo.Param(initialize=data["eta_ch"])
    model.eta_dis = pyo.Param(initialize=data["eta_dis"])
    model.Delta_t = pyo.Param(initialize=data["Delta_t"])
    model.Eini_b = pyo.Param(model.B, initialize=data["Eini_b"])
    model.Emin_b_sb = pyo.Param(model.bat_size_pairs, initialize=data["Emin_b_sb"])
    model.Emax_b_sb = pyo.Param(model.bat_size_pairs, initialize=data["Emax_b_sb"])
    model.Pch_max_b_sb = pyo.Param(model.bat_size_pairs, initialize=data["Pch_max_b_sb"])
    model.Pdis_max_b_sb = pyo.Param(model.bat_size_pairs, initialize=data["Pdis_max_b_sb"])
    model.Pmax_b = pyo.Param(model.B, initialize=data["Pmax_b"])
    model.Cinv_l_sl = pyo.Param(model.line_size_pairs, initialize=data["Cinv_l_sl"])
    model.Cop_l_sl = pyo.Param(model.line_size_pairs, initialize=data["Cop_l_sl"])
    model.Cinv_prll_l_sl = pyo.Param(model.line_size_pairs, initialize=data["Cinv_prll_l_sl"])
    model.Cop_prll_l_sl = pyo.Param(model.line_size_pairs, initialize=data["Cop_prll_l_sl"])
    model.Cinv_k_sk = pyo.Param(model.trf_size_pairs, initialize=data["Cinv_k_sk"])
    model.Cop_k_sk = pyo.Param(model.trf_size_pairs, initialize=data["Cop_k_sk"])
    model.Cinv_prll_k_sk = pyo.Param(model.trf_size_pairs, initialize=data["Cinv_prll_k_sk"])
    model.Cop_prll_k_sk = pyo.Param(model.trf_size_pairs, initialize=data["Cop_prll_k_sk"])
    model.Cinv_b_sb = pyo.Param(model.bat_size_pairs, initialize=data["Cinv_b_sb"])
    model.Cop_b_sb = pyo.Param(model.bat_size_pairs, initialize=data["Cop_b_sb"])
    model.slack_bus = data["slack_bus"]
    model.bus_of_battery = data["bus_of_battery"]

    # Big-M parameters
    model.M_P = pyo.Param(initialize=M_P)
    model.M_Q = pyo.Param(initialize=M_Q)
    model.M_I = pyo.Param(initialize=M_I)


def build_variables(model):
    """Create all Pyomo decision variables on *model*."""
    model.x = pyo.Var(model.line_size_pairs, domain=pyo.Binary)        # new line
    model.p = pyo.Var(model.line_size_pairs, domain=pyo.Binary)        # parallel line
    model.y = pyo.Var(model.trf_size_pairs, domain=pyo.Binary)         # new transformer
    model.q = pyo.Var(model.trf_size_pairs, domain=pyo.Binary)         # parallel transformer
    model.z = pyo.Var(model.bat_size_pairs, domain=pyo.Binary)         # battery
    model.u = pyo.Var(model.B, model.T, domain=pyo.Binary)             # charge/discharge mode

    model.exists_l = pyo.Var(model.L, domain=pyo.Binary)
    model.exists_k = pyo.Var(model.K, domain=pyo.Binary)
    model.exists_bat = pyo.Var(model.B, domain=pyo.Binary)

    model.PG = pyo.Var([model.slack_bus], model.T)
    model.QG = pyo.Var([model.slack_bus], model.T)
    model.Pij = pyo.Var(model.L_K, model.T)
    model.Qij = pyo.Var(model.L_K, model.T)
    model.i_l = pyo.Var(model.L_K, model.T, domain=pyo.NonNegativeReals)
    model.i_k = pyo.Var(model.K, model.T, domain=pyo.NonNegativeReals)
    model.v = pyo.Var(model.N, model.T, domain=pyo.NonNegativeReals)
    model.E = pyo.Var(model.B, model.T, domain=pyo.NonNegativeReals)
    model.Pch = pyo.Var(model.B, model.T, domain=pyo.NonNegativeReals)
    model.Pdis = pyo.Var(model.B, model.T, domain=pyo.NonNegativeReals)


def build_objective(model, planning_years=20):
    """Add the cost-minimisation objective to *model*."""
    Y = planning_years

    def _obj_rule(m):
        cost_lines_new = sum(
            (m.Cinv_l_sl[i, j, s] + Y * m.Cop_l_sl[i, j, s]) * m.x[i, j, s]
            for (i, j, s) in m.line_size_pairs)
        cost_lines_prll = sum(
            (m.Cinv_prll_l_sl[i, j, s] + Y * m.Cop_prll_l_sl[i, j, s]) * m.p[i, j, s]
            for (i, j, s) in m.line_size_pairs)
        cost_trf_new = sum(
            (m.Cinv_k_sk[k, s] + Y * m.Cop_k_sk[k, s]) * m.y[k, s]
            for (k, s) in m.trf_size_pairs)
        cost_trf_prll = sum(
            (m.Cinv_prll_k_sk[k, s] + Y * m.Cop_prll_k_sk[k, s]) * m.q[k, s]
            for (k, s) in m.trf_size_pairs)
        cost_bat = sum(
            (m.Cinv_b_sb[b, s] + Y * m.Cop_b_sb[b, s]) * m.z[b, s]
            for (b, s) in m.bat_size_pairs)
        return cost_lines_new + cost_lines_prll + cost_trf_new + cost_trf_prll + cost_bat

    model.obj = pyo.Objective(rule=_obj_rule, sense=pyo.minimize)
