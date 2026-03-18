"""
dnep.constraints
================
All constraint families for the SOCP-BFM DNEP model.

Every public function receives ``(model, data)`` and adds a constraint
component directly onto ``model``.  The helper ``build_all_constraints``
registers every constraint in the canonical order.
"""

import pyomo.environ as pyo


# ══════════════════════════════════════════════════════════════════════════════
#  DESIGN CONSTRAINTS
# ══════════════════════════════════════════════════════════════════════════════

def add_one_size_constraints(model, data):
    """(2)–(4): At most one size selected per line / transformer / battery."""
    line_sizes = data["line_sizes"]
    transformer_sizes = data["transformer_sizes"]
    battery_sizes = data["battery_sizes"]

    def _one_size_line_new(m, i, j):
        return sum(m.x[i, j, s] for s in line_sizes.get((i, j), [])) <= 1

    def _one_size_line_prll(m, i, j):
        return sum(m.p[i, j, s] for s in line_sizes.get((i, j), [])) <= 1

    def _one_size_trf_new(m, k):
        return sum(m.y[k, s] for s in transformer_sizes[k]) <= 1

    def _one_size_trf_prll(m, k):
        return sum(m.q[k, s] for s in transformer_sizes[k]) <= 1

    def _one_size_bat(m, b):
        return sum(m.z[b, s] for s in battery_sizes[b]) <= 1

    model.one_size_line_new_con = pyo.Constraint(model.L, rule=_one_size_line_new)
    model.one_size_line_prll_con = pyo.Constraint(model.L, rule=_one_size_line_prll)
    model.one_size_trf_new_con = pyo.Constraint(model.K, rule=_one_size_trf_new)
    model.one_size_trf_prll_con = pyo.Constraint(model.K, rule=_one_size_trf_prll)
    model.one_size_bat_con = pyo.Constraint(model.B, rule=_one_size_bat)


# ══════════════════════════════════════════════════════════════════════════════
#  POWER BALANCE CONSTRAINTS
# ══════════════════════════════════════════════════════════════════════════════

def add_power_balance_constraints(model, data):
    """(5)–(7): Slack injection + nodal active/reactive power balance."""

    def _slack_active(m, t):
        return m.PG[m.slack_bus, t] == sum(m.Pij[n, j, t] for n, j in m.L_K if n == m.slack_bus)

    def _slack_reactive(m, t):
        return m.QG[m.slack_bus, t] == sum(m.Qij[n, j, t] for n, j in m.L_K if n == m.slack_bus)

    def _active_balance(m, j, t):
        if j == m.slack_bus:
            return pyo.Constraint.Skip
        incoming = sum(m.Pij[i, j, t] for i, _j in m.L_K if _j == j)
        outgoing = sum(m.Pij[j, k, t] for _j, k in m.L_K if _j == j)
        ev_load = m.PEV_max[j] * m.rho_norm[t]
        losses = sum(m.R[i_in, j] * m.i_l[i_in, j, t] for i_in, _j in m.L_K if _j == j)
        bat_term = sum((m.Pch[b, t] - m.Pdis[b, t]) for b in m.B if m.bus_of_battery[b] == j)
        return incoming == outgoing + m.PD[j, t] + ev_load + losses + bat_term

    def _reactive_balance(m, j, t):
        if j == m.slack_bus:
            return pyo.Constraint.Skip
        incoming = sum(m.Qij[i, j, t] for i, _j in m.L_K if _j == j)
        outgoing = sum(m.Qij[j, k, t] for _j, k in m.L_K if _j == j)
        losses = sum(m.X[i_in, j] * m.i_l[i_in, j, t] for i_in, _j in m.L_K if _j == j)
        return incoming == outgoing + m.QD[j, t] + losses

    model.slack_active_con = pyo.Constraint(model.T, rule=_slack_active)
    model.slack_reactive_con = pyo.Constraint(model.T, rule=_slack_reactive)
    model.active_balance_con = pyo.Constraint(model.N, model.T, rule=_active_balance)
    model.reactive_balance_con = pyo.Constraint(model.N, model.T, rule=_reactive_balance)


# ══════════════════════════════════════════════════════════════════════════════
#  VOLTAGE CONSTRAINTS
# ══════════════════════════════════════════════════════════════════════════════

def add_voltage_constraints(model, data):
    """(8)–(10): Voltage drop (lines + transformers), limits, slack reference."""
    transformer_edges = data["transformer_edges"]

    def _voltage_drop(m, i, j, t):
        losses_term = (m.R[i, j] ** 2 + m.X[i, j] ** 2) * m.i_l[i, j, t]
        return m.v[j, t] == m.v[i, t] - 2 * (m.R[i, j] * m.Pij[i, j, t] + m.X[i, j] * m.Qij[i, j, t]) + losses_term

    def _voltage_dropK(m, k, t):
        i, j = transformer_edges[k]
        losses_term = (m.R[i, j] ** 2 + m.X[i, j] ** 2) * m.i_l[i, j, t]
        return m.v[j, t] == m.v[i, t] - 2 * (m.R[i, j] * m.Pij[i, j, t] + m.X[i, j] * m.Qij[i, j, t]) + losses_term

    def _voltage_limits(m, j, t):
        return pyo.inequality(m.Vmin ** 2, m.v[j, t], m.Vmax ** 2)

    def _slack_voltage(m, t):
        return m.v[m.slack_bus, t] == m.Vref ** 2

    model.voltage_drop_con = pyo.Constraint(model.L, model.T, rule=_voltage_drop)
    model.voltage_dropK_con = pyo.Constraint(model.K, model.T, rule=_voltage_dropK)
    model.voltage_limits_con = pyo.Constraint(model.N, model.T, rule=_voltage_limits)
    model.slack_voltage_con = pyo.Constraint(model.T, rule=_slack_voltage)


# ══════════════════════════════════════════════════════════════════════════════
#  SOCP CONSTRAINTS
# ══════════════════════════════════════════════════════════════════════════════

def add_socp_constraints(model, data):
    """(11): SOC relaxation  P² + Q² <= v · ℓ  and transformer current link."""
    transformer_edges = data["transformer_edges"]

    def _soc_power_flow(m, i, j, t):
        return m.Pij[i, j, t] ** 2 + m.Qij[i, j, t] ** 2 <= m.v[i, t] * m.i_l[i, j, t]

    def _soc_power_flowK(m, k, t):
        i, j = transformer_edges[k]
        return m.Pij[i, j, t] ** 2 + m.Qij[i, j, t] ** 2 <= m.v[i, t] * m.i_l[i, j, t]

    def _transformer_current(m, k, t):
        i, j = transformer_edges[k]
        return m.i_l[i, j, t] == m.i_k[k, t]

    model.soc_power_flow_con = pyo.Constraint(model.L, model.T, rule=_soc_power_flow)
    model.soc_power_flowK_con = pyo.Constraint(model.K, model.T, rule=_soc_power_flowK)
    model.transformer_current_con = pyo.Constraint(model.K, model.T, rule=_transformer_current)


# ══════════════════════════════════════════════════════════════════════════════
#  THERMAL CONSTRAINTS
# ══════════════════════════════════════════════════════════════════════════════

def add_thermal_constraints(model, data):
    """(12)–(13): Current limits — 70% for lines, 90% for transformers."""
    line_sizes = data["line_sizes"]
    transformer_sizes = data["transformer_sizes"]
    transformer_edges = data["transformer_edges"]

    def _current_limit_line(m, i, j, t):
        size_list = line_sizes.get((i, j), [])
        base_current = m.Ibase_l[i, j]
        upgrade_term = sum((m.Il_sl[i, j, s] - base_current) * m.x[i, j, s] for s in size_list)
        prll_term = sum(m.Il_sl[i, j, s] * m.p[i, j, s] for s in size_list)
        return m.i_l[i, j, t] <= (0.7 * (base_current + upgrade_term + prll_term)) ** 2

    def _current_limit_trf(m, k, t):
        i, j = transformer_edges[k]
        size_list = transformer_sizes.get(k, [])
        base_current = m.Ibase_k[k]
        upgrade_term = sum((m.Ik_sk[k, s] - base_current) * m.y[k, s] for s in size_list)
        prll_term = sum(m.Ik_sk[k, s] * m.q[k, s] for s in size_list)
        return m.i_l[i, j, t] <= (0.9 * (base_current + upgrade_term + prll_term)) ** 2

    model.current_limit_line_con = pyo.Constraint(model.L, model.T, rule=_current_limit_line)
    model.current_limit_trf_con = pyo.Constraint(model.K, model.T, rule=_current_limit_trf)


# ══════════════════════════════════════════════════════════════════════════════
#  BATTERY CONSTRAINTS
# ══════════════════════════════════════════════════════════════════════════════

def add_battery_constraints(model, data):
    """(14)–(18): Energy balance, limits, charge/discharge bounds, SOC periodicity."""
    battery_sizes = data["battery_sizes"]

    def _battery_energy(m, b, t):
        if t == m.T.first():
            initial_energy = sum(m.Eini_b[b] * m.Emax_b_sb[b, s] * m.z[b, s] for s in battery_sizes[b])
            prev_E = initial_energy
        else:
            prev_E = m.E[b, m.T.prev(t)]
        return m.E[b, t] == prev_E + (m.eta_ch * m.Pch[b, t] - (1 / m.eta_dis) * m.Pdis[b, t]) * m.Delta_t

    def _battery_energy_min(m, b, t):
        return m.E[b, t] >= sum(m.Emin_b_sb[b, s] * m.z[b, s] for s in battery_sizes[b])

    def _battery_energy_max(m, b, t):
        return m.E[b, t] <= sum(m.Emax_b_sb[b, s] * m.z[b, s] for s in battery_sizes[b])

    def _charge_limit(m, b, t):
        return m.Pch[b, t] <= sum(m.Pch_max_b_sb[b, s] * m.z[b, s] for s in battery_sizes[b])

    def _discharge_limit(m, b, t):
        return m.Pdis[b, t] <= sum(m.Pdis_max_b_sb[b, s] * m.z[b, s] for s in battery_sizes[b])

    def _battery_soc_periodicity(m, b):
        initial_energy = sum(m.Eini_b[b] * m.Emax_b_sb[b, s] * m.z[b, s] for s in battery_sizes[b])
        return m.E[b, m.T.last()] >= initial_energy

    model.battery_energy_con = pyo.Constraint(model.B, model.T, rule=_battery_energy)
    model.battery_energy_min_con = pyo.Constraint(model.B, model.T, rule=_battery_energy_min)
    model.battery_energy_max_con = pyo.Constraint(model.B, model.T, rule=_battery_energy_max)
    model.charge_limit_con = pyo.Constraint(model.B, model.T, rule=_charge_limit)
    model.discharge_limit_con = pyo.Constraint(model.B, model.T, rule=_discharge_limit)
    model.battery_soc_periodicity_con = pyo.Constraint(model.B, rule=_battery_soc_periodicity)


# ══════════════════════════════════════════════════════════════════════════════
#  BIG-M CONSTRAINTS
# ══════════════════════════════════════════════════════════════════════════════

def add_bigm_constraints(model, data):
    """(20)–(27): Existence indicators, flow gating, and force-upgrade logic."""
    line_sizes = data["line_sizes"]
    transformer_sizes = data["transformer_sizes"]
    transformer_edges = data["transformer_edges"]

    # (20)–(21): Base lines/transformers always exist
    def _line_existence_base(m, i, j):
        return m.exists_l[i, j] == 1

    def _transformer_existence_base(m, k):
        return m.exists_k[k] == 1

    # (22): Big-M for active power flow — lines
    def _bigM_line_active_pos(m, i, j, t):
        return m.Pij[i, j, t] <= m.M_P * m.exists_l[i, j]

    def _bigM_line_active_neg(m, i, j, t):
        return m.Pij[i, j, t] >= -m.M_P * m.exists_l[i, j]

    # (23): Big-M for reactive power flow — lines
    def _bigM_line_reactive_pos(m, i, j, t):
        return m.Qij[i, j, t] <= m.M_Q * m.exists_l[i, j]

    def _bigM_line_reactive_neg(m, i, j, t):
        return m.Qij[i, j, t] >= -m.M_Q * m.exists_l[i, j]

    # (24): Big-M for current — lines
    def _bigM_line_current(m, i, j, t):
        return m.i_l[i, j, t] <= m.M_I * m.exists_l[i, j]

    # (25)–(26): Big-M for transformer flows
    def _bigM_trf_active_pos(m, k, t):
        i, j = transformer_edges[k]
        return m.Pij[i, j, t] <= m.M_P * m.exists_k[k]

    def _bigM_trf_active_neg(m, k, t):
        i, j = transformer_edges[k]
        return m.Pij[i, j, t] >= -m.M_P * m.exists_k[k]

    def _bigM_trf_reactive_pos(m, k, t):
        i, j = transformer_edges[k]
        return m.Qij[i, j, t] <= m.M_Q * m.exists_k[k]

    def _bigM_trf_reactive_neg(m, k, t):
        i, j = transformer_edges[k]
        return m.Qij[i, j, t] >= -m.M_Q * m.exists_k[k]

    # (27): Force upgrade when current exceeds base rating
    def _force_upgrade_line(m, i, j, t):
        base_current = m.Ibase_l[i, j]
        size_list = line_sizes.get((i, j), [])
        has_upgrade = sum(m.x[i, j, s] + m.p[i, j, s] for s in size_list)
        return m.i_l[i, j, t] <= base_current ** 2 + m.M_I * has_upgrade

    def _force_upgrade_trf(m, k, t):
        i, j = transformer_edges[k]
        base_current = m.Ibase_k[k]
        size_list = transformer_sizes.get(k, [])
        has_upgrade = sum(m.y[k, s] + m.q[k, s] for s in size_list)
        return m.i_l[i, j, t] <= base_current ** 2 + m.M_I * has_upgrade

    print("Adding Big-M constraints...")
    model.line_existence_con = pyo.Constraint(model.L, rule=_line_existence_base)
    model.transformer_existence_con = pyo.Constraint(model.K, rule=_transformer_existence_base)

    model.bigM_line_active_pos_con = pyo.Constraint(model.L, model.T, rule=_bigM_line_active_pos)
    model.bigM_line_active_neg_con = pyo.Constraint(model.L, model.T, rule=_bigM_line_active_neg)
    model.bigM_line_reactive_pos_con = pyo.Constraint(model.L, model.T, rule=_bigM_line_reactive_pos)
    model.bigM_line_reactive_neg_con = pyo.Constraint(model.L, model.T, rule=_bigM_line_reactive_neg)
    model.bigM_line_current_con = pyo.Constraint(model.L, model.T, rule=_bigM_line_current)

    model.bigM_trf_active_pos_con = pyo.Constraint(model.K, model.T, rule=_bigM_trf_active_pos)
    model.bigM_trf_active_neg_con = pyo.Constraint(model.K, model.T, rule=_bigM_trf_active_neg)
    model.bigM_trf_reactive_pos_con = pyo.Constraint(model.K, model.T, rule=_bigM_trf_reactive_pos)
    model.bigM_trf_reactive_neg_con = pyo.Constraint(model.K, model.T, rule=_bigM_trf_reactive_neg)

    model.force_upgrade_line_con = pyo.Constraint(model.L, model.T, rule=_force_upgrade_line)
    model.force_upgrade_trf_con = pyo.Constraint(model.K, model.T, rule=_force_upgrade_trf)


def add_battery_bigm_constraints(model, data):
    """(28)–(33): Battery existence gating and charge/discharge exclusivity."""
    battery_sizes = data["battery_sizes"]

    def _battery_existence(m, b):
        return m.exists_bat[b] == sum(m.z[b, s] for s in battery_sizes[b])

    def _bigM_battery_energy_max(m, b, t):
        return m.E[b, t] <= 100.0 * m.exists_bat[b]

    def _bigM_battery_charge(m, b, t):
        return m.Pch[b, t] <= m.Pmax_b[b] * m.exists_bat[b]

    def _bigM_battery_discharge(m, b, t):
        return m.Pdis[b, t] <= m.Pmax_b[b] * m.exists_bat[b]

    def _charge_mode_improved(m, b, t):
        return m.Pch[b, t] <= m.u[b, t] * m.Pmax_b[b]

    def _discharge_mode_improved(m, b, t):
        return m.Pdis[b, t] <= (1 - m.u[b, t]) * m.Pmax_b[b]

    def _no_mode_without_battery(m, b, t):
        return m.u[b, t] <= m.exists_bat[b]

    print("Adding battery Big-M constraints...")
    model.battery_existence_con = pyo.Constraint(model.B, rule=_battery_existence)
    model.bigM_battery_energy_max_con = pyo.Constraint(model.B, model.T, rule=_bigM_battery_energy_max)
    model.bigM_battery_charge_con = pyo.Constraint(model.B, model.T, rule=_bigM_battery_charge)
    model.bigM_battery_discharge_con = pyo.Constraint(model.B, model.T, rule=_bigM_battery_discharge)
    model.charge_mode_improved_con = pyo.Constraint(model.B, model.T, rule=_charge_mode_improved)
    model.discharge_mode_improved_con = pyo.Constraint(model.B, model.T, rule=_discharge_mode_improved)
    model.no_mode_without_battery_con = pyo.Constraint(model.B, model.T, rule=_no_mode_without_battery)
    print("All constraints added.")


# ══════════════════════════════════════════════════════════════════════════════
#  ORCHESTRATOR
# ══════════════════════════════════════════════════════════════════════════════

def build_all_constraints(model, data):
    """Register every constraint family in the canonical order."""
    add_one_size_constraints(model, data)
    add_power_balance_constraints(model, data)
    add_voltage_constraints(model, data)
    add_socp_constraints(model, data)
    add_thermal_constraints(model, data)
    add_battery_constraints(model, data)
    add_bigm_constraints(model, data)
    add_battery_bigm_constraints(model, data)
