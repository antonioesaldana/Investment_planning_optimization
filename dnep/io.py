"""
dnep.io
=======
Load grid data from Excel files into a plain data container.
"""

import os
import pandas as pd


def load_network_from_excel(path, S_base=100.0, V_base=100.0, E_base=100.0,
                            pev_unit=None):
    """
    Load grid topology, impedances, costs, and demand from an Excel file.

    Returns a plain ``dict`` with all network data needed by the model-building
    functions.  The dict keys mirror the original ``DNEP`` instance attributes.

    Parameters
    ----------
    path     : str   Path to the ``.xlsx`` file.
    S_base   : float Base power [MVA].
    V_base   : float Base voltage [kV].
    E_base   : float Base energy [MWh].
    pev_unit : str or None  Override PEV_max unit detection ('kW' or 'MW').

    Returns
    -------
    dict  with keys: buses, slack_bus, branches, transformers, trafo,
          transformer_edges, battery_candidates, times, line_sizes,
          transformer_sizes, battery_sizes, bus_of_battery,
          R, X, R_k, X_k, Ibase_l, Ibase_k, Il_sl, Ik_sk,
          Vmin, Vmax, Vref, PD, QD, PEV_max, rho_norm,
          eta_ch, eta_dis, Delta_t, Eini_b,
          Emin_b_sb, Emax_b_sb, Pch_max_b_sb, Pdis_max_b_sb, Pmax_b,
          length_km,
          Cinv_l_sl, Cop_l_sl, Cinv_prll_l_sl, Cop_prll_l_sl,
          Cinv_k_sk, Cop_k_sk, Cinv_prll_k_sk, Cop_prll_k_sk,
          Cinv_b_sb, Cop_b_sb, test_case_name
    """
    Z_base = (V_base ** 2) / S_base       # [ohm]
    I_base = S_base / V_base              # [kA]
    I_base_A = I_base * 1000.0            # [A]

    # Fixed parameters
    num_timesteps = 24
    times = list(range(num_timesteps))
    Vmin = 0.95
    Vmax = 1.05
    Vref = 1.0
    eta_ch = 0.95
    eta_dis = 0.95
    Delta_t = 1.0  # [h]

    rho_norm = {t: val for t, val in enumerate(
        [0, 0.1, 0, 0.05, 0, 0, 0.1, 0.3, 0.45, 0.425, 0.35, 0.3,
         0.42, 0.8, 0.85, 0.95, 1, 0.72, 0.7, 0.87, 0.38, 0.5, 0.23, 0.1]
    )}

    test_case_name = os.path.splitext(os.path.basename(path))[0]
    xls = pd.ExcelFile(path)

    # ── Buses ─────────────────────────────────────────────────────────────────
    buses_df = pd.read_excel(xls, sheet_name='buses', header=None)
    buses = [int(val) for val in buses_df.iloc[1:, 0].values]

    # ── Slack bus ─────────────────────────────────────────────────────────────
    slack_df = pd.read_excel(xls, sheet_name='slack_bus', header=None)
    slack_bus = int(slack_df.iloc[1, 0])

    # ── Branches ──────────────────────────────────────────────────────────────
    branches_df = pd.read_excel(xls, sheet_name='branches', header=0)
    branches = [(int(row['from_bus']), int(row['to_bus'])) for _, row in branches_df.iterrows()]
    R = {(int(row['from_bus']), int(row['to_bus'])): row['r_ohm_per_km'] * row['Lenght'] / Z_base
         for _, row in branches_df.iterrows()}
    X = {(int(row['from_bus']), int(row['to_bus'])): row['x_ohm_per_km'] * row['Lenght'] / Z_base
         for _, row in branches_df.iterrows()}
    Ibase_l = {(int(row['from_bus']), int(row['to_bus'])): row['Ibase_l'] / I_base_A
               for _, row in branches_df.iterrows()}
    length_km = {(int(row['from_bus']), int(row['to_bus'])): row['Lenght']
                 for _, row in branches_df.iterrows()}

    # ── Transformers ──────────────────────────────────────────────────────────
    transformers_df = pd.read_excel(xls, sheet_name='transformers', header=0)
    transformers = list(range(len(transformers_df)))
    trafo = [(int(row['from_bus']), int(row['to_bus'])) for _, row in transformers_df.iterrows()]
    Ibase_k = {idx: row['Ik_sk'] / I_base_A for idx, (_, row) in enumerate(transformers_df.iterrows())}
    R_k = {(int(row['from_bus']), int(row['to_bus'])): row['R'] / Z_base
           for _, row in transformers_df.iterrows()}
    X_k = {(int(row['from_bus']), int(row['to_bus'])): row['X'] / Z_base
           for _, row in transformers_df.iterrows()}
    transformer_edges = dict(zip(transformers, trafo))

    # ── PD (active demand) ────────────────────────────────────────────────────
    pd_df = pd.read_excel(xls, sheet_name='PD', header=0)
    PD = {(j, t): 0.0 for j in buses for t in times}
    for _, row in pd_df.iterrows():
        bus = int(row['bus'])
        for t in times:
            for col in pd_df.columns:
                try:
                    if int(col) == t and pd.notna(row[col]):
                        PD[(bus, t)] = float(row[col]) / S_base
                        break
                except (ValueError, TypeError):
                    continue

    # ── PEV_max (EV load) ─────────────────────────────────────────────────────
    pev_df = pd.read_excel(xls, sheet_name='PEV_max', header=0)
    raw_pev_max = {int(row['bus']): float(row['PEV_max']) for _, row in pev_df.iterrows()}

    peak_rho = max(rho_norm.values())
    total_base_peak_MW = max(
        sum(PD.get((j, t), 0.0) for j in buses) * S_base
        for t in times
    )
    total_ev_if_MW = sum(raw_pev_max.values()) * peak_rho
    total_ev_if_kW = total_ev_if_MW / 1000.0

    if pev_unit is not None:
        if pev_unit.lower() == 'kw':
            PEV_max = {bus: val / 1000.0 / S_base for bus, val in raw_pev_max.items()}
            print(f"  PEV_max: user specified kW. Total peak EV = {total_ev_if_kW:.2f} MW")
        else:
            PEV_max = {bus: val / S_base for bus, val in raw_pev_max.items()}
            print(f"  PEV_max: user specified MW. Total peak EV = {total_ev_if_MW:.2f} MW")
    elif total_base_peak_MW > 0 and total_ev_if_MW / total_base_peak_MW > 5.0:
        PEV_max = {bus: val / 1000.0 / S_base for bus, val in raw_pev_max.items()}
        print(f"  PEV_max auto-detect: treating as kW (EV/base ratio would be "
              f"{total_ev_if_MW/total_base_peak_MW:.0f}x if MW). "
              f"Total peak EV = {total_ev_if_kW:.2f} MW vs base = {total_base_peak_MW:.2f} MW")
    else:
        PEV_max = {bus: val / S_base for bus, val in raw_pev_max.items()}
        print(f"  PEV_max: treating as MW. Total peak EV = {total_ev_if_MW:.2f} MW "
              f"vs base = {total_base_peak_MW:.2f} MW")

    for bus in buses:
        if bus not in PEV_max:
            PEV_max[bus] = 0.0

    # ── QD (reactive demand) ──────────────────────────────────────────────────
    qd_df = pd.read_excel(xls, sheet_name='QD', header=0)
    QD = {(j, t): 0.0 for j in buses for t in times}
    for _, row in qd_df.iterrows():
        bus = int(row['bus'])
        for t in times:
            for col in qd_df.columns:
                try:
                    if int(col) == t and pd.notna(row[col]):
                        QD[(bus, t)] = float(row[col]) / S_base
                        break
                except (ValueError, TypeError):
                    continue

    # ── Line costs ────────────────────────────────────────────────────────────
    line_costs_df = pd.read_excel(xls, sheet_name='line_costs', header=0)
    line_specs = {}
    for _, row in line_costs_df.iterrows():
        s = int(row['name'].split()[-1])
        line_specs[s] = {
            'Il_sl':                 row['Il_sl'] / I_base_A,
            'Cinv_l_sl_per_km':      row['Cinv_l_sl_per_km'],
            'Cop_l_sl_per_km':       row['Cop_l_sl_per_km'],
            'Cinv_prll_l_sl_per_km': row['Cinv_prll_l_sl_per_km'],
            'Cop_prll_l_sl_per_km':  row['Cop_prll_l_sl_per_km'],
        }

    # ── Transformer costs ─────────────────────────────────────────────────────
    trf_costs_df = pd.read_excel(xls, sheet_name='transformer_costs', header=0)
    trf_specs = {}
    for _, row in trf_costs_df.iterrows():
        s = int(row['std_type'].split()[-1])
        trf_specs[s] = {
            'Ik_sk':           row['Ik_sk'] / I_base_A,
            'Cinv_k_sk':       row['Cinv_k_sk'],
            'Cop_k_sk':        row['Cop_k_sk'],
            'Cinv_prll_k_sk':  row['Cinv_prll_k_sk'],
            'Cop_prll_k_sk':   row['Cop_prll_k_sk'],
        }

    # ── Battery costs ─────────────────────────────────────────────────────────
    bat_costs_df = pd.read_excel(xls, sheet_name='battery_costs', header=0)
    battery_size_specs = {}
    for _, row in bat_costs_df.iterrows():
        s = int(row['std_type'].split()[-1])
        battery_size_specs[s] = {
            "Emin":  row['Emin'] / E_base,
            "Emax":  row['Emax'] / E_base,
            "Pch":   row['Pch'] / S_base,
            "Pdis":  row['Pdis'] / S_base,
            "Cinv":  row['Cinv'],
            "Cop":   row['Cop'],
        }

    # ── Other sheet (size counts) ─────────────────────────────────────────────
    other_df = pd.read_excel(xls, sheet_name='other', header=0)
    num_line_sizes = int(other_df['line_sizes'][0])
    num_transformer_sizes = int(other_df['transformer_sizes'][0])
    num_battery_sizes = int(other_df['battery_sizes'][0])

    # ── Set sizes ─────────────────────────────────────────────────────────────
    line_sizes = {branch: list(range(1, num_line_sizes + 1)) for branch in branches}
    transformer_sizes = {k: list(range(1, num_transformer_sizes + 1)) for k in transformers}

    # Battery candidates: buses with demand or EV load
    battery_candidates = [b for b in buses
                          if PEV_max.get(b, 0.0) > 0
                          or any(PD.get((b, t), 0.0) > 0 for t in times)]
    if not battery_candidates:
        battery_candidates = [b for b in buses if b != slack_bus]
    print(f"  Battery candidates: {len(battery_candidates)} of {len(buses)} buses "
          f"(filtered to buses with nonzero demand or EV load)")

    battery_sizes = {b: list(range(1, num_battery_sizes + 1)) for b in battery_candidates}
    bus_of_battery = {b: b for b in battery_candidates}

    # ── Build indexed cost/rating dicts ───────────────────────────────────────
    Il_sl = {(i, j, s): line_specs[s]['Il_sl']
             for (i, j) in branches for s in line_sizes[(i, j)]}
    Cinv_l_sl = {(i, j, s): line_specs[s]['Cinv_l_sl_per_km'] * length_km[(i, j)]
                 for (i, j) in branches for s in line_sizes[(i, j)]}
    Cop_l_sl = {(i, j, s): line_specs[s]['Cop_l_sl_per_km'] * length_km[(i, j)]
                for (i, j) in branches for s in line_sizes[(i, j)]}
    Cinv_prll_l_sl = {(i, j, s): line_specs[s]['Cinv_prll_l_sl_per_km'] * length_km[(i, j)]
                      for (i, j) in branches for s in line_sizes[(i, j)]}
    Cop_prll_l_sl = {(i, j, s): line_specs[s]['Cop_prll_l_sl_per_km'] * length_km[(i, j)]
                     for (i, j) in branches for s in line_sizes[(i, j)]}

    Ik_sk = {(k, s): trf_specs[s]['Ik_sk']
             for k in transformers for s in transformer_sizes[k]}
    Cinv_k_sk = {(k, s): trf_specs[s]['Cinv_k_sk']
                 for k in transformers for s in transformer_sizes[k]}
    Cop_k_sk = {(k, s): trf_specs[s]['Cop_k_sk']
                for k in transformers for s in transformer_sizes[k]}
    Cinv_prll_k_sk = {(k, s): trf_specs[s]['Cinv_prll_k_sk']
                      for k in transformers for s in transformer_sizes[k]}
    Cop_prll_k_sk = {(k, s): trf_specs[s]['Cop_prll_k_sk']
                     for k in transformers for s in transformer_sizes[k]}

    Emin_b_sb = {(b, s): battery_size_specs[s]["Emin"]
                 for b in battery_candidates for s in battery_sizes[b]}
    Emax_b_sb = {(b, s): battery_size_specs[s]["Emax"]
                 for b in battery_candidates for s in battery_sizes[b]}
    Pch_max_b_sb = {(b, s): battery_size_specs[s]["Pch"]
                    for b in battery_candidates for s in battery_sizes[b]}
    Pdis_max_b_sb = {(b, s): battery_size_specs[s]["Pdis"]
                     for b in battery_candidates for s in battery_sizes[b]}
    Cinv_b_sb = {(b, s): battery_size_specs[s]["Cinv"]
                 for b in battery_candidates for s in battery_sizes[b]}
    Cop_b_sb = {(b, s): battery_size_specs[s]["Cop"]
                for b in battery_candidates for s in battery_sizes[b]}
    max_battery_power = max(max(spec["Pch"], spec["Pdis"]) for spec in battery_size_specs.values())
    Pmax_b = {b: max_battery_power for b in battery_candidates}
    Eini_b = {b: 0.5 for b in battery_candidates}

    return dict(
        buses=buses, slack_bus=slack_bus, branches=branches,
        transformers=transformers, trafo=trafo,
        transformer_edges=transformer_edges,
        battery_candidates=battery_candidates,
        times=times,
        line_sizes=line_sizes, transformer_sizes=transformer_sizes,
        battery_sizes=battery_sizes, bus_of_battery=bus_of_battery,
        R=R, X=X, R_k=R_k, X_k=X_k,
        Ibase_l=Ibase_l, Ibase_k=Ibase_k,
        Il_sl=Il_sl, Ik_sk=Ik_sk,
        Vmin=Vmin, Vmax=Vmax, Vref=Vref,
        PD=PD, QD=QD, PEV_max=PEV_max, rho_norm=rho_norm,
        eta_ch=eta_ch, eta_dis=eta_dis, Delta_t=Delta_t,
        Eini_b=Eini_b,
        Emin_b_sb=Emin_b_sb, Emax_b_sb=Emax_b_sb,
        Pch_max_b_sb=Pch_max_b_sb, Pdis_max_b_sb=Pdis_max_b_sb,
        Pmax_b=Pmax_b, length_km=length_km,
        Cinv_l_sl=Cinv_l_sl, Cop_l_sl=Cop_l_sl,
        Cinv_prll_l_sl=Cinv_prll_l_sl, Cop_prll_l_sl=Cop_prll_l_sl,
        Cinv_k_sk=Cinv_k_sk, Cop_k_sk=Cop_k_sk,
        Cinv_prll_k_sk=Cinv_prll_k_sk, Cop_prll_k_sk=Cop_prll_k_sk,
        Cinv_b_sb=Cinv_b_sb, Cop_b_sb=Cop_b_sb,
        test_case_name=test_case_name,
        S_base=S_base, V_base=V_base, E_base=E_base,
        Z_base=Z_base, I_base=I_base, I_base_A=I_base_A,
    )
