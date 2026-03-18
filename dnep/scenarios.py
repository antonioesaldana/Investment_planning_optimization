"""
dnep.scenarios
==============
Synthetic 24-hour load/generation profiles and random expansion-scenario
generator for data centres, EV charging stations, and PV systems.
"""

import numpy as np


def dc_profile_24h():
    """Data-centre load profile (normalised 0--1).  Flat with slight night dip."""
    return [
        0.72, 0.70, 0.68, 0.68, 0.70, 0.75,
        0.82, 0.90, 0.95, 1.00, 1.00, 0.98,
        0.97, 1.00, 1.00, 0.98, 0.95, 0.92,
        0.88, 0.85, 0.82, 0.78, 0.76, 0.74,
    ]


def pv_profile_24h():
    """PV generation profile (normalised 0--1).  Bell curve, zero at night."""
    return [
        0.00, 0.00, 0.00, 0.00, 0.00, 0.02,
        0.10, 0.28, 0.55, 0.78, 0.92, 1.00,
        0.98, 0.93, 0.82, 0.65, 0.42, 0.18,
        0.04, 0.00, 0.00, 0.00, 0.00, 0.00,
    ]


def ev_profile_24h():
    """EV charging-station profile (normalised 0--1).  Evening peak."""
    return [
        0.15, 0.10, 0.08, 0.08, 0.10, 0.15,
        0.25, 0.30, 0.28, 0.22, 0.20, 0.22,
        0.25, 0.28, 0.30, 0.35, 0.50, 0.70,
        0.90, 1.00, 0.95, 0.75, 0.50, 0.30,
    ]


def generate_expansion_scenario(dnep, seed=None,
                                n_dc=0, n_ev=0, n_pv=0,
                                dc_cap_range=(0.5, 2.0),
                                ev_cap_range=(0.1, 0.5),
                                pv_cap_range=(0.2, 1.0)):
    """Generate a random expansion scenario and inject loads into *dnep*.

    Call **after** ``load_from_excel()`` and **before** ``create_parameters()``
    so the modified PD is picked up by the model.

    Returns
    -------
    dict  ``{"dc": {bus: {"capacity_mw", "profile"}}, "ev": …, "pv": …}``
    """
    rng = np.random.default_rng(seed)
    n_dc, n_ev, n_pv = min(n_dc, 3), min(n_ev, 3), min(n_pv, 3)
    total = n_dc + n_ev + n_pv
    if total > 9:
        excess = total - 9
        for _ in range(excess):
            if n_pv > 0:
                n_pv -= 1
            elif n_ev > 0:
                n_ev -= 1
            elif n_dc > 0:
                n_dc -= 1

    eligible = sorted(b for b in dnep.buses if b != dnep.slack_bus)
    n_needed = min(n_dc + n_ev + n_pv, len(eligible))
    chosen = rng.choice(eligible, size=n_needed, replace=False).tolist()

    scenario = {"dc": {}, "ev": {}, "pv": {}}
    idx = 0
    S = dnep.S_base
    dc_prof = dc_profile_24h()
    ev_prof = ev_profile_24h()
    pv_prof = pv_profile_24h()

    for _ in range(n_dc):
        if idx >= len(chosen):
            break
        b = chosen[idx]; idx += 1
        cap_mw = float(rng.uniform(*dc_cap_range))
        scenario["dc"][b] = {"capacity_mw": cap_mw, "profile": dc_prof}
        for t in dnep.times:
            dnep.PD[(b, t)] = dnep.PD.get((b, t), 0.0) + (cap_mw * dc_prof[t]) / S

    for _ in range(n_ev):
        if idx >= len(chosen):
            break
        b = chosen[idx]; idx += 1
        cap_mw = float(rng.uniform(*ev_cap_range))
        scenario["ev"][b] = {"capacity_mw": cap_mw, "profile": ev_prof}
        for t in dnep.times:
            dnep.PD[(b, t)] = dnep.PD.get((b, t), 0.0) + (cap_mw * ev_prof[t]) / S

    for _ in range(n_pv):
        if idx >= len(chosen):
            break
        b = chosen[idx]; idx += 1
        cap_mw = float(rng.uniform(*pv_cap_range))
        scenario["pv"][b] = {"capacity_mw": cap_mw, "profile": pv_prof}
        for t in dnep.times:
            dnep.PD[(b, t)] = dnep.PD.get((b, t), 0.0) - (cap_mw * pv_prof[t]) / S

    print(f"[SCENARIO] DC={n_dc} buses {list(scenario['dc'].keys())}  "
          f"EV={n_ev} buses {list(scenario['ev'].keys())}  "
          f"PV={n_pv} buses {list(scenario['pv'].keys())}")
    return scenario
