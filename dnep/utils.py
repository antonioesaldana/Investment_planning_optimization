"""
dnep.utils
==========
Colour maps, layout algorithms, and small helper functions used across modules.
"""

import math
from collections import deque

import pyomo.environ as pyo


# ─────────────────────────────────────────────────────────────────────────────
#  Colour helpers
# ─────────────────────────────────────────────────────────────────────────────

def loading_color(pct):
    """Return an rgb() CSS string for a line/transformer loading percentage.

    0 %  → deep green   (#1a9641)
    50 % → yellow-green  (#a6d96a)
    80 % → orange        (#fdae61)
    100% → red           (#d7191c)
    >100% → dark red     (#a50026)
    """
    _STOPS = [
        (0,   (26, 150, 65)),
        (50,  (166, 217, 106)),
        (80,  (253, 174, 97)),
        (100, (215, 25, 28)),
        (150, (165, 0, 38)),
    ]
    pct = max(0.0, pct)
    for idx in range(len(_STOPS) - 1):
        lo_p, lo_c = _STOPS[idx]
        hi_p, hi_c = _STOPS[idx + 1]
        if pct <= hi_p:
            frac = (pct - lo_p) / max(hi_p - lo_p, 1e-9)
            r = int(lo_c[0] + frac * (hi_c[0] - lo_c[0]))
            g = int(lo_c[1] + frac * (hi_c[1] - lo_c[1]))
            b = int(lo_c[2] + frac * (hi_c[2] - lo_c[2]))
            return f"rgb({r},{g},{b})"
    return "rgb(165,0,38)"


def voltage_color(v_pu, vmin=0.95, vmax=1.05):
    """Return an rgb() CSS string for a bus voltage magnitude.

    Within [0.97, 1.03]  → green (healthy)
    Near limits          → yellow / orange
    Outside [vmin, vmax] → red (violation)
    """
    dev = abs(v_pu - 1.0)
    if v_pu < vmin or v_pu > vmax:
        return "rgb(215,25,28)"     # violation
    if dev < 0.015:
        return "rgb(26,150,65)"     # very healthy
    if dev < 0.03:
        return "rgb(166,217,106)"   # mild deviation
    return "rgb(253,174,97)"        # close to limit


# ─────────────────────────────────────────────────────────────────────────────
#  File-name helpers
# ─────────────────────────────────────────────────────────────────────────────

import os

def grid_name_from_file(data_file):
    """Derive a human-readable grid name from the data file path.

    Examples
    --------
    'Data_CT_941.xlsx'  ->  'CT 941'
    'Data_IEEE33.xlsx'  ->  'IEEE33'
    'my_network.xlsx'   ->  'my network'
    """
    base = os.path.splitext(os.path.basename(data_file))[0]
    if base.lower().startswith("data_"):
        base = base[5:]
    return base.replace("_", " ")


# ─────────────────────────────────────────────────────────────────────────────
#  Pyomo safe-value reader
# ─────────────────────────────────────────────────────────────────────────────

def safe_val(var_ref, default=0.0):
    """Read a Pyomo variable value; return *default* on any error."""
    try:
        v = pyo.value(var_ref, exception=False)
        return v if v is not None else default
    except Exception:
        return default


# ─────────────────────────────────────────────────────────────────────────────
#  Radial-feeder layout algorithm
# ─────────────────────────────────────────────────────────────────────────────

def radial_feeder_pos(G, root, feeder_step=2.5, branch_spread=0.55, seed=42,
                      trafo_buses=None):
    """
    Compute (x, y) positions that mimic a realistic distribution network.

    The root (substation / external grid) sits at the top.  Direct children
    of the root that are transformer endpoints are placed *compactly* right
    below it so that the visual sequence  External Grid → Transformer → Bus
    has no white-space gap.

    Parameters
    ----------
    G              : networkx.Graph  (connected, tree-like from root)
    root           : hashable        slack / substation node
    feeder_step    : float           nominal segment length per depth level
    branch_spread  : float           cone half-angle (rad) for lateral branches
    seed           : int             random seed for reproducible jitter
    trafo_buses    : set | None      buses on the far side of a transformer

    Returns
    -------
    dict {node: (x, y)}
    """
    import random
    rng = random.Random(seed)
    if trafo_buses is None:
        trafo_buses = set()

    # ── BFS structure ─────────────────────────────────────────────────────────
    parent       = {root: None}
    children_map = {root: []}
    bfs_order    = [root]
    queue = deque([root])

    while queue:
        v = queue.popleft()
        for u in G.neighbors(v):
            if u not in parent:
                parent[u]       = v
                children_map[u] = []
                children_map[v].append(u)
                bfs_order.append(u)
                queue.append(u)

    depth = {root: 0}
    for v in bfs_order[1:]:
        depth[v] = depth[parent[v]] + 1

    pos      = {root: (0.0, 0.0)}
    node_dir = {}   # primary heading angle (radians) for every non-root node

    # ── Spread root's direct children downward (not full 360°) ───────────────
    top_children = children_map[root]
    n_top = len(top_children)
    for i, c in enumerate(top_children):
        if n_top == 1:
            angle = math.pi / 2          # straight down
        else:
            fan_range = min(math.pi * 1.3, math.pi * (0.5 + 0.25 * n_top))
            angle = (math.pi / 2) - fan_range / 2 + fan_range * i / (n_top - 1)
        node_dir[c] = angle

    # ── Place every node in BFS order ─────────────────────────────────────────
    for v in bfs_order[1:]:
        p      = parent[v]
        px, py = pos[p]
        d      = depth[v]
        angle  = node_dir[v]

        if d == 1 and v in trafo_buses:
            step   = feeder_step * 0.22
            jitter = 0.0
        elif d == 1:
            step   = feeder_step * 0.5
            jitter = 0.0
        else:
            step = feeder_step / (1.0 + 0.22 * (d - 2))
            step = max(step, feeder_step * 0.30)
            perp   = angle + math.pi / 2
            jitter = rng.uniform(-0.18, 0.18) * step

        perp = angle + math.pi / 2
        pos[v] = (
            px + step * math.cos(angle) + jitter * math.cos(perp),
            py - step * math.sin(angle) + jitter * math.sin(perp),
        )

        # ── Assign headings to v's children ───────────────────────────────────
        n_c = len(children_map[v])
        if n_c == 0:
            continue
        elif n_c == 1:
            node_dir[children_map[v][0]] = angle + rng.uniform(-0.10, 0.10)
        else:
            for idx, child in enumerate(children_map[v]):
                if idx == 0:
                    node_dir[child] = angle + rng.uniform(-0.05, 0.05)
                else:
                    sign  = 1 if idx % 2 == 1 else -1
                    level = (idx + 1) // 2
                    node_dir[child] = (angle
                                       + sign * branch_spread * level
                                       + rng.uniform(-0.06, 0.06))

    return pos
