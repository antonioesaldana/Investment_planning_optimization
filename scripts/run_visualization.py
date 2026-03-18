#!/usr/bin/env python
"""
CLI entry-point for the DNEP interactive network visualiser.

Usage::

    python -m scripts.run_visualization Data_CT_941.xlsx
    # or, via the installed console entry-point:
    dnep-visualize Data_CT_941.xlsx
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

def main():
    parser = argparse.ArgumentParser(
        description="Interactive SOCP network expansion visualiser.",
    )
    parser.add_argument("data", help="Path to the Excel (.xlsx) data file.")
    parser.add_argument("--no-solve", action="store_true",
                        help="Skip optimisation and show topology only.")
    parser.add_argument("--output", default="network_socp_results.html",
                        help="Output HTML file name.")
    parser.add_argument("--scenario-csv", default=None,
                        help="Export scenario metrics to this CSV.")
    parser.add_argument("--n-dc", type=int, default=0,
                        help="Number of data centres (0–3, default 0).")
    parser.add_argument("--n-ev", type=int, default=0,
                        help="Number of EV charging stations (0–3, default 0).")
    parser.add_argument("--n-pv", type=int, default=0,
                        help="Number of PV systems (0–3, default 0).")
    parser.add_argument("--scenario-seed", type=int, default=None,
                        help="Random seed for scenario generation.")
    parser.add_argument("--dc-cap", type=float, nargs=2, default=[0.5, 2.0],
                        metavar=("MIN", "MAX"),
                        help="Data-centre capacity range in MW.")
    parser.add_argument("--ev-cap", type=float, nargs=2, default=[0.1, 0.5],
                        metavar=("MIN", "MAX"),
                        help="EV-station capacity range in MW.")
    parser.add_argument("--pv-cap", type=float, nargs=2, default=[0.2, 1.0],
                        metavar=("MIN", "MAX"),
                        help="PV-system capacity range in MW.")
    args = parser.parse_args()

    data_file = args.data
    if not os.path.isabs(data_file):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        candidate = os.path.join(script_dir, "..", data_file)
        if os.path.isfile(candidate):
            data_file = candidate

    if not os.path.isfile(data_file):
        print(f"[ERROR] Data file not found: {data_file}")
        sys.exit(1)

    from dnep import DNEP
    from dnep.scenarios import generate_expansion_scenario
    from dnep.results import extract_results, export_scenario_metrics
    from dnep.visualization import build_figure, build_info_html
    from dnep.utils import radial_feeder_pos

    print(f"\n{'='*60}")
    print(f"  SOCP Network Visualiser")
    print(f"  Data : {os.path.basename(data_file)}")
    print(f"  Mode : {'topology only' if args.no_solve else 'run optimisation'}")
    print(f"{'='*60}\n")

    dnep = DNEP()
    dnep.load_from_excel(data_file)

    # Generate expansion scenario if requested
    scenario = None
    if args.n_dc + args.n_ev + args.n_pv > 0:
        dnep.create_sets()
        scenario = generate_expansion_scenario(
            dnep,
            seed=args.scenario_seed,
            n_dc=args.n_dc, n_ev=args.n_ev, n_pv=args.n_pv,
            dc_cap_range=tuple(args.dc_cap),
            ev_cap_range=tuple(args.ev_cap),
            pv_cap_range=tuple(args.pv_cap),
        )
        dnep.create_parameters()
    else:
        dnep.create_sets()
        dnep.create_parameters()

    dnep.create_variables()
    dnep.create_objective()
    dnep.create_constraints()

    solved = False
    if not args.no_solve:
        dnep.run_optimization()
        from pyomo.opt import TerminationCondition
        solved = (
            hasattr(dnep, "results")
            and dnep.results.solver.termination_condition
            == TerminationCondition.optimal
        )
        if not solved:
            print("\n[WARNING] Optimisation did not reach optimality. "
                  "Plotting topology only.\n")

    results = extract_results(dnep, solved, scenario=scenario)

    if solved:
        export_scenario_metrics(results, dnep, data_file,
                                out_csv=args.scenario_csv)

    # Build radial layout
    try:
        import networkx as nx
    except ImportError:
        print("[ERROR] networkx is required: pip install networkx")
        sys.exit(1)

    G = nx.Graph()
    G.add_nodes_from(dnep.buses)
    G.add_edges_from(dnep.branches)
    G.add_edges_from(dnep.trafo)

    if not nx.is_connected(G):
        print("[WARNING] Network graph is not fully connected.")

    bfs_tree = nx.bfs_tree(G, dnep.slack_bus)
    feeder_step = max(len(dnep.buses) * 0.006, 1.5)

    trafo_far_buses = set()
    for k in dnep.transformers:
        (i, j) = dnep.transformer_edges[k]
        if i == dnep.slack_bus:
            trafo_far_buses.add(j)
        elif j == dnep.slack_bus:
            trafo_far_buses.add(i)

    pos = radial_feeder_pos(bfs_tree, dnep.slack_bus,
                            feeder_step=feeder_step,
                            trafo_buses=trafo_far_buses)
    for b in dnep.buses:
        if b not in pos:
            pos[b] = (0.0, 0.0)

    # Assemble and save
    fig = build_figure(pos, dnep, results, os.path.basename(data_file),
                       scenario=scenario)

    out_html = args.output
    if not os.path.isabs(out_html):
        out_html = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", out_html)

    html_str = fig.to_html(include_plotlyjs="cdn")
    info_html = build_info_html(results, dnep, os.path.basename(data_file))
    if info_html:
        if "</body>" in html_str:
            html_str = html_str.replace("</body>", info_html + "\n</body>")
        else:
            html_str += info_html

    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html_str)
    print(f"\n[OK] Interactive plot saved to:\n     {out_html}")

    out_png = out_html.replace(".html", "_peak_hour.png")
    try:
        import kaleido  # noqa: F401
        fig.write_image(out_png, width=1600, height=900, scale=2)
        print(f"[OK] Peak-hour PNG saved to:\n     {out_png}")
    except (ImportError, ValueError, Exception) as exc:
        print(f"[INFO] PNG export skipped ({type(exc).__name__}). "
              "Install kaleido for PNG export.")

    import webbrowser
    webbrowser.open(f"file://{out_html}")


if __name__ == "__main__":
    main()
