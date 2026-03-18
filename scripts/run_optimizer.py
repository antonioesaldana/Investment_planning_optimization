#!/usr/bin/env python
"""
CLI entry-point for the DNEP optimizer.

Usage::

    python -m scripts.run_optimizer Data_CT_941.xlsx
    # or, via the installed console entry-point:
    dnep-optimize Data_CT_941.xlsx
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

def main():
    parser = argparse.ArgumentParser(
        description="SOCP-based Distribution Network Expansion Planning optimizer.",
    )
    parser.add_argument("data", help="Path to the Excel (.xlsx) data file.")
    parser.add_argument("--no-plot", action="store_true",
                        help="Skip the matplotlib network plot.")
    parser.add_argument("--txt", default=None,
                        help="Save model pprint to this text file.")
    parser.add_argument("--report", default=None,
                        help="Save solution report to this text file.")
    args = parser.parse_args()

    data_file = args.data
    if not os.path.isfile(data_file):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        candidate = os.path.join(script_dir, "..", data_file)
        if os.path.isfile(candidate):
            data_file = candidate

    if not os.path.isfile(data_file):
        print(f"[ERROR] Data file not found: {data_file}")
        sys.exit(1)

    from dnep import DNEP

    dnep = DNEP()
    dnep.load_from_excel(data_file)
    dnep.create_sets()
    dnep.create_parameters()
    dnep.create_variables()
    dnep.create_objective()
    dnep.create_constraints()
    dnep.run_optimization()

    if not args.no_plot:
        dnep.print_network()

    base = os.path.splitext(os.path.basename(data_file))[0]
    txt_path = args.txt or f"model_{base}.txt"
    dnep.print_TXT(txt_path)

    report_path = args.report or f"model_solution_{base}.txt"
    dnep.save_solution_report(report_path)


if __name__ == "__main__":
    main()
