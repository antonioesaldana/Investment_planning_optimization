"""
dnep.core
=========
Thin facade class that delegates to the pure-function modules.

Usage is identical to the original monolithic ``DNEP`` class::

    from dnep import DNEP
    dnep = DNEP()
    dnep.load_from_excel('Data_CT_941.xlsx')
    dnep.create_sets()
    dnep.create_parameters()
    dnep.create_variables()
    dnep.create_objective()
    dnep.create_constraints()
    dnep.run_optimization()
"""

import pyomo.environ as pyo

from dnep.io import load_network_from_excel
from dnep.model import build_sets, build_parameters, build_variables, build_objective
from dnep.constraints import build_all_constraints
from dnep.solver import (
    run_optimization as _run_optimization,
    check_solution_feasibility,
    print_data_diagnostics,
    compute_iis,
)
from dnep.results import (
    check_socp_relaxation,
    save_solution_report,
    print_gams,
    print_txt,
)
from dnep.visualization import print_network as _print_network


class DNEP:
    """Distribution Network Expansion Planning optimizer (facade)."""

    def __init__(self):
        self.model = pyo.ConcreteModel()
        self.solver = pyo.SolverFactory("gurobi")
        self.solver.options["MIPGap"] = 0.005
        self.solver.options["FeasibilityTol"] = 1e-8

        # Base magnitudes
        self.V_base = 100.0   # [kV]
        self.S_base = 100.0   # [MVA]
        self.Z_base = (self.V_base ** 2) / self.S_base  # [ohm]
        self.I_base = self.S_base / self.V_base          # [kA]
        self.I_base_A = self.I_base * 1000.0             # [A]
        self.E_base = self.S_base * 1.0                  # [MWh]

        # Big-M values
        self.M_P = 20.0
        self.M_Q = 20.0
        self.M_I = 10.0
        self.M_V = 2.0

        # Planning horizon
        self.planning_years = 20

        # Solver timing and test case tracking
        self.solve_time = None
        self.test_case_name = None

    # ─────────────── data loading ───────────────

    def load_from_excel(self, path, pev_unit=None):
        """Load grid data from *path* and store all attributes on ``self``."""
        data = load_network_from_excel(
            path,
            S_base=self.S_base,
            V_base=self.V_base,
            E_base=self.E_base,
            pev_unit=pev_unit,
        )
        self._data = data
        # Mirror every key as an instance attribute for backward compat
        for key, val in data.items():
            setattr(self, key, val)

    # ─────────────── model building ───────────────

    def create_sets(self):
        build_sets(self.model, self._data)

    def create_parameters(self):
        build_parameters(self.model, self._data, self.M_P, self.M_Q, self.M_I)

    def create_variables(self):
        build_variables(self.model)

    def create_objective(self):
        build_objective(self.model, self.planning_years)

    def create_constraints(self):
        build_all_constraints(self.model, self._data)

    # ─────────────── solving ───────────────

    def run_optimization(self):
        results, solve_time, socp_stats = _run_optimization(
            self.model, self.solver, self._data, self.planning_years,
            self._data["transformer_edges"],
        )
        self.results = results
        self.solve_time = solve_time
        self.socp_stats = socp_stats
        return results

    # ─────────────── post-processing ───────────────

    def check_socp_relaxation(self, tol=0.01, verbose=True):
        return check_socp_relaxation(
            self.model, self._data, tol=tol, verbose=verbose,
            solve_time=self.solve_time,
        )

    def check_solution_feasibility(self, tol=1e-4, verbose=True):
        return check_solution_feasibility(self.model, tol=tol, verbose=verbose)

    # ─────────────── reporting ───────────────

    def save_solution_report(self, path, solver_results=None):
        save_solution_report(self.model, path, solver_results)

    def print_GAMS(self, path):
        print_gams(self.model, path)

    def print_TXT(self, path):
        print_txt(self.model, path)

    # ─────────────── diagnostics ───────────────

    def print_data_diagnostics(self):
        print_data_diagnostics(self.model, self._data)

    def compute_iis(self):
        compute_iis(self.model)

    # ─────────────── visualisation ───────────────

    def print_network(self):
        _print_network(self)
