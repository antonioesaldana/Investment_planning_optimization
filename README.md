# DNEP — Distribution Network Expansion Planning

SOCP-based Mixed-Integer optimisation for distribution network expansion
planning with battery storage, line/transformer upgrades, and interactive
Plotly visualisation.

## Features

- **MILP-SOCP relaxation** (Branch-Flow Model) solved via Gurobi/CBC
- **Three investment types**: line replacement/parallel, transformer replacement/parallel, battery storage
- **24-hour multi-period** optimisation with EV, PV, and data-centre load scenarios
- **Interactive HTML visualisation** with hour-by-hour slider, colour-coded loading & voltage
- **Scenario comparison** via CSV metric export

## Quick start

```bash
# Install (editable mode)
pip install -e .

# Run the optimiser on the CT 941 feeder
python scripts/run_optimizer.py --data data/ct_941/Data_CT_941.xlsx

# Run the interactive visualisation with expansion scenario
python scripts/run_visualization.py --data data/ct_941/Data_CT_941.xlsx \
    --n-dc 1 --n-ev 2 --n-pv 3 --scenario-seed 42
```

## Package structure

```
dnep/
├── __init__.py        # DNEP facade class
├── io.py              # Excel/JSON data loading
├── model.py           # Pyomo sets, parameters, variables, objective
├── constraints.py     # All 45 constraint families
├── solver.py          # Solver execution, IIS, feasibility check
├── results.py         # Result extraction, SOCP gap analysis, reports
├── visualization.py   # Plotly traces, figure assembly, HTML export
├── scenarios.py       # Expansion scenario generation (DC/EV/PV)
└── utils.py           # Colour maps, radial layout, helpers
```

## Mathematical formulation

The model minimises total investment + operational cost over a 20-year
planning horizon subject to:

- Nodal active/reactive power balance (BFM)
- Second-order cone (SOC) relaxation: P² + Q² ≤ v · ℓ
- Voltage limits: 0.95 ≤ |V| ≤ 1.05 p.u.
- Thermal limits: 70 % for lines, 90 % for transformers
- Battery SOC dynamics with periodicity constraint
- At-most-one-size selection for each asset type
- Big-M constraints for existence gating

## Data format

Input: Excel `.xlsx` with sheets `buses`, `branches`, `transformers`,
`PD`, `QD`, `PEV_max`, `line_costs`, `transformer_costs`,
`battery_costs`, `other`, `slack_bus`.

## Citation

If you use this code in academic work, please cite the associated paper.

## License

MIT
