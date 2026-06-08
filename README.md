# Strategic LLM Routing with User Outside Option

This repository contains the simulation code for strategic LLM routing with a user outside option. The main script is [`scripts/Competition_sim.py`](scripts/Competition_sim.py).

## Paper

For the main results, figures, and discussion, see [STATS211- Strategic LLM routing with User Outside Option.pdf](<STATS211- Strategic LLM routing with User Outside Option.pdf>).

## Setup

This project was run with Python 3.12.3. Install that version and create a local virtual environment using `uv`:

```bash
uv python install 3.12.3
uv venv --python 3.12.3
source .venv/bin/activate
```

Install the required packages:

```bash
uv pip install -r requirements.txt
```

The required Python packages are pinned in `requirements.txt`:

- `numpy`
- `pandas`
- `matplotlib`

## Reproduce Results

From the repository root, run:

```bash
python scripts/Competition_sim.py
```

The script evaluates all parameter regimes defined in `scripts/Competition_sim.py` and writes plots to:

```text
plots/<regime_name>/
```

The regimes are:

- `both_positive`
- `both_negative`
- `m1_bad_m2_good`
- `m1_good_m2_bad`
- `m1_good_m2_bad_low_P`

Each regime produces plots for the outside-option sweep, offered utility, policy regions, and cascade intensity. The base regimes also produce abandonment-penalty sweep plots.

To fully reproduce the checked-in figures, run the script once from a clean checkout after installing the dependencies above.

## Pipeline

At a high level, the simulation:

1. Defines model parameters for each utility regime.
2. Builds grids over cascade probability, abandonment probability, outside option, provider reward, and abandonment penalty.
3. Computes user best responses for each provider routing option.
4. Computes the provider-optimal routing policy under entry and profitability constraints.
5. Sweeps over outside option `u` and abandonment penalty `P`.
6. Generates policy-region, cascade-region, offered-utility, and comparative-statics plots.

All core formulas, regime definitions, sweeps, and plotting functions are contained in [`scripts/Competition_sim.py`](scripts/Competition_sim.py).
