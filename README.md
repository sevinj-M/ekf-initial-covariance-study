# Initial covariance selection in an Extended Kalman Filter

Paper and experiment files for a study of how the initial covariance `P0` affects
growth-rate estimation with a multi-pass EKF, compared with batch nonlinear least
squares.

**[Read the paper (PDF)](paper/main.pdf)**

**Status: draft.**

## Contents

- `paper/main.tex`, `paper/main.pdf`: the paper
- `paper/make_figures.py`: rebuilds the figures from the summary CSV
  (needs pandas, numpy and reportlab)
- `Controlled_Back_and_forth_KF/src/grid_search_e_vs_c.py`: the parameter sweep
- `Controlled_Back_and_forth_KF/src/plot_grid_search.py`: quick plots for a sweep
- `Controlled_Back_and_forth_KF/src/grid_e_vs_c_results/2026-07-20_12-31-02/`:
  summary, best `c` per configuration, and settings of the run used in the paper
  (57,600 filter runs)

## Running the sweep

The sweep script imports the filter and simulator from the lab's
private project, which is not included here. Run it from that
project's `Controlled_Back_and_forth_KF/src` folder:

    python grid_search_e_vs_c.py --reset-covariance          # quick check
    python grid_search_e_vs_c.py --full --reset-covariance   # full sweep

By default the covariance carries over between passes, as in the paper's results.
`--reset-covariance` restores `P0` before every pass.
