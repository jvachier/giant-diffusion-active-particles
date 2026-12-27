# results/

The data files (`*.npz`, `*.csv`) are not in git; the commands below create them.

All data used by the paper figures; v_a = 0.45, Gaussian wells (F_c = 1), dt = 0.005, 2x10^4 trajectories per point,
errors = standard errors over 10 blocks. Scripts find files with `respath.rp(name)`.

## numerical/ (.npz, from numerical/run_numerical.py or the earlier fine-grid runs)
- fine_1d.npz, fine_2d.npz, fine_3d_s1.npz, fine_3d_s3_3d_{100,111}.npz, fine_s2_{2d_10,2d_11,3d_100,3d_111}.npz:
  D = 0.1 curves of Figs. 3-5 (figures/fig3_5_grids.py).
- th_1d_D.npz (curves, D = 0.01-1) and th_1d_peak.npz (max over F, 9 D): Fig. 7 (figures/fig7_D_1d.py).
- th_2d_D001_{s1,s2,s3}.npz: 2D at D = 0.01, exploratory (s2 on the n = 17 grid, under-resolved at F <= 0.7).
- th_2d_D001_s2_fine.npz: 2D s2 at D = 0.01 on n = 25, N = 10, F = 0.5..2.0 (used in fig_Dperp_D; ~4 GB per worker, 2 workers, 40 min).
  fig_Dperp_D.pdf (paper Fig. fig:DperpD) is made by figures/fig8_Dperp_D.py from these files and sims/D_study/sims_D001_{2d,3d}.csv.
- passive_table_gauss_D*.npz: passive drift and D_eff on a fine tilt grid, needed by scenario 3 in 1D.
- cache/: one file per computed point (resume cache of run_numerical.py; can be deleted, it only costs recomputation).

## sims/ (CSV from simulation/build/run_sims (plans in simulation/plans/) or aoup_metal; header comment lines record the run parameters)
- D0.1/: Figs. 3-5. scen_1d_gauss.csv (1D, the three scenarios); gauss_{2d_10,2d_11,3d_100,3d_111}.csv (tau = 0.05, 1,
  T = 600); s2long_3d_*.csv (3D scenario 2 at F = 0.25, 0.5, T = 20,000); sc_{2d,3d100,3d111}_tau100.csv (scenario 3).
- D_study/: sims_1d.csv (Fig. 7), sims_D001_2d.csv and sims_D001_3d.csv (exploratory D = 0.01 runs).
- validation/: checks of the GPU code against the exact 1D formula and the CPU reference (simulation/metal/README.md).
