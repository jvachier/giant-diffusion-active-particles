// Langevin engine for the active Ornstein-Uhlenbeck particle (AOUP) in a tilted
// periodic potential, in d = 1, 2, 3, on the Apple GPU.
//
//   dr/dt      = -grad V(r) + F + sqrt(2 Da) eta + sqrt(2 D) xi
//   tau deta/dt = -eta + xi_a
//
// Units: lattice period 2 pi, mobility 1. The programs aoup_metal (one grid of
// parameters) and run_sims (a plan of launches) share this engine:
//
//   aoup::RunConfig config = aoup::DefaultConfig();
//   config.F = {0.5, 1.0};
//   for (const aoup::PointResult& p : aoup::Simulate(config)) { ... }

#ifndef SIMULATION_METAL_AOUP_ENGINE_H_
#define SIMULATION_METAL_AOUP_ENGINE_H_

#include <cstdint>
#include <string>
#include <vector>

namespace aoup {

// Parameters of one launch. Start from DefaultConfig(): the default values are
// in config/, not here. Every combination of F, th, ph, D, amp and tau is one
// point of the grid.
struct RunConfig {
  int d;                     // dimension
  std::string pot;           // potential, see ResolvePotential()
  double V0;                 // critical tilt of the wells, or the amplitude
  double period_over_sigma;  // width of the Gaussian wells
  double dt;                 // time step
  double T;                  // length of the run
  double frac;               // fraction of the run dropped as transient
  std::vector<double> F;     // size of the tilt
  std::vector<double> th;    // polar angle of the tilt (3D)
  std::vector<double> ph;    // azimuth of the tilt (2D, 3D)
  std::vector<double> D;     // thermal diffusion coefficient
  std::vector<double> amp;   // active amplitude, see amp_is_va
  std::vector<double> tau;   // persistence time tau_a
  bool amp_is_va;            // amp holds v_a instead of D_a = v_a^2 tau_a / 2
  int64_t ntraj;             // trajectories per point
  int blocks;                // blocks of trajectories for the standard errors
  int64_t block;             // time steps per GPU dispatch
  uint64_t seed;
  std::string kernel;  // path of aoup.metal; empty: next to the executable
};

// One point of the grid with its measured drift and effective diffusion tensor
// (row-major 3 x 3). The errors are standard errors over the blocks.
struct PointResult {
  double F, th, ph, D, Da, tau, va;
  double v[3], v_err[3], Dm[9], Dm_err[9];
};

// The defaults of config/model.toml and config/simulation.toml.
RunConfig DefaultConfig();

// Name of the GPU. Throws std::runtime_error if there is no Metal device.
std::string DeviceName();

// Replaces the potential "auto" by the default one of the dimension, and checks
// that the potential exists there. Throws std::invalid_argument if not.
//   sep, cos  sum of cosines, any d (default in 1D)
//   tri       triangular lattice, 2D (default in 2D)
//   fcc       cos x cos y + cos y cos z + cos z cos x, 3D (default in 3D)
//   gauss     Gaussian wells on the square or cubic lattice, any d
void ResolvePotential(RunConfig* config);

// The points of the grid, without results, in the order of the launch: tau
// varies fastest, F slowest.
std::vector<PointResult> MakeGrid(const RunConfig& config);

// Simulates every point of the grid in one launch. Progress goes to stderr.
// Throws std::invalid_argument for bad parameters and std::runtime_error if the
// GPU fails.
std::vector<PointResult> Simulate(const RunConfig& config);

// Pieces of the CSV output, so that all programs write the same format.
// Comment line with the parameters of the run: "# aoup_metal d=...".
std::string CsvMeta(const RunConfig& config);
// Column names: "d,pot,Fmag,...".
std::string CsvColumns(int d);
// The parameter columns of a point.
std::string CsvParams(const RunConfig& config, const PointResult& point);
// The parameter and the result columns of a point.
std::string CsvRow(const RunConfig& config, const PointResult& point);

}  // namespace aoup

#endif  // SIMULATION_METAL_AOUP_ENGINE_H_
