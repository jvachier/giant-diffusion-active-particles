// CPU reference (double precision, OpenMP) for the Metal simulations: an active
// Ornstein-Uhlenbeck particle in a tilted periodic potential, d = 1, 2, 3.
//
//   dr/dt       = -grad V(r) + F + sqrt(2 Da) eta + sqrt(2 D) xi
//   tau deta/dt = -eta + xi_a
//   <eta_i(t) eta_j(s)> = delta_ij exp(-|t - s| / tau) / (2 tau)
//
// Units: lattice period 2 pi, mobility 1, amplitude or critical tilt V0 = 1.
// For V0 = 0 the effective diffusion is D + Da for every tau. --va fixes the
// active speed instead of Da: Da = va^2 tau / 2.
//
// Potentials (--pot):
//   sep    V0 sum_i cos(x_i). Decouples into 1D problems (code check).
//   tri    2D, V0 sum_j cos(k_j . r) with |k_j| = 1 at 0, 120, 240 degrees.
//   fcc    3D, V0 (cos x cos y + cos y cos z + cos z cos x).
//   gauss  Gaussian wells on the square or cubic lattice, any d.
// In 2D, cos x cos y separates in rotated axes, so it is not offered.
//
// Tilt: F (sin th cos ph, sin th sin ph, cos th) in 3D, F (cos ph, sin ph) in
// 2D, F in 1D.
//
// Output: drift vector and symmetric effective diffusion tensor, from the
// slopes of the mean and of the covariance of the displacement between
// t1 = frac T and T, with standard errors over independent blocks of
// trajectories. Each trajectory has its own random numbers.
//
// This code shares only the reading of parameters with the Metal programs, so
// that it stays an independent check of their numbers.
//
// Build:   make -C simulation cpu
// Example: simulation/build/aoup_nd --d 2 --pot tri --F 1 --ph 0.3 --Da 0.1

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "simulation/config.h"
#include "simulation/options.h"

namespace {

using Vector = std::array<double, 3>;
using Tensor = std::array<double, 9>;  // row-major 3 x 3

constexpr double kPeriod = 2 * M_PI;
constexpr int kImages = 3;  // images of a well on each side
constexpr int kAmplitudeSamples = 200000;
constexpr uint64_t kSeedStride = 1000003;  // between seeds of the generators

// Parameters of the run. The initial values come from DefaultParams().
struct Params {
  int d;
  std::string pot;
  double V0, period_over_sigma;
  double F, th, ph;
  double D, Da, tau;
  double va;  // active speed; negative: Da is given instead
  double dt, T, frac;
  int64_t ntraj;
  int blocks;
  uint64_t seed;
};

// What the force needs to know about the potential.
struct Potential {
  int d;
  double amplitude;
  double sigma;
};

// Writes -grad V at x to f.
using Force = void (*)(const Potential&, const double* x, double* f);

// Drift and D tensor of a set of trajectories.
struct Estimate {
  Vector v{};
  Tensor D{};
};

// Displacements of all trajectories (ntraj x d) at two times.
struct Displacements {
  std::vector<double> at_t1, at_t2;
  double t1, t2;
};

Params DefaultParams() {
  const aoup::Config model = aoup::Config::Shared("model.toml");
  const aoup::Config simulation = aoup::Config::Shared("simulation.toml");
  Params p{};
  p.V0 = model.Number("potential.critical_tilt");
  p.period_over_sigma = model.Number("potential.period_over_sigma");
  p.D = model.Number("particle.D");
  p.d = static_cast<int>(simulation.Integer("launch.d"));
  p.pot = simulation.Text("launch.pot");
  p.F = simulation.Number("launch.F");
  p.th = simulation.Number("launch.th");
  p.ph = simulation.Number("launch.ph");
  p.Da = simulation.Number("launch.Da");
  p.tau = simulation.Number("launch.tau");
  p.va = -1;
  p.dt = simulation.Number("run.dt");
  p.T = simulation.Number("run.T");
  p.frac = simulation.Number("run.discard_fraction");
  p.ntraj = simulation.Integer("run.ntraj");
  p.seed = static_cast<uint64_t>(simulation.Integer("run.seed"));
  p.blocks = static_cast<int>(simulation.Integer("engine.blocks"));
  return p;
}

aoup::Options MakeOptions(Params* p) {
  aoup::Options options("usage: aoup_nd [options]");
  options.Add("d", "dimension: 1, 2 or 3", &p->d);
  options.Add("pot", "sep, tri (2D), fcc (3D), gauss", &p->pot);
  options.Add("V0", "critical tilt (gauss) or amplitude", &p->V0);
  options.Add("F", "tilt", &p->F);
  options.Add("th", "polar angle of the tilt (3D)", &p->th);
  options.Add("ph", "azimuth of the tilt (2D, 3D)", &p->ph);
  options.Add("D", "thermal diffusion coefficient", &p->D);
  options.Add("Da", "active diffusion coefficient", &p->Da);
  options.Add("va", "active speed, instead of --Da", &p->va);
  options.Add("tau", "persistence time", &p->tau);
  options.Add("dt", "time step", &p->dt);
  options.Add("T", "length of the run", &p->T);
  options.Add("frac", "fraction dropped as transient", &p->frac);
  options.Add("ntraj", "trajectories", &p->ntraj);
  options.Add(
      "seed", "seed of the random numbers",
      [p](const std::string& value) { p->seed = aoup::ParseSeed(value); });
  return options;
}

// Amplitude A of the Gaussian wells from the 1D critical tilt V0 = A max|g'|.
double GaussAmplitude(double V0, double sigma) {
  double steepest = 0;
  for (int k = 0; k <= kAmplitudeSamples; k++) {
    const double x = M_PI * k / kAmplitudeSamples;
    double slope = 0;
    for (int n = -kImages; n <= kImages; n++) {
      const double y = x - kPeriod * n;
      slope -= y / (sigma * sigma) * std::exp(-0.5 * y * y / (sigma * sigma));
    }
    steepest = std::fmax(steepest, std::fabs(slope));
  }
  return V0 / steepest;
}

// V = -A prod_i g(x_i), with g the periodic sum of Gaussians.
void GaussForce(const Potential& potential, const double* x, double* f) {
  const int d = potential.d;
  const double variance = potential.sigma * potential.sigma;
  Vector g{}, slope{};
  for (int i = 0; i < d; i++) {
    const double folded = x[i] - kPeriod * std::floor((x[i] + M_PI) / kPeriod);
    for (int n = -kImages; n <= kImages; n++) {
      const double y = folded - kPeriod * n;
      const double e = std::exp(-0.5 * y * y / variance);
      g[i] += e;
      slope[i] += -y / variance * e;
    }
  }
  for (int i = 0; i < d; i++) {
    double others = 1.0;
    for (int k = 0; k < d; k++) {
      if (k != i) others *= g[k];
    }
    f[i] = potential.amplitude * slope[i] * others;
  }
}

void SeparableForce(const Potential& potential, const double* x, double* f) {
  for (int i = 0; i < potential.d; i++) {
    f[i] = potential.amplitude * std::sin(x[i]);
  }
}

void TriangularForce(const Potential& potential, const double* x, double* f) {
  constexpr double kHalfSqrt3 = 0.8660254037844386;
  constexpr double kX[3] = {1.0, -0.5, -0.5};
  constexpr double kY[3] = {0.0, kHalfSqrt3, -kHalfSqrt3};
  f[0] = f[1] = 0.0;
  for (int j = 0; j < 3; j++) {
    const double s = std::sin(kX[j] * x[0] + kY[j] * x[1]);
    f[0] += potential.amplitude * kX[j] * s;
    f[1] += potential.amplitude * kY[j] * s;
  }
}

void FccForce(const Potential& potential, const double* x, double* f) {
  Vector c{}, s{};
  for (int i = 0; i < 3; i++) {
    c[i] = std::cos(x[i]);
    s[i] = std::sin(x[i]);
  }
  f[0] = potential.amplitude * s[0] * (c[1] + c[2]);
  f[1] = potential.amplitude * s[1] * (c[0] + c[2]);
  f[2] = potential.amplitude * s[2] * (c[0] + c[1]);
}

// Replaces "auto" by the default potential of the dimension and derives Da from
// va. Throws std::invalid_argument if the parameters are not usable.
void Resolve(Params* p) {
  static const std::map<int, std::string> defaults = {
      {1, "sep"}, {2, "tri"}, {3, "fcc"}};
  const auto it = defaults.find(p->d);
  if (it == defaults.end()) throw std::invalid_argument("d must be 1, 2 or 3");
  if (p->pot == "auto") p->pot = it->second;
  if (p->va >= 0) p->Da = 0.5 * p->va * p->va * p->tau;
  // Written so that nan fails too.
  if (!(p->tau > 0) || !(p->D >= 0) || !(p->Da >= 0)) {
    throw std::invalid_argument("need tau > 0, D >= 0 and Da >= 0");
  }
  if (p->blocks < 2 || p->ntraj < int64_t{2} * p->blocks || !(p->dt > 0) ||
      !(p->frac >= 0 && p->frac < 1) || !(p->T * (1 - p->frac) >= p->dt)) {
    throw std::invalid_argument("bad ntraj, dt, T or frac");
  }
}

// The force of the potential `p.pot`. Throws std::invalid_argument if it does
// not exist in this dimension.
Force FindForce(const Params& p) {
  if (p.pot == "sep") return SeparableForce;
  if (p.pot == "gauss") return GaussForce;
  if (p.pot == "tri" && p.d == 2) return TriangularForce;
  if (p.pot == "fcc" && p.d == 3) return FccForce;
  throw std::invalid_argument("potential " + p.pot +
                              " is not available in d=" + std::to_string(p.d));
}

Vector TiltVector(const Params& p) {
  if (p.d == 1) return {p.F, 0, 0};
  if (p.d == 2) return {p.F * std::cos(p.ph), p.F * std::sin(p.ph), 0};
  return {p.F * std::sin(p.th) * std::cos(p.ph),
          p.F * std::sin(p.th) * std::sin(p.ph), p.F * std::cos(p.th)};
}

// Integrates all trajectories: Euler-Maruyama for the position, the exact
// Ornstein-Uhlenbeck update for eta. They start uniformly in the cell, with
// stationary eta.
Displacements Integrate(const Params& p) {
  const int d = p.d;
  const Force force = FindForce(p);
  const double sigma = kPeriod / p.period_over_sigma;
  const Potential potential = {
      d, p.pot == "gauss" ? GaussAmplitude(p.V0, sigma) : p.V0, sigma};
  const Vector F = TiltVector(p);
  const int64_t steps = std::llround(p.T / p.dt);
  const int64_t transient = std::llround(p.frac * static_cast<double>(steps));
  const double decay = std::exp(-p.dt / p.tau);
  const double kick = std::sqrt((1.0 - decay * decay) / (2.0 * p.tau));
  const double active = std::sqrt(2.0 * p.Da);
  const double thermal = std::sqrt(2.0 * p.D * p.dt);

  Displacements X;
  X.t1 = static_cast<double>(transient) * p.dt;
  X.t2 = static_cast<double>(steps) * p.dt;
  X.at_t1.resize(p.ntraj * d);
  X.at_t2.resize(p.ntraj * d);

#pragma omp parallel for schedule(dynamic, 16)
  for (int64_t k = 0; k < p.ntraj; k++) {
    std::mt19937_64 rng(p.seed * kSeedStride + static_cast<uint64_t>(k));
    std::normal_distribution<double> normal(0.0, 1.0);
    std::uniform_real_distribution<double> uniform(0.0, kPeriod);
    double x[3], eta[3], f[3], start[3];
    for (int i = 0; i < d; i++) {
      start[i] = x[i] = uniform(rng);
      eta[i] = normal(rng) / std::sqrt(2.0 * p.tau);
    }
    for (int64_t n = 1; n <= steps; n++) {
      force(potential, x, f);
      for (int i = 0; i < d; i++) {
        x[i] += p.dt * (f[i] + F[i] + active * eta[i]) + thermal * normal(rng);
        eta[i] = decay * eta[i] + kick * normal(rng);
      }
      if (n != transient) continue;
      for (int i = 0; i < d; i++) X.at_t1[k * d + i] = x[i] - start[i];
    }
    for (int i = 0; i < d; i++) X.at_t2[k * d + i] = x[i] - start[i];
  }
  return X;
}

// Mean of the displacements of the trajectories [lo, hi).
Vector Mean(const std::vector<double>& X, int d, int64_t lo, int64_t hi) {
  Vector mean{};
  for (int64_t k = lo; k < hi; k++) {
    for (int i = 0; i < d; i++) mean[i] += X[k * d + i];
  }
  for (double& m : mean) m /= static_cast<double>(hi - lo);
  return mean;
}

// Sum over [lo, hi) of the products of the deviations from `mean`.
Tensor Scatter(const std::vector<double>& X, int d, int64_t lo, int64_t hi,
               const Vector& mean) {
  Tensor sum{};
  for (int64_t k = lo; k < hi; k++) {
    for (int i = 0; i < d; i++) {
      for (int j = 0; j < d; j++) {
        sum[i * 3 + j] += (X[k * d + i] - mean[i]) * (X[k * d + j] - mean[j]);
      }
    }
  }
  return sum;
}

// Drift and D tensor of the trajectories [lo, hi).
Estimate Measure(const Displacements& X, int d, int64_t lo, int64_t hi) {
  const double span = X.t2 - X.t1;
  const Vector m1 = Mean(X.at_t1, d, lo, hi);
  const Vector m2 = Mean(X.at_t2, d, lo, hi);
  const Tensor c1 = Scatter(X.at_t1, d, lo, hi, m1);
  const Tensor c2 = Scatter(X.at_t2, d, lo, hi, m2);
  Estimate estimate;
  for (int i = 0; i < 3; i++) estimate.v[i] = (m2[i] - m1[i]) / span;
  for (int ij = 0; ij < 9; ij++) {
    estimate.D[ij] =
        (c2[ij] - c1[ij]) / static_cast<double>(hi - lo - 1) / (2.0 * span);
  }
  return estimate;
}

// Standard error of the mean of `values`.
double StandardError(const std::vector<double>& values) {
  const auto n = static_cast<double>(values.size());
  double mean = 0, sum = 0;
  for (const double x : values) mean += x;
  mean /= n;
  for (const double x : values) sum += (x - mean) * (x - mean);
  return std::sqrt(sum / (n - 1) / n);
}

// Prints the comment line, the column names and the row of results.
void Print(const Params& p, const Displacements& X) {
  const int d = p.d;
  const Vector F = TiltVector(p);
  const char* axis = "xyz";
  std::printf(
      "# d=%d pot=%s V0=%g F=(%g,%g,%g) D=%g Da=%g tau=%g dt=%g T=%g t1=%g "
      "ntraj=%" PRId64 "\n",
      d, p.pot.c_str(), p.V0, F[0], F[1], F[2], p.D, p.Da, p.tau, p.dt, p.T,
      X.t1, p.ntraj);
  std::printf("d,pot,Fmag,th,ph,D,Da,tau");
  for (int i = 0; i < d; i++) std::printf(",v%c,v%c_err", axis[i], axis[i]);
  for (int i = 0; i < d; i++) {
    for (int j = i; j < d; j++) {
      std::printf(",D%c%c,D%c%c_err", axis[i], axis[j], axis[i], axis[j]);
    }
  }
  std::printf("\n%d,%s,%g,%g,%g,%g,%g,%g", d, p.pot.c_str(), p.F, p.th, p.ph,
              p.D, p.Da, p.tau);

  const Estimate all = Measure(X, d, 0, p.ntraj);
  std::vector<Estimate> parts;
  for (int b = 0; b < p.blocks; b++) {
    parts.push_back(
        Measure(X, d, b * p.ntraj / p.blocks, (b + 1) * p.ntraj / p.blocks));
  }
  const auto print = [&parts](double value, auto component) {
    std::vector<double> blocks;
    for (const Estimate& part : parts) blocks.push_back(component(part));
    std::printf(",%.6g,%.2g", value, StandardError(blocks));
  };
  for (int i = 0; i < d; i++) {
    print(all.v[i], [i](const Estimate& e) { return e.v[i]; });
  }
  for (int i = 0; i < d; i++) {
    for (int j = i; j < d; j++) {
      const int ij = i * 3 + j;
      print(all.D[ij], [ij](const Estimate& e) { return e.D[ij]; });
    }
  }
  std::printf("\n");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    Params params = DefaultParams();
    if (!MakeOptions(&params).Parse(argc, argv)) return 0;
    Resolve(&params);
    Print(params, Integrate(params));
    return 0;
  } catch (const std::invalid_argument& e) {
    std::fprintf(stderr, "error: %s\nsee --help\n", e.what());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
  }
  return 1;
}
