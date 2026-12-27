// Metal engine of the AOUP simulations; see aoup_engine.h.
//
// The kernel aoup.metal is compiled at run time from source. Drift and D tensor
// are the slopes of the mean and of the covariance of the displacement between
// t1 = frac T and T, computed in double precision. The error bars come from
// independent blocks of trajectories, as in cpu_reference/aoup_nd.cpp.

#include "simulation/metal/aoup_engine.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach-o/dyld.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <stdexcept>

#include "simulation/config.h"

namespace aoup {
namespace {

constexpr double kPeriod = 2 * M_PI;       // lattice period, the unit of length
constexpr int kImages = 3;                 // images of a well on each side
constexpr int kAmplitudeSamples = 200000;  // samples of g' for its maximum
constexpr NSUInteger kThreadsPerGroup = 256;
constexpr int64_t kMaxSteps = 0xFFFFFFFF;
constexpr int64_t kMaxTrajectories = 0xFFFFFFFF;  // 32-bit index in the kernel

// The runs of the paper, whose files do not state these two values.
constexpr double kPaperPeriodOverSigma = 5;
constexpr int kPaperBlocks = 10;

// Constants of a dispatch. Same memory layout as Consts in aoup.metal.
struct Consts {
  float A[9], Ainv[9];
  float V0, dt;
  uint32_t ntraj, seed_lo, seed_hi, step0, nsteps, N;
};

// Parameters of a grid point. Same memory layout as Point in aoup.metal.
struct GpuPoint {
  float F[3], sa, sth, oa, ob, pad;
};

// Unit cell r = A s with s in [0, 1)^d, row-major, and its inverse.
struct Lattice {
  std::array<double, 9> A{}, Ainv{};
};

// Drift and D tensor of a set of trajectories.
struct Estimate {
  std::array<double, 3> v{};
  std::array<double, 9> D{};
};

// printf into a string. A macro, so that the compiler still checks the
// arguments against the format.
#define AOUP_FORMAT(...) \
  PrintToString(         \
      [&](char* s, size_t n) { return std::snprintf(s, n, __VA_ARGS__); })

template <class Print>
std::string PrintToString(Print print) {
  std::string text(print(nullptr, 0) + 1, '\0');
  print(text.data(), text.size());
  text.pop_back();
  return text;
}

std::string ToString(NSString* text, const char* otherwise) {
  const char* chars = text.UTF8String;
  return chars != nullptr ? chars : otherwise;
}

std::string Message(NSError* error) {
  return ToString(error.localizedDescription, "unknown error");
}

double Sigma(const RunConfig& config) {
  return kPeriod / config.period_over_sigma;
}

int64_t TotalSteps(const RunConfig& config) {
  return std::llround(config.T / config.dt);
}

int64_t TransientSteps(const RunConfig& config) {
  return std::llround(config.frac * static_cast<double>(TotalSteps(config)));
}

// Number of a potential in the kernel (POT), or -1.
int PotentialId(const std::string& name) {
  static const std::map<std::string, int> ids = {
      {"sep", 0}, {"cos", 0}, {"tri", 1}, {"fcc", 2}, {"gauss", 3}};
  const auto it = ids.find(name);
  return it == ids.end() ? -1 : it->second;
}

// Amplitude A of the wells V = -A prod_i g(x_i), with g a periodic sum of
// Gaussians. V0 is the critical tilt in 1D, V0 = A max|g'|.
double GaussAmplitude(double V0, double sigma) {
  const double variance = sigma * sigma;
  double steepest = 0;
  for (int k = 0; k <= kAmplitudeSamples; k++) {
    const double x = -M_PI + kPeriod * k / kAmplitudeSamples;
    double slope = 0;
    for (int n = -kImages; n <= kImages; n++) {
      const double u = x - kPeriod * n;
      slope -= u / variance * std::exp(-0.5 * u * u / variance);
    }
    steepest = std::max(steepest, std::fabs(slope));
  }
  return V0 / steepest;
}

// Triangular lattice: a1 = (2 pi, 2 pi / sqrt 3), a2 = (0, 4 pi / sqrt 3) as
// columns of A.
Lattice TriangularLattice() {
  Lattice lattice;
  std::array<double, 9>& A = lattice.A;
  A[0] = kPeriod;
  A[3] = kPeriod / std::sqrt(3.0);
  A[4] = 2 * kPeriod / std::sqrt(3.0);
  const double det = A[0] * A[4] - A[1] * A[3];
  lattice.Ainv[0] = A[4] / det;
  lattice.Ainv[1] = -A[1] / det;
  lattice.Ainv[3] = -A[3] / det;
  lattice.Ainv[4] = A[0] / det;
  return lattice;
}

Lattice CubicLattice(int d) {
  Lattice lattice;
  for (size_t i = 0; i < static_cast<size_t>(d); i++) {
    lattice.A[i * 4] = kPeriod;
    lattice.Ainv[i * 4] = 1.0 / kPeriod;
  }
  return lattice;
}

// Components of the tilt from its size and angles.
std::array<double, 3> TiltVector(const PointResult& p, int d) {
  if (d == 1) return {p.F, 0, 0};
  if (d == 2) return {p.F * std::cos(p.ph), p.F * std::sin(p.ph), 0};
  return {p.F * std::sin(p.th) * std::cos(p.ph),
          p.F * std::sin(p.th) * std::sin(p.ph), p.F * std::cos(p.th)};
}

GpuPoint MakeGpuPoint(const PointResult& p, int d, double dt) {
  const std::array<double, 3> F = TiltVector(p, d);
  const double decay = std::exp(-dt / p.tau);
  GpuPoint point{};
  for (int i = 0; i < 3; i++) point.F[i] = static_cast<float>(F[i]);
  point.sa = static_cast<float>(std::sqrt(2 * p.Da));
  point.sth = static_cast<float>(std::sqrt(2 * p.D * dt));
  point.oa = static_cast<float>(decay);
  point.ob = static_cast<float>(std::sqrt((1 - decay * decay) / (2 * p.tau)));
  return point;
}

std::string ExecutableDir() {
  char buffer[4096];
  uint32_t size = sizeof(buffer);
  if (_NSGetExecutablePath(buffer, &size) != 0) return ".";
  const std::string path(buffer);
  const size_t slash = path.rfind('/');
  return slash == std::string::npos ? "." : path.substr(0, slash);
}

id<MTLDevice> MetalDevice() {
  static id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  if (!device) throw std::runtime_error("no Metal device");
  return device;
}

// Compiles the kernel for the dimension, potential and well width of `config`.
id<MTLComputePipelineState> BuildPipeline(const RunConfig& config) {
  const std::string path =
      config.kernel.empty() ? ExecutableDir() + "/aoup.metal" : config.kernel;
  NSError* error = nil;
  NSString* file = @(path.c_str());
  NSString* source = [NSString stringWithContentsOfFile:file
                                               encoding:NSUTF8StringEncoding
                                                  error:&error];
  if (!source) throw std::runtime_error("cannot read kernel " + path);
  source = [NSString
      stringWithFormat:@"#define DIM %d\n#define POT %d\n#define SIG %.9ef\n%@",
                       config.d, PotentialId(config.pot), Sigma(config),
                       source];
  id<MTLLibrary> library =
      [MetalDevice() newLibraryWithSource:source
                                  options:[MTLCompileOptions new]
                                    error:&error];
  if (!library) {
    throw std::runtime_error("kernel compile error: " + Message(error));
  }
  id<MTLFunction> advance = [library newFunctionWithName:@"advance"];
  if (!advance) throw std::runtime_error("no function advance in " + path);
  id<MTLComputePipelineState> pipeline =
      [MetalDevice() newComputePipelineStateWithFunction:advance error:&error];
  if (!pipeline) throw std::runtime_error("pipeline error: " + Message(error));
  return pipeline;
}

// Drift and D tensor of the trajectories [lo, hi), from their displacements X1
// at t1 and X2 at t1 + span.
Estimate Statistics(const std::vector<double>& X1,
                    const std::vector<double>& X2, int d, int64_t lo,
                    int64_t hi, double span) {
  const auto n = static_cast<double>(hi - lo);
  double m1[3] = {0}, m2[3] = {0}, c1[9] = {0}, c2[9] = {0};
  for (int64_t k = lo; k < hi; k++) {
    for (int i = 0; i < d; i++) {
      m1[i] += X1[k * d + i];
      m2[i] += X2[k * d + i];
    }
  }
  for (int i = 0; i < d; i++) {
    m1[i] /= n;
    m2[i] /= n;
  }
  for (int64_t k = lo; k < hi; k++) {
    for (int i = 0; i < d; i++) {
      for (int j = 0; j < d; j++) {
        c1[i * 3 + j] += (X1[k * d + i] - m1[i]) * (X1[k * d + j] - m1[j]);
        c2[i * 3 + j] += (X2[k * d + i] - m2[i]) * (X2[k * d + j] - m2[j]);
      }
    }
  }
  Estimate estimate;
  for (int i = 0; i < d; i++) {
    estimate.v[i] = (m2[i] - m1[i]) / span;
    for (int j = 0; j < d; j++) {
      const int ij = i * 3 + j;
      estimate.D[ij] = (c2[ij] - c1[ij]) / (n - 1) / (2.0 * span);
    }
  }
  return estimate;
}

// Standard error of the mean of get(0), ..., get(blocks - 1).
template <class Get>
double BlockError(int blocks, Get get) {
  double mean = 0, sum = 0;
  for (int b = 0; b < blocks; b++) mean += get(b);
  mean /= blocks;
  for (int b = 0; b < blocks; b++) {
    const double x = get(b) - mean;
    sum += x * x;
  }
  return std::sqrt(sum / (blocks - 1) / blocks);
}

// Fills in the results of point number `index` of the launch.
void Measure(const RunConfig& config, const std::vector<double>& X1,
             const std::vector<double>& X2, double span, int64_t index,
             PointResult* point) {
  const int d = config.d, blocks = config.blocks;
  const int64_t lo = index * config.ntraj;
  const Estimate all = Statistics(X1, X2, d, lo, lo + config.ntraj, span);
  std::vector<Estimate> parts;
  for (int b = 0; b < blocks; b++) {
    parts.push_back(Statistics(X1, X2, d, lo + b * config.ntraj / blocks,
                               lo + (b + 1) * config.ntraj / blocks, span));
  }
  std::copy(all.v.begin(), all.v.end(), point->v);
  std::copy(all.D.begin(), all.D.end(), point->Dm);
  for (int i = 0; i < d; i++) {
    point->v_err[i] = BlockError(blocks, [&](int b) { return parts[b].v[i]; });
    for (int j = 0; j < d; j++) {
      const int ij = i * 3 + j;
      point->Dm_err[ij] =
          BlockError(blocks, [&](int b) { return parts[b].D[ij]; });
    }
  }
}

void CheckConfig(const RunConfig& config) {
  if (config.blocks < 2 || config.ntraj < int64_t{2} * config.blocks) {
    throw std::invalid_argument(
        "need at least 2 blocks and 2 trajectories per block");
  }
  // Written so that nan fails too.
  const auto all = [](const std::vector<double>& values, double lowest,
                      bool strict) {
    return !values.empty() &&
           std::all_of(values.begin(), values.end(), [=](double x) {
             return strict ? x > lowest : x >= lowest;
           });
  };
  if (!all(config.tau, 0, true) || !all(config.D, 0, false) ||
      !all(config.amp, 0, false)) {
    throw std::invalid_argument("need tau > 0, D >= 0 and Da or va >= 0");
  }
  if (!(config.dt > 0) || !(config.frac >= 0 && config.frac < 1) ||
      !(config.period_over_sigma > 0) || config.block < 1) {
    throw std::invalid_argument(
        "need dt > 0, 0 <= frac < 1, period_over_sigma > 0 and block >= 1");
  }
  // The step number is a 32-bit counter of the random numbers in the kernel.
  if (!(config.T / config.dt <= static_cast<double>(kMaxSteps)) ||
      TransientSteps(config) >= TotalSteps(config)) {
    throw std::invalid_argument(
        "T must be longer than the transient and at most 2^32 - 1 steps");
  }
}

// All trajectories of one launch: their state on the GPU, and its time steps.
class Ensemble {
 public:
  Ensemble(const RunConfig& config, const std::vector<PointResult>& points)
      : d_(config.d),
        block_(config.block),
        size_(static_cast<int64_t>(points.size()) * config.ntraj),
        lattice_(config.pot == "tri" ? TriangularLattice()
                                     : CubicLattice(config.d)),
        pipeline_(BuildPipeline(config)),
        queue_([MetalDevice() newCommandQueue]) {
    SetInitialState(config, points);
    SetConstants(config);
  }

  // Advances all trajectories from step `from` to step `to`, in dispatches of
  // at most block_ steps: the GPU watchdog stops long ones. Calls
  // progress(step) after each finished dispatch that completes another tenth
  // of `total` steps.
  template <class Progress>
  void Advance(int64_t from, int64_t to, int64_t total, Progress progress) {
    for (int64_t done = from; done < to;) {
      const int64_t steps = std::min(block_, to - done);
      id<MTLCommandBuffer> command = Dispatch(done, steps);
      const int64_t tenth = 10 * done / total;
      done += steps;
      const bool report = 10 * done / total > tenth;
      if (!report && done < to) continue;
      [command waitUntilCompleted];
      if (command.error) {
        throw std::runtime_error("GPU error: " + Message(command.error));
      }
      if (report) progress(done);
    }
  }

  // Displacements since the start (size() x d): whole cells plus the
  // fractional position, in double.
  [[nodiscard]] std::vector<double> Displacements() const {
    const auto* s = static_cast<const float*>(positions_.contents);
    const auto* m = static_cast<const int*>(cells_.contents);
    std::vector<double> X(size_ * d_);
    for (int64_t k = 0; k < size_; k++) {
      for (int i = 0; i < d_; i++) {
        double x = 0;
        for (int j = 0; j < d_; j++) {
          const int64_t kj = k * d_ + j;
          x += lattice_.A[i * 3 + j] *
               (static_cast<double>(m[kj]) + static_cast<double>(s[kj]) -
                static_cast<double>(start_[kj]));
        }
        X[k * d_ + i] = x;
      }
    }
    return X;
  }

  [[nodiscard]] int64_t size() const { return size_; }

 private:
  // Uniform positions in the unit cell and stationary active noise, drawn on
  // the host.
  void SetInitialState(const RunConfig& config,
                       const std::vector<PointResult>& points) {
    std::vector<float> eta(size_ * d_);
    start_.resize(size_ * d_);
    std::mt19937_64 rng(config.seed);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    std::normal_distribution<double> normal(0.0, 1.0);
    for (int64_t k = 0; k < size_; k++) {
      const double tau = points[k / config.ntraj].tau;
      for (int i = 0; i < d_; i++) {
        const auto s = static_cast<float>(uniform(rng));
        start_[k * d_ + i] = s >= 1.0F ? 0.0F : s;
        eta[k * d_ + i] =
            static_cast<float>(normal(rng) / std::sqrt(2.0 * tau));
      }
    }
    std::vector<GpuPoint> gpu_points;
    for (const PointResult& p : points) {
      gpu_points.push_back(MakeGpuPoint(p, d_, config.dt));
    }
    positions_ = MakeBuffer(start_);
    noise_ = MakeBuffer(eta);
    cells_ = MakeBuffer(std::vector<int32_t>(size_ * d_, 0));
    points_ = MakeBuffer(gpu_points);
  }

  void SetConstants(const RunConfig& config) {
    for (int i = 0; i < 9; i++) {
      constants_.A[i] = static_cast<float>(lattice_.A[i]);
      constants_.Ainv[i] = static_cast<float>(lattice_.Ainv[i]);
    }
    const double amplitude = config.pot == "gauss"
                                 ? GaussAmplitude(config.V0, Sigma(config))
                                 : config.V0;
    constants_.V0 = static_cast<float>(amplitude);
    constants_.dt = static_cast<float>(config.dt);
    constants_.ntraj = static_cast<uint32_t>(config.ntraj);
    constants_.N = static_cast<uint32_t>(size_);
    constants_.seed_lo = static_cast<uint32_t>(config.seed);
    constants_.seed_hi = static_cast<uint32_t>(config.seed >> 32);
  }

  template <class T>
  static id<MTLBuffer> MakeBuffer(const std::vector<T>& data) {
    id<MTLBuffer> buffer =
        [MetalDevice() newBufferWithBytes:data.data()
                                   length:data.size() * sizeof(T)
                                  options:MTLResourceStorageModeShared];
    if (!buffer) throw std::runtime_error("cannot allocate the GPU buffers");
    return buffer;
  }

  // Starts `steps` time steps from step `first`, without waiting for them.
  id<MTLCommandBuffer> Dispatch(int64_t first, int64_t steps) {
    constants_.step0 = static_cast<uint32_t>(first);
    constants_.nsteps = static_cast<uint32_t>(steps);
    const NSUInteger group =
        std::min(pipeline_.maxTotalThreadsPerThreadgroup, kThreadsPerGroup);
    id<MTLCommandBuffer> command = [queue_ commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:pipeline_];
    [encoder setBuffer:positions_ offset:0 atIndex:0];
    [encoder setBuffer:cells_ offset:0 atIndex:1];
    [encoder setBuffer:noise_ offset:0 atIndex:2];
    [encoder setBuffer:points_ offset:0 atIndex:3];
    [encoder setBytes:&constants_ length:sizeof(constants_) atIndex:4];
    [encoder dispatchThreads:MTLSizeMake(size_, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
    [encoder endEncoding];
    [command commit];
    return command;
  }

  int d_;
  int64_t block_;
  int64_t size_;  // number of trajectories
  Lattice lattice_;
  id<MTLComputePipelineState> pipeline_;
  id<MTLCommandQueue> queue_;
  id<MTLBuffer> positions_, cells_, noise_, points_;
  std::vector<float> start_;  // initial fractional positions
  Consts constants_{};
};

std::vector<PointResult> RunLaunch(const RunConfig& config) {
  std::vector<PointResult> points = MakeGrid(config);
  if (static_cast<int64_t>(points.size()) > kMaxTrajectories / config.ntraj) {
    throw std::runtime_error("too many trajectories in one launch");
  }
  Ensemble ensemble(config, points);
  const int64_t total = TotalSteps(config);
  const int64_t transient = TransientSteps(config);
  std::fprintf(stderr,
               "metal device=%s d=%d pot=%s points=%zu traj/point=%lld "
               "total=%lld steps=%lld\n",
               DeviceName().c_str(), config.d, config.pot.c_str(),
               points.size(), config.ntraj, ensemble.size(), total);

  const auto start = std::chrono::steady_clock::now();
  const auto seconds = [start] {
    const auto now = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(now - start).count();
  };
  const auto progress = [&](int64_t done) {
    std::fprintf(stderr, "  %lld%%  %.1fs\n", 10 * (10 * done / total),
                 seconds());
  };
  ensemble.Advance(0, transient, total, progress);
  const std::vector<double> X1 = ensemble.Displacements();
  ensemble.Advance(transient, total, total, progress);
  const std::vector<double> X2 = ensemble.Displacements();

  const double span = static_cast<double>(total) * config.dt -
                      static_cast<double>(transient) * config.dt;
  for (size_t p = 0; p < points.size(); p++) {
    Measure(config, X1, X2, span, static_cast<int64_t>(p), &points[p]);
  }
  std::fprintf(stderr, "done: %zu points in %.1fs\n", points.size(), seconds());
  return points;
}

}  // namespace

RunConfig DefaultConfig() {
  const Config model = Config::Shared("model.toml");
  const Config simulation = Config::Shared("simulation.toml");
  RunConfig config{};
  config.V0 = model.Number("potential.critical_tilt");
  config.period_over_sigma = model.Number("potential.period_over_sigma");
  config.D = {model.Number("particle.D")};
  config.d = static_cast<int>(simulation.Integer("launch.d"));
  config.pot = simulation.Text("launch.pot");
  config.F = {simulation.Number("launch.F")};
  config.th = {simulation.Number("launch.th")};
  config.ph = {simulation.Number("launch.ph")};
  config.amp = {simulation.Number("launch.Da")};
  config.tau = {simulation.Number("launch.tau")};
  config.dt = simulation.Number("run.dt");
  config.T = simulation.Number("run.T");
  config.frac = simulation.Number("run.discard_fraction");
  config.ntraj = simulation.Integer("run.ntraj");
  config.seed = static_cast<uint64_t>(simulation.Integer("run.seed"));
  config.blocks = static_cast<int>(simulation.Integer("engine.blocks"));
  config.block = simulation.Integer("engine.steps_per_dispatch");
  return config;
}

std::string DeviceName() { return ToString(MetalDevice().name, "unknown"); }

void ResolvePotential(RunConfig* config) {
  static const std::map<int, std::string> defaults = {
      {1, "sep"}, {2, "tri"}, {3, "fcc"}};
  static const std::map<std::string, int> only_in = {{"tri", 2}, {"fcc", 3}};
  const auto by_dimension = defaults.find(config->d);
  if (by_dimension == defaults.end()) {
    throw std::invalid_argument("d must be 1, 2 or 3");
  }
  if (config->pot == "auto") {
    config->pot = by_dimension->second;
  }
  if (config->pot == "cos") config->pot = "sep";  // two names of one potential
  const auto restricted = only_in.find(config->pot);
  const bool exists_here =
      restricted == only_in.end() || restricted->second == config->d;
  if (PotentialId(config->pot) < 0 || !exists_here) {
    throw std::invalid_argument(
        "potential " + config->pot +
        " is not available in d=" + std::to_string(config->d));
  }
}

std::vector<PointResult> MakeGrid(const RunConfig& config) {
  // One list after the other multiplies the grid; the last one varies fastest.
  std::vector<PointResult> grid(1);
  const auto expand = [&grid](const std::vector<double>& values,
                              double PointResult::* field) {
    std::vector<PointResult> expanded;
    for (PointResult point : grid) {
      for (const double value : values) {
        point.*field = value;
        expanded.push_back(point);
      }
    }
    grid = std::move(expanded);
  };
  expand(config.F, &PointResult::F);
  expand(config.th, &PointResult::th);
  expand(config.ph, &PointResult::ph);
  expand(config.D, &PointResult::D);
  expand(config.amp, &PointResult::Da);  // v_a or D_a, converted below
  expand(config.tau, &PointResult::tau);
  for (PointResult& point : grid) {
    const double amplitude = point.Da;
    if (config.amp_is_va) point.Da = 0.5 * amplitude * amplitude * point.tau;
    point.va = std::sqrt(2 * point.Da / point.tau);
  }
  return grid;
}

std::vector<PointResult> Simulate(const RunConfig& config) {
  @autoreleasepool {
    RunConfig resolved = config;
    ResolvePotential(&resolved);
    CheckConfig(resolved);
    return RunLaunch(resolved);
  }
}

std::string CsvMeta(const RunConfig& config) {
  const double t1 = static_cast<double>(TransientSteps(config)) * config.dt;
  std::string meta = AOUP_FORMAT(
      "# aoup_metal d=%d pot=%s V0=%g dt=%g T=%g t1=%g ntraj=%lld seed=%llu "
      "float32 philox device=%s",
      config.d, config.pot.c_str(), config.V0, config.dt, config.T, t1,
      config.ntraj, config.seed, DeviceName().c_str());
  // Recorded when they differ from the paper, so that run_sims never takes the
  // rows of another model for finished ones.
  if (config.pot == "gauss" &&
      config.period_over_sigma != kPaperPeriodOverSigma) {
    meta += AOUP_FORMAT(" period_over_sigma=%g", config.period_over_sigma);
  }
  if (config.blocks != kPaperBlocks) {
    meta += AOUP_FORMAT(" blocks=%d", config.blocks);
  }
  return meta;
}

std::string CsvColumns(int d) {
  const char* axis = "xyz";
  std::string columns = "d,pot,Fmag,th,ph,D,Da,tau,va";
  for (int i = 0; i < d; i++) {
    columns += AOUP_FORMAT(",v%c,v%c_err", axis[i], axis[i]);
  }
  for (int i = 0; i < d; i++) {
    for (int j = i; j < d; j++) {
      columns +=
          AOUP_FORMAT(",D%c%c,D%c%c_err", axis[i], axis[j], axis[i], axis[j]);
    }
  }
  return columns;
}

std::string CsvParams(const RunConfig& config, const PointResult& point) {
  return AOUP_FORMAT("%d,%s,%g,%g,%g,%g,%g,%g,%g", config.d, config.pot.c_str(),
                     point.F, point.th, point.ph, point.D, point.Da, point.tau,
                     point.va);
}

std::string CsvRow(const RunConfig& config, const PointResult& point) {
  std::string row = CsvParams(config, point);
  for (int i = 0; i < config.d; i++) {
    row += AOUP_FORMAT(",%.6g,%.2g", point.v[i], point.v_err[i]);
  }
  for (int i = 0; i < config.d; i++) {
    for (int j = i; j < config.d; j++) {
      const int ij = i * 3 + j;
      row += AOUP_FORMAT(",%.6g,%.2g", point.Dm[ij], point.Dm_err[ij]);
    }
  }
  return row;
}

}  // namespace aoup
