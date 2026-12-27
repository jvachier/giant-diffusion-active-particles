// Runs a plan of simulations: one GPU launch per line, one after the other.
//
//   run_sims simulation/plans/tau_scan_1d.csv [--dry] [--rerr 0.03]
//
// Run from the repository root: the paths in a plan are relative to the current
// directory. The format is described in simulation/plans/README.md. Plans are
// resumable, and nothing that exists is overwritten or computed twice:
//   mode file   the launch has its own CSV (aoup_metal format), skipped if that
//               file exists
//   mode table  the rows are appended to a shared CSV with the extra columns
//               scen,dir,T, skipped if they are already there
//
// With --rerr, the points of a table whose relative standard error on D_par
// exceeds the given value are run again with twice T and the next seed, at most
// rerun.max_reruns times and never beyond --Tmax (config/simulation.toml).

#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "simulation/config.h"
#include "simulation/metal/aoup_engine.h"
#include "simulation/options.h"

namespace {

namespace fs = std::filesystem;
using aoup::PointResult;
using aoup::RunConfig;

constexpr const char* kPlanHeader =
    "mode,out,dir,scen,tau,D,va,V0,F,T,dt,ntraj,seed";

// Columns that identify a row of a table: scen,dir,T and the nine parameters.
constexpr int kKeyColumns = 12;

// A tilt direction: dimension and spherical angles.
struct Direction {
  int d;
  double th, ph;
};

// One line of a plan.
struct Launch {
  bool table;  // append to a shared table instead of writing one file
  std::string out, dir, scen;
  RunConfig config;
};

// When and how often noisy points are run again.
struct RerunRule {
  double target = 0;  // relative standard error on D_par; 0: never rerun
  double T_max = 0;
  int64_t max_reruns = 0;
};

const Direction& FindDirection(const std::string& name) {
  static const std::map<std::string, Direction> directions = {
      {"1d", {1, 1.5707963268, 0.0}},           {"10", {2, 1.5707963268, 0.0}},
      {"11", {2, 1.5707963268, 0.7853981634}},  {"100", {3, 1.5707963268, 0.0}},
      {"111", {3, 0.9553166181, 0.7853981634}},
  };
  const auto it = directions.find(name);
  if (it == directions.end()) {
    throw std::invalid_argument("unknown direction " + name);
  }
  return it->second;
}

// The fields of a plan line by column name.
std::map<std::string, std::string> SplitLine(const std::string& line) {
  std::map<std::string, std::string> fields;
  std::stringstream names(kPlanHeader), values(line);
  std::string name, value;
  while (std::getline(names, name, ',')) {
    if (!std::getline(values, value, ',')) {
      throw std::invalid_argument("missing column " + name);
    }
    fields[name] = value;
  }
  if (std::getline(values, value)) throw std::invalid_argument("extra column");
  return fields;
}

Launch ParseLaunch(const std::string& line) {
  const std::map<std::string, std::string> fields = SplitLine(line);
  const auto number = [&fields](const char* name) {
    return aoup::ParseNumber(fields.at(name));
  };
  const std::string& mode = fields.at("mode");
  if (mode != "file" && mode != "table") {
    throw std::invalid_argument("mode must be file or table");
  }
  const Direction& direction = FindDirection(fields.at("dir"));
  RunConfig config = aoup::DefaultConfig();
  config.d = direction.d;
  config.th = {direction.th};
  config.ph = {direction.ph};
  config.pot = "gauss";
  config.tau = {number("tau")};
  config.D = {number("D")};
  config.amp = {number("va")};
  config.amp_is_va = true;
  config.V0 = number("V0");
  config.F = aoup::ParseList(fields.at("F"), ' ');
  config.T = number("T");
  config.dt = number("dt");
  config.ntraj = aoup::ParseInteger(fields.at("ntraj"));
  config.seed = aoup::ParseSeed(fields.at("seed"));
  return {mode == "table", fields.at("out"), fields.at("dir"),
          fields.at("scen"), config};
}

// Reads a plan. Throws std::runtime_error with the line number on an error.
std::vector<Launch> ReadPlan(const std::string& path) {
  std::ifstream file(path);
  if (!file) throw std::runtime_error("cannot read plan " + path);
  std::vector<Launch> plan;
  bool header = false;
  int number = 0;
  for (std::string line; std::getline(file, line);) {
    number++;
    if (line.empty() || line[0] == '#') continue;
    try {
      if (header) {
        plan.push_back(ParseLaunch(line));
      } else if (line != kPlanHeader) {
        throw std::invalid_argument(std::string("expected the header ") +
                                    kPlanHeader);
      }
      header = true;
    } catch (const std::exception& e) {
      throw std::runtime_error(path + (":" + std::to_string(number)) + ": " +
                               e.what());
    }
  }
  return plan;
}

std::string TableMeta(const Launch& launch) {
  return aoup::CsvMeta(launch.config)
      .append(" scen=")
      .append(launch.scen)
      .append(" dir=")
      .append(launch.dir);
}

std::string TablePrefix(const Launch& launch) {
  char T[32];
  std::snprintf(T, sizeof(T), "%g", launch.config.T);
  return launch.scen + "," + launch.dir + "," + T + ",";
}

std::string TableHeader(int d) { return "scen,dir,T," + aoup::CsvColumns(d); }

// The first `count` columns of a CSV line.
std::string FirstColumns(const std::string& line, int count) {
  size_t end = line.find(',');
  for (int k = 1; k < count && end != std::string::npos; k++) {
    end = line.find(',', end + 1);
  }
  return line.substr(0, end);
}

// The rows of a table, each identified by the comment line of its launch and
// its parameter columns.
std::set<std::string> TablePoints(const std::string& path, int d) {
  std::set<std::string> found;
  std::ifstream file(path);
  const std::string header = TableHeader(d);
  std::string meta;
  for (std::string line; std::getline(file, line);) {
    if (line.empty() || line == header) continue;
    if (line[0] == '#') {
      meta = line;
      continue;
    }
    if (line.rfind("scen,", 0) == 0) {
      throw std::runtime_error(
          path + " has other columns: use one table per dimension");
    }
    found.insert(meta + "\n" + FirstColumns(line, kKeyColumns));
  }
  return found;
}

// Whether the results of a launch are already on disk.
bool IsFinished(const Launch& launch) {
  if (!fs::exists(launch.out)) return false;
  if (!launch.table) return true;
  const std::set<std::string> found = TablePoints(launch.out, launch.config.d);
  const std::string start = TableMeta(launch) + "\n" + TablePrefix(launch);
  for (const PointResult& point : aoup::MakeGrid(launch.config)) {
    if (found.count(start + aoup::CsvParams(launch.config, point)) == 0) {
      return false;
    }
  }
  return true;
}

// Writes the CSV of a launch under a temporary name and renames it when it is
// complete, so that an interrupted run leaves no result.
void WriteFile(const Launch& launch, const std::vector<PointResult>& points) {
  const std::string temporary = launch.out + ".tmp";
  {
    std::ofstream file(temporary);
    file << aoup::CsvMeta(launch.config) << "\n"
         << aoup::CsvColumns(launch.config.d) << "\n";
    for (const PointResult& point : points) {
      file << aoup::CsvRow(launch.config, point) << "\n";
    }
    if (!file.flush()) throw std::runtime_error("cannot write " + temporary);
  }
  fs::rename(temporary, launch.out);
}

void AppendTable(const Launch& launch, const std::vector<PointResult>& points) {
  const bool fresh = !fs::exists(launch.out);
  std::ofstream file(launch.out, std::ios::app);
  file << TableMeta(launch) << "\n";
  if (fresh) file << TableHeader(launch.config.d) << "\n";
  for (const PointResult& point : points) {
    file << TablePrefix(launch) << aoup::CsvRow(launch.config, point) << "\n";
  }
  if (!file.flush()) throw std::runtime_error("cannot write " + launch.out);
}

// Unit vector of the tilt of a point.
std::vector<double> TiltDirection(int d, const PointResult& point) {
  if (d == 1) return {1.0};
  if (d == 2) return {std::cos(point.ph), std::sin(point.ph)};
  return {std::sin(point.th) * std::cos(point.ph),
          std::sin(point.th) * std::sin(point.ph), std::cos(point.th)};
}

// Relative standard error of D_par = u.D.u, with u the tilt direction. The
// independent components of D have independent errors; an off-diagonal one
// enters twice.
double RelativeError(int d, const PointResult& point) {
  const std::vector<double> u = TiltDirection(d, point);
  double value = 0, variance = 0;
  for (int a = 0; a < d; a++) {
    for (int b = a; b < d; b++) {
      const double weight = (a == b ? 1 : 2) * u[a] * u[b];
      value += weight * point.Dm[a * 3 + b];
      variance += std::pow(weight * point.Dm_err[a * 3 + b], 2);
    }
  }
  return std::sqrt(variance) / std::fabs(value);
}

// Runs a launch and stores its results; repeats noisy points of a table.
void Run(Launch launch, const RerunRule& rule) {
  const fs::path folder = fs::path(launch.out).parent_path();
  if (!folder.empty()) fs::create_directories(folder);
  RunConfig& config = launch.config;
  if (!launch.table) {
    WriteFile(launch, aoup::Simulate(config));
    return;
  }
  for (int64_t attempt = 0;; attempt++) {
    const std::vector<PointResult> points = aoup::Simulate(config);
    AppendTable(launch, points);
    if (rule.target <= 0 || attempt == rule.max_reruns ||
        2 * config.T > rule.T_max) {
      return;
    }
    std::vector<double> noisy;
    for (const PointResult& point : points) {
      if (RelativeError(config.d, point) > rule.target) {
        noisy.push_back(point.F);
      }
    }
    if (noisy.empty()) return;
    config.F = noisy;
    config.T *= 2;
    config.seed++;
    std::printf("  %zu points above the error target: again with T=%g\n",
                noisy.size(), config.T);
  }
}

double EstimatedSeconds(const RunConfig& config, double steps_per_second_2d) {
  const double steps = config.T / config.dt *
                       static_cast<double>(config.ntraj) *
                       static_cast<double>(config.F.size());
  return steps * config.d / 2 / steps_per_second_2d;
}

void PrintLaunch(size_t number, size_t count, const Launch& launch) {
  const RunConfig& c = launch.config;
  std::printf("[%zu/%zu] %s %s tau=%g D=%g va=%g T=%g dt=%g: %zu tilts -> %s\n",
              number, count, launch.dir.c_str(), launch.scen.c_str(), c.tau[0],
              c.D[0], c.amp[0], c.T, c.dt, c.F.size(), launch.out.c_str());
  std::fflush(stdout);
}

// Runs what is missing of the plan at `path`, or only lists it if `dry`.
void RunPlan(const std::string& path, bool dry, const RerunRule& rule,
             double steps_per_second_2d) {
  const std::vector<Launch> plan = ReadPlan(path);
  std::vector<Launch> missing;
  double seconds = 0;
  for (const Launch& launch : plan) {
    if (IsFinished(launch)) continue;
    missing.push_back(launch);
    seconds += EstimatedSeconds(launch.config, steps_per_second_2d);
  }
  std::printf(
      "%s: %zu launches, %zu done, %zu to run, about %.1f min of GPU time "
      "(M2)\n",
      path.c_str(), plan.size(), plan.size() - missing.size(), missing.size(),
      seconds / 60);
  for (size_t k = 0; k < missing.size(); k++) {
    PrintLaunch(k + 1, missing.size(), missing[k]);
    if (!dry) Run(missing[k], rule);
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const aoup::Config settings = aoup::Config::Shared("simulation.toml");
    RerunRule rule;
    rule.T_max = settings.Number("rerun.T_max");
    rule.max_reruns = settings.Integer("rerun.max_reruns");
    std::string plan;
    bool dry = false;
    aoup::Options options("usage: run_sims PLAN.csv [options]");
    options.AddPositional(&plan);
    options.AddFlag("dry", "list what is missing, run nothing", &dry);
    options.Add("rerr", "rerun points above this relative error", &rule.target);
    options.Add("Tmax", "longest run length of a rerun", &rule.T_max);
    if (!options.Parse(argc, argv)) return 0;
    if (plan.empty()) throw std::invalid_argument("no plan given");
    RunPlan(plan, dry, rule, settings.Number("engine.steps_per_second_2d"));
    return 0;
  } catch (const std::invalid_argument& e) {
    std::fprintf(stderr, "error: %s\nsee --help\n", e.what());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
  }
  return 1;
}
