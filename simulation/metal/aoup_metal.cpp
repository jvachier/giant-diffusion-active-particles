// Simulates one grid of parameters in one GPU launch and writes a CSV.
//
//   aoup_metal --config config/launch_example.toml
//   aoup_metal --d 2 --pot gauss --F 0:3:13 --va 0.45 --T 600 --out x.csv
//
// Every combination of the listed values is simulated and gives one row. The
// An existing file is never overwritten. The options are the ones of
// cpu_reference/aoup_nd.cpp, which takes single values.

#include <cstdio>
#include <exception>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "simulation/metal/aoup_engine.h"
#include "simulation/options.h"

namespace {

using File = std::unique_ptr<std::FILE, int (*)(std::FILE*)>;

// Registers every option of the program. `out` receives the output path.
aoup::Options MakeOptions(aoup::RunConfig* config, std::string* out) {
  aoup::Options options("usage: aoup_metal [options]");
  const auto set_amplitude = [config](bool is_va) {
    return [config, is_va](const std::string& value) {
      config->amp = aoup::ParseList(value);
      config->amp_is_va = is_va;
    };
  };
  options.Add("d", "dimension: 1, 2 or 3", &config->d);
  options.Add("pot", "sep, cos, tri (2D), fcc (3D), gauss", &config->pot);
  options.Add("V0", "critical tilt (gauss) or amplitude", &config->V0);
  options.Add("F", "list of tilts", &config->F);
  options.Add("th", "list of polar angles of the tilt (3D)", &config->th);
  options.Add("ph", "list of azimuths of the tilt (2D, 3D)", &config->ph);
  options.Add("D", "list of thermal diffusion coefficients", &config->D);
  options.Add("Da", "list of active diffusion coefficients",
              set_amplitude(false));
  options.Add("va", "list of active speeds, instead of --Da",
              set_amplitude(true));
  options.Add("tau", "list of persistence times", &config->tau);
  options.Add("dt", "time step", &config->dt);
  options.Add("T", "length of the run", &config->T);
  options.Add("frac", "fraction dropped as transient", &config->frac);
  options.Add("ntraj", "trajectories per point", &config->ntraj);
  options.Add("seed", "seed of the random numbers",
              [config](auto& value) { config->seed = aoup::ParseSeed(value); });
  options.Add("block", "time steps per GPU dispatch", &config->block);
  options.Add("out", "output file (default: standard output)", out);
  options.Add("kernel", "path of aoup.metal", &config->kernel);
  return options;
}

void WriteCsv(const aoup::RunConfig& config,
              const std::vector<aoup::PointResult>& points,
              const std::string& path) {
  const File file(path.empty() ? nullptr : std::fopen(path.c_str(), "w"),
                  std::fclose);
  if (!path.empty() && !file) throw std::runtime_error("cannot write " + path);
  std::FILE* out = file ? file.get() : stdout;
  std::fprintf(out, "%s\n%s\n", aoup::CsvMeta(config).c_str(),
               aoup::CsvColumns(config.d).c_str());
  for (const aoup::PointResult& point : points) {
    std::fprintf(out, "%s\n", aoup::CsvRow(config, point).c_str());
  }
  if (std::fflush(out) != 0) throw std::runtime_error("cannot write " + path);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    aoup::RunConfig config = aoup::DefaultConfig();
    std::string out;
    if (!MakeOptions(&config, &out).Parse(argc, argv)) return 0;
    if (!out.empty() && std::filesystem::exists(out)) {
      throw std::invalid_argument(out + " exists: choose another name");
    }
    aoup::ResolvePotential(&config);
    WriteCsv(config, aoup::Simulate(config), out);
    return 0;
  } catch (const std::invalid_argument& e) {
    std::fprintf(stderr, "error: %s\nsee --help\n", e.what());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
  }
  return 1;
}
