// Options of the native programs, from the command line or from a launch file.
//
// A program registers each option once, with the variable that receives it. The
// same table then serves three purposes: "--name value" on the command line,
// "name = value" in the [launch] section of a file given with --config, and the
// help text. The command line takes precedence over the file.
//
//   aoup::Options options("usage: program [options]");
//   options.Add("dt", "time step", &dt);
//   if (!options.Parse(argc, argv)) return 0;  // --help was given

#ifndef SIMULATION_OPTIONS_H_
#define SIMULATION_OPTIONS_H_

#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "simulation/config.h"

namespace aoup {

// Parses "a,b,c" (with separator `separator`) or "start:stop:count", a range
// that includes both ends. Throws std::invalid_argument on malformed input.
inline std::vector<double> ParseList(const std::string& text,
                                     char separator = ',') {
  const auto split = [&text](char at) {
    std::vector<std::string> parts;
    size_t start = 0;
    for (size_t end = text.find(at); end != std::string::npos;
         end = text.find(at, start)) {
      parts.push_back(text.substr(start, end - start));
      start = end + 1;
    }
    parts.push_back(text.substr(start));
    return parts;
  };
  std::vector<double> values;
  if (text.find(':') == std::string::npos) {
    for (const std::string& x : split(separator)) {
      values.push_back(ParseNumber(x));
    }
    return values;
  }
  const std::vector<std::string> range = split(':');
  if (range.size() != 3) {
    throw std::invalid_argument("a range is start:stop:count, got " + text);
  }
  const double a = ParseNumber(range[0]);
  const double b = ParseNumber(range[1]);
  const int64_t n = ParseInteger(range[2]);
  if (n < 1) throw std::invalid_argument("empty range " + text);
  for (int64_t i = 0; i < n; i++) {
    const auto k = static_cast<double>(i);
    values.push_back(n == 1 ? a : a + (b - a) * k / static_cast<double>(n - 1));
  }
  return values;
}

// The table of options of one program.
class Options {
 public:
  using Setter = std::function<void(const std::string&)>;

  // `usage` is the first line of the help text.
  explicit Options(std::string usage) : usage_(std::move(usage)) {}

  // Registers "--name value"; `set` receives the text of the value.
  void Add(const std::string& name, const std::string& help, Setter set) {
    names_.push_back(name);
    entries_[name] = {help, std::move(set), true};
  }
  void Add(const std::string& name, const std::string& help, double* target) {
    Add(name, help,
        [target](const std::string& v) { *target = ParseNumber(v); });
  }
  void Add(const std::string& name, const std::string& help, int* target) {
    Add(name, help, [target](const std::string& v) {
      *target = static_cast<int>(ParseInteger(v));
    });
  }
  void Add(const std::string& name, const std::string& help, int64_t* target) {
    Add(name, help,
        [target](const std::string& v) { *target = ParseInteger(v); });
  }
  void Add(const std::string& name, const std::string& help,
           std::string* target) {
    Add(name, help, [target](const std::string& v) { *target = v; });
  }
  void Add(const std::string& name, const std::string& help,
           std::vector<double>* target) {
    Add(name, help, [target](const std::string& v) { *target = ParseList(v); });
  }

  // Registers "--name", which takes no value.
  void AddFlag(const std::string& name, const std::string& help, bool* target) {
    names_.push_back(name);
    entries_[name] = {help, [target](const std::string&) { *target = true; },
                      false};
  }

  // Accepts one argument without a name, such as an input file.
  void AddPositional(std::string* target) { positional_ = target; }

  // Reads the arguments, after the launch file if --config is among them.
  // Returns false if only the help was asked for (and printed). Throws
  // std::invalid_argument for an unknown option or a bad value.
  bool Parse(int argc, char** argv) {
    const std::vector<std::string> arguments(argv + 1, argv + argc);
    std::vector<std::pair<std::string, std::string>> given;
    for (size_t i = 0; i < arguments.size(); i++) {
      const std::string& argument = arguments[i];
      if (argument == "--help" || argument == "-h") {
        std::fputs(Help().c_str(), stdout);
        return false;
      }
      if (argument.rfind("--", 0) != 0) {
        SetPositional(argument);
        continue;
      }
      const std::string name = argument.substr(2);
      if (name != "config" && !Find(name).takes_value) {
        given.emplace_back(name, "");
        continue;
      }
      if (++i == arguments.size()) {
        throw std::invalid_argument("missing value for " + argument);
      }
      if (name == "config") {
        ReadFile(arguments[i]);
      } else {
        given.emplace_back(name, arguments[i]);
      }
    }
    for (const auto& [name, value] : given) Set(name, value);
    return true;
  }

  // The usage line and one line per option.
  [[nodiscard]] std::string Help() const {
    std::string text = usage_ + "\n";
    for (const std::string& name : names_) {
      text += Line(name, entries_.at(name).help);
    }
    text += Line("config", "file with a [launch] section: name = value");
    text += "Lists are a,b,c or start:stop:count. ";
    text += "Defaults: config/model.toml, config/simulation.toml.\n";
    return text;
  }

 private:
  struct Entry {
    std::string help;
    Setter set;
    bool takes_value;
  };

  static std::string Line(const std::string& name, const std::string& help) {
    constexpr size_t kWidth = 10;
    std::string line = "  --" + name;
    line.append(name.size() < kWidth ? kWidth - name.size() : 1, ' ');
    return line.append(help).append("\n");
  }

  [[nodiscard]] const Entry& Find(const std::string& name) const {
    const auto it = entries_.find(name);
    if (it == entries_.end()) {
      throw std::invalid_argument("unknown option " + name);
    }
    return it->second;
  }

  void Set(const std::string& name, const std::string& value) const {
    try {
      Find(name).set(value);
    } catch (const std::invalid_argument& e) {
      throw std::invalid_argument(name + ": " + e.what());
    }
  }

  void SetPositional(const std::string& argument) {
    if (positional_ == nullptr || !positional_->empty()) {
      throw std::invalid_argument("unexpected argument " + argument);
    }
    *positional_ = argument;
  }

  void ReadFile(const std::string& path) const {
    const std::string section = "launch.";
    const Config file(path);
    for (const auto& [key, value] : file.values()) {
      if (key.rfind(section, 0) != 0) {
        std::string message = key;
        message.append(" is outside [launch] in ").append(path);
        throw std::invalid_argument(message);
      }
      const std::string name = key.substr(section.size());
      if (!Find(name).takes_value) {
        throw std::invalid_argument(name + " is for the command line only");
      }
      Set(name, value);
    }
  }

  std::string usage_;
  std::vector<std::string> names_;  // in the order of the help text
  std::map<std::string, Entry> entries_;
  std::string* positional_ = nullptr;
};

}  // namespace aoup

#endif  // SIMULATION_OPTIONS_H_
