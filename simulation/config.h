// Reader for the parameter files in config/.
//
// It understands the subset of TOML that these files use: comments, [section]
// headers, and "key = value" on one line, where a value is a number, a quoted
// string or a flat array of them.
//
//   const aoup::Config model = aoup::Config::Shared("model.toml");
//   const double D = model.Number("particle.D");

#ifndef SIMULATION_CONFIG_H_
#define SIMULATION_CONFIG_H_

#include <cmath>
#include <cstdint>
#include <exception>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

#ifndef CONFIG_DIR
#error "define CONFIG_DIR (simulation/Makefile does)"
#endif

namespace aoup {

// Converts the whole of `text` to a finite number. Throws std::invalid_argument
// if anything is left over, unlike std::stod.
inline double ParseNumber(const std::string& text) {
  size_t used = 0;
  double value = 0;
  try {
    value = std::stod(text, &used);
  } catch (const std::exception&) {
    used = 0;
  }
  if (used == 0 || used != text.size() || !std::isfinite(value)) {
    throw std::invalid_argument("'" + text + "' is not a number");
  }
  return value;
}

// As ParseNumber, for integers. Accepts "20000" and "2e4", rejects "1.5".
inline int64_t ParseInteger(const std::string& text) {
  constexpr double kLargestExact = 9007199254740992.0;  // 2^53
  const double value = ParseNumber(text);
  if (!(value >= -kLargestExact && value <= kLargestExact) ||
      value != static_cast<double>(static_cast<int64_t>(value))) {
    throw std::invalid_argument("'" + text + "' is not an integer");
  }
  return static_cast<int64_t>(value);
}

// A seed: an integer from 0 to 2^64 - 1, in digits only.
inline uint64_t ParseSeed(const std::string& text) {
  const bool digits = text.find_first_not_of("0123456789") == std::string::npos;
  if (text.empty() || !digits) {
    throw std::invalid_argument("'" + text + "' is not a seed");
  }
  return std::stoull(text);
}

// The values of one file, looked up as "section.key".
class Config {
 public:
  // Reads `path`. Throws std::runtime_error if the file is missing or a line
  // is neither a section, a "key = value" pair nor a comment.
  explicit Config(std::string path) : path_(std::move(path)) {
    std::ifstream file(path_);
    if (!file) throw std::runtime_error("cannot read " + path_);
    std::string section;
    int number = 0;
    for (std::string line; std::getline(file, line);) {
      number++;
      line = Trim(line.substr(0, line.find('#')));
      if (line.empty()) continue;
      if (line.front() == '[' && line.back() == ']') {
        section = line.substr(1, line.size() - 2);
        continue;
      }
      const size_t equal = line.find('=');
      if (equal == std::string::npos) {
        throw std::runtime_error(path_ + (":" + std::to_string(number)) +
                                 ": expected key = value");
      }
      const std::string key = section + "." + Trim(line.substr(0, equal));
      values_[key] = Plain(Trim(line.substr(equal + 1)));
    }
  }

  // Opens a file of the config/ folder of the repository.
  static Config Shared(const std::string& name) {
    return Config(std::string(CONFIG_DIR) + "/" + name);
  }

  // The value of "section.key" as text: strings without their quotes, arrays
  // as "a,b,c". Throws std::runtime_error if it is missing.
  [[nodiscard]] const std::string& Text(const std::string& key) const {
    const auto it = values_.find(key);
    if (it == values_.end()) {
      throw std::runtime_error(path_ + ": missing " + key);
    }
    return it->second;
  }

  [[nodiscard]] double Number(const std::string& key) const {
    return Convert(key, ParseNumber);
  }

  [[nodiscard]] int64_t Integer(const std::string& key) const {
    return Convert(key, ParseInteger);
  }

  // Every value of the file by "section.key".
  [[nodiscard]] const std::map<std::string, std::string>& values() const {
    return values_;
  }

 private:
  static std::string Trim(const std::string& text) {
    constexpr const char* kBlank = " \t\r";
    const size_t first = text.find_first_not_of(kBlank);
    if (first == std::string::npos) return "";
    return text.substr(first, text.find_last_not_of(kBlank) - first + 1);
  }

  // Drops quotes, and the brackets and blanks of an array.
  static std::string Plain(const std::string& value) {
    const bool array = value.size() > 1 && value.front() == '[';
    std::string plain;
    for (const char c : array ? value.substr(1, value.size() - 2) : value) {
      if (c != '"' && !(array && c == ' ')) plain += c;
    }
    return plain;
  }

  template <class T>
  [[nodiscard]] T Convert(const std::string& key,
                          T (*parse)(const std::string&)) const {
    try {
      return parse(Text(key));
    } catch (const std::invalid_argument& e) {
      throw std::runtime_error(path_ + (": " + key) + ": " + e.what());
    }
  }

  std::string path_;
  std::map<std::string, std::string> values_;
};

}  // namespace aoup

#endif  // SIMULATION_CONFIG_H_
