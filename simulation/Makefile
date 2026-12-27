# Native simulation programs (macOS, Apple GPU). Everything is built in simulation/build/. The programs read their
# parameters from ../config when they start: changing a parameter needs no rebuild.
#   make          aoup_metal and run_sims
#   make cpu      the float64 CPU reference (needs an OpenMP compiler: brew install llvm)
#   make lint     Google style (clang-format, cpplint), warnings as errors, clang-tidy
#   make format   apply the formatting
#   make sanitize short runs under the address and undefined-behaviour sanitizers
#   make check    rerun one stored result and compare (about 10 s; identical digits on an Apple M2)
BUILD    := build
CXX      := xcrun clang++
# Includes are written from the repository root, as in the Google style.
CONFIG   := -I.. -DCONFIG_DIR='"$(abspath ../config)"'
# -Wconversion without two intended cases: counts (long) in double arithmetic, and signed indices.
WARNINGS := -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wno-sign-conversion -Wno-implicit-int-float-conversion
CXXFLAGS := -O3 -std=c++17 $(WARNINGS) $(CONFIG)
FRAMEWORKS := -framework Metal -framework Foundation
OMP_CXX  ?= $(shell brew --prefix llvm 2>/dev/null)/bin/clang++
CPUFLAGS := -std=c++17 -fopenmp $(WARNINGS) $(CONFIG)
SOURCES  := metal/aoup_engine.mm metal/aoup_metal.cpp metal/run_sims.cpp cpu_reference/aoup_nd.cpp
HEADERS  := config.h options.h metal/aoup_engine.h
FORMATTED := $(SOURCES) $(HEADERS) metal/aoup.metal
SANITIZE := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all
REFERENCE := ../results/sims/tau_scan_1d/sim_tau0.01_T100.csv

.PHONY: all cpu check lint format-check cpplint format tidy sanitize clean
all: $(BUILD)/aoup_metal $(BUILD)/run_sims

$(BUILD):
	mkdir -p $@

$(BUILD)/aoup.metal: metal/aoup.metal | $(BUILD)
	cp $< $@

$(BUILD)/aoup_engine.o: metal/aoup_engine.mm $(HEADERS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -fobjc-arc -c -o $@ $<

$(BUILD)/%: metal/%.cpp $(HEADERS) $(BUILD)/aoup_engine.o $(BUILD)/aoup.metal
	$(CXX) $(CXXFLAGS) $(FRAMEWORKS) -o $@ $< $(BUILD)/aoup_engine.o

cpu: $(BUILD)/aoup_nd
$(BUILD)/aoup_nd: cpu_reference/aoup_nd.cpp $(HEADERS) | $(BUILD)
	$(OMP_CXX) -O3 -march=native $(CPUFLAGS) -o $@ $<

lint: format-check cpplint tidy

# The checks that need no compiler; exceptions to the style are in ../CPPLINT.cfg.
cpplint:
	cd .. && uv run cpplint --quiet $(addprefix simulation/,$(SOURCES) $(HEADERS))

format-check:
	uv run clang-format --dry-run --Werror $(FORMATTED)

format:
	uv run clang-format -i $(FORMATTED)

# One target per file, so that make -j runs them in parallel.
TIDY := $(SOURCES:%=tidy-%)
.PHONY: $(TIDY)
tidy: $(TIDY)
$(TIDY): tidy-%:
	$(CXX) -std=c++17 -fobjc-arc -fsyntax-only -Werror $(WARNINGS) -Wno-unknown-pragmas $(CONFIG) $*
	uv run clang-tidy --quiet $* -- -std=c++17 -fobjc-arc -isysroot "$$(xcrun --show-sdk-path)" $(CONFIG)

# Every run writes to a new directory in build/sanitize/. The CPU reference is built with Apple clang, without OpenMP:
# programs built with the address sanitizer of Homebrew LLVM hang on macOS 27.
sanitize: $(BUILD)/aoup.metal
	mkdir -p $(BUILD)/sanitize
	cp $(BUILD)/aoup.metal $(BUILD)/sanitize/
	$(CXX) $(CXXFLAGS) $(SANITIZE) -fobjc-arc $(FRAMEWORKS) -o $(BUILD)/sanitize/aoup_metal metal/aoup_metal.cpp metal/aoup_engine.mm
	$(CXX) $(CXXFLAGS) $(SANITIZE) -fobjc-arc $(FRAMEWORKS) -o $(BUILD)/sanitize/run_sims metal/run_sims.cpp metal/aoup_engine.mm
	$(CXX) $(CXXFLAGS) -Wno-unknown-pragmas $(SANITIZE) -o $(BUILD)/sanitize/aoup_nd cpu_reference/aoup_nd.cpp
	sh sanitize.sh $(BUILD)/sanitize

check: all
	@test -f $(REFERENCE) || { echo "$(REFERENCE) is missing: this check needs the data of the paper"; exit 1; }
	rm -f $(BUILD)/check.csv
	cd .. && simulation/$(BUILD)/run_sims simulation/plans/check.csv
	@grep -v '^#' $(REFERENCE) > $(BUILD)/expected.txt
	@grep -v '^#' $(BUILD)/check.csv | diff $(BUILD)/expected.txt - && echo "check passed: identical to $(REFERENCE)"

clean:
	rm -rf $(BUILD)
