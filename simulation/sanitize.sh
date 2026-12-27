#!/bin/sh
# Short runs of the sanitized programs (make sanitize). Any error stops with a non-zero status.
set -eu
bin=$1
work=$(mktemp -d "$bin/run.XXXXXX")
for d in 1 2 3; do
    for program in aoup_metal aoup_nd; do
        "$bin/$program" --d $d --pot gauss --F 1 --va 0.45 --T 5 --ntraj 200 > "$work/$program.$d.csv"
    done
done
"$bin/aoup_metal" --config ../config/launch_example.toml --T 5 --ntraj 200 --out "$work/launch.csv"
cat > "$work/plan.csv" <<PLAN
mode,out,dir,scen,tau,D,va,V0,F,T,dt,ntraj,seed
table,$work/table.csv,1d,s2,1,0.1,0.45,1,0.5 1,5,0.005,200,1
file,$work/file.csv,111,s2,1,0.1,0.45,1,1,5,0.005,200,1
PLAN
"$bin/run_sims" "$work/plan.csv"
"$bin/run_sims" "$work/plan.csv" | grep "2 done, 0 to run"

# Unusable parameters must be refused, not simulated.
for program in aoup_metal aoup_nd; do
    for bad in "--tau 0" "--D -1" "--F nan" "--T 0" "--dt 0" "--frac 1" "--ntraj 1.5" "--seed 12abc" "--pot none" "--d 4"; do
        if "$bin/$program" --d 1 --pot gauss --T 5 --ntraj 200 $bad > /dev/null 2>&1; then
            echo "$program accepted $bad"
            exit 1
        fi
    done
done
if "$bin/aoup_metal" --d 1 --T 5 --ntraj 200 --out "$work/launch.csv" > /dev/null 2>&1; then
    echo "aoup_metal overwrote a file"
    exit 1
fi
echo "sanitize passed"
