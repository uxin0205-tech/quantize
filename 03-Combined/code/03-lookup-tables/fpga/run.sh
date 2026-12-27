#!/usr/bin/env bash
# Run from the original runtime root after loading the Vivado tool environment.
set -euo pipefail
mode=${1:?literal, delta_dist, delta_pool or delta_block}
target=${2:-all}
case "$mode" in literal|delta_dist|delta_block|delta_pool) ;; *) exit 2;; esac
case "$target" in all|rtl|build|post) ;; *) exit 2;; esac
python3 -B -m study27.hardware.prepare "$mode"
cd "runs/final06/study27/rtl/$mode"
simulate() {
    local kind="$1"
    local design="$2"
    mkdir -p "$kind"
    (
        cd "$kind"
        # Include and memory files are identical across both simulations.
        for f in ../*.svh ../*.mem; do
            ln -sfn "$f" "$(basename "$f")"
        done
        xvlog --sv "../$design" ../tb.sv
        xvlog "$XILINX_VIVADO/data/verilog/src/glbl.v"
        xelab --mt 2 -L unisims_ver -L unimacro_ver -L secureip tb glbl -s "check_$kind"
        xsim "check_$kind" -runall | tee "../$kind.log"
        grep -q '^ROM_OK ' "../$kind.log"
    )
}
if [[ "$target" == all || "$target" == rtl ]]; then
    simulate rtl wrapper.sv
fi
if [[ "$target" == all || "$target" == build ]]; then
    grep -q '^ROM_OK ' rtl.log
    vivado -mode batch -notrace -nojournal -nolog -source implement.tcl > run.log 2>&1 || { tail -25 run.log; exit 1; }
    grep '^ROM_ROUTE' run.log
fi
if [[ "$target" == all || "$target" == post ]]; then
    grep -q '^ROM_ROUTE' run.log
    simulate post mapped.v
fi
