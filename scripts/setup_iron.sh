#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Scott Boudreaux / Elyan Labs. Commercial license: see COMMERCIAL.md
#
# open-xdna :: IRON / mlir-aie setup (Phase A — the network part)
# Run this in YOUR shell (it needs internet), from anywhere:
#   bash scripts/setup_iron.sh
#
# Target: AMD XDNA1 / Phoenix-Hawk-Point NPU (RyzenAI-npu1) on Ubuntu 25.10+.
# Installs the open-source IRON framework + Peano (llvm-aie) AIE compiler via wheels.
# The venv interpreter is matched to the system pyxrt ABI (verified on 25.10
# py3.13 and 26.04 py3.14; see issue #2).
#
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

echo "==> [1/6] Clone mlir-aie (IRON framework + programming examples)"
# Keep the checkout in the same era as the release wheel installed below:
# main-branch examples/requirements drift ahead of the wheels and break the
# pairing (e.g. ImportError on APIs the wheel does not have yet, #2 problem 4).
# Override with MLIR_AIE_TAG=main if you really want the bleeding edge.
MLIR_AIE_TAG="${MLIR_AIE_TAG:-v1.3.4}"
if [ ! -d mlir-aie/.git ]; then
  git clone https://github.com/Xilinx/mlir-aie.git
else
  echo "    already cloned; pulling latest"
  git -C mlir-aie pull --ff-only || true
fi
git -C mlir-aie checkout "$MLIR_AIE_TAG"
cd mlir-aie
echo "    mlir-aie commit: $(git rev-parse --short HEAD) ($MLIR_AIE_TAG)"

echo "==> [2/6] Create venv (interpreter matched to the system pyxrt ABI)"
# XRT ships pyxrt only for the system CPython (e.g. cp314 on Ubuntu 26.04);
# IRON probes devices through `import pyxrt`, so the venv must use the same
# ABI or device detection reports "no NPU runtime device" (#2 problem 2).
PYXRT_SO="$(ls /opt/xilinx/xrt/python/pyxrt.cpython-*.so 2>/dev/null | head -1 || true)"
PYVER="$(basename "${PYXRT_SO:-}" | sed -n 's/^pyxrt\.cpython-\(3[0-9]*\)-.*/\1/p')"
PYBIN="python3"
if [ -n "$PYVER" ]; then
  PYVER_DOT="${PYVER%??}.${PYVER#3}"   # 314 -> 3.14, 313 -> 3.13
  if command -v "python$PYVER_DOT" >/dev/null 2>&1; then
    PYBIN="python$PYVER_DOT"
  else
    echo "    WARNING: pyxrt is $PYVER_DOT but python$PYVER_DOT not found; using python3" >&2
  fi
fi
echo "    venv interpreter: $PYBIN (pyxrt ABI: ${PYVER:-system default})"
if [ ! -d ironenv ]; then
  "$PYBIN" -m venv ironenv
fi
# shellcheck disable=SC1091
source ironenv/bin/activate
python3 -m pip install --upgrade pip wheel

echo "==> [3/6] Install IRON wheel (mlir_aie, latest-wheels-4)"
python3 -m pip install mlir_aie \
  -f https://github.com/Xilinx/mlir-aie/releases/expanded_assets/latest-wheels-4

echo "==> [4/6] Install Peano / llvm-aie (AIE LLVM backend, nightly)"
python3 -m pip install llvm-aie \
  -f https://github.com/Xilinx/llvm-aie/releases/expanded_assets/nightly

echo "==> [5/6] Install example python requirements (paired with the wheel)"
# main-branch requirements.txt tracks the eudsl *main* line; upgrading to it
# breaks `import aie.iron` against release wheels (the 1.3.4 wheel vendors
# eudsl under aie/extras and expects the matching pairing, #2 problem 3).
# Release wheels are paired with the aie-vendored eudsl build from the
# llvm.github.io index; update the pin when a new wheel re-pairs. Dev
# installs fall back to requirements.txt.
MLIR_AIE_VER="$(python3 -m pip show mlir_aie 2>/dev/null | sed -n 's/^Version: //p' || true)"
case "$MLIR_AIE_VER" in
  1.3.4)
    python3 -m pip install numpy "eudsl-python-extras==0.1.0.20260520.827+af15e49" \
      -f https://llvm.github.io/eudsl
    ;;
  *)
    [ -f python/requirements.txt ] && python3 -m pip install -r python/requirements.txt || true
    ;;
esac
[ -f programming_examples/requirements.txt ] && python3 -m pip install -r programming_examples/requirements.txt || true

echo "==> [6/6] Sanity check: import aie + locate peano"
python3 - <<'PY'
import importlib, sys
ok = True
try:
    import aie
    print("    aie module OK ->", aie.__file__)
except Exception as e:
    print("    aie import FAILED:", e); ok = False
try:
    import aie.iron as iron  # noqa
    print("    aie.iron OK")
except Exception as e:
    print("    aie.iron import note:", e)
try:
    import llvmaie  # peano wheel python shim (name varies)
    print("    llvmaie OK")
except Exception:
    pass
try:
    import pyxrt  # XRT bindings; ABI must match the venv interpreter
    print("    pyxrt OK")
except Exception as e:
    print("    pyxrt import FAILED (venv ABI != system pyxrt? device probe will fail):", e)
sys.exit(0 if ok else 1)
PY

echo ""
echo "============================================================"
echo " Phase A done. mlir-aie + peano installed in:"
echo "   $REPO_ROOT/mlir-aie/ironenv"
echo " Peano (llvm-aie) wheel files:"
python3 -c "import importlib.util,os; s=importlib.util.find_spec('llvm_aie') or importlib.util.find_spec('llvmaie'); print('  ', os.path.dirname(s.origin) if s else 'pip show llvm-aie for path')" 2>/dev/null || true
pip show llvm-aie 2>/dev/null | sed -n 's/^Location: /  llvm-aie at: /p'
echo ""
echo " NEXT: tell Claude 'Phase A done' so it can read env_setup.sh,"
echo "       configure the npu1 matmul example, and wire it to the NPU."
echo "============================================================"
