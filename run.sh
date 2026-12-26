#!/usr/bin/env bash
set -euo pipefail
export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libtcmalloc_minimal.so.4
test -f "$LD_PRELOAD"
PY="$PWD/.venv/bin/python"
"$PY" -V
src=vllm/v1/worker/cpu/logprob.py
testfile=tests/v1/worker/cpu/test_cpu_logprob.py
site=$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
work=$(mktemp -d)
trap 'cp "$work/original.py" "$site/$src"' EXIT
cp "$site/$src" "$work/original.py"
echo "92dae962250969102f78a1852d2d9a3717df4e1bed3c601255e36f20b6276e61  $work/original.py" | sha256sum -c -
echo "4bb6f2e581f1af46ec3879332d48533854d534ce8c8a0748c8c8c8e06fe100ec  candidate.patch" | sha256sum -c -
mkdir -p "$work/$(dirname "$src")" "$work/$(dirname "$testfile")"
cp "$work/original.py" "$work/$src"
curl -fsSL --retry 3 "https://raw.githubusercontent.com/vllm-project/vllm/6b9904885c0cde4547f3b005db0d92d92fb9ef41/$testfile" -o "$work/$testfile"
echo "6cca9d11352f8c2d269c98d8ded5b810b0993cb35805589c5532fc96a18951e3  $work/$testfile" | sha256sum -c -
patch -d "$work" -p1 --fuzz=0 < candidate.patch
echo "7c1a68064539b8dd4af3c56ef6c42c50437c26c2428e077089663a8c558c33cd  $work/$src" | sha256sum -c -
echo "e4eadaa0a37f5c6cc90b21b5c7e1ee3ab76598d0becc14c9b8a0e1b6a9bf7210  $work/$testfile" | sha256sum -c -
head=961f10177630e74171377d51614b8f5de2eed522
echo "Verifying the worker and test at $head"
for file in "$src" "$testfile"; do
  curl -fsSL --retry 3 "https://raw.githubusercontent.com/ilovemiku520/vllm/$head/$file" -o "$work/$(basename "$file")"
  cmp "$work/$file" "$work/$(basename "$file")"
done
test_worker() {
  "$PY" -m pytest --noconftest -q --tb=short "$work/test_cpu_logprob.py"
}
echo "Testing the new regression against the original worker"
status=0
test_worker > "$work/before.log" 2>&1 || status=$?
cat "$work/before.log"
test "$status" = 1
grep -Fq 'Failed: Projected a fully unscored prompt chunk' "$work/before.log"
grep -Eq '^1 failed, [0-9]+ passed in ' "$work/before.log"
cp "$work/logprob.py" "$site/$src"
echo "Testing the same file against the patched worker"
test_worker | tee "$work/after.log"
grep -Eq '^[0-9]+ passed in ' "$work/after.log"
# Queue all prompts before stepping the engine so mixed batches are repeatable.
export VLLM_ENABLE_V1_MULTIPROCESSING=0
"$PY" bench.py prepare "$work"
for leg in A1 B1 B2 A2; do
  case "$leg" in
    A*) cp "$work/original.py" "$site/$src" ;;
    B*) cp "$work/logprob.py" "$site/$src" ;;
  esac
  "$PY" bench.py "$leg" "$work"
done
"$PY" bench.py compare "$work"
