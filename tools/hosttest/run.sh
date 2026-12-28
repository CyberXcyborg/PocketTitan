#!/bin/bash
# Tests the engine on this PC, without a phone and without the model.
#   run.sh              everything except prove
#   run.sh shaders      gpu.cc and the shaders on this PC's GPU against scalar code; PASSES=100 measures the sleep before soon() longer
#   run.sh arm          kernels.h, softmax and word search against scalar code, on an emulated Cortex-A710
#   run.sh sim          accepted tokens per pass of chat.h with a made-up language, next to the version BASE (default c239fe8)
#   run.sh phone        tools/phone-test.sh with a stand-in for the phone
#   run.sh brake        the decision between Samsung's brake and heat (brake.h), on made-up series of passes
#   run.sh prove        breaks copies of shaders, kernels and chat.h on purpose: every break has to be found
# SRC=folder tests the app/src/main/cpp of another worktree, OUT=folder builds elsewhere than in its build/hosttest.
set -eu -o pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
src=$(realpath "${SRC:-$root/app/src/main/cpp}")
out=$(realpath -m "${OUT:-$src/../../../../build/hosttest}")
work=${WORK:-$HOME/PocketTitan-work}
sdk=$(sed -n 's/^sdk.dir=//p' "$root/local.properties")
ndk=$(ls -d "$sdk"/ndk/* | sort -V | tail -1)
llvm=$ndk/toolchains/llvm/prebuilt/linux-x86_64
mkdir -p "$out" "$work"

# The real CMakeLists.txt with the real compiler: gives the shaders with the app's options, and shows that the app's library builds
native() {
  (
    flock 9
    grep -sqF "CMAKE_HOME_DIRECTORY:INTERNAL=$src" "$out/arm/CMakeCache.txt" || rm -rf "$out/arm"   # built from another folder
    [ -f "$out/arm/build.ninja" ] || cmake -G Ninja -S "$src" -B "$out/arm" -DCMAKE_TOOLCHAIN_FILE="$ndk/build/cmake/android.toolchain.cmake" -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-31 > "$out/cmake.log"
    ninja -C "$out/arm" -j2 "$@" > "$out/ninja.log" || { cat "$out/ninja.log"; exit 1; }
  ) 9> "$work/build.lock"
}

# A folder that looks like cpp/, with some files replaced by stand-ins: #include "x.h" looks next to the including file first
dress() {   # folder, stand-ins, files...
  local to=$1 stand=$2; shift 2
  mkdir -p "$to"
  for f in "$@"; do ln -sf "$src/$f" "$to/"; done
  ln -sf "$stand"/*.h "$to/"
}

shaders() {
  native titan
  dress "$out/host" "$here/host" gpu.cc gpu.h engine.h brake.h pool.h
  mkdir -p "$out/include"
  ln -sfn "$llvm/sysroot/usr/include/vulkan" "$out/include/vulkan"
  ln -sfn "$llvm/sysroot/usr/include/vk_video" "$out/include/vk_video"
  local flags=(-std=c++20 -march=native -ffp-contract=off -fno-toplevel-reorder -I"$out/include" -I"$out/arm/gen" -I"$here")
  g++ "${flags[@]}" -O1 -c "$out/host/gpu.cc" -o "$out/host/gpu.o"
  g++ "${flags[@]}" -O3 -Wall -Wextra -Wno-missing-field-initializers -fopenmp -fno-access-control -iquote "$out/host" -c "$here/shaders.cc" -o "$out/host/shaders.o"
  g++ -fopenmp "$out/host/gpu.o" "$out/host/shaders.o" -Wl,--wrap=vkCmdDispatch,--wrap=vkCmdDispatchIndirect,--wrap=vkCmdBindPipeline,--wrap=vkCmdPipelineBarrier,--wrap=vkWaitForFences,--wrap=vkGetFenceStatus \
    "$(ldconfig -p | sed -n 's/.*libvulkan.so.1 .*x86-64.* => //p' | head -1)" -o "$out/shaders"
  flock "$work/gpu.lock" env OMP_WAIT_POLICY=passive "$out/shaders" "$here/golden.txt"   # one at a time: it fills the GPU
}

arm() {
  if [ ! -x "$work/qemu/usr/bin/qemu-aarch64" ]; then   # only unpacked, nothing is installed
    mkdir -p "$work/qemu"
    (cd "$work/qemu" && apt-get download qemu-user && dpkg -x qemu-user_*.deb .)
  fi
  # Gpu's functions stay unresolved: nothing here calls them
  "$llvm/bin/clang++" --target=aarch64-linux-android31 -static -std=c++20 -O2 -Wall -Wextra -Wno-missing-field-initializers -Wno-unused-function -march=armv8.2-a+dotprod+i8mm+fp16 \
    -fno-access-control -ffp-contract=off -I"$here" -I"$src" -Wl,--unresolved-symbols=ignore-all "$here/kernels.cc" -o "$out/kernels"
  "$work/qemu/usr/bin/qemu-aarch64" -cpu cortex-a710 "$out/kernels"
}

sim() {
  local base=${BASE:-c239fe8}
  mkdir -p "$out/base"
  git -C "$root" show "$base:app/src/main/cpp/chat.h" > "$out/base/chat.h"
  ln -sf "$here"/sim/*.h "$out/base/"
  dress "$out/sim" "$here/sim" chat.h
  for v in base sim; do g++ -std=c++20 -O2 -Wall -Wextra -Wno-missing-field-initializers -iquote "$out/$v" "$here/sim/sim.cc" -o "$out/$v/run" & done
  wait %1 && wait %2
  "$out/base/run" > "$out/base/result.txt" || { cat "$out/base/result.txt"; return 1; }
  "$out/sim/run" "$out/base/result.txt"
}

phone() {
  local fake=$out/phone code=0
  rm -rf "$fake" && mkdir -p "$fake"
  local with=(env FAKE="$fake" ADB="$here/adb" APKS="$fake" TURNS=2 PAUSE=0)
  "${with[@]}" "$root/tools/phone-test.sh" > "$fake/log" 2>&1 || code=1
  grep -q "new against old: +99.7%" "$fake/log" || code=1
  ! grep -q "overlap\|another length" "$fake/log" || code=1
  [ "$(cat "$fake/installed")" = new ] && grep -q "settings put global stay_on_while_plugged_in 0" "$fake/calls" || code=1
  LOCKED=1 "${with[@]}" "$root/tools/phone-test.sh" > "$fake/locked" 2>&1 && code=1
  grep -q "Unlock the phone" "$fake/locked" || code=1
  ! grep -E "uninstall|pm clear|\brm\b" "$fake/calls" || code=1   # that would delete the model
  if [ $code = 0 ]; then echo "ok    phone-test.sh: compares two versions, keeps the model, stops at a locked phone"
  else echo "FAIL  phone-test.sh"; cat "$fake/log" "$fake/locked"; fi
  return $code
}

brake() {
  g++ -std=c++20 -O2 -Wall -Wextra -I"$src" "$here/brake.cc" -o "$out/brake"
  "$out/brake"
}

prove() {
  local copy=$out/broken missed=0
  rm -rf "$copy" && mkdir -p "$copy" && cp -r "$src" "$copy/cpp"
  try() {   # what to run, file, sed expression, description
    cp "$src/$2" "$copy/cpp/$2"
    sed -i "$3" "$copy/cpp/$2"
    if cmp -s "$src/$2" "$copy/cpp/$2"; then echo "PROVE  $4: nothing to break any more, adapt run.sh"; missed=1; return; fi
    local code=0
    SRC=$copy/cpp OUT=$copy/out "$here/run.sh" "$1" > "$copy/log" 2>&1 || code=$?
    cp "$src/$2" "$copy/cpp/$2"
    # a build that does not get through finds nothing
    if [ $code = 1 ] && grep -m3 "^FAIL" "$copy/log" | sed 's/^/         /' > "$copy/why" && [ -s "$copy/why" ]; then echo "found  $4"; cat "$copy/why"
    else echo "MISSED $4 (exit $code)"; tail -5 "$copy/log"; missed=1; fi
  }
  try shaders shaders/rows4.comp 's/sum += sums/sum += (p == 1 ? 1 : 0) + sums/' "rows4: one too much in each sum"
  try shaders shaders/common.glsl 's/extra_ = 8 \*/extra_ = 7 */' "SPLIT_ROWS: 7 instead of 8 times the inputs"
  try shaders gpu.cc 's/{8, (p\[6 + g\] + 63) \/ 64, 1}/{(p[6 + g] + 63) \/ 64, 8, 1}/' "gpu.cc: heads and slots of the scores swapped"
  try shaders shaders/scores.comp 's/slot + WINDOW > POS(t)/slot + WINDOW >= POS(t)/' "scores: window one slot too long"
  try shaders shaders/soft.comp 's/16256\./16255./' "soft: 16255 instead of 16256"
  try shaders gpu.cc 's/L.v.sOut, 1 \/ L.vs/L.v.sOut, 1 \/ L.ks/' "gpu.cc: values stored with the scale of the keys"
  try shaders gpu.cc 's/^    rows(L.o, 2/    finish(), rows(L.o, 2/; s/SLACK \/ 4, SIGMAS}/SLACK \/ 4, SIGMAS * 0.999f}/' "gpu.cc: another number of barriers, and a smaller slack"
  try arm kernels.h 's/vshrq_n_u8(x, 2), low2/vshrq_n_u8(x, 3), low2/' "packPanel: 2-bit numbers shifted"
  try arm kernels.h 's/8.3334519073E-3f/8.3324519073E-3f/' "expq: a digit of one factor"
  try arm kernels.h 's/vmmlaq_s32(s\[i\]\[j\], r\[i\], v)/vmmlaq_s32(s[i][j], v, r[i])/' "panelKernel: operands swapped"
  try arm engine.cc 's/bar = all ? -INFINITY : e1 \/ e3 \* best.score/bar = all ? -INFINITY : e1 \/ e3 * best.score * 3/' "next(): the bar of the quick search too high"
  try sim chat.h 's/sees\[n\] = (i ? sees\[up\] : 0)/sees[n] = (i ? sees[up] : 0) | (n > 5 ? 2 : 0)/' "chat.h: a guess sees a stranger"
  try sim chat.h 's/e_.moveSlot(base_ + at, base_ + depth);//' "chat.h: accepted tokens stay in their slots"
  try brake brake.h 's/std::min(last, before) < 0.105/last < 0.105/' "brake.h: a brake that falls inside a pass not seen"
  try brake brake.h 's/before) < 0.105/before) < 0.140/' "brake.h: heat that comes in steps taken for the brake"
  try shaders gpu.cc 's/whole && timed_ == job && extra > 0/extra > 0/' "gpu.cc: sleeps longer after a pass of another job"
  [ $missed = 0 ] && echo "prove: every break was found"
}

case ${1:-all} in
  all)
    code=0
    for part in arm sim phone brake; do "$0" $part > "$out/$part.txt" 2>&1 & done
    "$0" shaders || code=1
    for job in %1 %2 %3 %4; do wait $job || code=1; done
    cat "$out/arm.txt" "$out/sim.txt" "$out/phone.txt" "$out/brake.txt"
    [ $code = 0 ] && echo "ALL PASSED" || echo "FAILED"
    exit $code ;;
  shaders | arm | sim | phone | brake | prove) "$1" ;;
  *) sed -n '2,10p' "$0"; exit 2 ;;
esac
