#!/bin/bash
# Compares the speed of an old and the new version on the phone. Connect it with the USB cable, allow USB debugging, unlock it
# and leave it alone until the results are there.
#   tools/phone-test.sh                    3 turns for each version, each from a cool phone: some 30 minutes
#   TURNS=8 tools/phone-test.sh            more turns, to see differences of 1 or 2%
#   LIMIT=99 PAUSE=0 tools/phone-test.sh   without cooling: the speed on a hot phone
# New is this folder as it is, old is the commit OLD (default c239fe8). APKS=folder takes old.apk and new.apk from there and
# builds nothing. A turn is the app's own speed test (3 answers of 128 tokens), stopped before Google's engines have theirs.
# The versions are installed over each other, which keeps the model and the settings. Nothing gets uninstalled or cleared,
# because that would delete the model. The new version stays on the phone.
set -eu -o pipefail
export LC_ALL=C   # decimal points
root=$(cd "$(dirname "$0")/.." && pwd)
turns=${TURNS:-3} limit=${LIMIT:-38.4} pause=${PAUSE:-180}
apks=${APKS:-$root/build/phone-test}
app=app.pockettitan
model=/sdcard/Android/data/$app/files/model.litertlm
adb=${ADB:-$(sed -n 's/^sdk.dir=//p' "$root/local.properties")/platform-tools/adb}
results=$(mktemp)
installed= awake=

phone() { "$adb" -d "$@" < /dev/null; }
fail() { printf '\n%s\n' "$*" >&2; exit 1; }

build() {   # folder, name
  (cd "$1" && ./gradlew -q --offline --max-workers=2 assembleDebug) || fail "The $2 version does not build."
  cp "$1/app/build/outputs/apk/debug/app-debug.apk" "$apks/$2.apk"
}

put() {   # old or new
  [ "$installed" = "$1" ] && return
  phone install -r "$apks/$1.apk" > /dev/null || fail "The phone did not take the $1 version. If it says INSTALL_FAILED_UPDATE_INCOMPATIBLE, the app on it
was built on another PC. Do not uninstall it before you have a copy of the model file: that would delete it."
  installed=$1
}

skin() {   # degrees
  phone shell dumpsys thermalservice | awk -F '[=,]' '/^Current temp/ {now = 1} /^Current cool/ {now = 0} now && /mType=3,/ && $2 > m {m = $2} END {if (m) print m}'
}

cool() {   # with the app closed
  local from=$SECONDS now
  while :; do
    now=$(skin)
    [ -n "$now" ] || fail "The phone does not tell its temperature."
    [ $((SECONDS - from)) -ge "$pause" ] && awk "BEGIN {exit !($now <= $limit)}" && break
    printf '\r  cooling: %s C after %d s ' "$now" $((SECONDS - from))
    sleep 10
  done
  printf '\r%-40s\r' ""
  start=$now
}

inFront() { [[ $(phone shell "dumpsys activity activities | grep ResumedActivity") == *"$app"* ]]; }

turn() {   # old or new, number; 0 does not count
  local since log line runs= clock tps first n perPass result=
  phone shell am force-stop $app
  put "$1"
  cool
  since=$(phone shell "date '+%m-%d %H:%M:%S.000'")
  phone shell "input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard; am start -n $app/.MainActivity --ez tune true" > /dev/null
  sleep 3
  inFront || fail "The app is not on the screen. Unlock the phone and start this script again."
  exec 3< <(exec "$adb" -d logcat -v raw -T "$since" -s PocketTitan:V < /dev/null)
  log=$!
  while read -r -t 300 line <&3; do
    line=${line//,/.}   # the app writes numbers in the phone's language
    case $line in
      "RUN TITAN "*)
        inFront || fail "The app left the screen, so this turn does not count."
        clock=$(phone shell cat /sys/kernel/gpu/gpu_max_clock 2> /dev/null) || clock="?"
        read -r _ _ tps _ first n perPass _ <<< "$line"
        runs+="$1 $2 ${n#n=} $tps"$'\n'
        printf '    %5s tok/s  %s tokens per pass  %s tokens  %s  GPU limit %s\n' "$tps" "$perPass" "${n#n=}" "$first" "$clock" ;;
      "RESULT TITAN: "*) result=${line#RESULT TITAN: } result=${result%% *}; break ;;
      "test TITAN"* | *Exception* | *Error*) echo "    $line" ;;
    esac
  done
  phone shell am force-stop $app
  exec 3<&-
  kill "$log" 2> /dev/null || true
  [ -n "$result" ] || fail "No result from the $1 version within 5 minutes."
  [ "$result" != 0.0 ] || fail "The speed test of the $1 version failed on the phone."
  echo "  $1: $result tok/s, started at $start C$([ "$2" = 0 ] && echo ", does not count")"
  [ "$2" = 0 ] || printf %s "$runs" >> "$results"
}

summary() {
  awk '
    { tokens[$1] += $3; time[$1] += $3 / $4; T[$1, $2] += $3; S[$1, $2] += $3 / $4; last[$1] = $2
      k = ++answers[$1, $2]; if (k in long && long[k] != $3) changed = 1; long[k] = $3 }
    END {
      if (!time["old"] || !time["new"]) exit
      print "\nTokens per second, all answers of all turns together (slowest and fastest turn):"
      for (i = 1; i <= 2; i++) {
        v = i == 1 ? "old" : "new"
        for (t = 1; t <= last[v]; t++) if (S[v, t]) { x = T[v, t] / S[v, t]; if (!lo[v] || x < lo[v]) lo[v] = x; if (x > hi[v]) hi[v] = x }
        printf "  %s  %.1f  (%.1f to %.1f)\n", v, tokens[v] / time[v], lo[v], hi[v]
      }
      printf "  new against old: %+.1f%%\n", 100 * (tokens["new"] / time["new"] * time["old"] / tokens["old"] - 1)
      if (lo["new"] <= hi["old"] && lo["old"] <= hi["new"]) print "  The turns of both overlap, so this may be chance. More turns tell more."
      if (changed) print "  An answer has another length in one of the turns: the text is not always the same!"
    }' "$results"
  rm -f "$results"
}

finish() {
  set +e
  trap - EXIT
  summary
  [ -n "$awake" ] || return
  phone shell am force-stop $app
  if [ "$awake" = null ]; then phone shell settings delete global stay_on_while_plugged_in; else phone shell settings put global stay_on_while_plugged_in "$awake"; fi > /dev/null
  phone shell run-as $app mv shared_prefs/speed.before shared_prefs/speed.xml 2> /dev/null
  # the app's normal start also removes what Google's engine may have begun to write
  (put new) && phone shell am start -n $app/.MainActivity > /dev/null && echo "The new version is on the phone."
}

trap finish EXIT
phone get-state > /dev/null || fail "No phone on the USB cable, or it does not allow USB debugging."
phone shell ls "$model" > /dev/null || fail "The app or its model file is not on this phone: $model"
if [ -z "${APKS:-}" ]; then
  echo "Building both versions"
  commit=$(git -C "$root" rev-parse --short "${OLD:-c239fe8}^{commit}")
  mkdir -p "$apks/$commit"
  git -C "$root" archive "$commit" | tar -x -C "$apks/$commit"
  cp "$root/local.properties" "$apks/$commit/"
  build "$apks/$commit" old
  build "$root" new
fi

awake=$(phone shell settings get global stay_on_while_plugged_in)
phone shell svc power stayon true   # a locked phone cannot show the app; finish() puts the old setting back
phone shell am force-stop $app
# the speeds the app has stored decide which engine it starts, and a hot turn must not change that
phone shell run-as $app cp shared_prefs/speed.xml shared_prefs/speed.before 2> /dev/null || true
echo "One turn to warm up"
turn new 0
for ((i = 1; i <= turns; i++)); do
  echo "Turn $i of $turns"
  if ((i % 2)); then turn old $i; turn new $i; else turn new $i; turn old $i; fi
done
