#!/usr/bin/env bash
# Pictures of every state of the app, light and dark, from an emulator with a pretend engine.
# usage: tools/screens.sh folder [name ...]     without names: all of them
# One picture has the size and the letters of the drafts: 1080 x 2316 at 420 dpi are 411 x 882 dp.
set -euo pipefail
cd "$(dirname "$0")/.."
out=$(mkdir -p "$1" && cd "$1" && pwd); shift
work=${WORK:-/tmp} # for the locks, if others build or use the emulator at the same time
sdk=$(sed -n 's/^sdk.dir=//p' local.properties)
port=5580
avd=$HOME/.android/avd/titan
adb() { "$sdk/platform-tools/adb" -s emulator-$port "$@"; }
shell() { adb shell "$@" >/dev/null; }

# name; what the pretend engine does (see PreviewActivity); light, dark or both; text size; what to set before
titanium="Why does titanium change color when it gets hot?"
password="Write a Python function that checks a password"
dinners="Plan three dinners with eggs and rice"
tcp="Compare TCP and UDP in a short table"
landlord="My landlord wants to raise the rent by 18 percent from March. I have lived here for four years and the contract says nothing about it. Write him a short"
states="first;;both;1
loading;--ei loading 60000;both;1
google;--es fail own;both;1
reading;--es ask '$dinners' --ei hold -1;both;1
live;--es ask '$titanium' --ei hold 460;both;1
live120;--es ask '$titanium' --ei hold 460 --ef rate 120;both;1
stopped;--es ask '$titanium' --ei hold 300 --es then Stop;both;1
answer;--es ask '$titanium' --ef rate 400;both;1
code;--es ask '$password' --ef rate 400;both;1
table;--es ask '$tcp' --ef rate 400;both;1
wide;--es ask 'Compare the planets' --ef rate 400;both;1
learn;--es ask 'How do I learn a language?' --ef rate 400;both;1;wm size 1080x6400
server;--es ask 'Write a small web server' --ef rate 400;both;1;wm size 1080x4600
cities;--es ask 'Упореди градове' --ef rate 400;both;1
next;--es ask '$dinners|Hi' --ef rate 400;both;1
error;--es ask '$dinners' --es fail answer --ei hold 80;both;1
noanswer;--es ask '$dinners' --es fail none;both;1
full;--es ask '$titanium' --es fail full --es draft 'And how much rice';light;1
toolong;--es ask '$dinners' --es fail long;light;1
stopping;--ei loading 20000 --es tap 'Plan three' --es then Stop;both;1
missing;--es fail missing;both;1
notloaded;--es fail load;both;1
testing;--es tap 'Speed test' --ei hold -1;both;1
tested;--es tap 'Speed test' --es fail test --ef rate 43.4;both;1
testbroke;--es tap 'Speed test' --es fail later;both;1
teststopped;--es tap 'Speed test' --ei hold -1 --es then Stop;both;1
queued;--es ask '$dinners' --ei loading 600 --es fail first;both;1
again;--es ask '$dinners' --ei loading 600 --es fail first --es then 'Try again';both;1
reopened;--es ask '$landlord and polite letter that asks for the reason, and tell me what I can do if he does not answer. The flat has two rooms and I pay 640 euros.' --ef rate 400 --es then 'Show all';both;1
keys;--es ask '$titanium' --ei hold 150 --es draft 'Can I do this at home with a gas flame';both;1
short;--es ask Hi --ef rate 400;both;1
long;--es ask '$landlord' --ef rate 400;both;1
verylong;--es ask '$landlord and polite letter that asks for the reason, and tell me what I can do if he does not answer. The flat has two rooms and I pay 640 euros.' --ef rate 400;both;1
eighty;--es ask 'Can you explain that again, but shorter and with no math at all, so that a child gets it?' --ef rate 400;both;1
emoji;--es ask 'What does 👩‍🚀🚀 mean, and 100% ≥ 5 °C?' --ef rate 400;both;1
serbian;--es ask 'Зашто титан мења боју кад се загреје?' --ef rate 400;both;1
german;--es ask 'Was bedeutet Donaudampfschifffahrtsgesellschaft?' --ef rate 400;both;1
bold;--es ask '$titanium' --ef rate 400;light;1;settings put secure font_weight_adjustment 300
bold-table;--es ask '$tcp' --ef rate 400;light;1;settings put secure font_weight_adjustment 300
bold-first;;light;1;settings put secure font_weight_adjustment 300
narrow-first;;light;1;wm density 450
narrow-live;--es ask '$titanium' --ei hold 460 --ef rate 120;light;1;wm density 450
side-first;;light;1;wm user-rotation lock 1
side-live;--es ask '$titanium' --ei hold 460;light;1;wm user-rotation lock 1
side-table;--es ask '$tcp' --ef rate 400;light;1;wm user-rotation lock 1
side-code;--es ask '$password' --ef rate 400;dark;1;wm user-rotation lock 1
side-tested;--es tap 'Speed test' --es fail test --ef rate 43.4;light;1;wm user-rotation lock 1
side-error;--es ask '$dinners' --es fail answer --ei hold 80;light;1;wm user-rotation lock 1
side-missing;--es fail missing;light;1;wm user-rotation lock 1
side-keys;--es ask '$titanium' --ei hold 150 --es draft 'Can I do this at home with a gas flame';light;1;wm user-rotation lock 1
side-longdraft;--es draft 'I would like to cook something warm for four people on Sunday, but two of them do not eat meat and one cannot have milk. We have rice, eggs, tomatoes and some beans at home. What can I make in less than one hour, and what do I have to buy?';light;1;wm user-rotation lock 1
side-longdraft-big;--es draft 'I would like to cook something warm for four people on Sunday, but two of them do not eat meat and one cannot have milk. We have rice, eggs, tomatoes and some beans at home. What can I make in less than one hour, and what do I have to buy?';light;1.5;wm user-rotation lock 1
side-buttons;--es ask '$titanium' --ei hold 460;light;1;cmd overlay enable-exclusive --category com.android.internal.systemui.navbar.threebutton; wm user-rotation lock 1
mid-first;;light;1.3
mid-live;--es ask '$titanium' --ei hold 460 --ef rate 120;light;1.3
big-first;;light;1.5
big-reading;--es ask '$dinners' --ei hold -1;light;1.5
big-live;--es ask '$titanium' --ei hold 460;light;1.5
big-live120;--es ask '$titanium' --ei hold 460 --ef rate 120;dark;1.5
big-code;--es ask '$password' --ef rate 400;light;1.5
big-table;--es ask '$tcp' --ef rate 400;light;1.5
big-wide;--es ask 'Compare the planets' --ef rate 400;light;1.5
big-long;--es ask '$landlord' --ef rate 400;light;1.5
big-tested;--es tap 'Speed test' --es fail test --ef rate 43.4;light;1.5
big-error;--es ask '$dinners' --es fail answer --ei hold 80;light;1.5
big-missing;--es fail missing;light;1.5
big-keys;--es ask '$titanium' --ei hold 150 --es draft 'Can I do this at home with a gas flame';light;1.5
huge-first;;light;2
huge-learn;--es ask 'How do I learn a language?' --ef rate 400;light;2;wm size 1080x9000
huge-live;--es ask '$titanium' --ei hold 460 --ef rate 120;light;2"

flock $work/build.lock ./gradlew -q --offline --max-workers=2 -Ppreview assembleDebug
apk=$(mktemp --suffix=.apk); mv app/build/outputs/apk/debug/app-debug.apk "$apk" # not left where the build for the phone belongs

if [ ! -d $avd.avd ]; then
    mkdir -p $avd.avd
    printf 'avd.ini.encoding=UTF-8\npath=%s\npath.rel=avd/titan.avd\ntarget=android-34\n' $avd.avd >$avd.ini
    cat >$avd.avd/config.ini <<END
AvdId = titan
abi.type = x86_64
hw.cpu.arch = x86_64
hw.cpu.ncore = 3
hw.ramSize = 1800
hw.lcd.width = 1080
hw.lcd.height = 2316
hw.lcd.density = 420
hw.gpu.enabled = yes
hw.gpu.mode = swiftshader_indirect
hw.keyboard = no
hw.mainKeys = no
image.sysdir.1 = system-images/android-34/default/x86_64/
tag.id = default
disk.dataPartition.size = 2147483648
END
fi

exec 9>$work/emulator.lock
flock 9
"$sdk/emulator/emulator" -avd titan -port $port -no-window -no-audio -no-boot-anim -no-snapshot >"$out/emulator.log" 2>&1 9>&- &
emulator=$!
trap 'adb emu kill >/dev/null 2>&1 || kill $emulator 2>/dev/null || true; wait $emulator 2>/dev/null || true; rm -f "$apk"' EXIT
timeout 300 "$sdk/platform-tools/adb" -s emulator-$port wait-for-device
until [ "$(adb shell getprop sys.boot_completed 2>/dev/null | tr -d '\r')" = 1 ]; do kill -0 $emulator; sleep 2; done
adb install -r "$apk" >/dev/null
shell "settings put global sysui_demo_allowed 1; settings put system accelerometer_rotation 0; settings put secure immersive_mode_confirmations confirmed; settings put global hide_error_dialogs 1; cmd overlay enable-exclusive --category com.android.internal.systemui.navbar.gestural"
bar="am broadcast -a com.android.systemui.demo -e command"
tidy() { shell "$bar enter; $bar clock -e hhmm 0941; $bar notifications -e visible false; $bar battery -e level 82 -e plugged false; $bar network -e mobile hide -e wifi hide"; } # the clock says 9:41
tidy

shot() { # until two pictures are the same: then nothing moves any more
    local file=$1 old= new n
    for n in $(seq 25); do
        sleep .7
        adb exec-out screencap -p >"$file"
        new=$(md5sum <"$file")
        [ "$new" = "$old" ] && return
        old=$new
    done
    echo "$file: still moving" >&2 # a cursor that blinks does that
}

turn() { # the home screen and "wm density reset" both put it back
    for _ in $(seq 40); do shell "$1"; adb shell dumpsys window displays | grep -q mCurrentRotation=ROTATION_90 && return; sleep .5; done
    echo "still upright: $1" >&2
}

adb logcat -c
size=; night=
while IFS=';' read -r -u3 name extras modes text first; do
    if [ $# -gt 0 ] && [[ " $* " != *" $name "* ]]; then continue; fi
    [ "$modes" = both ] && modes="light dark"
    for mode in $modes; do
        shell "am force-stop app.pockettitan; wm user-rotation lock 0"
        [ "$text" = "$size" ] || shell "settings put system font_scale $text"; size=$text
        [ "$mode" = "$night" ] || shell "cmd uimode night $([ $mode = dark ] && echo yes || echo no)"; night=$mode
        [ -z "$first" ] || shell "$first"
        shell "am start -W -n app.pockettitan/.PreviewActivity $extras"
        case $first in *rotation*) turn "$first";; esac
        tidy # a new text size or theme draws the bar again
        case $name in stopped | stopping | teststopped | again | queued | reopened) sleep 8;; full | *live* | *keys | *error | answer | *learn | server | side-*) sleep 3;; esac
        case $first in *rotation*) turn "$first";; esac # other buttons of the phone can put it back late
        shot "$out/$name$([ $mode = dark ] && echo -dark || true).png"
        case $first in *threebutton*) shell "cmd overlay enable-exclusive --category com.android.internal.systemui.navbar.gestural"; sleep 3;; esac
        case $first in *weight*) shell "settings put secure font_weight_adjustment 0";; *density*) shell "wm density reset";; *size*) shell "wm size reset";; esac
        echo "$name $mode"
    done
done 3<<<"$states"
adb logcat -d -s AndroidRuntime:E PocketTitan:V >"$out/app.log"
! grep -A8 'FATAL EXCEPTION' "$out/app.log"
