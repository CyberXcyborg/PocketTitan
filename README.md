# PocketTitan

**Gemma 4 E4B on a phone at 33 to 47 tokens per second. About three times as fast as Google's own app, with the same model file.**

PocketTitan is an Android chat app. The model runs on the phone, and the app has no internet permission, so nothing you write can leave it.

**[Download the app (APK)](https://github.com/CyberXcyborg/PocketTitan/releases/latest/download/PocketTitan.apk)** · [Website](https://cyberxcyborg.github.io/PocketTitan/) · [Buy me a coffee](https://buymeacoffee.com/cyberxcyborg)

![PocketTitan next to Google AI Edge Gallery, both after the same question](docs/speed/side-by-side.png)

Both screenshots are from a Galaxy S22 Ultra, a phone from 2022. Each app shows its own speed.

## Speed against Google AI Edge Gallery

![Tokens per second for three questions](docs/speed/chart.png)

<!-- results -->
| Question | PocketTitan | Google, fast mode | Google, as installed |
|---|---|---|---|
| Write a Python function that checks a password | **46.5** | 13.2 | 6.0 |
| Compare TCP and UDP in a short table | **39.3** | 13.9 | 8.1 |
| Why does titanium change color when it gets hot? | **34.6** | 11.3 | 7.2 |

"Fast mode" is Google's app at its best: speculative decoding on, TopK 1. It is off when you install the app. "As installed" is what you get without changing anything.

### How it was measured

- Phone: Galaxy S22 Ultra (SM-S908B, Exynos 2200, Xclipse 920 GPU), Android 16.
- Google AI Edge Gallery 1.0.25 from the Play Store, running on the GPU.
- Both apps used the same Gemma 4 E4B file, checked with SHA-256: `0b2a8980ce155fd97673d8e820b4d29d9c7d99b8fa6806f425d969b145bd52e0`.
- Every question was asked twice in each mode, always in a new chat. The table shows the average, and the two runs were never more than 2.5 tokens per second apart.
- Before each question the phone cooled to a skin temperature of 36.5 °C or less.
- The speeds are the ones each app reports for its own answer. The answers are not word for word the same, so their lengths differ.

Every single run is in [results.jsonl](docs/speed/results.jsonl), with token counts, temperatures and the time to the first word.

### What to expect

- Code and tables are faster than plain prose, because the next words are easier to guess.
- A hot phone is slower. Three long essays in a row ran at about 31, 30 and 28 tokens per second.
- These numbers are from one phone. Other phones will differ, and only this one has been tested.

## Why it is fast

Every step of the model has to read about 2.2 GB of weights from memory. That is the limit, not the arithmetic. So PocketTitan gets more words out of every read:

- A small helper model on the CPU guesses the next words, and the GPU checks up to 8 of them in one pass.
- One pass over 8 tokens costs little more than a pass over one, because each weight is read once for all of them.
- CPU and GPU work on one shared copy of the weights, straight from the model file.

The engine is written from scratch in C++20 and Vulkan compute shaders, in [app/src/main/cpp](app/src/main/cpp). The app is plain Kotlin.

## Install

You need Android 12 or newer, a 64-bit ARM phone and about 4 GB of free space. The GPU engine needs Vulkan 1.3.

You also need a computer with `adb` to copy the model to the phone.

1. Download [PocketTitan.apk](https://github.com/CyberXcyborg/PocketTitan/releases/latest/download/PocketTitan.apk) on the phone and open it.
2. Open PocketTitan once. It says that the model file is missing and creates the folder for it.
3. On the computer, download [this version of the model](https://huggingface.co/litert-community/gemma-4-E4B-it-litert-lm/resolve/e75b1386809cda8e0fda1ef93a39f75b70d400b9/gemma-4-E4B-it.litertlm) (3.7 GB). It is the file with the SHA-256 above. The newer file on that page does not work with the fast engine.
4. Copy it to the phone:
   ```
   adb push gemma-4-E4B-it.litertlm /sdcard/Android/data/app.pockettitan/files/model.litertlm
   ```
5. Tap "Try again".

Uninstalling the app deletes the model file too.

### Build it yourself

With the Android SDK and NDK installed:

```
./gradlew assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

A build of your own has another signature than the download, so Android does not install one over the other.

## Test it yourself

- On the phone: tap "Speed test" at the top of an empty chat. It also runs Google's LiteRT-LM engine on the same model.
- On a PC, without a phone or the model: `tools/hosttest/run.sh` checks the shaders and the CPU code against simple reference code.

---

PocketTitan is an independent project and is not connected with Google. Gemma and Google AI Edge Gallery belong to Google. The model is not part of this repository and has its own terms. The app includes Google's [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM) (Apache License 2.0).
