#include <asm/hwcap.h>
#include <jni.h>
#include <sys/auxv.h>
#include "chat.h"

namespace {
struct Titan {
  Engine engine;
  Chat chat{engine};
  std::atomic<bool> stop{false};
};
Titan& self(jlong h) { return *(Titan*)h; }

// Runs f and turns a C++ error into a Java one.
template <class F>
auto guarded(JNIEnv* env, F&& f) -> decltype(f()) {
  try {
    return f();
  } catch (const std::exception& e) {
    if (!env->ExceptionCheck()) env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), e.what());
    return {};
  }
}
std::string bytes(JNIEnv* env, jbyteArray a) {
  std::string s(env->GetArrayLength(a), 0);
  env->GetByteArrayRegion(a, 0, (jsize)s.size(), (jbyte*)s.data());
  return s;
}
}  // namespace

extern "C" {
JNIEXPORT jlong JNICALL Java_app_pockettitan_TitanEngine_open(JNIEnv* env, jobject, jbyteArray model, jbyteArray recipe, jbyteArray shaders) {
  return guarded(env, [&]() -> jlong {
    if (!(getauxval(AT_HWCAP2) & HWCAP2_I8MM)) throw std::runtime_error("this processor has no i8mm instructions");
    const std::string r = bytes(env, recipe);
    return (jlong) new Titan{Engine(bytes(env, model), (const uint8_t*)r.data(), r.size(), pickCores(2), bytes(env, shaders))};
  });
}
JNIEXPORT void JNICALL Java_app_pockettitan_TitanEngine_reset(JNIEnv*, jobject, jlong h) { self(h).chat.reset(); }
JNIEXPORT jdouble JNICALL Java_app_pockettitan_TitanEngine_warmUp(JNIEnv* env, jobject, jlong h) { return guarded(env, [&] { return self(h).chat.warmUp(); }); }
JNIEXPORT void JNICALL Java_app_pockettitan_TitanEngine_cancel(JNIEnv*, jobject, jlong h) { self(h).stop = true; }
JNIEXPORT void JNICALL Java_app_pockettitan_TitanEngine_drawing(JNIEnv*, jobject, jlong h, jboolean yes) {
  if (Gpu* g = self(h).engine.gpu()) g->drawing = yes;
}
JNIEXPORT void JNICALL Java_app_pockettitan_TitanEngine_free(JNIEnv*, jobject, jlong h) { delete (Titan*)h; }

// Calls self.onBytes(byte[], int) with pieces of the answer and the tokens so far. Returns tokens, seconds to the first one, seconds after it, passes.
JNIEXPORT jdoubleArray JNICALL Java_app_pockettitan_TitanEngine_run(JNIEnv* env, jobject me, jlong h, jbyteArray prompt, jint maxTokens) {
  return guarded(env, [&]() -> jdoubleArray {
    const jmethodID onBytes = env->GetMethodID(env->GetObjectClass(me), "onBytes", "([BI)V");
    if (!onBytes) return nullptr;
    self(h).stop = false;
    const Stats s = self(h).chat.ask(bytes(env, prompt), maxTokens, self(h).stop, [&](const std::string& t, int tokens) {
      const jbyteArray a = env->NewByteArray((jsize)t.size());
      if (a) {
        env->SetByteArrayRegion(a, 0, (jsize)t.size(), (const jbyte*)t.data());
        env->CallVoidMethod(me, onBytes, a, (jint)tokens);
        env->DeleteLocalRef(a);
      }
      if (env->ExceptionCheck()) throw std::runtime_error("callback failed");
    });
    const double r[] = {(double)s.tokens, s.first, s.decode, (double)s.rounds};
    const jdoubleArray out = env->NewDoubleArray(4);
    if (out) env->SetDoubleArrayRegion(out, 0, 4, r);
    return out;
  });
}
}
