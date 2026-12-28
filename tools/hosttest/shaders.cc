// Runs the real gpu.cc with the real shaders on this PC's GPU, over a small model of random numbers, and checks it in four ways:
//   steps   the pass is run one barrier at a time; each step must do to the state what the scalar code below does to it
//   chain   the scalar code alone from start to end must give nearly the same final states (rounding adds up)
//   same    whole pass = pass in pieces = pass step by step; a token gets the same bits in every batch size and order
//   golden  the results have the same bits as those of the version whose digest is in golden.txt
// Compiled with -fno-access-control, because the state buffer of Gpu is private.
#include <chrono>
#include <cstdarg>
#include <cstring>
#include <fstream>
#include <set>
#include <map>
#include "engine.h"
#include "reference.h"

// ---- Between gpu.cc and Vulkan (ld --wrap): lets through only the work between two barriers, and notes the shaders' names
namespace {
int only = -1, step = 0;
Gpu* watched = nullptr;
std::string bound;
int waits = 0;                  // calls of vkWaitForFences; the last one with a limit of its own:
double asked = 0, slept = 0;    // seconds
VkResult answer = VK_SUCCESS;
bool lost = false;              // it shall fail
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
std::vector<std::set<std::string>> names;
void note() {
  if ((int)names.size() <= step) names.resize(step + 1);
  names[step].insert(bound);
}
}  // namespace
extern "C" {
void __real_vkCmdDispatch(VkCommandBuffer, uint32_t, uint32_t, uint32_t);
void __real_vkCmdDispatchIndirect(VkCommandBuffer, VkBuffer, VkDeviceSize);
void __real_vkCmdBindPipeline(VkCommandBuffer, VkPipelineBindPoint, VkPipeline);
VkResult __real_vkWaitForFences(VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t);
VkResult __wrap_vkWaitForFences(VkDevice d, uint32_t n, const VkFence* f, VkBool32 all, uint64_t limit) {
  waits++;
  if (limit == 5'000'000'000) return __real_vkWaitForFences(d, n, f, all, 20 * limit);   // others may use this GPU, too
  asked = 1e-9 * limit;
  const double start = now();
  answer = lost ? VK_ERROR_DEVICE_LOST : __real_vkWaitForFences(d, n, f, all, limit);
  slept = now() - start;
  return answer;
}
void __real_vkCmdPipelineBarrier(VkCommandBuffer, VkPipelineStageFlags, VkPipelineStageFlags, VkDependencyFlags, uint32_t, const VkMemoryBarrier*, uint32_t, const VkBufferMemoryBarrier*, uint32_t, const VkImageMemoryBarrier*);
void __wrap_vkCmdDispatch(VkCommandBuffer c, uint32_t x, uint32_t y, uint32_t z) { if (note(), only < 0 || only == step) __real_vkCmdDispatch(c, x, y, z); }
void __wrap_vkCmdDispatchIndirect(VkCommandBuffer c, VkBuffer b, VkDeviceSize at) { if (note(), only < 0 || only == step) __real_vkCmdDispatchIndirect(c, b, at); }
void __wrap_vkCmdBindPipeline(VkCommandBuffer c, VkPipelineBindPoint p, VkPipeline pipe) {
  for (auto& [key, v] : watched->pipelines_) if (v == pipe) bound = key.first;
  __real_vkCmdBindPipeline(c, p, pipe);
}
void __wrap_vkCmdPipelineBarrier(VkCommandBuffer c, VkPipelineStageFlags a, VkPipelineStageFlags b, VkDependencyFlags f, uint32_t n, const VkMemoryBarrier* m, uint32_t bn, const VkBufferMemoryBarrier* bm, uint32_t in, const VkImageMemoryBarrier* im) {
  __real_vkCmdPipelineBarrier(c, a, b, f, n, m, bn, bm, in, im);
  step++;
}
}

namespace {
constexpr int COUNT = 9, HEADS = 8, WORDS = VOCAB;   // layers: enough for run(), which needs two pieces and LAST layers
using Bytes = std::vector<uint8_t>;
int failures = 0;
void fail(const char* f, ...) {
  va_list a;
  va_start(a, f);
  if (++failures <= 25) printf("FAIL  "), vprintf(f, a), puts("");
  va_end(a);
}

// ---- A model of random numbers. Every scale is chosen so that the int8 values fill their range and sometimes leave it.
struct Fake {
  ref::Random rnd{1};
  std::vector<Layer> layers{COUNT};
  FC pproj, first;
  std::vector<float> pnorm, fnorm, freq[2];
  std::map<const FC*, std::vector<int8_t>> raw;   // row-major, one byte per weight
  Bytes words;                                    // first: row-major, 2 bit
  std::vector<size_t> keys = std::vector<size_t>(COUNT), values = keys;
  size_t weightBytes = 0, cacheBytes = 0;

  std::vector<float> gains(int n, float lo, float hi) { std::vector<float> v(n); for (float& f : v) f = rnd.real(lo, hi); return v; }
  void fc(FC& f, int rows, int cols, int bits, float sIn, float sOut) {
    f.rows = rows, f.cols = cols, f.bits = bits, f.sIn = sIn, f.sOut = sOut;
    f.wide = bits == 4;
    const float unit = (bits == 8 ? 74.f : 16 * 4.6f) * 45 * sqrtf(cols);   // size of a typical sum
    f.mul = gains(rows, 25 / unit, 70 / unit);
    auto& w = raw[&f];
    w.resize((size_t)rows * cols);
    for (auto& v : w) v = bits == 8 ? rnd.in(-128, 127) : rnd.in(-8, 7);
  }
  Fake() {
    fc(pproj, 256 * COUNT, DIM, 8, 1 / 60.f, 1 / 40.f), pnorm = gains(256, .5, 1.5), fnorm = gains(DIM, .5, 1.5);
    for (int g = 0; g < 2; g++) for (int i = 0, h = g ? 256 : 128; i < h; i++) freq[g].push_back(powf(g ? 1e6f : 1e4f, -(float)i / h));
    for (int n = 0; n < COUNT; n++) {
      Layer& L = layers[n];
      const bool global = n % 4 == 1;
      L.hd = global ? 512 : 256, L.heads = HEADS, L.own = n < 3 || n == 8, L.kv = L.own ? n : global ? 1 : 2;
      L.ks = 1 / 45.f, L.vs = 1 / 50.f, L.skip = rnd.real(.7, 1);
      const int all = HEADS * L.hd, ff = n ? 512 : 10240;   // one layer has the real size
      L.pre = gains(DIM, .5, 1.5), L.qn = gains(L.hd, .1, .4), L.kn = gains(L.hd, .5, 1.5), L.vn = gains(L.hd, .5, 1.5);
      L.post = gains(DIM, -.6, .6), L.preff = gains(DIM, .5, 1.5), L.postff = gains(DIM, -.6, .6), L.pn = gains(DIM, -.3, .3);
      fc(L.q, all, DIM, 4, 1 / 45.f, 1 / 40.f);
      if (L.own) fc(L.k, 2 * L.hd, DIM, 4, 1 / 45.f, 1 / 40.f), fc(L.v, 2 * L.hd, DIM, 4, 1 / 45.f, 1 / 40.f);
      fc(L.o, DIM, all, 4, L.vs * .3f, 1 / 40.f);
      fc(L.g1, ff, DIM, 4, 1 / 45.f, 1 / 40.f), fc(L.g2, ff, DIM, 4, 1 / 45.f, 1 / 40.f), fc(L.down, DIM, ff, 4, 1 / 60.f, 1 / 40.f);
      L.g1.twin = &L.g2;
      fc(L.pg, 256, DIM, 8, 1 / 45.f, 1 / 40.f), fc(L.pp, DIM, 256, 8, 1 / 60.f, 1 / 40.f);
      for (int i = 0; i < 256; i++) {
        auto gelu = [](float x) { return 0.5f * x * (1 + tanhf(0.797884560802865f * (x + 0.044715f * x * x * x))); };
        L.gate[i] = gelu((int8_t)i * L.g1.sOut) * L.g2.sOut / L.down.sIn, L.pleGate[i] = gelu((int8_t)i * L.pg.sOut) / L.pp.sIn;
      }
      if (L.own) keys[n] = cacheBytes, values[n] = keys[n] + 2 * CTX * L.hd, cacheBytes = values[n] + 2 * CTX * L.hd;
    }
    first.rows = WORDS, first.cols = FIRST_COLS, first.bits = 2, first.mul = gains(WORDS, .5e-6, 1.5e-6), first.spread = gains(WORDS, 40e-6, 120e-6);
    words.resize(first.bytes());
    for (auto& w : words) w = (uint8_t)rnd.g();
    for (FC* f : all()) weightBytes += f->bytes() * (f->twin ? 2 : 1);   // all sizes are multiples of 64
  }
  std::vector<FC*> all() {   // in the order of Engine::load()
    std::vector<FC*> v{&pproj};
    for (Layer& L : layers) {
      v.push_back(&L.q);
      if (L.own) v.push_back(&L.k), v.push_back(&L.v);
      for (FC* f : {&L.o, &L.g1, &L.down, &L.pg, &L.pp}) v.push_back(f);
    }
    v.push_back(&first);
    return v;
  }
  void pack(uint8_t* at) {
    for (FC* f : all()) {
      f->w = at;
      uint8_t* to = at;
      at += f->bytes() * (f->twin ? 2 : 1);
      memset(to, 0, at - to);
      #pragma omp parallel for
      for (int p = 0; p < f->rows / 128; p++) for (int r = 128 * p; r < 128 * p + 128; r++) for (int c = 0; c < f->cols; c++) {
        if (f == &first) ref::put(to, ref::panelAt(2, f->cols, r, c), 2, ref::element(words.data(), f->cols / 4, 2, r, c));
        else if (f->bits == 8) ref::put(to, ref::panelAt(8, f->cols, r, c), 8, raw[f][(size_t)r * f->cols + c]);
        else if (!f->twin) ref::put(to, ref::wideAt(f->cols, r, c), 4, raw[f][(size_t)r * f->cols + c]);
        else {   // two rows of each matrix in turn
          ref::put(to, ref::wideAt(f->cols, r / 2 * 4 + r % 2, c), 4, raw[f][(size_t)r * f->cols + c]);
          ref::put(to, ref::wideAt(f->cols, r / 2 * 4 + r % 2 + 2, c), 4, raw[f->twin][(size_t)r * f->cols + c]);
        }
      }
    }
  }
};

// ---- The pass in scalar code, on a copy of the state buffer. One function for each stretch between two barriers of Gpu::record().
struct Scalar {
  Fake& m;
  uint8_t *s, *cache;   // state and cache
  int T, base, first[2], slots[2];
  const int* pos;
  const uint64_t* sees;
  static constexpr float EMB_SCALE = 1.3f, PLE_MUL = .7f, PLE_MIX = .9f;

  int8_t* bytes(uint32_t at) const { return (int8_t*)s + at; }
  float* floats(uint32_t at) const { return (float*)(s + at); }
  template <class F> void tokens(F f) {
    #pragma omp parallel for
    for (int t = 0; t < T; t++) f(t);
  }
  // Row sums of a matrix times packed input, sink(row, token, sum as the shaders have it)
  template <class F> void product(const FC& f, uint32_t in, int r0, int r1, F sink) {
    std::vector<int8_t> x((size_t)T * f.cols);
    for (int t = 0; t < T; t++) for (int c = 0; c < f.cols; c++) x[t * f.cols + c] = bytes(in)[ref::inputAt(f.cols, T, t, c)];
    const int8_t* w = m.raw[&f].data();
    #pragma omp parallel for
    for (int r = r0; r < r1; r++) for (int t = 0; t < T; t++) sink(r, t, ref::dot(w + (size_t)r * f.cols, &x[t * f.cols], f.cols) * (f.bits == 4 ? 16 : 1));
  }
  void rows(const FC& f, uint32_t in, uint32_t out, int stride) {
    product(f, in, 0, f.rows, [&](int r, int t, int sum) { bytes(out)[t * stride + r] = ref::narrow(sum * f.mul[r]); });
  }
  static float unitScale(const int8_t* y, float scale, int n) { return scale / sqrtf((float)ref::dot(y, y, n) * scale * scale / n + 1e-6f); }
  static float power(const float* x) {   // the shaders' order: 32 lanes in 4 subgroups
    float p[4][32] = {};
    for (int c = 0; c < DIM; c++) p[c / 128 % 4][c / 4 % 32] = std::fma(x[c], x[c], p[c / 128 % 4][c / 4 % 32]);
    float q[4] = {};
    for (int g = 0; g < 4; g++) for (int n = 16; n; n /= 2) for (int i = 0; i < n; i++) q[g] = p[g][i] = p[g][2 * i] + p[g][2 * i + 1];
    return (q[0] + q[1]) + (q[2] + q[3]);
  }

  void start() {
    tokens([&](int t) {
      const uint8_t* row = s + Gpu::ROWS + t * Gpu::ROW;
      const float k = *(const float*)(row + DIM / 4 + LAYERS * PLE / 4) * EMB_SCALE;
      for (int c = 0; c < DIM; c++) {
        const float v = ref::element(row, 0, 2, 0, c) * k;
        floats(Gpu::X)[t * DIM + c] = v, bytes(Gpu::EMB)[ref::inputAt(DIM, T, t, c)] = ref::narrow(v * (1 / m.pproj.sIn));
      }
    });
  }
  void add(const std::vector<float>* gain, float scale, float skip, const std::vector<float>* qgain, float qscale) {
    tokens([&](int t) {
      float* x = floats(Gpu::X) + t * DIM;
      if (gain) {
        const int8_t* y = bytes(Gpu::OUT) + t * DIM;
        const float r = unitScale(y, scale, DIM);
        for (int c = 0; c < DIM; c++) x[c] = std::fma(y[c] * r, (*gain)[c], x[c]) * skip;
      }
      if (!qscale) return;
      const float k = qgain ? qscale / sqrtf(power(x) / DIM + 1e-6f) : qscale;
      for (int c = 0; c < DIM; c++) bytes(Gpu::IN)[ref::inputAt(DIM, T, t, c)] = ref::narrow(qgain ? x[c] * k * (*qgain)[c] : x[c] * k);
    });
  }
  int stride(const Layer& L) const { return L.q.rows + (L.own ? 2 * L.k.rows : 0); }
  void qkv(const Layer& L) {
    rows(L.q, Gpu::IN, Gpu::OUT, stride(L));
    if (L.own) rows(L.k, Gpu::IN, Gpu::OUT + L.q.rows, stride(L)), rows(L.v, Gpu::IN, Gpu::OUT + L.q.rows + L.k.rows, stride(L));
  }
  void turn(const Layer& L, int t, const int8_t* y, float scale, const std::vector<float>& gain, bool rotate, float* out) {
    const int half = L.hd / 2;
    const float r = unitScale(y, scale, L.hd), *co = floats(Gpu::ROT) + t * 768 + (L.hd == 512 ? 256 : 0), *si = co + half;
    for (int c = 0; c < L.hd; c++) out[c] = y[c] * r * gain[c];
    if (rotate) for (int c = 0; c < half; c++) {
      const float a = out[c], b = out[half + c];
      out[c] = std::fma(-b, si[c], a * co[c]), out[half + c] = std::fma(a, si[c], b * co[c]);
    }
  }
  static size_t keyAt(int hd, int head, int slot, int c) { return (size_t)head * CTX * hd + slot / 8 * 8 * hd + c / 8 * 64 + slot % 8 * 8 + c % 8; }
  static size_t valueAt(int hd, int head, int slot, int c) { return (size_t)head * CTX * hd + c / 8 * 8 * CTX + slot / 8 * 64 + c % 8 * 8 + slot % 8; }
  void keepAndQuery(const Layer& L) {
    const int hd = L.hd;
    tokens([&](int t) {
      float f[512];
      const int8_t* y = bytes(Gpu::OUT) + t * stride(L);
      if (L.own) for (int h = 0; h < KVHEADS; h++) {
        turn(L, t, y + L.q.rows + h * hd, L.k.sOut, L.kn, true, f);
        for (int c = 0; c < hd; c++) cache[m.keys[L.kv] + keyAt(hd, h, base + t, c)] = ref::narrow(f[c] * (1 / L.ks));
        turn(L, t, y + L.q.rows + L.k.rows + h * hd, L.v.sOut, L.vn, false, f);
        for (int c = 0; c < hd; c++) cache[m.values[L.kv] + valueAt(hd, h, base + t, c)] = ref::narrow(f[c] * (1 / L.vs));
      }
      for (int h = 0; h < HEADS; h++) {
        turn(L, t, y + h * hd, L.q.sOut, L.qn, true, f);
        float top = 1e-30f;
        for (int c = 0; c < hd; c++) top = std::max(top, fabsf(f[c]));
        const float k = 16256.f / top;
        for (int c = 0; c < hd; c++) putPair(Gpu::QUERY + h * 2 * T * hd, hd, t, c, (int)nearbyintf(f[c] * k));
        floats(Gpu::STEPS)[h * 16 + t] = top / 16256.f * L.ks;
      }
    });
  }
  void putPair(uint32_t at, int cols, int t, int c, int q) const {
    bytes(at)[ref::inputAt(cols, 2 * T, 2 * t, c)] = ref::split(q).hi, bytes(at)[ref::inputAt(cols, 2 * T, 2 * t + 1, c)] = ref::split(q).lo;
  }
  void lanes(uint32_t at, int cols, int t, int8_t* hi, int8_t* lo) const {
    for (int c = 0; c < cols; c++) hi[c] = bytes(at)[ref::inputAt(cols, 2 * T, 2 * t, c)], lo[c] = bytes(at)[ref::inputAt(cols, 2 * T, 2 * t + 1, c)];
  }
  bool seen(int t, int slot, bool global) const {
    if (slot < base) return global || pos[t] - slot < WINDOW;
    return slot < base + T && sees[t] >> (slot - base) & 1;
  }
  void scoresAndProject(const Layer& L, int n) {
    const int hd = L.hd, g = hd == 512;
    tokens([&](int t) {
      int8_t hi[512], lo[512], key[512];
      for (int h = 0; h < HEADS; h++) {
        lanes(Gpu::QUERY + h * 2 * T * hd, hd, t, hi, lo);
        for (int i = 0; i < slots[g]; i++) {
          for (int c = 0; c < hd; c++) key[c] = cache[m.keys[L.kv] + keyAt(hd, h / 4, first[g] + i, c)];
          const float f = (float(ref::dot(key, hi, hd)) * 128 + float(ref::dot(key, lo, hd))) * floats(Gpu::STEPS)[h * 16 + t];
          floats(Gpu::SCORE)[(h * T + t) * CTX + i] = seen(t, first[g] + i, g) ? f : -1e30f;
        }
      }
    });
    product(m.pproj, Gpu::EMB, n * 256, n * 256 + 256, [&](int r, int t, int sum) { bytes(Gpu::PJ)[t * 256 + r - n * 256] = ref::narrow(sum * m.pproj.mul[r]); });
  }
  void pleAndSoft(const Layer& L, int n) {
    const int g = L.hd == 512, N = slots[g];
    tokens([&](int t) {
      const int8_t* y = bytes(Gpu::PJ) + t * 256;
      const uint8_t* row = s + Gpu::ROWS + t * Gpu::ROW;
      const float r = unitScale(y, m.pproj.sOut, 256), k = ((const float*)(row + DIM / 4 + LAYERS * PLE / 4))[1 + n] * PLE_MUL;
      for (int c = 0; c < 256; c++) floats(Gpu::PLES)[t * 256 + c] = std::fma((float)ref::element(row + DIM / 4 + n * PLE / 4, 0, 2, 0, c), k, y[c] * r * m.pnorm[c]);
      for (int h = 0; h < HEADS; h++) {
        const float* v = floats(Gpu::SCORE) + (h * T + t) * CTX;
        const float top = *std::max_element(v, v + N);
        int total = 0;
        for (int i = 0; i < N; i++) {
          const int q = (int)nearbyintf(ref::expq(v[i] - top) * 16256.f);
          total += q, putPair(Gpu::WEIGHT + h * 2 * T * N, N, t, i, q);
        }
        floats(Gpu::STEPS)[128 + h * 16 + t] = 1.f / (float)total * (L.vs / L.o.sIn);
      }
    });
  }
  void attended(const Layer& L) {
    const int hd = L.hd, g = hd == 512, N = slots[g];
    tokens([&](int t) {
      std::vector<int8_t> hi(N), lo(N), v(N);
      for (int h = 0; h < HEADS; h++) {
        lanes(Gpu::WEIGHT + h * 2 * T * N, N, t, hi.data(), lo.data());
        for (int c = 0; c < hd; c++) {
          for (int i = 0; i < N; i++) v[i] = cache[m.values[L.kv] + valueAt(hd, h / 4, first[g] + i, c)];
          const float f = (float(ref::dot(v.data(), hi.data(), N)) * 128 + float(ref::dot(v.data(), lo.data(), N))) * floats(Gpu::STEPS)[128 + h * 16 + t];
          bytes(Gpu::WIDE)[ref::inputAt(HEADS * hd, T, t, h * hd + c)] = ref::narrow(f);
        }
      }
    });
  }
  void gates(const Layer& L) {
    std::vector<int8_t> a((size_t)T * L.g1.rows);
    product(L.g1, Gpu::IN, 0, L.g1.rows, [&](int r, int t, int sum) { a[t * L.g1.rows + r] = ref::narrow(sum * L.g1.mul[r]); });
    product(L.g2, Gpu::IN, 0, L.g1.rows, [&](int r, int t, int sum) {
      bytes(Gpu::WIDE)[ref::inputAt(L.g1.rows, T, t, r)] = ref::narrow(ref::narrow(sum * L.g2.mul[r]) * L.gate[(uint8_t)a[t * L.g1.rows + r]]);
    });
  }
  void gated(const Layer& L) {
    product(L.pg, Gpu::IN, 0, 256, [&](int r, int t, int sum) {
      bytes(Gpu::WIDE)[ref::inputAt(256, T, t, r)] = ref::narrow(L.pleGate[(uint8_t)ref::narrow(sum * L.pg.mul[r])] * PLE_MIX * floats(Gpu::PLES)[t * 256 + r]);
    });
  }
  void last() {
    tokens([&](int t) {
      const float *x = floats(Gpu::X) + t * DIM, r = 1.f / sqrtf(power(x) / DIM + 1e-6f);
      float *h = floats(Gpu::HIDDEN) + t * DIM, top = 0;
      double e1 = 0, e = 0;
      for (int c = 0; c < DIM; c++) h[c] = x[c] * r * m.fnorm[c], e += (double)h[c] * h[c], e1 += c < FIRST_COLS ? (double)h[c] * h[c] : 0, top = std::max(top, fabsf(h[c]));
      const float k = 127.f / top;
      const double share = e1 / e;
      floats(Gpu::SLACK)[t] = float(SIGMAS * sqrt(share * (1 - share) * e) * k);
      for (int c = 0; c < FIRST_COLS; c++) bytes(Gpu::HEAD)[ref::inputAt(FIRST_COLS, 16, t, c)] = ref::narrow(h[c] * k);
    });
  }
  int from = 0, given = 0;   // tokens that need words: from .. given - 1, searched in groups of 8
  void search() {
    #pragma omp parallel for
    for (int p = 0; p < WORDS / 8; p++) {
      int8_t w[FIRST_COLS], x[FIRST_COLS];
      for (int g = 0; g < 2; g++) if (from < given && from < 8 * g + 8 && given > 8 * g) for (int t = 8 * g; t < 8 * g + 8; t++) floats(Gpu::RANK)[t * (WORDS / 8) + p] = -1e30f;
      for (int r = 8 * p; r < 8 * p + 8; r++) {
        for (int c = 0; c < FIRST_COLS; c++) w[c] = (int8_t)(m.words[(size_t)r * (FIRST_COLS / 4) + c / 4] << (6 - c % 4 * 2)) >> 6;
        for (int g = 0; g < 2; g++) if (from < given && from < 8 * g + 8 && given > 8 * g) for (int t = 8 * g; t < 8 * g + 8; t++) {
          for (int c = 0; c < FIRST_COLS; c++) x[c] = bytes(Gpu::HEAD)[ref::inputAt(FIRST_COLS, 16, t, c)];
          float& best = floats(Gpu::RANK)[t * (WORDS / 8) + p];
          best = std::max(best, std::fma(m.first.spread[r], floats(Gpu::SLACK)[t], float(ref::dot(w, x, FIRST_COLS) * 64) * m.first.mul[r]));
        }
      }
    }
    for (int g = 0; g < 2; g++) if (from < given && from < 8 * g + 8 && given > 8 * g) for (int t = 8 * g; t < 8 * g + 8; t++) for (int k = 0; k < WORDS / 8 / Gpu::GROUPS; k++) {
      const float* r = floats(Gpu::RANK) + t * (WORDS / 8) + k * Gpu::GROUPS;
      floats(Gpu::TOPS)[t * (WORDS / 8 / Gpu::GROUPS) + k] = *std::max_element(r, r + Gpu::GROUPS);
    }
  }

  // The steps in the order of Gpu::record(). near: regions of the state where the shaders divide, take roots or add floats in
  // an order of their own; Vulkan does not promise the last bit there. Everything else has to be exact.
  struct Step { std::function<void()> run; std::set<uint32_t> near; int pairCols = 0; bool cacheNear = false; };
  std::vector<Step> steps() {
    std::vector<Step> v;
    v.push_back({[&] { start(); }, {}});
    v.push_back({[&] { add(nullptr, 0, 1, &m.layers[0].pre, 1 / m.layers[0].q.sIn); }, {Gpu::IN}});
    for (int n = 0; n < COUNT; n++) {
      const Layer& L = m.layers[n];
      const int g = L.hd == 512;
      v.push_back({[&] { qkv(L); }, {}});
      v.push_back({[&] { keepAndQuery(L); }, {Gpu::QUERY, Gpu::STEPS}, L.hd, true});
      v.push_back({[&, n] { scoresAndProject(L, n); }, {}});
      v.push_back({[&, n] { pleAndSoft(L, n); }, {Gpu::PLES, Gpu::WEIGHT, Gpu::STEPS}, slots[g]});
      v.push_back({[&] { attended(L); }, {}});
      v.push_back({[&] { rows(L.o, Gpu::WIDE, Gpu::OUT, DIM); }, {}});
      v.push_back({[&] { add(&L.post, L.o.sOut, 1, &L.preff, 1 / L.g1.sIn); }, {Gpu::X, Gpu::IN}});
      v.push_back({[&] { gates(L); }, {}});
      v.push_back({[&] { rows(L.down, Gpu::WIDE, Gpu::OUT, DIM); }, {}});
      v.push_back({[&] { add(&L.postff, L.down.sOut, 1, nullptr, 1 / L.pg.sIn); }, {Gpu::X, Gpu::IN}});
      v.push_back({[&] { gated(L); }, {}});
      v.push_back({[&] { rows(L.pp, Gpu::WIDE, Gpu::OUT, DIM); }, {}});
      const Layer* next = n + 1 < COUNT ? &m.layers[n + 1] : nullptr;
      v.push_back({[&, next] { add(&L.pn, L.pp.sOut, L.skip, next ? &next->pre : nullptr, next ? 1 / next->q.sIn : 0); }, {Gpu::X, Gpu::IN}});
    }
    v.push_back({[&] { last(); }, {Gpu::HIDDEN, Gpu::HEAD, Gpu::SLACK}});
    v.push_back({[&] { search(); }, {Gpu::RANK, Gpu::TOPS}});
    return v;
  }
};

struct Region { uint32_t at; const char* name; bool floats; };
const Region REGIONS[] = {{Gpu::PASS, "PASS", 0}, {Gpu::IN, "IN", 0}, {Gpu::WIDE, "WIDE", 0}, {Gpu::EMB, "EMB", 0}, {Gpu::HEAD, "HEAD", 0}, {Gpu::QUERY, "QUERY", 0}, {Gpu::WEIGHT, "WEIGHT", 0},
  {Gpu::OUT, "OUT", 0}, {Gpu::PJ, "PJ", 0}, {Gpu::STEPS, "STEPS", 1}, {Gpu::ROT, "ROT", 1}, {Gpu::ROWS, "ROWS", 0}, {Gpu::X, "X", 1}, {Gpu::PLES, "PLES", 1}, {Gpu::HIDDEN, "HIDDEN", 1},
  {Gpu::SLACK, "SLACK", 1}, {Gpu::SCORE, "SCORE", 1}, {Gpu::RANK, "RANK", 1}, {Gpu::TOPS, "TOPS", 1}, {Gpu::STATE, "", 0}};

struct Deviation { size_t values = 0, off = 0; double most = 0; };   // per shader and region
std::map<std::pair<std::string, std::string>, Deviation> seenNear;
std::map<std::string, size_t> seenExact;

void compareNear(const std::string& who, const char* where, const uint8_t* got, const uint8_t* want, size_t n, bool isFloat, int pairCols, int T) {
  Deviation& d = seenNear[{who, where}];
  size_t off = 0;
  double most = 0;
  if (isFloat) {   // the limit is some last bits of a value of size 1 or of the value itself, whichever is larger
    const float *a = (const float*)got, *b = (const float*)want;
    n /= 4;
    for (size_t i = 0; i < n; i++) if (memcmp(a + i, b + i, 4)) off++, most = std::max(most, std::isfinite(a[i]) ? fabs((double)a[i] - b[i]) / std::max(!strcmp(where, "STEPS") ? 0. : 1., fabs((double)b[i])) : INFINITY);
    if (most > 2e-6) fail("%s %s: %zu of %zu floats differ, by up to %.2g", who.c_str(), where, off, n, most);
  } else {
    // int8 next to a rounding edge may fall on either side; 15-bit numbers in two lanes count as one number
    size_t count = 0;
    auto see = [&](int a, int b) { count++; if (a != b) off++, most = std::max(most, fabs((double)a - b)); };
    if (pairCols) {
      const size_t head = (size_t)2 * T * pairCols;
      for (size_t h = 0; h + head <= n && h < 8 * head; h += head) for (int t = 0; t < T; t++) for (int c = 0; c < pairCols; c++) {
        auto q = [&](const uint8_t* p) { return 128 * (int8_t)p[h + ref::inputAt(pairCols, 2 * T, 2 * t, c)] + (int8_t)p[h + ref::inputAt(pairCols, 2 * T, 2 * t + 1, c)]; };
        see(q(got), q(want));
      }
    } else if (memcmp(got, want, n)) for (size_t i = 0; i < n; i++) see((int8_t)got[i], (int8_t)want[i]);
    else count = n;
    n = count;
    if (most > 1 || off > n / 1000 + 2) fail("%s %s: %zu of %zu values differ, by up to %.0f", who.c_str(), where, off, n, most);
  }
  d.values += n, d.off += off, d.most = std::max(d.most, most);
}
void compare(const std::string& who, const uint8_t* got, const uint8_t* want, const Scalar::Step& how, int T) {
  for (int i = 0; REGIONS[i].name[0]; i++) {
    const Region& r = REGIONS[i];
    const size_t n = REGIONS[i + 1].at - r.at;
    if (how.near.count(r.at)) compareNear(who, r.name, got + r.at, want + r.at, n, r.floats, r.at == Gpu::QUERY || r.at == Gpu::WEIGHT ? how.pairCols : 0, T);
    else if (memcmp(got + r.at, want + r.at, n)) {
      size_t off = 0, at = 0;
      for (size_t k = n; k--;) if (got[r.at + k] != want[r.at + k]) off++, at = k;
      fail("%s %s: %zu bytes differ from the scalar code, first at %zu: %d instead of %d", who.c_str(), r.name, off, at, (int8_t)got[r.at + at], (int8_t)want[r.at + at]);
    }
  }
  seenExact[who]++;
}

struct Result {
  std::vector<float> hidden, rank, tops;
  Bytes cache;
  bool operator==(const Result& o) const { return hidden == o.hidden && rank == o.rank && tops == o.tops && cache == o.cache; }
};
uint64_t digest = 14695981039346656037ull;
void addTo(const void* p, size_t n) { for (size_t i = 0; i < n; i++) digest = (digest ^ ((const uint8_t*)p)[i]) * 1099511628211ull; }

struct Bench {
  Fake m;
  Gpu gpu{m.weightBytes, m.cacheBytes, ""};
  Gpu::Model model{m.layers, m.pproj, m.first, m.pnorm, m.fnorm, Scalar::EMB_SCALE, Scalar::PLE_MUL, Scalar::PLE_MIX, m.keys, m.values};
  Bytes context, rowOf[32];   // cache before a pass, table rows of some words
  double left = 0;            // seconds from soon() to the end of the last pass
  Bench() {
    watched = &gpu;
    gpu.compile(), m.pack(gpu.weights.p), gpu.prepare(model);
    context.resize(m.cacheBytes);
    for (auto& b : context) b = (uint8_t)m.rnd.in(-110, 110);
    for (auto& r : rowOf) {
      r.resize(Gpu::ROW);
      for (auto& b : r) b = (uint8_t)m.rnd.g();
      for (int k = 0; k <= LAYERS; k++) { const float f = m.rnd.real(.3, k ? .8 : 1.2); memcpy(&r[DIM / 4 + LAYERS * PLE / 4 + 4 * k], &f, 4); }
    }
  }
  struct Case { int base, from; std::vector<int> ids, pos; std::vector<uint64_t> sees; };
  // A tree of guesses: parent[i] < i is the token that token i follows, -1 = the context
  static Case tree(int base, int from, std::vector<int> parent, std::vector<int> ids) {
    Case c{base, from, ids, {}, {}};
    for (size_t i = 0; i < parent.size(); i++) {
      const int p = parent[i];
      c.pos.push_back(p < 0 ? base : c.pos[p] + 1), c.sees.push_back((p < 0 ? 0 : c.sees[p]) | 1ull << i);
    }
    return c;
  }
  Result result(const Case& c) {
    const int n = c.ids.size();
    Result r;
    r.hidden.assign(gpu.hidden(0), gpu.hidden(n));
    if (c.from < n) r.rank.assign(gpu.rank(c.from), gpu.rank(n)), r.tops.assign(gpu.tops(c.from), gpu.tops(n));
    r.cache.assign(gpu.cache.p, gpu.cache.p + gpu.cache.n);
    // slots of the filled up batch hold nothing, whatever the shaders leave there
    for (int l = 0; l < COUNT; l++) if (m.layers[l].own) for (int s = c.base + n; s < std::min(CTX, c.base + Gpu::MAXT); s++) for (int h = 0; h < KVHEADS; h++) for (int e = 0; e < m.layers[l].hd; e++)
      r.cache[m.keys[l] + Scalar::keyAt(m.layers[l].hd, h, s, e)] = r.cache[m.values[l] + Scalar::valueAt(m.layers[l].hd, h, s, e)] = 0;
    return r;
  }
  Result run(const Case& c) {
    memcpy(gpu.cache.p, context.data(), context.size());
    const int n = c.ids.size();
    for (int t = 0; t < n; t++) {
      memcpy(gpu.row(t), rowOf[c.ids[t]].data(), Gpu::ROW);
      float* r = gpu.rot(t);
      for (int g = 0; g < 2; g++, r += 256) for (int i = 0, h = g ? 256 : 128; i < h; i++) r[i] = cosf(c.pos[t] * m.freq[g][i]), r[h + i] = sinf(c.pos[t] * m.freq[g][i]);
    }
    waits = 0;
    gpu.run({n, c.base, c.pos.data(), c.sees.data(), c.from}, [&] { left = now(); return false; });
    left = now() - left;
    return result(c);
  }

  void check(const Case& c) {
    const int n = c.ids.size(), T = *std::lower_bound(std::begin(Gpu::SIZES), std::end(Gpu::SIZES), n);
    const std::string label = std::to_string(n) + " tokens as " + std::to_string(T) + ", context " + std::to_string(c.base);
    const Result whole = run(c);
    addTo(whole.hidden.data(), 4 * whole.hidden.size()), addTo(whole.rank.data(), 4 * whole.rank.size()), addTo(whole.tops.data(), 4 * whole.tops.size()), addTo(whole.cache.data(), whole.cache.size());
    Case quiet = c;
    quiet.from = n;   // without the word search, which is half of the work and no different in pieces
    gpu.drawing = true;
    if (const Result r = run(quiet); r.hidden != whole.hidden || r.cache != whole.cache) fail("%s: the pass in pieces differs from the whole one", label.c_str());
    gpu.drawing = false;

    // The rest of the test asks for a state as run() leaves it: inputs, header and arguments
    Case full = c;
    for (int t = n; t < T; t++) full.pos.push_back(c.base), full.sees.push_back(1ull << t);
    Bytes want(Gpu::STATE), wantCache = context;
    Scalar s{m, want.data(), wantCache.data(), T, c.base, {}, {}, full.pos.data(), full.sees.data()};
    const int end = (c.base + T + 7) / 8 * 8;
    s.first[0] = std::max(0, *std::min_element(c.pos.begin(), c.pos.end()) - WINDOW + 1) / 8 * 8, s.first[1] = 0, s.slots[0] = end - s.first[0], s.slots[1] = end;
    s.from = c.from, s.given = n;
    const auto steps = s.steps();

    only = -1, step = 0, names.clear();
    std::vector<VkCommandBuffer> job;
    gpu.record(job, T, model, COUNT);
    const int barriers = step;
    vkFreeCommandBuffers(gpu.dev_, gpu.pool_, 1, job.data());
    if (barriers != (int)steps.size()) {
      printf("NOTE  gpu.cc has %d barriers and shaders.cc knows %zu: no check step by step until shaders.cc is adapted\n", barriers, steps.size());
    } else {
      memcpy(gpu.cache.p, context.data(), context.size());
      const int earlier = failures;
      for (int k = 0; k < barriers && failures == earlier; k++) {   // steps after a wrong one start from wrong data
        memcpy(want.data(), gpu.state_.p, want.size());
        steps[k].run();
        only = k, step = 0, job.clear();
        gpu.record(job, T, model, COUNT);
        only = -1;
        vkResetQueryPool(gpu.dev_, gpu.times_, 0, 2);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1, si.pCommandBuffers = job.data();
        vkQueueSubmit(gpu.queue_, 1, &si, nullptr);
        if (vkQueueWaitIdle(gpu.queue_) != VK_SUCCESS) throw std::runtime_error("GPU lost");
        vkFreeCommandBuffers(gpu.dev_, gpu.pool_, 1, job.data());
        std::string who;
        for (auto& name : names[k]) who += (who.empty() ? "" : "+") + name;
        const std::string place = who + (k > 1 && k < barriers - 2 ? " (layer " + std::to_string((k - 2) / 13) + ")" : "");
        compare(who, gpu.state_.p, want.data(), steps[k], T);
        if (steps[k].cacheNear) compareNear(who, "cache", gpu.cache.p, wantCache.data(), wantCache.size(), false, 0, T), memcpy(wantCache.data(), gpu.cache.p, wantCache.size());
        else if (memcmp(gpu.cache.p, wantCache.data(), wantCache.size())) fail("%s wrote into the cache", who.c_str());
        if (failures > earlier) printf("      ^ %s, %s\n", place.c_str(), label.c_str());
      }
      if (failures == earlier && !(result(c) == whole)) fail("%s: step by step differs from the whole pass (is a barrier missing?)", label.c_str());
    }

    memcpy(want.data(), gpu.state_.p, want.size()), memcpy(wantCache.data(), context.data(), context.size());
    for (size_t k = 0; k + 1 < steps.size(); k++) steps[k].run();
    double off = 0, size = 0;
    for (int i = 0; i < n * DIM; i++) off += pow((double)s.floats(Gpu::HIDDEN)[i] - whole.hidden[i], 2), size += pow((double)whole.hidden[i], 2);
    const double apart = sqrt(off / size);
    if (!(apart < .02)) fail("%s: final states are %.2f%% away from the scalar chain", label.c_str(), 100 * apart);
    printf("      %s: %d steps, final states %.4f%% away from the scalar chain, GPU %.0f ms\n", label.c_str(), barriers, 100 * apart, 1e3 * gpu.seconds);
  }

  // A token's result must not depend on what else is in the batch, on its slot there, or on the size of the job
  void sameInEveryBatch() {
    const std::vector<int> parent{-1, 0, 1, 0, 2, 3, 4, 1, 6, 5, 8, 7, 10, 2, 12, 9}, ids{3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18};
    const Case all = tree(1001, 0, parent, ids);
    const Result big = run(all);
    auto same = [&](const Result& r, int i, int k, const char* what) {   // token i there = token k in the big batch
      for (auto [a, b, w] : {std::tuple(&r.hidden, &big.hidden, DIM), {&r.rank, &big.rank, WORDS / 8}, {&r.tops, &big.tops, WORDS / 8 / Gpu::GROUPS}})
        if (memcmp(&(*a)[(size_t)i * w], &(*b)[(size_t)k * w], 4 * w)) return fail("token %d has another result %s", k, what);
    };
    for (int n : {5, 12}) {
      const Result r = run(tree(1001, 0, {parent.begin(), parent.begin() + n}, {ids.begin(), ids.begin() + n}));
      for (int i = 0; i < n; i++) same(r, i, i, ("in a batch of " + std::to_string(n)).c_str());
    }
    std::vector<int> order{0, 3, 1, 7, 5, 2, 11, 4, 13, 9, 6, 15, 8, 10, 12, 14}, at(16), p2(16), id2(16);
    for (int i = 0; i < 16; i++) at[order[i]] = i;
    for (int i = 0; i < 16; i++) p2[i] = order[i] ? at[parent[order[i]]] : -1, id2[i] = ids[order[i]];
    const Result r = run(tree(1001, 0, p2, id2));
    for (int i = 0; i < 16; i++) same(r, i, order[i], "in another order");
    gpu.fill();
    if (!(run(all) == big)) fail("the pass after fill() differs");
    puts("      same bits for a token in batches of 5, 12, 16, in another order, and after fill()");
  }

  // The sleep of run() before soon(): only when it should, with the true limits, and never with another result. The times
  // are not the phone's: this GPU is slower, and in this small model the last piece is most of the pass.
  void sleepsLonger(int passes) {
    std::vector<int> line(16), ids(16);
    for (int i = 0; i < 16; i++) line[i] = i - 1, ids[i] = i;
    const Case eight = tree(701, 8, {line.begin(), line.begin() + 8}, {ids.begin(), ids.begin() + 8}), sixteen = tree(701, 16, line, ids);   // no word search
    const Result good = run(eight), good16 = run(sixteen);
    auto pass = [&](const Case& c, bool longer, const char* what) {
      const bool same = run(c) == (&c == &eight ? good : good16);
      const int usual = gpu.timed_ < 0 ? gpu.pieces_[0].size() : gpu.whole_[0].size();
      if (!same) fail("%s: another result", what);
      if (waits != usual + longer) fail("%s: %d waits instead of %d", what, waits, usual + longer);
    };
    gpu.seconds = 9, pass(eight, false, "8 tokens after 16");
    gpu.seconds = 0, pass(eight, false, "seconds = 0");
    gpu.seconds = .0629, pass(eight, false, "a cool phone");
    for (double s : {25., 1e9, 1e30}) {
      gpu.seconds = s, pass(eight, true, "seconds far too large");
      if (answer != VK_SUCCESS || slept > 5 || left > .01) fail("seconds far too large: result %d after %.3f s, %.3f s before the end", answer, slept, left);
    }
    gpu.drawing = true, gpu.seconds = 9, pass(eight, false, "the screen moves"), pass(eight, false, "the screen still moves");
    gpu.drawing = false, gpu.seconds = 9, pass(eight, false, "the first pass after that");
    pass(eight, true, "the second pass after that"), pass(sixteen, false, "16 tokens after 8"), pass(sixteen, true, "16 tokens after 16");

    pass(eight, false, "8 tokens after 16 again");
    lost = true;
    try { run(eight), fail("a lost GPU was not noticed"); } catch (const std::runtime_error&) {}
    lost = false;
    vkQueueWaitIdle(gpu.queue_), vkResetFences(gpu.dev_, gpu.done_.size(), gpu.done_.data());

    std::vector<double> before[2], late;   // seconds from soon() to the end: without the sleep, with it; how much too long it slept
    double sum = 0;
    for (int i = 0; i < passes; i++) {     // in turns, so that other work on this PC meets both
      const bool longer = i % 2;
      if (!longer) gpu.seconds = 0;
      pass(eight, longer, "in turns"), before[longer].push_back(left);
      if (!longer) continue;
      if (answer == VK_TIMEOUT && slept < asked) fail("the sleep ended after %.4f s instead of %.4f", slept, asked);
      if (answer == VK_TIMEOUT) late.push_back(slept - asked);
      sum += asked;
    }
    auto at = [](std::vector<double>& v, double part) { std::sort(v.begin(), v.end()); return v.empty() ? NAN : 1e3 * v[size_t(part * (v.size() - 1))]; };
    printf("      soon() before the end, %d passes, median (10%% to 90%%): %.1f ms (%.1f to %.1f) without the longer sleep, %.1f (%.1f to %.1f) with it\n", passes,
      at(before[0], .5), at(before[0], .1), at(before[0], .9), at(before[1], .5), at(before[1], .1), at(before[1], .9));
    printf("      the sleep: %.1f ms asked for on average, %zu of %zu ran to their limit, median %.2f ms too long, at most %.2f\n", 2e3 * sum / passes, late.size(), before[1].size(), at(late, .5), at(late, 1));
  }
};
}  // namespace

int main(int, char** argv) try {
  Bench b;
  VkPhysicalDeviceDriverProperties driver{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
  VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &driver};
  vkGetPhysicalDeviceProperties2(b.gpu.phone_, &props);
  const std::string device = std::string(props.properties.deviceName) + ", " + driver.driverInfo;
  printf("shaders on %s\n", device.c_str());

  const Bench::Case cases[] = {
    b.tree(701, 0, {-1, 0, 1, 2, 3, 4, 5, 6}, {0, 1, 2, 3, 4, 5, 6, 7}),
    b.tree(3, 2, {-1, 0, 1, 1, 3}, {8, 9, 10, 11, 12}),
    b.tree(1366, 0, {-1, 0, 0, 1, 1, 2, 3, 4, 4, 7, 9}, {13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23}),
    b.tree(1200, 9, {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14}, {24, 25, 26, 27, 28, 29, 30, 31, 0, 1, 2, 3, 4, 5, 6, 7})};
  for (const auto& c : cases) if (!failures) b.check(c), fflush(stdout);
  if (!failures) b.sameInEveryBatch();
  if (const char* n = getenv("PASSES"); !failures) b.sleepsLonger(n ? atoi(n) : 10);

  for (auto& [who, n] : seenExact) printf("  %-24s %3zu steps checked\n", who.c_str(), n);
  puts("  where Vulkan allows rounding differences:");
  for (auto& [k, d] : seenNear) printf("  %-24s %-7s %zu of %zu differ, by at most %.2g\n", k.first.c_str(), k.second.c_str(), d.off, d.values, d.most);

  // The digest tells whether the text could change, also after a change of structure that the steps above do not know yet
  char now[20];
  snprintf(now, sizeof now, "%016llx", (unsigned long long)digest);
  std::ifstream golden(argv[1]);
  std::string line, known;
  while (std::getline(golden, line)) if (line.size() > 17 && line.substr(17) == device) known = line.substr(0, 16);
  if (failures) puts("golden: not compared after a failure");
  else if (known.empty()) printf("NOTE  no golden digest for this GPU and driver yet. Line for golden.txt:\n%s %s\n", now, device.c_str());
  else if (known != now) fail("golden: not bit for bit the results of the reference version (%s, was %s), so the text can change", now, known.c_str());
  else printf("golden: bit for bit the results of the reference version (%s)\n", now);
  printf(failures ? "shaders: %d FAILED\n" : "shaders: all passed\n", failures);
  return failures > 0;
} catch (const std::exception& e) { printf("shaders: ERROR %s\n", e.what()); return 2; }
