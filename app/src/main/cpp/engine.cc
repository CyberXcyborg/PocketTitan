#include "engine.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <fcntl.h>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {
constexpr int ROT = 768;   // per position: cos, sin for 128 local pairs, then for 256 global pairs
constexpr size_t HUGE_PAGE = 2 << 20;
constexpr int STEP = 320 << 10;   // bytes of weights a worker takes at a time; short steps restart the prefetcher too often
constexpr int GATE_STEP = 32;     // the same in panels of one gate matrix

float gelu(float x) { return 0.5f * x * (1 + tanhf(0.797884560802865f * (x + 0.044715f * x * x * x))); }

INLINE float32x4_t low(int16x8_t v) { return vcvtq_f32_s32(vmovl_s16(vget_low_s16(v))); }
INLINE float32x4_t high(int16x8_t v) { return vcvtq_f32_s32(vmovl_high_s16(v)); }
INLINE int8x8_t round8(float32x4_t a, float32x4_t b) { return narrow8(vcvtnq_s32_f32(a), vcvtnq_s32_f32(b)); }

float invRms(const float* x, int n) {
  float32x4_t a = vdupq_n_f32(0), b = a;
  for (int i = 0; i < n; i += 8) {
    const float32x4_t u = vld1q_f32(x + i), v = vld1q_f32(x + i + 4);
    a = vfmaq_f32(a, u, u);
    b = vfmaq_f32(b, v, v);
  }
  return 1 / sqrtf(vaddvq_f32(vaddq_f32(a, b)) / n + 1e-6f);
}
// s * invRms(y * s)
float invRms(const int8_t* y, float s, int n) {
  int32x4_t a = vdupq_n_s32(0);
  for (int i = 0; i < n; i += 16) a = vdotq_s32(a, vld1q_s8(y + i), vld1q_s8(y + i));
  return s / sqrtf((float)vaddvq_s32(a) * s * s / n + 1e-6f);
}
// x = (x + rms_norm(y * s) * g) * skip
void addNormed(float* x, const int8_t* y, float s, const float* g, int n, float skip = 1) {
  const float32x4_t r = vdupq_n_f32(invRms(y, s, n)), k = vdupq_n_f32(skip);
  for (int i = 0; i < n; i += 8) {
    const int16x8_t v = vmovl_s8(vld1_s8(y + i));
    vst1q_f32(x + i, vmulq_f32(vfmaq_f32(vld1q_f32(x + i), vmulq_f32(low(v), r), vld1q_f32(g + i)), k));
    vst1q_f32(x + i + 4, vmulq_f32(vfmaq_f32(vld1q_f32(x + i + 4), vmulq_f32(high(v), r), vld1q_f32(g + i + 4)), k));
  }
}
// out = rms_norm(y * s) * g
void normed(const int8_t* y, float s, const float* g, int n, float* out) {
  memset(out, 0, n * sizeof *out);
  addNormed(out, y, s, g, n);
}
void quantLane(const float* x, float m, int n, Lane l) {
  for (int i = 0; i < n; i += 8, l.p += l.stride) vst1_s8(l.p, round8(vmulq_n_f32(vld1q_f32(x + i), m), vmulq_n_f32(vld1q_f32(x + i + 4), m)));
}
void quantLane(const float* x, const float* g, float m, int n, Lane l) {
  for (int i = 0; i < n; i += 8, l.p += l.stride)
    vst1_s8(l.p, round8(vmulq_f32(vmulq_n_f32(vld1q_f32(x + i), m), vld1q_f32(g + i)), vmulq_f32(vmulq_n_f32(vld1q_f32(x + i + 4), m), vld1q_f32(g + i + 4))));
}
float maxAbs(const float* x, int n) {
  float32x4_t m = vdupq_n_f32(1e-30f);
  for (int i = 0; i < n; i += 4) m = vmaxq_f32(m, vabsq_f32(vld1q_f32(x + i)));
  return vmaxvq_f32(m);
}
// x = step * (128 * hi + lo): 15-bit precision out of two int8 lanes. Returns step.
float split15(const float* x, int n, Lane hi, Lane lo) {
  const float m = maxAbs(x, n), k = 16256 / m;
  for (int i = 0; i < n; i += 8, hi.p += hi.stride, lo.p += lo.stride) {
    const int16x8_t v = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + i), k))), vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + i + 4), k))));
    const int16x8_t h = vrshrq_n_s16(v, 7);
    vst1_s8(hi.p, vmovn_s16(h));
    vst1_s8(lo.p, vmovn_s16(vsubq_s16(v, vshlq_n_s16(h, 7))));
  }
  return m / 16256;
}
void rotate(float* x, int n, const float* rot) {
  const int h = n / 2;
  const float *c = rot, *s = rot + h;
  for (int i = 0; i < h; i += 4) {
    const float32x4_t a = vld1q_f32(x + i), b = vld1q_f32(x + h + i), ci = vld1q_f32(c + i), si = vld1q_f32(s + i);
    vst1q_f32(x + i, vfmsq_f32(vmulq_f32(a, ci), b, si));
    vst1q_f32(x + h + i, vfmaq_f32(vmulq_f32(b, ci), a, si));
  }
}
// Softmax: scores -> weights q, as 128 * hi + lo. Returns 1 / sum(q). The sum is an integer one, so it does not depend on
// the order of the cache slots: a guess stored out of order gives bit for bit the same result as the plain sequence.
float softmax15(const float* s, int n, Lane hi, Lane lo) {
  float32x4_t m = vld1q_f32(s);
  for (int i = 4; i < n; i += 4) m = vmaxq_f32(m, vld1q_f32(s + i));
  m = vdupq_n_f32(vmaxvq_f32(m));
  int32x4_t sum = vdupq_n_s32(0);
  for (int i = 0; i < n; i += 8, hi.p += hi.stride, lo.p += lo.stride) {
    const int32x4_t a = vcvtnq_s32_f32(vmulq_n_f32(expq(vsubq_f32(vld1q_f32(s + i), m)), 16256));
    const int32x4_t b = vcvtnq_s32_f32(vmulq_n_f32(expq(vsubq_f32(vld1q_f32(s + i + 4), m)), 16256));
    sum = vaddq_s32(sum, vaddq_s32(a, b));
    const int16x8_t v = vcombine_s16(vmovn_s32(a), vmovn_s32(b)), h = vrshrq_n_s16(v, 7);
    vst1_s8(hi.p, vmovn_s16(h));
    vst1_s8(lo.p, vmovn_s16(vsubq_s16(v, vshlq_n_s16(h, 7))));
  }
  return 1.f / vaddvq_s32(sum);
}
// 2-bit table row, times m, added to out
void addBits2(const uint8_t* b, int n, float m, float* out) {
  static const auto lut = [] {
    std::vector<float> t(1024);
    for (int v = 0; v < 256; v++)
      for (int k = 0; k < 4; k++) t[v * 4 + k] = (float)((int8_t)(v << (6 - 2 * k)) >> 6);
    return t;
  }();
  for (int i = 0; i < n / 4; i++) vst1q_f32(out + 4 * i, vfmaq_n_f32(vld1q_f32(out + 4 * i), vld1q_f32(&lut[b[i] * 4]), m));
}
// Root mean square of a row of 2-bit numbers (0, 1, -2, -1 for the codes 0..3)
float rms2(const uint8_t* b, int bytes) {
  const uint8x16_t odd = vdupq_n_u8(0x55);
  uint32_t ones = 0, twos = 0;
  for (int i = 0; i < bytes; i += 16) {
    const uint8x16_t x = vld1q_u8(b + i), lo = vandq_u8(x, odd), hi = vandq_u8(vshrq_n_u8(x, 1), odd);
    ones += vaddvq_u8(vcntq_u8(lo)), twos += vaddvq_u8(vcntq_u8(vbicq_u8(hi, lo)));
  }
  return sqrtf((ones + 4.f * twos) / (4 * bytes));
}
}  // namespace

Map::Map(size_t bytes, int fd) : n(bytes) {
  if (fd >= 0) {
    p = (uint8_t*)mmap(nullptr, n, PROT_READ, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) { p = nullptr; throw std::runtime_error("cannot map the model file"); }
    return;
  }
  uint8_t* q = (uint8_t*)mmap(nullptr, n + HUGE_PAGE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (q == MAP_FAILED) throw std::runtime_error("not enough memory");
  p = (uint8_t*)(((uintptr_t)q + HUGE_PAGE - 1) & ~(HUGE_PAGE - 1));   // unmap the unaligned ends
  const size_t head = p - q;
  if (head) munmap(q, head);
  if (HUGE_PAGE - head) munmap(p + ((n + 4095) & ~(size_t)4095), HUGE_PAGE - head);
  madvise(p, n, MADV_HUGEPAGE);
}
Map::~Map() { if (p) munmap(p, n); }

// Reads the recipe written by tools/make_recipe.py: where each matrix and scale sits in the model file.
struct Engine::Reader {
  const uint8_t *p, *end;
  const Map& file;
  std::vector<FC*> all;

  template <class T> T take() {
    if ((size_t)(end - p) < sizeof(T)) throw std::runtime_error("recipe too short");
    T v;
    memcpy(&v, p, sizeof v);
    p += sizeof v;
    return v;
  }
  void inside(uint64_t off, uint64_t n) const { if (off > file.n || n > file.n - off) throw std::runtime_error("recipe points outside the model"); }
  std::vector<float> floats(uint64_t off, int n) const {
    inside(off, 4ull * n);
    std::vector<float> v(n);
    memcpy(v.data(), file.p + off, 4ull * n);
    return v;
  }
  std::vector<float> norm(int n) { return floats(take<uint64_t>(), n); }
  Table table(int rowBytes) {
    Table t{take<uint64_t>(), take<uint64_t>()};
    inside(t.w, (uint64_t)VOCAB * rowBytes);
    inside(t.s, 4ull * VOCAB);
    return t;
  }
  void head(Head& H, int bits, int cols) {
    fc(H.first);
    all.pop_back();
    H.rest = H.first;
    if (H.first.bits != bits || H.first.cols <= cols) throw std::runtime_error("output matrix not supported");
    H.first.cols = cols, H.rest.cols -= cols, H.rest.off += cols * bits / 8;
    if (bits == 2) H.first.spread.resize(H.first.rows);
    all.push_back(&H.first), all.push_back(&H.rest);
  }
  void fc(FC& f) {
    f.off = take<uint64_t>();
    const uint64_t scales = take<uint64_t>();
    f.rows = take<uint32_t>(), f.cols = take<uint32_t>(), f.bits = take<uint32_t>();
    f.sIn = take<float>(), f.sOut = take<float>();
    if (f.rows % 64 || f.cols % 64 || f.rows > VOCAB || f.cols > 65536 || (f.bits != 2 && f.bits != 4 && f.bits != 8)) throw std::runtime_error("matrix shape not supported");
    f.stride = (size_t)f.cols * f.bits / 8;
    inside(f.off, f.bytes());
    f.mul = floats(scales, f.rows);
    for (float& m : f.mul) m = f.sOut ? m * f.sIn / f.sOut / bitScale(f.bits) : m / bitScale(f.bits);
    all.push_back(&f);
  }
  void layer(Layer& L, int dim, bool ple) {
    L.hd = take<uint32_t>(), L.heads = take<uint32_t>(), L.kv = take<uint32_t>(), L.own = take<uint32_t>();
    L.ks = take<float>(), L.vs = take<float>();
    if ((L.hd != 256 && L.hd != 512) || L.kv >= LAYERS) throw std::runtime_error("layer not supported");
    L.pre = norm(dim), fc(L.q), L.qn = norm(L.hd);
    if (L.own) fc(L.k), fc(L.v), L.kn = norm(L.hd), L.vn = norm(L.hd);
    fc(L.o), L.post = norm(dim), L.preff = norm(dim);
    fc(L.g1), fc(L.g2), fc(L.down), L.postff = norm(dim);
    if (ple) fc(L.pg), fc(L.pp), L.pn = norm(dim);
    L.skip = take<float>();
    for (int i = 0; i < 256; i++) {
      L.gate[i] = gelu((int8_t)i * L.g1.sOut) * L.g2.sOut / L.down.sIn;
      if (ple) L.pleGate[i] = gelu((int8_t)i * L.pg.sOut) / L.pp.sIn;
    }
  }
};

Engine::Engine(const std::string& model, const uint8_t* recipe, size_t recipeSize, const Cores& cores, const std::string& shaders)
    : pool_(std::make_unique<Pool>(cores)), layers_(LAYERS), dlayers_(4) {
  pool_->pin();
  struct Fd { int v; ~Fd() { if (v >= 0) close(v); } } fd{open(model.c_str(), O_RDONLY | O_CLOEXEC)};
  struct stat st;
  if (fd.v < 0 || fstat(fd.v, &st)) throw std::runtime_error("cannot open " + model);
  file_ = Map(st.st_size, fd.v);
  madvise(file_.p, file_.n, MADV_RANDOM);

  Reader r{recipe, recipe + recipeSize, file_, {}};
  if (r.take<uint64_t>() != 0x4550494345525450ull || r.take<uint32_t>() != 1) throw std::runtime_error("not a recipe");   // "PTRECIPE"
  if (r.take<uint64_t>() != file_.n) throw std::runtime_error("recipe is for another model file");
  r.p += 32;   // hash of the file header, checked by the app
  spOff_ = r.take<uint64_t>(), spLen_ = r.take<uint64_t>();
  r.inside(spOff_, spLen_);
  emb_ = r.table(DIM / 4), embScale_ = r.take<float>();
  for (auto& t : ple_) t = r.table(PLE / 4);
  r.fc(pproj_), pnorm_ = r.norm(PLE);
  pleMul_ = r.take<float>(), pleMix_ = r.take<float>();
  freq_[0] = r.norm(128), freq_[1] = r.norm(256);
  for (auto& L : layers_) r.layer(L, DIM, true);
  fnorm_ = r.norm(DIM), r.head(head_, 2, FIRST_COLS), cap_ = r.take<float>();
  r.fc(dpre_);
  for (auto& L : dlayers_) r.layer(L, 256, false);
  dnorm_ = r.norm(256), r.head(dhead_, 4, DRAFT_COLS), r.fc(dpost_);
  if (r.p != r.end) throw std::runtime_error("recipe too long");

  std::future<void> aside;
  load(fd.v, r.all, shaders, aside);
  if (gpu_) pool_ = std::make_unique<Pool>(cores.big());   // what is left for the CPU is too short for slow cores
  scratch_ = std::vector<Scratch>(pool_->size());

  cache_.resize(LAYERS);
  uint8_t *at = gpu_ ? gpu_->cache.p : (kv_ = Map(cacheBytes(), -1)).p, *start = at;
  for (auto& L : layers_) if (L.own) {
    Cache& c = cache_[L.kv];
    c.hd = L.hd;
    for (auto* side : {c.k, c.v})
      for (int h = 0; h < KVHEADS; h++, at += (size_t)CTX * L.hd) side[h] = at;
  }
  for (auto* list : {&layers_, &dlayers_})
    for (auto& L : *list) if (cache_[L.kv].hd != L.hd) throw std::runtime_error("layer reads a cache that does not exist");
  aside.get();
  if (gpu_) {
    std::vector<size_t> keys, values;
    for (const Cache& c : cache_) keys.push_back(c.k[0] - start), values.push_back(c.v[0] - start);
    gpu_->prepare({layers_, pproj_, head_.first, pnorm_, fnorm_, embScale_, pleMul_, pleMix_, keys, values});
    static_assert(sizeof(Row) == 3500);
  }
  ring_.resize(std::size(ringPos_) * ROT), std::fill(std::begin(ringPos_), std::end(ringPos_), -1);

  narrow_.resize(packedSize(2 * DIM, MAXT)), wide_.resize(packedSize(layers_[0].g1.rows, MAXT));
  out_.resize((size_t)MAXT * 8192), pj_.resize((size_t)MAXT * LAYERS * PLE);
  x_.resize(MAXT * DIM), hidden_.resize(MAXT * DIM), rot_.resize(MAXT * ROT), drot_.resize(MAXT * ROT), pleIn_.resize(MAXT * PLE), rank_.resize((size_t)MAXT * (VOCAB / 8));
  now_.resize(MAXT);
  for (auto& s : scratch_) s.x.resize(packedSize(CTX, 2 * MAXT)), s.g.resize(GATE_STEP * 8 * MAXT), s.score.resize((size_t)MAXT * CTX);
}
Engine::~Engine() = default;

size_t Engine::cacheBytes() const {
  size_t n = 0;
  for (auto& L : layers_) if (L.own) n += (size_t)2 * KVHEADS * CTX * L.hd;
  return n;
}

// Reads all matrices from storage in parallel and packs them into memory, in the order of use.
void Engine::load(int fd, std::vector<FC*>& all, const std::string& shaders, std::future<void>& aside) {
  size_t total = 0, big = 0;   // big: the big model without the last part of its output matrix, which the GPU does not need
  for (FC* f : all) {
    if (f == &head_.rest) big = total;
    total += (f->bytes() + 63) & ~(size_t)63;
  }
  if (!shaders.empty()) try {
    gpu_ = std::make_unique<Gpu>(big, cacheBytes(), shaders);
    for (Layer& L : layers_) {
      for (FC* f : {&L.q, &L.k, &L.v, &L.o, &L.g1, &L.down}) f->wide = true;
      L.g1.twin = &L.g2;
    }
  } catch (const std::exception& e) { fprintf(stderr, "%s\n", e.what()); }
  aside = std::async(std::launch::async, [this] {
    cpu_set_t any;
    memset(&any, 0xff, sizeof any), sched_setaffinity(0, sizeof any, &any);   // not only on the caller's core
    if (gpu_) gpu_->compile();
    willNeed(emb_.w, COMMON * (DIM / 4)), willNeed(emb_.s, COMMON * 4);
    for (const Table& t : ple_) willNeed(t.w, COMMON * (PLE / 4)), willNeed(t.s, COMMON * 4);
  });
  weights_ = Map(gpu_ ? total - big : total, -1);
  struct Job { FC* f; uint8_t* dst; int r0, r1; };
  std::vector<Job> jobs;
  auto unit = [](const FC& f) { return !f.wide ? 8 : f.twin ? WIDE_ROWS / 2 : WIDE_ROWS; };   // rows that are packed together
  uint8_t* at = gpu_ ? gpu_->weights.p : weights_.p;
  const FC* skip = nullptr;
  for (FC* f : all) {
    if (f == skip) continue;
    skip = f->twin;
    if (gpu_ && f == &head_.rest) at = weights_.p;
    f->w = at;
    const size_t row = f->bytes() / f->rows * (f->twin ? 2 : 1);
    const int step = std::max<int>(1, (1 << 20) / f->stride / unit(*f)) * unit(*f);
    for (int r = 0; r < f->rows; r += step) jobs.push_back({f, at + r * row, r, std::min(r + step, f->rows)});
    at += (f->rows * row + 63) & ~(size_t)63;
  }
  std::atomic<bool> failed{false};
  auto read = [&](const FC& f, int r0, int r1, std::vector<uint8_t>& buf) {
    const size_t n = f.stride * (r1 - r0) - (f.spread.empty() ? f.stride - f.bytes() / f.rows : 0);   // stop at the last column used
    const off64_t off = f.off + f.stride * r0;
    buf.resize(std::max(buf.size(), n));
    for (size_t got = 0; got < n;) {
      const ssize_t k = pread64(fd, buf.data() + got, n - got, off + got);
      if (k <= 0) { failed = true; return; }
      got += k;
    }
    posix_fadvise64(fd, off, n, POSIX_FADV_DONTNEED);   // we keep our own copy
  };
  pool_->run((int)jobs.size(), 1, [&](int a, int b, int) {
    thread_local std::vector<uint8_t> buf, second;
    for (int j = a; j < b && !failed; j++) {
      const Job& J = jobs[j];
      const FC& f = *J.f;
      read(f, J.r0, J.r1, buf);
      if (f.twin) read(*f.twin, J.r0, J.r1, second);
      const int n = unit(f);
      const size_t bytes = f.bytes() / f.rows * (f.twin ? 2 : 1) * n;
      for (int r = J.r0; r < J.r1; r += n) {
        const size_t from = f.stride * (r - J.r0);
        uint8_t* dst = J.dst + bytes * ((r - J.r0) / n);
        if (!f.wide) { packPanel(f.bits, buf.data() + from, f.stride, f.cols, dst); continue; }
        const uint8_t* row[WIDE_ROWS];
        for (int i = 0; i < WIDE_ROWS; i++) row[i] = f.twin ? (i & 2 ? second : buf).data() + from + f.stride * (i / 4 * 2 + i % 2) : buf.data() + from + f.stride * i;
        packWide(row, f.cols, dst);
      }
      if (!f.spread.empty())
        for (int r = J.r0; r < J.r1; r++) J.f->spread[r] = f.mul[r] * 64 * rms2(buf.data() + f.stride * (r - J.r0), f.stride);
    }
  });
  if (failed) throw std::runtime_error("cannot read the model file");
}

template <class F>
void Engine::eachRow(uint64_t id, Row& r, F&& f) const {   // f(place in the file, place in r, bytes)
  f(emb_.w + id * (DIM / 4), r.emb, DIM / 4), f(emb_.s + 4 * id, &r.embScale, 4);
  for (int n = 0; n < LAYERS; n++) f(ple_[n].w + id * (PLE / 4), r.ple[n], PLE / 4), f(ple_[n].s + 4 * id, &r.pleScale[n], 4);
}
void Engine::willNeed(uint64_t off, size_t n) const {
  const uintptr_t p = (uintptr_t)(file_.p + off), page = p & ~(uintptr_t)4095;
  madvise((void*)page, p + n - page, MADV_WILLNEED);
}
void Engine::expect(int id) {
  if (rows_.count(id) || !expected_.insert(id).second) return;
  Row none;
  eachRow(id, none, [&](uint64_t off, void*, size_t n) { willNeed(off, n); });
}

// Copies the table rows of tokens not seen before. They stay in memory, 3.5 KB per token, because a row is spread over
// 86 places in the file. The requests go out first, so that storage can work on all of them at once.
void Engine::fetchRows(const int* ids, int T) {
  if (rows_.size() > 16384) rows_.clear();
  std::vector<std::pair<int, Row*>> fresh;
  for (int t = 0; t < T; t++) {
    auto& r = rows_[ids[t]];
    if (!r) r = std::make_unique<Row>(), fresh.push_back({ids[t], r.get()});
    now_[t] = r.get();
  }
  pool_->run((int)fresh.size(), 1, [&](int a, int b, int) {
    for (int k = a; k < b; k++) {
      const uint64_t id = fresh[k].first;
      Row& r = *fresh[k].second;
      if (!expected_.count((int)id)) eachRow(id, r, [&](uint64_t off, void*, size_t n) { willNeed(off, n); });
      eachRow(id, r, [&](uint64_t off, void* to, size_t n) { memcpy(to, file_.p + off, n); });
    }
  });
  expected_.clear();
}

void Engine::rotations(int pos, float* rot) const {
  for (int g = 0; g < 2; g++, rot += 256)
    for (int i = 0, h = g ? 256 : 128; i < h; i++) rot[i] = cosf(pos * freq_[g][i]), rot[h + i] = sinf(pos * freq_[g][i]);
}

template <class S>
void Engine::product(const FC& f, const int8_t* x, int T, S&& sink) {
  pool_->run(f.rows / 8, std::max(1, STEP / (f.cols * f.bits)), [&](int a, int b, int) { panelRange(f.bits, f.w, f.cols, x, T, a, b, sink); });
}
// One fork for several matrices with the same input; matrix i writes at out[token * stride + list[i].at].
void Engine::toInt8(std::initializer_list<Out> list, const int8_t* x, int T, int8_t* out, int stride) {
  int total = 0;
  for (auto& o : list) total += o.f->rows / 8;
  const FC& f0 = *list.begin()->f;
  pool_->run(total, std::max(1, STEP / (f0.cols * f0.bits)), [&](int a, int b, int) {
    int start = 0;
    for (auto& o : list) {
      const int n = o.f->rows / 8, p0 = std::max(a - start, 0), p1 = std::min(b - start, n);
      const float* mul = o.f->mul.data();
      int8_t* dst = out + o.at;
      if (p0 < p1) panelRange(o.f->bits, o.f->w, o.f->cols, x, T, p0, p1, [=](int p, int t, Rows8 r) { vst1_s8(dst + (size_t)t * stride + p * 8, requant(r, mul + p * 8)); });
      start += n;
    }
  });
}

// K is stored as rows (one per slot), V as columns, both in 8-bit panels.
void Engine::remember(const Layer& L, int slot, const int8_t* k, const int8_t* v, const float* rot) {
  const Cache& c = cache_[L.kv];
  float f[512];
  int8_t q[512];
  for (int h = 0; h < KVHEADS; h++, k += L.hd, v += L.hd) {
    normed(k, L.k.sOut, L.kn.data(), L.hd, f);
    rotate(f, L.hd, rot);
    quantLane(f, 1 / L.ks, L.hd, {q, 8});
    uint8_t* d = c.k[h] + (size_t)(slot / 8) * 8 * L.hd + slot % 8 * 8;
    for (int i = 0; i < L.hd; i += 8, d += 64) memcpy(d, q + i, 8);
    normed(v, L.v.sOut, L.vn.data(), L.hd, f);
    quantLane(f, 1 / L.vs, L.hd, {q, 8});
    d = c.v[h] + slot / 8 * 64 + slot % 8;
    for (int i = 0; i < L.hd; i += 8, d += (size_t)CTX * 8)
      for (int j = 0; j < 8; j++) d[8 * j] = q[i + j];
  }
}
void Engine::moveSlot(int from, int to) {
  if (from == to) return;
  for (const Cache& c : cache_)
    for (int h = 0; h < KVHEADS && c.k[h]; h++) {
      const uint8_t* s = c.k[h] + (size_t)(from / 8) * 8 * c.hd + from % 8 * 8;
      uint8_t* d = c.k[h] + (size_t)(to / 8) * 8 * c.hd + to % 8 * 8;
      for (int i = 0; i < c.hd; i += 8, s += 64, d += 64) memcpy(d, s, 8);
      s = c.v[h] + from / 8 * 64 + from % 8, d = c.v[h] + to / 8 * 64 + to % 8;
      for (int i = 0; i < c.hd; i += 8, s += (size_t)CTX * 8, d += (size_t)CTX * 8)
        for (int j = 0; j < 8; j++) d[8 * j] = s[8 * j];
    }
}

// Query q (int8, one row per token) -> attention output, quantised for the o matrix.
void Engine::attend(const Layer& L, const Batch& b, const int8_t* q, int stride, int8_t* out) {
  const int T = b.T, hd = L.hd, per = L.heads / KVHEADS, cols = L.heads * hd;
  const bool local = hd == 256;
  const int first = local ? std::max(0, *std::min_element(b.pos, b.pos + T) - WINDOW + 1) : 0;
  const int p0 = first / 8, s0 = p0 * 8, panels = (b.base + b.stored + 7) / 8 - p0, n = panels * 8;
  const Cache& c = cache_[L.kv];
  pool_->run(L.heads, 1, [&](int h0, int h1, int w) {
    int8_t* x = scratch_[w].x.data();
    float *score = scratch_[w].score.data(), step[MAXT], f[512];
    for (int h = h0; h < h1; h++) {
      for (int t = 0; t < T; t++) {
        normed(q + (size_t)t * stride + h * hd, L.q.sOut, L.qn.data(), hd, f);
        rotate(f, hd, b.rot + t * ROT + (local ? 0 : 256));
        step[t] = split15(f, hd, lane(x, hd, 2 * T, 2 * t), lane(x, hd, 2 * T, 2 * t + 1)) * L.ks;
      }
      float32x4_t ha, hb;   // the high half of a pair always comes right before its low half
      panelRange<8>(c.k[h / per] + (size_t)p0 * 8 * hd, hd * 8, hd, x, 2 * T, 0, panels, [&](int p, int v, Rows8 r) {
        const float32x4_t a = vcvtq_f32_s32(r.lo), d = vcvtq_f32_s32(r.hi);
        if (!(v & 1)) { ha = vmulq_n_f32(a, 128), hb = vmulq_n_f32(d, 128); return; }
        float* dst = score + (size_t)(v / 2) * n + p * 8;
        vst1q_f32(dst, vmulq_n_f32(vaddq_f32(ha, a), step[v / 2]));
        vst1q_f32(dst + 4, vmulq_n_f32(vaddq_f32(hb, d), step[v / 2]));
      });
      for (int t = 0; t < T; t++) {
        float* s = score + (size_t)t * n;
        const int from = local ? std::max(0, b.pos[t] - WINDOW + 1) - s0 : 0, ctx = b.base - s0;
        std::fill(s, s + from, -1e30f);
        for (int i = 0; i < b.stored; i++) if (!(b.sees[t] >> i & 1)) s[ctx + i] = -1e30f;
        std::fill(s + ctx + b.stored, s + n, -1e30f);
        step[t] = softmax15(s, n, lane(x, n, 2 * T, 2 * t), lane(x, n, 2 * T, 2 * t + 1)) * L.vs / L.o.sIn;
      }
      panelRange<8>(c.v[h / per] + (size_t)p0 * 64, (size_t)CTX * 8, n, x, 2 * T, 0, hd / 8, [&](int p, int v, Rows8 r) {
        const float32x4_t a = vcvtq_f32_s32(r.lo), d = vcvtq_f32_s32(r.hi);
        if (!(v & 1)) { ha = vmulq_n_f32(a, 128), hb = vmulq_n_f32(d, 128); return; }
        const Lane l = lane(out, cols, T, v / 2);
        vst1_s8(l.p + (size_t)(h * hd / 8 + p) * l.stride, round8(vmulq_n_f32(vaddq_f32(ha, a), step[v / 2]), vmulq_n_f32(vaddq_f32(hb, d), step[v / 2])));
      });
    }
  }, true);
}

// out = quant(gelu(g1 x) * (g2 x)), the input of the down matrix
void Engine::gates(const Layer& L, const int8_t* x, int T, int8_t* out) {
  const FC &g1 = L.g1, &g2 = L.g2;
  pool_->run(g1.rows / 8, GATE_STEP, [&](int a, int b, int w) {
    int8_t* g = scratch_[w].g.data();
    panelRange(g1.bits, g1.w, g1.cols, x, T, a, b, [&](int p, int t, Rows8 r) { vst1_s8(g + ((p - a) * T + t) * 8, requant(r, &g1.mul[p * 8])); });
    panelRange(g2.bits, g2.w, g2.cols, x, T, a, b, [&](int p, int t, Rows8 r) {
      const uint8_t* i = (const uint8_t*)g + ((p - a) * T + t) * 8;
      const float e[8] = {L.gate[i[0]], L.gate[i[1]], L.gate[i[2]], L.gate[i[3]], L.gate[i[4]], L.gate[i[5]], L.gate[i[6]], L.gate[i[7]]};
      const int16x8_t v = vmovl_s8(requant(r, &g2.mul[p * 8]));
      const Lane l = lane(out, g1.rows, T, t);
      vst1_s8(l.p + (size_t)p * l.stride, round8(vmulq_f32(low(v), vld1q_f32(e)), vmulq_f32(high(v), vld1q_f32(e + 4))));
    });
  });
}

// One transformer layer on x [T][dim]. layer < 0: a drafter layer, without the per-layer token input.
void Engine::block(const Layer& L, const Batch& b, float* x, int dim, int layer) {
  const int T = b.T;
  int8_t *in = narrow_.data(), *wide = wide_.data(), *out = out_.data();

  each(T, [&](int t) { quantLane(x + t * dim, L.pre.data(), invRms(x + t * dim, dim) / L.q.sIn, dim, lane(in, dim, T, t)); });
  const int nq = L.q.rows, nk = L.own ? L.k.rows : 0, stride = nq + 2 * nk;
  if (L.own) {
    toInt8({{&L.q, 0}, {&L.k, nq}, {&L.v, nq + nk}}, in, T, out, stride);
    each(T, [&](int t) { remember(L, b.base + t, out + t * stride + nq, out + t * stride + nq + nk, b.rot + t * ROT + (L.hd == 256 ? 0 : 256)); });
  } else {
    toInt8({{&L.q, 0}}, in, T, out, stride);
  }
  attend(L, b, out, stride, wide);
  toInt8({{&L.o, 0}}, wide, T, out, dim);
  each(T, [&](int t) {
    float* xt = x + t * dim;
    addNormed(xt, out + t * dim, L.o.sOut, L.post.data(), dim);
    quantLane(xt, L.preff.data(), invRms(xt, dim) / L.g1.sIn, dim, lane(in, dim, T, t));
  });
  gates(L, in, T, wide);
  toInt8({{&L.down, 0}}, wide, T, out, dim);
  if (layer < 0) {
    each(T, [&](int t) { addNormed(x + t * dim, out + t * dim, L.down.sOut, L.postff.data(), dim, L.skip); });
    return;
  }
  each(T, [&](int t) {
    float *xt = x + t * dim, *ple = &pleIn_[t * PLE];
    addNormed(xt, out + t * dim, L.down.sOut, L.postff.data(), dim);
    quantLane(xt, 1 / L.pg.sIn, dim, lane(in, dim, T, t));
    normed(&pj_[((size_t)t * LAYERS + layer) * PLE], pproj_.sOut, pnorm_.data(), PLE, ple);
    addBits2(now_[t]->ple[layer], PLE, now_[t]->pleScale[layer] * pleMul_, ple);
  });
  product(L.pg, in, T, [&](int p, int t, Rows8 r) {
    int8_t g[8];
    float e[8];
    vst1_s8(g, requant(r, &L.pg.mul[p * 8]));
    for (int i = 0; i < 8; i++) e[i] = L.pleGate[(uint8_t)g[i]] * pleMix_;
    const Lane l = lane(wide, PLE, T, t);
    const float* ple = &pleIn_[t * PLE + p * 8];
    vst1_s8(l.p + p * l.stride, round8(vmulq_f32(vld1q_f32(e), vld1q_f32(ple)), vmulq_f32(vld1q_f32(e + 4), vld1q_f32(ple + 4))));
  });
  toInt8({{&L.pp, 0}}, wide, T, out, dim);
  each(T, [&](int t) { addNormed(x + t * dim, out + t * dim, L.pp.sOut, L.pn.data(), dim, L.skip); });
}

// The rotations of a position. The last ones are kept: the guesses of successive passes are at much the same positions.
const float* Engine::turned(int pos) {
  const int i = pos % std::size(ringPos_);
  float* r = &ring_[(size_t)i * ROT];
  if (ringPos_[i] != pos) rotations(pos, r), ringPos_[i] = pos;
  return r;
}

void Engine::forward(const int* ids, const int* pos, const uint64_t* sees, int T, int base, int from) {
  if (T < 1 || T > most() || base + T > CTX) throw std::runtime_error("batch does not fit");
  pool_->pin();
  fetchRows(ids, T);
  if (gpu_) {
    for (int t = 0; t < T; t++) memcpy(gpu_->row(t), now_[t], sizeof(Row)), memcpy(gpu_->rot(t), turned(pos[t]), ROT * 4);
    const bool alone = !gpu_->drawing;   // or its time does not tell how fast the GPU is
    const bool work = from < T;          // words are wanted, so the CPU is next
    // The CPU sleeps while the GPU works and wakes for the last layers. Waiting awake makes a pass up to 10% shorter, but
    // takes 0.4 A more from the battery: after 40 s the phone was so hot that it slowed the GPU down, and a round took
    // 134 ms instead of 105. Asleep to the very end, the cores would do their few ms of work at the lowest clock.
    pool_->patience = Pool::SHORT;
    gpu_->run({T, base, pos, sees, from}, [&] {
      const bool wake = work && (!slow_ || slow_ > 100);
      if (wake) pool_->wake();
      return wake;
    });
    // A Samsung holds the GPU at 40% of its speed when an app comes to the front, until it sees a GPU without pauses and a
    // quiet CPU for some seconds. So as long as that lasts, the CPU does not wake early, and the GPU gets work for nothing
    // while the CPU has its turn. 8 tokens then take 160 ms. Heat alone makes it 137 at most before the clock is just as
    // low, and after 100 slow passes it must be heat, too.
    const bool slow = alone && gpu_->seconds > 0.0175 * std::max(T, 8);
    if (!slow) slow_ = 0;
    else if (work && slow_++ < 100) gpu_->fill();
    return;
  }
  float* x = x_.data();
  for (int t = 0; t < T; t++) {
    std::fill(x + t * DIM, x + (t + 1) * DIM, 0.f);
    addBits2(now_[t]->emb, DIM, now_[t]->embScale * embScale_, x + t * DIM);
    memcpy(&rot_[t * ROT], turned(pos[t]), ROT * 4);
    quantLane(x + t * DIM, 1 / pproj_.sIn, DIM, lane(narrow_.data(), DIM, T, t));
  }
  toInt8({{&pproj_, 0}}, narrow_.data(), T, pj_.data(), LAYERS * PLE);
  const Batch b{T, ids, pos, sees, base, T, rot_.data()};
  for (int n = 0; n < LAYERS; n++) {
    block(layers_[n], b, x, DIM, n);
    if (trace) memcpy(trace + (size_t)n * T * DIM, x, (size_t)T * DIM * 4);
  }
  for (int t = 0; t < T; t++) {
    const float r = invRms(x + t * DIM, DIM);
    for (int i = 0; i < DIM; i++) hidden_[t * DIM + i] = x[t * DIM + i] * r * fnorm_[i];
  }
  if (from < T) rank(from, T);
}

// Asks for the first columns of panel p early: panels read in random order come slowly otherwise.
static void fetchAhead(const FC& f, int p, int cols) {
  for (int i = 0; i < cols * f.bits; i += 64) __builtin_prefetch(f.w + (size_t)p * f.cols * f.bits + i);
}

// First half of the word search, for tokens [from, T): how good each group of 8 words can still get (see Head).
void Engine::rank(int from, int T) {
  const FC& A = head_.first;
  const int groups = A.rows / 8, n = T - from;
  int8_t* in = narrow_.data();
  float slack[MAXT];
  for (int t = 0; t < n; t++) {
    const float *h = hidden(from + t), x1 = 1 / invRms(h, A.cols), x2 = 1 / invRms(h, DIM), m = 127 / maxAbs(h, DIM);
    const float share = x1 * x1 * A.cols / (x2 * x2 * DIM);
    slack[t] = SIGMAS * sqrtf(share * std::max(0.f, 1 - share) * DIM) * x2 * m;
    quantLane(h, m, A.cols, lane(in, A.cols, n, t));
  }
  pool_->run(groups, STEP / (A.cols * A.bits), [&](int g0, int g1, int) {
    panelRange(A.bits, A.w, A.cols, in, n, g0, g1, [&](int p, int t, Rows8 r) {
      const float *m = &A.mul[p * 8], *s = &A.spread[p * 8];
      const float32x4_t u = vmulq_f32(vcvtq_f32_s32(r.lo), vld1q_f32(m)), v = vmulq_f32(vcvtq_f32_s32(r.hi), vld1q_f32(m + 4));
      rank_[(size_t)(from + t) * groups + p] = vmaxvq_f32(vmaxq_f32(vfmaq_n_f32(u, vld1q_f32(s), slack[t]), vfmaq_n_f32(v, vld1q_f32(s + 4), slack[t])));
    });
  });
}

// Second half, for one token: more columns for the groups that can still win, then full scores for those left after that.
int Engine::next(int i, bool all) {
  const FC &A = head_.first, &B = head_.rest;
  const int groups = A.rows / 8, G = Gpu::GROUPS;
  const float *h = hidden(i), *rank = gpu_ ? gpu_->rank(i) : &rank_[(size_t)i * groups], m = 127 / maxAbs(h, DIM);
  auto energy = [&](int a, int b) { float s = 0; for (; a < b; a += 4) s += vaddvq_f32(vmulq_f32(vld1q_f32(h + a), vld1q_f32(h + a))); return s; };
  const float e1 = energy(0, A.cols), e2 = e1 + energy(A.cols, A.cols + MORE_COLS), e3 = e2 + energy(A.cols + MORE_COLS, DIM);
  auto slack = [&](float share) { return SIGMAS * sqrtf(share * std::max(0.f, 1 - share) * e3) * m; };   // times the word's spread
  int8_t *x = narrow_.data(), *y = x + packedSize(A.cols, 1);
  quantLane(h, m, A.cols, lane(x, A.cols, 1, 0));
  quantLane(h + A.cols, m, B.cols, lane(y, B.cols, 1, 0));
  struct alignas(128) Best {
    float score;
    int id;
    void take(Best b) { if (b.score > score || (b.score == score && b.id < id)) *this = b; }
  };
  auto score = [&](int p) {
    int32x4_t lo, hi;
    panelRange(A.bits, A.w, A.cols, x, 1, p, p + 1, [&](int, int, Rows8 r) { lo = r.lo, hi = r.hi; });
    panelRange(B.bits, B.w, B.cols, y, 1, p, p + 1, [&](int, int, Rows8 r) { lo = vaddq_s32(lo, r.lo), hi = vaddq_s32(hi, r.hi); });
    float s[8];
    vst1q_f32(s, vmulq_f32(vcvtq_f32_s32(lo), vld1q_f32(&A.mul[p * 8])));
    vst1q_f32(s + 4, vmulq_f32(vcvtq_f32_s32(hi), vld1q_f32(&A.mul[p * 8 + 4])));
    Best b{s[0], p * 8};
    for (int k = 1; k < 8; k++) b.take({s[k], p * 8 + k});
    return b;
  };
  if (!gpu_) {
    tops_.resize(groups / G);
    for (int k = 0; k < groups / G; k++) tops_[k] = *std::max_element(rank + k * G, rank + (k + 1) * G);
  }
  const float* tops = gpu_ ? gpu_->tops(i) : tops_.data();
  // The best groups of the most promising places set the bar.
  constexpr int FEW = 24;
  int place[VOCAB / 8 / Gpu::GROUPS];
  std::iota(place, place + groups / G, 0);
  std::nth_element(place, place + FEW, place + groups / G, [&](int a, int b) { return tops[a] > tops[b]; });
  Best best{-INFINITY, 0};
  for (int k = 0; k < FEW; k++) {
    const float* r = rank + place[k] * G;
    best.take(score(int(std::max_element(r, r + G) - rank)));
  }
  const float bar = all ? -INFINITY : e1 / e3 * best.score, bar2 = all ? -INFINITY : e2 / e3 * best.score;
  left_.clear();
  for (int k = 0; k < groups / G; k++)
    if (tops[k] >= bar) for (int p = k * G; p < (k + 1) * G; p++) if (rank[p] >= bar) left_.push_back(p);
  // rank[p] is the most that the first columns and their slack can give any word of the group
  const float32x4_t change = vdupq_n_f32(slack(e2 / e3) - slack(e1 / e3));
  auto canWin = [&](int p) {
    float32x4_t top;
    panelRange(B.bits, B.w + (size_t)p * (B.cols - MORE_COLS) * B.bits, MORE_COLS, y, 1, p, p + 1, [&](int, int, Rows8 r) {
      const float *m = &A.mul[p * 8], *s = &A.spread[p * 8];
      top = vmaxq_f32(vfmaq_f32(vmulq_f32(vcvtq_f32_s32(r.lo), vld1q_f32(m)), vld1q_f32(s), change), vfmaq_f32(vmulq_f32(vcvtq_f32_s32(r.hi), vld1q_f32(m + 4)), vld1q_f32(s + 4), change));
    });
    return rank[p] + vmaxvq_f32(top) >= bar2;
  };
  std::vector<Best> parts(pool_->size(), best);
  pool_->run((int)left_.size(), 64, [&](int a, int b, int w) {
    for (; a < b; a++) {
      if (a + 2 < b) fetchAhead(B, left_[a + 2], MORE_COLS);
      if (canWin(left_[a])) parts[w].take(score(left_[a]));
    }
  });
  for (const Best& b : parts) best.take(b);
  return best.id;
}

// The drafter's TOPK most likely words with their probabilities.
void Engine::guess(const float* h, int T, Guess* out) {
  const FC &A = dhead_.first, &B = dhead_.rest;
  const int groups = A.rows / 8, one = packedSize(A.cols + B.cols, 1);
  int8_t *in = narrow_.data(), *each1 = in + packedSize(A.cols, T);   // all tokens together, then each token alone
  float step[MAXT];
  for (int t = 0; t < T; t++) {
    const float* x = h + t * 256;
    const float m = maxAbs(x, 256);
    quantLane(x, 127 / m, A.cols, lane(in, A.cols, T, t));
    quantLane(x, 127 / m, A.cols, lane(each1 + t * one, A.cols, 1, 0));
    quantLane(x + A.cols, 127 / m, B.cols, lane(each1 + t * one + packedSize(A.cols, 1), B.cols, 1, 0));
    step[t] = m / 127 / cap_;
  }
  auto scores = [](int32x4_t s, const float* m) { return vmulq_f32(vcvtq_f32_s32(s), vld1q_f32(m)); };
  pool_->run(groups, STEP / (A.cols * A.bits), [&](int a, int b, int) {
    panelRange(A.bits, A.w, A.cols, in, T, a, b, [&](int p, int t, Rows8 r) {
      rank_[(size_t)t * groups + p] = vmaxvq_f32(vmaxq_f32(scores(r.lo, &A.mul[p * 8]), scores(r.hi, &A.mul[p * 8 + 4])));
    });
  });
  left_.clear();
  for (int t = 0; t < T; t++) {   // a sample of every 16th group finds the cut
    const float* r = &rank_[(size_t)t * groups];
    float some[VOCAB / 128];
    const int n = groups / 16;
    for (int i = 0; i < n; i++) some[i] = r[i * 16 + i % 16];
    std::nth_element(some, some + LIKELY / 16, some + n, std::greater<>());
    const float32x4_t bar = vdupq_n_f32(some[LIKELY / 16]);
    for (int p = 0; p < groups; p += 16) {
      uint32x4_t hit[4];
      for (int k = 0; k < 4; k++) hit[k] = vcgeq_f32(vld1q_f32(r + p + 4 * k), bar);
      if (!vmaxvq_u32(vorrq_u32(vorrq_u32(hit[0], hit[1]), vorrq_u32(hit[2], hit[3])))) continue;
      for (int k = p; k < p + 16; k++) if (r[k] >= bar[0]) left_.push_back(t * groups + k);
    }
  }
  struct alignas(128) Best { Guess g[MAXT][TOPK]; float32x4_t sum[MAXT]; };
  std::vector<Best> best(pool_->size());
  for (auto& b : best)
    for (int t = 0; t < T; t++) b.sum[t] = vdupq_n_f32(0), std::fill(b.g[t], b.g[t] + TOPK, Guess{0, -INFINITY});
  auto insert = [](Guess* g, Guess n) {
    int i = TOPK - 1;
    for (; i > 0 && g[i - 1].p < n.p; i--) g[i] = g[i - 1];
    g[i] = n;
  };
  pool_->run((int)left_.size(), 64, [&](int a, int b, int w) {
    for (; a < b; a++) {
      const int t = left_[a] / groups, p = left_[a] % groups;
      if (a + 4 < b) fetchAhead(A, left_[a + 4] % groups, A.cols), fetchAhead(B, left_[a + 4] % groups, B.cols);
      const int8_t* x = each1 + t * one;
      int32x4_t lo, hi;
      panelRange(A.bits, A.w, A.cols, x, 1, p, p + 1, [&](int, int, Rows8 r) { lo = r.lo, hi = r.hi; });
      panelRange(B.bits, B.w, B.cols, x + packedSize(A.cols, 1), 1, p, p + 1, [&](int, int, Rows8 r) { lo = vaddq_s32(lo, r.lo), hi = vaddq_s32(hi, r.hi); });
      const float32x4_t one = vdupq_n_f32(1), cap = vdupq_n_f32(cap_);
      auto prob = [&](float32x4_t s) {   // exp(cap * tanh(y / cap) - cap): the softmax up to a common factor
        const float32x4_t y = vmulq_n_f32(s, step[t]), z = expq(vmulq_n_f32(vabsq_f32(y), -2));
        const float32x4_t th = vdivq_f32(vsubq_f32(one, z), vaddq_f32(one, z));   // tanh |y|
        return expq(vmulq_f32(cap, vsubq_f32(vbslq_f32(vdupq_n_u32(0x80000000u), y, th), one)));
      };
      const float32x4_t u = prob(scores(lo, &A.mul[p * 8])), v = prob(scores(hi, &A.mul[p * 8 + 4]));
      Best& to = best[w];
      to.sum[t] = vaddq_f32(to.sum[t], vaddq_f32(u, v));
      if (vmaxvq_f32(vmaxq_f32(u, v)) <= to.g[t][TOPK - 1].p) continue;
      float y[8];
      vst1q_f32(y, u), vst1q_f32(y + 4, v);
      for (int i = 0; i < 8; i++) if (y[i] > to.g[t][TOPK - 1].p) insert(to.g[t], {p * 8 + i, y[i]});
    }
  });
  for (int t = 0; t < T; t++) {
    float sum = 0;
    Guess* g = out + t * TOPK;
    std::fill(g, g + TOPK, Guess{0, -INFINITY});
    for (auto& b : best) {
      sum += vaddvq_f32(b.sum[t]);
      for (const Guess& c : b.g[t]) if (c.p > g[TOPK - 1].p) insert(g, c);
    }
    for (int i = 0; i < TOPK; i++) g[i].p /= sum;
  }
}

void Engine::draft(const int* ids, const float* const* hidden, int T, int base, Guess* out, float* state) {
  const int pos = base - 1;   // the drafter always sits on the last token of the context
  int p[MAXT];
  float x[MAXT * 256], e[DIM];
  if (drotPos_ != pos) {
    rotations(pos, drot_.data());
    for (int t = 1; t < MAXT; t++) memcpy(&drot_[t * ROT], drot_.data(), ROT * 4);
    drotPos_ = pos;
  }
  std::fill(p, p + T, pos);
  for (int t = 0; t < T; t++) {
    float scale;
    memcpy(&scale, file_.p + emb_.s + 4ull * ids[t], 4);
    std::fill(e, e + DIM, 0.f);
    addBits2(file_.p + emb_.w + (uint64_t)ids[t] * (DIM / 4), DIM, scale * embScale_, e);
    Lane l = lane(narrow_.data(), 2 * DIM, T, t);
    quantLane(e, 1 / dpre_.sIn, DIM, l);
    quantLane(hidden[t], 1 / dpre_.sIn, DIM, {l.p + (size_t)DIM / 8 * l.stride, l.stride});
  }
  int8_t* o = out_.data();
  toInt8({{&dpre_, 0}}, narrow_.data(), T, o, 256);
  for (int i = 0; i < T * 256; i++) x[i] = o[i] * dpre_.sOut;
  const Batch b{T, ids, p, nullptr, base, 0, drot_.data()};
  for (auto& L : dlayers_) block(L, b, x, 256, -1);
  for (int t = 0; t < T; t++) {
    const float r = invRms(x + t * 256, 256);
    for (int i = 0; i < 256; i++) x[t * 256 + i] *= r * dnorm_[i];
    quantLane(x + t * 256, 1 / dpost_.sIn, 256, lane(narrow_.data(), 256, T, t));
  }
  toInt8({{&dpost_, 0}}, narrow_.data(), T, o, DIM);
  for (int i = 0; i < T * DIM; i++) state[i] = o[i] * dpost_.sOut;
  guess(x, T, out);
}
