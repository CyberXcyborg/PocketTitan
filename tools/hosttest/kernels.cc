// Checks the ARM kernels against scalar code; runs under qemu-user. engine.cc is included as a whole, because its softmax
// and the word search are private to it.
#include "engine.cc"
#include "reference.h"

namespace {
int failures = 0;
void check(const char* what, size_t bad, size_t of) {
  printf("%s %-46s %zu of %zu differ\n", bad ? "FAIL " : "  ok ", what, bad, of);
  failures += bad > 0;
}
ref::Random rnd{7};
std::vector<uint8_t> noise(size_t n) { std::vector<uint8_t> v(n); for (auto& b : v) b = (uint8_t)rnd.g(); return v; }
size_t differ(const uint8_t* a, const uint8_t* b, size_t n) { size_t d = 0; for (size_t i = 0; i < n; i++) d += a[i] != b[i]; return d; }

std::vector<uint8_t> packed(int bits, const std::vector<uint8_t>& m, size_t stride, int rows, int cols) {   // by the engine
  std::vector<uint8_t> p((size_t)rows * cols * bits / 8);
  for (int r = 0; r < rows; r += 8) packPanel(bits, &m[r * stride], stride, cols, &p[(size_t)r * cols * bits / 8]);
  return p;
}

void packing() {
  for (int bits : {2, 4, 8}) {
    size_t bad = 0, all = 0;
    for (int cols : {64, 640, 960, 2560}) {
      const size_t stride = cols * bits / 8 + 16;   // Head reads only a part of each row
      const auto m = noise(24 * stride), p = packed(bits, m, stride, 24, cols);
      std::vector<uint8_t> want(p.size());
      for (int r = 0; r < 24; r++) for (int c = 0; c < cols; c++) ref::put(want.data(), ref::panelAt(bits, cols, r, c), bits, ref::element(m.data(), stride, bits, r, c));
      bad += differ(p.data(), want.data(), p.size()), all += p.size();
    }
    check(("packPanel, " + std::to_string(bits) + " bit").c_str(), bad, all);
  }
  size_t bad = 0, all = 0;
  for (int cols : {64, 2048, 2560}) {
    const auto m = noise((size_t)WIDE_ROWS * cols / 2);
    const uint8_t* row[WIDE_ROWS];
    for (int r = 0; r < WIDE_ROWS; r++) row[r] = &m[(size_t)r * cols / 2];
    std::vector<uint8_t> p(m.size()), want(m.size());
    packWide(row, cols, p.data());
    for (int r = 0; r < WIDE_ROWS; r++) for (int c = 0; c < cols; c++) ref::put(want.data(), ref::wideAt(cols, r, c), 4, ref::element(m.data(), cols / 2, 4, r, c));
    for (auto& b : want) b ^= 8;
    bad += differ(p.data(), want.data(), p.size()), all += p.size();
  }
  check("packWide", bad, all);
}

void products() {
  for (int bits : {2, 4, 8}) {
    size_t bad = 0, all = 0, due = 0, badLane = 0;
    for (int cols : {64, 960, 2560}) for (int T = 1; T <= MAXT; T++) {
      const int rows = 16;
      const size_t stride = cols * bits / 8;
      auto m = noise(rows * stride);
      if (T % 5 == 0) for (auto& b : m) b = bits == 8 ? 0x80 : bits == 4 ? 0x88 : 0xAA;   // the largest sums there are
      const auto p = packed(bits, m, stride, rows, cols);
      std::vector<int8_t> x((size_t)T * cols), in(packedSize(cols, T));
      for (auto& v : x) v = T % 5 ? rnd.in(-128, 127) : -128;
      for (int t = 0; t < T; t++) {
        const Lane l = lane(in.data(), cols, T, t);
        for (int c = 0; c < cols; c++) in[l.p - in.data() + (size_t)(c / 8) * l.stride + c % 8] = x[t * cols + c], badLane += size_t(l.p - in.data()) + c / 8 * l.stride + c % 8 != ref::inputAt(cols, T, t, c);
      }
      std::vector<int8_t> w((size_t)rows * cols);
      for (int r = 0; r < rows; r++) for (int c = 0; c < cols; c++) w[r * cols + c] = ref::element(m.data(), stride, bits, r, c);
      panelRange(bits, p.data(), cols, in.data(), T, 0, rows / 8, [&](int panel, int t, Rows8 r) {
        int got[8];
        vst1q_s32(got, r.lo), vst1q_s32(got + 4, r.hi);
        for (int k = 0; k < 8; k++, all++) bad += got[k] != ref::dot(&w[(panel * 8 + k) * cols], &x[t * cols], cols) * (bits == 8 ? 1 : bits == 4 ? 16 : 64);
      });
      due += (size_t)rows * T;
    }
    check(("panelRange, " + std::to_string(bits) + " bit, 1 to 32 tokens").c_str(), bad + (all != due), due);
    check("lane()", badLane, all);
  }
  size_t bad = 0, all = 0;
  for (int i = 0; i < 200000; i += 8) {
    int v[8];
    float m[8], a[8];
    int8_t got[8];
    for (int k = 0; k < 8; k++) v[k] = i % 3 ? rnd.in(-400000, 400000) : i % 2 ? (int)rnd.g() : rnd.in(-300, 300), m[k] = i % 3 ? rnd.real(0, 1e-3) : .5f, a[k] = v[k] * m[k];
    vst1_s8(got, requant({vld1q_s32(v), vld1q_s32(v + 4)}, m));
    for (int k = 0; k < 8; k++) bad += got[k] != ref::narrow(a[k]), all++;
  }
  check("requant (rounding, both limits)", bad, all);
}

void softmax() {
  size_t bad = 0, wrong = 0, all = 0;
  double worst = 0;
  for (float x = -95; x <= 0; x += 1.f / 4096, all++) {
    const float got = vgetq_lane_f32(expq(vdupq_n_f32(x)), 0);
    const double truth = exp(std::max((double)x, -87.));
    worst = std::max(worst, fabs(got / truth - 1)), bad += got != ref::expq(x), wrong += fabs(got / truth - 1) > 2e-7;
  }
  check("expq = the same steps in scalar code", bad, all);
  printf("       largest relative error of expq: %.2g\n", worst);
  check("expq within 2e-7 of exp", wrong, all);

  bad = all = 0;
  for (int n : {8, 512, 1376, 4096}) for (int T : {1, 2, 3, 8, 11, 16}) for (int spread : {1, 8, 60}) {
    std::vector<int8_t> x(packedSize(n, 2 * T)), want(x.size());
    for (int t = 0; t < T; t++) {
      std::vector<float> s(n);
      for (auto& v : s) v = rnd.in(0, 9) ? rnd.real(-spread, spread) : -1e30f;   // hidden slots
      s[rnd.in(0, n - 1)] = 0;
      const float got = softmax15(s.data(), n, lane(x.data(), n, 2 * T, 2 * t), lane(x.data(), n, 2 * T, 2 * t + 1));
      const float top = *std::max_element(s.begin(), s.end());
      int sum = 0;
      for (int i = 0; i < n; i++) {
        const int q = (int)nearbyintf(ref::expq(s[i] - top) * 16256.f);
        sum += q, want[ref::inputAt(n, 2 * T, 2 * t, i)] = ref::split(q).hi, want[ref::inputAt(n, 2 * T, 2 * t + 1, i)] = ref::split(q).lo;
      }
      bad += got != 1.f / (float)sum;
    }
    bad += differ((uint8_t*)x.data(), (uint8_t*)want.data(), x.size()), all += x.size();
  }
  check("softmax15", bad, all);

  bad = all = 0;
  for (int i = 0; i < 300; i++) {
    float f[512];
    int8_t x[1024];
    const float size = rnd.real(.01, 50);
    for (float& v : f) v = rnd.real(-size, size);
    const float step = split15(f, 512, {x, 16}, {x + 8, 16}), top = maxAbs(f, 512);
    bad += step != top / 16256;
    for (int c = 0; c < 512; c++, all++) {
      const ref::Split q = ref::split((int)nearbyintf(f[c] * (16256 / top)));
      bad += x[ref::inputAt(512, 2, 0, c)] != q.hi || x[ref::inputAt(512, 2, 1, c)] != q.lo;
    }
  }
  check("split15", bad, all);
}

// Engine::rank() and Engine::next() on an engine that has nothing but an output matrix. The quick search has to find the
// word that the scalar code finds by computing every score.
void words() {
  constexpr int ROWS = 16384, N = 48;
  static_assert(DIM == 2560);
  Engine& e = *(Engine*)calloc(1, sizeof(Engine) + 128);   // zeros are empty vectors and pointers; its destructor never runs
  e.pool_ = std::make_unique<Pool>(Cores{{0}, {1}, {}});
  const auto m = noise((size_t)ROWS * DIM / 4);
  FC &A = e.head_.first, &B = e.head_.rest;
  A.rows = B.rows = ROWS, A.bits = B.bits = 2, A.cols = FIRST_COLS, B.cols = DIM - FIRST_COLS;
  A.stride = B.stride = DIM / 4;
  std::vector<uint8_t> tail(m.begin() + FIRST_COLS / 4, m.end());
  tail.resize(m.size());
  const auto a = packed(2, m, DIM / 4, ROWS, A.cols), b = packed(2, tail, DIM / 4, ROWS, B.cols);
  A.w = a.data(), B.w = b.data();
  A.mul.resize(ROWS), A.spread.resize(ROWS);
  for (int r = 0; r < ROWS; r++) A.mul[r] = rnd.real(.8e-6, 1.2e-6), A.spread[r] = A.mul[r] * 64 * rms2(&m[(size_t)r * DIM / 4], DIM / 4);
  B.mul = A.mul;
  e.narrow_.resize(packedSize(2 * DIM, MAXT)), e.hidden_.resize(MAXT * DIM), e.rank_.resize((size_t)MAXT * (ROWS / 8));
  size_t quick = 0, full = 0;
  for (int from = 0; from < N; from += MAXT / 2) {
    for (int t = 0; t < MAXT / 2; t++) {   // some states resemble a word, as real ones do, and some no word at all
      const int like = rnd.in(0, ROWS - 1);
      for (int c = 0; c < DIM; c++) e.hidden_[t * DIM + c] = rnd.real(-2, 2) + t % 4 * .06f * ref::element(m.data(), DIM / 4, 2, like, c);
    }
    e.rank(0, MAXT / 2);
    int8_t x[MAXT / 2][DIM], w[DIM];
    int best[MAXT / 2] = {};
    float top[MAXT / 2];
    for (int t = 0; t < MAXT / 2; t++) {
      const float *h = &e.hidden_[t * DIM], k = 127 / maxAbs(h, DIM);
      for (int c = 0; c < DIM; c++) x[t][c] = ref::narrow(h[c] * k);
      top[t] = -INFINITY;
    }
    for (int r = 0; r < ROWS; r++) {
      for (int c = 0; c < DIM; c++) w[c] = (int8_t)(m[(size_t)r * DIM / 4 + c / 4] << (6 - c % 4 * 2)) >> 6;
      for (int t = 0; t < MAXT / 2; t++) if (const float s = float(ref::dot(w, x[t], DIM) * 64) * A.mul[r]; s > top[t]) top[t] = s, best[t] = r;
    }
    for (int t = 0; t < MAXT / 2; t++) quick += e.next(t) != best[t], full += e.next(t, true) != best[t];
  }
  check("Engine::next(), full search", full, N);
  check("Engine::next(), quick search", quick, N);
}
}  // namespace

int main() {
  packing(), products(), softmax(), words();
  printf(failures ? "arm: %d FAILED\n" : "arm: all passed\n", failures);
  return failures > 0;
}
