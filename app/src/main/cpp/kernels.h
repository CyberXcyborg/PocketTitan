// Integer matrix kernels for ARM i8mm.
//
// Weights are packed in panels of 8 rows. Inside a panel, every 8 columns form one block of four row pairs, the
// operand shape of SMMLA. 4-bit and 2-bit values are unpacked into the top bits of a byte, which only scales the
// sums by 16 or 64. Inputs are packed the same way: 8 columns of token a, then 8 of token b, for up to 4 pairs.
// The KV caches use the 8-bit panel format too, so attention runs on the same kernel.
#pragma once
#include <arm_neon.h>
#include <cstdint>
#include <cstring>

#define INLINE [[gnu::always_inline]] inline

constexpr int bitScale(int bits) { return bits == 8 ? 1 : bits == 4 ? 16 : 64; }

template <int BITS>
INLINE void loadBlock(const uint8_t* w, int8x16_t (&r)[4]) {
  if constexpr (BITS == 8) {
    for (int i = 0; i < 4; i++) r[i] = vld1q_s8((const int8_t*)w + 16 * i);
  } else if constexpr (BITS == 4) {
    const uint8x16_t top = vdupq_n_u8(0xF0), p = vld1q_u8(w), q = vld1q_u8(w + 16);
    r[0] = vreinterpretq_s8_u8(vshlq_n_u8(p, 4));
    r[1] = vreinterpretq_s8_u8(vandq_u8(p, top));
    r[2] = vreinterpretq_s8_u8(vshlq_n_u8(q, 4));
    r[3] = vreinterpretq_s8_u8(vandq_u8(q, top));
  } else {
    const uint8x16_t top = vdupq_n_u8(0xC0), p = vld1q_u8(w);
    r[0] = vreinterpretq_s8_u8(vshlq_n_u8(p, 6));
    r[1] = vreinterpretq_s8_u8(vandq_u8(vshlq_n_u8(p, 4), top));
    r[2] = vreinterpretq_s8_u8(vandq_u8(vshlq_n_u8(p, 2), top));
    r[3] = vreinterpretq_s8_u8(vandq_u8(p, top));
  }
}

constexpr int AHEAD = 1024;   // bytes; the hardware prefetcher stops at every 4 KB page, this carries it across

// One panel times P token pairs. acc[i][j] = 2x2 sums of row pair i and token pair j.
template <int BITS, int P>
INLINE void panelKernel(const uint8_t* w, const int8_t* x, int blocks, int32x4_t (&acc)[4][P]) {
  int32x4_t s[4][P];
#pragma clang loop unroll(full)
  for (int i = 0; i < 4; i++)
#pragma clang loop unroll(full)
    for (int j = 0; j < P; j++) s[i][j] = vdupq_n_s32(0);
  for (; blocks > 0; blocks--, w += 8 * BITS, x += 16 * P) {
    __builtin_prefetch(w + AHEAD);
    int8x16_t r[4];
    loadBlock<BITS>(w, r);
#pragma clang loop unroll(full)
    for (int j = 0; j < P; j++) {
      const int8x16_t v = vld1q_s8(x + 16 * j);
#pragma clang loop unroll(full)
      for (int i = 0; i < 4; i++) s[i][j] = vmmlaq_s32(s[i][j], r[i], v);
    }
  }
#pragma clang loop unroll(full)
  for (int i = 0; i < 4; i++)
#pragma clang loop unroll(full)
    for (int j = 0; j < P; j++) acc[i][j] = s[i][j];
}

struct Rows8 { int32x4_t lo, hi; };   // the sums of one token for the 8 rows of a panel

template <int P>
INLINE Rows8 first(const int32x4_t (&a)[4][P], int j) { return {vuzp1q_s32(a[0][j], a[1][j]), vuzp1q_s32(a[2][j], a[3][j])}; }
template <int P>
INLINE Rows8 second(const int32x4_t (&a)[4][P], int j) { return {vuzp2q_s32(a[0][j], a[1][j]), vuzp2q_s32(a[2][j], a[3][j])}; }

INLINE int8x8_t narrow8(int32x4_t lo, int32x4_t hi) { return vqmovn_s16(vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi))); }
INLINE int8x8_t requant(Rows8 r, const float* m) {
  return narrow8(vcvtnq_s32_f32(vmulq_f32(vcvtq_f32_s32(r.lo), vld1q_f32(m))), vcvtnq_s32_f32(vmulq_f32(vcvtq_f32_s32(r.hi), vld1q_f32(m + 4))));
}

// Where token t of a batch of T lives in a packed input: tokens go in groups of 8, the last group may be smaller.
struct Lane { int8_t* p; int stride; };
INLINE Lane lane(int8_t* packed, int cols, int T, int t) {
  const int g = t / 8, n = T - 8 * g < 8 ? T - 8 * g : 8;
  return {packed + (size_t)g * 8 * cols + 8 * (t % 8), 16 * ((n + 1) / 2)};
}
inline size_t packedSize(int cols, int T) { return (size_t)((T + 1) / 2 * 2) * cols; }

// Runs panels [p0, p1) for T tokens and hands every token's 8 row sums to sink(panel, token, Rows8).
template <int BITS, int P, class Sink>
INLINE void panelTokens(const uint8_t* w, const int8_t* x, int blocks, int panel, int t0, int n, Sink& sink) {
  int32x4_t a[4][P];
  panelKernel<BITS, P>(w, x, blocks, a);
#pragma clang loop unroll(full)
  for (int j = 0; j < P; j++) {
    sink(panel, t0 + 2 * j, first(a, j));
    if (2 * j + 1 < n) sink(panel, t0 + 2 * j + 1, second(a, j));
  }
}
// `stride` is the distance between panels in bytes; it is cols * BITS unless only the start of each panel is in use.
template <int BITS, class Sink>
void panelRange(const uint8_t* w, size_t stride, int cols, const int8_t* x, int T, int p0, int p1, Sink&& sink) {
  const int blocks = cols / 8;
  for (int p = p0; p < p1; p++)
    for (int t = 0; t < T; t += 8) {
      const int n = T - t < 8 ? T - t : 8;
      const int8_t* xt = x + (size_t)t * cols;
      switch ((n + 1) / 2) {
        case 1: panelTokens<BITS, 1>(w + p * stride, xt, blocks, p, t, n, sink); break;
        case 2: panelTokens<BITS, 2>(w + p * stride, xt, blocks, p, t, n, sink); break;
        case 3: panelTokens<BITS, 3>(w + p * stride, xt, blocks, p, t, n, sink); break;
        case 4: panelTokens<BITS, 4>(w + p * stride, xt, blocks, p, t, n, sink); break;
      }
    }
}
template <class Sink>
INLINE void panelRange(int bits, const uint8_t* w, int cols, const int8_t* x, int T, int p0, int p1, Sink&& sink) {
  if (bits == 4) panelRange<4>(w, (size_t)cols * 4, cols, x, T, p0, p1, sink);
  else if (bits == 8) panelRange<8>(w, (size_t)cols * 8, cols, x, T, p0, p1, sink);
  else panelRange<2>(w, (size_t)cols * 2, cols, x, T, p0, p1, sink);
}

// Packs 8 rows of a row-major matrix (low bits first), `stride` bytes apart, into one panel. cols is a multiple of 64.
inline void packPanel(int bits, const uint8_t* src, size_t stride, int cols, uint8_t* dst) {
  const int rowBytes = cols * bits / 8;
  if (bits == 8) {
    for (int c = 0; c < cols; c += 8)
      for (int r = 0; r < 8; r++) memcpy(dst + c * 8 + r * 8, src + r * stride + c, 8);
    return;
  }
  const uint8x16_t low4 = vdupq_n_u8(15), low2 = vdupq_n_u8(3);
  if (bits == 4) {
    for (int b = 0; b < rowBytes; b += 16, dst += 128) {
      uint8x16_t v[8][2];
      for (int r = 0; r < 8; r++) {
        const uint8x16_t x = vld1q_u8(src + r * stride + b), l = vandq_u8(x, low4), h = vshrq_n_u8(x, 4);
        v[r][0] = vzip1q_u8(l, h);
        v[r][1] = vzip2q_u8(l, h);
      }
      for (int k = 0; k < 2; k++)
        for (int q = 0; q < 2; q++) {
          const uint64x2_t a = vreinterpretq_u64_u8(vsliq_n_u8(v[4 * q][k], v[4 * q + 2][k], 4)), c = vreinterpretq_u64_u8(vsliq_n_u8(v[4 * q + 1][k], v[4 * q + 3][k], 4));
          vst1q_u8(dst + 64 * k + 16 * q, vreinterpretq_u8_u64(vzip1q_u64(a, c)));
          vst1q_u8(dst + 64 * k + 32 + 16 * q, vreinterpretq_u8_u64(vzip2q_u64(a, c)));
        }
    }
    return;
  }
  for (int b = 0; b < rowBytes; b += 16, dst += 128) {
    uint8x16_t v[8][4];
    for (int r = 0; r < 8; r++) {
      const uint8x16_t x = vld1q_u8(src + r * stride + b);
      const uint8x16_t a0 = vandq_u8(x, low2), a1 = vandq_u8(vshrq_n_u8(x, 2), low2), a2 = vandq_u8(vshrq_n_u8(x, 4), low2), a3 = vshrq_n_u8(x, 6);
      const uint16x8_t l1 = vreinterpretq_u16_u8(vzip1q_u8(a0, a1)), l2 = vreinterpretq_u16_u8(vzip1q_u8(a2, a3));
      const uint16x8_t h1 = vreinterpretq_u16_u8(vzip2q_u8(a0, a1)), h2 = vreinterpretq_u16_u8(vzip2q_u8(a2, a3));
      v[r][0] = vreinterpretq_u8_u16(vzip1q_u16(l1, l2));
      v[r][1] = vreinterpretq_u8_u16(vzip2q_u16(l1, l2));
      v[r][2] = vreinterpretq_u8_u16(vzip1q_u16(h1, h2));
      v[r][3] = vreinterpretq_u8_u16(vzip2q_u16(h1, h2));
    }
    for (int k = 0; k < 4; k++) {
      uint8x16_t e = v[0][k], o = v[1][k];
      e = vorrq_u8(vorrq_u8(e, vshlq_n_u8(v[2][k], 2)), vorrq_u8(vshlq_n_u8(v[4][k], 4), vshlq_n_u8(v[6][k], 6)));
      o = vorrq_u8(vorrq_u8(o, vshlq_n_u8(v[3][k], 2)), vorrq_u8(vshlq_n_u8(v[5][k], 4), vshlq_n_u8(v[7][k], 6)));
      vst1q_u8(dst + 32 * k, vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(e), vreinterpretq_u64_u8(o))));
      vst1q_u8(dst + 32 * k + 16, vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(e), vreinterpretq_u64_u8(o))));
    }
  }
}

// The order the GPU reads fastest: 128 rows of 4 bit side by side. Per block of 8 columns, 16 bytes for each group of four
// rows a, b, c, d: a in the low and b in the high halves of 8 bytes, then c and d the same way. The low halves hold a + 8, so
// a signed byte is 16 * b + a + 8 and the shaders need no shift to get at a, see ADD_BLOCK.
constexpr int WIDE_ROWS = 128;
inline void packWide(const uint8_t* const (&row)[WIDE_ROWS], int cols, uint8_t* dst) {
  for (int b = 0; b < cols / 2; b += 16, dst += 4 * 4 * WIDE_ROWS)
    for (int r = 0; r < WIDE_ROWS; r += 4) {
      auto pair = [&](int i) {   // rows i, i + 1: 32 columns of one byte each
        const uint8x16_t x = veorq_u8(vld1q_u8(row[i] + b), vdupq_n_u8(0x88)), y = vld1q_u8(row[i + 1] + b);   // x: + 8 in 4 bits
        return vzipq_u8(vsliq_n_u8(x, y, 4), vsriq_n_u8(y, x, 4));
      };
      const uint8x16x2_t p = pair(r), q = pair(r + 2);
      for (int k = 0; k < 2; k++) {
        const uint64x2_t u = vreinterpretq_u64_u8(p.val[k]), v = vreinterpretq_u64_u8(q.val[k]);
        vst1q_u8(dst + (2 * k) * 4 * WIDE_ROWS + 4 * r, vreinterpretq_u8_u64(vzip1q_u64(u, v)));
        vst1q_u8(dst + (2 * k + 1) * 4 * WIDE_ROWS + 4 * r, vreinterpretq_u8_u64(vzip2q_u64(u, v)));
      }
    }
}

INLINE float32x4_t expq(float32x4_t x) {   // Cephes expf, about 1e-7 relative error; inputs are <= 0
  x = vmaxq_f32(x, vdupq_n_f32(-87.f));
  const float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 1.44269504088896341f));
  x = vfmsq_n_f32(vfmsq_n_f32(x, n, 0.693359375f), n, -2.12194440e-4f);
  float32x4_t y = vdupq_n_f32(1.9875691500E-4f);
  y = vfmaq_f32(vdupq_n_f32(1.3981999507E-3f), y, x);
  y = vfmaq_f32(vdupq_n_f32(8.3334519073E-3f), y, x);
  y = vfmaq_f32(vdupq_n_f32(4.1665795894E-2f), y, x);
  y = vfmaq_f32(vdupq_n_f32(1.6666665459E-1f), y, x);
  y = vfmaq_f32(vdupq_n_f32(5.0000001201E-1f), y, x);
  y = vfmaq_f32(vaddq_f32(x, vdupq_n_f32(1.f)), y, vmulq_f32(x, x));
  return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(y), vshlq_n_s32(vcvtq_s32_f32(n), 23)));
}
