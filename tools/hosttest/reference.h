// The formats and sums of the engine once more, in plain scalar code that is meant to be read, not to be fast.
// Shared by the shader test and the ARM test, so CPU and GPU are held to the same definition.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>

namespace ref {
// mt19937 gives the same numbers everywhere, the distributions of the standard library do not
struct Random {
  std::mt19937 g;
  explicit Random(uint32_t seed) : g(seed) {}
  int in(int lo, int hi) { return lo + int(g() % uint32_t(hi - lo + 1)); }
  float real(float lo, float hi) { return lo + (hi - lo) * float(g() >> 8) / 16777216.f; }
};

inline int narrow(float v) { return (int)std::clamp(nearbyintf(v), -128.f, 127.f); }

// Element c of vector t in a packed input of V vectors: groups of 8 vectors, in blocks of 8 columns, two vectors per 16 bytes
inline size_t inputAt(int cols, int V, int t, int c) {
  const int g = t / 8, inGroup = std::min(8, V - 8 * g), pairs = (inGroup + 1) / 2;
  return (size_t)g * 8 * cols + (size_t)(c / 8) * 16 * pairs + t % 8 * 8 + c % 8;
}

// Number c of row r in a row-major matrix, low bits first
inline int element(const uint8_t* m, size_t stride, int bits, int r, int c) {
  const int raw = m[r * stride + (size_t)c * bits / 8] >> (c * bits % 8);
  return (int8_t)(uint8_t)(raw << (8 - bits)) >> (8 - bits);
}
// Where that number belongs in panels of 8 rows (packPanel): byte and shift
struct Place { size_t byte; int shift; };
inline Place panelAt(int bits, int cols, int r, int c) {
  const int q = r % 8;
  const size_t block = (size_t)(r / 8) * cols * bits + (size_t)(c / 8) * 8 * bits;
  if (bits == 8) return {block + 8 * q + c % 8, 0};
  if (bits == 4) return {block + 16 * (q / 4) + 8 * (q % 2) + c % 8, q / 2 % 2 * 4};
  return {block + 8 * (q % 2) + c % 8, q / 2 * 2};
}
// The same for 128 rows of 4 bit side by side (packWide), whose bytes are XORed with 8 in the end
inline Place wideAt(int cols, int r, int c) {
  const int q = r % 128;
  return {(size_t)(r / 128) * cols * 64 + (size_t)(c / 8) * 512 + 16 * (q / 4) + 8 * (q / 2 % 2) + c % 8, q % 2 * 4};
}
inline void put(uint8_t* packed, Place p, int bits, int v) { packed[p.byte] |= uint8_t((v & ((1 << bits) - 1)) << p.shift); }

inline int dot(const int8_t* a, const int8_t* b, int n) {
  int s = 0;
  for (int i = 0; i < n; i++) s += a[i] * b[i];
  return s;
}

// The engine's exp, operation by operation (expq in kernels.h and soft.comp)
inline float expq(float x) {
  x = std::max(x, -87.f);
  const float n = nearbyintf(x * 1.44269504088896341f);
  x = std::fma(-n, 0.693359375f, x), x = std::fma(-n, -2.12194440e-4f, x);
  float y = 1.9875691500E-4f;
  for (float k : {1.3981999507E-3f, 8.3334519073E-3f, 4.1665795894E-2f, 1.6666665459E-1f, 5.0000001201E-1f}) y = std::fma(y, x, k);
  return ldexpf(std::fma(y, x * x, x + 1.f), (int)n);
}
struct Split { int hi, lo; };   // q = 128 * hi + lo
inline Split split(int q) { const int h = (q + 64) >> 7; return {h, q - h * 128}; }
}  // namespace ref
