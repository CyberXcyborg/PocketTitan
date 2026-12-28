#extension GL_EXT_spirv_intrinsics : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_shader_subgroup_clustered : require
#extension GL_KHR_shader_subgroup_quad : require

// Four int8 products added to `acc` (OpSDotAccSatKHR). The compiler has no name for it yet, and does not find it by itself.
spirv_instruction(extensions = ["SPV_KHR_integer_dot_product"], capabilities = [6018, 6019], id = 4453) int dotAdd(int a, int b, int acc, spirv_literal int packed4x8);
#define DOT(a, b, acc) dotAdd(a, b, acc, 0)
#define EACH(i, n) [[unroll]] for (uint i = 0; i < n; i++)

// 4-bit weights have the layout of packWide(); 8-bit weights, caches and packed inputs that of the CPU kernels, see kernels.h. The state buffer is bound several
// times: reads through the uniform view are free if a whole subgroup reads the same place.
layout(binding = 0, std430) readonly restrict buffer Weights { uvec2 weights[]; };
layout(binding = 0, std430) readonly restrict buffer Wide { uvec4 wide[]; };
layout(binding = 1, std430) readonly restrict buffer Consts { float consts[]; };
layout(binding = 2, std140) uniform Inputs { ivec4 inputs[131072]; };
layout(binding = 3, std430) buffer State { uint state[]; };
layout(binding = 3, std430) buffer Floats { float floats[]; };
layout(binding = 4, std430) buffer Cache { uvec2 cache[]; };
layout(binding = 4, std430) buffer Words { uint cacheWords[]; };
layout(binding = 4, std430) buffer Bytes { uint8_t cacheBytes[]; };

const uint CTX = 4096, DIM = 2560, WINDOW = 512, SUBGROUP = 32;
const uint FIRST_COLS = 960, WORD_GROUPS = 32768;      // word search, see Head in engine.h
const uint ROW = 875, ROW_SCALE = 832;                 // Engine::Row in words: where its scales start

// What changes from pass to pass, at the start of the state buffer
#define BASE uint(inputs[0].x)              // slots before this one are the context
#define FIRST(global) uint(inputs[1][global])         // first cache slot to look at, for local and global layers
#define SLOTS(global) uint(inputs[1][2 + (global)])   // how many, a multiple of 8
#define POS(t) uint(inputs[2 + (t) / 4][(t) % 4])
#define SEES(t) uint(inputs[6 + (t) / 4][(t) % 4])

// Adds 8 columns of weights v (4 rows of 4 bit, see packWide) times T packed inputs to s[4 * T]. Rows 0 and 2 get the sums of
// whole bytes, which saves a shift and an AND for each word. SPLIT_ROWS has to follow.
#define ADD_BLOCK(s, v, first, at) { \
  const uvec4 lo_ = v, hi_ = v & 0xF0F0F0F0u; \
  const ivec2 m_[4] = {ivec2(lo_.xy), ivec2(hi_.xy), ivec2(lo_.zw), ivec2(hi_.zw)}; \
  EACH(p_, T / 2) { \
    const ivec4 a_ = inputs[first + packedPair(blocks, T, p_, at)]; \
    EACH(r_, 4) { \
      s[r_ * T + 2 * p_] = DOT(m_[r_].y, a_.y, DOT(m_[r_].x, a_.x, s[r_ * T + 2 * p_])); \
      s[r_ * T + 2 * p_ + 1] = DOT(m_[r_].y, a_.w, DOT(m_[r_].x, a_.z, s[r_ * T + 2 * p_ + 1])); \
    } \
  } \
}

// After ADD_BLOCK for blocks from .. from + n: makes 16 * sum(low * a) of the sums of bytes 16 * high + low + 8. The sum of the
// inputs is the same for all lanes, so each lane adds up a part of it.
#define SPLIT_ROWS(s, first, from, n) { \
  int all_[T]; \
  EACH(t_, T) all_[t_] = 0; \
  for (uint i_ = gl_SubgroupInvocationID; i_ < n; i_ += SUBGROUP) EACH(p_, T / 2) { \
    const ivec4 a_ = inputs[first + packedPair(blocks, T, p_, from + i_)]; \
    all_[2 * p_] = DOT(0x01010101, a_.y, DOT(0x01010101, a_.x, all_[2 * p_])); \
    all_[2 * p_ + 1] = DOT(0x01010101, a_.w, DOT(0x01010101, a_.z, all_[2 * p_ + 1])); \
  } \
  EACH(t_, T) { \
    const int extra_ = 8 * subgroupAdd(all_[t_]); \
    s[t_] = 16 * (s[t_] - s[T + t_] - extra_), s[2 * T + t_] = 16 * (s[2 * T + t_] - s[3 * T + t_] - extra_); \
  } \
}

int narrow(float v) { return int(clamp(roundEven(v), -128., 127.)); }
uint byteAt(int v, uint i) { return (uint(v) & 255u) << (8 * i); }
int signedByte(uint word, uint i) { return bitfieldExtract(int(word), int(8 * i), 8); }

// Word with columns col..col+3 of vector t in a packed input: groups of 8 vectors, `blocks` blocks of 8 columns
uint packedWord(uint blocks, uint vectors, uint t, uint col) {
  const uint g = t / 8, pairs = min(8u, vectors - 8 * g) / 2;
  return g * blocks * 16 + col / 8 * pairs * 4 + t % 8 * 2 + col % 8 / 4;
}
// The same in units of ivec4, for a pair of vectors: x, y = 8 columns of the first one, z, w = of the second
uint packedPair(uint blocks, uint vectors, uint pair, uint block) {
  const uint g = pair / 4, pairs = min(4u, vectors / 2 - 4 * g);
  return g * blocks * 4 + block * pairs + pair % 4;
}
