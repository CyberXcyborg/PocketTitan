// Gemma 4 E4B straight from the integer weights of a .litertlm file. The GPU runs the big model (gpu.h), the big ARM
// cores run the small drafter and choose the words, and both work on one copy of the weights and the cache. On phones
// without a suitable GPU the CPU does it all.
//
// RAM speed is the limit: every pass has to stream 2.2 GB of weights. So each weight is read once per pass, for all
// tokens of the batch together, and a pass over 8 tokens costs little more than a pass over one.
#pragma once
#include <algorithm>
#include <cmath>
#include <future>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "gpu.h"
#include "kernels.h"
#include "pool.h"

constexpr int DIM = 2560, LAYERS = 42, PLE = 256, VOCAB = 262144, WINDOW = 512, KVHEADS = 2;
constexpr int MAXT = 32;    // most tokens in one pass
constexpr int CTX = 4096;   // cache slots, one per token
constexpr int TOPK = 4;     // guesses the drafter returns per step

struct Map {   // owns one mmap
  uint8_t* p = nullptr;
  size_t n = 0;
  Map() = default;
  Map(size_t bytes, int fd);   // fd < 0: private zeroed memory, 2 MB aligned for huge pages
  Map(Map&& o) noexcept : p(o.p), n(o.n) { o.p = nullptr; }
  Map& operator=(Map&& o) noexcept { std::swap(p, o.p); std::swap(n, o.n); return *this; }
  ~Map();
};

struct FC {
  int rows = 0, cols = 0, bits = 0;
  float sIn = 0, sOut = 0;       // 0: float input/output
  uint64_t off = 0;              // in the model file
  size_t stride = 0;             // bytes from row to row in the model file
  std::vector<float> mul;        // per row: integer sum -> output integer (or float)
  const uint8_t* w = nullptr;    // packed panels
  bool wide = false;             // packed for the GPU, see packWide()
  const FC* twin = nullptr;      // wide only: a matrix of the same shape in the same place, two rows of each in turn
  std::vector<float> spread;     // Head::first only, per row: size of the noise in a score, for |input| = 1
  size_t bytes() const { return (size_t)rows * cols * bits / 8; }
};

// An output matrix, one row per word, split by columns. The first columns alone tell how good a word can still get.
// Big model: the rest of a word's score follows from the share of the energy they hold, up to noise of known size
// (measured on 2454 words: 0.94 sigma, at most 3.3). Only words that could win within SIGMAS get their full score.
// Drafter: the LIKELY best groups of 8 words get their full score. That loses 1% of the good guesses.
struct Head { FC first, rest; };
constexpr float SIGMAS = 4.5f;   // a miss about once in 3 million tokens
constexpr int FIRST_COLS = 960, MORE_COLS = 640, DRAFT_COLS = 128, LIKELY = 512;

struct Layer {
  int hd, heads, kv, own;        // head size, query heads, which cache to read, whether it also writes it
  float ks, vs, skip;
  std::vector<float> pre, qn, kn, vn, post, preff, postff, pn;
  FC q, k, v, o, g1, g2, down, pg, pp;
  float gate[256], pleGate[256];   // gelu of every int8 value, with the scales around it folded in
};

struct Batch {
  int T;
  const int* ids;
  const int* pos;
  const uint64_t* sees;   // per token: which tokens of this batch it attends to (bit i = token i), itself included
  int base;               // slots before this are the context; batch token i is stored in slot base + i
  int stored;             // batch tokens in the cache: T, or 0 for the drafter
  const float* rot;
};

struct Guess { int id; float p; };

class Engine {
 public:
  // shaders: file where the GPU may keep its compiled shaders. Empty: the CPU does it all, as on phones without a suitable GPU.
  Engine(const std::string& model, const uint8_t* recipe, size_t recipeSize, const Cores& cores, const std::string& shaders);
  ~Engine();

  // Runs T tokens (see Batch). hidden(i) is valid until the next call. Only tokens from `from` on get a next word.
  void forward(const int* ids, const int* pos, const uint64_t* sees, int T, int base, int from);
  const float* hidden(int i) const { return gpu_ ? gpu_->hidden(i) : hidden_.data() + (size_t)i * DIM; }
  // The most likely token after token i of the last forward(). Tests: all = full search.
  int next(int i, bool all = false);

  // One step of the small drafter for T independent guesses that all follow the context [0, base).
  // hidden[i] is the state that produced ids[i]; out gets TOPK guesses per row, state the DIM floats for the next step.
  void draft(const int* ids, const float* const* hidden, int T, int base, Guess* out, float* state);

  int most() const { return gpu_ ? Gpu::MAXT : MAXT; }   // most tokens in one forward()

  // This token may come up in the next forward(): lets storage work on its table rows already.
  void expect(int id);

  void moveSlot(int from, int to);
  std::pair<const uint8_t*, size_t> tokenizer() const { return {file_.p + spOff_, spLen_}; }

  Gpu* gpu() const { return gpu_.get(); }
  float* trace = nullptr;  // tests only, without GPU: gets [LAYERS][T][DIM] residuals

 private:
  struct Reader;
  struct Row { uint8_t emb[DIM / 4], ple[LAYERS][PLE / 4]; float embScale, pleScale[LAYERS]; };
  struct Table { uint64_t w, s; };
  static constexpr int COMMON = 16384;   // tokens with low numbers are the common ones: 6 of 10 that a chat meets for the first time
  struct Cache { uint8_t *k[KVHEADS] = {}, *v[KVHEADS] = {}; int hd = 0; };
  struct alignas(128) Scratch { std::vector<int8_t> x, g; std::vector<float> score; };
  struct Out { const FC* f; int at; };

  size_t cacheBytes() const;
  void load(int fd, std::vector<FC*>& all, const std::string& shaders, std::future<void>& aside);
  void fetchRows(const int* ids, int T);
  template <class F> void eachRow(uint64_t id, Row& r, F&& f) const;
  void willNeed(uint64_t off, size_t n) const;
  void rotations(int pos, float* rot) const;
  const float* turned(int pos);
  template <class F> void each(int T, F&& f) { pool_->run(T, 1, [&](int a, int b, int) { for (int t = a; t < b; t++) f(t); }, true); }
  template <class S> void product(const FC& f, const int8_t* x, int T, S&& sink);
  void toInt8(std::initializer_list<Out> list, const int8_t* x, int T, int8_t* out, int stride);
  void remember(const Layer& L, int slot, const int8_t* k, const int8_t* v, const float* rot);
  void attend(const Layer& L, const Batch& b, const int8_t* q, int stride, int8_t* out);
  void gates(const Layer& L, const int8_t* x, int T, int8_t* out);
  void block(const Layer& L, const Batch& b, float* x, int dim, int layer);
  void rank(int from, int T);
  void guess(const float* h, int T, Guess* out);

  std::unique_ptr<Pool> pool_;
  Map file_, weights_, kv_;
  std::unique_ptr<Gpu> gpu_;   // null: no suitable GPU, the CPU does it all
  uint64_t spOff_, spLen_;
  Table emb_, ple_[LAYERS];
  float embScale_, pleMul_, pleMix_, cap_;
  FC pproj_, dpre_, dpost_;
  Head head_, dhead_;
  std::vector<float> pnorm_, fnorm_, dnorm_, freq_[2];
  std::vector<Layer> layers_, dlayers_;
  std::vector<Cache> cache_;
  std::vector<Scratch> scratch_;
  std::unordered_map<int, std::unique_ptr<Row>> rows_;
  std::unordered_set<int> expected_;
  std::vector<int8_t> narrow_, wide_, out_, pj_;
  std::vector<float> x_, hidden_, ring_, rot_, drot_, pleIn_, rank_;
  std::vector<const Row*> now_;
  std::vector<float> tops_;
  std::vector<int> left_;
  int drotPos_ = -1, ringPos_[64];
  int slow_ = 0;   // slow GPU passes in a row
};
