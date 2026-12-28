// Stand-in for the engine: a made-up language instead of the model, with the interface that chat.h uses. The next word is
// a function of what a token really sees in the cache, so a mistake with slots, positions or `sees` changes the text.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

constexpr int DIM = 4, MAXT = 32, CTX = 4096, TOPK = 4;

inline uint64_t mix(uint64_t h, uint64_t v) {   // splitmix64
  h += v * 0xD1342543DE82EF95ull + 0x9E3779B97F4A7C15ull;
  h = (h ^ h >> 30) * 0xBF58476D1CE4E5B9ull, h = (h ^ h >> 27) * 0x94D049BB133111EBull;
  return h ^ h >> 31;
}
inline double unit(uint64_t h) { return (h >> 11) * 0x1p-53; }

struct Guess { int id; float p; };

// How well the drafter guesses. This is a model with invented parts; only `hard` is fitted to a measured number.
struct Language {
  double hard = .6;    // the first guess is right with probability u^hard, u uniform for each place in the text
  double fade = 1;     // each further step without the big model keeps the drafter on track with this probability
  double boast = 1;    // the drafter reports p^boast instead of the true chance p: below 1 it is too sure of itself

  struct Followers { int id[TOPK]; float p[TOPK]; int truth; };
  Followers after(uint64_t text) const {
    Followers f;
    // The other guesses share the rest as in Chat's table of measured averages (0.62, 0.12, 0.05), best guess first
    const double p = pow(unit(mix(text, 1)), hard), rest = 1 - p;
    double chance[TOPK] = {p, std::min(rest * .32, p / 2), std::min(rest * .13, p / 4), std::min(rest * .07, p / 8)}, dice = unit(mix(text, 2));
    f.truth = -1;
    for (int i = 0; i < TOPK; i++) {
      f.id[i] = 1000 + (int)(mix(text, 10 + i) % 60000) * TOPK + i;
      if (f.truth < 0 && (dice -= chance[i]) < 0) f.truth = f.id[i];
    }
    if (f.truth < 0) f.truth = 1000 + (int)(mix(text, 20) % 60000) * TOPK;
    if (unit(mix(text, 3)) < 1 / 250.) f.truth = 106;   // the end of an answer
    double sum = 0;
    for (double& c : chance) sum += c = pow(c, boast);
    for (int i = 0; i < TOPK; i++) f.p[i] = float(chance[i] / std::max(1., sum));
    return f;
  }
};

struct Gpu { double seconds = 0; };

class Engine {
 public:
  Language language;
  void forward(const int* ids, const int* pos, const uint64_t* sees, int T, int base, int from) {
    if (T < 1 || T > most() || base + T > CTX) throw std::runtime_error("batch does not fit");
    const int job = T <= 8 ? 8 : T <= 12 ? 12 : 16;
    if (base + job > CTX) throw std::runtime_error("batch does not fit");
    uint64_t context = 0;
    for (int i = 0; i < base; i++) context = read(context, slots_[i], i);
    for (int t = 0; t < T; t++) slots_[base + t] = {ids[t], pos[t]};
    for (int t = T; t < job; t++) slots_[base + t] = {-1, -1};   // the GPU fills its batch up and writes those slots as well
    for (int t = 0; t < T; t++) {
      std::vector<int> seen;
      for (int i = 0; i < T; i++) if (sees[t] >> i & 1) seen.push_back(base + i);
      std::sort(seen.begin(), seen.end(), [&](int a, int b) { return slots_[a].pos < slots_[b].pos; });
      uint64_t h = context;
      int at = base;
      for (int s : seen) h = read(h, slots_[s], at++);
      if (at - 1 != pos[t] || slots_[seen.back()].id != ids[t]) h = mix(h, 999);
      state(h, 0, hidden_[t]), next_[t] = language.after(h).truth;
    }
    from_ = from, T_ = T;
  }
  const float* hidden(int i) const { return hidden_[i]; }
  int next(int i, bool = false) {
    if (i < from_ || i >= T_) throw std::runtime_error("this token has no next word");
    return next_[i];
  }
  void draft(const int* ids, const float* const* hidden, int T, int, Guess* out, float* to) {
    if (T < 1 || T > MAXT) throw std::runtime_error("too many drafts");
    for (int t = 0; t < T; t++) {
      uint64_t h;
      int depth;
      memcpy(&h, hidden[t], 8), memcpy(&depth, hidden[t] + 2, 4);
      h = mix(h, ids[t]);
      bool lost = depth < 0;
      lost |= depth > 0 && unit(mix(h, 4)) > language.fade;
      const Language::Followers f = language.after(h);
      for (int i = 0; i < TOPK; i++) out[t * TOPK + i] = {f.id[i] + (lost ? 300000 : 0), f.p[i]};
      state(h, lost ? -1 : depth + 1, to + t * DIM);
    }
  }
  int most() const { return 16; }
  void expect(int) {}
  void moveSlot(int from, int to) { slots_[to] = slots_[from]; }
  std::pair<const uint8_t*, size_t> tokenizer() const { return {nullptr, 0}; }
  Gpu* gpu() const { return nullptr; }

 private:
  struct Slot { int id = -1, pos = -1; };
  static uint64_t read(uint64_t h, Slot s, int place) { return s.pos == place ? mix(h, s.id) : mix(mix(h, s.id), 777 + s.pos); }   // a wrong place spoils the text
  static void state(uint64_t h, int depth, float* to) { memcpy(to, &h, 8), memcpy(to + 2, &depth, 4), to[3] = 0; }

  std::vector<Slot> slots_ = std::vector<Slot>(CTX);
  float hidden_[MAXT][DIM];
  int next_[MAXT], from_ = 0, T_ = 0;
};
