// Greedy chat with guessing. The small drafter proposes a tree of likely continuations, one pass of the big model
// checks the whole tree, and only tokens the big model picks itself are kept. Guessing changes the speed, never the text.
#pragma once
#include <atomic>
#include <chrono>
#include <functional>
#include "engine.h"
#include "spm.h"

struct Stats {
  int tokens = 0, rounds = 0, drafts = 0, guesses = 0;       // drafts: drafter runs, guesses: tokens checked in vain or not
  double first = 0, decode = 0, draft = 0, verify = 0;       // seconds; first = until the first token, decode = after it
};

class Chat {
 public:
  int width = 8;         // most tokens per pass, the pending one included
  float worth = 0.15f;   // the drafter runs again if that should bring this many more right guesses
  int batch = 3;         // guesses the drafter continues at the same time

  explicit Chat(Engine& e) : e_(e), tok_(e.tokenizer().first, e.tokenizer().second), state_(DIM), states_(MAXT * DIM) {}

  void reset() { base_ = 0, pending_ = -1; }

  // One GPU pass for nothing, in a cache slot that is still free. Returns its seconds, 0 if there was none.
  double warmUp() {
    if (!e_.gpu() || base_ == CTX) return 0;
    const int id = BOS, pos = base_;
    const uint64_t sees = 1;
    e_.forward(&id, &pos, &sees, 1, base_, 1);
    return e_.gpu()->seconds;
  }

  // Answers one message; emit(std::string, int) gets whole characters as they come, and how many tokens there are so far.
  // Throws if the chat no longer fits.
  template <class Emit>
  Stats ask(std::string_view text, int maxTokens, const std::atomic<bool>& stop, Emit&& emit) {
    Stats s;
    const double start = now();
    std::vector<int> ids;
    if (pending_ < 0) ids.push_back(BOS);
    else {                                     // the last answer still lacks its end
      ids.push_back(pending_);
      if (!ends(pending_)) ids.push_back(END_OF_TURN);
    }
    const std::string turn = (pending_ < 0 ? "<|turn>user\n" : "\n<|turn>user\n") + std::string(text) + "<turn|>\n<|turn>model\n";
    for (int id : tok_.encode(turn)) ids.push_back(id);
    if (base_ + (int)ids.size() + MAXT > CTX) throw std::runtime_error(base_ ? "This chat is full. Start a new one." : "This message is too long.");
    if (!feed(ids, stop)) return s;
    s.first = now() - start;

    std::string bytes;                         // an unfinished character waits here
    std::vector<int> fresh{pending_};
    for (;;) {
      bool done = false;
      for (int id : fresh) {
        if (ends(id) || s.tokens == maxTokens) { done = true; break; }
        s.tokens++;
        bytes += tok_.decode(id);
      }
      if (const size_t n = whole(bytes)) emit(bytes.substr(0, n), s.tokens), bytes.erase(0, n);
      if (done || stop || s.tokens == maxTokens || base_ + MAXT > CTX) break;
      fresh.clear();
      round(fresh, s);
    }
    if (!bytes.empty()) emit(bytes, s.tokens);
    s.decode = now() - start - s.first;
    return s;
  }

 private:
  static constexpr int BOS = 2, END_OF_TURN = 106;
  static bool ends(int id) { return id == 1 || id == 50 || id == END_OF_TURN; }
  static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

  // Length of s without a character that is cut off at the end
  static size_t whole(const std::string& s) {
    for (size_t k = 1; k <= 4 && k <= s.size(); k++) {
      const uint8_t c = s[s.size() - k];
      if (c < 0x80) break;
      if (c >= 0xC0) return (c < 0xE0 ? 2u : c < 0xF0 ? 3u : 4u) > k ? s.size() - k : s.size();
    }
    return s.size();
  }

  // Reads the prompt. False: stopped halfway, and the chat is as it was before.
  bool feed(const std::vector<int>& ids, const std::atomic<bool>& stop) {
    int pos[MAXT];
    uint64_t sees[MAXT];
    const int before = base_;
    for (size_t i = 0; i < ids.size();) {
      if (stop) { base_ = before; return false; }
      const int n = std::min<size_t>(e_.most(), ids.size() - i);
      for (int t = 0; t < n; t++) pos[t] = base_ + t, sees[t] = (2ull << t) - 1;
      e_.forward(&ids[i], pos, sees, n, base_, i + n == ids.size() ? n - 1 : n);
      base_ += n, i += n;
      if (i == ids.size()) keep(n - 1, e_.next(n - 1));
    }
    return true;
  }
  void keep(int row, int word) {   // the state behind the word that is pending now
    pending_ = word;
    memcpy(state_.data(), e_.hidden(row), DIM * 4);
  }

  // One pass of the big model over the pending token and the best guesses after it. Appends the new tokens to out.
  void round(std::vector<int>& out, Stats& s) {
    struct Node { int id, parent; float p; int state; };   // p: chance that all guesses up to here are right
    std::vector<Node> tree{{pending_, -1, 1, -1}};         // state: where the drafter's state after it is, -1 = not asked yet
    const double t0 = now();
    std::vector<float> rank;
    float limit = 0;                                       // what a guess must beat to get into the pass
    size_t known = 1;                                      // tokens of the tree that the engine knows about
    for (int states = 0; width > 1 && states + batch <= MAXT;) {
      int ask[MAXT], id[MAXT], n = 0;
      const float* from[MAXT];
      float more = 0;                                      // right guesses this run should add to the pass
      for (; n < batch; n++) {                             // the best nodes whose followers may still get in
        int best = -1;
        for (int i = 0; i < (int)tree.size(); i++) if (tree[i].state < 0 && (best < 0 || tree[i].p > tree[best].p)) best = i;
        if (best < 0 || tree[best].p * USUAL[0] <= limit) break;
        for (float share : USUAL) more += std::max(0.f, tree[best].p * share - limit);
        ask[n] = best, id[n] = tree[best].id;
        from[n] = best ? &states_[tree[tree[best].parent].state * DIM] : state_.data();
        tree[best].state = states + n;
      }
      if (!n || (states && more < worth)) break;
      Guess next[MAXT * TOPK];
      e_.draft(id, from, n, base_, next, &states_[states * DIM]);
      states += n, s.drafts++;
      for (int k = 0; k < n; k++)
        for (int i = 0; i < TOPK; i++)
          if (const Guess& c = next[k * TOPK + i]; !ends(c.id)) tree.push_back({c.id, ask[k], tree[ask[k]].p * c.p, -1}), rank.push_back(tree.back().p);
      if ((int)rank.size() >= width) {
        std::nth_element(rank.begin(), rank.begin() + width - 2, rank.end(), std::greater<>());
        limit = rank[width - 2], rank.resize(width - 1);
      }
      for (; known < tree.size(); known++) if (tree[known].p >= limit) e_.expect(tree[known].id);
    }
    int id[MAXT], pos[MAXT], parent[MAXT], slot[256] = {}, n = 0;
    uint64_t sees[MAXT];
    for (size_t i = 0; i < tree.size() && n < width; i++) {   // parents come first and are never less likely than their children
      if (i && tree[i].p < limit) continue;
      const int up = i ? slot[tree[i].parent] : -1;
      id[n] = tree[i].id, parent[n] = up, pos[n] = i ? pos[up] + 1 : base_, sees[n] = (i ? sees[up] : 0) | 1ull << n;
      slot[i] = n++;
    }
    const double t1 = now();
    e_.forward(id, pos, sees, n, base_, 0);
    s.draft += t1 - t0, s.verify += now() - t1, s.rounds++, s.guesses += n - 1;

    int at = 0;
    for (int depth = 0;; depth++) {
      e_.moveSlot(base_ + at, base_ + depth);
      const int want = e_.next(at);
      out.push_back(want);
      int child = -1;
      for (int i = at + 1; i < n && !ends(want); i++) if (parent[i] == at && id[i] == want) child = i;
      if (child < 0) { base_ += depth + 1; break; }
      at = child;
    }
    keep(at, out.back());
  }

  static constexpr float USUAL[] = {0.62f, 0.12f, 0.05f};   // how often the drafter's first, second and third guess is right
  Engine& e_;
  Tokenizer tok_;
  int base_ = 0, pending_ = -1;
  std::vector<float> state_, states_;          // hidden state behind the pending token; drafter states per tree node
};
