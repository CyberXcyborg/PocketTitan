// SentencePiece BPE tokenizer, reading the model that sits inside the .litertlm file.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <queue>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

class Tokenizer {
 public:
  // The bytes must outlive the tokenizer.
  Tokenizer(const uint8_t* data, size_t n) {
    Wire w{data, data + n};
    while (w.p < w.end) {
      const auto [field, type] = w.tag();
      if (field == 1 && type == 2) addPiece(w.bytes());
      else w.skip(type);
    }
    if (pieces_.empty()) throw std::runtime_error("no tokenizer in the model file");
  }

  std::vector<int> encode(std::string_view text) const {
    std::string s;   // spaces become U+2581
    for (char c : text) c == ' ' ? s += "\u2581" : s += c;
    struct Symbol { int prev, next; std::string_view text; bool frozen; };
    std::vector<Symbol> sym;
    for (size_t i = 0; i < s.size();) {
      size_t n = userDefined(std::string_view(s).substr(i));
      const bool frozen = n > 0;
      if (!n) n = std::min(charLength((uint8_t)s[i]), s.size() - i);
      sym.push_back({(int)sym.size() - 1, (int)sym.size() + 1, std::string_view(s).substr(i, n), frozen});
      i += n;
    }
    if (sym.empty()) return {};
    sym.back().next = -1;

    struct Pair { float score; int left, right; size_t size; };
    auto worse = [](const Pair& a, const Pair& b) { return a.score < b.score || (a.score == b.score && a.left > b.left); };
    std::priority_queue<Pair, std::vector<Pair>, decltype(worse)> queue(worse);
    auto propose = [&](int l, int r) {
      if (l < 0 || r < 0 || sym[l].frozen || sym[r].frozen) return;
      const std::string_view t(sym[l].text.data(), sym[l].text.size() + sym[r].text.size());
      const auto it = ids_.find(t);
      if (it != ids_.end()) queue.push({pieces_[it->second].score, l, r, t.size()});
    };
    for (int i = 1; i < (int)sym.size(); i++) propose(i - 1, i);
    while (!queue.empty()) {
      const Pair p = queue.top();
      queue.pop();
      Symbol &l = sym[p.left], &r = sym[p.right];
      if (l.text.empty() || r.text.empty() || l.text.size() + r.text.size() != p.size) continue;   // outdated
      l.text = {l.text.data(), p.size};
      l.next = r.next;
      if (r.next >= 0) sym[r.next].prev = p.left;
      r.text = {};
      propose(l.prev, p.left);
      propose(p.left, l.next);
    }
    std::vector<int> out;
    for (int i = 0; i >= 0; i = sym[i].next) {
      const auto it = ids_.find(sym[i].text);
      if (it != ids_.end()) out.push_back(it->second);
      else for (uint8_t c : sym[i].text) out.push_back(byte_[c]);
    }
    return out;
  }

  // The bytes of one token. A character can be spread over several byte tokens.
  std::string decode(int id) const {
    if (id < 0 || id >= (int)pieces_.size()) return {};
    const Piece& p = pieces_[id];
    if (p.type == BYTE) return std::string(1, (char)strtol(std::string(p.text.substr(3, 2)).c_str(), nullptr, 16));
    if (p.type == CONTROL) return {};
    std::string s;
    for (size_t i = 0; i < p.text.size();) {
      if (p.text.compare(i, 3, "\u2581") == 0) s += ' ', i += 3;
      else s += p.text[i++];
    }
    return s;
  }

 private:
  enum { NORMAL = 1, UNKNOWN, CONTROL, USER_DEFINED, UNUSED, BYTE };
  struct Piece { std::string_view text; float score; int type; };

  struct Wire {   // just enough protobuf
    const uint8_t *p, *end;
    uint64_t varint() {
      uint64_t v = 0;
      for (int s = 0; s < 64; s += 7) {
        if (p >= end) break;
        const uint8_t b = *p++;
        v |= (uint64_t)(b & 127) << s;
        if (b < 128) return v;
      }
      throw std::runtime_error("tokenizer data is damaged");
    }
    std::pair<int, int> tag() { const uint64_t t = varint(); return {(int)(t >> 3), (int)(t & 7)}; }
    std::string_view bytes() {
      const uint64_t n = varint();
      return take(n);
    }
    std::string_view take(uint64_t n) {
      if (n > (uint64_t)(end - p)) throw std::runtime_error("tokenizer data is damaged");
      p += n;
      return {(const char*)p - n, (size_t)n};
    }
    void skip(int type) {
      if (type == 0) varint();
      else if (type == 1) take(8);
      else if (type == 2) bytes();
      else if (type == 5) take(4);
      else throw std::runtime_error("tokenizer data is damaged");
    }
  };

  void addPiece(std::string_view raw) {
    Wire w{(const uint8_t*)raw.data(), (const uint8_t*)raw.data() + raw.size()};
    Piece p{{}, 0, NORMAL};
    while (w.p < w.end) {
      const auto [field, type] = w.tag();
      if (field == 1 && type == 2) p.text = w.bytes();
      else if (field == 2 && type == 5) memcpy(&p.score, w.take(4).data(), 4);
      else if (field == 3 && type == 0) p.type = (int)w.varint();
      else w.skip(type);
    }
    const int id = (int)pieces_.size();
    pieces_.push_back(p);
    if (p.type == BYTE) byte_[strtol(std::string(p.text.substr(3, 2)).c_str(), nullptr, 16) & 255] = id;
    else if (p.type == NORMAL || p.type == USER_DEFINED) ids_.emplace(p.text, id);
    if (p.type == USER_DEFINED && !p.text.empty()) {
      auto& m = longest_[(uint8_t)p.text[0]];
      m = std::max(m, p.text.size());
    }
  }
  // Length of the longest user-defined piece (tags, runs of newlines) that s starts with
  size_t userDefined(std::string_view s) const {
    for (size_t n = std::min(longest_[(uint8_t)s[0]], s.size()); n; n--) {
      const auto it = ids_.find(s.substr(0, n));
      if (it != ids_.end() && pieces_[it->second].type == USER_DEFINED) return n;
    }
    return 0;
  }
  static size_t charLength(uint8_t c) { return c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4; }

  std::vector<Piece> pieces_;
  std::unordered_map<std::string_view, int> ids_;
  size_t longest_[256] = {};
  int byte_[256] = {};
};
