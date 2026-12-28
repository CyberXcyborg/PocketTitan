// Stand-in for the tokenizer: every character is a token, and every token is printed as its number.
#pragma once
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>
struct Tokenizer {
  Tokenizer(const uint8_t*, size_t) {}
  std::vector<int> encode(std::string_view text) const {
    std::vector<int> ids;
    for (uint8_t c : text) ids.push_back(300 + c);
    return ids;
  }
  std::string decode(int id) const { return std::to_string(id) + " "; }
};
