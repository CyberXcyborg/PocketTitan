// Test program for the phone (adb shell), not part of the app. With NO_GPU=1 the CPU does it all.
//   titan model recipe check ids.txt out.bin chunk   hidden states and the greedy next tokens, without GPU after every layer too
//   titan model recipe words ids.txt                 does the quick word search find the same word as the full one?
//   titan model recipe speed [passes sizes...]       ms per pass for different batch sizes
//   titan model recipe gen width worth max prompt... chat, prints the text and the speed; width and worth: see Chat, 8 0.15 in the app
//   titan model recipe same max prompt...            is the text the same without guessing and with different guess trees?
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include "chat.h"

static double ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** v) try {
  if (argc < 4) return 2;
  std::ifstream f(v[2], std::ios::binary);
  const std::string recipe((std::istreambuf_iterator<char>(f)), {}), cmd = v[3];
  double t = ms();
  Engine e(v[1], (const uint8_t*)recipe.data(), recipe.size(), pickCores(2), getenv("NO_GPU") ? "" : "shaders.cache");
  fprintf(stderr, "loaded in %.0f ms, %s\n", ms() - t, e.gpu() ? "GPU + CPU" : "CPU only");
  if (cmd == "check") {
    std::ifstream in(v[4]);
    const std::vector<int> ids{std::istream_iterator<int>(in), {}};
    const int chunk = atoi(v[6]);
    FILE* out = fopen(v[5], "wb");
    std::vector<float> trace((size_t)LAYERS * MAXT * DIM);
    e.trace = trace.data();
    for (int i = 0; i < (int)ids.size(); i += chunk) {
      const int n = std::min(chunk, (int)ids.size() - i);
      int pos[MAXT];
      uint64_t sees[MAXT];
      for (int k = 0; k < n; k++) pos[k] = i + k, sees[k] = (2ull << k) - 1;
      e.forward(&ids[i], pos, sees, n, i, 0);
      fwrite(trace.data(), 4, (size_t)LAYERS * n * DIM, out);
      fwrite(e.hidden(0), 4, (size_t)n * DIM, out);
      for (int k = 0; k < n; k++) { const int x = e.next(k); fwrite(&x, 4, 1, out); }
    }
    fclose(out);
  } else if (cmd == "words") {
    std::ifstream in(v[4]);
    const std::vector<int> ids{std::istream_iterator<int>(in), {}};
    int differ = 0;
    for (int i = 0, step = e.most(); i < (int)ids.size(); i += step) {
      const int n = std::min(step, (int)ids.size() - i);
      int pos[MAXT];
      uint64_t sees[MAXT];
      for (int k = 0; k < n; k++) pos[k] = i + k, sees[k] = (2ull << k) - 1;
      e.forward(&ids[i], pos, sees, n, i, 0);
      for (int k = 0; k < n; k++)
        if (const int quick = e.next(k), full = e.next(k, true); full != quick) differ++, printf("token %d: full %d quick %d\n", i + k, full, quick);
    }
    printf("%zu tokens, %d differ\n", ids.size(), differ);
  } else if (cmd == "speed") {
    std::vector<int> sizes{1, 2, 4, 6, 8, 12, 16, 32};
    const int passes = argc > 4 ? atoi(v[4]) : 9;
    if (argc > 5) sizes.assign(argc - 5, 0), std::transform(v + 5, v + argc, sizes.begin(), atoi);
    std::erase_if(sizes, [&](int T) { return T > e.most(); });
    std::vector<std::vector<double>> d(sizes.size());
    Tokenizer tok(e.tokenizer().first, e.tokenizer().second);
    const std::vector<int> text = tok.encode("<|turn>user\nWhy is the sea salty, and why are rivers not?<turn|>\n<|turn>model\nThe sea is salty because rain slowly "
        "dissolves minerals from rocks on land. Rivers carry these minerals, mostly sodium and chloride, down to the ocean. The water evaporates and falls as rain again, but "
        "the salt stays behind. Over hundreds of millions of years it has built up to about 35 grams per litre. Rivers contain salt too, but far too little to taste, because "
        "they are refilled with fresh rain all the time. Hot springs on the sea floor add more minerals, and some salt leaves the water again when shallow seas dry out.");
    int all[CTX];
    uint64_t chain[MAXT];
    for (int i = 0; i < CTX; i++) all[i] = i;
    for (int i = 0; i < MAXT; i++) chain[i] = (2ull << i) - 1;
    for (int i = 0; i < 96; i += 16) e.forward(&text[i], all + i, chain, 16, i, 16);
    for (int i = 0; i < passes; i++)   // interleaved, so that every size runs at the same temperature
      for (size_t k = 0; k < sizes.size(); k++) {
        const int T = sizes[k];
        t = ms(), e.forward(&text[96], all + 96, chain, T, 96, 0);
        for (int j = 0; j < (T + 1) / 2; j++) e.next(j);   // about as many as get accepted
        d[k].push_back(ms() - t);
      }
    for (size_t k = 0; k < sizes.size(); k++) {
      std::sort(d[k].begin(), d[k].end());
      printf("%2d tokens  best %.1f ms  median %.1f ms\n", sizes[k], d[k][0], d[k][passes / 2]);
    }
    std::vector<float> h(DIM, 0.1f), s(MAXT * DIM);
    Guess g[MAXT * TOPK];
    const float* hs[4] = {h.data(), h.data(), h.data(), h.data()};
    const int ids[4] = {1000, 1001, 1002, 1003};
    for (int T : {1, 2, 4}) {
      std::vector<double> d;
      for (int i = 0; i < 40; i++) t = ms(), e.draft(ids, hs, T, 96, g, s.data()), d.push_back(ms() - t);
      std::sort(d.begin(), d.end());
      printf("draft %d  best %.2f ms  median %.2f ms\n", T, d[0], d[20]);
    }
  } else if (cmd == "same") {
    Chat c(e);
    for (int i = 5; i < argc; i++) {
      std::string text[4];
      for (int k = 0; k < 4; k++) {
        c.width = "\x1\x8\x5\xc"[k], c.batch = k == 2 ? 1 : 3, c.worth = k == 3 ? 0.02f : 0.1f;
        c.reset();
        c.ask(v[i], atoi(v[4]), false, [&](const std::string& t, int) { text[k] += t; });
      }
      printf("%s  %zu bytes: %.60s\n", text[1] == text[0] && text[2] == text[0] && text[3] == text[0] ? "same" : "DIFFERENT", text[0].size(), v[i]);
      fflush(stdout);
      for (int k = 1; k < 4; k++) if (text[k] != text[0]) printf("--- plain\n%s\n--- variant %d\n%s\n", text[0].c_str(), k, text[k].c_str());
    }
  } else if (cmd == "gen") {
    Chat c(e);
    c.width = atoi(v[4]), c.worth = atof(v[5]);
    for (int i = 7; i < argc; i++) {
      c.reset();
      const Stats s = c.ask(v[i], atoi(v[6]), false, [](const std::string& t, int) { fputs(t.c_str(), stdout); });
      printf("\n#### %.1f tok/s  first %.2f s  tokens %d  rounds %d (%.2f each)  drafts %d  guesses %d  draft %.1f ms  verify %.1f ms per round\n", (s.tokens - 1) / s.decode, s.first,
             s.tokens, s.rounds, (s.tokens - 1.0) / s.rounds, s.drafts, s.guesses, 1e3 * s.draft / s.rounds, 1e3 * s.verify / s.rounds);
    }
  }
} catch (const std::exception& e) {
  fprintf(stderr, "error: %s\n", e.what());
  return 1;
}
