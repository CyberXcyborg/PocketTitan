// Plays chats with the real chat.h against the made-up language in engine.h. Counts accepted tokens per pass, and checks
// that the text is the one the language gives without any guessing.
//   sim [result of another version]     prints a table, with the change against the other version
//   sim fit                             finds the numbers for HARD below again
#include "chat.h"
#include <cstdio>
#include <fstream>
#include <map>

namespace {
// Measured on the phone (2026-12-25) with the chat.h of commit c239fe8: accepted tokens per pass
struct Kind { const char* name; double measured; };
const Kind KINDS[] = {{"English", 3.0}, {"German", 2.5}, {"Serbian", 1.85}, {"code, JSON", 4.5}};
// One number per kind cannot tell how the drafter fails, so there are three drafters, each fitted to the same numbers.
// A better policy has to win with all of them.
struct World { const char* name; double fade, boast; };
const World WORLDS[] = {{"honest", 1, 1}, {"fades", .9, 1}, {"boasts", 1, .6}};
const double HARD[3][4] = {{0.456, 0.690, 1.457, 0.189}, {0.372, 0.610, 1.364, 0.117}, {0.372, 0.628, 1.454, 0.129}};

struct Sum { long tokens = 0, rounds = 0, drafts = 0, guesses = 0; int wrong = 0; };

// An answer that is cut off by its limit leaves the tokens after the cut in the cache, up to 7 of them, which nobody has seen.
// The next answer then depends on the guesses. So the answers here end by themselves, after 250 tokens on average.
constexpr int LONGEST = 3500;

std::string play(Language l, int width, const std::string& prompt, Sum* sum) {
  Engine e;
  e.language = l;
  Chat c(e);
  if (width) c.width = width;
  std::string text;
  for (int turn = 0; turn < 3; turn++) {   // later turns read the cache that the guesses have left. The limit is never reached: see LONGEST
    const Stats s = c.ask(prompt + char('a' + turn), LONGEST, false, [&](const std::string& t, int) { text += t; });
    text += "| ";
    if (sum) sum->tokens += s.tokens - 1, sum->rounds += s.rounds, sum->drafts += s.drafts, sum->guesses += s.guesses;
  }
  return text;
}
// The first answer, from the language alone
std::string truth(const Language& l, const std::string& prompt) {
  uint64_t h = mix(0, 2);
  for (int id : Tokenizer(nullptr, 0).encode("<|turn>user\n" + prompt + "a<turn|>\n<|turn>model\n")) h = mix(h, id);
  std::string text;
  for (int n = 0; n < LONGEST; n++) {
    const int id = l.after(h).truth;
    if (id == 106) break;
    text += std::to_string(id) + " ", h = mix(h, id);
  }
  return text + "| ";
}
Sum measure(const Language& l, int chats, bool check) {
  Sum s;
  for (int i = 0; i < chats; i++) {
    const std::string prompt = "chat " + std::to_string(i), text = play(l, 0, prompt, &s);
    if (check) s.wrong += text.rfind(truth(l, prompt), 0) != 0 || text != play(l, 1, prompt, nullptr);
  }
  return s;
}
}  // namespace

int main(int argc, char** argv) try {
  const bool fit = argc > 1 && std::string(argv[1]) == "fit";
  std::map<std::string, std::pair<double, double>> other;   // accepted and drafts per pass
  if (argc > 1 && !fit) {
    std::ifstream f(argv[1]);
    std::string line;
    while (std::getline(f, line)) {
      double a, d;
      if (line.size() > 22 && sscanf(line.c_str() + 22, "%lf %lf", &a, &d) == 2) other[line.substr(0, 22)] = {a, d};
    }
  }
  if (!fit) printf("SIMULATION with an invented language, not the phone\n%-22s %8s %8s %8s%s\n", "drafter, text", "tok/pass", "drafts", "guesses", other.empty() ? "" : "   change of tok/pass");
  int wrong = 0;
  for (int w = 0; w < 3; w++) for (int k = 0; k < 4; k++) {
    Language l{HARD[w][k], WORLDS[w].fade, WORLDS[w].boast};
    if (fit) {
      double lo = .01, hi = 5;
      for (int i = 0; i < 16; i++) {
        l.hard = (lo + hi) / 2;
        const Sum s = measure(l, 40, false);
        ((double)s.tokens / s.rounds > KINDS[k].measured ? lo : hi) = l.hard;
      }
      printf("%s%.3f%s", k ? ", " : "{", l.hard, k == 3 ? "}\n" : "");
      continue;
    }
    const Sum s = measure(l, 40, true);
    char name[23];
    snprintf(name, sizeof name, "%-7s%-15s", WORLDS[w].name, KINDS[k].name);
    const double accepted = (double)s.tokens / s.rounds, drafts = (double)s.drafts / s.rounds;
    printf("%s %8.3f %8.2f %8.2f", name, accepted, drafts, (double)s.guesses / s.rounds);
    if (other.count(name)) printf("   %+6.1f%%   (drafter runs %+.2f)", 100 * (accepted / other[name].first - 1), drafts - other[name].second);
    puts("");
    if (s.wrong) printf("FAIL  %s: the text changed in %d of 40 chats\n", name, s.wrong);
    wrong += s.wrong;
  }
  if (!fit) puts(wrong ? "sim: FAILED, guessing changes the text" : "sim: the text is always the one without guessing");
  return wrong > 0;
} catch (const std::exception& e) { printf("FAIL  sim: %s\n", e.what()); return 1; }
