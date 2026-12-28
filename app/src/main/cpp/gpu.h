// Runs the layers of the big model on the phone's GPU (Vulkan), all in one job that never waits for the CPU.
//
// Both sides use one copy of the weights: the CPU packs them into memory that the GPU can read as well, and the shaders
// understand the CPU's layout. The cache is shared too, because the drafter on the CPU reads it. The integer sums are the
// same as on the CPU, so a token gets the same result in every batch.
#pragma once
#include <atomic>
#include <functional>
#include <vulkan/vulkan.h>
#include <cstdint>
#include <iterator>
#include <map>
#include <memory>
#include <string>
#include <vector>

struct Layer;
struct FC;

class Gpu {
 public:
  static constexpr int MAXT = 16;   // most tokens in one pass; they are filled up to the next of these numbers
  static constexpr int SIZES[] = {8, 12, MAXT}, JOBS = std::size(SIZES);
  static constexpr int LAST = 6;   // layers that are left when run() calls soon()
  struct Shared { uint8_t* p = nullptr; size_t n = 0; VkBuffer b = nullptr; VkDeviceMemory m = nullptr; };
  struct Input { int T, base; const int* pos; const uint64_t* sees; int from; };   // from: first token that needs words
  struct Model {
    const std::vector<Layer>& layers;
    const FC &pproj, &first;
    const std::vector<float> &pnorm, &fnorm;
    float embScale, pleMul, pleMix;
    std::vector<size_t> keys, values;   // where each cache starts, in bytes from cache.p
  };

  // Throws if the phone's GPU cannot do this. compiled: file for the compiled shaders, so that only the first start is slow.
  Gpu(size_t weightBytes, size_t cacheBytes, const std::string& compiled);
  ~Gpu();
  Gpu(const Gpu&) = delete;

  Shared weights, cache;
  void compile();                   // slow, and may run on another thread until prepare()
  void prepare(const Model& m);     // call once the layers are complete

  // Inputs of the next pass for token t: its table row (Engine::Row) and its rotations
  uint8_t* row(int t) { return state_.p + ROWS + (size_t)t * ROW; }
  float* rot(int t) { return (float*)(state_.p + ROT) + (size_t)t * 768; }
  // Results: final states, and for tokens from `from` on how good each group of 8 words can still get, with a summary of
  // the best in each GROUPS groups
  static constexpr int GROUPS = 32;
  const float* hidden(int t) const { return (float*)(state_.p + HIDDEN) + (size_t)t * 2560; }
  const float* rank(int t) const { return (float*)(state_.p + RANK) + (size_t)t * 32768; }
  const float* tops(int t) const { return (float*)(state_.p + TOPS) + (size_t)t * 32768 / GROUPS; }
  void run(const Input& in, const std::function<bool()>& soon);   // soon: called shortly before the end; yes = wait for it awake
  void fill();   // some 20 ms of work for nothing, at most once per run(); see Engine::forward()
  std::atomic<bool> drawing{false};   // the screen moves now: let the phone draw between the pieces of a pass
  double seconds = 0;  // GPU time of the last pass

 private:
  // The state buffer: places in bytes. Everything the shaders read as packed input is in the first 2 MB.
  static constexpr uint32_t ROW = 3500;
  enum : uint32_t { PASS = 0, ARGS = 256, IN = 1024, WIDE = IN + MAXT * 2560, EMB = WIDE + MAXT * 10240, HEAD = EMB + MAXT * 2560, QUERY = HEAD + MAXT * 960,
    WEIGHT = QUERY + 8 * 2 * MAXT * 512, OUT = WEIGHT + 8 * 2 * MAXT * 4096, PJ = OUT + MAXT * 6144, STEPS = PJ + MAXT * 256, ROT = STEPS + 1024, ROWS = ROT + MAXT * 768 * 4,
    X = ROWS + MAXT * ROW, PLES = X + MAXT * 2560 * 4, HIDDEN = PLES + MAXT * 256 * 4, SLACK = HIDDEN + MAXT * 2560 * 4, SCORE = SLACK + MAXT * 4, RANK = SCORE + 8 * MAXT * 4096 * 4,
    TOPS = RANK + MAXT * 32768 * 4, STATE = TOPS + MAXT * 32768 / GROUPS * 4 };
  static_assert(OUT <= 2 << 20);

  Shared share(size_t bytes);
  VkPipeline pipeline(const std::string& name, std::vector<uint32_t> spec = {});
  void record(std::vector<VkCommandBuffer>& job, int T, const Model& m, int size);
  void wait(VkFence f, bool awake = false);

  VkInstance instance_ = nullptr;
  VkPhysicalDevice phone_ = nullptr;
  VkDevice dev_ = nullptr;
  VkQueue queue_ = nullptr;
  VkCommandPool pool_ = nullptr;
  VkDescriptorSetLayout setLayout_ = nullptr;
  VkDescriptorPool sets_ = nullptr;
  VkDescriptorSet set_ = nullptr;
  VkPipelineLayout layout_ = nullptr;
  VkPipelineCache compiled_ = nullptr;
  std::string compiledFile_;
  size_t compiledSize_ = 0;
  std::vector<VkFence> done_;   // one for each piece
  VkQueryPool times_ = nullptr;
  float tick_ = 1;
  int timed_ = -1;   // the job that took `seconds`, -1 = none yet, or one in pieces
  std::map<std::pair<std::string, std::vector<uint32_t>>, VkPipeline> pipelines_;
  std::vector<VkCommandBuffer> whole_[JOBS], pieces_[JOBS], fill_;
  Shared state_, consts_;
};
