#include "gpu.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <thread>
#include "engine.h"

namespace {
struct Code { const char* name; std::vector<uint32_t> words; };
const Code CODES[] = {
#include "shaders.inc"
};
void ok(VkResult r, const char* what) { if (r != VK_SUCCESS) throw std::runtime_error(std::string("GPU: ") + what + " failed (" + std::to_string(r) + ")"); }
}  // namespace

Gpu::Gpu(size_t weightBytes, size_t cacheBytes, const std::string& compiled) : compiledFile_(compiled) {
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo ii{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ii.pApplicationInfo = &app;
  ok(vkCreateInstance(&ii, nullptr, &instance_), "start");
  uint32_t n = 1;
  vkEnumeratePhysicalDevices(instance_, &n, &phone_);
  if (!n) throw std::runtime_error("no GPU");
  VkPhysicalDeviceVulkan13Properties p13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
  VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &p13};
  vkGetPhysicalDeviceProperties2(phone_, &props);
  const auto& lim = props.properties.limits;
  tick_ = lim.timestampPeriod;
  if (props.properties.apiVersion < VK_API_VERSION_1_3 || p13.minSubgroupSize > 32 || p13.maxSubgroupSize < 32 || lim.maxUniformBufferRange < STATE || lim.maxStorageBufferRange < weightBytes || lim.maxComputeSharedMemorySize < 32768)
    throw std::runtime_error("GPU not supported");
  VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
  f13.subgroupSizeControl = f13.computeFullSubgroups = f13.shaderIntegerDotProduct = VK_TRUE;
  VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
  f12.storageBuffer8BitAccess = f12.shaderInt8 = f12.hostQueryReset = VK_TRUE;
  const float priority = 1;
  VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qi.queueCount = 1, qi.pQueuePriorities = &priority;
  VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f12};
  di.queueCreateInfoCount = 1, di.pQueueCreateInfos = &qi;
  ok(vkCreateDevice(phone_, &di, nullptr, &dev_), "device");
  vkGetDeviceQueue(dev_, 0, 0, &queue_);

  weights = share(weightBytes), cache = share(cacheBytes), state_ = share(STATE);
  memset(cache.p, 0, cache.n), memset(state_.p, 0, state_.n);

  VkDescriptorSetLayoutBinding b[5];
  for (uint32_t i = 0; i < 5; i++) b[i] = {i, i == 2 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  VkDescriptorSetLayoutCreateInfo sl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  sl.bindingCount = 5, sl.pBindings = b;
  ok(vkCreateDescriptorSetLayout(dev_, &sl, nullptr, &setLayout_), "layout");
  const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, 64};
  VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pl.setLayoutCount = 1, pl.pSetLayouts = &setLayout_, pl.pushConstantRangeCount = 1, pl.pPushConstantRanges = &push;
  ok(vkCreatePipelineLayout(dev_, &pl, nullptr, &layout_), "layout");
  const VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4}, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1}};
  VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dp.maxSets = 1, dp.poolSizeCount = 2, dp.pPoolSizes = sizes;
  ok(vkCreateDescriptorPool(dev_, &dp, nullptr, &sets_), "descriptors");
  VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  da.descriptorPool = sets_, da.descriptorSetCount = 1, da.pSetLayouts = &setLayout_;
  ok(vkAllocateDescriptorSets(dev_, &da, &set_), "descriptors");
  VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  ok(vkCreateCommandPool(dev_, &cp, nullptr, &pool_), "commands");
  VkQueryPoolCreateInfo qp{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  qp.queryType = VK_QUERY_TYPE_TIMESTAMP, qp.queryCount = 2;
  ok(vkCreateQueryPool(dev_, &qp, nullptr, &times_), "timer");
  std::ifstream old(compiledFile_, std::ios::binary);
  const std::string known((std::istreambuf_iterator<char>(old)), {});   // the driver checks whether it is its own
  VkPipelineCacheCreateInfo pc{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
  pc.initialDataSize = compiledSize_ = known.size(), pc.pInitialData = known.data();
  ok(vkCreatePipelineCache(dev_, &pc, nullptr, &compiled_), "cache");
}

Gpu::~Gpu() {
  if (dev_) {
    vkDeviceWaitIdle(dev_);
    for (auto& [k, p] : pipelines_) vkDestroyPipeline(dev_, p, nullptr);
    vkDestroyPipelineCache(dev_, compiled_, nullptr);
    vkDestroyQueryPool(dev_, times_, nullptr);
    for (VkFence f : done_) vkDestroyFence(dev_, f, nullptr);
    vkDestroyCommandPool(dev_, pool_, nullptr);
    vkDestroyDescriptorPool(dev_, sets_, nullptr);
    vkDestroyPipelineLayout(dev_, layout_, nullptr);
    vkDestroyDescriptorSetLayout(dev_, setLayout_, nullptr);
    for (Shared* s : {&weights, &cache, &state_, &consts_}) vkDestroyBuffer(dev_, s->b, nullptr), vkFreeMemory(dev_, s->m, nullptr);
    vkDestroyDevice(dev_, nullptr);
  }
  if (instance_) vkDestroyInstance(instance_, nullptr);
}

// Memory for both sides: cached by the CPU, and seen by the GPU without any flushing
Gpu::Shared Gpu::share(size_t bytes) {
  Shared s;
  s.n = bytes;
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.size = bytes, bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
  ok(vkCreateBuffer(dev_, &bi, nullptr, &s.b), "buffer");
  VkMemoryRequirements r;
  vkGetBufferMemoryRequirements(dev_, s.b, &r);
  VkPhysicalDeviceMemoryProperties mp;
  vkGetPhysicalDeviceMemoryProperties(phone_, &mp);
  const uint32_t want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
  uint32_t type = 0;
  while (type < mp.memoryTypeCount && !((r.memoryTypeBits >> type & 1) && (mp.memoryTypes[type].propertyFlags & want) == want)) type++;
  if (type == mp.memoryTypeCount) throw std::runtime_error("GPU: no shared memory");
  VkMemoryAllocateInfo mi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  mi.allocationSize = r.size, mi.memoryTypeIndex = type;
  ok(vkAllocateMemory(dev_, &mi, nullptr, &s.m), "memory");
  ok(vkBindBufferMemory(dev_, s.b, s.m, 0), "memory");
  ok(vkMapMemory(dev_, s.m, 0, VK_WHOLE_SIZE, 0, (void**)&s.p), "memory");
  return s;
}

VkPipeline Gpu::pipeline(const std::string& name, std::vector<uint32_t> spec) {
  VkPipeline& p = pipelines_[{name, spec}];
  if (p) return p;
  const Code* code = std::find_if(std::begin(CODES), std::end(CODES), [&](const Code& c) { return c.name == name; });
  if (code == std::end(CODES)) throw std::runtime_error("no shader " + name);
  VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  mi.codeSize = code->words.size() * 4, mi.pCode = code->words.data();
  VkShaderModule m;
  ok(vkCreateShaderModule(dev_, &mi, nullptr, &m), "shader");
  std::vector<VkSpecializationMapEntry> entries;
  for (uint32_t i = 0; i < spec.size(); i++) entries.push_back({i, 4 * i, 4});
  const VkSpecializationInfo si{(uint32_t)entries.size(), entries.data(), 4 * spec.size(), spec.data()};
  VkPipelineShaderStageRequiredSubgroupSizeCreateInfo size{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
  size.requiredSubgroupSize = 32;
  VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &size, VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT, VK_SHADER_STAGE_COMPUTE_BIT, m, "main", &si};
  ci.layout = layout_;
  const VkResult r = vkCreateComputePipelines(dev_, compiled_, 1, &ci, nullptr, &p);
  vkDestroyShaderModule(dev_, m, nullptr);
  ok(r, name.c_str());
  return p;
}

// Compiles everything record() will ask for. Takes a while, so it runs next to the loading of the weights.
void Gpu::compile() {
  pipeline("start", {}), pipeline("keep", {0}), pipeline("keep", {1}), pipeline("query", {}), pipeline("ple", {}), pipeline("soft", {}), pipeline("final", {}), pipeline("first", {});
  for (const std::vector<uint32_t>& s : {std::vector<uint32_t>{0, 1}, {1, 1}, {1, 2}, {1, 0}}) pipeline("add", s);
  for (int i = 0; i < JOBS; i++) {
    const std::string sized = "_" + std::to_string(SIZES[i]);
    for (const char* s : {"scores", "values", "gates"}) pipeline(s + sized, {});
    pipeline("rows4" + sized, {2, 64}), pipeline("rows4" + sized, {4, 128}), pipeline("rows8" + sized, {8, 256}), pipeline("rows8" + sized, {1, 32}), pipeline("gated" + sized, {8, 256});
  }
  size_t n = 0;
  if (compiledFile_.empty() || vkGetPipelineCacheData(dev_, compiled_, &n, nullptr) != VK_SUCCESS || n == compiledSize_) return;
  std::string data(n, 0);
  if (vkGetPipelineCacheData(dev_, compiled_, &n, data.data()) != VK_SUCCESS) return;
  const std::string part = compiledFile_ + ".part";   // never leaves half a file behind
  if (std::ofstream(part, std::ios::binary).write(data.data(), n).flush()) rename(part.c_str(), compiledFile_.c_str());
}

void Gpu::prepare(const Model& m) {
  size_t floats = m.pproj.rows + 2 * m.first.rows + m.pnorm.size() + m.fnorm.size();
  for (const Layer& L : m.layers) floats += L.pre.size() + L.qn.size() + L.kn.size() + L.vn.size() + L.post.size() + L.preff.size() + L.postff.size() + L.pn.size() + 512 + L.q.rows + L.k.rows + L.v.rows + L.o.rows + L.g1.rows + L.g2.rows + L.down.rows + L.pg.rows + L.pp.rows;
  consts_ = share(4 * floats);
  const VkBuffer buffers[] = {weights.b, consts_.b, state_.b, state_.b, cache.b};
  VkDescriptorBufferInfo bi[5];
  VkWriteDescriptorSet w[5];
  for (uint32_t i = 0; i < 5; i++) {
    bi[i] = {buffers[i], 0, VK_WHOLE_SIZE};
    w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set_, i, 0, 1, i == 2 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[i], nullptr};
  }
  vkUpdateDescriptorSets(dev_, 5, w, 0, nullptr);
  for (int i = 0; i < JOBS; i++) record(whole_[i], SIZES[i], m, (int)m.layers.size() - LAST), record(pieces_[i], SIZES[i], m, 3);
  record(fill_, 0, m, 1);
  done_.resize(pieces_[0].size());
  VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  for (VkFence& f : done_) ok(vkCreateFence(dev_, &fi, nullptr, &f), "fence");
}

// The commands of a pass over T tokens, in pieces of so many layers
void Gpu::record(std::vector<VkCommandBuffer>& job, int T, const Model& m, int size) {
  const std::vector<Layer>& layers = m.layers;
  VkCommandBuffer c;
  auto piece = [&] {
    if (!job.empty()) ok(vkEndCommandBuffer(c), "commands");
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = pool_, ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, ai.commandBufferCount = 1;
    ok(vkAllocateCommandBuffers(dev_, &ai, &c), "commands");
    job.push_back(c);
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    ok(vkBeginCommandBuffer(c, &begin), "commands");
    vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 1, &set_, 0, nullptr);
  };
  piece();
  vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, times_, 0);

  float* table = (float*)consts_.p;
  uint32_t used = 0;
  auto keep = [&](const float* v, size_t n) { memcpy(table + used, v, 4 * n); return (used += n) - (uint32_t)n; };   // every job writes the same values
  auto keepAll = [&](const std::vector<float>& v) { return keep(v.data(), v.size()); };
  auto shader = [&](const std::string& name, std::vector<uint32_t> spec, auto push) {
    static_assert(sizeof push <= 64);
    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline(name, spec));
    vkCmdPushConstants(c, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, &push);
  };
  auto dispatch = [&](uint32_t x, uint32_t y = 1) { vkCmdDispatch(c, x, y, 1); };
  auto finish = [&](bool last = false) {   // everything before this is done and visible to everything after it
    const VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VkAccessFlags(last ? VK_ACCESS_HOST_READ_BIT : VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_UNIFORM_READ_BIT)};
    vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, last ? VK_PIPELINE_STAGE_HOST_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
  };
  const std::string sized = "_" + std::to_string(T);
  auto at = [&](const FC& f) { return uint32_t((f.w - weights.p) / (f.wide ? 16 : 8)); };
  struct Rows { uint32_t w, blocks, x, mul, y, stride, table, ple; float mix; };
  auto rows = [&](const FC& f, uint32_t parts, uint32_t x, uint32_t y, uint32_t stride) {
    shader((f.wide ? "rows4" : "rows8") + sized, {parts, 32 * parts}, Rows{at(f), uint32_t(f.cols / 8), x / 16, keepAll(f.mul), y / 4, stride / 4, 0, 0, 0});
    dispatch(f.rows / (f.wide ? 128 : 32));
  };
  struct Add { uint32_t x, y, gain; float scale, skip; uint32_t q, qgain; float qscale; uint32_t T; };
  auto add = [&](const std::vector<float>* gain, float scale, float skip, uint32_t out, const std::vector<float>* qgain, float qscale) {
    const uint32_t g = gain ? keepAll(*gain) : 0, qg = qgain ? keepAll(*qgain) : 0;
    shader("add", {gain ? 1u : 0u, out}, Add{X / 4, OUT / 4, g, scale, skip, IN / 4, qg, qscale, (uint32_t)T});
    dispatch(T);
    finish();
  };

  struct First { uint32_t w, x, mul, spread, slack, y, tops, group; };
  const uint32_t mul1 = keepAll(m.first.mul), spread = keepAll(m.first.spread);
  if (!T) {   // the job for fill(): word searches, about 6 ms each at 500 MHz, with results that nobody reads
    shader("first", {}, First{at(m.first) / 2, HEAD / 16, mul1, spread, SLACK / 4, SCORE / 4, SCORE / 4 + 8 * 32768, 0});
    for (int i = 0; i < 4; i++) dispatch(512), finish();
    ok(vkEndCommandBuffer(c), "commands");
    return;
  }
  const int count = (int)layers.size();
  const uint32_t pmul = keepAll(m.pproj.mul), pnorm = keepAll(m.pnorm);
  struct Start { uint32_t rows, x, y, T; float scale, qscale; };
  shader("start", {}, Start{ROWS / 4, X / 4, EMB / 4, (uint32_t)T, m.embScale, 1 / m.pproj.sIn}), dispatch(T);
  finish();
  add(nullptr, 0, 1, 1, &layers[0].pre, 1 / layers[0].q.sIn);
  for (int n = 0; n < count; n++) {
    if (n && n % size == 0) piece();
    const Layer& L = layers[n];
    const uint32_t hd = L.hd, global = hd == 512, nq = L.q.rows, nk = L.own ? L.k.rows : 0, stride = nq + 2 * nk, rot = ROT / 4 + (global ? 256 : 0);
    rows(L.q, 2, IN, OUT, stride);
    if (L.own) rows(L.k, 2, IN, OUT + nq, stride), rows(L.v, 2, IN, OUT + nq + nk, stride);
    finish();
    struct Keep { uint32_t src, stride, gain, rot, dst, hd; float scale, inverse; };
    if (L.own) {
      shader("keep", {0}, Keep{(OUT + nq) / 4, stride / 4, keepAll(L.kn), rot, (uint32_t)m.keys[L.kv], hd, L.k.sOut, 1 / L.ks}), dispatch(T, 2);
      shader("keep", {1}, Keep{(OUT + nq + nk) / 4, stride / 4, keepAll(L.vn), rot, (uint32_t)m.values[L.kv], hd, L.v.sOut, 1 / L.vs}), dispatch(T, 2);
    }
    struct Query { uint32_t src, stride, gain, rot, dst, steps, hd, T; float scale, keyScale; };
    shader("query", {}, Query{OUT / 4, stride / 4, keepAll(L.qn), rot, QUERY / 4, STEPS / 4, hd, (uint32_t)T, L.q.sOut, L.ks}), dispatch(T, 8);
    finish();
    struct Attend { uint32_t from, x, steps, y, hd, global; };
    shader("scores" + sized, {}, Attend{uint32_t(m.keys[L.kv] / 8), QUERY / 16, STEPS / 4, SCORE / 4, hd, global});
    vkCmdDispatchIndirect(c, state_.b, ARGS + 16 * global);
    // The next two have nothing to do with attention, but it leaves the RAM idle
    shader("rows8" + sized, {8, 256}, Rows{at(m.pproj) + uint32_t(n * 256 * m.pproj.cols / 8), uint32_t(m.pproj.cols / 8), EMB / 16, pmul + n * 256, PJ / 4, 64, 0, 0, 0}), dispatch(8);
    finish();
    struct Ple { uint32_t y, gain, rows, layer, to; float scale, tableScale; };
    shader("ple", {}, Ple{PJ / 4, pnorm, ROWS / 4, (uint32_t)n, PLES / 4, m.pproj.sOut, m.pleMul}), dispatch(T);
    struct Soft { uint32_t x, y, steps, global, T; float scale; };
    shader("soft", {}, Soft{SCORE / 4, WEIGHT / 4, STEPS / 4 + 128, global, (uint32_t)T, L.vs / L.o.sIn}), dispatch(T, 8);
    finish();
    shader("values" + sized, {}, Attend{uint32_t(m.values[L.kv] / 8), WEIGHT / 16, STEPS / 4 + 128, WIDE / 4, hd, global}), dispatch(hd / 64, 8);
    finish();
    rows(L.o, 2, WIDE, OUT, 2560);
    finish();
    add(&L.post, L.o.sOut, 1, 1, &L.preff, 1 / L.g1.sIn);
    struct Gates { uint32_t w, blocks, x, mul1, mul2, table, y, down; };
    const uint32_t m1 = keepAll(L.g1.mul), m2 = keepAll(L.g2.mul), gate = keep(L.gate, 256);
    shader("gates" + sized, {}, Gates{at(L.g1), uint32_t(L.g1.cols / 8), IN / 16, m1, m2, gate, WIDE / 4, uint32_t(L.down.cols / 8)});
    dispatch(L.g1.rows / 64);
    finish();
    rows(L.down, 4, WIDE, OUT, 2560);
    finish();
    add(&L.postff, L.down.sOut, 1, 2, nullptr, 1 / L.pg.sIn);
    const uint32_t mul = keepAll(L.pg.mul), pleGate = keep(L.pleGate, 256);
    shader("gated" + sized, {8, 256}, Rows{at(L.pg), uint32_t(L.pg.cols / 8), IN / 16, mul, WIDE / 4, 0, pleGate, PLES / 4, m.pleMix});
    dispatch(L.pg.rows / 32);
    finish();
    rows(L.pp, 1, WIDE, OUT, 2560);
    finish();
    const Layer* next = n + 1 < count ? &layers[n + 1] : nullptr;
    add(&L.pn, L.pp.sOut, L.skip, next ? 1 : 0, next ? &next->pre : nullptr, next ? 1 / next->q.sIn : 0);
  }
  struct Final { uint32_t x, hidden, gain, y, slack; float sigmas; };
  shader("final", {}, Final{X / 4, HIDDEN / 4, keepAll(m.fnorm), HEAD / 4, SLACK / 4, SIGMAS}), dispatch(T);
  finish();
  for (uint32_t g = 0; g < (uint32_t)(T + 7) / 8; g++) {
    shader("first", {}, First{at(m.first) / 2, HEAD / 16, mul1, spread, SLACK / 4, RANK / 4, TOPS / 4, g});
    vkCmdDispatchIndirect(c, state_.b, ARGS + 32 + 16 * g);
  }
  finish(true);
  vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, times_, 1);
  ok(vkEndCommandBuffer(c), "commands");
  if (4 * (size_t)used > consts_.n) throw std::runtime_error("GPU: constants do not fit");
}

void Gpu::run(const Input& in, const std::function<bool()>& soon) {
  int job = 0;
  while (SIZES[job] < in.T) job++;
  const int T = SIZES[job];
  if (in.base + T > CTX) throw std::runtime_error("batch does not fit");   // the job writes all T slots
  uint32_t* p = (uint32_t*)(state_.p + PASS);
  const int end = (in.base + T + 7) / 8 * 8, first = std::max(0, *std::min_element(in.pos, in.pos + in.T) - WINDOW + 1) / 8 * 8;
  p[0] = in.base, p[4] = first, p[5] = 0, p[6] = end - first, p[7] = end;
  for (int t = 0; t < MAXT; t++) p[8 + t] = t < in.T ? in.pos[t] : in.base, p[24 + t] = t < in.T ? (uint32_t)in.sees[t] : 1u << t;
  for (int g = 0; g < 2; g++) {
    const uint32_t groups[3] = {(p[6 + g] + 63) / 64, 8, 1};
    memcpy(state_.p + ARGS + 16 * g, groups, sizeof groups);
  }
  for (uint32_t g = 0; g < 2; g++) {   // word search only for groups of 8 tokens where someone needs it
    const uint32_t groups[3] = {in.from < in.T && in.from < 8 * ((int)g + 1) && in.T > 8 * (int)g ? 32768u / 64 : 0, 1, 1};
    memcpy(state_.p + ARGS + 32 + 16 * g, groups, sizeof groups);
  }
  for (int t = in.T; t < T; t++) memset(row(t), 0, ROW);
  vkResetQueryPool(dev_, times_, 0, 2);
  // The phone can only draw between two pieces. Pieces make the engine about 4% slower, so they are for a moving screen.
  const bool whole = !drawing;   // read once, another thread changes it
  const std::vector<VkCommandBuffer>& pieces = whole ? whole_[job] : pieces_[job];
  const uint32_t n = pieces.size();
  for (uint32_t i = 0; i < n; i++) {
    if (i >= 2) wait(done_[i - 2]);   // two at a time: enough to keep the GPU busy, and the phone's drawing gets in quickly
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1, si.pCommandBuffers = &pieces[i];
    ok(vkQueueSubmit(queue_, 1, &si, done_[i]), "submit");
  }
  wait(done_[n - 2]);
  // The last piece is some 17% of a pass: 10.7 ms on a cool phone, but 27 on a hot one. The CPU needs only the 10.7 to get
  // ready, so it sleeps through the rest. How long that is, the last pass tells if it ran the same commands. Not with the
  // timeout of vkWaitForFences: many Linux graphics drivers count that in ticks of some ms and come back late (not measured on this phone).
  if (const double extra = std::min(0.17 * seconds - 0.0107, 5.); whole && timed_ == job && extra > 0) {
    using namespace std::chrono;
    const auto end = steady_clock::now() + nanoseconds(int64_t(extra * 1e9));
    for (auto t = end; (t = steady_clock::now()) < end && vkGetFenceStatus(dev_, done_[n - 1]) == VK_NOT_READY;)
      std::this_thread::sleep_until(std::min(end, t + 1ms));
  }
  wait(done_[n - 1], soon());
  vkResetFences(dev_, n, done_.data());
  uint64_t t[2] = {};
  if (vkGetQueryPoolResults(dev_, times_, 0, 2, sizeof t, t, 8, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
    seconds = (t[1] - t[0]) * tick_ * 1e-9, timed_ = whole ? job : -1;
}

void Gpu::wait(VkFence f, bool awake) {
  if (awake) while (vkGetFenceStatus(dev_, f) == VK_NOT_READY) asm volatile("wfe" ::: "memory");   // woken at least every 0.1 ms
  ok(vkWaitForFences(dev_, 1, &f, VK_TRUE, 5'000'000'000), "pass");
}

void Gpu::fill() {
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.commandBufferCount = 1, si.pCommandBuffers = fill_.data();
  ok(vkQueueSubmit(queue_, 1, &si, nullptr), "submit");
}
