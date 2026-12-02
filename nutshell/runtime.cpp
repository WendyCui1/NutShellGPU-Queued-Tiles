#include "runtime.hpp"
#include <filesystem>
#include <limits>
namespace nut {
Runtime::Runtime(const RuntimeOptions &options) : options_(options) {
  if (options_.cycle) {
    if (!options_.cycle_budget ||
        !std::filesystem::is_regular_file(options_.config))
      throw std::runtime_error("CycleSim requires a config and positive budget");
    cycle_ = std::make_unique<ntisa::CycleSim>();
    cycle_->cfg.load_ini(options_.config);
    cycle_->func.cfg = cycle_->cfg;
    cycle_->init();
    sim_ = &cycle_->func;
  } else {
    if (!options_.config.empty())
      throw std::runtime_error("timing config requires CycleSim");
    functional_ = std::make_unique<ntisa::FuncSim>();
    sim_ = functional_.get();
    sim_->init();
  }
  sim_->enable_trace(false);
  sim_->enable_snaps(false);
}
void Runtime::range(uint32_t addr, size_t bytes) const {
  auto it = allocated_.find(addr);
  if (it == allocated_.end() || bytes > it->second)
    throw std::runtime_error("NutShell buffer range violation");
}
uint32_t Runtime::buffer(size_t bytes) {
  if (!bytes || bytes > 512 * 1024 * 1024)
    throw std::runtime_error("invalid NutShell buffer size");
  uint64_t a = sim_->malloc(bytes);
  if (a > UINT32_MAX || bytes > uint64_t(UINT32_MAX) - a + 1)
    throw std::runtime_error("NutShell address exceeds U32");
  allocated_[uint32_t(a)] = bytes;
  return uint32_t(a);
}
std::vector<float> Runtime::download(uint32_t addr, size_t count) {
  range(addr, count * 4);
  std::vector<float> v(count);
  sim_->memcpy_d2h(v.data(), addr, count * 4);
  return v;
}
int Runtime::add(const Program &p) {
  if (p.words.empty() || p.regs > 255 || p.param_bytes > 4096)
    throw std::runtime_error("invalid native program");
  KernelInfo k{};
  k.name = p.name;
  k.code_size = p.words.size() * 8;
  k.regs_u32 = p.regs;
  k.param_size = p.param_bytes;
  int id = sim_->modules.size();
  sim_->load_code(p.words, k);
  params_.push_back(p.param_bytes);
  names_.push_back(p.name);
  return id;
}
void Runtime::run(int id, const std::vector<uint32_t> &args,
                  std::array<unsigned, 3> g, std::array<unsigned, 3> b) {
  if (id < 0 || size_t(id) >= params_.size() ||
      args.size() * 4 != size_t(params_[id]))
    throw std::runtime_error("native program/parameter mismatch");
  uint64_t threads = 1;
  for (auto n : b) {
    if (!n || n > 1024)
      throw std::runtime_error("invalid block");
    threads *= n;
  }
  if (threads > 1024)
    throw std::runtime_error("invalid block");
  for (auto n : g)
    if (!n)
      throw std::runtime_error("invalid grid");
  std::vector<uint8_t> p;
  for (uint32_t v : args)
    for (int i = 0; i < 4; ++i)
      p.push_back(uint8_t(v >> (i * 8)));
  if (!sim_->launch(0, g[0], g[1], g[2], b[0], b[1], b[2], 0, p, id))
    throw std::runtime_error("NTAS1 launch failed: " + sim_->error.msg);
  auto before = sim_->inst_count;
  auto cycles_before = cycle_ ? cycle_->stats.total_cycles : 0;
  int err = cycle_ ? cycle_->run(options_.cycle_budget) : (options_.tile ? sim_->sync_disjoint_tiles() : sim_->sync());
  auto executed = sim_->inst_count - before;
  instructions_ += executed;
  if (err || sim_->has_error() || !sim_->is_done() ||
      sim_->completed_ctas != sim_->total_ctas ||
      sim_->next_cta != sim_->total_ctas)
    throw std::runtime_error("NTAS1 execution incomplete/error (including cycle budget): " + sim_->error.msg);
  for (const auto &sm : sim_->nsms)
    if (sm.cur_ctas || sm.cur_warps || sm.cur_regs || sm.cur_smem)
      throw std::runtime_error("NTAS1 resources not retired");
  if (cycle_ && cycle_->stats.unsupported_timing_ops)
    throw std::runtime_error("unsupported timing operation");
  completed_ctas_ += sim_->completed_ctas;
  launches_.push_back({id,g,b,executed,cycle_ ? cycle_->stats.total_cycles-cycles_before : 0,
                       sim_->total_ctas,sim_->completed_ctas});
}
nlohmann::json Runtime::execution_report() const {
  auto kernels=nlohmann::json::array();
  for(const auto& record : launches_) {
    kernels.push_back({{"program",names_.at(record.program)},{"program_id",record.program},
                       {"grid",record.grid},{"block",record.block},{"warp_instructions",record.instructions},
                       {"cycles",record.cycles},{"total_ctas",record.total_ctas},
                       {"completed_ctas",record.completed_ctas},{"resources_retired",true}});
  }
  nlohmann::json r = {{"implementation", MNIST_NUT_IMPL},
                     {"cpu_flags", MNIST_NUT_CPUFLAGS}, {"compiler", __VERSION__},
                     {"launches", launches_.size()}, {"kernels", std::move(kernels)},
                     {"warp_instructions", instructions_},
                     {"total_ctas", completed_ctas_},
                     {"completed_ctas", completed_ctas_}};
  if (cycle_) {
    r["cycles"] = cycle_->stats.total_cycles;
    r["clock_ghz"] = cycle_->cfg.core_clock_ghz;
    r["simulated_seconds"] = double(cycle_->stats.total_cycles) /
                             (cycle_->cfg.core_clock_ghz * 1e9);
    r["timing_stats"] = nlohmann::json::parse(cycle_->stats.to_json());
    r["timing_stats"]["active_lane_sum"] = cycle_->stats.active_lane_sum;
    r["timing_stats"]["occupancy_sum"] = cycle_->occupancy_sum;
  }
  return r;
}
} // namespace nut
