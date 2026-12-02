#pragma once
#include "emitter.hpp"
#include "func/func_sim.hpp"
#include "timing/cycle_sim.hpp"
#include <array>
#include <json.hpp>
#include <map>
#include <memory>
namespace nut {
struct RuntimeOptions {
  bool cycle = false;
  bool tile = false;
  std::string config;
  uint64_t cycle_budget = 500000000; // Per launch; exhaustion is an error.
};
class Runtime {
  RuntimeOptions options_;
  std::unique_ptr<ntisa::FuncSim> functional_;
  std::unique_ptr<ntisa::CycleSim> cycle_;
  ntisa::FuncSim *sim_;
  std::vector<int> params_;
  std::vector<std::string> names_;
  std::map<uint32_t, size_t> allocated_;
  uint64_t instructions_ = 0;
  uint64_t completed_ctas_ = 0;
  struct LaunchRecord {
    int program;
    std::array<unsigned,3> grid,block;
    uint64_t instructions,cycles;
    int total_ctas,completed_ctas;
  };
  std::vector<LaunchRecord> launches_;
  void range(uint32_t addr, size_t bytes) const;

public:
  explicit Runtime(const RuntimeOptions &options = {});
  uint32_t buffer(size_t bytes);
  template <class T> void upload(uint32_t addr, const std::vector<T> &v) {
    range(addr, v.size() * sizeof(T));
    sim_->memcpy_h2d(addr, v.data(), v.size() * sizeof(T));
  }
  std::vector<float> download(uint32_t addr, size_t count);
  std::vector<std::pair<uint8_t*,size_t>> mapped_pages(uint32_t base,size_t bytes) {
    range(base,bytes);
    std::vector<std::pair<uint8_t*,size_t>> pages;
    uint64_t address=base;
    while(bytes) {
      auto span=sim_->global_mem.host_span(address,bytes);
      pages.push_back(span);
      address+=span.second;
      bytes-=span.second;
    }
    return pages;
  }
  void bind_input_queue(std::function<const uint8_t*(unsigned,unsigned)> input,
                        std::function<void(unsigned,unsigned)> consumed,unsigned bytes=0,
                        std::function<std::pair<unsigned,unsigned>()> region={},std::function<bool()> ready={},
                        std::function<unsigned(unsigned)> output_row={}) {
    sim_->queue_output_row=std::move(output_row);
    sim_->queue_ready=std::move(ready);
    sim_->queue_region=std::move(region);
    sim_->queue_image_bytes=bytes;
    sim_->queue_input=std::move(input);
    sim_->queue_consumed=std::move(consumed);
  }
  void set_score_layout(ntisa::ScoreLayout layout) {sim_->score_layout=layout;}
  void set_pool_project(unsigned tile) {sim_->pool_project_tile=tile;}
  uint64_t pool_project_rows() const {return sim_->pool_project_rows;}
  void enable_short_matrix() {sim_->short_matrix_enabled=true;}
  uint64_t short_matrix_rows() const {return sim_->short_matrix_rows;}
  void select_pool_owner(bool compute) {
    sim_->pool_owner=compute?ntisa::FuncSim::PoolOwner::Compute:ntisa::FuncSim::PoolOwner::Reader;
  }
  void set_input_owner(bool compute) {sim_->queue_source_is_compute=compute;}
  uint64_t matrix_pool_images() const {return sim_->matrix_pool_images;}
  uint64_t owner_pool_rows() const {return sim_->owner_pool_rows;}
  void pack_pool_output(unsigned layout) {sim_->pack_pool_store=layout;}
  void set_pool_streams(unsigned streams,unsigned lead,unsigned step) {
    sim_->pool_streams=streams; sim_->pool_lead=lead; sim_->pool_line_step=step;
  }
  void set_pool_prefetch(unsigned n) {sim_->pool_prefetch_images=n;}
  void bind_result(float* logits,uint8_t* classes,size_t rows,size_t padded) {
    if(rows>padded || !logits || !classes) throw std::runtime_error("invalid result aperture");
    sim_->result_logits=logits; sim_->result_classes=classes;
    sim_->result_rows=rows; sim_->result_padded_rows=padded;
  }
  void reserve_stream(unsigned tile_images) {
    sim_->stream_tile.resize(size_t(tile_images)*784);
  }
  void bind_stream(size_t bytes,size_t padded,std::function<bool(uint64_t,uint8_t*,size_t)> read) {
    if(bytes>padded) throw std::runtime_error("invalid stream aperture");
    sim_->host_bytes=bytes;
    sim_->host_padded=padded;
    sim_->stream_read=std::move(read);
  }
  void bind_host_dma(const uint8_t* bytes,size_t size,size_t padded) {
    if(size>padded || !bytes) throw std::runtime_error("invalid host DMA aperture");
    sim_->host_dma=bytes; sim_->host_bytes=size; sim_->host_padded=padded;
  }
  uint64_t byte_sum() const {return sim_->dma_byte_sum;}
#ifdef NUT_STAGE_CLOCK
  const std::array<uint64_t,3>& stage_ns() const {return sim_->queue_stage_ns;}
#endif
  uint64_t bytes_consumed() const {return sim_->dma_bytes;}
  void reserve_linear(size_t bytes) {
    sim_->global_mem.reserve_linear(sim_->alloc_ptr,bytes);
  }
  void download_into(uint32_t base,float* dest,size_t count) {
    range(base,count*sizeof(float));
    sim_->memcpy_d2h(dest,base,count*sizeof(float));
  }
  int add(const Program &p);
  void run(int program, const std::vector<uint32_t> &params,
           std::array<unsigned, 3> grid, std::array<unsigned, 3> block);
  uint64_t tile_fmas() const { return sim_->tile_fmas; }
  uint64_t tile_mmas() const { return sim_->tile_mmas; }
  uint64_t instructions() const { return instructions_; }
  nlohmann::json execution_report() const;
};
} // namespace nut
