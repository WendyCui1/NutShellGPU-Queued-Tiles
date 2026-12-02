#pragma once
#include "isa/ntas_enc.hpp"
#include <cstring>
#include <stdexcept>
#include <string>
namespace nut {
using namespace ntisa;
struct Program {
  std::string name;
  std::vector<uint64_t> words;
  uint16_t regs, param_bytes;
};
inline uint32_t bits(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  return u;
}
class Emitter {
  std::string name_;
  std::vector<uint64_t> words_;
  std::vector<int> tail_guards_;
  int next_ = 0, max_ = 0;

public:
  explicit Emitter(std::string name) : name_(std::move(name)) {}
  int reg() {
    if (next_ >= 255)
      throw std::runtime_error("NTAS1 register capacity exceeded");
    int r = next_++;
    max_ = std::max(max_, next_);
    return r;
  }
  int checkpoint() const { return next_; }
  void rewind(int n) {
    if (n < 0 || n > next_)
      throw std::runtime_error("bad register checkpoint");
    next_ = n;
  }
  void emit(Inst i) { words_.push_back(i.raw); }
  int imm(uint32_t v) {
    int d = reg();
    emit(mk_I(OP_MOV32I, d, 0, static_cast<int32_t>(v)));
    return d;
  }
  int fimm(float v) { return imm(bits(v)); }
  void alu(int op, int d, int a, int c, int x = 0) {
    emit(mk_R(op, d, a, c, x));
  }
  int op(int opcode, int a, int b) {
    int d = reg();
    alu(opcode, d, a, b);
    return d;
  }
  int add(int a, int b) { return op(OP_IADD, a, b); }
  int sub(int a, int b) { return op(OP_ISUB, a, b); }
  int mul(int a, int b) { return op(OP_IMUL, a, b); }
  int div(int a, int b) { return op(OP_IDIV, a, b); }
  int rem(int a, int b) { return op(OP_IREM, a, b); }
  void mov(int d, int a, int pred = -1) {
    emit(mk_R(OP_MOV, d, a, 0, 0, 0, 0, pred >= 0, 0, pred >= 0 ? pred : 0));
  }
  int sreg(int sr) {
    int d = reg();
    emit(mk_R(OP_S2R, d, 0, 0, sr));
    return d;
  }
  int global_id() {
    int t = sreg(SR_TID_X), b = sreg(SR_CTAID_X), n = sreg(SR_NTID_X);
    alu(OP_IMAD, t, b, n);
    return t;
  }
  int param(int slot) {
    if (slot < 0 || slot >= 1024)
      throw std::runtime_error("bad parameter slot");
    int d = reg();
    emit(mk_MI(OP_LDC, d, RZ, slot * 4, 0, 0));
    return d;
  }
  void cmp(int pred, int a, int b, int cc, bool fp = false) {
    emit(mk_R(OP_SETP, pred, a, b, ((fp ? 2 : 0) << 4) | cc, 0x83));
  }
  int load(int base, int off, int pred = -1) {
    int d = reg();
    load_to(d, base, off, pred);
    return d;
  }
  void load_to(int d, int base, int off, int pred = -1) {
    emit(mk_M(OP_LD, d, base, off, AS_GLOBAL, W_U32, 0, 0, pred >= 0, 0,
              pred >= 0 ? pred : 0));
  }
  void store(int base, int off, int src, int pred = -1) {
    emit(mk_M(OP_ST, src, base, off, AS_GLOBAL, W_U32, 0, 0, pred >= 0, 0,
              pred >= 0 ? pred : 0));
  }
  int here() const { return int(words_.size()); }
  void branch(int target, int pred = -1) {
    int delta = target - here();
    if (delta < -(1 << 25) || delta >= (1 << 25))
      throw std::runtime_error("branch overflow");
    emit(mk_B(OP_BRA, delta, 0, pred >= 0, 0, pred >= 0 ? pred : 0));
  }
  // This teacher revision does not advance PC for a masked EXIT with live
  // lanes remaining. Use structured divergence to the final EXIT instead.
  void exit_if(int pred) {
    tail_guards_.push_back(here());
    emit(mk_B(OP_SSY, 0));
    emit(mk_B(OP_BRA, 0, 0, 1, 0, pred));
  }
  void exit() { emit(mk_R(OP_EXIT, 0, 0, 0)); }
  Program finish(int bytes) {
    if (bytes < 0 || bytes > 4096 || bytes % 4)
      throw std::runtime_error("bad parameter bytes");
    if (!tail_guards_.empty()) {
      Inst last{};
      if (words_.empty() ||
          decode(words_.back(), (words_.size() - 1) * 8, last) ||
          last.op != OP_EXIT)
        throw std::runtime_error("tail guard requires final EXIT");
      int end = words_.size() - 1;
      for (int at : tail_guards_) {
        Inst branch{};
        decode(words_[at + 1], (at + 1) * 8, branch);
        words_[at] = mk_B(OP_SSY, end - at).raw;
        words_[at + 1] = mk_B(OP_BRA, end - at - 1, 0, 1, 0, branch.gp).raw;
      }
    }
    for (size_t i = 0; i < words_.size(); ++i) {
      Inst ins{};
      if (decode(words_[i], i * 8, ins) != ERR_OK)
        throw std::runtime_error("invalid generated instruction at " +
                                 std::to_string(i));
    }
    return {name_, words_, uint16_t(max_), uint16_t(bytes)};
  }
};
} // namespace nut
