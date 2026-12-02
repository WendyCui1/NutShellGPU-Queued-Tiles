#include "func/func_sim.hpp"
#include "common.hpp"
using namespace ntisa;
Program pool_program(){
 Emitter e("pool_u8");int x=e.param(0),y=e.param(1),i=e.global_id(),eight=e.imm(8),n=e.div(i,e.imm(64));
 int yy=e.mul(e.rem(e.div(i,eight),eight),e.imm(84)),xx=e.mul(e.rem(i,eight),e.imm(3));
 int pos=e.add(e.add(e.mul(n,e.imm(784)),yy),e.add(xx,e.imm(58))),base=e.add(x,pos),t[4];
 for(int k=0;k<4;++k){t[k]=e.reg();e.emit(mk_MI(OP_LD,t[k],base,(k/2)*56+(k%2)*2,AS_GLOBAL,W_U8));}
 int m=e.div(e.add(e.add(e.add(t[0],t[1]),e.add(t[2],t[3])),e.imm(2)),e.imm(4));
 e.emit(mk_M(OP_ST,m,y,i,AS_GLOBAL,W_U8));e.exit();return e.finish(8);
}
Program dot_program(unsigned K,unsigned O,unsigned pad){
 Emitter e("dot_int8");int x=e.param(0),w=e.param(1),y=e.param(2),i=e.global_id();e.cmp(0,i,e.imm(N*O),CC_GE);e.exit_if(0);
 int oc=e.rem(i,e.imm(O)),left=e.add(x,e.mul(e.div(i,e.imm(O)),e.imm(K))),right=e.add(w,e.mul(oc,e.imm(4)));
 int acc=e.imm(0),a=e.reg(),b=e.reg();
 for(unsigned k=0;k<K;++k){e.emit(mk_MI(OP_LD,a,left,k,AS_GLOBAL,W_U8));e.emit(mk_MI(OP_LD,b,right,(k/4*pad)*4+k%4,AS_GLOBAL,W_S8));e.alu(OP_IMAD,acc,a,b);}
 e.store(y,e.mul(i,e.imm(4)),acc);e.exit();return e.finish(12);
}
int main(int argc,char** argv)try{
 if(argc!=9)return 2;Harness h(argv);FuncSim sim;sim.init();sim.enable_trace(false);sim.enable_snaps(false);
 for(auto p:{pool_program(),dot_program(64,32,32),dot_program(32,10,16)}){KernelInfo k{};k.name=p.name;k.code_size=p.words.size()*8;k.regs_u32=p.regs;k.param_size=p.param_bytes;sim.load_code(p.words,k);}
 const auto pixels=sim.malloc(N*784),pooled=sim.malloc(N*64),hidden=sim.malloc(N*32),weights=sim.malloc(724*4),accum=sim.malloc(N*32*4);
 std::vector<int32_t> acc(N*32);std::vector<uint8_t> act(N*32);
 auto run=[&](int mod,unsigned rows,std::initializer_list<uint32_t> args){std::vector<uint8_t> p;for(auto v:args)for(int j=0;j<4;++j)p.push_back(v>>(8*j));
  if(!sim.launch(0,(rows+31)/32,1,1,32,1,1,0,p,mod)||sim.sync()||!sim.is_done()||sim.completed_ctas!=sim.total_ctas)throw std::runtime_error("teacher execution");};
 h.measure(argv,[&]{
  idx_read(argv[2],h.image);auto packed=pack_compact32(h.raw,activation_step,1.f/255);sim.memcpy_h2d(weights,packed.data(),packed.size()*4);sim.memcpy_h2d(pixels,h.image.data()+16,N*784);
  run(0,N*64,{uint32_t(pixels),uint32_t(pooled)});
  run(1,N*32,{uint32_t(pooled),uint32_t(weights),uint32_t(accum)});sim.memcpy_d2h(acc.data(),accum,N*32*4);
  auto fp=[&](unsigned k){float v;std::memcpy(&v,packed.data()+k,4);return v;};
  for(unsigned i=0;i<N*32;++i)act[i]=uint8_t(std::clamp(std::nearbyint(float(acc[i])*fp(512+i%32)+fp(544+i%32)),0.f,255.f));
  sim.memcpy_h2d(hidden,act.data(),act.size());run(2,N*10,{uint32_t(hidden),uint32_t(weights+576*4),uint32_t(accum)});sim.memcpy_d2h(acc.data(),accum,N*10*4);
  for(unsigned i=0;i<N*10;++i)h.logits[i]=float(acc[i])*fp(704+i%10)+fp(714+i%10);
  for(unsigned n=0;n<N;++n){auto row=h.logits.data()+n*10;h.classes[n]=std::max_element(row,row+10)-row;}
 });return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
