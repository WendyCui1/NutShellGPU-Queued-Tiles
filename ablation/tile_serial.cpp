#include "runtime.hpp"
#include "tile_programs.hpp"
#define PAPER_HAS_EMITTER
#include "common.hpp"
int main(int argc,char** argv)try{
 if(argc!=9)return 2;Harness h(argv);const bool fast=std::string(argv[8])!="T1";RuntimeOptions opt;opt.tile=fast;Runtime rt(opt);
 if(fast)rt.reserve_linear(1<<20);
 const unsigned w=rt.buffer(724*4),in=rt.buffer(4),out=rt.buffer(4);
 TileProgram p("request");p.emit(TileOp::Begin,0,724+1024*16);p.dma(TileOp::ReadGlobal,1,0,724,false);
 p.emit(TileOp::ProjectQueuedRanges,128|16|12,724);int kernel=rt.add(p.finish(3));
 rt.enable_short_matrix();rt.set_score_layout(ntisa::ScoreLayout::Quad);rt.pack_pool_output(4);rt.set_pool_streams(4,0,0);
 unsigned next=0,done=0;
 rt.bind_input_queue([&](unsigned start,unsigned rows){if(start+rows>N)throw std::runtime_error("range");return h.image.data()+16+784*start;},[&](unsigned,unsigned rows){done+=rows;},784,[&]{unsigned start=next,rows=std::min(1024u,N-next);next+=rows;return std::make_pair(start,rows);});
 rt.bind_result(h.logits.data(),h.classes.data(),N,N);
 h.measure(argv,[&]{idx_read(argv[2],h.image);auto packed=pack_compact32(h.raw,activation_step,1.f/255);rt.upload(w,packed);next=done=0;rt.run(kernel,{in,w,out},{1,1,1},{32,1,1});if(done!=N)throw std::runtime_error("incomplete ranges");});return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
