// Guest code generator. Only this file knows the convolution/pooling layer layout.
#pragma once
#include "emitter.hpp"
#include "isa/tile_ops.hpp"
namespace nut {
class TileProgram {
    Emitter e_;
public:
    explicit TileProgram(const char* name):e_(name){}
    void emit(TileOp op,unsigned d,uint32_t immediate) {
        e_.emit(mk_I(OP_TILE,d,0,static_cast<int32_t>(immediate),static_cast<unsigned>(op)));
    }
    void config(TileConfig field,unsigned value) { emit(TileOp::Config,unsigned(field),value); }
    void dma(TileOp direction,unsigned param,unsigned address,unsigned words,bool per_image) {
        config(TileConfig::DmaWords,words);
        config(TileConfig::DmaStride,per_image?words:0);
        emit(direction,param,address);
    }
    void mma(unsigned k,unsigned a,unsigned b) { emit(TileOp::Mma,k,a|(b<<16)); }
    // A[rows,depth] x B[depth,columns]. Each instruction writes at most
    // 8 x 64 outputs and starts from the bias specified by the guest.
    void gemm(unsigned rows,unsigned columns,unsigned depth,unsigned left,
              unsigned right,unsigned biases,unsigned dest,bool bias_column,bool relu) {
        config(TileConfig::GemmDepth,depth);
        config(TileConfig::BKStride,columns);
        config(TileConfig::DstRowStride,columns);
        for(unsigned m=0;m<rows;m+=8) {
            for(unsigned n=0;n<columns;n+=64) {
                config(TileConfig::Columns,std::min(64u,columns-n));
                config(TileConfig::GemmBias,biases+(bias_column?n:m));
                config(TileConfig::GemmDest,dest+m*columns+n);
                const unsigned flags=(bias_column?16:0)|(relu?32:0);
                emit(TileOp::Gemm,std::min(8u,rows-m)|flags,(left+m*depth)|((right+n)<<16));
            }
        }
    }
    Program finish(unsigned params) { e_.exit(); return e_.finish(params*4); }
};

inline Program tile_convolution(unsigned ci,unsigned h,unsigned co,unsigned k) {
    const unsigned o=h-k+1,p=o/2;
    const unsigned x=0,w=x+ci*h*h,b=w+co*ci*k*k,y=b+co,pooled=y+co*o*o,
                   arg=pooled+co*p*p,patch=arg+co*p*p,end=patch+ci*k*k*o*o;
    if(k>h || k>32 || !co || co>16 || !o || o>32 || o%2 || end>TileMaxWords)
        throw std::runtime_error("unsupported convolution tile");
    TileProgram t("tile_conv_relu_pool");
    t.emit(TileOp::Begin,0,end);
    t.dma(TileOp::ReadGlobal,0,x,ci*h*h,true);
    t.dma(TileOp::ReadGlobal,1,w,co*ci*k*k,false);
    t.dma(TileOp::ReadGlobal,2,b,co,false);
    t.config(TileConfig::InputSide,h);
    t.config(TileConfig::WindowSide,k);
    t.emit(TileOp::PackWindows,ci,x|(patch<<16));
    t.gemm(co,o*o,ci*k*k,w,patch,b,y,false,true);
    t.config(TileConfig::IndexStride,co*o*o);
    for(unsigned m=0;m<co;++m) {
        t.config(TileConfig::ArgAddress,arg+m*p*p);
        t.config(TileConfig::IndexBase,m*o*o);
        t.emit(TileOp::Max2Index,o,(y+m*o*o)|((pooled+m*p*p)<<16));
    }
    t.dma(TileOp::WriteGlobal,3,y,co*o*o,true);
    t.dma(TileOp::WriteGlobal,4,pooled,co*p*p,true);
    t.dma(TileOp::WriteGlobal,5,arg,co*p*p,true);
    return t.finish(7);
}

inline Program tile_dense(unsigned inputs,unsigned outputs,bool relu,unsigned images) {
    const unsigned x=0,w=images*inputs,b=w+inputs*outputs,y=b+outputs,end=y+images*outputs;
    if(!inputs || !outputs || end>TileMaxWords) throw std::runtime_error("dense tile exceeds scratch");
    TileProgram t("tile_dense");
    t.emit(TileOp::Begin,0,end);
    t.dma(TileOp::ReadGlobal,0,x,images*inputs,true);
    t.dma(TileOp::ReadGlobal,1,w,inputs*outputs,false);
    t.dma(TileOp::ReadGlobal,2,b,outputs,false);
    t.gemm(images,outputs,inputs,x,w,b,y,true,relu);
    t.dma(TileOp::WriteGlobal,3,y,images*outputs,true);
    return t.finish(5);
}
}
