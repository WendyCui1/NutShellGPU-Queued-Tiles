#pragma once
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstring>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
using namespace nut;
struct Layer {unsigned h,k,stride,ci,co;};
constexpr Layer network[]={{3,1,1,16,16},{1,1,1,144,32},{1,1,1,32,10}};
unsigned weight_words(Layer l){return l.k*l.k*(l.ci/4)*((l.co+15)/16*16)+2*l.co;}
// Compose adjacent affine convolutions, preserving position-dependent kernels
// and the contribution of the first bias at all nine valid spatial sites.
std::vector<float> fold_convolutions(const std::vector<float>& raw,unsigned positions=9,unsigned channels=32) {
    unsigned depth=positions*16;
    const float* w1=raw.data(), *b1=w1+256, *w2=b1+16, *b2=w2+depth*channels;
    std::vector<float> folded(depth*channels+channels+channels*10+10);
    float* bias=folded.data()+depth*channels;
    std::copy_n(b2,channels,bias);
    for(unsigned out=0;out<channels;++out) for(unsigned pos=0;pos<positions;++pos) {
        float* row=folded.data()+(out*positions+pos)*16;
        for(unsigned ch=0;ch<16;++ch) {
            float coeff=w2[(out*positions+pos)*16+ch];
            for(unsigned j=0;j<16;++j) row[j]+=coeff*w1[ch*16+j];
            bias[out]+=coeff*b1[ch];
        }
    }
    std::copy_n(b2+channels,10*channels+10,bias+channels);
    return folded;
}
std::vector<uint32_t> quantize(const std::vector<float>& raw,const std::vector<float>& scales,bool binary,bool linear,bool compact=false,unsigned hidden=64,float pixel_step=1.f/255) {
    std::vector<uint32_t> result;
    unsigned offset=0;float prev=pixel_step;
    if(binary) {
        // The table covers every possible 8-bit receptive field. Compute it
        // from convolution weights at request time, without image data.
        result.resize(512);
        auto* table=reinterpret_cast<uint8_t*>(result.data());
        for(unsigned c=0;c<8;++c) {
            const float* row=raw.data()+8*c;
            float peak=0;
            for(unsigned i=0;i<8;++i) peak=std::max(peak,std::abs(row[i]));
            const float ws=peak==0?1:peak/127;
            int q[8];
            for(unsigned i=0;i<8;++i) q[i]=int(std::nearbyint(row[i]/ws));
            for(unsigned pattern=0;pattern<256;++pattern) {
                int sum=0;
                for(unsigned i=0;i<8;++i) if(pattern&(1u<<i)) sum+=q[i];
                float v=float(sum)*(ws/scales[0])+raw[64+c]/scales[0];
                table[pattern*8+c]=uint8_t(std::nearbyint(std::clamp(v,0.f,255.f)));
            }
        }
        offset=72;prev=scales[0];
    }
    for(unsigned j=(binary || linear)?1:0;j<3;++j) {
        auto l=network[j];
        if(compact){l.ci=j==1?64:hidden;l.co=j==1?hidden:10;}
        const unsigned depth=l.k*l.k*l.ci, pad=(l.co+15)/16*16;
        const unsigned base=result.size(), end=base+weight_words(l);
        result.resize(end,0);
        auto* w=reinterpret_cast<uint8_t*>(result.data()+base);
        const float step=j==2?1:scales.at(linear?0:j);
        for(unsigned c=0;c<l.co;++c) {
            const float* row=raw.data()+offset+c*depth;
            float peak=0;
            for(unsigned i=0;i<depth;++i) peak=std::max(peak,std::abs(row[i]));
            const float ws=peak==0?1:peak/127;
            for(unsigned i=0;i<depth;++i) {
                unsigned logical=i;
                if(j==1 && !binary && !linear) logical=(i%16)*9+i/16;
                if(compact && j==1) {
                    const unsigned y=i/8,x=i%8;
                    logical=((y/4)*2+x/4)*16+(y%4)*4+x%4;
                }
                w[(i/4*pad+c)*4+i%4]=uint8_t(int8_t(std::nearbyint(row[logical]/ws)));
            }
            result[end-2*l.co+c]=bits(prev*ws/step);
            result[end-l.co+c]=bits(raw[offset+depth*l.co+c]/step);
        }
        offset+=(depth+1)*l.co;prev=step;
    }
    return result;
}
#include "compact32_pack.inc"
