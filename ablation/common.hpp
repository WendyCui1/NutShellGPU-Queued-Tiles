#pragma once
#include <fstream>
#include <iostream>
#include <chrono>
#include <vector>
#include <stdexcept>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#ifndef PAPER_HAS_EMITTER
#include "emitter.hpp"
#endif
#include "packing.hpp"
using Clock=std::chrono::steady_clock;
constexpr unsigned N=10000;
constexpr float activation_step=0.09174168904622396f;
std::vector<uint8_t> load_file(const char* path) {
 std::ifstream f(path,std::ios::binary|std::ios::ate);if(!f)throw std::runtime_error("file open");
 std::vector<uint8_t> a(size_t(f.tellg()));f.seekg(0);if(!f.read((char*)a.data(),a.size()))throw std::runtime_error("file read");return a;
}
void idx_read(const char* file,std::vector<uint8_t>& a) {
 int fd=open(file,O_RDONLY);if(fd<0)throw std::runtime_error("IDX open");
 struct stat st{};if(fstat(fd,&st)||st.st_size!=16+784*N){close(fd);throw std::runtime_error("IDX size");}
 size_t done=0;while(done<a.size()){ssize_t n=read(fd,a.data()+done,a.size()-done);if(n<=0){close(fd);throw std::runtime_error("IDX read");}done+=n;}
 close(fd);
 const unsigned char expected[16]={0,0,8,3,0,0,39,16,0,0,0,28,0,0,0,28};
 if(std::memcmp(a.data(),expected,16))throw std::runtime_error("IDX header");
}
struct Harness {
 std::vector<float> raw,logits=std::vector<float>(N*10);
 std::vector<uint8_t> classes=std::vector<uint8_t>(N),image=std::vector<uint8_t>(16+784*N),ref,labels;
 Harness(char** a) {
  auto w=load_file(a[1]);if(w.size()!=2682*4)throw std::runtime_error("model size");raw.resize(2682);std::memcpy(raw.data(),w.data(),w.size());
  ref=load_file(a[4]);if(ref.size()!=N*10*4)throw std::runtime_error("reference size");labels=load_file(a[3]);if(labels.size()!=N+8)throw std::runtime_error("labels size");
 }
 void check() {
  if(std::memcmp(ref.data(),logits.data(),ref.size())){
   for(unsigned i=0;i<N*10;++i){float expected;std::memcpy(&expected,ref.data()+i*4,4);if(std::memcmp(&expected,&logits[i],4)){std::cerr<<"mismatch "<<i<<" "<<expected<<" "<<logits[i]<<"\n";break;}}
   throw std::runtime_error("logits mismatch");
  }
  unsigned correct=0;
  for(unsigned n=0;n<N;++n){auto row=logits.data()+n*10;auto c=std::max_element(row,row+10)-row;if(c!=classes[n])throw std::runtime_error("class mismatch");correct+=classes[n]==labels[n+8];}
  if(correct!=9652)throw std::runtime_error("accuracy mismatch");
 }
 template<class F> void measure(char** a,F request) {
  const int warm=std::stoi(a[6]),runs=std::stoi(a[7]);std::vector<long long> ns;
  for(int i=0;i<warm+runs;++i){auto b=Clock::now();request();auto e=Clock::now();check();if(i>=warm)ns.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(e-b).count());}
  std::ofstream f(a[5]);f<<"request,elapsed_ns,compute_read_bytes,reader_read_bytes,pixel_bytes,matching_classes,matching_logits\n";
  for(unsigned i=0;i<ns.size();++i)f<<i+1<<','<<ns[i]<<",7840000,0,7840000,10000,100000\n";
  std::sort(ns.begin(),ns.end());std::cout<<"PASS "<<a[8]<<" accuracy=96.52 median_ms="<<(ns[(ns.size()-1)/2]+ns[ns.size()/2])/2e6<<" samples="<<ns.size()<<std::endl;
 }
};
