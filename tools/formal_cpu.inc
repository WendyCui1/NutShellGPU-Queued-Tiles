// Single-process timing harness for the CPU functional simulator.
static int formal_cpu(Partition& engine,const char* images,const char* output,const char* reference,
                      const std::vector<float>& weights,float scale,unsigned batch,unsigned group,
                      std::vector<float>& logits,std::vector<uint8_t>& classes) {
    auto read_reference=[&](const char* suffix,void* dst,size_t size) {
        std::ifstream file(std::string(reference)+suffix,std::ios::binary);
        if(!file.read(static_cast<char*>(dst),size) || file.peek()!=std::ifstream::traits_type::eof())
            throw std::runtime_error("incorrect reference size");
    };
    std::vector<float> expected_logits(logits.size());
    std::vector<uint8_t> expected_classes(classes.size());
    read_reference(".f32",expected_logits.data(),expected_logits.size()*sizeof(float));
    read_reference(".classes",expected_classes.data(),expected_classes.size());
    struct Record { int64_t ns; size_t main_bytes; };
    const bool smoke=std::getenv("NUT_FORMAL_SMOKE")!=nullptr;
    const bool pilot=std::getenv("NUT_TRAINING_PILOT")!=nullptr;
    const unsigned warm=smoke?2:pilot?12:100, measured=smoke?3:pilot?48:10000;
    std::vector<Record> samples(measured);
    const bool resident=std::getenv("NUT_RESIDENT_WEIGHTS")!=nullptr;
    std::vector<uint32_t> prepared;
    if(resident) {
        prepared=pack_compact32(weights,scale,1.f/255);
        engine.rt.upload(engine.weights,prepared);
    }
    auto request=[&]() {
        engine.reader->start_path(images,true);
        if(resident) engine.execute(-1,nullptr,0,10000,batch,group,prepared,logits,classes,false,true);
        else {
            const auto packed=pack_compact32(weights,scale,1.f/255);
            engine.execute(-1,nullptr,0,10000,batch,group,packed,logits,classes,false);
        }
        engine.read_bytes=engine.reader->finish();
    };
    auto verify=[&](unsigned index) {
        if(engine.read_bytes!=7840000 || engine.launches!=index+1 ||
           !engine.reader->ranges_retired() ||
           std::memcmp(logits.data(),expected_logits.data(),logits.size()*sizeof(float)) ||
           classes!=expected_classes) throw std::runtime_error("incorrect or incomplete request "+std::to_string(index));
    };
    for(unsigned i=0;i<warm;++i) {request();verify(i);}
    for(unsigned i=0;i<measured;++i) {
        const auto begin=Clock::now();
        request();
        const auto end=Clock::now();
        samples[i]={std::chrono::duration_cast<std::chrono::nanoseconds>(end-begin).count(),engine.reader->main_bytes()};
        verify(warm+i);
    }
    std::ofstream csv(std::string(output)+".csv");
    csv<<"request,elapsed_ns,compute_read_bytes,reader_read_bytes,pixel_bytes,matching_classes,matching_logits\n";
    for(unsigned i=0;i<measured;++i) {
        const auto& r=samples[i];
        csv<<i+1<<','<<r.ns<<','<<r.main_bytes<<','<<7840000-r.main_bytes<<",7840000,10000,100000\n";
    }
    csv.close();
    if(!csv) throw std::runtime_error("cannot save formal records");
    std::cout<<nlohmann::json({{"pid",getpid()},{"contexts",1},{"compute_cpu",sched_getcpu()},
        {"static_weights",resident},{"reader_cpu",engine.reader->cpu()},{"warmup",warm},{"measured",measured},{"launches",engine.launches},
        {"verified",warm+measured},{"backend","NutShellGPU CPU FuncSim"}}).dump()<<'\n';
    return 0;
}
