// Single-threaded FP32 decode for the legacy llama2.c stories15M checkpoint.
// Format reference: https://github.com/karpathy/llama2.c/blob/master/run.c
#include "kvcache/cache_manager.h"
#include <array>
#include <chrono>
#include <fstream>
#include <iostream>
#include <numeric>

namespace {
using namespace kvcache;
using Vec = std::vector<float>;
using Clock = std::chrono::steady_clock;
constexpr int D = 288, F = 768, L = 6, H = 6, A = D/H, V = 32000, N = 256;
constexpr int generated = 32, page = 16;
constexpr SequenceId seq{1};
// BOS + "Once upon a time, there was a little girl named Lily. One sunny day,
// she went to the park with her dog and found a small red ball under a tree."
const std::vector<int> prompt = {1,9038,2501,263,931,29892,727,471,263,2217,7826,
    4257,365,2354,29889,3118,6575,1460,2462,29892,1183,3512,304,278,14089,411,
    902,11203,322,1476,263,2319,2654,8287,1090,263,5447,29889};

void check(Status s) {
    if (s != Status::OK) throw std::runtime_error(status_name(s));
}

void project(Vec& dst, const float* matrix, const Vec& src) {
    for (float& y : dst) {
        y = std::inner_product(src.begin(), src.end(), matrix, 0.f);
        matrix += src.size();
    }
}

void normalize(Vec& dst, const Vec& src, const float* gain) {
    float rms = std::sqrt(std::inner_product(src.begin(), src.end(), src.begin(), 0.f)/D + 1e-5f);
    for (int i = 0; i < D; ++i) dst[i] = gain[i] * (src[i]/rms);
}

struct Model {
    Vec embedding, att, wq, wk, wv, wo, ffn, gate, down, up, final_gain;
    Vec x, tmp, q, k, v, out, a, b, logits;
    Model(const char* path) : x(D), tmp(D), q(D), k(D), v(D), out(D), a(F), b(F), logits(V) {
        std::ifstream file(path, std::ios::binary);
        std::array<int32_t,7> hdr{};
        if (!file.read(reinterpret_cast<char*>(hdr.data()), sizeof(hdr)) ||
            hdr != std::array<int32_t,7>{D,F,L,H,H,V,N})
            throw std::runtime_error("Expected stories15M.bin with shared embeddings");
        auto load = [&](Vec& t, int count) {
            t.resize(count);
            if (!file.read(reinterpret_cast<char*>(t.data()), count*sizeof(float)))
                throw std::runtime_error("Truncated weights");
        };
        load(embedding,V*D);
        load(att,L*D);
        for (auto matrix : {&wq,&wk,&wv,&wo}) load(*matrix,L*D*D);
        load(ffn,L*D);
        for (auto matrix : {&gate,&down,&up}) load(*matrix,L*D*F);
        load(final_gain,D);
    }

    template<class Cache>
    int step(Cache& cache, int token, int pos, bool predict) {
        std::copy_n(embedding.data()+token*D,D,x.begin());
        for (int l = 0; l < L; ++l) {
            normalize(tmp,x,att.data()+l*D);
            project(q,wq.data()+l*D*D,tmp);
            project(k,wk.data()+l*D*D,tmp);
            project(v,wv.data()+l*D*D,tmp);
            for (int j = 0; j < D; j += 2) {
                const float angle = pos / std::pow(10000.f, float(j%A)/A);
                const float c = std::cos(angle), s = std::sin(angle);
                for (auto z : {q.data()+j,k.data()+j}) {
                    float u = z[0];
                    z[0] = u*c - z[1]*s;
                    z[1] = u*s + z[1]*c;
                }
            }
            cache.apply(l,pos,q,k,v,out);
            project(tmp,wo.data()+l*D*D,out);
            for (int j = 0; j < D; ++j) x[j] += tmp[j];
            normalize(tmp,x,ffn.data()+l*D);
            project(a,gate.data()+l*F*D,tmp);
            project(b,up.data()+l*F*D,tmp);
            for (int j = 0; j < F; ++j) a[j] *= b[j]/(1.f+std::exp(-a[j]));
            project(tmp,down.data()+l*F*D,a);
            for (int j = 0; j < D; ++j) x[j] += tmp[j];
        }
        if (!predict) return -1;
        normalize(tmp,x,final_gain.data());
        project(logits,embedding.data(),tmp);
        return int(std::max_element(logits.begin(),logits.end()) - logits.begin());
    }
};

struct Dense {
    Vec keys = Vec(L*N*D), values = Vec(L*N*D);
    int start() { return 0; }
    void apply(int l, int pos, const Vec& q, const Vec& k, const Vec& v, Vec& out) {
        const int offset = l*N*D;
        std::copy(k.begin(),k.end(),keys.begin()+offset+pos*D);
        std::copy(v.begin(),v.end(),values.begin()+offset+pos*D);
        std::fill(out.begin(),out.end(),0.f);
        float scores[N];
        for (int h = 0; h < D; h += A) {
            for (int t = 0; t <= pos; ++t)
                scores[t] = std::inner_product(q.begin()+h,q.begin()+h+A,
                    keys.data()+offset+t*D+h,0.f) * (1.f/std::sqrt(float(A)));
            const float peak = *std::max_element(scores,scores+pos+1);
            float sum = 0;
            for (int t = 0; t <= pos; ++t) sum += (scores[t] = std::exp(scores[t]-peak));
            for (int t = 0; t <= pos; ++t) {
                float w = scores[t]/sum;
                for (int j = h; j < h+A; ++j) out[j] += w*values[offset+t*D+j];
            }
        }
    }
};

KVCacheConfig geometry() {
    KVCacheConfig c;
    c.num_layers=L; c.num_kv_heads=H; c.head_dim=A;
    c.block_size=page; c.max_blocks=N/page; c.max_sequence_tokens=N;
    c.dtype=DataType::FP32; c.eviction_policy=EvictionType::NONE;
    return c;
}

struct Paged {
    KVCacheManager cache{geometry()};
    bool reuse = false;
    int start() {
        check(cache.create_sequence(seq));
        if (!reuse) return 0;
        int n = cache.try_prefix_match(seq,prompt.data(),int(prompt.size())-1);
        if (n != (int(prompt.size())-1)/page*page) throw std::runtime_error("Prefix miss");
        return n;
    }
    void apply(int l, int, const Vec& q, const Vec& k, const Vec& v, Vec& out) {
        check(cache.append_kv(seq,l,k.data(),v.data()));
        check(cache.attention(seq,l,q,1.f/std::sqrt(float(A)),out));
    }
};

struct Result {
    double first_ms, decode_tps;
    std::array<int,generated> tokens;
    int reused;
};

template<class Cache>
Result run(Model& model, Cache& cache, Vec* trace = nullptr) {
    Result r{};
    const auto begin = Clock::now();
    r.reused = cache.start();
    const int n = int(prompt.size());
    for (int i = r.reused; i < n; ++i)
        r.tokens[0] = model.step(cache,prompt[i],i,i == n-1);
    const auto first = Clock::now();
    if (trace) trace->insert(trace->end(),model.logits.begin(),model.logits.end());
    for (int i = 1; i < generated; ++i) {
        r.tokens[i] = model.step(cache,r.tokens[i-1],n+i-1,true);
        if (trace) trace->insert(trace->end(),model.logits.begin(),model.logits.end());
    }
    const auto end = Clock::now();
    r.first_ms = std::chrono::duration<double,std::milli>(first-begin).count();
    r.decode_tps = (generated-1)/std::chrono::duration<double>(end-first).count();
    return r;
}

void decode(const char* path, const Result& r) {
    std::ifstream f(path,std::ios::binary);
    auto integer = [&]() {
        int32_t n;
        if (!f.read(reinterpret_cast<char*>(&n),4)) throw std::runtime_error("Bad tokenizer");
        return n;
    };
    integer();
    std::vector<std::string> words(V);
    for (auto& word : words) {
        integer(); // skip vocabulary score
        int len = integer();
        if (len < 0 || len > 4096) throw std::runtime_error("Invalid token length");
        word.resize(len);
        if (!f.read(word.data(),len)) throw std::runtime_error("Truncated tokenizer");
    }
    std::cerr << "Prompt:";
    for (int id : prompt) if (id != 1) std::cerr << words[id];
    std::cerr << "\nContinuation:";
    for (int id : r.tokens) std::cerr << words[id];
    std::cerr << '\n';
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 3) throw std::runtime_error("Usage: bench_llm stories15M.bin tokenizer.bin");
    Model model(argv[1]);
    Dense dense;
    Paged cold, warm;
    Vec expected;
    const Result reference = run(model,dense,&expected);
    decode(argv[2],reference);
    for (auto* cache : {&cold,&warm}) {
        Vec actual;
        auto result = run(model,*cache,&actual);
        if (result.tokens != reference.tokens) throw std::runtime_error("Greedy tokens differ");
        float error = 0;
        for (size_t i = 0; i < actual.size(); ++i) {
            float delta = std::abs(expected[i]-actual[i]);
            if (!std::isfinite(delta)) throw std::runtime_error("Non-finite logit");
            error = std::max(error,delta);
        }
        std::cerr << "Matched " << generated << " tokens, reused=" << result.reused
                  << ", max_abs_logit_error=" << error << '\n';
        if (error > 0.001f) throw std::runtime_error("Logit tolerance exceeded");
        if (cache == &cold) {
            // Seed only the warm manager, outside the timed requests.
            run(model,warm);
            warm.cache.register_prefix(seq,prompt.data(),int(prompt.size())-1);
            check(warm.cache.free_sequence(seq));
            warm.reuse = true;
        }
        check(cache->cache.free_sequence(seq));
    }

    std::cout << "mode,trial,prompt_tokens,reused_tokens,generated_tokens,ttft_ms,decode_tokens_s\n";
    const char* names[] = {"dense","pageforge","pageforge_prefix"};
    for (int trial = 0; trial < 6; ++trial) {
        for (int j = 0; j < 3; ++j) {
            int m = (trial+j)%3;
            Result r = m == 0 ? run(model,dense) : run(model,m == 1 ? cold : warm);
            if (r.tokens != reference.tokens) throw std::runtime_error("Output changed during timing");
            if (m) check((m == 1 ? cold : warm).cache.free_sequence(seq));
            std::cout << names[m] << ',' << trial+1 << ',' << prompt.size() << ',' << r.reused
                      << ',' << generated << ',' << r.first_ms << ',' << r.decode_tps << '\n';
        }
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
