// Step 1 of section 12.6: exact per-token KL between two GGUF models on pre-tokenized conversations.
// Each conversation is evaluated alone (memory cleared between conversations). For every target token
// at or after n_prompt it prints:
//   conv pos token logp_A logp_B KL(A||B) argmax_A argmax_B logp_A(</think>) logp_B(</think>)
// The last two columns are each model's log-probability that the next token is </think>, at every
// scored position, whatever the actual token is.
//   klscore <model A> <model B> <convs.txt> > out.tsv
// KL_NGL_A=0 or KL_NGL_B=0 in the environment keeps that model on the CPU (default: all layers on the GPU).
// KL_NB_A=1 or KL_NB_B=1 decodes that model's scored positions one token per call (cached decode) after a
// one-batch prefill of the prompt (default: 256 tokens per call).
#include "llama.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static void logsoftmax(const float * x, int n, float * out, int * arg) {
    float mx = x[0]; int a = 0;
    for (int i = 1; i < n; i++) if (x[i] > mx) { mx = x[i]; a = i; }
    double s = 0;
    for (int i = 0; i < n; i++) s += std::exp((double) (x[i] - mx));
    float lz = mx + (float) std::log(s);
    for (int i = 0; i < n; i++) out[i] = x[i] - lz;
    *arg = a;
}

int main(int argc, char ** argv) {
    if (argc < 4) return 1;
    const int NB = 256, NCTX = 20480;
    llama_backend_init();
    llama_model * m[2]; llama_context * c[2];
    for (int k = 0; k < 2; k++) {
        llama_model_params mp = llama_model_default_params();
        const char * ngl = getenv(k == 0 ? "KL_NGL_A" : "KL_NGL_B");   // 0 puts that model on the CPU
        mp.n_gpu_layers = ngl ? atoi(ngl) : 99;
        m[k] = llama_model_load_from_file(argv[1 + k], mp);
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = NCTX; cp.n_batch = NB; cp.n_ubatch = NB;
        if (ngl && atoi(ngl) == 0) cp.op_offload = false;   // otherwise host operations are still sent to the GPU
        c[k] = llama_init_from_model(m[k], cp);
        if (!m[k] || !c[k]) { fprintf(stderr, "load failed %s\n", argv[1 + k]); return 1; }
    }
    int nb[2];   // tokens per decode call over the scored positions: 1 is token-by-token cached decode
    for (int k = 0; k < 2; k++) { const char * x = getenv(k == 0 ? "KL_NB_A" : "KL_NB_B"); nb[k] = x ? std::max(1, std::min(NB, atoi(x))) : NB; }
    const int V = llama_vocab_n_tokens(llama_model_get_vocab(m[0]));
    if (V != llama_vocab_n_tokens(llama_model_get_vocab(m[1]))) { fprintf(stderr, "vocab mismatch\n"); return 1; }
    llama_token th[4];
    if (llama_tokenize(llama_model_get_vocab(m[0]), "</think>", 8, th, 4, false, true) != 1) { fprintf(stderr, "</think> is not one token\n"); return 1; }
    const int TH = th[0];
    fprintf(stderr, "vocab %d, </think> = %d\n", V, TH);
    std::vector<float> la((size_t) NB * V), lb(V);
    std::vector<int> arga(NB);
    llama_batch batch = llama_batch_init(NB, 0, 1);
    std::ifstream in(argv[3]);
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream ss(line);
        std::string id; int npr; ss >> id >> npr;
        std::vector<llama_token> t; int x; while (ss >> x) t.push_back(x);
        const int n = (int) t.size();
        for (int k = 0; k < 2; k++) llama_memory_clear(llama_get_memory(c[k]), true);
        for (int s0 = 0; s0 < n; s0 += NB) {
            const int e = std::min(n, s0 + NB);
            for (int k = 0; k < 2; k++) {
                int q = 0;   // index, within this window, of the next scored position
                for (int b0 = s0; b0 < e; ) {
                    // the prompt is always prefilled in one batch; scored positions go nb[k] tokens at a time
                    const int be = (b0 < npr - 1) ? std::min(e, npr - 1) : std::min(e, b0 + nb[k]);
                    std::vector<int> want;   // batch indices whose logits predict a scored token
                    batch.n_tokens = be - b0;
                    for (int i = b0; i < be; i++) {
                        const int j = i - b0;
                        batch.token[j] = t[i]; batch.pos[j] = i; batch.n_seq_id[j] = 1; batch.seq_id[j][0] = 0;
                        const bool w = (i + 1 >= npr) && (i + 1 < n);
                        batch.logits[j] = w;
                        if (w) want.push_back(j);
                    }
                    if (llama_decode(c[k], batch) != 0) { fprintf(stderr, "decode failed\n"); return 1; }
                    if (k == 0) {
                        #pragma omp parallel for
                        for (int w = 0; w < (int) want.size(); w++)
                            logsoftmax(llama_get_logits_ith(c[0], want[w]), V, la.data() + (size_t) (q + w) * V, &arga[q + w]);
                    } else {
                        for (int w = 0; w < (int) want.size(); w++) {
                            int argb;
                            logsoftmax(llama_get_logits_ith(c[1], want[w]), V, lb.data(), &argb);
                            const float * a = la.data() + (size_t) (q + w) * V;
                            double kl = 0;
                            #pragma omp parallel for reduction(+:kl)
                            for (int v = 0; v < V; v++) kl += std::exp((double) a[v]) * ((double) a[v] - (double) lb[v]);
                            const int i = b0 + want[w] + 1;
                            printf("%s\t%d\t%d\t%.6f\t%.6f\t%.6f\t%d\t%d\t%.6f\t%.6f\n", id.c_str(), i, t[i], a[t[i]], lb[t[i]], kl, arga[q + w], argb, a[TH], lb[TH]);
                        }
                    }
                    q += (int) want.size();
                    b0 = be;
                }
            }
        }
        fflush(stdout);
    }
    return 0;
}
