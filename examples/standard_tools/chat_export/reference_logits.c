/*
 * A small reference reader for a GGUF file, built against libllama from the pinned
 * llama.cpp checkout (see reference.py). It answers line commands on stdin:
 *
 *   T <hex utf-8 text>          -> "T <id> <id> ..."  tokenise, special tokens parsed, nothing added
 *   P <id>                      -> "P <hex text>"     the token's text, special tokens shown
 *   L <out path> <id> <id> ...  -> "L <n_tokens> <n_vocab>" and writes every position's
 *                                  logits to <out path> as little-endian float32 (T x V)
 *
 * On start it prints "M <n_vocab> <hex chat template>". Each L command starts from an
 * empty memory, so cases do not see each other. It runs on the CPU with float32 K and V
 * caches, so the only rounding beyond the file's own F16 weights is the runtime's.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "llama.h"

#define MAX_LINE (1 << 22)
#define MAX_TOKENS 4096

static void quiet(enum ggml_log_level level, const char *text, void *data) {
    (void)level; (void)text; (void)data;
}

static void hex_out(const char *bytes, size_t n) {
    for (size_t i = 0; i < n; i++) printf("%02x", (unsigned char)bytes[i]);
}

static size_t hex_in(const char *hex, char *out, size_t cap) {
    size_t n = 0;
    while (hex[0] && hex[1] && hex[0] != '\n' && n < cap) {
        unsigned int byte;
        if (sscanf(hex, "%2x", &byte) != 1) break;
        out[n++] = (char)byte;
        hex += 2;
    }
    return n;
}

int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "usage: reference_logits model.gguf threads\n"); return 2; }
    llama_log_set(quiet, NULL);
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "could not load the model\n"); return 3; }
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = MAX_TOKENS; cp.n_batch = MAX_TOKENS; cp.n_ubatch = MAX_TOKENS; cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = atoi(argv[2]);
    cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32;
    struct llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "could not make a context\n"); return 4; }
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    int n_vocab = llama_vocab_n_tokens(vocab);
    const char *tmpl = llama_model_chat_template(model, NULL);
    printf("M %d ", n_vocab);
    if (tmpl) hex_out(tmpl, strlen(tmpl));
    printf("\n"); fflush(stdout);

    char *line = malloc(MAX_LINE), *text = malloc(MAX_LINE);
    llama_token *ids = malloc(sizeof(llama_token) * MAX_TOKENS);
    while (fgets(line, MAX_LINE, stdin)) {
        if (line[0] == 'T' && line[1] == ' ') {
            size_t n = hex_in(line + 2, text, MAX_LINE);
            int k = llama_tokenize(vocab, text, (int)n, ids, MAX_TOKENS, false, true);
            if (k < 0) { printf("E too many tokens\n"); fflush(stdout); continue; }
            printf("T");
            for (int i = 0; i < k; i++) printf(" %d", ids[i]);
            printf("\n");
        } else if (line[0] == 'P' && line[1] == ' ') {
            char piece[512];
            int k = llama_token_to_piece(vocab, atoi(line + 2), piece, sizeof piece, 0, true);
            if (k < 0) { printf("E token text too long\n"); fflush(stdout); continue; }
            printf("P "); hex_out(piece, (size_t)k); printf("\n");
        } else if (line[0] == 'L' && line[1] == ' ') {
            char path[4096];
            int used = 0, n = 0;
            if (sscanf(line + 2, "%4095s%n", path, &used) != 1) { printf("E no path\n"); fflush(stdout); continue; }
            char *p = line + 2 + used, *end;
            while (n < MAX_TOKENS) {
                long v = strtol(p, &end, 10);
                if (end == p) break;
                ids[n++] = (llama_token)v; p = end;
            }
            if (n == 0) { printf("E no tokens\n"); fflush(stdout); continue; }
            llama_memory_clear(llama_get_memory(ctx), true);
            struct llama_batch batch = llama_batch_init(n, 0, 1);
            for (int i = 0; i < n; i++) {
                batch.token[i] = ids[i]; batch.pos[i] = i; batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = 0; batch.logits[i] = 1;
            }
            batch.n_tokens = n;
            int rc = llama_decode(ctx, batch);
            if (rc != 0) { llama_batch_free(batch); printf("E decode %d\n", rc); fflush(stdout); continue; }
            FILE *out = fopen(path, "wb");
            if (!out) { llama_batch_free(batch); printf("E open\n"); fflush(stdout); continue; }
            for (int i = 0; i < n; i++) fwrite(llama_get_logits_ith(ctx, i), sizeof(float), (size_t)n_vocab, out);
            fclose(out);
            llama_batch_free(batch);
            printf("L %d %d\n", n, n_vocab);
        } else {
            printf("E unknown command\n");
        }
        fflush(stdout);
    }
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
