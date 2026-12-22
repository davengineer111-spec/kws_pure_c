#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>
#include <direct.h>
#include "../include/wav_reader.h"
#include "../include/mfcc.h"
#include "../include/nn_layers.h"

/* ================= CHON BO DU LIEU & NHAN (CHI SUA O DAY) ================= */
#define DATASET 0 // 0 = Google | 1 = Vietnamese

#if DATASET == 0
    #define DATA_DIR    "../data"
    #define OUT_WEIGHTS "../models/model_weights.h"
    #define ESP_OUT_DIR "../build/esp32_kws"
    static const char *LABELS[] = { "dog", "bird","one", "two","three","four","five","up","down","silence"};
#elif DATASET == 1
    #define DATA_DIR    "../data_vi"
    #define OUT_WEIGHTS "../models/model_weights_vi.h"
    #define ESP_OUT_DIR "../build/esp32_kws_vi"
    static const char *LABELS[] = {"bat", "den", "giam", "quat", "rem", "tang", "tat", "silence"};
#else
    #error "DATASET khong hop le!"
#endif

#define N_CLS             (int)(sizeof(LABELS) / sizeof(LABELS[0]))
#define AUTO              0
#define EPOCHS            120
#define BATCH             128
#define SAMPLES_PER_EPOCH 600
#define LR                0.001f

typedef struct { float mfcc[NN_IN_H][NN_IN_W]; int y; } Sample;

static int load_list(const char *p, char a[][64], int max) {
    FILE *f = fopen(p, "r"); if (!f) return 0;
    int n = 0;
    while (n < max && fgets(a[n], 64, f)) { a[n][strcspn(a[n], "\r\n")] = 0; if (a[n][0]) n++; }
    return fclose(f), n;
}

static int has(const char *s, char a[][64], int n) {
    for (int i = 0; i < n; i++) if (!strcmp(s, a[i])) return 1;
    return 0;
}

static void cp(const char *src, const char *dst) {
    FILE *fs = fopen(src, "rb"), *fd = fopen(dst, "wb");
    if (fs && fd) { char b[4096]; size_t n; while ((n = fread(b, 1, sizeof(b), fs)) > 0) fwrite(b, 1, n, fd); }
    if (fs) fclose(fs); if (fd) fclose(fd);
}

static void dump_h(const char *p, const kws_model *m) {
    FILE *f = fopen(p, "w"); if (!f) return;
    fprintf(f, "#ifndef MODEL_WEIGHTS_H\n#define MODEL_WEIGHTS_H\n#define KWS_DATA_DIR \"%s\"\n"
               "#define KWS_TEST_LIST \"%s/testing_list.txt\"\n#define KWS_NUM_CLASSES %d\n"
               "static const char *KWS_LABELS[]={", DATA_DIR, DATA_DIR, N_CLS);
    for (int i = 0; i < N_CLS; i++) fprintf(f, "\"%s\"%s", LABELS[i], i < N_CLS - 1 ? "," : "");
    fprintf(f, "};\nstatic const kws_model trained_model={\n");
    #define W(k, a, l) do { fprintf(f, "  .%s={", k); for (int i = 0; i < (l); i++) fprintf(f, "%.7ff%s", (a)[i], i < (l)-1 ? "," : ""); fprintf(f, "},\n"); } while (0)
    W("w_conv1", m->w_conv1, NN_CONV1_C * 9);                 W("b_conv1", m->b_conv1, NN_CONV1_C);
    W("w_conv2", m->w_conv2, NN_CONV2_C * 9 * NN_CONV1_C);    W("b_conv2", m->b_conv2, NN_CONV2_C);
    W("w_dense1", m->w_dense1, NN_DENSE1_DIM * NN_FLAT_DIM);  W("b_dense1", m->b_dense1, NN_DENSE1_DIM);
    W("w_dense2", m->w_dense2, NN_MAX_CLASSES * NN_DENSE1_DIM); W("b_dense2", m->b_dense2, NN_MAX_CLASSES);
    #undef W
    fprintf(f, "};\n#endif\n"); fclose(f);
}

static void save_all(const kws_model *m) {
    _mkdir("../models"); dump_h(OUT_WEIGHTS, m);
    if (strcmp(OUT_WEIGHTS, "../models/model_weights.h")) dump_h("../models/model_weights.h", m);
}

int main(void) {
    if (N_CLS > NN_MAX_CLASSES) return printf("Loi: N_CLS > NN_MAX_CLASSES!\n"), 1;

    static char va_ls[16384][64], te_ls[16384][64];
    char p1[128], p2[128];
    snprintf(p1, 128, "%s/validation_list.txt", DATA_DIR);
    snprintf(p2, 128, "%s/testing_list.txt", DATA_DIR);
    int n_vals = load_list(p1, va_ls, 16384), n_tels = load_list(p2, te_ls, 16384);

    mfcc_handle *mh = malloc(sizeof(mfcc_handle));
    float *wav = malloc(WAV_TARGET_SAMPLES * sizeof(float));
    int c_tr = 4096, c_va = 1024, n_tr = 0, n_va = 0;
    Sample *tr = malloc(c_tr * sizeof(Sample)), *va = malloc(c_va * sizeof(Sample));
    if (!mh || !wav || !tr || !va) return printf("Loi bo nho!\n"), 1;
    mfcc_init(mh);

    printf("=== Dataset: %s | Classes: %d ===\n[1/2] Nap du lieu:\n", DATA_DIR, N_CLS);
    for (int c = 0; c < N_CLS; c++) {
        char dp[128]; snprintf(dp, 128, "%s/%s", DATA_DIR, LABELS[c]);
        DIR *d = opendir(dp); if (!d) return printf("Loi mo %s\n", dp), 1;
        int kt = 0, kv = 0; struct dirent *e;
        while ((e = readdir(d))) {
            if (!strstr(e->d_name, ".wav")) continue;
            char rel[64], full[256];
            snprintf(rel, 64, "%s/%s", LABELS[c], e->d_name);
            if (has(rel, te_ls, n_tels)) continue;
            snprintf(full, 256, "%s/%s", dp, e->d_name);
            if (load_wav(full, wav) != 0) continue;
            if (has(rel, va_ls, n_vals)) {
                if (n_va >= c_va) va = realloc(va, (c_va *= 2) * sizeof(Sample));
                mfcc_extract_1s(mh, wav, va[n_va].mfcc); va[n_va++].y = c; kv++;
            } else {
                if (n_tr >= c_tr) tr = realloc(tr, (c_tr *= 2) * sizeof(Sample));
                mfcc_extract_1s(mh, wav, tr[n_tr].mfcc); tr[n_tr++].y = c; kt++;
            }
        }
        closedir(d);
        printf("  - %-8s: Train = %4d | Val = %4d\n", LABELS[c], kt, kv);
    }
    printf("  => Tong: Train = %d | Val = %d\n\n", n_tr, n_va);
    if (!n_tr || !n_va) return printf("Loi thieu du lieu!\n"), 1;

    int sep = (SAMPLES_PER_EPOCH != AUTO && SAMPLES_PER_EPOCH < n_tr) ? SAMPLES_PER_EPOCH : n_tr;
    int bs  = (BATCH != AUTO) ? BATCH : (sep < 1000 ? 16 : (sep < 12000 ? 32 : 64));
    int ep_n = (EPOCHS != AUTO) ? EPOCHS : (7000 / ((sep + bs - 1) / bs));
    if (EPOCHS == AUTO) ep_n = ep_n < 25 ? 25 : (ep_n > 80 ? 80 : ep_n);

    kws_model *m = calloc(1, sizeof(kws_model)), *g = calloc(1, sizeof(kws_model)), *mo = calloc(1, sizeof(kws_model)), *ve = calloc(1, sizeof(kws_model));
    kws_buffer *ws = calloc(1, sizeof(kws_buffer));
    int *idx = malloc(n_tr * sizeof(int)), best_ep = 0, step = 0;
    for (int i = 0; i < n_tr; i++) idx[i] = i;
    kws_init(m, 42); save_all(m);

    float best_va = -1.0f; srand(12345);
    printf("[2/2] Train (%d epochs | Samples/Ep=%d | Batch=%d | LR=%.4f):\n", ep_n, sep, bs, LR);

    for (int ep = 1; ep <= ep_n; ep++) {
        for (int i = n_tr - 1; i > 0; i--) { int j = rand() % (i + 1), t = idx[i]; idx[i] = idx[j]; idx[j] = t; }
        double loss = 0; int ok = 0, b = 0;
        for (int i = 0; i < sep; i++) {
            int k = idx[i];
            if (kws_fwd(m, ws, tr[k].mfcc, N_CLS, 1, NULL) == tr[k].y) ok++;
            loss += kws_bwd(m, ws, g, tr[k].mfcc, tr[k].y, N_CLS);
            if (++b == bs || i == sep - 1) { kws_update(m, g, mo, ve, b, LR, ++step); b = 0; }
            if ((i + 1) % (sep / 20 + 1) == 0 || i == sep - 1) {
                char bar[21]; int d = (i + 1) * 20 / sep;
                for (int x = 0; x < 20; x++) bar[x] = x < d ? '#' : '-';
                bar[20] = 0;
                printf("\rEp %2d/%d [%s] %3d%% | Loss: %.4f | TrAcc: %5.1f%%", ep, ep_n, bar, (i + 1) * 100 / sep, loss / (i + 1), 100.0 * ok / (i + 1));
                fflush(stdout);
            }
        }
        int vok = 0;
        for (int i = 0; i < n_va; i++) if (kws_fwd(m, ws, va[i].mfcc, N_CLS, 0, NULL) == va[i].y) vok++;
        float vacc = 100.0f * vok / n_va;
        if (vacc > best_va) { best_va = vacc; best_ep = ep; save_all(m); }
        printf(" | ValAcc: %5.2f%%\n", vacc);
    }

    _mkdir("../build"); _mkdir(ESP_OUT_DIR);
    cp("../include/mfcc.h", ESP_OUT_DIR "/mfcc.h");
    cp("../include/nn_layers.h", ESP_OUT_DIR "/nn_layers.h");
    cp(OUT_WEIGHTS, ESP_OUT_DIR "/model_weights.h");
    printf("\nKet luan: Best Epoch %d (ValAcc: %.2f%%) -> %s/\n", best_ep, best_va, ESP_OUT_DIR);

    free(mh); free(wav); free(tr); free(va); free(idx); free(m); free(g); free(mo); free(ve); free(ws);
    return 0;
}