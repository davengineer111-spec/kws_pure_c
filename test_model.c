#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../include/wav_reader.h"
#include "../include/mfcc.h"
#include "../include/nn_layers.h"
#include "../models/model_weights.h"

#ifndef KWS_DATA_DIR
    #define KWS_DATA_DIR  "../data"
    #define KWS_TEST_LIST "../data/testing_list.txt"
#endif

int main(void) {
    FILE *f = fopen(KWS_TEST_LIST, "r");
    if (!f) return printf("Loi: Khong mo duoc %s\n", KWS_TEST_LIST), 1;

    mfcc_handle *mh = malloc(sizeof(mfcc_handle));
    kws_buffer *buf = calloc(1, sizeof(kws_buffer));
    float *wav = malloc(WAV_TARGET_SAMPLES * sizeof(float)), mfcc[NN_IN_H][NN_IN_W], conf = 0;
    if (!mh || !buf || !wav) return printf("Loi bo nho!\n"), 1;
    mfcc_init(mh);

    int cm[KWS_NUM_CLASSES][KWS_NUM_CLASSES] = {0}, cnt[KWS_NUM_CLASSES] = {0}, tot = 0, ok = 0;
    double sum_c = 0;
    char line[128], full[256];

    while (fgets(line, sizeof(line), f)) {
        line[strcspn(line, "\r\n")] = 0;
        char *sl = strchr(line, '/');
        if (!sl) continue;
        *sl = 0;

        int y = -1;
        for (int i = 0; i < KWS_NUM_CLASSES; i++)
            if (strcmp(line, KWS_LABELS[i]) == 0) { y = i; break; }
        if (y < 0) continue;

        snprintf(full, sizeof(full), "%s/%s/%s", KWS_DATA_DIR, line, sl + 1);
        if (load_wav(full, wav) != 0) continue;

        mfcc_extract_1s(mh, wav, mfcc);
        int p = kws_fwd(&trained_model, buf, mfcc, KWS_NUM_CLASSES, 0, &conf);
        cm[y][p]++; cnt[y]++; tot++; sum_c += conf;
        if (p == y) ok++;
    }
    fclose(f);

    printf("Ket qua Test: Acc = %.2f%% (%d/%d) | Avg Conf = %.2f%%\n\n         ",
           tot ? 100.0 * ok / tot : 0.0, ok, tot, tot ? 100.0 * sum_c / tot : 0.0);
    for (int j = 0; j < KWS_NUM_CLASSES; j++) printf("%-8s", KWS_LABELS[j]);
    printf("| Acc\n");
    for (int i = 0; i < KWS_NUM_CLASSES; i++) {
        printf("%-9s", KWS_LABELS[i]);
        for (int j = 0; j < KWS_NUM_CLASSES; j++) printf("%-8d", cm[i][j]);
        printf("| %5.1f%%\n", cnt[i] ? 100.0 * cm[i][i] / cnt[i] : 0.0);
    }

    free(mh); free(buf); free(wav);
    return 0;
}