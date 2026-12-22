#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <conio.h>
#include <windows.h>
#include <mmsystem.h>

#include "../include/mfcc.h"
#include "../include/nn_layers.h"
#include "../models/model_weights.h"

/* ================= CAU HINH THU CAU & CHIA TU ================= */
#define SR                16000
#define WIN_LEN           16000   /* Khung chuan dau vao mang CNN (1.0s) */
#define HOP_LEN           800     /* 50ms / nhip thu am */
#define NUM_BUFS          16
#define MAX_UTT_LEN       (SR * 2)/* Ghi toi da 4.0s (du cho 5 tu) */
#define PRE_ROLL_LEN      2400    /* Giu 150ms truoc khi noi de khong mat am dau */
#define MAX_WORDS         5       /* Toi da 5 tu trong 1 cau */

#define MIC_START_RMS     0.008f  /* Nguong bat dau ghi cau */
#define MIC_END_SIL_HOPS  9       /* Im lang 9 x 50ms = 450ms -> chot cau */
#define MIC_CONF_THRESH   0.8f   /* Nguong tin cay moi tu */
#define MIC_AGC_TARGET    0.75f   /* Bien do dinh muc tieu */
#define MIC_AGC_MAX_GAIN  25.0f   /* He so khuech dai toi da */

/* Tham so tu dong cat am tiet (10ms/frame = 160 mau) */
#define ENV_FRAME         160
#define MIN_WORD_FRAMES   14      /* Tu ngan nhat ~140ms */
#define MAX_WORD_FRAMES   75      /* Tu dai nhat ~750ms */
#define VALLEY_MIN_GAP    18      /* 2 dinh am tiet cach nhau >= 180ms */
#define VALLEY_DIP_RATIO  0.38f   /* Diem lom <= 38% dinh nho hon thi cat */
/* =============================================================== */

static MMRESULT (WINAPI *pOpen)(LPHWAVEIN, UINT, LPCWAVEFORMATEX, DWORD_PTR, DWORD_PTR, DWORD);
static MMRESULT (WINAPI *pPrep)(HWAVEIN, LPWAVEHDR, UINT);
static MMRESULT (WINAPI *pUnprep)(HWAVEIN, LPWAVEHDR, UINT);
static MMRESULT (WINAPI *pAddBuf)(HWAVEIN, LPWAVEHDR, UINT);
static MMRESULT (WINAPI *pStart)(HWAVEIN);
static MMRESULT (WINAPI *pStop)(HWAVEIN);
static MMRESULT (WINAPI *pReset)(HWAVEIN);
static MMRESULT (WINAPI *pClose)(HWAVEIN);

static int init_winmm(void) {
    HMODULE d = LoadLibraryA("winmm.dll");
    if (!d) return 0;
    #define LD(p, nm) if (!(*(void**)&(p) = (void*)GetProcAddress(d, nm))) return 0
    LD(pOpen, "waveInOpen");             LD(pPrep, "waveInPrepareHeader");
    LD(pUnprep, "waveInUnprepareHeader"); LD(pAddBuf, "waveInAddBuffer");
    LD(pStart, "waveInStart");           LD(pStop, "waveInStop");
    LD(pReset, "waveInReset");           LD(pClose, "waveInClose");
    #undef LD
    return 1;
}

typedef struct {
    int start; /* chi so mau bat dau trong utt */
    int end;   /* chi so mau ket thuc trong utt */
} word_seg_t;

static void apply_agc(const float *in, float *out, int n) {
    float peak = 0.0f;
    for (int i = 0; i < n; i++) {
        float a = fabsf(in[i]);
        if (a > peak) peak = a;
    }
    float gain = (peak > 1e-5f) ? (MIC_AGC_TARGET / peak) : 1.0f;
    if (gain > MIC_AGC_MAX_GAIN) gain = MIC_AGC_MAX_GAIN;
    for (int i = 0; i < n; i++) {
        float v = in[i] * gain;
        out[i] = v > 1.0f ? 1.0f : (v < -1.0f ? -1.0f : v);
    }
}

/* Can giua doan tu [start..end] vao khung 1.0s (16000 mau) va AGC rieng tung tu */
static void center_and_agc(const float *utt, int s, int e, float *out1s) {
    memset(out1s, 0, WIN_LEN * sizeof(float));
    int len = e - s;
    if (len <= 0) return;
    if (len > WIN_LEN) {
        s += (len - WIN_LEN) / 2;
        len = WIN_LEN;
    }
    int offset = (WIN_LEN - len) / 2;
    apply_agc(utt + s, out1s + offset, len);
}

/* Tu dong chia cau thanh toi da MAX_WORDS tu dua tren khoang lang va diem lom nang luong */
static int split_words(const float *utt, int utt_len, word_seg_t *segs, int max_segs) {
    int n_frames = utt_len / ENV_FRAME;
    if (n_frames < MIN_WORD_FRAMES) return 0;

    float *env = calloc(n_frames, sizeof(float));
    float *sm  = calloc(n_frames, sizeof(float));
    if (!env || !sm) { free(env); free(sm); return 0; }

    float max_e = 0.0f;
    for (int i = 0; i < n_frames; i++) {
        double sq = 0.0;
        int base = i * ENV_FRAME;
        for (int j = 0; j < ENV_FRAME; j++) {
            float v = utt[base + j];
            sq += (double)v * v;
        }
        env[i] = sqrtf((float)(sq / ENV_FRAME));
        if (env[i] > max_e) max_e = env[i];
    }

    /* Lam muot 5 khung (50ms) de tranh cat nham nhieu nho */
    for (int i = 0; i < n_frames; i++) {
        float sum = 0.0f; int cnt = 0;
        for (int k = -2; k <= 2; k++) {
            int idx = i + k;
            if (idx >= 0 && idx < n_frames) { sum += env[idx]; cnt++; }
        }
        sm[i] = sum / cnt;
    }

    float act_th = max_e * 0.14f;
    if (act_th < 0.004f) act_th = 0.004f;

    /* Tim ranh gioi toan bo vung co giong noi */
    int g_start = 0, g_end = n_frames - 1;
    while (g_start < n_frames && sm[g_start] < act_th) g_start++;
    while (g_end > g_start && sm[g_end] < act_th) g_end--;
    if (g_end - g_start < MIN_WORD_FRAMES) { free(env); free(sm); return 0; }

    /* Tim cac dinh am tiet (local peaks) */
    int peaks[16], n_peaks = 0;
    for (int i = g_start + 2; i <= g_end - 2; i++) {
        if (sm[i] >= max_e * 0.28f &&
            sm[i] >= sm[i - 1] && sm[i] >= sm[i + 1] &&
            sm[i] >= sm[i - 2] && sm[i] >= sm[i + 2]) {
            if (n_peaks == 0 || (i - peaks[n_peaks - 1]) >= VALLEY_MIN_GAP) {
                if (n_peaks < 16) peaks[n_peaks++] = i;
            } else if (sm[i] > sm[peaks[n_peaks - 1]]) {
                peaks[n_peaks - 1] = i;
            }
        }
    }

    /* Tim cac diem cat (thung lung) giua 2 dinh lien tiep */
    int cuts[17], n_cuts = 0;
    cuts[n_cuts++] = (g_start > 3) ? (g_start - 3) : 0; /* bu them 30ms dau */
    for (int p = 0; p < n_peaks - 1 && n_cuts < max_segs; p++) {
        int a = peaks[p], b = peaks[p + 1];
        int min_idx = a;
        float min_v = sm[a];
        for (int i = a + 1; i < b; i++) {
            if (sm[i] < min_v) { min_v = sm[i]; min_idx = i; }
        }
        float ref = (sm[a] < sm[b]) ? sm[a] : sm[b];
        /* Cat neu co thung lung ro rang hoac doan dai hon MAX_WORD_FRAMES */
        if (min_v <= ref * VALLEY_DIP_RATIO || (min_idx - cuts[n_cuts - 1]) >= MAX_WORD_FRAMES) {
            cuts[n_cuts++] = min_idx;
        }
    }
    cuts[n_cuts++] = (g_end + 3 < n_frames) ? (g_end + 3) : (n_frames - 1);

    /* Tao danh sach doan hop le (toi da max_segs) */
    int n_segs = 0;
    for (int i = 0; i < n_cuts - 1 && n_segs < max_segs; i++) {
        int sf = cuts[i], ef = cuts[i + 1];
        while (sf < ef && sm[sf] < act_th * 0.7f) sf++;
        while (ef > sf && sm[ef] < act_th * 0.7f) ef--;
        if (ef - sf >= MIN_WORD_FRAMES) {
            int s = (sf > 2) ? (sf - 2) * ENV_FRAME : 0;
            int e = (ef + 2 < n_frames) ? (ef + 2) * ENV_FRAME : utt_len;
            segs[n_segs].start = s;
            segs[n_segs].end   = e;
            n_segs++;
        }
    }

    free(env);
    free(sm);
    return n_segs;
}

static void print_vu(float h_rms, int recording, int utt_len) {
    int bars = (int)(h_rms * 600.0f);
    if (bars > 15) bars = 15;
    char vu[16];
    for (int i = 0; i < 15; i++) vu[i] = (i < bars) ? '|' : '.';
    vu[15] = '\0';
    if (recording)
        printf("\rMIC [%s] DANG THU CAU... (%.2fs)   ", vu, (float)utt_len / SR);
    else
        printf("\rMIC [%s] RMS:%.3f (Cho cau...)   ", vu, h_rms);
    fflush(stdout);
}

int main(void) {
    if (!init_winmm()) return printf("[LOI] Khong nap duoc winmm.dll!\n"), 1;

    mfcc_handle *mh = malloc(sizeof(mfcc_handle));
    kws_buffer *buf = calloc(1, sizeof(kws_buffer));
    float *utt_buf  = calloc(MAX_UTT_LEN, sizeof(float));
    float *pre_buf  = calloc(PRE_ROLL_LEN, sizeof(float));
    float *proc1s   = calloc(WIN_LEN, sizeof(float));
    int16_t (*pcm)[HOP_LEN] = calloc(NUM_BUFS, sizeof(*pcm));
    WAVEHDR hdr[NUM_BUFS]   = {0};
    if (!mh || !buf || !utt_buf || !pre_buf || !proc1s || !pcm)
        return printf("[LOI] Thieu bo nho!\n"), 1;
    mfcc_init(mh);

    WAVEFORMATEX wfx = {WAVE_FORMAT_PCM, 1, SR, SR * 2, 2, 16, 0};
    HWAVEIN hwi = NULL;
    if (pOpen(&hwi, WAVE_MAPPER, &wfx, 0, 0, CALLBACK_NULL) != MMSYSERR_NOERROR)
        return printf("[LOI] Khong mo duoc microphone!\n"), 1;

    for (int i = 0; i < NUM_BUFS; i++) {
        hdr[i].lpData = (LPSTR)pcm[i];
        hdr[i].dwBufferLength = HOP_LEN * sizeof(int16_t);
        pPrep(hwi, &hdr[i], sizeof(WAVEHDR));
        pAddBuf(hwi, &hdr[i], sizeof(WAVEHDR));
    }
    pStart(hwi);

    int sil_idx = -1, next = 0, tick = 0;
    int recording = 0, utt_len = 0, sil_hops = 0;
    for (int i = 0; i < KWS_NUM_CLASSES; i++)
        if (!strcmp(KWS_LABELS[i], "silence")) sil_idx = i;

    printf("KWS DA TU (Toi da %d tu/cau) | Nhan 'q' de thoat...\n", MAX_WORDS);

    float mfcc[NN_IN_H][NN_IN_W];
    word_seg_t segs[MAX_WORDS];
    while (1) {
        if (_kbhit()) { int c = _getch(); if (c == 'q' || c == 'Q' || c == 27) break; }

        int idx = -1;
        for (int k = 0; k < NUM_BUFS; k++) {
            int c = (next + k) % NUM_BUFS;
            if (hdr[c].dwFlags & WHDR_DONE) { idx = c; break; }
        }
        if (idx < 0) { Sleep(5); continue; }

        float hop_f[HOP_LEN];
        double h_sq = 0.0;
        int n_rec = (int)(hdr[idx].dwBytesRecorded / sizeof(int16_t));
        if (n_rec > HOP_LEN) n_rec = HOP_LEN;
        for (int i = 0; i < HOP_LEN; i++) {
            float s = (i < n_rec) ? (pcm[idx][i] / 32768.0f) : 0.0f;
            hop_f[i] = s;
            h_sq += (double)s * s;
        }
        hdr[idx].dwFlags &= ~WHDR_DONE;
        pAddBuf(hwi, &hdr[idx], sizeof(WAVEHDR));
        next = (idx + 1) % NUM_BUFS;
        tick++;

        float h_rms = sqrtf((float)(h_sq / HOP_LEN));

        if (!recording) {
            /* Luon giu 150ms gan nhat vao pre_buf */
            memmove(pre_buf, pre_buf + HOP_LEN, (PRE_ROLL_LEN - HOP_LEN) * sizeof(float));
            memcpy(pre_buf + (PRE_ROLL_LEN - HOP_LEN), hop_f, HOP_LEN * sizeof(float));

            if (h_rms >= MIC_START_RMS) {
                recording = 1;
                sil_hops = 0;
                memcpy(utt_buf, pre_buf, PRE_ROLL_LEN * sizeof(float));
                utt_len = PRE_ROLL_LEN;
            }
        } else {
            if (utt_len + HOP_LEN <= MAX_UTT_LEN) {
                memcpy(utt_buf + utt_len, hop_f, HOP_LEN * sizeof(float));
                utt_len += HOP_LEN;
            }

            if (h_rms < MIC_START_RMS * 0.7f) sil_hops++;
            else sil_hops = 0;

            /* Chot cau khi im lang du 450ms hoac day bo dem 4.0s */
            if (sil_hops >= MIC_END_SIL_HOPS || utt_len >= MAX_UTT_LEN) {
                int n_words = split_words(utt_buf, utt_len, segs, MAX_WORDS);
                if (n_words > 0) {
                    printf("\r[%06.2fs] (%d tu):", tick * 0.05f, n_words);
                    for (int w = 0; w < n_words; w++) {
                        center_and_agc(utt_buf, segs[w].start, segs[w].end, proc1s);
                        mfcc_extract_1s(mh, proc1s, mfcc);
                        float conf = 0.0f;
                        int pred = kws_fwd(&trained_model, buf, mfcc, KWS_NUM_CLASSES, 0, &conf);
                        if (pred != sil_idx && conf >= MIC_CONF_THRESH) {
                            printf(" %s(%.0f%%)", KWS_LABELS[pred], conf * 100.0f);
                        } else {
                            printf(" ?(%s:%.0f%%)", KWS_LABELS[pred], conf * 100.0f);
                        }
                    }
                    printf("                              \n");
                }
                recording = 0;
                utt_len = 0;
                sil_hops = 0;
                memset(pre_buf, 0, PRE_ROLL_LEN * sizeof(float));
            }
        }

        print_vu(h_rms, recording, utt_len);
    }

    printf("\n");
    pStop(hwi); pReset(hwi);
    for (int i = 0; i < NUM_BUFS; i++) pUnprep(hwi, &hdr[i], sizeof(WAVEHDR));
    pClose(hwi);
    free(mh); free(buf); free(utt_buf); free(pre_buf); free(proc1s); free(pcm);
    return 0;
}