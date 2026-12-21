//INCLUDE GUARD & INCLUDE
#ifndef MFCC_H // neu MFCC_H chua duoc dinh nghia khi bien dich
#define MFCC_H // preprocessor dinh nghia MFCC_H

#include<stdio.h> // thu vien vao ra co ban
#include<stdint.h> // thu vien cau hinh do dai kieu du lieu
#include<string.h> // thu vien cac lenh thao tac chuoi
#include<math.h> // thu vien cac ham toan hoc

//DEFINE CONSTANTS
#define MFCC_SAMPLE_RATE      16000      // 16000Hz
#define MFCC_TOTAL_SAMPLES    16000      // 16000Hz*1s=16000 mau
#define MFCC_FRAME_LEN        400        // 16000Hz*25ms = 400 mau moi frame
#define MFCC_FRAME_STEP       160        // 16000Hz*10ms = 160 mau trung frame
#define MFCC_FFT_SIZE         512        // 512 = 400 len + 112 zero padding diem tin hieu dau vao FFT (sau roi rac + framing + Hamming + zero padding)
#define MFCC_NUM_BINS         (MFCC_FFT_SIZE/2 + 1)// loai bo mot nua diem anh bi doi xung guong truoc khi tinh pho cong suat
#define MFCC_NUM_MEL_FILTERS  26         // M = 26 tam giac Mel
#define MFCC_NUM_COEFFS       13         // 13 he so MFCC (c0,c1,...,c12)

#define MFCC_NUM_FRAMES       ((MFCC_TOTAL_SAMPLES - MFCC_FRAME_LEN)/MFCC_FRAME_STEP+1) // tong so khung = (tong so mau - so mau trong mot khung)/buoc truot+1

#define MFCC_FREQ_MIN         0.0f       // tan so khoi phuc toi thieu
#define MFCC_FREQ_MAX         8000.0f    // tan so khoi phuc toi da
#define MFCC_PRE_EMPH         0.97f      // he so loc thong cao pre-emphasis 
#define MFCC_LOG_FLOOR        1e-10f     // d(ln(x + MFCC_LOG_FLOOR))/dx = 1/(x + MFCC_LOG_FLOOR) => chong chia cho 0
#define MFCC_PI               3.14159265358979323846f

//MFCC_HANDLE STRUCT
typedef struct{ // chua cac cau truc can goi lai nhieu lan
    float hamming_win[MFCC_FRAME_LEN]; // mang chieu dai hamming window
    uint16_t mel_bin_start[MFCC_NUM_MEL_FILTERS]; // mang vi tri cac chan trai tam giac Mel; 257 diem can toi thieu 2^9=512 de bieu dien gia tri => chon uint16_t
    uint16_t mel_bin_end[MFCC_NUM_MEL_FILTERS]; // mang vi tri cac chan phai tam giac Mel
    float mel_weights[MFCC_NUM_MEL_FILTERS][MFCC_NUM_BINS]; // ma tran trong so bo loc Mel tuong ung voi 257 diem pho cong xuat
    float dct_matrix[MFCC_NUM_COEFFS][MFCC_NUM_MEL_FILTERS]; // ma tran tinh DCT nhan phan phoi voi L(m) de duoc cn

    float fft_real[MFCC_FFT_SIZE]; // mang luu phan thuc cua X[k]
    float fft_imag[MFCC_FFT_SIZE]; // mang luu phan ao cua X[k]

    int is_initialized; // co trang thai da khoi tao
}mfcc_handle;

//HAM CHUYEN DOI Hz <-> Mel
static inline float hz_to_mel(float hz){ //static: boi han ham cuc bo cho tung file .c da #include<mfcc.h>, tranh chong chap loi goi ham; inline: dan thang cong thuc vao noi khoi khong thong qua co che goi ham
    return 2595.0f*log10f(1.0f+hz/700.0f); //chuyen doi tu Hz sang mel
}
static inline float mel_to_hz(float mel){
    return 700.0f*(powf(10.0f,mel/2595.0f)-1.0f); // chuyen doi tu mel sang Hz
}

//HAM TINH FFT RADIX-2 THUAN C
static inline void mfcc_fft_radix2(float *real,float *imag, int n){ // input: *real - phan thuc x[k] va X[k]; *imag - phan ao x[k] va X[k]; n so mau moi frame da qua xu ly (512 = 400+112);
    // 1. Dao bit sap xep thu tu cac mang he so mau
    int j=0; // bien giu gia tri dao bit cua i
    for(int i=0;i<n-1;i++){ //vong lap thuc hien den het n mau dau vao cua FFT
        if(i<j){ // neu i<j hoan doi vi tri phan thuc va phan ao
            float temp_r=real[i];real[i]=real[j];real[j]=temp_r; // doi cho phan thuc cua mau thu i va j cho nhau
            float temp_i=imag[i];imag[i]=imag[j];imag[j]=temp_i; // doi cho phan ao cua mau thu i va j cho nhau
        }
        int k=n/2; // dich bit cua n sang phai 1 vi tri 10000000(512)-->100000000(256) hay k=n/2
        while(k<=j){ // kiem tra xem tai vi tri bit 1 cua k bit cua j co phai la 1 khong
            j-=k;// neu bang 1 thi xoa bit 1 do cua j
            k=k/2; // dich bit cua k sang phai 1 vi tri
        }
        j+=k; // cap nhat lai j de hoi tu day
    }// Ket qua: (a0,a1,a2,a3,a4,a5,a6,a7)-->(a0,a4,a2,a6,a1,a5,a3,a7)
    // 2. Tinh toan Butterfly
    for(int step=1;step<n;step*=2){ // kich thuoc canh buom (gap doi sau khi tinh toan xong mot tang)
        int jump=step*2; // buoc gop diem de tinh (jump = n trong Aj,n); n = 2^p
        float angle_step=-MFCC_PI/(float)step; // goc quay co so cho moi tang (giua 2 diem lien tiep tren duong tron phuc)

        for(int group=0;group<step;group++){ // moi tang xu ly tren duong tron phuc co jump diem can don vi, group chi thi thu tu cac diem (chi lay mot nua so diem (group<step), cac diem con lai doi xung qua tam duong tron)
            float wr=cosf(group*angle_step); // vi tri diem wi,n tren duong tron duoc tinh bang i goc xoay co so tinh tu 0 do, cos de lay phan thuc
            float wi=sinf(group*angle_step); // vi tri diem wi,n tren duong tron duoc tinh bang i goc xoay co so tinh tu 0 do, sin de lay phan ao

            for(int pair=group;pair<n;pair+=jump){ // pair(dau vao tren cua canh buom) bat dau tu diem group; pair nho hon tong mau; pair nhay khoi bang jump(pair,match,group,step,jump deu la chi so mang chua mau dau vao x[k] = Re(x[k] + i*Im(x[k])))
                int match=pair+step; // match(dau vao duoi cua canh buom) cach pair 1 step
                float tr=wr*real[match]-wi*imag[match]; // T=W*X_old[match] (real)
                float ti=wr*imag[match]+wi*real[match]; // T=W*X_old[match] (imag)

                real[match]=real[pair]-tr;// X_new[match]=X_old[pair]-T (real)
                imag[match]=imag[pair]-ti;// X_new[match]=X_old[pair]-T (imag)
                real[pair]+=tr;// X_new[pair]=X_old[pair]+T (real)
                imag[pair]+=ti;// X_new[pair]=X_old[pair]+T (imag)
            }
        }
    }
}

// HAM KHOI TAO BANG TRA CUU
static inline int mfcc_init(mfcc_handle *handle){ // ham noi bo, gan thang gia tri kieu so nguyen int; dau vao la con tro hieu mfcc_handle
    if(handle == NULL) return -1; //neu dia chi chon tro bang NULL tra ve -1
    memset(handle,0,sizeof(mfcc_handle));// dat toan bo gia tri cua vung nho duoc con tro handle tro den bang 0

    // 1. Cua so Hamming 400 diem
    for(int i=0;i<MFCC_FRAME_LEN;i++){ //moi frame la mot vecto 400 gia tri mau
        handle->hamming_win[i]=0.54f-0.46f*cosf((2.0f*MFCC_PI*i)/(MFCC_FRAME_LEN-1)); // con tro handle truy xuat vao phan tu thu i va tinh toan lai bang cong thuc Hamming Window
    }

    // 2. Tao 26 tam giac Mel
    float mel_min=hz_to_mel(MFCC_FREQ_MIN); // chuyen doi tan so be nhat trong mien Hz sang mien Mel
    float mel_max=hz_to_mel(MFCC_FREQ_MAX); // chuyen doi tan so lon nhat trong mien Hz sang mien Mel
    float mel_step=(mel_max-mel_min)/(MFCC_NUM_MEL_FILTERS+1); // chia khoang vua nhan duoc trong mien Mel thanh 27 khoang (vi tam giac co chong lan, tam giac dau tien ton 2 khoang)

    uint16_t bin_points[MFCC_NUM_MEL_FILTERS+2]; // tao mang luu cac chan tam giac cua bo loc Mel
    for(int m=0;m<MFCC_NUM_MEL_FILTERS+2;m++){ // vong lap duyen qua cac diem la chan tam giac bo loc Mel
        float hz_pt= mel_to_hz(mel_min+m*mel_step); // bien doi tung diem trong mien Mel da chia doan ve mien Hz
        bin_points[m]=(uint16_t)floorf((MFCC_FFT_SIZE+1)*hz_pt/MFCC_SAMPLE_RATE); // lam tron gia tri hz_pt vua tinh duoc ve cac vi tri gan nhat tren mang P[k]
        if(bin_points[m]>= MFCC_NUM_BINS){ // neu gia tri vuot ngoai khoang chi so cua mang P[k]
            bin_points[m]= MFCC_NUM_BINS-1;// gan gia tri do bang gia tri chi so lon nhat-1
        }
    } 

    for(int m=0;m<MFCC_NUM_MEL_FILTERS;m++){ // vong lap den tao cac tam giac dua vao bin points da tinh o tren
        uint16_t left=bin_points[m]; // chan ben trai tam giac
        uint16_t center=bin_points[m+1]; // dinh tam giac
        uint16_t right=bin_points[m+2]; // chan ben phai tam giac

        handle->mel_bin_start[m]=left; // luu lai vi tri cac chan trai cua tam giac Mel vao mang
        handle->mel_bin_end[m]=right; // luu lai vi tri cac chan phai cua tam giac Mel vao mang

        for(uint16_t k=left;k<center;k++){ // voi moi bo loc m, mang trong so duoc tao boi gia tri trong cac mang 257 phan tu chi so k
            if(center>left){ // neu gia tri dinh lon hon day trai
                handle->mel_weights[m][k]=(float)(k-left)/(float)(center-left); // tinh toan trong so mat trai tam giac
            }
        }
        for(uint16_t k=center;k<=right;k++){ // voi moi bo loc m, mang trong so duoc tao boi gia tri trong cac mang 257 phan tu chi so k
            if(right>center){ // neu gia tri day phai lon hon dinh
                handle->mel_weights[m][k]=(float)(right-k)/(float)(right-center); // tinh toan trong so mat phai tam giac
            }else if(k==center){ // truong hop right==center
                handle->mel_weights[m][k]=1.0f; // dat trong so center len 1.0f (max)
            }
        }
    }

    // 3. Ma tran DCT-II
    for(int n=0;n<MFCC_NUM_COEFFS;n++){ // n la dac trung trich suat duoc cua moi frame
        for(int m=0;m<MFCC_NUM_MEL_FILTERS;m++){ // m la gia tri Logarit dau vao
            handle->dct_matrix[n][m]=cosf((MFCC_PI*n*(m+0.5f))/MFCC_NUM_MEL_FILTERS); // cong thuc Decrete Cosin Transform cho tung phan tu trong ma tran
        }
    }

    handle->is_initialized=1; // dat co khoi tao len 1 bao rang ham khoi tao da khoi tao thanh cong
    return 0;
}

// HAM TINH 13 HE SO MFCC CHO 1 FRAME
static inline void mfcc_compute_frame(mfcc_handle *handle,const float *in_frame, float *out_mfcc){  // tao ham moi bo, gan thang gia tri kieu void; dau vao: con tro kieu mfcc_handle handle, con tro hang so float in_frame, con tro kieu float out_mfcc
    // Buoc 1: Loc thong cao Pre-emphasis + Nhan cua so Hamming + zero padding du 512 gia tri
    handle->fft_real[0]=in_frame[0]*handle->hamming_win[0]; // phan tu dau tien giu nguyen
    handle->fft_imag[0]=0.0f;
    for(int i=1;i<MFCC_FRAME_LEN;i++){ // vong lap chay het chieu dai frame
        float pre_emph=in_frame[i]-MFCC_PRE_EMPH*in_frame[i-1]; // loc thong cao y[n] = x[n] - 0.95*x[n-1]
        handle->fft_real[i]=pre_emph*handle->hamming_win[i]; // nhan phan thuc sau loc voi hamming window
        handle->fft_imag[i]=0.0f; // x[k] la so thuc nen phan ao bang 0
    }
    for(int i=MFCC_FRAME_LEN;i<MFCC_FFT_SIZE;i++){ // vong lap chay tu cuoi frame den khi du 512 phan tu
        handle->fft_real[i]=0.0f;// dem 0 vao phan thuc den khi du 512 phan tu
        handle->fft_imag[i]=0.0f;// dem 0 vao phan ao den khi du 512 phan tu
    }

    //Buoc 2: Tinh FFT 
    mfcc_fft_radix2(handle->fft_real,handle->fft_imag,MFCC_FFT_SIZE); // lay gia tri phan thuc, phan ao cua x[k] da bien doi o tren thay vao ham, cung voi chieu dai mang x[k] da qua zero padding

    //Buoc3: Tinh pho cong xuat P[k]
    float power_spectrum[MFCC_NUM_BINS]; // tao mang luu pho cong suat cho 257 diem (chi tinh cho n/2+1 diem ban dau khong tinh cac diem doi xung guong qua tan so Nyquist)
    float inv_fft_size=1.0f/(float)MFCC_FFT_SIZE;// tao hang so invert FFT size(512) de giam luong tinh toan vong lap
    for(int k=0;k<MFCC_NUM_BINS;k++){// tao vong lap chay het 257 diem
        float re=handle->fft_real[k];// lay phan thuc cua x[k]
        float im=handle->fft_imag[k];// lay phan ao cua x[k]
        power_spectrum[k]=(re*re+im*im)*inv_fft_size; // tinh pho cong suat voi moi diem k[x]; luu vao mang power_spectrum p[k]
    }

    //Buoc 4&5: Loc Mel & Logarit
    float log_mel[MFCC_NUM_MEL_FILTERS]; // tao mang luu cac gia tri L(m) sau tinh toan
    for(int m=0;m<MFCC_NUM_MEL_FILTERS;m++){ // tao vong lap duyet qua tat ca bo loc Mel
        float mel_energy=0.0f; // tao bien gan gia tri pho nang luong sau khi qua bo loc mel
        for(uint16_t k=handle->mel_bin_start[m];k<=handle->mel_bin_end[m];k++){ // tao vong lap duyet qua tung bo trong so cua bo loc Mel
            mel_energy+=power_spectrum[k]*handle->mel_weights[m][k];// nhan tuong ung tung phan tu trong mang P[k] voi mang trong so bo loc Mel de thu duoc gia tri nang luong S[m]
        }
        log_mel[m]=logf(mel_energy+MFCC_LOG_FLOOR);// logarit cac gia tri nang luong S[m] thu duoc tu bo loc Mel de duoc mang L[m]
    }

    //Buoc 6: Bien doi DCT-II 
    for(int n=0;n<MFCC_NUM_COEFFS;n++){ // tao vong lap duyet qua 13 phan tu dac trung cn
        float sum=0.0f;// tao bien sum truoc khi di vao tinh toan vong lap
        for(int m=0;m<MFCC_NUM_MEL_FILTERS;m++){// tao vong lap duyet qua toan bo phan tu L(m) ung voi moi mot mang trong so DCT-II
            sum+=log_mel[m]*handle->dct_matrix[n][m];// nhan tuong ung va cong don gia tri cua mang L(m) voi trong so DCT_II thu duoc cn
        }
        out_mfcc[n]=sum; // ghi ket qua thu dc vao mang dau ra out_mfcc
    }   
}

// HAM CHUAN HOA DAU RA MOI KENH
static inline void mfcc_normalize(float m[MFCC_NUM_FRAMES][MFCC_NUM_COEFFS]){ //dau vao: ma tran dac trung dau ra cho toan file am thanh 1s
    for(int c=0;c<MFCC_NUM_COEFFS;c++){// duyet qua toan bo dac trung moi cot cua ma tran ra
        double s=0.0,sq=0.0; // bien luu tong cac gia tri cua mot dac trung moi frame, bien luu tong binh phuong gia tri cua mot dac trung moi frame
        for(int f=0;f<MFCC_NUM_FRAMES;f++){
            s+=m[f][c]; // cong don gia tri cua mot dac trung 
            sq+=(double)m[f][c]*m[f][c]; // con don binh phuong gia tri cua mot dac trung
        }
        float mean=(float)(s/MFCC_NUM_FRAMES); // tinh gia tri trung binh cua mot dac trung
        float std=sqrtf((float)(sq/MFCC_NUM_FRAMES-mean*mean)+1e-6f); // tinh do lech chuan cua mot dac trung
        for(int f=0;f<MFCC_NUM_FRAMES;f++){// duyet qua toan bo cac frame
            m[f][c]=(m[f][c]-mean)/std;// chuyen ve phan bo quanh gia tri 0 va co truc hoanh ve 1 don vi
        }   
    }
}

// HAM TRICH XUAT MA TRAN DAC TRUNG CHO DOAN AM THANH 1s
static inline int mfcc_extract_1s(mfcc_handle *handle,const float *audio_buffer,float out_matrix[MFCC_NUM_FRAMES][MFCC_NUM_COEFFS]){ // tao ham noi bo gan thang gia tri kieu int; dau vao con tro keu mfcc_handle handle, con tro hang so float audio_buffer, ma tran so thuc out_matrix
    if(handle == NULL || handle->is_initialized==0 || audio_buffer == NULL || out_matrix == NULL){ // neu con tro handle bang NULL hoac MFCC chua khoi tao hoac con tro audio_buffer bang NULL hoac ma tran out_matrix bang NULL
        return -1; // tra lai -1 bao ham loi
    }
    for(int f=0;f<MFCC_NUM_FRAMES;f++){ // tao vong lap duyet qua hang cua ma tran out_matix
        mfcc_compute_frame(handle,&audio_buffer[f*MFCC_FRAME_STEP],out_matrix[f]);// tinh toan thong so dac trung dau ra cho moi frame nhan tu audio_buffer, ghi toan bo vao tung hang cua ma tran out_matrix
    }
    mfcc_normalize(out_matrix);// chuan hoa Z-score cho ma tran dau ra
    return 0; // tra ve 0 ket thuc ham
}
#endif // MFCC_H