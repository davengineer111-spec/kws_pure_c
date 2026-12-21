//INCLUDE GUARDS & INCLUDE
#ifndef NN_LAYERS_H //neu nhan chua duoc dinh nghia
#define NN_LAYERS_H // dinh nghia nhan

#include <stdlib.h> // stadard library lay ca ham rand(),srand()
#include <string.h> // thu vien xu ly chuoi
#include <math.h> // thu vien cong thuc toan
#include <float.h> // thu vien lay FLOATDING-POINT LIMIT
#include "mfcc.h" // goi file mfcc.h

//DEFINE CONSTANTS
#define NN_IN_H MFCC_NUM_FRAMES // Heights mang dau vao bang so khung thoi gian trich xuat dac trung mfcc trong mot file am thanh
#define NN_IN_W MFCC_NUM_COEFFS // Widths mang dau vao bang so dac trung trich xuat duoc trong moi frame
#define NN_CONV1_C 16 // so kernel cua tang tich chap thu nhat; so dac ma tran dac trung (kenh - channels) dau ra sau khi qua conv1
#define NN_POOL1_H (NN_IN_H/2) // Heights pooling 1 bang mot nua Heights dau vao
#define NN_POOL1_W (NN_IN_W/2) // Weights pooling 1 bang mot nua Weights dau vao
#define NN_CONV2_C 32 // so kernel tang tich chap thu hai; so ma tran dac trung (kenh - channels) dau ra sau khi qua conv2
#define NN_POOL2_H (NN_POOL1_H/2) // Heights pooling 2 bang mot nua Heights pooling 1
#define NN_POOL2_W (NN_POOL1_W/2) // Weights pooling 2 bang mot nua Weights pooling 1
#define NN_FLAT_DIM (NN_POOL2_H*NN_POOL2_W*NN_CONV2_C) // tong so phan tu sau khi trai phang out_pool2 (24*3*32 = 2304) de dua thang vao dense1
#define NN_DENSE1_DIM 32 // so neurons cua dense 1

#ifndef NN_MAX_CLASSES
#define NN_MAX_CLASSES 16 // so nhan toi da dau ra
#endif

#define NN_LEAKY_ALPHA 0.1f // he so doc Leaky ReLU

// KWS_MODEL STRUCT
typedef struct{
    float w_conv1[NN_CONV1_C*9]; // weights cua kernel 1 (ma tran 3x3 = 9)
    float b_conv1[NN_CONV1_C]; // bias cua conv1 
    float w_conv2[NN_CONV2_C*9*NN_CONV1_C]; // weights cua kernel 2 (ma tran 3x3=9;16 channels)
    float b_conv2[NN_CONV2_C]; // bias cua conv2
    float w_dense1[NN_DENSE1_DIM*NN_FLAT_DIM]; // weights cua dense1 (so neuron * so dau vao sau trai phang = 32*2304 ket noi)
    float b_dense1[NN_DENSE1_DIM]; // bias cua dense1
    float w_dense2[NN_MAX_CLASSES*NN_DENSE1_DIM]; // weights cua dense2 (so neuron * so dau vao = so ket noi)
    float b_dense2[NN_MAX_CLASSES]; // bias cua dense2
}kws_model;

// KWS_BUFFER STRUCT
typedef struct{
    float out_conv1[NN_IN_H*NN_IN_W*NN_CONV1_C]; // mang luu gia tri ra sau khi qua conv1 va ReLU1
    float out_pool1[NN_POOL1_H*NN_POOL1_W*NN_CONV1_C]; // mang luu gia tri ra sau khi qua pooling 1
    int max_idx1[NN_POOL1_H*NN_POOL1_W*NN_CONV1_C]; //mang luu toa do gia tri lon nhat tren mang dau vao truoc khi loc qua pooling 1

    float out_conv2[NN_POOL1_H*NN_POOL1_W*NN_CONV2_C]; // mang luu gia tri ra sau khi qua conv2 va ReLU2
    float out_pool2[NN_POOL2_H*NN_POOL2_W*NN_CONV2_C]; // mang luu gia tri ra sau khi qua pooling 2 (trai phang san theo chieu dai NN_FLAT_DIM)
    int max_idx2[NN_POOL2_H*NN_POOL2_W*NN_CONV2_C]; // mang luu toa do gia tri lon nhat tren mang dau vao truoc khi loc qua pooling 2

    float out_dense1[NN_DENSE1_DIM]; // mang luu gia tri dau ra sau khi qua dense1
    float out_dense2[NN_MAX_CLASSES]; // mang luu gia tri dau ra sau khi qua dense2
    float out_softmax[NN_MAX_CLASSES]; // mang luu gia tri dau ra sau khi qua softmax
    
    // back propagation gradients
    float grad_dense2[NN_MAX_CLASSES]; // cap nhat gia tri dua vao sai so tu cost function; gui sai so cho lop truoc
    float grad_dense1[NN_DENSE1_DIM]; // cap nhat gia tri dua vao sai so cua cac lop sau; gui sai so cho cac lop truoc
    float grad_pool2[NN_POOL2_H*NN_POOL2_W*NN_CONV2_C]; // nhan truc tiep sai so tu dense1 va phan phoi lai ve dung vi tri trong khoi ma tran day du o lop truoc
    float grad_conv2[NN_POOL1_H*NN_POOL1_W*NN_CONV2_C]; // nhan gia tri sai so tu khoi ma tran cua lop sau sau khi da loc qua ReLU2; nhan tuong ung voi khoi ma tran dau vao de duoc pho cap nhat; cong don vao kernel 2 khi quet qua toan khoi de cap nhat gia tri; gui sai so den cac lop truoc
    float grad_pool1[NN_POOL1_H*NN_POOL1_W*NN_CONV1_C]; // nhan gia tri sai so tu khoi ma tran rut gon cua lop sau; phan phoi lai ve dung vi tri trong khoi ma tran day du o lop truoc
    float grad_conv1[NN_IN_H*NN_IN_W*NN_CONV1_C]; // nhan gia tri sai so tu khoi ma tran cua lop sau sau khi da loc qua ReLU1; nhan tuong ung voi khoi ma tran dau vao de duoc pho cap nhat; cong dong vao kernel 1 khi quet qua toan khoi de cap nhat gia tri
}kws_buffer;

// HAM KHOI TAO KWS
static inline void kws_init(kws_model *m, unsigned int seed){ // ham khoi tao gia tri cho kws model; dau tao con tro kieu struct kws_model m; bien x kieu du lieu nguyen khong dau de tao seed cho ham srand()
    srand(seed); // tao seed cho lam srand de duoc mau ngau nhien moi lan chay
    memset(m,0,sizeof(kws_model)); // dat toan bo gia tri con tro m ban dau bang 0;
    struct{float *w;int fan_in,n;}  // khai bao struct co dau vao: con tro kieu float w; bien kieu nguyen fan_in la so luong dau vao cua mot neuron trong moi lop tuong ung; bien kieu nguyen n la so trong so trong lop tuong ung
    layer[]={ // khai bao mang layer kieu struct vua dinh nghia
        {m->w_conv1,9,NN_CONV1_C*9}, // tro den phan tu dau tien mang w_conv1; so luong dau vao mot neuron la 3x3x1=9; so trong so toan bo 16 kernel 1 la 9*16=144
        {m->w_conv2,9*NN_CONV1_C,  NN_CONV2_C*9*NN_CONV1_C}, // tro den phan tu dau tien mang w_conv2; so luong dau vao mot neuron la 3x3x16=144; so trong so toan bo 32 kernel 2 la 32*144=4608
        {m->w_dense1,NN_FLAT_DIM,NN_DENSE1_DIM*NN_FLAT_DIM},  // tro den phan tu dau tien mang w_dense1; so luong dau vao mot neuron la 24*3*32=2304; so luong trong so toan bo 32 neuron trong dense1 la 32*2304=73728
        {m->w_dense2,NN_DENSE1_DIM,NN_MAX_CLASSES*NN_DENSE1_DIM} // tro den phan tu dau tien mang w_dense2; so luong dau vao mot neuron la 32; so luong trong so toan bo 36 neuron trong dense 2 la 36*32=1152
    };

    for(int l=0;l<4;l++){ // tao vong lap duyet qua toan bo 4 lop 
        float std=sqrtf(2.0f/(float)layer[l].fan_in); // ham co gia tri khoi tao dua tren luong ket noi dau vao cua mot neuron
        for(int i=0;i<layer[l].n;i++){ // vong lap duyet qua tat ca cac trong so trong moi lop de khoi tao gia tri ngau nhien
            float s=0.0f; // bien luu gia tri ngau nhien cua rand() qua tinh chinh
            for(int k=0;k<12;k++) s+=(float)rand()/((float)RAND_MAX+1.0f); // ki thuat Irwin–Hall keo gia tri tao ra cua rand() tap trung theo phan phoi Gaussian
            layer[l].w[i]=(s-6.0f)*std; // gia tri ngau nhien duoc tao tuan theo phan phoi gauss trong doan [-6;6] va bi co lai theo std phu thuoc luong ket noi cua mot neuron tren lop tuong ung  
        } 
    }
}

// HAM CONV2D 3X3 + RELU (FORWARD & BACKWARD)
static inline void conv_relu_fwd(const float *in, const float *W, const float *b, float *out, int H_in, int W_in, int Ci, int Co){ // ham tinh toan conv + relu forward; dau vao: con tro hang so kieu so thuc in, con tro hang so kieu so thuc w, con tro hang so kieu thuc b, con tro hang so kieu thuc out, bien nguyen H, w_in, ci, co
    for(int h=0;h<H_in;h++){ // duyet qua toan bo chieu cao khoi ma tran
        for(int w=0;w<W_in;w++){ // duyet qua toan bo chieu rong khoi ma tran
            for(int co=0;co<Co;co++){ // duyet qua toan bo cac kenh cua khoi ma tran
                float sum=b[co]; // khoi tao bias va bien sum de luu gia tri co moi o trong ma tran tich chap thu duoc qua conv
                for(int kh=0;kh<3;kh++){ // duyet qua toan bo chieu cao kernel(cac hang)
                    int ih=h+kh-1; // bien luu vi tri hang thu i cua kernel
                    if(ih<0||ih>=H_in) continue; // neu ih nho hon 0 hoac lon hon gia tri hang toi da cua ma tran in nhay toi vong lap tiep theo
                    for(int kw=0;kw<3;kw++){ // duyet qua toan bo chieu rong hernel(cac cot)
                        int iw=w+kw-1;// bien luu vi tri cot thu i cua kernel
                        if(iw<0||iw>=W_in) continue; // neu iw nho hon 0 hoac lon hon gia tri cot toi da cua ma tran in thi nhay toi vong lap tiep theo
                        const float *ip=&in[(ih*W_in+iw)*Ci];// tao con tro gia tri tro toi kenh dau tien cua (ih,iw)
                        const float *wp=&W[((co*3+kh)*3+kw)*Ci]; // tao con tro trong so tro den kenh dau tien cua (kh,kw)
                        for (int ci=0;ci<Ci;ci++) sum+=ip[ci]*wp[ci]; // cong don gia tri tuong ung cua tich giua gia tri tren ma tran in va bo loc kernel de thu duoc ma tran tich chap
                    }
                }  
                out[(h*W_in+w)*Co+co]=(sum>0.0f)?sum:(NN_LEAKY_ALPHA*sum); // tinh RelU + cap nhat gia tri: chi nhan gia tri duong, gia tri am dat bang 0
            }
        }
    }
}

static inline void conv_relu_bwd(const float *in, const float *W, const float *out_f, const float *out_g, float *in_g, float *dW, float *db, int H_in, int W_in, int Ci, int Co){ //dau vao: mang con tro lop dau vao in, mang con tro trong so tuong ung mang dau vao, mang con tro gia tri ra cua lop, mang con tro gradient dau vao lop, mang con tro gradient dau ra lop, mang con tro vi phan trong so, mang con tro vi phan bias, chieu cao cua lop dau vao, chieu rong lop dau vao, so luong kenh vao lop dau vao, so luong kenh ra lop dau vao
    if(in_g) memset(in_g,0,(size_t)(H_in*W_in*Ci)*sizeof(float)); // neu mang luu gradient chua bang khong thi dat lai toan bo gia tri bang 0
    for(int h=0;h<H_in;h++){ // duyet qua toan bo chieu cao cua ma tran in
        for(int w=0;w<W_in;w++){ // duyet qua toan bo chieu rong cua ma tran in
            for(int co=0;co<Co;co++){// duyet qua toan bo kenh cua ma tran in
                int idx=(h*W_in+w)*Co+co; // chi so cua phan tu mang (h,w,co)
                float go = (out_f[idx] > 0.0f) ? out_g[idx] : (NN_LEAKY_ALPHA * out_g[idx]); // bien luu gradient dau ra cua o chi so tuong ung
                db[co]+=go; // do bien doi bias cua o (h,w) bang tong toan bo do bien doi tren moi kenh
                for(int kh=0;kh<3;kh++){ // duyet qua toan bo chieu cao cua ma tran kernel
                    int ih=h+kh-1; // bien luu chi so chieu cao de chay ma tran kernel theo chieu cao
                    if(ih<0||ih>=H_in) continue; // neu chi so be hon 0 hoac vuot qua chieu cao toi da cua ma tran kernel thi nhay sang vong lap ke tiep
                    for(int kw=0;kw<3;kw++){ // duyet qua toan bo chieu rong ma tran Kernel
                        int iw=w+kw-1; // bien luu chi so chieu rong de chay ma tran Kernel theo chieu rong
                        if(iw<0||iw>=W_in) continue; // neu chi so be hon 0 hoac lon hon W_in thi nhay den vong lap tiep theo
                        int ic=(ih*W_in+iw)*Ci; // bien luu chi so kenh de chay qua cac kenh Kernel
                        int wb=((co*3+kh)*3+kw)*Ci; // bien luu chi so trong so de cap nhat trong so vao o tuong ung cua Kernel
                        for(int ci=0;ci<Ci;ci++){ // vong lap duyet qua moi kenh tai vi tri o (h,w) nam duoi Kernel
                            dW[wb+ci]+=go*in[ic+ci]; // cong don su thay doi trong so cua cac tang vao Kernel de tao ra Kernel moi
                            if(in_g) in_g[ic+ci] +=go*W[wb+ci]; // neu dau van con lop truyen vao thi truyen sai so nguoc tu lop dau ra ve lop dau vao
                        }
                    }
                }
            }
        }
    }
}

// HAM MAXPOOL 2x2 (FORWARD & BACKWARD)
static inline void maxpool_fwd(const float *in, float *out, int *max_idx, int Hi, int Wi, int Ci){ // dau vao: con tro lop dau vao in, con tro lop dau ra out, con tro mang luu gia tri lon nhat va chi so vi tri tuong ung tu ma tran in, chieu cao mang dau vao, chieu rong mang dau vao, so kenh mang dau vao
    int Ho=Hi/2,Wo=Wi/2; // kich truoc mang dau ra bang mot nua mang dau vao, so luong kenh giu nguyen
    for(int h=0;h<Ho;h++){ // duyet qua toan bo chieu cao ma tran out
        for(int w=0;w<Wo;w++){ // duyet qua toan bo chieu rong ma tran out
            for(int c=0;c<Ci;c++){ // duyet qua toan bo kenh ma tran out
                float mv=-FLT_MAX; // khoi tao so thuc be nhat
                int mi=0; // bien luu chi so toa do bien lon nhat tuong ung trong moi ma tran pooling 2x2
                for(int ph=0;ph<2;ph++){ // duyet qua toan bo chieu cao ma tran pooling
                    for(int pw=0;pw<2;pw++){ // duyet qua toan bo chieu rong ma tran pooling
                        int ci=((h*2+ph)*Wi+(w*2+pw))*Ci+c; // duyet qua toan bo kenh tuong ung tai diem(h,w) cua tang ma tran pooling
                        if(in[ci]>mv){mv=in[ci];mi=ci;} // neu gia tri tai diem tuong ung lon hon mv thi cap nhat gia tri do vao mv, va luu vi tri toa do vao mi
                    }
                }
                int out_idx=(h*Wo+w)*Ci+c; // bien luu chi so vi tri diem (h,w) cua moi tang c o ma tran out
                out[out_idx]=mv; // gan gia tri moi diem bang gia tri lon nhat vua tim dc
                if(max_idx) max_idx[out_idx]=mi; // luu chi so vi tri gia tri lon nhat vao ma tran max_idx tuong ung voi tung gia tri lon nhat de khoi phuc ma tran dau vao o maxpool_bwd
            }
        }
    }
}

static inline void maxpool_bwd(const float *out_g, const int *max_idx, float *in_g, int Hi, int Wi, int Ho, int Wo, int Ci){ // dau vao: con tro mang gradient ra, con tro chi so vi tri cac gia tri lon nhat, con tro gradient vao, chieu cao, chieu lop vao, chieu cao, chieu rong lop ra, so kenh lop vao va ra
    memset(in_g,0,(size_t)(Hi*Wi*Ci)*sizeof(float)); // dat gia tri trong mang muu gradient vao bang 0
    for(int i=0;i<Ho*Wo*Ci;i++) in_g[max_idx[i]] += out_g[i]; // duyet qua toan bo diem trong lop ra va ghi gia tri gradient thay doi tu lop dau ra nguoc lai nhung vi tri co gia tri lon nhat trong lop dau vao
}

// HAM DENSE (FORWARD & BACKWARD)
static inline void dense_fwd(const float *in, const float *W, const float *b, float *out, int in_d, int out_d, int relu){ // dau vao: con tro lop dau vao in, con tro mang trong so W, con tro mang bias b, con tro lop dau ra, so luong dau vao dense, so luong dau ra dense, co bat/tat ReLU
    for(int o=0;o<out_d;o++){ // duyet qua toan bo dau ra dense
        float sum=b[o]; // bien truyen bias va cong don gia tri dau vao sau khi nhan trong so
        for(int i=0;i<in_d;i++) sum+=in[i]*W[o*in_d+i]; // duyet qua toan bo dau vao dense, cong don tong cac tich giua trong so va dau vao
        out[o]=(relu && sum < 0.0f) ? (NN_LEAKY_ALPHA*sum) : sum; // loc qua Relu loai bo cac gia tri am chi giu lai gia tri dau ra duong
    }
}

static inline void dense_bwd(const float *in,const float *W, const float *out_f, const float *out_g, float *in_g, float *dW, float *db, int in_d, int out_d, int relu){ //dau vao: con tro lop dau vao in, con tro mang trong so W, con tro mang gia tri ra truyen xuoi, con tro mang gradient vao, con tro mang gradient ra, con tro mang sai so trong so, con tro mang sai so bias, so luong dau vao dense, so luong dau ra dense, co bat/tat relu
    if(in_g) memset(in_g,0,(size_t)in_d*sizeof(float)); // neu mang gradient dau vao chua bang 0 dat toan bo gia tri bang 0
    for(int o=0;o<out_d;o++){ // duyet qua toan bo dau ra lop dense
        float go = (relu && out_f[o] <= 0.0f) ? (NN_LEAKY_ALPHA * out_g[o]) : out_g[o]; // bien luu gia tri gradient dau ra lop dense
        db[o]+=go; // cong gia tri gradient dau ra vao mang sai so bias o dau vao
        for(int i=0;i<in_d;i++){ // duyet qua toan bo dau vao lop dense
            dW[o*in_d+i]+=go*in[i]; // cong don gia tri tich gradient dau ra va gia tri dau vao cap nhat vao mang sai so trong so dau vao
            if(in_g) in_g[i]+= go*W[o*in_d+i]; // neu con lop truoc do truyen sai so gradient dau ra nguoc lai lop gradient dau vao
        }
    }
}

// FORWARD PASS
static inline int kws_fwd(const kws_model *m, kws_buffer *ws, const float mfcc[NN_IN_H][NN_IN_W],int num_cls,int is_train, float *confid){ //dau vao: con tro lay model kws, con tro lay buffer kws, gia tri ma tran mfcc dau vao, so luong nhan dau ra, co train, gia tri do tin tuong
    conv_relu_fwd(&mfcc[0][0],m->w_conv1,m->b_conv1,ws->out_conv1,NN_IN_H,NN_IN_W,1,NN_CONV1_C); // mfcc qua conv1 va relu1
    maxpool_fwd(ws->out_conv1,ws->out_pool1,is_train?ws->max_idx1:NULL,NN_IN_H,NN_IN_W,NN_CONV1_C); // qua pooling 1

    conv_relu_fwd(ws->out_pool1,m->w_conv2,m->b_conv2,ws->out_conv2,NN_POOL1_H,NN_POOL1_W,NN_CONV1_C,NN_CONV2_C);// qua conv2 va relu2
    maxpool_fwd(ws->out_conv2,ws->out_pool2,is_train?ws->max_idx2:NULL,NN_POOL1_H,NN_POOL1_W,NN_CONV2_C); // qua pooling 2

    dense_fwd(ws->out_pool2,m->w_dense1,m->b_dense1,ws->out_dense1,NN_FLAT_DIM,NN_DENSE1_DIM,1);// bo avgpool, dua thang mang trai phang out_pool2 (2304 phan tu) vao dense 1 + relu de giu thu tu thoi gian
    dense_fwd(ws->out_dense1,m->w_dense2,m->b_dense2,ws->out_dense2,NN_DENSE1_DIM,num_cls,0);// qua dense duoc cac gia tri tho tuong ung moi nhan classes

    // SOFTMAX
    float max_l=ws->out_dense2[0], sum=0.0f; // bien luu gia tri lon nhat sau khi qua dense 2, bien luu tong gia tri dau ra softmax
    for(int i=1;i<num_cls;i++) if(ws->out_dense2[i]>max_l) max_l = ws->out_dense2[i]; // duyet qua toan bo cac nhan nhan tim gia tri lon nhat ghi vao max_l
    for(int i=0;i<num_cls;i++){// duyet qua toan bo cac nhan
        ws->out_softmax[i]=expf(ws->out_dense2[i]-max_l); // cap nhat gia tri co mang dau ra softmax 
        sum+=ws->out_softmax[i]; // cong don cac gia tri tinh duoc luu vao sum
    }
    int best=0; // bien luu vi tri gia tri tot nhat trong mang gia tri dau ra softmax
    for(int i=0;i<num_cls;i++){// duyet qua toan bo gia tri dau ra
        ws->out_softmax[i]/=sum;// chia cho tong gia tri de tinh xac xuat
        if(ws->out_softmax[i]>ws->out_softmax[best]) best=i; // tim dau ra co xac xuat cao nhat
    }
    if(confid) *confid=ws->out_softmax[best]; //neu tim duoc o nho luu confidence, luu xac xuat tot nhat vao no
    return best; // tra lai nhan co xac xuat cao nhat
}

// BACKWARD PASS
static inline float kws_bwd(const kws_model *m, kws_buffer *ws, kws_model *grads,const float mfcc[NN_IN_H][NN_IN_W], int answer, int num_cls) {// dau vao: con tro lay model m, con tro lay buffer ws, con tro lay model grad, mang gia tri dau vao mfcc, bien luu nhan chinh xac, so luong nhan dau ra
    for (int i = 0; i < num_cls; i++) ws->grad_dense2[i] = ws->out_softmax[i] - (i == answer ? 1.0f : 0.0f); // duyet qua toan bo nhan, khoi tao vecto gradient sai so dau ra softmax
    float p = (ws->out_softmax[answer] > MFCC_LOG_FLOOR) ? ws->out_softmax[answer] : MFCC_LOG_FLOOR; // bien luu gia tri dau ra soft max ung voi nhan chinh xac, chan duoi bang MFCC_LOG_FLOOR de tranh loi chia cho 0

    dense_bwd(ws->out_dense1, m->w_dense2, ws->out_dense2, ws->grad_dense2, ws->grad_dense1, grads->w_dense2, grads->b_dense2, NN_DENSE1_DIM, num_cls, 0); // truyen nguoc vecto gradient dau ra cua softmax ve gradient dau ra dense 2
    dense_bwd(ws->out_pool2, m->w_dense1, ws->out_dense1, ws->grad_dense1, ws->grad_pool2, grads->w_dense1, grads->b_dense1, NN_FLAT_DIM, NN_DENSE1_DIM, 1); // truyen nguoc tu dense 1 ve thang grad_pool2 (bo qua avgpool)
    maxpool_bwd(ws->grad_pool2, ws->max_idx2, ws->grad_conv2, NN_POOL1_H, NN_POOL1_W, NN_POOL2_H, NN_POOL2_W, NN_CONV2_C); // truyen nguoc tu pool2 ve relu2+conv2
    conv_relu_bwd(ws->out_pool1, m->w_conv2, ws->out_conv2, ws->grad_conv2, ws->grad_pool1, grads->w_conv2, grads->b_conv2, NN_POOL1_H, NN_POOL1_W, NN_CONV1_C, NN_CONV2_C); // truyen nguoc tu maxpool2 ve relu2+conv2
    maxpool_bwd(ws->grad_pool1, ws->max_idx1, ws->grad_conv1, NN_IN_H, NN_IN_W, NN_POOL1_H, NN_POOL1_W, NN_CONV1_C); // truyen nguoc tu relu2 + conv2 ve pool1
    conv_relu_bwd(&mfcc[0][0], m->w_conv1, ws->out_conv1, ws->grad_conv1, NULL, grads->w_conv1, grads->b_conv1, NN_IN_H, NN_IN_W, 1, NN_CONV1_C); // truyen nguoc tu pool1 ve relu1+conv1

    return -logf(p); // tra lai ket qua ham mat mat lost function (cross - entropy)
}

//UPDATE W,b EACHS MINI-BATCH
static inline void kws_update(kws_model *w,kws_model *grad,kws_model *momen,kws_model *veloc, int batch_size, float learn_rate, int step){ //dau vao: con tro mo hinh luu trong so, con tro mo hinh luu gradient, con tro mo hinh luu momen, con tro mo hinh luu van toc, kich thuoc moi batch, toc do hoc, buoc nhay thay doi trong so
    float *wp=(float*)w, *gp=(float*)grad, *mp=(float*)momen, *vp=(float*)veloc; // ep kieu kws_model* ve float* de chi quan tam den nhung o nho chua bien tuong ung
    int n=(int)(sizeof(kws_model)/sizeof(float)); // bien luu so o nho cua struct kws_model
    float alpha=learn_rate*sqrtf(1.0f-powf(0.999f,(float)step))/(1.0f-powf(0.9f,(float)step)); // tinh toan toc do hoc hieu chinh truoc khi vao vong lap

    for(int i=0;i<n;i++){ // duyet qua toan bo tong so va bias trong struct kws_model
        float g=gp[i]/(float)batch_size;// gradient trung binh moi batch
        mp[i]=0.9f*mp[i]+0.1f*g; // tinh chinh het so gradient tu batch cu sang batch moi
        vp[i]=0.999f*vp[i]+0.001f*g*g; // tinh chinh toc do thay doi gradient tu batch cu sang batch moi
        wp[i]-= alpha*mp[i]/(sqrtf(vp[i])+1e-8f); // cap nhat lai trong so sau moi batch bang gradient decent
    }
    memset(grad,0,sizeof(kws_model)); // xoa toan bo mang luu gia tri gradient cua batch cu chuan bi cho batch moi
}
#endif
