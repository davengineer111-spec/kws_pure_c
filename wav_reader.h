//INCLUDE GUARD & INCLUDE
#ifndef WAV_READER_H //(if not defined) preprocessor kiem tra WAV_READER_H da duoc dinh nghia chua
#define WAV_READER_H //define WAV_READER_H neu chua duoc dinh nghia

#include <stdio.h>
#include <stdint.h> 
#include <string.h>

//DEFINE CONSTANTS
#define WAV_SAMPLE_RATE 16000 //Tan so lay mau (Google)
#define WAV_TARGET_SAMPLES 16000 // So mau lay duoc = Tan so lay mau * t(s)
#define WAV_SCALE (1.0f/32768.0f) //nghich dao gia tri lon nhat cua thang do nhi phan sau khi luong tu hoa

//HEADER STRUCT
#pragma pack(push, 1) //tat tu dong chen khoang trong trong struct, luu trang thai nay vao stack
typedef struct{
    char riff[4];//Byte 0-3: "RIFF"
    uint32_t file_size; //Byte 4-7: file_size-8; 8*4=32
    char     wave[4]; //Byte 8-11: "WAVE"
} riff_header;
/*
typedef struct{
    char     fmt[4]; //Byte 12-15: "fmt"
    uint32_t fmt_size; //Byte 16-19: 8*4=32
    uint16_t audio_format; //Byte 20-21: 8*2=16
    uint16_t num_channels; //Byte 22-23: 8*2=16
    uint32_t sample_rate; //Byte 24-27: 8*4=32
    uint32_t byte_rate; // Byte 28-31: 8*4=32
    uint16_t block_align; //Byte 32-33: 8*2=16
    uint16_t bits_per_sample; //Byte 34-35: 8*2=16
} fmt_header;
*/
typedef struct{
    char     id[4]; // Ten khoi: "fmt","data",...
    uint32_t data_size; // Kich thuoc du lieu trong khoi 8*4=32
} chunk_header;
#pragma pack(pop) //giai phong stack, khoi phuc lai chuc nang

//LOAD.WAV FUNCTION 
static inline int load_wav(const char *file_path, float *out_audio){ // input: con tro chuoi ki tu hang toi ten file .wav; con tro so thuc toi mang luu du lieu am thanh sau xu ly
memset(out_audio,0,WAV_TARGET_SAMPLES*sizeof(float)); //gan toan bo gia tri trong mang gia tri gui ra bang 0

FILE *fp=fopen(file_path,"rb");// tao con tro kieu FILE tro toi o nho chua file trong file_path; che do "rb" - read binary
if(!fp) return -1; // neu khong tim thay file phu hop tra ve -1

riff_header riff; // tao struct ten riff kieu riff_header
if(fread(&riff,sizeof(riff_header),1,fp)!=1|| //doc du lieu tu con tro fp vao struct riff
memcmp(riff.riff,"RIFF",4)!=0|| // so sanh khac nhau giua riff.riff va "RIFF"
memcmp(riff.wave,"WAVE",4)!=0){ // so sanh khac nhau giua riff.wave va "WAVE"
fclose(fp); // khong thoa man dong file tra ve -1
return -1;
}

chunk_header chunk; // tao struct ten chunk kieu chunk_header
uint32_t data_bytes=0; // chua kich thuoc du lieu
int found_data=0; // co trang thai tim du lieu

while(fread(&chunk,sizeof(chunk_header),1,fp)==1){ //khi doc duoc du lieu tu con tro fp vao chunk
if(memcmp(chunk.id,"data",4)==0){ // Neu tim duoc khoi du lieu "data"
    data_bytes=chunk.data_size; // gan du lieu kich thuoc data cho data_bytes
    found_data=1; // dat co tim du lieu len 1
    break; // thoat khoi vong lap
}

long skip_bytes = (long)chunk.data_size + (chunk.data_size % 2); //them byte dem o cuoi tranh lech byte
if (fseek(fp, skip_bytes, SEEK_CUR) != 0) { //tu vi tri con tro fp hien tai bo nhay skip_byte phan tu den vi tri moi
    break; //neu con tro fp khong nhay duoc den vi tri moi thi thoat khoi vong lap
}
}

if(!found_data||data_bytes==0){ // neu khong lay duoc du lieu hoac toan bo du lieu bang 0
    fclose(fp);
    return -1;
}

int num_samples=(int)(data_bytes/sizeof(int16_t)); // so mau lay duoc = tong kich thuoc du lieu/kich thuoc 1 mau(2 byte=16 bit)
if(num_samples>WAV_TARGET_SAMPLES){ //neu so mau tinh duoc lon hon muon lay thi cat phan thua va chi lay so mau muon lay
    num_samples=WAV_TARGET_SAMPLES;
}

int16_t buffer[512]; //Tao mot mang nho nho lam nhiem vu chuyen du dieu ADC data vao mang out_audio
int total_read=0; // tong so phan tu da doc duoc tu ADC data trong .wav
while(total_read<num_samples){ //khi so phan tu doc duoc nho hon tong mau lay duoc
    int to_read=num_samples-total_read; //so phan tu con lai phai doc
    if(to_read>512) to_read=512; //neu so phan tu con phai doc lon hon 512 thi chinh ve 512 (max co to the doc moi lan)

    size_t n=fread(buffer,sizeof(int16_t),(size_t)to_read,fp); //doc to_read phan tu tu ADC data bang fread
    if(n==0) break; // neu khong doc duoc phan tu nao nua thi thoat khoi vong lap

    for(size_t i=0;i<n;i++){ 
        out_audio[total_read+(int)i]=(float)buffer[i]*WAV_SCALE; // tu vi tri so phan tu da doc vao out_audio truoc do lan luot dien cac phan tu tu buffer vao mang den het cac phan tu doc duoc
    }

    total_read+=(int)n; //cap nhat lai so phan tu da duoc doc vao out_audio
}
fclose(fp); // dong moi file con tro fp
return 0; //ket thuc ham
}
#endif // nhay den day neu WAV_READER_H da duoc dinh nghia