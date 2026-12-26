// The worm's brain: one shared file for the chip and the Mac check. Cells hold a level (no spikes); below rest they send nothing.
#pragma once
#include <math.h>
#include <string.h>
#include "brain.h"
typedef struct{float x[NC],in[NC];double c[NC];}Worm; static Worm W[2]; // one state per core
#define wx W[0].x
typedef struct{uint16_t t[NE];const int16_t*w;float scale;}Wire; static Wire R[2]; // one wiring per worm
static uint8_t whas[(NC*NC+7)/8]; static uint64_t wr;
static inline uint32_t wrnd(void){wr^=wr<<13;wr^=wr>>7;wr^=wr<<17;return (uint32_t)(wr>>32);}
#define HB(a,b) ((uint32_t)(a)*NC+(b))
#define HG(a,b) (whas[HB(a,b)>>3]>>(HB(a,b)&7)&1)
#define HF(a,b) (whas[HB(a,b)>>3]^=1<<(HB(a,b)&7))
static void worm_reset(void){memset(W[0].x,0,sizeof W[0].x);}
// brain 0 map only, 1 published signs, 2 our stop signs. seed 0 = real wiring; otherwise swap link ends 10 x links times.
// keep=1 leaves the touch-to-command links alone and only swaps ends of the same kind of cell.
static int inset(const uint16_t*s,int n,int c){for(int i=0;i<n;i++)if(s[i]==c)return 1;return 0;}
#define LEN(a) ((int)(sizeof(a)/sizeof(a[0])))
static void load_on(Wire*q,int brain,float gain,uint32_t seed,int keep){uint16_t*wt=q->t;
  q->w=WT[brain];q->scale=gain/RATE[brain];memcpy(wt,TGT,sizeof q->t);if(!seed)return;
  static uint16_t src[NE];static uint8_t hold[NE];
  for(int i=0;i<NC;i++)for(int e=OFF[i];e<OFF[i+1];e++){src[e]=i;hold[e]=keep&&(inset(S_FRONT,LEN(S_FRONT),i)||inset(S_TAIL,LEN(S_TAIL),i))&&(inset(S_BACK,LEN(S_BACK),TGT[e])||inset(S_FWD,LEN(S_FWD),TGT[e]));}
  memset(whas,0,sizeof whas);for(int e=0;e<NE;e++)HF(src[e],wt[e]);
  wr=99991ULL+seed*2654435761ULL;for(int k=0;k<8;k++)wrnd();
  for(int k=0;k<10*NE;k++){int a=wrnd()%NE,b=wrnd()%NE,sa=src[a],sb=src[b],ta=wt[a],tb=wt[b];
    if(sa==sb||ta==tb||sa==tb||sb==ta||hold[a]||hold[b]||(keep&&CLS[ta]!=CLS[tb])||HG(sa,tb)||HG(sb,ta))continue;
    HF(sa,ta);HF(sb,tb);HF(sa,tb);HF(sb,ta);wt[a]=tb;wt[b]=ta;}
}
static void worm_load(int brain,float gain,uint32_t seed,int keep){load_on(&R[0],brain,gain,seed,keep);worm_reset();}
static void tick_on(Worm*w,const Wire*q,const uint16_t*stim,int ns){const uint16_t*wt=q->t;const int16_t*ww=q->w;float wscale=q->scale;
  float*x=w->x,*in=w->in;memset(in,0,sizeof w->in);
  for(int i=0;i<NC;i++)if(CLS[i]<2&&x[i]>0){float v=x[i]*wscale;for(int e=OFF[i];e<OFF[i+1];e++)in[wt[e]]+=ww[e]*v;}
  for(int i=0;i<ns;i++)in[stim[i]]+=1;
  for(int i=0;i<NC;i++)x[i]+=0.2f*(tanhf(in[i])-x[i]);
}
static float mean_on(const Worm*w,const uint16_t*s,int n){float q=0;for(int i=0;i<n;i++)q+=w->x[s[i]];return q/n;}
// 300 ticks of touch, average the last 100: plus = back up, minus = go forward (divided by overall activity)
static float test_on(Worm*w,const Wire*q,const uint16_t*stim,int ns){double back=0,fwd=0;memset(w,0,sizeof *w);
  for(int k=0;k<300;k++){tick_on(w,q,stim,ns);if(k>=200){back+=mean_on(w,S_BACK,LEN(S_BACK));fwd+=mean_on(w,S_FWD,LEN(S_FWD));for(int i=0;i<NC;i++)w->c[i]+=w->x[i];}}
  double al=0;int nn=0;for(int i=0;i<NC;i++)if(CLS[i]<2){nn++;al+=fabs(w->c[i]);}al/=nn;return al>1e-12?(back-fwd)/al:0;}
static void worm_tick(const uint16_t*stim,int ns){tick_on(&W[0],&R[0],stim,ns);}
static float worm_mean(const uint16_t*s,int n){return mean_on(&W[0],s,n);}
static float worm_test(const uint16_t*stim,int ns){return test_on(&W[0],&R[0],stim,ns);}
// live view: the same back-minus-forward score, from this instant only; 0 while the brain is quiet
static float score_now(const Worm*w){float a=0;int n=0;for(int i=0;i<NC;i++)if(CLS[i]<2){a+=fabsf(w->x[i]);n++;}a/=n;return a<5e-4f?0:(mean_on(w,S_BACK,LEN(S_BACK))-mean_on(w,S_FWD,LEN(S_FWD)))/a;}
