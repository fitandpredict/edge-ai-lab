// Our own small classic engine for comparison: alpha-beta + quiescence, material + centre/advance table, node budget.
#include "chess_pos.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include "rival.h"
static long nodes, budget; static int stop_;
static uint32_t (*clk)(void); static uint32_t t0_, lim_;
static int over(void){if(budget&&nodes>budget)return 1;if(clk&&!(nodes&63)&&clk()-t0_>=lim_)return 1;return 0;}
static const int VAL[7]={0,100,320,330,500,900,0};
static int psq(int t,int c,int s){int f=s&7,r=c?7-(s>>3):(s>>3);int cf=f<4?f:7-f,cr=r<4?r:7-r;
 switch(t){case PAWN:return r*r*2+(cf==3?r*6:0);case KNIGHT:return (cf+cr)*8-24;case BISHOP:return (cf+cr)*4-8+(r?6:0);
 case ROOK:return r==6?20:cf*2;case QUEEN:return (cf+cr)*1;case KING:return r==0?(cf==3?-15:cf*-4+8):-20*r;}return 0;}
static int eval(const pos_t*p){int s=0;for(int i=0;i<64;i++){int q=p->sq[i];if(!q)continue;int c=q>>3,t=q&7;int v=VAL[t]+psq(t,c,i);s+=c?-v:v;}return p->stm?-s:s;}
static int cap(const pos_t*p,move_t m){return p->sq[MV_TO(m)]?VAL[p->sq[MV_TO(m)]&7]*10-VAL[p->sq[MV_FROM(m)]&7]/10+1:(MV_PROMO(m)?8000:0);}
static void order(const pos_t*p,move_t*m,int n,move_t first){int sc[256];for(int i=0;i<n;i++)sc[i]=m[i]==first?1<<30:cap(p,m[i]);
 for(int i=1;i<n;i++){move_t x=m[i];int k=sc[i],j=i-1;while(j>=0&&sc[j]<k){m[j+1]=m[j];sc[j+1]=sc[j];j--;}m[j+1]=x;sc[j+1]=k;}}
static int qs(const pos_t*p,int a,int b,int d){++nodes;if(over()){stop_=1;return 0;}int e=eval(p);if(e>=b)return e;if(e>a)a=e;if(d>6)return a;
 move_t m[256];int n=pos_legal(p,m);if(!n)return pos_in_check(p)?-30000:0;order(p,m,n,0);
 for(int i=0;i<n;i++){if(!cap(p,m[i]))break;pos_t q=*p;pos_make(&q,m[i]);int v=-qs(&q,-b,-a,d+1);if(stop_)return 0;if(v>=b)return v;if(v>a)a=v;}return a;}
static int ab(const pos_t*p,int d,int a,int b,int ply){if(d<=0)return qs(p,a,b,0);++nodes;if(over()){stop_=1;return 0;}
 move_t m[256];int n=pos_legal(p,m);if(!n)return pos_in_check(p)?-30000+ply:0;if(p->half>=100)return 0;order(p,m,n,0);
 for(int i=0;i<n;i++){pos_t q=*p;pos_make(&q,m[i]);int v=-ab(&q,d-1,-b,-a,ply+1);if(stop_)return 0;if(v>=b)return v;if(v>a)a=v;}return a;}
// Iterative deepening. max_nodes 0 = no node limit; now NULL = no time limit. Returns the best move of the last finished depth.
move_t rival_search(const pos_t*p,long max_nodes,uint32_t(*now)(void),uint32_t ms,int*depth,long*n_out){
 move_t m[256],best;int n=pos_legal(p,m);nodes=0;stop_=0;budget=max_nodes;clk=now;lim_=ms;t0_=now?now():0;*depth=0;*n_out=0;if(!n)return 0;best=m[0];
 for(int d=1;d<20;d++){order(p,m,n,best);int a=-32000;move_t bb=m[0];for(int i=0;i<n;i++){pos_t q=*p;pos_make(&q,m[i]);int s=-ab(&q,d-1,-32000,-a,1);if(stop_)break;if(s>a){a=s;bb=m[i];}}if(stop_)break;best=bb;*depth=d;if(a>29000)break;}
 *n_out=nodes;return best;}
