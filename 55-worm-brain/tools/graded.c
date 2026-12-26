/* Worm touch test on a computer: the real wiring, then N shuffled ones. Cells hold a level, no spikes.
   build: clang -O2 -DRECT=1 tools/graded.c -o graded -lm     (RECT=1: a cell below rest sends nothing, as on the chip)
   usage: graded <map.txt> <mode> <strength> 1 <how many shuffles>     line 0 is the real wiring
   each line: for the front, tail, nose and food touch: motor score, command score (plus = back up, minus = forward), activity
   mode 0 shuffles every link, 1 keeps the kind of target cell, 2 is 1 with the touch-to-command links left alone */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#define MC 700
#define ME 9000
static int n,m,cls[MC],s[ME],t[ME],t0[ME],ns[8],set[8][32]; static float w[ME]; static int off[MC+1];
static uint8_t has[MC][MC]; static uint64_t r=88172645463325252ULL;
static uint32_t rnd(void){r^=r<<13;r^=r>>7;r^=r<<17;return r>>32;}
#include <math.h>
static void run(int st,float g,double*mot,double*cmd,double*alive){
  static float x[MC],in[MC];memset(x,0,sizeof x);double c[MC]={0};int T=300,W=200;
  for(int k=0;k<T;k++){memset(in,0,sizeof in);
    for(int i=0;i<n;i++)if(cls[i]<2&&x[i]!=0)for(int e=off[i];e<off[i+1];e++)in[t[e]]+=w[e]*(RECT&&x[i]<0?0:x[i]);
    for(int i=0;i<ns[st];i++)in[set[st][i]]+=1;
    for(int i=0;i<n;i++){x[i]+=0.2f*(tanhf(in[i])-x[i]);if(k>=W)c[i]+=x[i];}}
  double d=T-W;int nn=0;*alive=0;for(int i=0;i<n;i++)if(cls[i]<2){nn++;*alive+=fabs(c[i])/d;}*alive/=nn;
  double q[4]={0};for(int z=0;z<4;z++){for(int i=0;i<ns[4+z];i++)q[z]+=c[set[4+z][i]]/d;q[z]/=ns[4+z];}
  double nm=*alive>1e-12?*alive:1e-12;*mot=(q[0]-q[1])/nm;*cmd=(q[2]-q[3])/nm;}
static int in(int k,int c){for(int i=0;i<ns[k];i++)if(set[k][i]==c)return 1;return 0;}
static int keep(int e){/* original target: a link is kept because of what it was, not what a swap made it */ return(in(0,s[e])||in(1,s[e]))&&(in(6,t0[e])||in(7,t0[e]));}
int main(int ac,char**av){FILE*fp=fopen(av[1],"r");int mode=atoi(av[2]);float th=atof(av[3]),g=atof(av[4]);int N=atoi(av[5]);
 fscanf(fp,"%d%d",&n,&m);for(int i=0;i<n;i++)fscanf(fp,"%d",&cls[i]);
 for(int e=0;e<m;e++){fscanf(fp,"%d%d%f",&s[e],&t0[e],&w[e]);w[e]*=g;}
 for(int k=0;k<8;k++){fscanf(fp,"%d",&ns[k]);for(int i=0;i<ns[k];i++)fscanf(fp,"%d",&set[k][i]);}
 for(int e=1;e<m;e++)if(s[e]<s[e-1]){fprintf(stderr,"edges not grouped\n");return 1;}
 for(int e=0;e<m;e++)off[s[e]+1]++;for(int i=0;i<n;i++)off[i+1]+=off[i];
 {static double v[MC],u[MC];double l=1;for(int i=0;i<n;i++)v[i]=1;for(int k=0;k<200;k++){memset(u,0,sizeof u);for(int e=0;e<m;e++)if(cls[s[e]]<2)u[t0[e]]+=fabs(w[e])*v[s[e]];l=0;for(int i=0;i<n;i++)if(fabs(u[i])>l)l=fabs(u[i]);for(int i=0;i<n;i++)v[i]=u[i]/l;}for(int e=0;e<m;e++)w[e]*=th/l;}
 uint64_t R=(uint64_t)99991*(mode+1)*(1+(int)(10*th));
 for(int j=0;j<=N;j++){memcpy(t,t0,sizeof t);
  if(j){memset(has,0,sizeof has);for(int e=0;e<m;e++)has[s[e]][t[e]]=1;r=R+j*2654435761ULL;for(int k=0;k<8;k++)rnd();
   for(int k=0;k<10*m;k++){int a=rnd()%m,b=rnd()%m;if(s[a]==s[b]||t[a]==t[b]||s[a]==t[b]||s[b]==t[a]||has[s[a]][t[b]]||has[s[b]][t[a]])continue;
    if(mode&&cls[t[a]]!=cls[t[b]])continue;if(mode==2&&(keep(a)||keep(b)))continue;
    has[s[a]][t[a]]=has[s[b]][t[b]]=0;int x=t[a];t[a]=t[b];t[b]=x;has[s[a]][t[a]]=has[s[b]][t[b]]=1;}}
  double M[4],C[4],L[4];for(int k=0;k<4;k++)run(k,th,&M[k],&C[k],&L[k]);
  printf("%d",j);for(int k=0;k<4;k++)printf(" %.4f %.4f %.4f",M[k],C[k],L[k]);puts("");}
}
