#include <stdio.h>
#include "../firmware/worm_usb/worm.h"
int main(int ac,char**av){int all=ac>1;float G[2]={.5f,.9f};
 for(int b=0;b<NB;b++)for(int g=0;g<2;g++){worm_load(b,G[g],0,0);printf("REAL %d %.1f %.4f %.4f\n",b,G[g],worm_test(S_FRONT,LEN(S_FRONT)),worm_test(S_TAIL,LEN(S_TAIL)));}
 for(int keep=0;keep<2;keep++){int ok=0;for(int s=1;s<=500;s++){worm_load(2,.9f,s,keep);float f=worm_test(S_FRONT,LEN(S_FRONT)),t=worm_test(S_TAIL,LEN(S_TAIL));ok+=f>.01f&&t<-.01f;if(s<=5||all)printf("SHUF 2 0.9 %d %d %.4f %.4f\n",s,keep,f,t);}printf("RIGHT keep=%d %d/500\n",keep,ok);}}
