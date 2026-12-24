// PC build of the look-ahead rival: reads FENs, prints "move depth nodes".
#include "rival.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int c,char**v){(void)c;long b=atol(v[1]);char l[256];while(fgets(l,sizeof l,stdin)){l[strcspn(l,"\n")]=0;pos_t p;if(pos_set_fen(&p,l)){puts("0000 0 0");fflush(stdout);continue;}int d;long n;char u[6]="0000";move_t m=rival_search(&p,b,NULL,0,&d,&n);if(m)pos_uci(m,u);printf("%s %d %ld\n",u,d,n);fflush(stdout);}}
