// The worm on an ESP32-S3, over USB. One command a line, 115200:
//  L brain gain seed keep  load a brain      P 0|1|2   poke none|front|tail (held until changed)
//  D brain gain seed keep  load the second worm (live view only)
//  R 0|1                   run both live at 30 frames a second, 4 ticks a frame
//  T                       both touches, 300 ticks each: result and microseconds a tick
//  X from to keep          test that many scrambled brains (brain and gain as loaded)      I  info
#include "worm.h"
static int poke=0,live=0,lb=2;static float lg=.9f;static uint32_t ls=0;static int lk=0;static uint32_t frame=0,nextT=0;static char ln[80];static int nl=0;
static const uint16_t*st(){return poke==1?S_FRONT:S_TAIL;} static int sn(){return poke==1?LEN(S_FRONT):poke==2?LEN(S_TAIL):0;}
static void both(float&f,float&t){f=worm_test(S_FRONT,LEN(S_FRONT));t=worm_test(S_TAIL,LEN(S_TAIL));}
// X only: tail touch on core 0, front touch on core 1, same brain
static TaskHandle_t helper,asker;static volatile float tailR;
static void helperTask(void*){for(;;){ulTaskNotifyTake(pdTRUE,portMAX_DELAY);tailR=test_on(&W[1],&R[0],S_TAIL,LEN(S_TAIL));xTaskNotifyGive(asker);}}
static void both2(float&f,float&t){asker=xTaskGetCurrentTaskHandle();xTaskNotifyGive(helper);f=test_on(&W[0],&R[0],S_FRONT,LEN(S_FRONT));ulTaskNotifyTake(pdTRUE,portMAX_DELAY);t=tailR;}
static void cmd(char*s){char c=s[0];s++;
  if(c=='I'){Serial.printf("INFO worm cells %d links %d brains %d cpu %u MHz heap %u board %s\n",NC,NE,NB,(unsigned)getCpuFrequencyMhz(),(unsigned)ESP.getFreeHeap(),ESP.getChipModel());}
  else if(c=='L'){int b=2,k=0;float g=.9;unsigned sd=0;sscanf(s,"%d %f %u %d",&b,&g,&sd,&k);if(b<0||b>=NB){Serial.println("ERR brain");return;}lb=b;lg=g;ls=sd;lk=k;worm_load(b,g,sd,k);Serial.printf("LOADED %d %.2f %u %d\n",b,g,sd,k);}
  else if(c=='D'){int b=2,k=0;float g=.9;unsigned sd=0;sscanf(s,"%d %f %u %d",&b,&g,&sd,&k);if(b<0||b>=NB){Serial.println("ERR brain");return;}load_on(&R[1],b,g,sd,k);memset(W[1].x,0,sizeof W[1].x);Serial.printf("LOADED2 %d %.2f %u %d\n",b,g,sd,k);}
  else if(c=='P'){poke=atoi(s);Serial.printf("POKE %d\n",poke);}
  else if(c=='R'){live=atoi(s);worm_reset();memset(W[1].x,0,sizeof W[1].x);frame=0;Serial.printf("RUN %d\n",live);}
  else if(c=='T'){float f,t;uint32_t a=micros();both(f,t);uint32_t d=micros()-a;Serial.printf("TEST %d %.2f %u %d front %.4f tail %.4f us_per_tick %.1f\n",lb,lg,(unsigned)ls,lk,f,t,d/600.0);worm_reset();}
  else if(c=='X'){int a=1,b=10,k=0,ok=0;sscanf(s,"%d %d %d",&a,&b,&k);for(int i=a;i<=b;i++){worm_load(lb,lg,i,k);float f,t;both2(f,t);bool r=f>.01f&&t<-.01f;ok+=r;Serial.printf("SHUF %d %d %.4f %.4f %d\n",i,k,f,t,r);delay(1);}Serial.printf("RIGHT keep=%d %d/%d\n",k,ok,b-a+1);worm_load(lb,lg,ls,lk);}
  else Serial.println("ERR ?");}
void setup(){Serial.setTxBufferSize(4096);Serial.begin(115200);worm_load(lb,lg,0,0);load_on(&R[1],lb,lg,1,0);xTaskCreatePinnedToCore(helperTask,"tail",8192,0,1,&helper,0);}
void loop(){
  while(Serial.available()){char c=Serial.read();if(c=='\n'||c=='\r'){if(nl){ln[nl]=0;nl=0;cmd(ln);}}else if(nl<79)ln[nl++]=c;}
  if(live&&(int32_t)(millis()-nextT)>=0){nextT=millis()+33;
    for(int k=0;k<4;k++)for(int j=0;j<2;j++)tick_on(&W[j],&R[j],st(),sn());
    static char o[NC*4+120];static const char*h="0123456789abcdef";int p=snprintf(o,100,"F %u %d %.3f %.3f ",(unsigned)frame++,poke,score_now(&W[0]),score_now(&W[1]));
    for(int j=0;j<2;j++){for(int i=0;i<NC;i++){int v=(int)(W[j].x[i]*127)&255;o[p++]=h[v>>4];o[p++]=h[v&15];}o[p++]=j?'\n':' ';}Serial.write((uint8_t*)o,p);}
}
