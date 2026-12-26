"""500 scrambled brains on the chip, twice (all links scrambled, then 14 touch links kept), each compared with the Mac.
usage: run_shuffles.py PORT mac_all.txt out.txt"""
import sys,time,serial
mac={(int(w[3]),int(w[4])):(float(w[5]),float(w[6])) for w in map(str.split,open(sys.argv[2])) if w[0]=="SHUF"}
p=serial.Serial(sys.argv[1],115200,timeout=10);time.sleep(1.5);p.reset_input_buffer();out=open(sys.argv[3],"w",buffering=1)
def say(x): print(x,flush=True);out.write(x+"\n")
p.write(b"L 2 0.9 0 0\n");bad=False
for k in(0,1):
    p.write(f"X 1 500 {k}\n".encode());n=ok=0;worst=0;t0=time.time()
    while True:
        l=p.readline().decode(errors="replace").strip()
        if not l: sys.exit("chip went quiet")
        if l.startswith("SHUF"):
            w=l.split();m=mac[int(w[1]),k];worst=max(worst,abs(float(w[3])-m[0]),abs(float(w[4])-m[1]));n+=1;ok+=int(w[5]);out.write(l+"\n")
        if l.startswith("RIGHT"): break
    say(f"{l} | brains {n} | worst difference from the Mac {worst:.4f} | {time.time()-t0:.0f} s");bad|=n!=500 or worst>=.01
say("FAIL" if bad else "PASS")
