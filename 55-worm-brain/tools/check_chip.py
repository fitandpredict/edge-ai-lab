"""Does the chip give the Mac's answers? usage: check_chip.py PORT   (expected: results/mac_expected.txt)"""
import sys,time,pathlib,serial
exp=[l.split() for l in (pathlib.Path(__file__).parents[1]/"results/mac_expected.txt").read_text().splitlines()]
p=serial.Serial(sys.argv[1],115200,timeout=20); time.sleep(1.5); p.reset_input_buffer()
def ask(c,start):
    p.write((c+"\n").encode())
    while True:
        l=p.readline().decode(errors="replace").strip()
        if not l: sys.exit(f"no answer to {c!r}")
        if l.startswith(("ERR",)): sys.exit(l)
        if l.startswith(start): return l
print(ask("I","INFO")); worst=0;n=0
for e in exp:
    if e[0]=="REAL": b,g,s,k,f,t=e[1],e[2],"0","0",e[3],e[4]
    elif e[0]=="SHUF": b,g,s,k,f,t=e[1:7]
    else: continue
    ask(f"L {b} {g} {s} {k}","LOADED"); l=ask("T","TEST"); w=l.split()
    cf,ct=float(w[w.index("front")+1]),float(w[w.index("tail")+1]); d=max(abs(cf-float(f)),abs(ct-float(t))); worst=max(worst,d);n+=1
    print(l,"| Mac",f,t,"| off by %.4f"%d)
print("PASS" if n==16 and worst<0.01 else "FAIL",n,"tests, worst difference %.4f"%worst)
