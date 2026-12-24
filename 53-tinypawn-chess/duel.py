# duel.py SEED NODES GOLIATH_ENGINE GOLIATH_BIN : ~45 s of TinyPawn vs the look-ahead rival, 6 random opening plies, colours swapped
import subprocess,sys,random,time,json,chess
k,budget=int(sys.argv[1]),sys.argv[2]; random.seed(100+k)
P=lambda a:subprocess.Popen(a,stdin=-1,stdout=-1,text=True,bufsize=1)
g=P([sys.argv[3],sys.argv[4]]); s=P(['./search',budget])
g.stdout.readline()
def gm(b):
    g.stdin.write('position fen %s\ngo\n'%b.fen())
    while 1:
        l=g.stdout.readline()
        if l.startswith('bestmove'): return l.split()[1]
D=[]
def sm(b):
    s.stdin.write(b.fen()+'\n'); r=s.stdout.readline().split(); D.append(int(r[1])); return r[0]
R=[];t0=time.time()
while time.time()-t0<45:
    o=chess.Board()
    for _ in range(6): o.push(random.choice(list(o.legal_moves)))
    if o.is_game_over(): continue
    for gc in (True,False):
        b=o.copy(); 
        while not b.is_game_over(claim_draw=True) and len(b.move_stack)<240: b.push_uci(gm(b) if b.turn==gc else sm(b))
        r=b.result(claim_draw=True); R.append(.5 if r not in('1-0','0-1') else float((r=='1-0')==gc))
print(json.dumps(dict(w=R.count(1.),d=R.count(.5),l=R.count(0.),depth=round(sum(D)/len(D),2))))
