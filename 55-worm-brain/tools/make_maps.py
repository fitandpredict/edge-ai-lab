"""Wiring table in, one text file per brain out (cells, links, touch and command cell lists), for make_brain.py and graded.c.
usage: make_maps.py <out dir> [Fenyves 2020 S1 Data .xlsx]
  plain   only the GABA cells inhibit
  signed  plus: chemical links from touch cells to command cells inhibit (the "stop" guess in the video)
  zero, plus, minus   published signs; links with an unknown sign are left out, set to go, or set to stop (needs the .xlsx and openpyxl)"""
import csv,re,sys,pathlib
D=pathlib.Path(__file__).parents[1]/"data/herm.csv"; out=pathlib.Path(sys.argv[1]); out.mkdir(parents=True,exist_ok=True)
A=[f"DA{i}" for i in range(1,10)]+[f"VA{i}" for i in range(1,13)]
B=[f"DB{i}" for i in range(1,8)]+[f"VB{i}" for i in range(1,12)]
OTHERM=[f"AS{i}" for i in range(1,12)]+[f"DD{i}" for i in range(1,7)]+[f"VD{i}" for i in range(1,14)]
GABA=set([f"DD{i}" for i in range(1,7)]+[f"VD{i}" for i in range(1,14)]+["RMED","RMEV","RMEL","RMER","AVL","DVB","RIS"])
SETS={"front":["ALML","ALMR","AVM"],"tail":["PLML","PLMR"],
 "nose":"FLPR FLPL ASHL ASHR IL1VL IL1VR OLQDL OLQDR OLQVR OLQVL".split(),"food":"ADFL ADFR ASGR ASGL ASIL ASIR ASJR ASJL".split(),
 "A":A,"B":B,"cback":"AVAL AVAR AVDL AVDR AVEL AVER".split(),"cfwd":"AVBL AVBR PVCL PVCR".split()}
fix=lambda s:re.sub(r"^([A-Z]+)0+(\d+)$",r"\1\2",s.strip())
muscle=lambda c:bool(re.match(r"(M[DV][LR]\d+$|[dv]BWM|MANAL|MVULVA|vm|um|pm|hyp|mu_|mc|exc|int|GLR|CEPsh|bm|sph)",c))
cls=lambda c:2 if muscle(c) else 1 if c in A+B+OTHERM else 0
TOUCH=set(SETS["front"]+SETS["tail"]); CMD=set(SETS["cback"]+SETS["cfwd"])
ROWS=[(fix(r["Source"]),fix(r["Target"]),r["Type"].strip()=="chemical",float(r["Weight"])) for r in csv.DictReader(open(D))]
def write(name,sign,extra=()):
    e={}
    for a,b,chem,w in ROWS:
        if a!=b: e[a,b]=e.get((a,b),0)+(sign(a,b) if chem else 1)*w
    ed=[(a,b,w) for(a,b),w in e.items() if w]; cells=sorted({x for a,b,_ in ed for x in(a,b)}|set(extra)); ix={c:i for i,c in enumerate(cells)}
    with open(out/f"{name}.txt","w") as f:
        print(len(cells),len(ed),file=f)
        for c in cells: print(cls(c),file=f)
        for a,b,w in sorted(ed,key=lambda x:ix[x[0]]): print(ix[a],ix[b],w,file=f)
        for k in SETS: print(len(SETS[k]),*[ix[c] for c in SETS[k]],file=f)
    (out/"cells.txt").write_text("\n".join(cells)+"\n") if name=="plain" else None
    print(name,len(cells),"cells",len(ed),"links")
write("plain",lambda a,b:-1 if a in GABA else 1)
write("signed",lambda a,b:-1 if a in GABA or(a in TOUCH and b in CMD) else 1)
if len(sys.argv)>2:
    import openpyxl
    P={}
    for r in openpyxl.load_workbook(sys.argv[2],read_only=True,data_only=True)["5. Sign prediction"].iter_rows(min_row=3,values_only=True,max_col=21):
        if r[0] and r[3] and r[5]=="chemical":
            v=[c for c in r[6:] if c in("+","-","complex","no pred")]; P[fix(r[0]),fix(r[3])]=v[-1] if v else "?"
    for name,both,none in(("zero",0,0),("plus",1,1),("minus",-1,0)):
        def sign(a,b):
            other=(-1 if a in GABA else 1) if cls(b)==2 else none
            return {"+":1,"-":-1,"complex":both}.get(P.get((a,b),"no pred"),other)
        write(name,sign,sum(SETS.values(),[]))
