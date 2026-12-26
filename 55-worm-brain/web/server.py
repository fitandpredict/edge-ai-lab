"""Poke-the-worm page. usage: server.py [SERIAL_PORT|none] [http port, default 8779]
Talks to the chip over USB and streams its frames to the page (this computer only). POST /rec?name=x starts a log in web/logs, /rec stops it."""
import sys,re,json,time,threading,queue,pathlib
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from urllib.parse import urlparse,parse_qs
H=pathlib.Path(__file__).parent; PORT=sys.argv[1] if len(sys.argv)>1 else "none"; HP=int(sys.argv[2]) if len(sys.argv)>2 else 8779
b=(H.parent/"firmware/worm_usb/brain.h").read_text(); num=lambda n:[int(x) for x in re.search(rf"\b{n}\[\d+\]=\{{([^}}]*)",b)[1].split(",")]
CELLS=json.dumps(dict(cls=num("CLS"),front=num("S_FRONT"),tail=num("S_TAIL"),back=num("S_BACK"),fwd=num("S_FWD"),name=re.findall(r'"([^"]*)"',b[b.index("NAME[NC]"):])))
clients=set(); log=None; ser=None; lock=threading.Lock()
def reader():
    while True:
        l=ser.readline().decode(errors="replace").strip()
        if not l: continue
        if log: log.write(l+"\n")
        for q in list(clients):
            if q.qsize()<60: q.put(l)
class S(BaseHTTPRequestHandler):
    def log_message(self,*a): pass
    def out(self,body,t="text/plain",code=200):
        body=body if isinstance(body,bytes) else body.encode(); self.send_response(code); self.send_header("Content-Type",t); self.send_header("Content-Length",str(len(body))); self.send_header("Cache-Control","no-store"); self.end_headers(); self.wfile.write(body)
    def local(self): return self.headers.get("Host","").split(":")[0] in("localhost","127.0.0.1")
    def do_GET(self):
        if not self.local(): return self.out("local only",code=403)
        p=urlparse(self.path).path
        if p=="/": return self.out((H/"index.html").read_bytes(),"text/html; charset=utf-8")
        if p=="/cells": return self.out(CELLS,"application/json")
        m=re.fullmatch(r"/log/([\w-]+)",p)
        if m and (H/"logs"/(m[1]+".txt")).exists(): return self.out((H/"logs"/(m[1]+".txt")).read_bytes())
        if p!="/stream": return self.out("not found",code=404)
        self.send_response(200); self.send_header("Content-Type","text/event-stream"); self.send_header("Cache-Control","no-store"); self.end_headers(); q=queue.Queue(); clients.add(q)
        try:
            while True:
                try: l=q.get(timeout=2)
                except queue.Empty: l="IDLE"
                self.wfile.write(f"data: {l}\n\n".encode()); self.wfile.flush()
        except OSError: pass
        finally: clients.discard(q)
    def do_POST(self):
        global log
        if not self.local() or self.headers.get("X-Worm")!="1": return self.out("no",code=403)
        u=urlparse(self.path)
        if u.path=="/cmd":
            c=self.rfile.read(min(int(self.headers.get("Content-Length",0)),80)).decode()
            if not re.fullmatch(r"[LDPRI][ \d.]*",c) or not ser: return self.out("bad command or no chip",code=400)
            with lock: ser.write((c+"\n").encode())
            if log: log.write("> "+c+"\n")
            return self.out("ok")
        if u.path=="/rec":
            n=parse_qs(u.query).get("name",[""])[0]
            if log: log.close(); log=None
            if n:
                if not re.fullmatch(r"[\w-]+",n) or (H/"logs"/(n+".txt")).exists(): return self.out("bad or used name",code=400)
                log=open(H/"logs"/(n+".txt"),"w",buffering=1)
            return self.out("ok")
        self.out("not found",code=404)
if PORT!="none":
    import serial; ser=serial.Serial(PORT,115200,timeout=1); time.sleep(1); ser.reset_input_buffer(); threading.Thread(target=reader,daemon=True).start()
print(f"http://127.0.0.1:{HP}",flush=True); ThreadingHTTPServer(("127.0.0.1",HP),S).serve_forever()
