#!/usr/bin/env python3
"""collector.py — raw-CSI UDP collector and live stream diagnostics.

Binds a UDP port, parses each datagram against the frozen packet contract
(proto/csi_packet.py), writes the session to disk (length-prefixed binary +
JSON sidecar) and prints, once per stats period, the throughput and the
SEQUENCE GAPS (= UDP loss = the rate the chain can really sustain).

Deliberately off the home message bus: the experiment never touches production.

Measurement hygiene:
  - SO_RCVBUF is read back with getsockopt: Linux silently caps it at
    net.core.rmem_max, and a capped buffer makes the RECEIVER drop frames at the
    top of a rate sweep — which would be blamed on the ESP.
  - arrival_us uses the MONOTONIC clock (time.monotonic_ns), immune to NTP steps
    that would pollute the inter-arrival series (= the jitter signal we measure).
  - `bad` (unparsable datagram = firmware/format bug) is counted SEPARATELY from
    `lost` (sequence gap = network loss): two opposite failures, two counters.
    The accounting itself lives in flowstats.py and is unit-tested.
  - The optional web dashboard (--web) is grafted on by an additive flag: the
    capture loop only publishes a snapshot under a lock and never reads from it.

Usage:
    python3 collector.py --session living_room_100hz
    python3 collector.py --session sweep_50hz --duration 120 --web
    python3 collector.py --selftest          # loopback, validates the logic without an ESP

Session file format (.bin), for replay by analyze.py / viewer.py / lab/:
    repeated: [arrival_us u64 LE][len u16 LE][raw datagram (16 + n_sub*2 bytes)]
  arrival_us = receiver MONOTONIC clock (network jitter); the ESP local_timestamp
  stays INSIDE the datagram (time base for resampling). Two clocks, kept apart.
  Only datagrams that parse are written; `bad` ones are counted in the sidecar.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import struct
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "proto"))
sys.path.insert(0, HERE)
import csi_packet as cp  # noqa: E402
from flowstats import FlowStats  # noqa: E402

REC_HDR = struct.Struct("<QH")  # arrival_us, len
RCVBUF_REQ = 4 << 20            # 4 MiB requested
DEFAULT_OUT = os.environ.get("CSI_SESSIONS_DIR", os.path.join(HERE, "sessions"))

# --- Optional web dashboard (--web) -----------------------------------------
# Mutable cells shared between the capture loop and the HTTP threads.
# The capture path ONLY writes _WEB_SNAP[0] (under lock); it never reads anything back.
_WEB_LOCK = threading.Lock()
_WEB_SNAP = [None]          # last stats snapshot (dict) or None
_WEB_RUNNING = [False]      # False => SSE streams terminate cleanly

DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>raw-CSI · stream diagnostics</title>
<style>
  :root{--bg:#0d1117;--panel:#161b22;--line:#21262d;--fg:#c9d1d9;--mut:#8b949e;
        --grid:#21262d;--green:#3fb950;--amber:#d29922;--red:#f85149;--accent:#58a6ff;}
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--fg);
       font:13px/1.5 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
  header{padding:10px 16px;border-bottom:1px solid var(--line);display:flex;
         align-items:center;gap:12px}
  header h1{font-size:14px;margin:0;font-weight:600;letter-spacing:.3px}
  #conn{margin-left:auto;font-size:11px;color:var(--mut)}
  #conn.up{color:var(--green)} #conn.down{color:var(--red)}
  .wrap{display:grid;grid-template-columns:1fr;gap:14px;padding:14px;max-width:1100px;margin:0 auto}
  .card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px 14px}
  .card h2{margin:0 0 8px;font-size:13px;font-weight:600;display:flex;
           align-items:center;gap:8px;flex-wrap:wrap}
  .dot{width:9px;height:9px;border-radius:2px;background:var(--green);flex:none}
  .badges{display:flex;gap:6px;flex-wrap:wrap;margin-left:auto}
  .b{font-size:11px;padding:2px 7px;border-radius:4px;background:#0d1117;
     border:1px solid var(--line);color:var(--mut)}
  .b b{color:var(--fg);font-weight:600}
  .b.green{border-color:var(--green);color:var(--green)}
  .b.amber{border-color:var(--amber);color:var(--amber)}
  .b.red{border-color:var(--red);color:var(--red)}
  .charts{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:6px}
  .chart{background:#0d1117;border:1px solid var(--line);border-radius:6px;padding:6px 8px}
  .chart .lab{display:flex;justify-content:space-between;font-size:11px;color:var(--mut);margin-bottom:2px}
  .chart .lab b{color:var(--fg)} canvas{width:100%;height:64px;display:block}
  #logcard pre{margin:0;max-height:240px;overflow:auto;font-size:11.5px;line-height:1.45;
               white-space:pre;color:var(--fg)}
  .empty{color:var(--mut);padding:20px;text-align:center}
  @media(max-width:640px){.charts{grid-template-columns:1fr}}
</style></head>
<body>
<header>
  <span class="dot"></span><h1>raw-CSI · UDP stream diagnostics</h1>
  <span id="conn" class="down">disconnected</span>
</header>
<div class="wrap">
  <div id="cards"><div class="empty" id="waiting">Waiting for frames… (start an ESP capture → UDP 5566)</div></div>
  <div class="card" id="logcard"><h2>log</h2><pre id="log"></pre></div>
</div>
<script>
const N=60;                       // 60-window history
const cards={}, hist={}, log=[];  // state per source
const $cards=document.getElementById('cards');
const $log=document.getElementById('log');
const $conn=document.getElementById('conn');
const $wait=document.getElementById('waiting');

function lossCls(p){return p>1?'red':p>0.2?'amber':'green';}
function fpsCls(fps,freq){if(!freq)return 'green';const r=fps/freq;return r<0.5?'red':r<0.8?'amber':'green';}
function jitCls(j,freq){if(!freq)return 'green';const e=1000/freq;return j>4*e?'red':j>2*e?'amber':'green';}
function dotColor(c){return c==='red'?'var(--red)':c==='amber'?'var(--amber)':'var(--green)';}

function mkCard(key){
  const el=document.createElement('div'); el.className='card';
  el.innerHTML=`<h2><span class="dot" data-dot></span><span data-name></span>
    <span class="badges" data-badges></span></h2>
    <div class="charts">
      ${['fps','jitter','kbs'].map(k=>`<div class="chart">
        <div class="lab"><span>${k==='fps'?'FPS':k==='jitter'?'JITTER (ms)':'KB/s'}</span>
        <b data-cur="${k}">–</b></div><canvas data-c="${k}"></canvas></div>`).join('')}
    </div>`;
  $cards.appendChild(el);
  const c={el,name:el.querySelector('[data-name]'),dot:el.querySelector('[data-dot]'),
           badges:el.querySelector('[data-badges]'),cur:{},cv:{}};
  ['fps','jitter','kbs'].forEach(k=>{c.cur[k]=el.querySelector(`[data-cur="${k}"]`);
    c.cv[k]=el.querySelector(`[data-c="${k}"]`);});
  c.name.textContent=key; cards[key]=c; hist[key]={fps:[],jitter:[],kbs:[]};
  return c;
}

function draw(cv,data,color){
  const dpr=devicePixelRatio||1, w=cv.clientWidth, h=cv.clientHeight;
  if(cv.width!==w*dpr){cv.width=w*dpr;cv.height=h*dpr;}
  const x=cv.getContext('2d'); x.setTransform(dpr,0,0,dpr,0,0); x.clearRect(0,0,w,h);
  x.strokeStyle='#21262d'; x.lineWidth=1;
  for(let i=0;i<=2;i++){const yy=h*i/2+0.5;x.beginPath();x.moveTo(0,yy);x.lineTo(w,yy);x.stroke();}
  if(data.length<2)return;
  let mn=Math.min(...data), mx=Math.max(...data); if(mx-mn<1e-6){mx=mn+1;}
  const pad=(mx-mn)*0.12; mn-=pad; mx+=pad;
  const X=i=>w*i/(N-1), Y=v=>h-(v-mn)/(mx-mn)*h;
  const off=N-data.length;
  x.strokeStyle=color; x.lineWidth=1.6; x.beginPath();
  data.forEach((v,i)=>{const px=X(off+i),py=Y(v);i?x.lineTo(px,py):x.moveTo(px,py);});
  x.stroke();
  x.fillStyle=color; const lpx=X(off+data.length-1),lpy=Y(data[data.length-1]);
  x.beginPath();x.arc(lpx,lpy,2.5,0,7);x.fill();
}

function badge(label,val,cls){return `<span class="b ${cls||''}">${label} <b>${val}</b></span>`;}

function update(snap){
  const keys=Object.keys(snap.sources);
  if(keys.length&&$wait)$wait.remove();
  const ts=new Date().toLocaleTimeString();
  keys.forEach(key=>{
    const s=snap.sources[key]; const c=cards[key]||mkCard(key);
    const h=hist[key];
    h.fps.push(s.fps); h.jitter.push(s.jitter_ms); h.kbs.push(s.kbs);
    ['fps','jitter','kbs'].forEach(k=>{if(h[k].length>N)h[k].shift();});
    const lc=lossCls(s.loss_pct), fc=fpsCls(s.fps,s.send_freq), jc=jitCls(s.jitter_ms,s.send_freq);
    const worst=[lc,fc,jc].includes('red')?'red':[lc,fc,jc].includes('amber')?'amber':'green';
    c.dot.style.background=dotColor(worst);
    c.badges.innerHTML=
      badge('fps',s.fps,fc)+badge('loss%',s.loss_pct,lc)+
      badge('jitter',s.jitter_ms+'±'+s.jitter_sd+'ms',jc)+
      badge('max',s.jitter_max+'ms')+badge('KB/s',s.kbs)+
      badge('frames',s.frames)+badge('lost',s.lost,s.lost?'amber':'')+
      badge('bad',s.bad,s.bad?'red':'')+badge('rssi',s.rssi+'dBm')+
      badge('n_sub',s.n_sub)+badge('freq',(s.send_freq||'?')+'Hz');
    c.cur.fps.textContent=s.fps; c.cur.jitter.textContent=s.jitter_ms;
    c.cur.kbs.textContent=s.kbs;
    draw(c.cv.fps,h.fps,'#58a6ff'); draw(c.cv.jitter,h.jitter,'#d29922');
    draw(c.cv.kbs,h.kbs,'#3fb950');
    log.unshift(`${ts} [${key}] fps=${String(s.fps).padStart(6)} `+
      `frames=${String(s.frames).padStart(7)} KB/s=${String(s.kbs).padStart(6)} `+
      `lost=${String(s.lost).padStart(4)} bad=${String(s.bad).padStart(3)} `+
      `loss=${String(s.loss_pct).padStart(5)}% rssi=${s.rssi} `+
      `jit=${s.jitter_ms}±${s.jitter_sd}ms`);
  });
  if(log.length>200)log.length=200;
  $log.textContent=log.join('\n');
}

function connect(){
  const es=new EventSource('/events');
  es.onopen=()=>{$conn.textContent='connected';$conn.className='up';};
  es.onerror=()=>{$conn.textContent='reconnecting…';$conn.className='down';};
  es.onmessage=e=>{try{update(JSON.parse(e.data));}catch(_){}};
}
connect();
addEventListener('resize',()=>Object.keys(cards).forEach(k=>{const c=cards[k],h=hist[k];
  draw(c.cv.fps,h.fps,'#58a6ff');draw(c.cv.jitter,h.jitter,'#d29922');draw(c.cv.kbs,h.kbs,'#3fb950');}));
</script></body></html>
"""


def _publish_snapshot(t: float, dt: float, flow: FlowStats) -> None:
    """Build the per-source snapshot for the dashboard and publish it under lock.
    Closing the window resets each source's fps / KB/s / jitter accumulators."""
    sources = flow.window_snapshot(dt)
    with _WEB_LOCK:
        _WEB_SNAP[0] = {"t": t, "sources": sources}


def _start_web(host: str, port: int):
    """Daemon HTTP server (stdlib): page + Server-Sent Events. Runs beside the
    capture and only reads the shared snapshot. Returns the server (for shutdown)."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # keep the collector output clean
            pass

        def _send(self, body: bytes, ctype: str):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/events"):
                self._sse()
            elif self.path.startswith("/stats.json"):
                with _WEB_LOCK:
                    snap = _WEB_SNAP[0]
                self._send(json.dumps(snap or {}).encode(), "application/json")
            else:
                self._send(DASHBOARD_HTML.encode("utf-8"), "text/html; charset=utf-8")

        def _sse(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            last_t = object()
            try:
                while _WEB_RUNNING[0]:
                    with _WEB_LOCK:
                        snap = _WEB_SNAP[0]
                    if snap is not None and snap.get("t") != last_t:
                        last_t = snap.get("t")
                        self.wfile.write(f"data: {json.dumps(snap)}\n\n".encode())
                        self.wfile.flush()
                    time.sleep(0.25)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

    srv = ThreadingHTTPServer((host, int(port)), Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def run(session: str, out_dir: str, port: str | int, stats_period: float = 1.0,
        stop_after: float | None = None, web_port: int | None = None,
        force: bool = False, bind: str = "0.0.0.0", web_bind: str = "127.0.0.1",
        quiet: bool = False) -> dict:
    say = (lambda *a, **k: None) if quiet else print
    os.makedirs(out_dir, exist_ok=True)
    bin_path = os.path.join(out_dir, f"{session}.bin")
    json_path = os.path.join(out_dir, f"{session}.json")

    # Overwrite guard: `open(..., "wb")` truncates the file on open (before any
    # frame arrives), so a same-name measurement would be lost SILENTLY and for
    # good. Refuse by default; --force to override.
    existing = [p for p in (bin_path, json_path) if os.path.exists(p)]
    if existing and not force:
        names = ", ".join(os.path.basename(p) for p in existing)
        print(f"[collector] session '{session}' already exists ({names}) in {out_dir}\n"
              f"            -> pick another --session, or pass --force to overwrite.",
              file=sys.stderr)
        sys.exit(2)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, RCVBUF_REQ)
    rcvbuf = sock.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF)  # Linux reports ~2x the set value
    sock.bind((bind, int(port)))
    sock.settimeout(stats_period)

    capped = rcvbuf < RCVBUF_REQ
    say(f"[collector] SO_RCVBUF requested={RCVBUF_REQ // 1024} KiB  effective={rcvbuf // 1024} KiB"
        + ("" if not capped else
           f"  WARNING: CAPPED by net.core.rmem_max — run "
           f"`sudo sysctl -w net.core.rmem_max={RCVBUF_REQ}` before the HIGH end of the sweep "
           f"(otherwise YOUR receiver drops frames, not the ESP)"))

    wall_start = time.time()        # wall clock: only for a human-readable started_at
    t0 = time.monotonic()           # ALL timing below is monotonic (NTP-proof)
    flow = FlowStats()              # per source (ip, port) -> counters + jitter
    last_send_freq = last_n_sub = None
    win_frames = win_bytes = 0
    win_t = t0

    srv = None
    if web_port:
        _WEB_SNAP[0] = None
        _WEB_RUNNING[0] = True
        srv = _start_web(web_bind, web_port)
        say(f"[collector] web dashboard -> http://{web_bind}:{web_port}/  (live SSE)")

    say(f"[collector] bind {bind}:{port}  session={session}  -> {bin_path}")
    say(f"[collector] {'t':>5} {'fps':>7} {'KB/s':>7} {'frames':>8} {'lost':>6} "
        f"{'bad':>5} {'loss%':>6} {'n_sub':>5} {'freq':>4}")

    f = open(bin_path, "wb")
    try:
        while True:
            now = time.monotonic()
            if stop_after and now - t0 >= stop_after:
                break
            try:
                data, src = sock.recvfrom(2048)
            except socket.timeout:
                data = None
            if data:
                arrival_us = time.monotonic_ns() // 1000   # MONOTONIC, never wall time
                fr = flow.ingest(src, data, arrival_us)
                if fr is not None:
                    win_frames += 1
                    win_bytes += len(data)
                    last_send_freq = fr.send_freq
                    last_n_sub = fr.n_sub
                    f.write(REC_HDR.pack(arrival_us, len(data)))
                    f.write(data)

            if now - win_t >= stats_period:
                dt = now - win_t
                tot = flow.totals()
                say(f"[collector] {now - t0:5.0f} {win_frames / dt:7.1f} {win_bytes / dt / 1024:7.1f} "
                    f"{tot['frames']:8d} {tot['lost']:6d} {tot['bad']:5d} {tot['loss_pct']:6.2f} "
                    f"{str(last_n_sub):>5} {str(last_send_freq):>4}")
                if web_port:
                    _publish_snapshot(round(now - t0, 1), dt, flow)
                else:
                    flow.window_snapshot(dt)   # close the window anyway (jitter is per window)
                win_frames = 0
                win_bytes = 0
                win_t = now
    except KeyboardInterrupt:
        say("\n[collector] stopped (Ctrl+C)")
    finally:
        f.close()
        sock.close()
        if srv is not None:
            _WEB_RUNNING[0] = False
            srv.shutdown()

    dur = time.monotonic() - t0
    tot = flow.totals()
    meta = {
        "session": session, "port": int(port),
        "started_at": wall_start, "duration_s": round(dur, 3),
        "frames": tot["frames"], "lost": tot["lost"], "bad": tot["bad"],
        "loss_pct": round(tot["loss_pct"], 3),
        "fps_measured_avg": round(tot["frames"] / dur, 2) if dur else 0.0,  # what was REALLY achieved
        "send_freq_nominal": last_send_freq,   # INTENT; compare with fps_measured_avg
        "rcvbuf_effective": rcvbuf, "rcvbuf_capped": capped,
        "bytes": tot["bytes"], "n_sub": last_n_sub,
        "bin": os.path.basename(bin_path),
    }
    with open(json_path, "w") as jf:
        json.dump(meta, jf, indent=2)
    say(f"[collector] sidecar -> {json_path}  ({meta['frames']} frames, {meta['lost']} lost, "
        f"{meta['bad']} corrupt, {meta['loss_pct']}%)")
    return meta


def selftest(port: int = 5599, quiet: bool = False) -> int:
    """Loopback: a Python sender (bit-exact stand-in for the ESP) sends N frames with
    injected sequence gaps and a few corrupt datagrams; the collector must count
    exactly the gaps (lost) and the corrupt ones (bad)."""
    import tempfile

    out = tempfile.mkdtemp(prefix="csi_selftest_")
    GAPS = {10, 50, 120, 175}     # 4 distinct skipped seq numbers -> 4 lost
    N = 200                       # frames actually sent
    BAD = 3                       # corrupt datagrams interleaved

    def sender():
        time.sleep(0.4)  # let the collector bind
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        seq = 0
        for i in range(N):
            while seq in GAPS:    # robust even to consecutive gaps
                seq += 1
            fr = cp.CsiFrame(seq=seq, local_timestamp=seq * 10000, rssi=-55,
                             n_sub=64, send_freq=100, iq=bytes(64 * 2))
            s.sendto(cp.pack_frame(fr), ("127.0.0.1", port))
            if i in (30, 90, 150):
                s.sendto(b"XXXX" + bytes(140), ("127.0.0.1", port))   # bad magic
            seq += 1
            time.sleep(0.003)     # ~330 Hz, slow enough for zero loopback loss
        s.close()

    th = threading.Thread(target=sender, daemon=True)
    th.start()
    meta = run("selftest", out, port, stats_period=0.5, stop_after=3.0, bind="127.0.0.1", quiet=quiet)
    ok = meta["lost"] == len(GAPS) and meta["frames"] == N and meta["bad"] == BAD
    if not quiet:
        print("\n=== SELFTEST ===")
        print(f"frames received: {meta['frames']}/{N}  | gaps (lost): {meta['lost']} "
              f"(injected: {len(GAPS)})  | corrupt (bad): {meta['bad']} (injected: {BAD})")
        print("OK: collector valid (parse + gaps + bad)" if ok else "FAIL: selftest")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--session", default="session")
    ap.add_argument("--out", default=DEFAULT_OUT, help="sessions directory (env CSI_SESSIONS_DIR)")
    ap.add_argument("--port", default=cp.COLLECTOR_PORT)
    ap.add_argument("--bind", default="0.0.0.0",
                    help="UDP bind address (the ESP must reach it; restrict to the capture interface if you can)")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--web", action="store_true",
                    help="serve a live diagnostics dashboard (fps / jitter / KB/s / loss)")
    ap.add_argument("--web-port", type=int, default=5567, help="dashboard HTTP port (default 5567)")
    ap.add_argument("--web-bind", default="127.0.0.1", help="dashboard bind address (default 127.0.0.1)")
    ap.add_argument("--duration", type=float, default=None,
                    help="auto-stop after N s (hands-free capture: start it, leave the room); else Ctrl+C")
    ap.add_argument("--force", action="store_true",
                    help="allow overwriting a same-name session (refused by default)")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest())
    run(a.session, a.out, a.port, stop_after=a.duration,
        web_port=(a.web_port if a.web else None), force=a.force,
        bind=a.bind, web_bind=a.web_bind)
