"""Browser target picker for hierarchical navigation replay."""
from __future__ import annotations

import json
import math
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from mjrl.navigation.env import ACTIONS, ACTION_NAMES


_PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Jumper target</title>
<style>body{max-width:620px;margin:24px auto;padding:0 16px;background:#111827;color:#e5e7eb;font:15px system-ui}h1{font-size:22px}section{background:#1f2937;border:1px solid #374151;border-radius:12px;padding:16px;margin:14px 0}canvas{width:100%;height:auto;background:#101827;border-radius:8px;touch-action:none}label{display:inline-block;margin:8px 10px 8px 0}input{width:100px;padding:8px;background:#111827;color:white;border:1px solid #4b5563;border-radius:6px}button{padding:9px 14px;background:#2563eb;color:white;border:0;border-radius:8px;font-weight:600}#status{color:#9ca3af;margin-top:12px}.action-list{list-style:none;padding:0;margin:10px 0 0;display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:8px}.action-list li{padding:9px;background:#111827;border-radius:8px}.action-list small{display:block;color:#9ca3af;margin-top:3px}</style></head>
<body><h1>Jumper navigation target</h1><p>Click the map to choose a world X/Y target, or enter coordinates in metres.</p>
<section><canvas id="map" width="560" height="420"></canvas><div>
<label>X <input id="x" type="number" step="0.1"></label><label>Y <input id="y" type="number" step="0.1"></label><button id="go">Set target</button>
</div><div id="status">Connecting…</div></section>
<section><strong>DQN movement actions</strong><ul class="action-list">__ACTION_ROWS__</ul></section>
<script>
const c=document.querySelector('#map'),ctx=c.getContext('2d'),status=document.querySelector('#status');let state=null,target=null;const range=4;
function world(px,py){const s=state||{x:0,y:0};return [s.x+(px-c.width/2)*range*2/c.width,s.y+(c.height/2-py)*range*2/c.height]}
function pixel(x,y){return [c.width/2+(x-state.x)*c.width/(range*2),c.height/2-(y-state.y)*c.height/(range*2)]}
function draw(){if(!state)return;ctx.clearRect(0,0,c.width,c.height);ctx.strokeStyle='#263549';ctx.lineWidth=1;for(let i=0;i<=8;i++){let x=i*c.width/8,y=i*c.height/8;ctx.beginPath();ctx.moveTo(x,0);ctx.lineTo(x,c.height);ctx.stroke();ctx.beginPath();ctx.moveTo(0,y);ctx.lineTo(c.width,y);ctx.stroke()}const [rx,ry]=pixel(state.x,state.y);ctx.fillStyle='#60a5fa';ctx.beginPath();ctx.arc(rx,ry,9,0,7);ctx.fill();ctx.fillStyle='white';ctx.fillText('Jumper',rx+12,ry-8);if(target){const [tx,ty]=pixel(target[0],target[1]);ctx.fillStyle='#ef4444';ctx.beginPath();ctx.arc(tx,ty,8,0,7);ctx.fill();ctx.strokeStyle='#fca5a5';ctx.beginPath();ctx.moveTo(rx,ry);ctx.lineTo(tx,ty);ctx.stroke()}}
async function refresh(){try{state=await (await fetch('/state')).json();if(!target){target=[state.x+1.5,state.y];document.querySelector('#x').value=target[0].toFixed(2);document.querySelector('#y').value=target[1].toFixed(2)}draw();status.textContent=`${state.message} · distance ${state.distance.toFixed(2)} m · heading error ${state.heading.toFixed(2)} rad · action ${state.action}`}catch(e){status.textContent='Connection lost: '+e.message}}
function setTarget(){const x=Number(document.querySelector('#x').value),y=Number(document.querySelector('#y').value);if(!Number.isFinite(x)||!Number.isFinite(y))return;target=[x,y];fetch('/target',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({x,y})}).then(r=>{if(!r.ok)throw Error('Target rejected');refresh()}).catch(e=>status.textContent=e.message);draw()}
c.addEventListener('pointerdown',e=>{const r=c.getBoundingClientRect(),p=world((e.clientX-r.left)*c.width/r.width,(e.clientY-r.top)*c.height/r.height);target=p;document.querySelector('#x').value=p[0].toFixed(2);document.querySelector('#y').value=p[1].toFixed(2);setTarget()});document.querySelector('#go').onclick=setTarget;setInterval(refresh,300);refresh();
</script></body></html>"""


def _action_rows() -> str:
    rows = []
    for index, (name, command) in enumerate(zip(ACTION_NAMES, ACTIONS)):
        vx, vy, yaw = command
        rows.append(
            f"<li><b>{index}: {name}</b><small>forward {vx:.2f} m/s · "
            f"lateral {vy:.2f} m/s · yaw {yaw:+.2f} rad/s</small></li>"
        )
    return "".join(rows)


class NavigationTargetPanel:
    """HTTP UI; request handlers only exchange plain Python values."""

    def __init__(self, host="127.0.0.1", port=0):
        self._lock = threading.Lock()
        self._pending = None
        self._state = {"x": 0., "y": 0., "distance": 0., "heading": 0.,
                       "action": "stop", "message": "Waiting for simulation"}
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/":
                    body = _PAGE.replace("__ACTION_ROWS__", _action_rows()).encode()
                    self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
                elif self.path == "/state":
                    with owner._lock: body = json.dumps(owner._state).encode()
                    self.send_response(200); self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
                else: self.send_error(404)

            def do_POST(self):
                if self.path != "/target": self.send_error(404); return
                try:
                    if int(self.headers.get("Content-Length", "0")) > 4096: raise ValueError("request too large")
                    data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                    target = (float(data["x"]), float(data["y"]))
                    if not all(map(math.isfinite, target)): raise ValueError("coordinates must be finite")
                    with owner._lock: owner._pending = target
                except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
                    self.send_error(400, str(exc)); return
                self.send_response(204); self.end_headers()

            def log_message(self, fmt, *args): return

        self._server = ThreadingHTTPServer((host, port), Handler)
        self._server.daemon_threads = True
        self.url = f"http://{host}:{self._server.server_port}/"
        self._thread = threading.Thread(target=self._server.serve_forever, name="jumper-navigation-ui", daemon=True)

    def start(self, open_browser=True):
        self._thread.start(); print(f"[navigation] target panel: {self.url}")
        if open_browser: threading.Timer(.4, lambda: webbrowser.open(self.url)).start()

    def consume_target(self):
        with self._lock:
            target, self._pending = self._pending, None
            return target

    def update_state(self, **state):
        with self._lock: self._state.update(state)

    def close(self):
        self._server.shutdown(); self._server.server_close()
        if self._thread.is_alive(): self._thread.join(timeout=1.)
