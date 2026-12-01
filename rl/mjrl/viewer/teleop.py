"""Small browser-based teleoperation panel for PPO replay.

The HTTP server runs on a daemon thread. Its handlers pass plain floats to
Operator; the simulation thread remains the only thread that touches tensors.
"""
from __future__ import annotations

import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Jumper teleoperation</title>
<style>
:root{color-scheme:dark;font:15px system-ui,sans-serif;background:#111827;color:#e5e7eb}
body{max-width:620px;margin:28px auto;padding:0 18px}
h1{font-size:22px;margin-bottom:5px}p{color:#9ca3af;margin-top:0}
.panel{background:#1f2937;border:1px solid #374151;border-radius:14px;padding:18px;margin:14px 0}
.pad{display:grid;grid-template-columns:repeat(3,1fr);gap:9px;max-width:360px;margin:auto}
button{border:1px solid #4b5563;background:#374151;color:white;border-radius:10px;
padding:16px 8px;font-size:15px;font-weight:600;touch-action:none;user-select:none}
button:active,button.held{background:#2563eb;border-color:#60a5fa}
.stop{background:#991b1b;border-color:#ef4444}.release{background:#4b5563}
.spacer{visibility:hidden}
.slider{display:grid;grid-template-columns:75px 1fr 48px;gap:12px;align-items:center;margin:16px 0}
input{width:100%;accent-color:#60a5fa}output{text-align:right;font-variant-numeric:tabular-nums}
.actions{display:flex;gap:10px;justify-content:center;flex-wrap:wrap}
.actions button{min-width:130px}
small{color:#9ca3af;display:block;text-align:center;margin-top:12px}
</style>
</head>
<body>
<h1>Jumper PPO teleoperation</h1>
<p>Hold a direction to drive. Release it to return that axis to zero.</p>
<section class="panel">
<div class="pad">
<div class="spacer"></div><button data-axis="lin_vel_x" data-value="1">Forward</button><div class="spacer"></div>
<button data-axis="lin_vel_y" data-value="1">Left</button>
<button class="stop" id="stop">Stop</button>
<button data-axis="lin_vel_y" data-value="-1">Right</button>
<div class="spacer"></div><button data-axis="lin_vel_x" data-value="-1">Backward</button><div class="spacer"></div>
</div>
<div class="actions" style="margin-top:12px">
<button data-axis="ang_vel_z" data-value="1">Rotate left</button>
<button data-axis="ang_vel_z" data-value="-1">Rotate right</button>
</div>
</section>
<section class="panel">
<strong>Velocity sliders</strong>
<div class="slider"><label for="vx">Forward</label><input id="vx" type="range" min="-1" max="1" step=".01" value="0"><output id="vxv">0.00</output></div>
<div class="slider"><label for="vy">Lateral</label><input id="vy" type="range" min="-1" max="1" step=".01" value="0"><output id="vyv">0.00</output></div>
<div class="slider"><label for="wz">Yaw</label><input id="wz" type="range" min="-1" max="1" step=".01" value="0"><output id="wzv">0.00</output></div>
<div class="actions">
<button class="stop" id="zero">Zero command</button>
<button class="release" id="release">Release control</button>
</div>
<small id="status">Connecting…</small>
</section>
<script>
const axes={lin_vel_x:0,lin_vel_y:0,ang_vel_z:0};
const statusEl=document.querySelector('#status');
const sliders={lin_vel_x:'vx',lin_vel_y:'vy',ang_vel_z:'wz'};
let sending=Promise.resolve();
function send(){
  const payload={...axes};
  sending=sending.then(()=>fetch('/axes',{method:'POST',
    headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)}))
    .then(r=>{if(!r.ok)throw Error('HTTP '+r.status);statusEl.textContent='GUI control active';})
    .catch(e=>statusEl.textContent='Connection error: '+e.message);
}
function setAxis(axis,value){
  axes[axis]=value;
  const id=sliders[axis], el=document.getElementById(id);
  el.value=value;document.getElementById(id+'v').value=Number(value).toFixed(2);
  send();
}
document.querySelectorAll('button[data-axis]').forEach(btn=>{
  const axis=btn.dataset.axis, value=Number(btn.dataset.value);
  const down=e=>{e.preventDefault();btn.classList.add('held');setAxis(axis,value);};
  const up=e=>{e.preventDefault();btn.classList.remove('held');setAxis(axis,0);};
  btn.addEventListener('pointerdown',down);
  ['pointerup','pointercancel','pointerleave','lostpointercapture'].forEach(ev=>btn.addEventListener(ev,up));
});
Object.entries(sliders).forEach(([axis,id])=>{
  const el=document.getElementById(id);
  el.addEventListener('input',()=>setAxis(axis,Number(el.value)));
});
function zero(){
  Object.keys(axes).forEach(axis=>{axes[axis]=0;});
  Object.entries(sliders).forEach(([axis,id])=>{
    document.getElementById(id).value=0;
    document.getElementById(id+'v').value='0.00';
  });
  send();
}
document.querySelector('#stop').addEventListener('click',zero);
document.querySelector('#zero').addEventListener('click',zero);
document.querySelector('#release').addEventListener('click',()=>{
  zero();
  sending=sending.then(()=>fetch('/release',{method:'POST'}))
    .then(r=>{if(!r.ok)throw Error('HTTP '+r.status);statusEl.textContent='Control released; task sampler resumed';})
    .catch(e=>statusEl.textContent='Connection error: '+e.message);
});
window.addEventListener('blur',zero);
document.addEventListener('visibilitychange',()=>{if(document.hidden)zero();});
send();
</script>
</body></html>"""


class TeleopPanel:
    """Serve a local control page and forward its normalized axes to an Operator."""

    def __init__(self, operator: Any, host: str = "127.0.0.1", port: int = 0):
        self.operator = operator
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path != "/":
                    self.send_error(404)
                    return
                body = _PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                if length > 4096:
                    self.send_error(413)
                    return
                try:
                    if self.path == "/axes":
                        data = json.loads(self.rfile.read(length))
                        owner.operator.gui_axes(data)
                    elif self.path == "/release":
                        owner.operator.gui_release()
                    else:
                        self.send_error(404)
                        return
                except (ValueError, TypeError, KeyError) as exc:
                    self.send_error(400, str(exc))
                    return
                self.send_response(204)
                self.end_headers()

            def log_message(self, fmt, *args):
                return

        self._server = ThreadingHTTPServer((host, port), Handler)
        self._server.daemon_threads = True
        self.url = f"http://{host}:{self._server.server_port}/"
        self._thread = threading.Thread(
            target=self._server.serve_forever, name="jumper-teleop-http", daemon=True
        )

    def start(self, open_browser: bool = True) -> None:
        self._thread.start()
        print(f"[teleop] control panel: {self.url}")
        if open_browser:
            threading.Timer(0.4, lambda: webbrowser.open(self.url)).start()

    def close(self) -> None:
        try:
            self.operator.gui_release()
        finally:
            self._server.shutdown()
            self._server.server_close()
            if self._thread.is_alive():
                self._thread.join(timeout=1.0)
