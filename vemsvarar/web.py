"""A one-page local web demo: python -m vemsvarar serve

Standard library only. Binds to 127.0.0.1 by default, stores nothing and
logs no questions. GET / shows the page; GET /api/route?q=... returns the
same JSON as `ask --json`.
"""
import html
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .router import ABSTAIN_MESSAGE, THRESHOLD, route

MAX_QUESTION = 1000  # characters; longer input is cut, the model only needs a sentence or two

PAGE = """<!doctype html>
<html lang="sv"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Vem svarar?</title>
<style>
 :root {{ --bg:#fbfaf7; --fg:#1b2a41; --muted:#5b6470; --accent:#2f6f8f; --warn:#c2562b; --bar:#d9e6ee; }}
 @media (prefers-color-scheme: dark) {{ :root {{ --bg:#14181f; --fg:#e8ecf1; --muted:#9aa4b1; --accent:#6fb3d6; --warn:#e8875f; --bar:#263544; }} }}
 body {{ font-family: system-ui, sans-serif; background:var(--bg); color:var(--fg); max-width:42rem; margin:2rem auto; padding:0 1rem; line-height:1.45; }}
 textarea {{ width:100%; box-sizing:border-box; font:inherit; padding:.6rem; min-height:4.5rem; }}
 button {{ font:inherit; padding:.45rem 1rem; margin-top:.5rem; background:var(--accent); color:#fff; border:0; border-radius:4px; cursor:pointer; }}
 .answer {{ font-size:1.25rem; margin:1.2rem 0 .3rem; }} .abstain {{ color:var(--warn); }}
 .muted {{ color:var(--muted); font-size:.9rem; }}
 table {{ border-collapse:collapse; width:100%; margin-top:.6rem; }} td {{ padding:.15rem .4rem; }}
 .bar {{ background:var(--bar); height:.8rem; }} .bar span {{ display:block; height:100%; background:var(--accent); }}
</style></head><body>
<h1>Vem svarar?</h1>
<p class="muted">Skriv en fråga på svenska. Verktyget föreslår vilken myndighet som troligen handlägger den, visar varför,
och avstår när det är osäkert (under {threshold:.0%}). Ett stöd för den som svarar, inte ett beslut. Inget sparas.</p>
<form method="get" action="/"><textarea name="q" required maxlength="{maxlen}">{question}</textarea>
<button type="submit">Fråga</button></form>
{result}
<p class="muted">Sex möjliga svar: Arbetsförmedlingen, CSN, Försäkringskassan, Kommunen, Migrationsverket, Skatteverket.
Frågor till andra myndigheter (Polisen, Kronofogden, regionen ...) känner verktyget inte till, och det avstår bara på ungefär hälften av dem.
Se <a href="https://github.com/abdimannor/vem-svarar">README</a> för mätningar och kända fel.</p>
</body></html>"""


def render_result(d):
    if d is None:
        return ""
    if d.abstained:
        head = f'<p class="answer abstain">{html.escape(ABSTAIN_MESSAGE)}</p>'
    else:
        why = ", ".join(html.escape(w) for w in d.reasons) or "-"
        head = (f'<p class="answer">Troligast: <strong>{html.escape(d.authority)}</strong> ({d.confidence:.0%})</p>'
                f'<p class="muted">Ord som talar för {html.escape(d.authority)} snarare än {html.escape(d.ranked[1][0])}: {why}</p>')
    rows = "".join(
        f'<tr><td>{html.escape(a)}</td><td style="width:55%"><div class="bar"><span style="width:{p * 100:.1f}%"></span></div></td>'
        f'<td>{p:.0%}</td></tr>' for a, p in d.ranked)
    return head + f"<table>{rows}</table>"


def make_handler(model, threshold):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status, body, content_type):
            data = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            url = urlparse(self.path)
            q = (parse_qs(url.query).get("q") or [""])[0].strip()[:MAX_QUESTION]
            if url.path == "/api/route":
                if not q:
                    return self._send(400, json.dumps({"error": "missing q"}), "application/json")
                d = route(model, q, threshold)
                return self._send(200, json.dumps(d.to_dict(), ensure_ascii=False), "application/json; charset=utf-8")
            if url.path != "/":
                return self._send(404, "not found", "text/plain; charset=utf-8")
            d = route(model, q, threshold) if q else None
            page = PAGE.format(threshold=threshold, maxlen=MAX_QUESTION, question=html.escape(q), result=render_result(d))
            return self._send(200, page, "text/html; charset=utf-8")

        def log_message(self, *args):  # do not log questions
            pass

    return Handler


def serve(model, host="127.0.0.1", port=8000, threshold=THRESHOLD):
    server = ThreadingHTTPServer((host, port), make_handler(model, threshold))
    print(f"Vem svarar? on http://{host}:{server.server_port}/  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
