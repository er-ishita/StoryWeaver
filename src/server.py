import argparse
import json
import mimetypes
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from .generate_panels import ARCS, generate
from .panel_model import ADAPTER, ROOT, RUNS

WEB = ROOT / 'frontend'
FILES = {'/': WEB / 'index.html', '/studio.css': WEB / 'studio.css', '/studio.js': WEB / 'studio.js',
         '/cover.svg': WEB / 'cover.svg', '/demo.json': ROOT / 'examples' / 'guided_demo.json'}
WRITER = threading.Lock()


def field(value, limit):
    if not isinstance(value, str) or not value.strip() or len(value) > limit or '|' in value or not value.isprintable():
        raise ValueError(f'Enter plain text up to {limit} characters without line breaks or pipes.')
    return value.strip()


def parse_request(data):
    if not isinstance(data, dict):
        raise ValueError('Expected a story brief.')
    emotion = field(data.get('emotion'), 16)
    cast = data.get('cast')
    count = data.get('count')
    if emotion not in ARCS or type(count) is not int or count not in (4, 5):
        raise ValueError('Choose an emotion and four or five panels.')
    if not isinstance(cast, list) or len(cast) != 2:
        raise ValueError('Please enter two characters.')
    names = [field(name, 32) for name in cast]
    if names[0].casefold() == names[1].casefold():
        raise ValueError('Give each character a different name.')
    beats = ARCS[emotion].copy()
    if count == 5:
        beats.insert(2, 'reflection')
    item = dict(premise=field(data.get('premise'), 320), scene=field(data.get('scene'), 80),
                cast=names, emotion=emotion, beats=beats)
    if 'shots' in data:
        if not isinstance(data['shots'], list) or len(data['shots']) != count:
            raise ValueError('Provide one action for every panel.')
        item['shots'] = [field(shot, 180) for shot in data['shots']]
    return item


class Studio(BaseHTTPRequestHandler):
    def send_data(self, status, payload, mime='application/json'):
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(status)
        self.send_header('Content-Type', mime + '; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Content-Security-Policy', "default-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path in FILES:
            asset = FILES[path]
            return self.send_data(200, asset.read_bytes(), mimetypes.guess_type(asset.name)[0])
        if path == '/api/history':
            stories = []
            paths = sorted(RUNS.glob('studio-*.json'), key=lambda entry: entry.stat().st_mtime, reverse=True)
            for entry in paths[:50]:
                try:
                    stories.append(json.loads(entry.read_text(encoding='utf8')))
                except (OSError, ValueError):
                    continue
            return self.send_data(200, stories)
        self.send_error(404)

    def do_POST(self):
        if self.path != '/api/generate':
            return self.send_error(404)
        port = self.server.server_port
        if self.headers.get('Origin') not in (None, f'http://127.0.0.1:{port}', f'http://localhost:{port}'):
            return self.send_error(403)
        if self.headers.get_content_type() != 'application/json':
            return self.send_error(415)
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 16384:
                return self.send_data(413, dict(error='Invalid request size.'))
            item = parse_request(json.loads(self.rfile.read(length)))
        except ValueError as error:
            return self.send_data(400, dict(error=str(error)))
        if not all((ADAPTER / name).is_file() for name in ('adapter_config.json', 'adapter_model.safetensors')):
            return self.send_data(503, dict(error='Install the adapter files from Google Drive as described in the README.'))
        if not WRITER.acquire(blocking=False):
            return self.send_data(409, dict(error='Another story is being written. Try again when it finishes.'))
        try:
            seed = secrets.randbits(48)
            result = generate(item, seed, 12, RUNS.glob('*.json'))
            RUNS.mkdir(exist_ok=True)
            with (RUNS / f'studio-{seed}.json').open('x', encoding='utf8') as output:
                json.dump(result, output, indent=2, ensure_ascii=False)
        except ValueError as error:
            return self.send_data(422, dict(error=str(error)))
        except (OSError, RuntimeError):
            return self.send_data(503, dict(error='Check the cached base model, available memory and output permissions.'))
        finally:
            WRITER.release()
        self.send_data(200, result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8765)
    server = ThreadingHTTPServer(('127.0.0.1', parser.parse_args().port), Studio)
    print(f'StoryWeaver: http://127.0.0.1:{server.server_port}', flush=True)
    server.serve_forever()
