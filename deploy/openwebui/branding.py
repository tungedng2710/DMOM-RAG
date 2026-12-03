"""Repeatable TonAI asset overlay; account and conversation storage is untouched."""
from functools import lru_cache
import hashlib
import json
import os
import re
from pathlib import Path
import shutil

NAME = 'TonAI GPTs'
ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / 'assets' / 'tonai'
BRAND_FILES = {
    'favicon.png': 'favicon-512.png',
    'favicon-96x96.png': 'favicon-192.png',
    'favicon.svg': 'favicon.svg',
    'favicon.ico': 'favicon.ico',
    'apple-touch-icon.png': 'favicon-180.png',
    'web-app-manifest-192x192.png': 'favicon-192.png',
    'web-app-manifest-512x512.png': 'favicon-512.png',
    'logo.png': 'app-icon-slate-512.png',
    'logo.svg': 'logo-icon-black.svg',
    'logo-dark.svg': 'logo-icon-white.svg',
    'splash.png': 'logo-black-transparent-512.png',
    'splash-dark.png': 'logo-white-transparent-512.png',
    'user.png': 'favicon-512.png',
}


@lru_cache(maxsize=1)
def brand_version():
    payload = Path(__file__).read_bytes() + b'full-brand-v2' + b''.join((ASSETS / f).read_bytes() for f in sorted(set(BRAND_FILES.values())))
    return hashlib.sha256(payload).hexdigest()[:12]


def brand_url(filename):
    return f'/static/tonai/{brand_version()}/{filename}'


def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tonai-tmp')
    temporary.write_bytes(content)
    temporary.replace(path)


def prepare_frontend():
    source_override = os.getenv('TONAI_FRONTEND_SOURCE')
    source = Path(source_override) if source_override else next((ROOT / '.venv-openwebui/lib').glob('python*/site-packages/open_webui/frontend'))
    build_id = hashlib.sha256((source / 'index.html').read_bytes()).hexdigest()[:16]
    branding_root = Path(os.getenv('TONAI_BRANDING_DIR', ROOT / 'data/openwebui/branding'))
    target = branding_root / f'frontend-{build_id}'

    def link_or_copy(src, dst):
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)

    if not target.exists():
        shutil.copytree(source, target, copy_function=link_or_copy)
    for dest, asset in BRAND_FILES.items():
        content = (ASSETS / asset).read_bytes()
        # Root paths are used by avatars and legacy/browser favicon requests.
        for path in [target / dest, target / 'static' / dest,
                     target / 'static/tonai' / brand_version() / dest]:
            atomic_write(path, content)

    asset_pattern = re.compile(
        r"(?<![\w/.-])/(?:static/)?(" + '|'.join(re.escape(f) for f in BRAND_FILES) + r")(?=[\"'`])"
    )

    def replace_assets(text):
        return asset_pattern.sub(lambda match: brand_url(match.group(1)), text).replace(' / Open WebUI', ' / ' + NAME)

    html = replace_assets((source / 'index.html').read_text())
    html = html.replace('<title>Open WebUI</title>', f'<title>{NAME}</title>')
    # Native chunks have immutable cache headers. A new namespace fetches the
    # updated references even for clients that cached the original chunk names.
    html = html.replace('/_app/', f'/tonai-brand/{brand_version()}/_app/')
    atomic_write(target / 'index.html', html.encode())
    changed = 0
    for src in (source / '_app/immutable').rglob('*.js'):
        if not src.is_file():
            continue
        text = src.read_text()
        updated = replace_assets(text)
        if text != updated:
            atomic_write(target / src.relative_to(source), updated.encode())
            changed += 1
    manifest = {
        'name': NAME, 'short_name': NAME, 'start_url': '/', 'display': 'standalone',
        'icons': [{'src': brand_url('web-app-manifest-192x192.png'), 'sizes': '192x192', 'type': 'image/png', 'purpose': 'any'},
                  {'src': brand_url('web-app-manifest-512x512.png'), 'sizes': '512x512', 'type': 'image/png', 'purpose': 'any'},
                  {'src': brand_url('logo.png'), 'sizes': '512x512', 'type': 'image/png', 'purpose': 'maskable'}],
    }
    for path in [target / 'manifest.json', target / 'static/site.webmanifest']:
        atomic_write(path, json.dumps(manifest).encode())
    atomic_write(target / 'tonai-branding.json', json.dumps({'version': brand_version(), 'chunks_updated': changed}).encode())
    return target
