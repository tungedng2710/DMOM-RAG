"""Provision private runtime settings and user service units after installing dependencies."""
import argparse
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser()
parser.add_argument('--admin-email', default='admin@dmom.local')
args = parser.parse_args()
data = ROOT / 'data' / 'openwebui'
data.mkdir(parents=True, exist_ok=True)
data.chmod(0o700)
path = data / 'runtime.json'
if not path.exists():
    password = secrets.token_urlsafe(24)
    config = {'gateway_python': sys.executable, 'gateway_key': secrets.token_urlsafe(48),
              'webui_secret': secrets.token_urlsafe(48), 'admin_email': args.admin_email,
              'admin_password': password}
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, 'w') as f:
        json.dump(config, f, indent=2)
    fd = os.open(data / 'credentials.txt', os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, 'w') as f:
        f.write(f"Email: {args.admin_email}\nPassword: {password}\nChange your password in Open WebUI, then delete this file.\n")
config = json.loads(path.read_text())
# Compose uses a separate native Open WebUI volume; secret values never enter source control.
env_file = data / 'deployment.env'
fd = os.open(env_file, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600)
with os.fdopen(fd, 'w') as f:
    for key, value in {'DMOM_GATEWAY_API_KEY': config['gateway_key'], 'WEBUI_SECRET_KEY': config['webui_secret'],
                       'WEBUI_ADMIN_EMAIL': config['admin_email'], 'WEBUI_ADMIN_PASSWORD': config.get('admin_password', '')}.items():
        f.write(f'{key}={value}\n')
unitdir = Path.home() / '.config/systemd/user'
unitdir.mkdir(parents=True, exist_ok=True)
for name in ['dmom-rag', 'dmom-openwebui']:
    text = (ROOT / f'deploy/openwebui/{name}.service').read_text()
    text = text.replace('@ROOT@', str(ROOT)).replace('@PYTHON@', config['gateway_python'])
    (unitdir / f'{name}.service').write_text(text)
subprocess.run(['systemctl', '--user', 'daemon-reload'], check=True)
print('Runtime settings and user services installed. Credentials: data/openwebui/credentials.txt')
