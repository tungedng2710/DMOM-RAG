"""Migrate native TonAI services to Docker volumes on the already-mounted vdb1.

Preparation leaves the native services running. Deployment tests a private staging
port, takes a final stopped-service snapshot, and rolls back on cutover failure.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import time
import tempfile

from dotenv import dotenv_values, set_key
import requests

ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / 'data/openwebui'
SERVICES = ['dmom-openwebui.service', 'dmom-rag.service']


def command(args, **kwargs):
    return subprocess.run(args, check=True, cwd=ROOT, **kwargs)


def stamp():
    return datetime.now().strftime('%Y%m%d-%H%M%S-%f')


def private_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, 'w') as f:
        json.dump(value, f, indent=2)


def require_vdb1(path):
    source = subprocess.check_output(['findmnt', '-n', '-o', 'SOURCE', '--target', str(path)], text=True).strip()
    if source.split('[')[0] != '/dev/vdb1':
        raise RuntimeError(f'{path} is on {source}, expected the existing /dev/vdb1 mount')


def sqlite_backup(source, destination):
    fd, temporary_name = tempfile.mkstemp(prefix='.sqlite-snapshot-', dir=destination.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        with closing(sqlite3.connect(f'file:{source}?mode=ro', uri=True)) as src, closing(sqlite3.connect(temporary)) as dst:
            src.backup(dst)
        temporary.replace(destination)
        destination.chmod(0o600)
    finally:
        if temporary.exists():
            temporary.unlink()


def copy_database_tree(source, destination):
    shutil.copytree(source, destination, ignore=shutil.ignore_patterns('*-wal', '*-shm'))
    for src in source.rglob('*'):
        if src.is_file() and src.suffix in {'.db', '.sqlite3'}:
            with src.open('rb') as f:
                is_sqlite = f.read(16) == b'SQLite format 3\x00'
            if is_sqlite:
                sqlite_backup(src, destination / src.relative_to(source))


def fingerprint(database):
    result = {}
    with closing(sqlite3.connect(f'file:{database}?mode=ro', uri=True)) as db:
        for table in ['user', 'auth', 'chat', 'chat_message', 'file', 'model']:
            columns = [row[1] for row in db.execute(f'PRAGMA table_info("{table}")')]
            if not columns:
                continue
            ignore = {'last_active_at', 'updated_at', 'presence_state'} if table == 'user' else set()
            if table == 'file':
                ignore.add('path')  # Absolute local storage paths are deliberately translated.
            columns = [c for c in columns if c not in ignore]
            projection = ','.join('"' + c + '"' for c in columns)
            rows = db.execute(f'SELECT {projection} FROM "{table}" ORDER BY id').fetchall()
            result[table] = {str(row[0]): hashlib.sha256(json.dumps(row, ensure_ascii=False).encode()).hexdigest() for row in rows}
        result['config'] = {key: hashlib.sha256(json.dumps(value, ensure_ascii=False).encode()).hexdigest() for key, value in db.execute('SELECT key,value FROM config')}
    return result


def retarget_copy(database, original_storage):
    """Change only the native provider address and absolute local upload paths."""
    replacements = {'http://127.0.0.1:17866/v1': 'http://rag:17866/v1',
                    'http://localhost:17866/v1': 'http://rag:17866/v1'}
    with closing(sqlite3.connect(database)) as db, db:
        row = db.execute("SELECT value FROM config WHERE key='openai.api_base_urls'").fetchone()
        if not row:
            raise RuntimeError('Existing provider configuration was not found')
        urls = json.loads(row[0])
        if not any(url in replacements for url in urls):
            raise RuntimeError('Expected native DMOM provider not found; refusing to overwrite connections')
        updated = [replacements.get(url, url) for url in urls]
        db.execute("UPDATE config SET value=? WHERE key='openai.api_base_urls'", (json.dumps(updated),))
        row = db.execute("SELECT value FROM config WHERE key='openai.api_configs'").fetchone()
        if row:
            configs = json.loads(row[0])
            remapped = {replacements.get(key, key): value for key, value in configs.items()}
            if remapped != configs:
                db.execute("UPDATE config SET value=? WHERE key='openai.api_configs'", (json.dumps(remapped),))
        prefix = str(original_storage.resolve()) + '/'
        for file_id, path in db.execute('SELECT id,path FROM file').fetchall():
            if path and path.startswith(prefix):
                db.execute('UPDATE file SET path=? WHERE id=?', ('/app/backend/data/' + path[len(prefix):], file_id))
    # Provider keys, other connections, users, roles, settings, and chats are unchanged.


def prepare(storage):
    require_vdb1(storage.parent)
    storage.mkdir(mode=0o700, parents=True, exist_ok=True)
    require_vdb1(storage)
    state_path = storage / 'secrets/migration.json'
    if state_path.exists():
        print(f'Existing migration state preserved: {state_path}')
        return json.loads(state_path.read_text())
    if any((storage / child).exists() for child in ['openwebui', 'chroma']):
        raise RuntimeError('Destination already contains data without a migration record; refusing to overwrite')
    from tonrag.config import settings
    chroma_source = Path(settings.chroma_dir)
    if not chroma_source.is_absolute():
        chroma_source = ROOT / chroma_source
    if not (chroma_source / 'chroma.sqlite3').is_file():
        raise RuntimeError(f'Existing Chroma database not found: {chroma_source}')
    config = json.loads((NATIVE / 'runtime.json').read_text())
    backup = storage / 'backups' / ('native-preparation-' + stamp())
    backup.mkdir(parents=True, mode=0o700)
    copy_database_tree(NATIVE / 'storage', backup / 'openwebui')
    copy_database_tree(chroma_source, backup / 'chroma')
    shutil.copy2(NATIVE / 'runtime.json', backup / 'runtime.json')
    copy_database_tree(backup / 'openwebui', storage / 'openwebui')
    copy_database_tree(backup / 'chroma', storage / 'chroma')
    (storage / 'rag-cache').mkdir(mode=0o700, exist_ok=True)
    (storage / 'openwebui/home').mkdir(exist_ok=True)
    retarget_copy(storage / 'openwebui/webui.db', NATIVE / 'storage')
    secrets = storage / 'secrets'
    secrets.mkdir(mode=0o700, exist_ok=True)
    provider_env = secrets / 'provider.env'
    provider_env.touch(mode=0o600)
    # Preserve effective provider settings; never print credentials.
    values = {key: value for key, value in dotenv_values(ROOT / '.env').items() if value is not None}
    pid = subprocess.check_output(['systemctl', '--user', 'show', 'dmom-rag', '-p', 'MainPID', '--value'], text=True).strip()
    initial_env = dict(part.split(b'=', 1) for part in Path(f'/proc/{pid}/environ').read_bytes().split(b'\0') if b'=' in part)
    keys = ['OLLAMA_BASE_URL', 'EMBEDDING_MODEL', 'VLLM_BASE_URL', 'VLLM_MODEL', 'VLLM_API_KEY', 'CHROMA_COLLECTION', 'CHROMA_QUERY_MODE', 'TOP_K']
    for key in keys:
        value = initial_env.get(key.encode(), str(values.get(key, '')).encode()).decode()
        if value:
            set_key(provider_env, key, value, quote_mode='always')
    env_file = secrets / 'compose.env'
    env_file.touch(mode=0o600)
    env = {'TONAI_STORAGE_ROOT': str(storage), 'TONAI_PROVIDER_ENV': str(provider_env),
           'TONAI_UID': str(os.getuid()), 'TONAI_GID': str(os.getgid()),
           'DMOM_GATEWAY_API_KEY': config['gateway_key'], 'WEBUI_SECRET_KEY': config['webui_secret'],
           'TONAI_ALLOWED_ORIGINS': config.get('allowed_origins', 'http://localhost:7865;http://127.0.0.1:7865;http://127.0.0.1:17865;https://chat.tonai-lab.io.vn')}
    for key, value in env.items():
        set_key(env_file, key, value, quote_mode='always')
    state = {'storage': str(storage), 'env_file': str(env_file), 'native_chroma': str(chroma_source),
             'backup': str(backup), 'phase': 'prepared',
             'expected': fingerprint(storage / 'openwebui/webui.db')}
    private_json(state_path, state)
    command(['docker', 'compose', '--env-file', str(env_file), 'config', '--quiet'])
    print(f'Prepared vdb1 Docker volumes and a consistent native backup at {backup}')
    print('Native services remain running. No passwords or session secrets were changed.')
    return state


def compose(state, *args, staging=False):
    env = dict(os.environ, TONAI_HTTP_PORT='17865' if staging else '7865',
               TONAI_HTTP_BIND='127.0.0.1' if staging else '0.0.0.0')
    command(['docker', 'compose', '--env-file', state['env_file'], *args], env=env)


def verify(state, port, records=False):
    storage = Path(state['storage'])
    require_vdb1(storage)
    # Strict record checks run on the isolated final copy before it is public.
    # Live users may subsequently change passwords, edit chats, or mark them read.
    if records:
        actual = fingerprint(storage / 'openwebui/webui.db')
        for table, rows in state['expected'].items():
            if any(actual.get(table, {}).get(key) != value for key, value in rows.items()):
                raise RuntimeError(f'Migrated {table} records did not match the preserved snapshot')
    r = requests.get(f'http://127.0.0.1:{port}/api/config', timeout=10)
    r.raise_for_status()
    if r.json().get('name') != 'TonAI GPTs':
        raise RuntimeError('TonAI branding is missing')
    for name, child in [('openwebui-data', 'openwebui'), ('chroma-data', 'chroma'), ('rag-cache', 'rag-cache')]:
        device = subprocess.check_output(['docker', 'volume', 'inspect', f'tonai-gpts-{name}', '--format', '{{.Options.device}}'], text=True).strip()
        if Path(device) != storage / child:
            raise RuntimeError(f'Unexpected backing directory for {name}: {device}')
        require_vdb1(Path(device))
    print('Verified ' + ('preserved records, ' if records else '') + 'service health, branding, and Docker volume backing paths on /dev/vdb1.')


def deploy(state):
    # Fail before touching the native services if Docker access or build is unavailable.
    command(['docker', 'info', '--format', '{{.ServerVersion}}'])
    if state['phase'] == 'docker-running':
        verify(state, 7865)
        return
    compose(state, 'build')
    compose(state, 'up', '-d', '--wait', '--wait-timeout', '240', staging=True)
    verify(state, 17865, records=True)
    compose(state, 'down', staging=True)  # Named volumes and native originals are retained.
    paused = False
    try:
        command(['systemctl', '--user', 'stop', *SERVICES])
        paused = True
        storage = Path(state['storage'])
        backup = storage / 'backups' / ('native-cutover-' + stamp())
        backup.mkdir(parents=True, mode=0o700)
        copy_database_tree(NATIVE / 'storage', backup / 'openwebui')
        copy_database_tree(Path(state['native_chroma']), backup / 'chroma')
        shutil.copy2(NATIVE / 'runtime.json', backup / 'runtime.json')
        for child in ['openwebui', 'chroma']:
            (storage / child).rename(backup / ('staging-' + child))
            copy_database_tree(backup / child, storage / child)
        (storage / 'openwebui/home').mkdir(exist_ok=True)
        retarget_copy(storage / 'openwebui/webui.db', NATIVE / 'storage')
        state.update(backup=str(backup), expected=fingerprint(storage / 'openwebui/webui.db'), phase='cutover')
        private_json(storage / 'secrets/migration.json', state)
        compose(state, 'up', '-d', '--wait', '--wait-timeout', '240', staging=True)
        verify(state, 17865, records=True)
        compose(state, 'up', '-d', '--no-deps', '--wait', '--wait-timeout', '240', 'openwebui')
        verify(state, 7865)
        command(['systemctl', '--user', 'disable', *SERVICES])
        state['phase'] = 'docker-running'
        private_json(storage / 'secrets/migration.json', state)
        print('TonAI GPTs is running in Docker on port 7865; native originals and cutover backups are retained.')
    except Exception:
        if paused:
            try:
                compose(state, 'down')
            finally:
                command(['systemctl', '--user', 'start', 'dmom-rag.service', 'dmom-openwebui.service'])
                print('Cutover failed; restarted the untouched native services. Docker data and backups were retained.')
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'deploy', 'verify'])
    parser.add_argument('--storage-root', type=Path, default=Path('/media/drive-2t/tonai-gpts'))
    args = parser.parse_args()
    storage = args.storage_root.resolve()
    if args.action == 'prepare':
        prepare(storage)
        return
    state = json.loads((storage / 'secrets/migration.json').read_text())
    if args.action == 'deploy':
        deploy(state)
    else:
        verify(state, 7865 if state['phase'] == 'docker-running' else 17865, records=state['phase'] != 'docker-running')


if __name__ == '__main__':
    main()
