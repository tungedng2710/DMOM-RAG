import json
from pathlib import Path
import sqlite3

from deploy.openwebui.migrate_docker import copy_database_tree, fingerprint, retarget_copy


def create_database(path, storage):
    with sqlite3.connect(path) as db:
        db.executescript('''
            CREATE TABLE user(id TEXT PRIMARY KEY,name TEXT,email TEXT,role TEXT,last_active_at INTEGER);
            CREATE TABLE auth(id TEXT PRIMARY KEY,password TEXT,session_stamp TEXT);
            CREATE TABLE config(key TEXT PRIMARY KEY,value JSON);
            CREATE TABLE file(id TEXT PRIMARY KEY,user_id TEXT,path TEXT,filename TEXT);
        ''')
        db.execute('INSERT INTO user VALUES(?,?,?,?,?)', ('alice','Alice','alice@example.test','admin',0))
        db.execute('INSERT INTO auth VALUES(?,?,?)', ('alice','existing-password-hash','existing-session-stamp'))
        configs = {'openai.api_base_urls': json.dumps(['http://127.0.0.1:17866/v1','https://other-provider.example/v1']),
                   'openai.api_keys': json.dumps(['existing-dmom-key','existing-provider-key']),
                   'openai.api_configs': json.dumps({'0': {'enable': True}, '1': {'enable': True}}),
                   'ui.enable_signup': 1, 'ui.watermark': None}
        db.executemany('INSERT INTO config VALUES(?,?)', configs.items())
        db.execute('INSERT INTO file VALUES(?,?,?,?)', ('file-1','alice',str(storage / 'uploads/test.txt'),'test.txt'))


def test_copy_keeps_committed_wal_data_and_uploads(tmp_path):
    source = tmp_path / 'native'
    (source / 'uploads').mkdir(parents=True)
    (source / 'uploads/test.txt').write_text('existing upload')
    database = source / 'webui.db'
    create_database(database, source)
    # Leave committed records in the live WAL while taking the snapshot.
    with sqlite3.connect(database) as writer:
        writer.execute('PRAGMA journal_mode=WAL')
        writer.execute('INSERT INTO user VALUES(?,?,?,?,?)',('bob','Bob','bob@example.test','user',0))
        writer.commit()
        destination = tmp_path / 'docker'
        copy_database_tree(source, destination)
        # Check before opening the copy: a later SQLite read may create fresh
        # empty WAL/SHM sidecars, which are not copied native journal data.
        assert not list(destination.glob('*-wal'))
        assert not list(destination.glob('*-shm'))
        assert fingerprint(destination / 'webui.db') == fingerprint(database)
    assert (destination / 'uploads/test.txt').read_text() == 'existing upload'


def test_retarget_changes_only_local_provider_and_upload_path(tmp_path):
    native = tmp_path / 'native'
    native.mkdir()
    database = tmp_path / 'webui.db'
    create_database(database, native)
    before = fingerprint(database)
    retarget_copy(database, native)
    after = fingerprint(database)
    assert before['user'] == after['user']
    assert before['auth'] == after['auth']
    assert before['file'] == after['file']
    for key in before['config']:
        if key != 'openai.api_base_urls':
            assert before['config'][key] == after['config'][key]
    with sqlite3.connect(database) as db:
        urls=json.loads(db.execute("SELECT value FROM config WHERE key='openai.api_base_urls'").fetchone()[0])
        assert urls == ['http://rag:17866/v1','https://other-provider.example/v1']
        assert db.execute('SELECT path FROM file').fetchone()[0] == '/app/backend/data/uploads/test.txt'


def test_branding_supports_container_paths_without_modifying_upstream(tmp_path, monkeypatch):
    from deploy.openwebui.branding import prepare_frontend, brand_version
    source = tmp_path / 'image-build'
    (source / '_app/immutable/chunks').mkdir(parents=True)
    html = '<title>Open WebUI</title><script src="/_app/immutable/chunks/model.js"></script>'
    code = 'const avatar="/user.png";'
    (source / 'index.html').write_text(html)
    (source / '_app/immutable/chunks/model.js').write_text(code)
    monkeypatch.setenv('TONAI_FRONTEND_SOURCE', str(source))
    monkeypatch.setenv('TONAI_BRANDING_DIR', str(tmp_path / 'volume/branding'))
    target = prepare_frontend()
    assert prepare_frontend() == target
    assert target.is_relative_to(tmp_path / 'volume/branding')
    assert 'TonAI GPTs' in (target / 'index.html').read_text()
    assert f'/tonai-brand/{brand_version()}/_app/' in (target / 'index.html').read_text()
    assert '/static/tonai/' in (target / '_app/immutable/chunks/model.js').read_text()
    assert (source / 'index.html').read_text() == html
    assert (source / '_app/immutable/chunks/model.js').read_text() == code


def test_live_verification_allows_legitimate_post_migration_changes(tmp_path, monkeypatch):
    import deploy.openwebui.migrate_docker as migration
    monkeypatch.setattr(migration, 'require_vdb1', lambda path: None)
    def no_live_fingerprint(*args):
        raise AssertionError('Live verification must allow users to change their passwords and chats')
    monkeypatch.setattr(migration, 'fingerprint', no_live_fingerprint)
    class Health:
        def raise_for_status(self):
            pass
        def json(self):
            return {'name': 'TonAI GPTs'}
    monkeypatch.setattr(migration.requests, 'get', lambda *args, **kwargs: Health())
    devices = {'tonai-gpts-openwebui-data': tmp_path / 'openwebui',
               'tonai-gpts-chroma-data': tmp_path / 'chroma',
               'tonai-gpts-rag-cache': tmp_path / 'rag-cache'}
    monkeypatch.setattr(migration.subprocess, 'check_output', lambda args, **kwargs: str(devices[args[3]]))
    migration.verify({'storage': str(tmp_path), 'expected': {}}, 7865)
