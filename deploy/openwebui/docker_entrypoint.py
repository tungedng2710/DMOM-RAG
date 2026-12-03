"""Run the branded container against the migrated persistent database."""
import os
from pathlib import Path
import sqlite3
import sys

from deploy.openwebui.branding import NAME, prepare_frontend

data = Path(os.environ.get('DATA_DIR', '/app/backend/data'))
if os.getenv('TONAI_REQUIRE_EXISTING_DATA', 'true').lower() == 'true':
    database = data / 'webui.db'
    if not database.is_file():
        raise SystemExit('Migrated webui.db is missing; refusing to create an empty installation')
    with sqlite3.connect(f'file:{database}?mode=ro', uri=True) as db:
        if db.execute('SELECT count(*) FROM user').fetchone()[0] == 0:
            raise SystemExit('Migrated users are missing; refusing to replace the installation')

os.environ['FRONTEND_BUILD_DIR'] = str(prepare_frontend())
os.environ['WEBUI_NAME'] = NAME
os.environ['FROM_INIT_PY'] = 'false'
os.execv(sys.executable, [sys.executable, '-m', 'uvicorn', 'deploy.openwebui.branded_app:app',
                         '--host', '0.0.0.0', '--port', os.getenv('PORT', '8080'), '--workers', '1'])
