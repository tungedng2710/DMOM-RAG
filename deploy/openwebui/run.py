"""Launch a service with secrets loaded from an owner-readable runtime file."""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data' / 'openwebui'
parser = argparse.ArgumentParser()
parser.add_argument('service', choices=['gateway', 'webui'])
parser.add_argument('--port', type=int)
args = parser.parse_args()
config = json.loads((DATA / 'runtime.json').read_text())
env = dict(os.environ, PYTHONUNBUFFERED='1')
os.chdir(ROOT)
if args.service == 'gateway':
    python = config['gateway_python']
    env['DMOM_GATEWAY_API_KEY'] = config['gateway_key']
    command = [python, '-m', 'uvicorn', 'app.main:app', '--host', '127.0.0.1', '--port', str(args.port or 17866)]
else:
    from branding import NAME, prepare_frontend
    frontend = prepare_frontend()
    (DATA / 'storage').mkdir(parents=True, exist_ok=True)
    python = str(ROOT / '.venv-openwebui' / 'bin' / 'python')
    env.update({
        'ENV': 'prod', 'USE_SLIM_DOCKER': 'true', 'DATA_DIR': str(DATA / 'storage'),
        'FROM_INIT_PY': 'true', 'FRONTEND_BUILD_DIR': str(frontend),
        'STATIC_DIR': str(DATA / 'branding/static'), 'WEBUI_NAME': NAME,
        'WEBUI_AUTH': 'true', 'ENABLE_SIGNUP': 'false', 'DEFAULT_USER_ROLE': 'pending',
        'WEBUI_SECRET_KEY': config['webui_secret'], 'JWT_EXPIRES_IN': '12h',
        'OPENAI_API_BASE_URL': 'http://127.0.0.1:17866/v1',
        'OPENAI_API_KEY': config['gateway_key'], 'ENABLE_OPENAI_API': 'true',
        'ENABLE_OLLAMA_API': 'false', 'DEFAULT_MODELS': 'dmom-rag',
        'ENABLE_TITLE_GENERATION': 'false', 'ENABLE_TAGS_GENERATION': 'false',
        'ENABLE_FOLLOW_UP_GENERATION': 'false', 'ENABLE_AUTOCOMPLETE_GENERATION': 'false',
        'ENABLE_EVALUATION_ARENA_MODELS': 'false', 'ENABLE_VERSION_UPDATE_CHECK': 'false',
        'RAG_EMBEDDING_ENGINE': 'openai', 'RAG_EMBEDDING_MODEL_AUTO_UPDATE': 'false',
        'SCARF_NO_ANALYTICS': 'true', 'DO_NOT_TRACK': 'true', 'ANONYMIZED_TELEMETRY': 'false',
        'FORWARDED_ALLOW_IPS': '127.0.0.1', 'UVICORN_WORKERS': '1',
        'CORS_ALLOW_ORIGIN': config.get('allowed_origins', 'http://localhost:7865;http://127.0.0.1:7865;http://127.0.0.1:17865;https://chat.tonai-lab.io.vn'),
    })
    if config.get('admin_password'):
        env.update(WEBUI_ADMIN_EMAIL=config['admin_email'], WEBUI_ADMIN_PASSWORD=config['admin_password'], WEBUI_ADMIN_NAME='DMOM Admin')
    command = [python, '-m', 'uvicorn', 'deploy.openwebui.branded_app:app', '--host', '0.0.0.0', '--port', str(args.port or 7865), '--workers', '1']
os.execve(command[0], command, env)
