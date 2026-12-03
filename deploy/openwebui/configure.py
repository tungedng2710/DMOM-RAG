"""One-time native model setup. Run against a freshly provisioned Open WebUI."""
import argparse
import json
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser()
parser.add_argument('--url', default='http://127.0.0.1:7865')
args = parser.parse_args()
config = json.loads((ROOT / 'data/openwebui/runtime.json').read_text())
s = requests.Session()
r = s.post(args.url + '/api/v1/auths/signin', json={'email': config['admin_email'], 'password': config['admin_password']}, timeout=15)
r.raise_for_status()
s.headers['Authorization'] = 'Bearer ' + r.json()['token']
model = {'id': 'dmom-rag', 'base_model_id': None, 'name': 'TonAI GPTs', 'params': {},
         'meta': {'description': 'Trợ lý kiến thức sức khỏe thai kỳ từ kho dữ liệu DMOM.',
                  'capabilities': {'vision': False, 'file_context': False, 'web_search': False,
                                   'image_generation': False, 'code_interpreter': False}},
         'access_grants': [{'principal_type': 'user', 'principal_id': '*', 'permission': 'read'}]}
r = s.get(args.url + '/api/models', timeout=20)
r.raise_for_status()
existing = next((m for m in r.json()['data'] if m['id'] == 'dmom-rag'), None)
if not existing or not existing.get('info'):
    r = s.post(args.url + '/api/v1/models/create', json=model, timeout=15)
    r.raise_for_status()
print('Native DMOM model configured for signed-in members.')
