"""Exercise native long-message scrolling using a temporary saved chat; delete it afterward."""
import argparse
import json
from pathlib import Path
import time
import uuid

import requests
from playwright.sync_api import sync_playwright

parser = argparse.ArgumentParser()
parser.add_argument('--url', default='http://127.0.0.1:7865')
args = parser.parse_args()
config = json.loads((Path(__file__).resolve().parents[1] / 'data/openwebui/runtime.json').read_text())
s = requests.Session()
r = s.post(args.url + '/api/v1/auths/signin', json={'email': config['admin_email'], 'password': config['admin_password']}, timeout=15)
r.raise_for_status()
token = r.json()['token']
s.headers['Authorization'] = 'Bearer ' + token
user_id, assistant_id = str(uuid.uuid4()), str(uuid.uuid4())
now = int(time.time())
content = 'LONG_ANSWER_START\n\n' + '\n\n'.join(f'Paragraph {i}. ' + 'Long message scrolling verification. ' * 12 for i in range(1, 101)) + '\n\nLONG_ANSWER_END'
user = {'id': user_id, 'parentId': None, 'childrenIds': [assistant_id], 'role': 'user', 'content': 'Temporary scroll verification', 'timestamp': now, 'models': ['dmom-rag']}
assistant = {'id': assistant_id, 'parentId': user_id, 'childrenIds': [], 'role': 'assistant', 'content': content, 'timestamp': now, 'model': 'dmom-rag', 'modelName': 'DMOM Health AI', 'done': True}
chat = {'title': 'Temporary scroll verification', 'models': ['dmom-rag'], 'messages': [user, assistant],
        'history': {'messages': {user_id: user, assistant_id: assistant}, 'currentId': assistant_id}, 'timestamp': now, 'params': {}, 'tags': []}
r = s.post(args.url + '/api/v1/chats/new', json={'chat': chat}, timeout=15)
r.raise_for_status()
chat_id = r.json()['id']
try:
    with sync_playwright() as p:
        browser = p.chromium.launch()
        for width, height in [(1440, 1000), (390, 844)]:
            context = browser.new_context(viewport={'width': width, 'height': height}, reduced_motion='reduce')
            context.add_init_script('localStorage.setItem("token", ' + json.dumps(token) + ')')
            page = context.new_page()
            errors = []
            page.on('pageerror', lambda error: errors.append(str(error)))
            page.goto(args.url + '/c/' + chat_id)
            page.get_by_text('LONG_ANSWER_END', exact=True).wait_for(timeout=30000)
            dismiss = page.get_by_role('button', name="Okay, Let's Go!")
            if dismiss.is_visible():
                dismiss.click()
            page.evaluate('''() => {
                const start = [...document.querySelectorAll('p')].find(e => e.textContent === 'LONG_ANSWER_START');
                for (let e = start.parentElement; e; e = e.parentElement) {
                    if (/(auto|scroll)/.test(getComputedStyle(e).overflowY) && e.scrollHeight > e.clientHeight + 100) {
                        e.setAttribute('data-scroll-verification', '1'); return;
                    }
                }
                throw new Error('No scrollable native message container');
            }''')
            area = page.locator('[data-scroll-verification="1"]')
            area.hover()
            page.mouse.wheel(0, -1000000)
            page.wait_for_function('document.querySelector("[data-scroll-verification]").scrollTop < 5')
            start = page.get_by_text('LONG_ANSWER_START', exact=True).bounding_box()
            bounds = area.bounding_box()
            assert bounds['y'] <= start['y'] < bounds['y'] + bounds['height']
            page.mouse.wheel(0, 1000)
            page.wait_for_function('document.querySelector("[data-scroll-verification]").scrollTop > 100')
            previous = area.evaluate('(e) => e.scrollTop')
            page.mouse.wheel(0, -1000)
            page.wait_for_function('(previous) => document.querySelector("[data-scroll-verification]").scrollTop < previous', arg=previous)
            page.mouse.wheel(0, 1000000)
            page.wait_for_function('''() => {const e=document.querySelector('[data-scroll-verification]'); return e.scrollTop + e.clientHeight >= e.scrollHeight - 5;}''')
            end = page.get_by_text('LONG_ANSWER_END', exact=True).bounding_box()
            bounds = area.bounding_box()
            assert bounds['y'] <= end['y'] < bounds['y'] + bounds['height']
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
            assert not errors, errors
            page.screenshot(path=f'/tmp/openwebui-scroll-{width}.png')
            print(f'PASS {width}x{height}: native Open WebUI scrolls to both ends of a 100-paragraph answer')
            context.close()
        browser.close()
finally:
    s.delete(args.url + '/api/v1/chats/' + chat_id, timeout=15).raise_for_status()
    print('Temporary chat removed.')
