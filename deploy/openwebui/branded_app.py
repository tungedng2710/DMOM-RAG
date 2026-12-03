"""TonAI branding wrapper for the small deployment's upstream Open WebUI app."""
import json
import os
from pathlib import Path

from open_webui.main import app
from starlette.responses import JSONResponse
from starlette.routing import Mount
from starlette.staticfiles import StaticFiles

from deploy.openwebui.branding import BRAND_FILES, NAME, brand_url, brand_version

# This deployment is within the upstream license's <=50-user branding exception.
app.state.WEBUI_NAME = NAME
frontend = Path(os.environ['FRONTEND_BUILD_DIR'])
# Insert before Open WebUI's catch-all SPA mount, preserving API routes.
app.router.routes.insert(-1, Mount(f'/tonai-brand/{brand_version()}', app=StaticFiles(directory=frontend)))


@app.middleware('http')
async def brand_assets(request, call_next):
    if request.url.path == '/manifest.json':
        return JSONResponse(json.loads((frontend / 'manifest.json').read_text()), headers={'Cache-Control': 'no-cache'})
    response = await call_next(request)
    location = response.headers.get('location', '')
    if location in {prefix + name for prefix in ['/', '/static/'] for name in BRAND_FILES}:
        response.headers['Location'] = brand_url(location.rsplit('/', 1)[-1])
    if request.url.path.rsplit('/', 1)[-1] in BRAND_FILES:
        response.headers['Cache-Control'] = 'no-cache, must-revalidate'
    return response
