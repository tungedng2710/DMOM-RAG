"""Private provider entry point. Open WebUI is the public app on port 7865."""
from app.gateway import make_app

app = make_app()
