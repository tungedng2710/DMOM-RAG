# DMOM Chatbot

Official Code for the Paper [VPHQA_ VIETNAMESE PREGNANCY HEALTH QUESTION ANSWERING DATASET](https://idl-bnc-idrc.dspacedirect.org/server/api/core/bitstreams/0c6bede1-44cc-423f-b35e-4efde1f1faa4/content)

This project builds a Retrieval Augmented Generation (RAG) pipeline over the `tungedng2710/Dmom_dataset` dataset using a local vector database (Chroma) and GLM 5.3 served through an OpenAI-compatible vLLM endpoint.

## Demo

[Open the live DMOM Health AI demo](https://chat.tonai-lab.io.vn)

[![DMOM Health AI in Open WebUI](assets/demo_openwebui.png)](https://chat.tonai-lab.io.vn)

Key choices:
- Vector DB: Chroma (local persistent store)
- Embeddings: via Ollama `/api/embeddings` (default: `bge-m3:latest`)
- Generator: GLM 5.3 (`glm53-flash`) through vLLM
- Dataset: `tungedng2710/Dmom_dataset` (fetched with `datasets`)

Prerequisites
- Python 3.9+
- `pip`
- Ollama installed and running at `http://localhost:7860` for embeddings
- Access to the configured GLM 5.3 vLLM endpoint

Install Ollama
- Linux:
  - `curl -fsSL https://ollama.com/install.sh | sh`
  - Start on port 7860: `export OLLAMA_HOST=0.0.0.0:7860 && ollama serve`
- macOS:
  - `brew install ollama` (or download the app from ollama.com)
  - Start on port 7860: `export OLLAMA_HOST=0.0.0.0:7860 && ollama serve`
- Windows:
  - Install the Ollama app from ollama.com or via `winget install Ollama.Ollama`
  - Run it once, then in a terminal: `setx OLLAMA_HOST 0.0.0.0:7860` and restart Ollama (or use WSL with the Linux command above).
- Docker (optional):
  - `docker run -d --name ollama -p 7860:11434 -v ollama:/root/.ollama ollama/ollama`
  - The API is then available at `http://localhost:7860` (mapped to container’s 11434).

Verify Ollama
- `curl http://localhost:7860/api/tags` should return JSON (empty if no models yet).

Pull required models
- Embeddings (default `bge-m3:latest`):
  - `ollama pull bge-m3:latest`

Install
```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Configure
- Copy `.env.example` to `.env` and adjust values.
- Defaults:
  - `OLLAMA_BASE_URL=http://localhost:7860`
  - `VLLM_BASE_URL=http://171.232.252.135:31585/v1`
  - `VLLM_MODEL=glm53-flash`
  - `VLLM_API_KEY=<bearer token>`
  - `EMBEDDING_MODEL=bge-m3:latest`
  - `CHROMA_DIR=./data/chroma_dmom`
  - `CHROMA_COLLECTION=dmom_qa`

Commands

1) Ingest from local CSV (recommended for dmom_data.csv)
```
python -m tonrag.cli ingest \
  --csv data/dmom_data.csv \
  --text-field Reference \
  --id-field no \
  --chunk-size 800 \
  --chunk-overlap 120
```

2) Ingest from Hugging Face dataset
```
python -m tonrag.cli ingest \
  --dataset tungedng2710/Dmom_dataset \
  --split train \
  --text-field context \
  --id-field id \
  --chunk-size 800 \
  --chunk-overlap 120
```

Notes:
- If you are unsure of field names, run:
  - CSV: `python -m tonrag.cli inspect --csv data/dmom_data.csv`
  - HF: `python -m tonrag.cli inspect --dataset tungedng2710/Dmom_dataset --split train`
- The script tries a few sensible defaults and will suggest possible column names.

3) Answer a single question
```
python -m tonrag.cli query \
  --question "<your question>" \
  --top-k 5
```

4) Evaluate on the dataset (quick lexical match)
```
# CSV example
python -m tonrag.cli eval \
  --csv data/dmom_data.csv \
  --question-field instruction \
  --answer-field output \
  --top-k 5 \
  --limit 50

# HF example
python -m tonrag.cli eval \
  --dataset tungedng2710/Dmom_dataset \
  --split validation \
  --question-field question \
  --answer-field answer \
  --top-k 5 \
  --limit 50
```

Project Structure
- `tonrag/config.py` – environment/config defaults
- `tonrag/embeddings.py` – Ollama embeddings client; ST fallback if available
- `tonrag/llm.py` – OpenAI-compatible GLM 5.3 vLLM client
- `tonrag/vectorstore.py` – Chroma wrapper
- `tonrag/dataset.py` – dataset utilities and column auto-detection
- `tonrag/chunking.py` – simple text chunker
- `tonrag/rag.py` – retrieval + prompt assembly + generation
- `tonrag/cli.py` – CLI entry points (ingest/query/eval/inspect)
- `app/gateway.py` – private OpenAI-compatible DMOM provider
- `deploy/openwebui/` – pinned Open WebUI runtime and user services
- `app/static/` – legacy image assets (not the chat frontend)

Troubleshooting
- If embeddings fail, ensure the embedding model is pulled and available in Ollama: `ollama pull bge-m3:latest`.
- If generation fails, verify `VLLM_BASE_URL`, `VLLM_MODEL`, and `VLLM_API_KEY`.
- If dataset download fails, ensure your environment has internet access and the `datasets` package can reach Hugging Face.

Web App

The public chat app is **TonAI GPTs**, powered by upstream [Open WebUI 0.13.5](https://github.com/open-webui/open-webui/releases/tag/v0.13.5), served on **port 7865**. Its native interface provides Markdown chat, scrolling, saved conversations, email/password login, and admin user management. The DMOM vector store and GLM generation stay in the existing Python RAG pipeline.

Architecture:

- Open WebUI: `0.0.0.0:7865`, native authentication and its own SQLite database.
- DMOM provider: `127.0.0.1:17866/v1`, a private OpenAI-compatible adapter using a randomly generated bearer key.
- Model: `dmom-rag`; all responses use DMOM retrieval. Source excerpts appear in Open WebUI's native citation cards. Clarification prompts accept a numbered choice or more details.
- Background model calls for titles, tags, and follow-up suggestions are disabled. The adapter waits for the complete RAG result, then delivers the standard OpenAI SSE response; it does not provide token-by-token generation.

On this host the two services are supervised by the current user's systemd manager:

```bash
systemctl --user status dmom-openwebui dmom-rag
systemctl --user restart dmom-openwebui dmom-rag
journalctl --user -u dmom-openwebui -u dmom-rag -f
```

Open `http://localhost:7865`. The initial native admin login is `admin@dmom.local`; the password is in the owner-readable, Git-ignored `data/openwebui/credentials.txt`. Change it in Open WebUI and delete that credentials file. Add users in Open WebUI's Admin Panel; use the Pending role to disable their access. Fresh installations disable public sign-up; an existing installation retains its saved administrator settings. The previous account database is preserved at `data/auth.sqlite3` but is no longer used; Open WebUI manages its own users.

Installation without Docker

Open WebUI requires Python 3.11 or 3.12, separate from the RAG conda environment. This deployment uses the official slim dependency lock and packaged frontend, without installing model runtimes into the shared conda environment:

```bash
source /media/drive-2t/miniconda3/etc/profile.d/conda.sh
conda activate tungn197
uv venv --python 3.11 .venv-openwebui
uv pip install --python .venv-openwebui/bin/python --no-deps --require-hashes -r deploy/openwebui/requirements-slim.lock
uv pip install --python .venv-openwebui/bin/python --no-deps open-webui==0.13.5
python deploy/openwebui/install.py
systemctl --user enable --now dmom-rag dmom-openwebui
python deploy/openwebui/configure.py
```

After initial provisioning, `configure.py` registers the DMOM model with read access for signed-in members and disables unsupported model capabilities. The installer generates private secrets in `data/openwebui/runtime.json`, installs user service units, and preserves existing settings on rerun. The RAG interpreter is recorded from the active conda environment. Open WebUI data lives in `data/openwebui/storage`; back up that directory and `runtime.json`, separately from `data/chroma_dmom`. Keep the session secret stable. User services start when the user manager starts; unattended boot and operation after logout require user lingering to be enabled by the host administrator.

The provider loads `.env` for the existing vLLM, embeddings, and Chroma settings. Its only endpoints are public `/health`, and bearer-protected `/v1/models` and `/v1/chat/completions`. No custom chat frontend, Gradio app, or old login endpoints are served.

Docker Compose alternative

Docker is not accessible to the current user on this host, so the running installation uses the native services above. With Docker access, the compose configuration provides the same architecture using the official pinned slim image:

```bash
# Stop the native services before binding port 7865 in Docker.
systemctl --user stop dmom-openwebui dmom-rag
docker compose --env-file data/openwebui/deployment.env up --build -d
```

Compose uses a separate `openwebui-data` volume for its own accounts and chats. It does not automatically import the native database. The RAG container has no published port; only Open WebUI is exposed on 7865. Model downloads and local document/audio processing are outside this slim deployment; DMOM uses the existing Chroma store and external generation service.

Validation

```bash
conda activate tungn197
python -m pytest checks/test_gateway.py -q
python checks/openwebui_scroll.py
```

License

Open WebUI is installed unmodified with its upstream license and branding. This repository does not add a new license for its original RAG code.

Branding

The native deployment uses the supplied [TonAI brand pack](https://github.com/tungedng2710/tungedng2710.github.io/tree/main/public/assets/brand_assets), copied into `assets/tonai/`. `deploy/openwebui/branding.py` creates a frontend overlay with the supplied favicon and light/dark splash logos. Root-level icons, default user/model fallback images, notification icons, and PWA icons also use TonAI assets; personal uploaded avatars are preserved. The frontend uses a versioned asset namespace so existing browser caches fetch the replacements. The wrapper sets the app and PWA name to **TonAI GPTs**. The installed upstream build is retained, and branding is reapplied on each service restart.

This deployment had two accounts when the branding was applied; customization uses the upstream license's small-scale branding exception. Revisit the upstream branding terms if access grows beyond its 50-person rolling-30-day threshold. The Compose alternative currently uses the stock upstream image; the native service uses the branded overlay.

The branding deployment keeps `DATA_DIR`, the session secret, uploaded files, credentials, and all existing conversations. A consistent pre-deployment SQLite backup and data-preservation fingerprints are stored under `data/openwebui/backups/` (Git-ignored).
