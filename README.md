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
- DMOM provider: `http://rag:17866/v1` on the private Docker network, with a randomly generated bearer key and no published host port.
- Model: `dmom-rag`; all responses use DMOM retrieval. Source excerpts appear in Open WebUI's native citation cards. Clarification prompts accept a numbered choice or more details.
- Background model calls for titles, tags, and follow-up suggestions are disabled. The adapter waits for the complete RAG result, then delivers the standard OpenAI SSE response; it does not provide token-by-token generation.

On this host both services run in Docker with `restart: unless-stopped`. Persistent user data, vector data, and the embedding cache are on `/dev/vdb1` under `/media/drive-2t/tonai-gpts`:

```bash
docker compose --env-file /media/drive-2t/tonai-gpts/secrets/compose.env ps
docker compose --env-file /media/drive-2t/tonai-gpts/secrets/compose.env logs -f
python -m deploy.openwebui.migrate_docker verify
```

Open `http://localhost:7865` and use your existing account. The Docker migration preserves users, current passwords, session secrets, chats, uploaded files, roles, and saved provider connections. Add users in Open WebUI's Admin Panel; use the Pending role to disable their access. Existing administrator settings, including sign-up settings, are preserved.

The old native systemd services are disabled, and their original data is retained for recovery. The final cutover backup is recorded in `/media/drive-2t/tonai-gpts/secrets/migration.json`. Do not restart the old native services against stale data while Docker is serving production.

Installation without Docker

For a separate native installation, Open WebUI requires Python 3.11 or 3.12, separate from the RAG conda environment. The native alternative uses the official slim dependency lock and packaged frontend, without installing model runtimes into the shared conda environment:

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

After initial provisioning, `configure.py` registers the DMOM model with read access for signed-in members and disables unsupported model capabilities. The installer generates private secrets in `data/openwebui/runtime.json`, installs user service units, and preserves existing settings on rerun. The RAG interpreter is recorded from the active conda environment. Native Open WebUI data lives in `data/openwebui/storage`; back up that directory and `runtime.json`, separately from the configured Chroma directory. After migration the live data is in the vdb1 Docker volumes listed below. Keep the session secret stable. User services start when the user manager starts; unattended boot and operation after logout require user lingering to be enabled by the host administrator.

The provider loads `.env` for the existing vLLM, embeddings, and Chroma settings. Its only endpoints are public `/health`, and bearer-protected `/v1/models` and `/v1/chat/completions`. No custom chat frontend, Gradio app, or old login endpoints are served.

Docker migration to vdb1

The Compose deployment builds the TonAI-branded Open WebUI 0.13.5 slim image and a private DMOM provider. It uses named Docker volumes with explicit bind-backed directories on the existing `/dev/vdb1` filesystem:

| Docker volume | Host directory | Container mount |
| --- | --- | --- |
| `tonai-gpts-openwebui-data` | `/media/drive-2t/tonai-gpts/openwebui` | `/app/backend/data` |
| `tonai-gpts-chroma-data` | `/media/drive-2t/tonai-gpts/chroma` | `/app/data/chroma` |
| `tonai-gpts-rag-cache` | `/media/drive-2t/tonai-gpts/rag-cache` | `/home/tonai` |

No disk formatting, remount, or global Docker storage change is needed. Both containers run as the host user's UID/GID, and only Open WebUI exposes a host port (7865). The provider's container Chroma version matches the current native database runtime (1.5.9).

Activate `tungn197` and prepare while the native services are still running:

```bash
python -m deploy.openwebui.migrate_docker prepare
```

Preparation creates consistent SQLite backups, copies uploads and vector data to vdb1, preserves the existing session secret and provider keys, and validates Compose. It changes only the copied DMOM provider URL to `http://rag:17866/v1` and translates native upload paths. Other provider connections, accounts, role settings, and chats remain intact. Secrets are stored in the owner-readable `/media/drive-2t/tonai-gpts/secrets/` directory, outside Git.

Once this user can access the Docker daemon:

```bash
python -m deploy.openwebui.migrate_docker deploy
python -m deploy.openwebui.migrate_docker verify
```

Deployment builds and tests the containers on the loopback-only staging port 17865. It then pauses the native services, takes a final backup to capture changes made during staging, refreshes the migrated data, verifies the containers again, and switches Open WebUI to port 7865. Successful cutover disables the old user services. A cutover failure restarts the untouched native installation; the Docker copies and all backups are retained.

The container refuses to start if the migrated database or users are missing. The migration never creates a replacement administrator or resets passwords. Migrated saved Open WebUI settings take precedence over environment defaults, including user-configured sign-up and provider settings.

Manage the Docker deployment with:

```bash
docker compose --env-file /media/drive-2t/tonai-gpts/secrets/compose.env ps
docker compose --env-file /media/drive-2t/tonai-gpts/secrets/compose.env logs -f
docker compose --env-file /media/drive-2t/tonai-gpts/secrets/compose.env up -d --build
```

Backups and migration verification records live under `/media/drive-2t/tonai-gpts/backups/` and `secrets/migration.json`. Do not remove volumes or resume the old native services after production use without migrating the newer Docker data back first.

Validation

```bash
conda activate tungn197
python -m pytest checks/test_gateway.py checks/test_docker_migration.py -q
python checks/openwebui_scroll.py
```

License

The upstream Open WebUI build and license are retained; TonAI branding is applied through a deployment overlay under the small-scale branding exception. This repository does not add a new license for its original RAG code.

Branding

Both deployment methods use the supplied [TonAI brand pack](https://github.com/tungedng2710/tungedng2710.github.io/tree/main/public/assets/brand_assets), copied into `assets/tonai/`. `deploy/openwebui/branding.py` creates a frontend overlay with the supplied favicon and light/dark splash logos. Root-level icons, default user/model fallback images, notification icons, and PWA icons also use TonAI assets; personal uploaded avatars are preserved. The frontend uses a versioned asset namespace so existing browser caches fetch the replacements. The wrapper sets the app and PWA name to **TonAI GPTs**. The installed upstream build is retained, and branding is reapplied on each service restart.

This deployment had two accounts when the branding was applied; customization uses the upstream license's small-scale branding exception. Revisit the upstream branding terms if access grows beyond its 50-person rolling-30-day threshold. The native and Docker services both use the branded overlay.

The branding deployment keeps `DATA_DIR`, the session secret, uploaded files, credentials, and all existing conversations. A consistent pre-deployment SQLite backup and data-preservation fingerprints are stored under `data/openwebui/backups/` (Git-ignored).
