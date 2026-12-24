# PiVault — Local Open-Source Cloud & AI Assistant (Pi 5)

A lightweight, database-free local cloud storage explorer and Ollama-powered AI workspace designed to run directly on a Raspberry Pi 5. Everything stays on your local network and filesystem inside `vault_storage/`.

---

## Features

- **Local AI Chat (`/`)**
  - Connects to local Ollama (`llama3.2:1b` by default) with persistent HTTP keep-alive connections and `num_ctx` / `keep_alive` tuning.
  - Operating modes: **Normal**, **File Systems**, **Roleplay**, and **Coding**.
  - Optional Vault Visibility toggle that lets the assistant reference files and display inline media preview cards when mentioned.
  - Auto-resizing multi-line composer (`Shift+Enter` for newlines), inline & fenced code blocks with one-click copy (works over plain HTTP LAN).
  - Save, load, rename, and delete chat sessions as `.txt` files (`vault_storage/Saved History`).
  - Searchable local **Memories** system (`vault_storage/Memories`) with automatic keyword tagging and optional context recall.

- **Storage Explorer (`/files-ui`)**
  - Drag-and-drop multi-file uploads streamed directly to disk in 1 MB chunks.
  - Grid and List views (persisted in browser `localStorage`), live search, folder filter chips, collapsible sections, and inline audio/video/image previews.
  - Background **YouTube to MP4 / MP3** converter via `yt-dlp` (bounded worker pool to protect Pi 5 RAM/CPU; MP3 requires `ffmpeg`).
  - **Selective On-Demand Sync** toggles and **Vault Utilities** (auto-sort images by quality bucket, mount/copy local drives, and dry-run temp folder cleanup).

- **Settings (`/settings.html`)**
  - Configure AI operating modes, Ollama model name, assistant name, tone, custom system prompt, and memory recall/persistence.
  - Live-previewed **Dark / Light / System** theme, chat font size (`12px–20px`), compact layout mode, and media preview toggle.
  - Unsaved-change tracking, `Ctrl+S` / `⌘S` save shortcut, and one-click reset to defaults.

- **Games (`/games.html`)**
  - Served alongside the main workspace via the unified PiVault navigation bar.

---

## Project Structure

```text
PiOpenSourceCloud/
├── main.py              # FastAPI backend, caching, Ollama & yt-dlp engine
├── index.html           # Local AI chat UI
├── files.html           # Storage Explorer UI
├── settings.html        # Settings & live preview UI
├── games.html           # Games UI
├── start_server.sh      # Launch script
├── .gitignore           # Excludes env/, vault_storage/, __pycache__/, logs
└── vault_storage/       # Auto-created on startup (anchored to main.py)
    ├── General/
    ├── Images/
    ├── Videos/
    ├── Documents/
    ├── Music/
    ├── Saved History/
    ├── Memories/
    ├── .ai_state.json   # Persisted AI & UI settings
    └── .sync_state.json # Persisted folder sync flags


<details>
<summary><strong>Quick Start (click to expand)</strong></summary>

```bash
cd ~/PiOpenSourceCloud
python3 -m venv env
./env/bin/pip install fastapi uvicorn python-multipart requests yt-dlp
ollama pull llama3.2:1b
./env/bin/python -m uvicorn main:app --host 0.0.0.0 --port 8000

