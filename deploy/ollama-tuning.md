# DGX Host Setup & Ollama Tuning (Run Manually with sudo)

These commands are **not** executed automatically. Review and run them on the DGX host when ready to launch the Docker stack.

## 1. Allow user `piet` to run Docker without sudo
```bash
sudo usermod -aG docker piet
newgrp docker
```

## 2. Configure `ollama.service` for container access, keep-alive, and parallel slots
By default, `ollama.service` binds only to `127.0.0.1:11434` (`host.docker.internal` cannot reach `127.0.0.1` from a bridge container), unloads models after 5 minutes, and processes 1 request at a time.

Create a systemd drop-in override:
```bash
sudo mkdir -p /etc/systemd/system/ollama.service.d
sudo tee /etc/systemd/system/ollama.service.d/override.conf <<'EOF'
[Service]
Environment="OLLAMA_HOST=0.0.0.0:11434"
Environment="OLLAMA_KEEP_ALIVE=-1"
Environment="OLLAMA_NUM_PARALLEL=4"
Environment="OLLAMA_MAX_LOADED_MODELS=2"
EOF

sudo systemctl daemon-reload
sudo systemctl restart ollama
```
> **Firewall note**: If port `11434` should only be reachable from Docker containers and localhost (not LAN), keep your host firewall (`ufw`) denying external `11434` while allowing `docker0` / `br-*`, or bind `OLLAMA_HOST` to the Docker bridge gateway IP.

## 3. Install the PIET RAG systemd boot service
```bash
sudo cp /home/piet/Documents/dev/pietrag/Piet-Rag/deploy/piet-rag.service /etc/systemd/system/piet-rag.service
sudo systemctl daemon-reload
sudo systemctl enable --now piet-rag
```
*(Once `CLOUDFLARE_TUNNEL_TOKEN` is set in `.env`, change `ExecStart` in `/etc/systemd/system/piet-rag.service` to `/usr/bin/docker compose --profile tunnel up -d` and reload.)*
