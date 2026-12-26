#!/usr/bin/env bash
set -euo pipefail
mkdir -p "$HOME/.config/systemd/user"
cp -v "$(pwd)/pica.service" "$HOME/.config/systemd/user/pica.service"
sudo loginctl enable-linger "$USER" || true
systemctl --user daemon-reload
systemctl --user enable --now pica.service
echo ""
echo "[OK] Pica AI auto-start service installed & running!"
echo "Check status : systemctl --user status pica.service"
echo "Live logs    : journalctl --user -u pica.service -f"
echo "Stop service : systemctl --user stop pica.service"
