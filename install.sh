#!/usr/bin/env bash
# Install photo-roll-fix into this folder (creates .venv and a ./rollfix wrapper).
# Needs python3 >= 3.9 with venv (Debian/Ubuntu: sudo apt install python3-venv).
set -euo pipefail
cd "$(dirname "$0")"
command -v python3 >/dev/null || { echo "python3 not found"; exit 1; }
python3 -m venv .venv || { echo "venv failed: try 'sudo apt install python3-venv'"; exit 1; }
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r requirements.txt
cat > rollfix <<'W'
#!/usr/bin/env bash
D="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
exec "$D/.venv/bin/python" "$D/rollfix.py" "$@"
W
chmod +x rollfix rollfix.py
./rollfix --help >/dev/null && echo "OK. Run: $(pwd)/rollfix SCAN_DIR -o OUT_DIR --dry-run"
