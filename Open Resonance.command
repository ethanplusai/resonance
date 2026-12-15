#!/bin/zsh
set -e
cd "$HOME/Library/Application Support/Resonance"
if ! /usr/bin/curl -fs --max-time 2 http://127.0.0.1:11434/api/tags >/dev/null; then
  echo "Open Ollama before starting Live mode."
fi
echo "Resonance opens in your browser. Use Quit studio to clear your session and exit."
exec .venv/bin/resonance-studio
