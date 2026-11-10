#!/usr/bin/env bash
# Script de lancement unifié de DataPrep Studio

set -e

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
PYTHON_BIN="/Library/Frameworks/Python.framework/Versions/3.14/bin/python3"
NODE_BIN_DIR="/Users/mac/.gemini/antigravity/scratch/node-v20.18.0-darwin-x64/bin"
export PATH="$NODE_BIN_DIR:$PATH"

echo "=========================================================="
echo "      Lancement de DataPrep Studio v2.0 (FastAPI + React) "
echo "=========================================================="

echo "Mode Production unifiée : FastAPI sert l'API REST et le Frontend React compilé"
echo "Ouvrez votre navigateur sur : http://localhost:8000"

cd "$DIR/backend"
PYTHONPATH=. $PYTHON_BIN -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
