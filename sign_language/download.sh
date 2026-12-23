#!/usr/bin/env bash
set -euo pipefail

DEST="${1:-./asl_citizen}"
URL="https://download.microsoft.com/download/b/8/8/b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip"

mkdir -p "$DEST"
cd "$DEST"

# -c resumes an interrupted download
wget -c "$URL" -O ASL_Citizen.zip

unzip -q ASL_Citizen.zip
echo "Done. Files are in $(pwd)"