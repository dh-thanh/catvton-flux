#!/bin/bash
# Script tìm file ops.cu trong môi trường Python (env flux)

# Kích hoạt strict mode
set -e

# Lấy đường dẫn site-packages đầu tiên
PY_SITE=$(python - <<'PY'
import site,sys
sp = site.getsitepackages()
print(sp[0] if sp else '')
PY)

echo ">>> Searching in site-packages: $PY_SITE ..."
grep -R --line-number "ops.cu" "$PY_SITE" || echo "Không thấy trong $PY_SITE"

echo ">>> Searching toàn bộ env site-packages ..."
grep -R --line-number "ops.cu" /SSD1/workspace/Tryonic-AI/envs/flux/lib/python3.10/site-packages/ || echo "Không thấy trong env flux"
