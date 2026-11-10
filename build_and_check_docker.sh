#!/bin/bash
# Automation script for building, inspecting, testing, and exporting the submission Docker image.
# Per Zalo AI Challenge 2026 - DataMate Submission Guide (§9, §10, §11).
set -euo pipefail

TEAM_NAME="${1:-thizalo}"
IMAGE_NAME="zaic2026_datamate_${TEAM_NAME}:final"

echo "=========================================================="
echo " Building Docker Image: $IMAGE_NAME"
echo " Platform: linux/amd64"
echo "=========================================================="

# 1. Build the image for linux/amd64
docker build --platform linux/amd64 -t "$IMAGE_NAME" .

# 2. Inspect platform and uncompressed size
echo ""
echo "=== Inspecting Image ==="
docker image inspect -f 'OS/Arch: {{.Os}}/{{.Architecture}} | Size: {{.Size}} bytes' "$IMAGE_NAME"

# 3. Verify internal directory layout
echo ""
echo "=== Verifying Folder Layout inside /code ==="
docker run --rm --network none --entrypoint "" "$IMAGE_NAME" find /code -maxdepth 2

# 4. Smoke test scoring command simulation
echo ""
echo "=== Testing Scoring Execution (Offline Smoke Test) ==="
mkdir -p ./tmp_test_result/logs
docker run --rm --network none --shm-size=16g \
  --entrypoint bash \
  -v "$(pwd)/train:/data:ro" \
  -v "$(pwd)/tmp_test_result:/result" \
  "$IMAGE_NAME" /code/predict.sh || true

if [ -f "./tmp_test_result/submission.jsonl" ]; then
    echo "Smoke test SUCCESS: submission.jsonl generated."
    head -n 5 ./tmp_test_result/submission.jsonl
    rm -rf ./tmp_test_result
fi

echo ""
echo "=========================================================="
echo " Next Steps to Export & Submit (§11):"
echo "=========================================================="
echo "1. Export and compress image:"
echo "   set -o pipefail"
echo "   docker save $IMAGE_NAME | gzip > ${IMAGE_NAME%:final}.tar.gz"
echo ""
echo "2. Compute uncompressed byte count:"
echo "   gzip -dc ${IMAGE_NAME%:final}.tar.gz | wc -c"
echo ""
echo "3. Generate MD5 checksum:"
echo "   md5sum ${IMAGE_NAME%:final}.tar.gz > ${IMAGE_NAME%:final}.tar.gz.md5"
echo "=========================================================="
