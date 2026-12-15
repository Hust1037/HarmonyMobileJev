#!/usr/bin/env bash
set -euo pipefail

# Cross-compile `hm_portal` for HarmonyOS 6.0 / OpenHarmony aarch64 using DevEco Studio NDK.
# Usage:
#   OHOS_NDK_HOME=/path/to/ohos/native ./build_ohos.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build-ohos-arm64"

if [[ -z "${OHOS_NDK_HOME:-}" ]]; then
  for cand in \
    "/Applications/DevEco-Studio.app/Contents/sdk/default/openharmony/native" \
    "$HOME/Library/OpenHarmony/Sdk/default/openharmony/native" \
    "$HOME/Library/Huawei/Sdk/default/openharmony/native"; do
    if [[ -d "$cand" ]]; then
      OHOS_NDK_HOME="$cand"
      break
    fi
  done
fi

if [[ -z "${OHOS_NDK_HOME:-}" || ! -f "${OHOS_NDK_HOME}/build/cmake/ohos.toolchain.cmake" ]]; then
  echo "ERROR: Set OHOS_NDK_HOME to your OpenHarmony/DevEco native NDK directory (containing build/cmake/ohos.toolchain.cmake)." >&2
  exit 1
fi

cmake -S "$SCRIPT_DIR" -B "$BUILD_DIR" \
  -DCMAKE_TOOLCHAIN_FILE="${OHOS_NDK_HOME}/build/cmake/ohos.toolchain.cmake" \
  -DOHOS_ARCH=arm64-v8a \
  -DCMAKE_BUILD_TYPE=Release \
  -DHM_PORTAL_BUILD_TESTS=OFF \
  -DHM_PORTAL_STATIC_LIBCXX=ON

cmake --build "$BUILD_DIR" --parallel

echo "Built binary: ${BUILD_DIR}/hm_portal"
echo "Deploy to rooted device:"
echo "  hdc file send ${BUILD_DIR}/hm_portal /data/local/tmp/hm_portal"
echo "  hdc shell \"chmod +x /data/local/tmp/hm_portal && param set persist.ace.testmode.enabled 1\""
echo "  hdc shell \"nohup /data/local/tmp/hm_portal --port 8015 >/data/local/tmp/hm_portal.log 2>&1 &\""
echo "  hdc fport tcp:8015 tcp:8015"
