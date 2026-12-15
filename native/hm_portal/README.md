# hm_portal (HarmonyOS 6.0 / OpenHarmony aarch64 Native Portal Daemon)

Zero-dependency C++17 daemon running on a rooted `aarch64` HarmonyOS/OpenHarmony device (`127.0.0.1:8015`), eliminating host `hdc shell` subprocess overhead and USB `file recv` latency.

## Architecture

- `UitestLoopbackBackend` (default, compiles with public DevEco NDK): connects over loopback (`127.0.0.1:8012`) to `uitest` Hypium RPC with balanced-JSON framing, prunes multi-window ArkUI trees on-device into <6KB JSON, resolves foreground app (`aa dump -l`), and caches `{bundleName, chineseLabel, mainAbility}` (`bm dump`).
- `SystemSaBackend` (optional `-DHM_PORTAL_ENABLE_SYSTEM_SA=ON`): pluggable Tier-2 slot for direct `AccessibilitySystemAbilityClient::GetWindows()` + `GetRootByWindow()` memory traversal inside OpenHarmony system builds.
- `HttpPortalServer`: Keep-Alive HTTP/1.1 routes (`/health`, `/apps`, `/state`, `/action`, `/screenshot`).

## Build on Company PC (DevEco Studio NDK)

```bash
cd native/hm_portal
OHOS_NDK_HOME=/path/to/openharmony/native ./build_ohos.sh
```

Or deploy & run via `hmjev` CLI:

```bash
hdc file send build-ohos-arm64/hm_portal /data/local/tmp/hm_portal
hdc shell "chmod +x /data/local/tmp/hm_portal && param set persist.ace.testmode.enabled 1"
hmjev run "打开盒马搜索牛奶" --driver portal
```

## Host C++ Smoke Tests

```bash
cmake -S native/hm_portal -B native/hm_portal/build-host
cmake --build native/hm_portal/build-host
ctest --test-dir native/hm_portal/build-host --output-on-failure
```
