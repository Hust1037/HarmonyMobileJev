#pragma once

#include "backend_iface.hpp"

namespace hm_portal {

// Tier-2 optional backend compiled with -DHM_PORTAL_ENABLE_SYSTEM_SA=ON inside an
// OpenHarmony system source / InnerAPI build environment.
// Replaces local uitest tree dump with direct AccessibilitySystemAbilityClient::GetWindows()
// + GetRootByWindow() memory traversal for ~30-80ms observation latency.
class SystemSaBackend final : public IPortalBackend {
public:
    SystemSaBackend() = default;
    ~SystemSaBackend() override = default;

    HealthInfo health() override;
    bool capture_state(int max_elements, PortalState& out, std::string& err) override;
    bool list_apps(bool refresh, std::vector<AppEntry>& out, std::string& err) override;
    bool execute_action(const JsonValue& req, JsonValue& resp, std::string& err) override;
    bool capture_screenshot(std::vector<uint8_t>& out_png, std::string& err) override;
};

}  // namespace hm_portal
