#include "backend_system_sa.hpp"

namespace hm_portal {

HealthInfo SystemSaBackend::health() {
    HealthInfo info;
    info.backend = "system_sa";
#ifdef HM_PORTAL_ENABLE_SYSTEM_SA
    info.ok = true;
#else
    info.ok = false;
#endif
    return info;
}

bool SystemSaBackend::capture_state(int /*max_elements*/, PortalState& /*out*/, std::string& err) {
#ifdef HM_PORTAL_ENABLE_SYSTEM_SA
    // Wire AccessibilitySystemAbilityClient::GetInstance()->GetWindows() + GetRootByWindow()
    // into PortalState here when building against OpenHarmony system InnerAPI headers.
    err = "SystemSaBackend hook pending InnerAPI binding";
    return false;
#else
    err = "SystemSaBackend disabled; recompile with -DHM_PORTAL_ENABLE_SYSTEM_SA=ON in OpenHarmony system tree";
    return false;
#endif
}

bool SystemSaBackend::list_apps(bool /*refresh*/, std::vector<AppEntry>& /*out*/, std::string& err) {
    err = "SystemSaBackend disabled; use uitest_loopback backend";
    return false;
}

bool SystemSaBackend::execute_action(const JsonValue& /*req*/, JsonValue& /*resp*/, std::string& err) {
    err = "SystemSaBackend disabled; use uitest_loopback backend";
    return false;
}

bool SystemSaBackend::capture_screenshot(std::vector<uint8_t>& /*out_png*/, std::string& err) {
    err = "SystemSaBackend disabled; use uitest_loopback backend";
    return false;
}

}  // namespace hm_portal
