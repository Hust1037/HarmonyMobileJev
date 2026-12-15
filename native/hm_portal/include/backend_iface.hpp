#pragma once

#include "portal_types.hpp"

#include <string>
#include <vector>

namespace hm_portal {

class IPortalBackend {
public:
    virtual ~IPortalBackend() = default;

    virtual HealthInfo health() = 0;
    virtual bool capture_state(int max_elements, PortalState& out, std::string& err) = 0;
    virtual bool list_apps(bool refresh, std::vector<AppEntry>& out, std::string& err) = 0;
    virtual bool execute_action(const JsonValue& req, JsonValue& resp, std::string& err) = 0;
    virtual bool capture_screenshot(std::vector<uint8_t>& out_png, std::string& err) = 0;
};

}  // namespace hm_portal
