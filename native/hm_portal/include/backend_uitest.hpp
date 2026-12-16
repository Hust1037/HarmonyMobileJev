#pragma once

#include "backend_iface.hpp"
#include "bundle_catalog.hpp"

#include <mutex>
#include <string>

namespace hm_portal {

class UitestLoopbackBackend final : public IPortalBackend {
public:
    explicit UitestLoopbackBackend(
        int uitest_port = 8012,
        std::string layout_tmp_path = "/data/local/tmp/hm_portal_layout.json",
        std::string shot_tmp_path = "/data/local/tmp/hm_portal_shot.png"
    );
    ~UitestLoopbackBackend() override;

    HealthInfo health() override;
    bool capture_state(int max_elements, PortalState& out, std::string& err) override;
    bool list_apps(bool refresh, std::vector<AppEntry>& out, std::string& err) override;
    bool execute_action(const JsonValue& req, JsonValue& resp, std::string& err) override;
    bool capture_screenshot(std::vector<uint8_t>& out_png, std::string& err) override;

    static bool run_local_shell(const std::string& cmd, std::string& out);
    static std::string shell_quote(const std::string& arg);
    static bool extract_rpc_frame(std::string& rx_buf, std::string& frame_out, bool& fatal_err);

private:
    int uitest_port_;
    std::string layout_tmp_path_;
    std::string shot_tmp_path_;
    BundleCatalog catalog_;
    int rpc_sock_ = -1;
    std::string rx_buf_;
    std::string driver_ref_ = "Driver#0";
    std::string capture_api_;  // "dumpLayout" or "captureLayout" if supported
    bool capture_supported_ = true;
    bool driver_dump_supported_ = true;
    bool prefer_driver_dump_ = false;
    uint64_t req_seq_ = 0;
    std::mutex mu_;

    bool ensure_rpc_connected(std::string& err);
    void close_rpc();
    bool call_hypium_rpc(
        const std::string& method,
        const JsonValue& params,
        JsonValue& result_out,
        std::string& err
    );
    bool ensure_driver_ref(std::string& err);
    bool call_driver_api(const std::string& api, const JsonArray& args, JsonValue& result_out, std::string& err);
    bool try_socket_layout(JsonValue& layout_out);
    bool dump_layout_file(JsonValue& layout_out, std::string& err);
};

}  // namespace hm_portal
