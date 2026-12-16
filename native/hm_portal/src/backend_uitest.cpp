#include "backend_uitest.hpp"
#include "tree_pruner.hpp"

#include <arpa/inet.h>
#include <chrono>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sstream>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

namespace hm_portal {

UitestLoopbackBackend::UitestLoopbackBackend(
    int uitest_port,
    std::string layout_tmp_path,
    std::string shot_tmp_path
)
    : uitest_port_(uitest_port),
      layout_tmp_path_(std::move(layout_tmp_path)),
      shot_tmp_path_(std::move(shot_tmp_path)) {}

UitestLoopbackBackend::~UitestLoopbackBackend() {
    close_rpc();
}

std::string UitestLoopbackBackend::shell_quote(const std::string& arg) {
    std::string out = "'";
    for (char c : arg) {
        if (c == '\'') {
            out += "'\\''";
        } else {
            out.push_back(c);
        }
    }
    out.push_back('\'');
    return out;
}

bool UitestLoopbackBackend::run_local_shell(const std::string& cmd, std::string& out) {
    out.clear();
    FILE* fp = ::popen(cmd.c_str(), "r");
    if (!fp) return false;
    char buf[4096];
    while (size_t n = std::fread(buf, 1, sizeof(buf), fp)) {
        out.append(buf, n);
    }
    int rc = ::pclose(fp);
    return rc == 0;
}

void UitestLoopbackBackend::close_rpc() {
    if (rpc_sock_ >= 0) {
        ::close(rpc_sock_);
        rpc_sock_ = -1;
    }
    rx_buf_.clear();
}

bool UitestLoopbackBackend::ensure_rpc_connected(std::string& err) {
    if (rpc_sock_ >= 0) return true;

    auto connect_once = [&]() -> int {
        int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) return -1;
        int flag = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &flag, sizeof(flag));
        struct timeval tv;
        tv.tv_sec = 5;
        tv.tv_usec = 0;
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(uitest_port_));
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            ::close(fd);
            return -1;
        }
        return fd;
    };

    rpc_sock_ = connect_once();
    if (rpc_sock_ < 0) {
        // Attempt to start `uitest start-daemon singleness` automatically on Root/OpenHarmony
        std::string dummy;
        run_local_shell("param set persist.ace.testmode.enabled 1 >/dev/null 2>&1 || true", dummy);
        run_local_shell("uitest start-daemon singleness >/dev/null 2>&1 &", dummy);
        ::usleep(450000);
        rpc_sock_ = connect_once();
    }
    if (rpc_sock_ < 0) {
        err = "Failed to connect to local uitest RPC port " + std::to_string(uitest_port_);
        return false;
    }
    return true;
}

bool UitestLoopbackBackend::extract_rpc_frame(
    std::string& rx_buf,
    std::string& frame_out,
    bool& fatal_err
) {
    fatal_err = false;
    frame_out.clear();
    if (rx_buf.empty()) return false;

    size_t first_non_ws = 0;
    while (first_non_ws < rx_buf.size() &&
           std::isspace(static_cast<unsigned char>(rx_buf[first_non_ws]))) {
        ++first_non_ws;
    }

    // Standard `uitest start-daemon singleness` framing: newline-delimited or balanced JSON object
    if (first_non_ws < rx_buf.size() && rx_buf[first_non_ws] == '{') {
        size_t nl = rx_buf.find('\n', first_non_ws);
        if (nl != std::string::npos) {
            frame_out = rx_buf.substr(first_non_ws, nl - first_non_ws);
            rx_buf.erase(0, nl + 1);
            return true;
        }
        size_t json_len = JsonParser::find_complete_prefix_length(rx_buf, first_non_ws);
        if (json_len > first_non_ws) {
            frame_out = rx_buf.substr(first_non_ws, json_len - first_non_ws);
            rx_buf.erase(0, json_len);
            return true;
        }
        return false;
    }

    // Fallback: Hypium binary framing (32B header + 4B big-endian payload length + JSON + 28B tail)
    if (first_non_ws == 0) {
        if (rx_buf.size() < 36) return false;
        uint32_t payload_len =
            (static_cast<uint32_t>(static_cast<unsigned char>(rx_buf[32])) << 24) |
            (static_cast<uint32_t>(static_cast<unsigned char>(rx_buf[33])) << 16) |
            (static_cast<uint32_t>(static_cast<unsigned char>(rx_buf[34])) << 8) |
            static_cast<uint32_t>(static_cast<unsigned char>(rx_buf[35]));
        if (payload_len == 0 || payload_len > 16U * 1024U * 1024U) {
            fatal_err = true;
            return false;
        }
        size_t total_len = 36ULL + static_cast<size_t>(payload_len) + 28ULL;
        if (rx_buf.size() < total_len) return false;
        frame_out = rx_buf.substr(36, payload_len);
        rx_buf.erase(0, total_len);
        return true;
    }

    return false;
}

bool UitestLoopbackBackend::call_hypium_rpc(
    const std::string& method,
    const JsonValue& params,
    JsonValue& result_out,
    std::string& err
) {
    for (int pass = 0; pass < 2; ++pass) {
        if (!ensure_rpc_connected(err)) return false;

        JsonObject req;
        req["module"] = JsonValue("com.ohos.devicetest.hypiumApiHelper");
        req["method"] = JsonValue(method);
        req["params"] = params;
        req["request_id"] = JsonValue("hm_portal_" + std::to_string(++req_seq_));

        std::string wire = JsonValue(std::move(req)).dump();
        wire.push_back('\n');

        size_t sent = 0;
        bool send_ok = true;
        while (sent < wire.size()) {
            ssize_t n = ::send(rpc_sock_, wire.data() + sent, wire.size() - sent, 0);
            if (n <= 0) {
                send_ok = false;
                break;
            }
            sent += static_cast<size_t>(n);
        }
        if (!send_ok) {
            close_rpc();
            if (pass == 0) continue;
            err = "RPC send failed";
            return false;
        }

        // Framed read: newline / balanced JSON, or 32B+4B+JSON+28B binary hypium framing
        std::string frame;
        bool frame_fatal = false;
        while (true) {
            if (extract_rpc_frame(rx_buf_, frame, frame_fatal)) {
                break;
            }
            if (frame_fatal) {
                close_rpc();
                if (pass == 0) {
                    frame.clear();
                    break;
                }
                err = "Invalid binary RPC frame header";
                return false;
            }
            char tmp[65536];
            ssize_t n = ::recv(rpc_sock_, tmp, sizeof(tmp), 0);
            if (n <= 0) {
                close_rpc();
                if (pass == 0) {
                    frame.clear();
                    break;
                }
                err = "RPC recv timeout or closed";
                return false;
            }
            rx_buf_.append(tmp, static_cast<size_t>(n));
        }

        if (frame.empty()) {
            if (pass == 0) continue;
            err = "Empty RPC response";
            return false;
        }

        JsonValue parsed;
        std::string perr;
        if (!JsonParser::try_parse(frame, parsed, &perr)) {
            close_rpc();
            if (pass == 0) continue;
            err = "Malformed RPC JSON: " + perr;
            return false;
        }

        if (const JsonValue* exc = parsed.get("exception")) {
            if (!exc->is_null()) {
                err = "Hypium RPC exception: " + exc->dump();
                return false;
            }
        }
        if (const JsonValue* res = parsed.get("result")) {
            result_out = *res;
        } else {
            result_out = JsonValue(nullptr);
        }
        return true;
    }
    return false;
}

bool UitestLoopbackBackend::ensure_driver_ref(std::string& err) {
    if (!driver_ref_.empty()) return true;
    JsonObject params;
    params["api"] = JsonValue("Driver.create");
    params["args"] = JsonValue(JsonArray{});
    params["message_type"] = JsonValue("hypium");
    JsonValue res;
    if (!call_hypium_rpc("callHypiumApi", JsonValue(std::move(params)), res, err)) {
        return false;
    }
    std::string ref = res.as_string();
    driver_ref_ = !ref.empty() ? ref : "Driver#0";
    return true;
}

bool UitestLoopbackBackend::call_driver_api(
    const std::string& api,
    const JsonArray& args,
    JsonValue& result_out,
    std::string& err
) {
    if (!ensure_driver_ref(err)) return false;
    JsonObject params;
    params["api"] = JsonValue(api);
    params["this"] = JsonValue(driver_ref_);
    params["args"] = JsonValue(args);
    params["message_type"] = JsonValue("hypium");
    return call_hypium_rpc("callHypiumApi", JsonValue(std::move(params)), result_out, err);
}

bool UitestLoopbackBackend::try_socket_layout(JsonValue& layout_out) {
    auto parse_layout_result = [&](const JsonValue& res) -> bool {
        if (res.is_string()) {
            JsonValue parsed;
            if (JsonParser::try_parse(res.as_string(), parsed) && parsed.is_object()) {
                layout_out = std::move(parsed);
                return true;
            }
        } else if (res.is_object()) {
            layout_out = res;
            return true;
        }
        return false;
    };

    auto try_driver_dump = [&]() -> bool {
        if (!driver_dump_supported_) return false;
        JsonValue res;
        std::string err;
        if (call_driver_api("Driver.dumpLayout", JsonArray{}, res, err) && parse_layout_result(res)) {
            prefer_driver_dump_ = true;
            return true;
        }
        std::string low = err;
        for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (low.find("not support") != std::string::npos ||
            low.find("illegal") != std::string::npos ||
            low.find("undefined") != std::string::npos ||
            low.find("exception") != std::string::npos) {
            driver_dump_supported_ = false;
        }
        return false;
    };

    if (prefer_driver_dump_ && try_driver_dump()) {
        return true;
    }

    if (capture_supported_) {
        std::vector<std::string> apis;
        if (!capture_api_.empty()) {
            apis.push_back(capture_api_);
        } else {
            apis = {"dumpLayout", "captureLayout"};
        }
        bool saw_unsupported = false;
        for (const auto& api : apis) {
            JsonObject params;
            params["api"] = JsonValue(api);
            JsonValue res;
            std::string err;
            if (call_hypium_rpc("Captures", JsonValue(std::move(params)), res, err) && parse_layout_result(res)) {
                capture_api_ = api;
                return true;
            }
            std::string low = err;
            for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (low.find("illegal capture api") == std::string::npos && low.find("not support") == std::string::npos) {
                saw_unsupported = false;
                break;
            }
            saw_unsupported = true;
        }
        if (capture_api_.empty() && saw_unsupported) {
            capture_supported_ = false;
        }
    }

    // Inline Driver.dumpLayout fallback (avoids writing/reading disk JSON via `uitest dumpLayout -p`)
    return try_driver_dump();
}

bool UitestLoopbackBackend::dump_layout_file(JsonValue& layout_out, std::string& err) {
    std::string cmd = "rm -f " + shell_quote(layout_tmp_path_) + " && uitest dumpLayout -p " + shell_quote(layout_tmp_path_);
    std::string out;
    run_local_shell(cmd, out);

    std::ifstream ifs(layout_tmp_path_);
    if (!ifs.is_open()) {
        err = "Failed to read dumped layout file: " + layout_tmp_path_ + " (" + out + ")";
        return false;
    }
    std::stringstream ss;
    ss << ifs.rdbuf();
    std::string perr;
    if (!JsonParser::try_parse(ss.str(), layout_out, &perr) || !layout_out.is_object()) {
        err = "Invalid dumpLayout JSON: " + perr;
        return false;
    }
    return true;
}

HealthInfo UitestLoopbackBackend::health() {
    std::lock_guard<std::mutex> lock(mu_);
    HealthInfo info;
    info.backend = "uitest_loopback";
#if defined(__aarch64__)
    info.arch = "aarch64";
#elif defined(__x86_64__)
    info.arch = "x86_64";
#else
    info.arch = "unknown";
#endif
    std::string out;
    if (run_local_shell("param get const.ohos.apiversion", out) && !out.empty()) {
        info.api_version = std::atoi(out.c_str());
    }
    if (run_local_shell("param get persist.ace.testmode.enabled", out)) {
        info.testmode_enabled = (out.find('1') != std::string::npos);
    }
    std::string err;
    info.uitest_connected = ensure_rpc_connected(err);
    if (info.uitest_connected) {
        JsonValue res;
        if (call_driver_api("Driver.getDisplaySize", JsonArray{}, res, err) && res.is_object()) {
            info.screen_width = static_cast<int>(res.get_int("x", 0));
            info.screen_height = static_cast<int>(res.get_int("y", 0));
        }
    }
    info.ok = info.uitest_connected;
    return info;
}

bool UitestLoopbackBackend::capture_state(int max_elements, PortalState& out, std::string& err) {
    std::lock_guard<std::mutex> lock(mu_);
    auto t0 = std::chrono::steady_clock::now();

    std::string aa_out;
    run_local_shell("aa dump -l", aa_out);
    std::string fg_bundle;
    std::string fg_ability;
    parse_foreground_from_aa_dump(aa_out, fg_bundle, fg_ability);

    JsonValue raw_layout;
    if (!try_socket_layout(raw_layout)) {
        if (!dump_layout_file(raw_layout, err)) {
            return false;
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    out = prune_arkui_tree(raw_layout, fg_bundle, fg_ability, max_elements);
    out.capture_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
}

bool UitestLoopbackBackend::list_apps(bool refresh, std::vector<AppEntry>& out, std::string& err) {
    std::lock_guard<std::mutex> lock(mu_);
    out = catalog_.get_apps(refresh, [](const std::string& cmd, std::string& sout) {
        return UitestLoopbackBackend::run_local_shell(cmd, sout);
    });
    if (out.empty()) {
        err = "No installed apps returned by bm dump";
        return false;
    }
    return true;
}

bool UitestLoopbackBackend::execute_action(const JsonValue& req, JsonValue& resp, std::string& err) {
    std::lock_guard<std::mutex> lock(mu_);
    auto t0 = std::chrono::steady_clock::now();
    std::string op = req.get_string("op");
    JsonValue rpc_res;
    bool ok = false;

    if (op == "tap") {
        JsonArray args;
        args.emplace_back(req.get_int("x"));
        args.emplace_back(req.get_int("y"));
        ok = call_driver_api("Driver.click", args, rpc_res, err);
    } else if (op == "long_press") {
        JsonArray args;
        args.emplace_back(req.get_int("x"));
        args.emplace_back(req.get_int("y"));
        ok = call_driver_api("Driver.longClick", args, rpc_res, err);
    } else if (op == "swipe") {
        JsonArray args;
        args.emplace_back(req.get_int("x1"));
        args.emplace_back(req.get_int("y1"));
        args.emplace_back(req.get_int("x2"));
        args.emplace_back(req.get_int("y2"));
        args.emplace_back(req.get_int("speed", 1200));
        ok = call_driver_api("Driver.swipe", args, rpc_res, err);
    } else if (op == "back") {
        ok = call_driver_api("Driver.pressBack", JsonArray{}, rpc_res, err);
        if (!ok) {
            std::string sout;
            ok = run_local_shell("uitest uiInput keyEvent 2", sout);
        }
    } else if (op == "home") {
        ok = call_driver_api("Driver.pressHome", JsonArray{}, rpc_res, err);
        if (!ok) {
            std::string sout;
            ok = run_local_shell("uitest uiInput keyEvent 1", sout);
        }
    } else if (op == "press_enter") {
        JsonArray args;
        args.emplace_back(static_cast<int64_t>(2054));
        ok = call_driver_api("Driver.triggerKey", args, rpc_res, err);
        if (!ok) {
            std::string sout;
            ok = run_local_shell("uitest uiInput keyEvent 2054", sout);
        }
    } else if (op == "input_text") {
        int64_t x = req.get_int("x");
        int64_t y = req.get_int("y");
        std::string text = req.get_string("text");
        bool clear = req.get_bool("clear", false);
        bool submit = req.get_bool("submit", false);

        JsonArray tap_args;
        tap_args.emplace_back(x);
        tap_args.emplace_back(y);
        ok = call_driver_api("Driver.click", tap_args, rpc_res, err);
        if (ok && clear) {
            std::string sout;
            run_local_shell("uitest uiInput keyEvent 2072 2017 && uitest uiInput keyEvent 2055", sout);
        }
        if (ok) {
            JsonArray in_args;
            JsonObject pt;
            pt["x"] = JsonValue(x);
            pt["y"] = JsonValue(y);
            in_args.emplace_back(std::move(pt));
            in_args.emplace_back(text);
            ok = call_driver_api("Driver.inputText", in_args, rpc_res, err);
            if (!ok) {
                std::string sout;
                ok = run_local_shell("uitest uiInput inputText " + std::to_string(x) + " " + std::to_string(y) + " " + shell_quote(text), sout);
            }
        }
        if (ok && submit) {
            std::string sout;
            run_local_shell("uitest uiInput keyEvent 2054", sout);
        }
    } else if (op == "launch_app") {
        std::string bundle = req.get_string("bundle");
        std::string ability = req.get_string("ability", "EntryAbility");
        if (bundle.empty()) {
            err = "launch_app requires non-empty bundle";
            return false;
        }
        std::string sout;
        std::string cmd = "aa start -a " + shell_quote(ability) + " -b " + shell_quote(bundle);
        ok = run_local_shell(cmd, sout);
        if (!ok && ability == "EntryAbility") {
            std::string meta;
            if (run_local_shell("bm dump -n " + shell_quote(bundle), meta)) {
                std::string dummy_lbl, resolved_ab;
                BundleCatalog::parse_bm_dump_meta(meta, dummy_lbl, resolved_ab);
                if (!resolved_ab.empty() && resolved_ab != ability) {
                    ok = run_local_shell("aa start -a " + shell_quote(resolved_ab) + " -b " + shell_quote(bundle), sout);
                }
            }
            if (!ok) {
                ok = run_local_shell("aa start -a MainAbility -b " + shell_quote(bundle), sout);
            }
        }
        if (!ok) err = "aa start failed: " + sout;
    } else if (op == "force_stop") {
        std::string bundle = req.get_string("bundle");
        if (bundle.empty()) {
            err = "force_stop requires non-empty bundle";
            return false;
        }
        std::string sout;
        ok = run_local_shell("aa force-stop " + shell_quote(bundle), sout);
        if (!ok) err = "aa force-stop failed: " + sout;
    } else {
        err = "Unsupported action op: " + op;
        return false;
    }

    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    JsonObject ro;
    ro["ok"] = JsonValue(ok);
    ro["op"] = JsonValue(op);
    ro["latency_ms"] = JsonValue(ms);
    resp = JsonValue(std::move(ro));
    return ok;
}

bool UitestLoopbackBackend::capture_screenshot(std::vector<uint8_t>& out_png, std::string& err) {
    std::lock_guard<std::mutex> lock(mu_);
    out_png.clear();
    std::string sout;
    std::string cmd = "rm -f " + shell_quote(shot_tmp_path_) + " && uitest screenCap -p " + shell_quote(shot_tmp_path_);
    run_local_shell(cmd, sout);

    std::ifstream ifs(shot_tmp_path_, std::ios::binary);
    if (!ifs.is_open()) {
        err = "Failed to capture screenshot: " + sout;
        return false;
    }
    ifs.seekg(0, std::ios::end);
    std::streamsize sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    if (sz <= 0) {
        err = "Empty screenshot file";
        return false;
    }
    out_png.resize(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(out_png.data()), sz)) {
        err = "Failed reading screenshot bytes";
        out_png.clear();
        return false;
    }
    return true;
}

}  // namespace hm_portal
