#pragma once

#include "mini_json.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace hm_portal {

struct Bounds {
    int left = 0;
    int top = 0;
    int right = 0;
    int bottom = 0;

    int width() const { return right > left ? right - left : 0; }
    int height() const { return bottom > top ? bottom - top : 0; }
    int64_t area() const { return static_cast<int64_t>(width()) * static_cast<int64_t>(height()); }
    int center_x() const { return (left + right) / 2; }
    int center_y() const { return (top + bottom) / 2; }
};

struct WindowInfo {
    std::string id;
    std::string bundle;
    std::string kind = "app";  // app | ime | permission | overlay
    Bounds bounds;
};

struct PrunedElement {
    std::string type = "Unknown";
    std::string text;
    std::string desc;
    std::string id;
    Bounds bounds;
    bool clickable = false;
    bool editable = false;
    bool scrollable = false;
    bool checked = false;
    bool selected = false;
    bool enabled = true;
    std::string bundle;
    std::string window_id;
};

struct PortalState {
    std::string fg_bundle;
    std::string fg_ability;
    int screen_width = 1260;
    int screen_height = 2844;
    bool ime_visible = false;
    bool overlay_visible = false;
    bool visual_blind_spot = false;
    std::vector<std::string> visual_reasons;
    int raw_nodes = 0;
    std::vector<WindowInfo> windows;
    std::vector<PrunedElement> elements;
    double capture_ms = 0.0;
    double prune_ms = 0.0;

    JsonValue to_json() const {
        JsonObject root;
        root["portal"] = JsonValue(true);
        root["fg_bundle"] = JsonValue(fg_bundle);
        root["fg_ability"] = JsonValue(fg_ability);
        JsonArray scr_arr;
        scr_arr.emplace_back(screen_width);
        scr_arr.emplace_back(screen_height);
        root["screen"] = JsonValue(std::move(scr_arr));
        root["ime_visible"] = JsonValue(ime_visible);
        root["overlay_visible"] = JsonValue(overlay_visible);
        root["visual_blind_spot"] = JsonValue(visual_blind_spot);
        JsonArray vr;
        for (const auto& r : visual_reasons) vr.emplace_back(r);
        root["visual_reasons"] = JsonValue(std::move(vr));
        root["raw_nodes"] = JsonValue(raw_nodes);
        root["capture_ms"] = JsonValue(capture_ms);
        root["prune_ms"] = JsonValue(prune_ms);

        JsonArray win_arr;
        for (const auto& w : windows) {
            JsonObject wo;
            wo["id"] = JsonValue(w.id);
            wo["bundle"] = JsonValue(w.bundle);
            wo["kind"] = JsonValue(w.kind);
            JsonArray b;
            b.emplace_back(w.bounds.left);
            b.emplace_back(w.bounds.top);
            b.emplace_back(w.bounds.right);
            b.emplace_back(w.bounds.bottom);
            wo["bounds"] = JsonValue(std::move(b));
            win_arr.emplace_back(std::move(wo));
        }
        root["windows"] = JsonValue(std::move(win_arr));

        JsonArray el_arr;
        el_arr.reserve(elements.size());
        for (const auto& el : elements) {
            JsonObject eo;
            eo["type"] = JsonValue(el.type);
            eo["text"] = JsonValue(el.text);
            eo["desc"] = JsonValue(el.desc);
            eo["id"] = JsonValue(el.id);
            JsonArray b;
            b.emplace_back(el.bounds.left);
            b.emplace_back(el.bounds.top);
            b.emplace_back(el.bounds.right);
            b.emplace_back(el.bounds.bottom);
            eo["bounds"] = JsonValue(std::move(b));
            eo["clickable"] = JsonValue(el.clickable);
            eo["editable"] = JsonValue(el.editable);
            eo["scrollable"] = JsonValue(el.scrollable);
            eo["checked"] = JsonValue(el.checked);
            eo["selected"] = JsonValue(el.selected);
            eo["enabled"] = JsonValue(el.enabled);
            eo["bundle"] = JsonValue(el.bundle);
            eo["window_id"] = JsonValue(el.window_id);
            el_arr.emplace_back(std::move(eo));
        }
        root["elements"] = JsonValue(std::move(el_arr));
        return JsonValue(std::move(root));
    }
};

struct AppEntry {
    std::string bundle;
    std::string label;
    std::string main_ability;
};

struct HealthInfo {
    bool ok = true;
    std::string backend = "uitest_loopback";
    std::string arch = "aarch64";
    int api_version = 0;
    bool testmode_enabled = false;
    bool uitest_connected = false;
    int screen_width = 0;
    int screen_height = 0;
};

}  // namespace hm_portal
