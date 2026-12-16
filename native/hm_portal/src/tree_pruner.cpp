#include "tree_pruner.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <map>
#include <set>
#include <sstream>
#include <unordered_set>

namespace hm_portal {
namespace {

std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

std::string trim(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

bool is_ime_bundle(const std::string& b) {
    std::string low = to_lower_ascii(b);
    return low.find("inputmethod") != std::string::npos ||
           low.find("keyboard") != std::string::npos ||
           low.find(".ime") != std::string::npos;
}

bool is_auxiliary_fg_bundle(const std::string& b) {
    return b == "com.huawei.shell_assistant" ||
           b == "com.ohos.systemui" ||
           b == "com.ohos.sceneboard" ||
           b == "com.ohos.launcher" ||
           b == "com.huawei.hmos.launcher" ||
           is_ime_bundle(b);
}

bool is_noise_text(const std::string& t) {
    std::string low = to_lower_ascii(trim(t));
    if (low.empty()) return true;
    static const std::unordered_set<std::string> kNoise = {
        "placeholder", "divider", "space", "spacer", "line", "dot", "badge", "blank", "empty", "bg", "mask"
    };
    if (kNoise.count(low)) return true;
    return low.find(".webp") != std::string::npos ||
           low.find(".png") != std::string::npos ||
           low.find(".jpg") != std::string::npos ||
           low.find(".jpeg") != std::string::npos ||
           low.find(".gif") != std::string::npos ||
           low.find(".svg") != std::string::npos;
}

bool is_system_overlay_type(const std::string& t) {
    return t == "LiveMetaBallBaseVm" || t == "CapsuleView";
}

bool is_editable_type(const std::string& t) {
    return t == "TextInput" || t == "TextArea" || t == "Search" || t == "SearchField" || t == "RichEditor";
}

bool is_clickable_hint_type(const std::string& t) {
    return t == "Button" || t == "Toggle" || t == "Switch" || t == "Checkbox" || t == "Radio" || t == "MenuItem";
}

bool is_layout_container_type(const std::string& t) {
    return t == "Column" || t == "Row" || t == "Flex" || t == "Stack" || t == "RelativeContainer" ||
           t == "Grid" || t == "GridCol" || t == "GridRow" || t == "List" || t == "Scroll" ||
           t == "Swiper" || t == "Refresh" || t == "WaterFlow" || t == "RootNode" || t == "root";
}

bool is_visual_fallback_type(const std::string& t) {
    return t == "XComponent" || t == "Web" || t == "WebView" || t == "Canvas";
}

void infer_screen_size(const JsonValue& tree, int& w, int& h) {
    w = 1260;
    h = 2844;
    const JsonValue* attrs = tree.get("attributes");
    if (attrs) {
        Bounds rb;
        if (parse_harmony_bounds(attrs->get_string("bounds"), rb) && rb.width() >= 200 && rb.height() >= 200) {
            w = rb.right;
            h = rb.bottom;
            return;
        }
    }
    const JsonArray* children = tree.get("children") ? tree.get("children")->as_array() : nullptr;
    if (children) {
        for (const auto& ch : *children) {
            const JsonValue* cattrs = ch.get("attributes");
            Bounds cb;
            if (cattrs && parse_harmony_bounds(cattrs->get_string("bounds"), cb) && cb.width() >= 200 && cb.height() >= 200) {
                w = cb.right;
                h = cb.bottom;
                return;
            }
        }
    }
}

void collect_descendant_text(const JsonValue& node, std::vector<std::string>& out, size_t limit = 12) {
    if (out.size() >= limit || !node.is_object()) return;
    const JsonValue* attrs = node.get("attributes");
    if (attrs) {
        if (!attrs->get_bool("visible", true)) return;
        std::string txt = trim(attrs->get_string("text"));
        if (txt.empty()) txt = trim(attrs->get_string("description"));
        if (!txt.empty() && !is_noise_text(txt)) {
            if (std::find(out.begin(), out.end(), txt) == out.end()) {
                out.push_back(txt);
            }
        }
    }
    const JsonArray* children = node.get("children") ? node.get("children")->as_array() : nullptr;
    if (!children) return;
    for (const auto& ch : *children) {
        collect_descendant_text(ch, out, limit);
        if (out.size() >= limit) break;
    }
}

int count_interactive_descendants(const JsonValue& node, int max_count = 2) {
    int hits = 0;
    const JsonArray* children = node.get("children") ? node.get("children")->as_array() : nullptr;
    if (!children) return 0;
    for (const auto& ch : *children) {
        if (!ch.is_object()) continue;
        const JsonValue* attrs = ch.get("attributes");
        if (!attrs || !attrs->get_bool("visible", true)) continue;
        std::string nt = attrs->get_string("type");
        bool en = attrs->get_bool("enabled", true);
        bool cl = attrs->get_bool("clickable", false) || attrs->get_bool("longClickable", false);
        bool ed = attrs->get_bool("editable", false) || is_editable_type(nt);
        if (en && (cl || ed)) {
            ++hits;
            if (hits >= max_count) return hits;
        }
        hits += count_interactive_descendants(ch, max_count - hits);
        if (hits >= max_count) return hits;
    }
    return hits;
}

bool contains_ci(const std::string& haystack, const char* needle) {
    return to_lower_ascii(haystack).find(needle) != std::string::npos;
}

bool is_modal_container_type(const std::string& t) {
    if (t == "MenuItem") return false;
    return contains_ci(t, "dialog") || contains_ci(t, "popup") ||
           contains_ci(t, "modal") || contains_ci(t, "sheet") ||
           contains_ci(t, "alert") || t == "Menu";
}

double max_visible_child_area_ratio(const JsonValue& node, const Bounds& parent_b) {
    int64_t p_area = parent_b.area();
    if (p_area <= 0) return 0.0;
    const JsonArray* children = node.get("children") ? node.get("children")->as_array() : nullptr;
    if (!children || children->empty()) return 0.0;
    int64_t max_ch = 0;
    for (const auto& ch : *children) {
        if (!ch.is_object()) continue;
        const JsonValue* cattrs = ch.get("attributes");
        if (!cattrs || !cattrs->get_bool("visible", true)) continue;
        Bounds cb;
        int x1 = 0, y1 = 0, x2 = 0, y2 = 0;
        if (std::sscanf(cattrs->get_string("bounds").c_str(), " [ %d , %d ] [ %d , %d ] ", &x1, &y1, &x2, &y2) == 4) {
            cb = {x1, y1, x2, y2};
            if (cb.area() > max_ch) max_ch = cb.area();
        }
    }
    return static_cast<double>(max_ch) / static_cast<double>(p_area);
}

bool is_5pt_occluded_by(const Bounds& target, const Bounds& occ) {
    int w = target.width();
    int h = target.height();
    if (w <= 0 || h <= 0 || occ.width() <= 0 || occ.height() <= 0) return false;
    int dx = (w > 2) ? std::min(8, std::max(1, w / 8)) : 0;
    int dy = (h > 2) ? std::min(8, std::max(1, h / 8)) : 0;
    int cx = target.center_x();
    int cy = target.center_y();
    auto inside = [&](int px, int py) {
        return px >= occ.left && px <= occ.right && py >= occ.top && py <= occ.bottom;
    };
    bool center_hit = inside(cx, cy);
    int hits = center_hit ? 1 : 0;
    if (inside(target.left + dx, target.top + dy)) ++hits;
    if (inside(target.right - dx, target.top + dy)) ++hits;
    if (inside(target.left + dx, target.bottom - dy)) ++hits;
    if (inside(target.right - dx, target.bottom - dy)) ++hits;
    return hits == 5 || (center_hit && hits >= 3);
}

}  // namespace

bool parse_harmony_bounds(const std::string& raw, Bounds& out) {
    // Format: [x1,y1][x2,y2]
    int x1 = 0, y1 = 0, x2 = 0, y2 = 0;
    if (std::sscanf(raw.c_str(), " [ %d , %d ] [ %d , %d ] ", &x1, &y1, &x2, &y2) == 4) {
        out.left = x1;
        out.top = y1;
        out.right = x2;
        out.bottom = y2;
        return true;
    }
    return false;
}

void parse_foreground_from_aa_dump(
    const std::string& aa_out,
    std::string& out_bundle,
    std::string& out_ability
) {
    out_bundle.clear();
    out_ability.clear();
    struct Candidate {
        std::string bundle;
        std::string ability;
    };
    std::vector<Candidate> cands;
    std::istringstream iss(aa_out);
    std::string line;
    bool in_fg = false;
    std::string cur_bundle;
    std::string cur_ability;
    auto flush = [&]() {
        if (in_fg && !cur_bundle.empty()) {
            cands.push_back({cur_bundle, cur_ability});
        }
        in_fg = false;
        cur_bundle.clear();
        cur_ability.clear();
    };
    while (std::getline(iss, line)) {
        if (line.find("Mission ID #") != std::string::npos || line.find("AbilityRecord ID #") != std::string::npos) {
            flush();
        }
        if (contains_ci(line, "state #foreground")) {
            in_fg = true;
        }
        auto extract_bracket = [&](const char* key) -> std::string {
            std::string low = to_lower_ascii(line);
            size_t kp = low.find(key);
            if (kp == std::string::npos) return "";
            size_t lb = line.find('[', kp);
            size_t rb = (lb == std::string::npos) ? std::string::npos : line.find(']', lb + 1);
            if (lb != std::string::npos && rb != std::string::npos && rb > lb + 1) {
                return trim(line.substr(lb + 1, rb - lb - 1));
            }
            return "";
        };
        if (std::string b = extract_bracket("bundle name"); !b.empty()) cur_bundle = b;
        if (std::string a = extract_bracket("main name"); !a.empty()) cur_ability = a;
    }
    flush();

    for (const auto& c : cands) {
        if (!is_auxiliary_fg_bundle(c.bundle)) {
            out_bundle = c.bundle;
            out_ability = c.ability;
            return;
        }
    }
    if (!cands.empty()) {
        out_bundle = cands[0].bundle;
        out_ability = cands[0].ability;
    }
}

PortalState prune_arkui_tree(
    const JsonValue& layout_tree,
    const std::string& hint_fg_bundle,
    const std::string& hint_fg_ability,
    int max_elements
) {
    auto t0 = std::chrono::steady_clock::now();
    PortalState state;
    infer_screen_size(layout_tree, state.screen_width, state.screen_height);
    int64_t screen_area = std::max<int64_t>(1, static_cast<int64_t>(state.screen_width) * state.screen_height);

    struct WindowAgg {
        std::string id;
        std::string bundle;
        int node_count = 0;
        Bounds bounds{999999, 999999, -999999, -999999};
        bool has_ime = false;
        bool has_perm = false;
    };
    std::map<std::string, WindowAgg> win_map;
    std::map<std::string, int> bundle_counts;
    std::map<std::string, std::string> ability_by_bundle;
    std::string inferred_bundle;
    std::string inferred_ability;

    std::vector<PrunedElement> candidates;
    std::vector<std::pair<int, int>> cand_spans;  // parallel DFS [pre_seq, post_seq]
    std::map<std::string, size_t> seen_bounds;  // "l,t,r,b" -> idx in candidates
    struct OccBox {
        Bounds bounds;
        int pre_seq = 0;
        std::string window_id;
    };
    std::vector<OccBox> same_window_occs;
    int dfs_seq = 0;

    auto make_bkey = [](const Bounds& b) {
        return std::to_string(b.left) + "," + std::to_string(b.top) + "," +
               std::to_string(b.right) + "," + std::to_string(b.bottom);
    };

    auto walk = [&](auto& self, const JsonValue& node, bool inside_clickable_parent) -> void {
        if (!node.is_object()) return;
        int pre_seq = ++dfs_seq;
        state.raw_nodes += 1;
        const JsonValue* attrs = node.get("attributes");
        if (!attrs || !attrs->is_object()) {
            const JsonArray* children = node.get("children") ? node.get("children")->as_array() : nullptr;
            if (children) {
                for (const auto& ch : *children) self(self, ch, inside_clickable_parent);
            }
            return;
        }

        std::string node_type = attrs->get_string("type", "Unknown");
        std::string raw_bundle = trim(attrs->get_string("bundleName"));
        std::string raw_ability = trim(attrs->get_string("abilityName"));
        std::string wid = trim(attrs->get_string("hostWindowId"));

        if (!wid.empty()) {
            auto& wa = win_map[wid];
            wa.id = wid;
            wa.node_count += 1;
            if (wa.bundle.empty() && !raw_bundle.empty()) wa.bundle = raw_bundle;
            if (is_ime_bundle(raw_bundle)) wa.has_ime = true;
            if (contains_ci(raw_bundle, "permissionmanager") || contains_ci(raw_bundle, "shell_assistant")) {
                wa.has_perm = true;
            }
        }

        if (!attrs->get_bool("visible", true)) return;
        if (is_system_overlay_type(node_type)) return;

        if (!raw_bundle.empty() && raw_bundle != "com.ohos.systemui" &&
            raw_bundle != "com.huawei.shell_assistant" &&
            !contains_ci(raw_bundle, "permissionmanager") && !is_ime_bundle(raw_bundle)) {
            bundle_counts[raw_bundle] += 1;
            if (!raw_ability.empty() && !ability_by_bundle.count(raw_bundle)) {
                ability_by_bundle[raw_bundle] = raw_ability;
            }
            if (inferred_bundle.empty()) inferred_bundle = raw_bundle;
        }
        if (inferred_ability.empty() && !raw_ability.empty()) inferred_ability = raw_ability;

        Bounds b;
        bool has_bounds = parse_harmony_bounds(attrs->get_string("bounds"), b);
        if (has_bounds && !wid.empty()) {
            auto& wa = win_map[wid];
            wa.bounds.left = std::min(wa.bounds.left, b.left);
            wa.bounds.top = std::min(wa.bounds.top, b.top);
            wa.bounds.right = std::max(wa.bounds.right, b.right);
            wa.bounds.bottom = std::max(wa.bounds.bottom, b.bottom);
        }

        if (has_bounds && is_visual_fallback_type(node_type)) {
            double cov = static_cast<double>(b.area()) / static_cast<double>(screen_area);
            if (cov >= 0.25) {
                std::string reason = "Detected large " + node_type + " region (" + std::to_string(static_cast<int>(cov * 100)) + "% of screen)";
                if (std::find(state.visual_reasons.begin(), state.visual_reasons.end(), reason) == state.visual_reasons.end()) {
                    state.visual_reasons.push_back(reason);
                }
            }
        }

        if (has_bounds) {
            if (b.right <= 0 || b.bottom <= 0 || b.left >= state.screen_width || b.top >= state.screen_height) {
                return;
            }
        }

        bool clickable = attrs->get_bool("clickable", false);
        bool long_clickable = attrs->get_bool("longClickable", false);
        bool scrollable = attrs->get_bool("scrollable", false);
        bool enabled = attrs->get_bool("enabled", true);
        bool checked = attrs->get_bool("checked", false);
        bool selected = attrs->get_bool("selected", false);
        bool editable = attrs->get_bool("editable", false) || is_editable_type(node_type);
        if (is_clickable_hint_type(node_type) && enabled) clickable = true;

        std::string own_text = trim(attrs->get_string("text"));
        std::string desc = trim(attrs->get_string("description"));
        std::string hint = trim(attrs->get_string("hint"));
        if (is_noise_text(own_text)) own_text.clear();
        if (is_noise_text(desc)) desc.clear();
        std::string el_id = trim(attrs->get_string("id"));
        if (el_id.empty()) el_id = trim(attrs->get_string("key"));

        const JsonArray* children = node.get("children") ? node.get("children")->as_array() : nullptr;
        bool has_children = children && !children->empty();

        bool is_interactive = enabled && (clickable || long_clickable || editable || scrollable);
        int inter_desc_count = has_children ? count_interactive_descendants(node, 2) : 0;
        double bounds_area_ratio = has_bounds ? (static_cast<double>(b.area()) / static_cast<double>(screen_area)) : 0.0;
        bool own_semantic = !own_text.empty() || !desc.empty();
        bool has_desc_text = false;
        if (has_children && !own_semantic) {
            std::vector<std::string> probe;
            collect_descendant_text(node, probe, 1);
            has_desc_text = !probe.empty();
        }
        // Generic actionable-wrapper rule (app/node-type agnostic) + 85% child-coverage outer shell stripping.
        bool is_wrapper_container = is_interactive && !editable && has_children && inter_desc_count >= 1 &&
            ((!own_semantic && (inter_desc_count >= 2 || bounds_area_ratio >= 0.35 ||
                                (el_id.empty() && has_bounds && max_visible_child_area_ratio(node, b) >= 0.85))) ||
             (inter_desc_count >= 2 && bounds_area_ratio >= 0.35));
        if (is_interactive && !editable && !own_semantic && !has_desc_text && has_bounds &&
            (bounds_area_ratio >= 0.08 ||
             (has_children && b.width() >= static_cast<int>(state.screen_width * 0.85) &&
              b.height() >= static_cast<int>(state.screen_height * 0.02)))) {
            is_wrapper_container = true;
        }
        bool is_redundant_nested_target = inside_clickable_parent && !editable && !own_semantic &&
            !is_clickable_hint_type(node_type) && !is_editable_type(node_type);
        bool hoisted = false;
        std::string eff_text = !own_text.empty() ? own_text : hint;
        if (is_interactive && !is_wrapper_container && has_bounds && has_children) {
            if (eff_text.empty() && desc.empty()) {
                std::vector<std::string> child_texts;
                collect_descendant_text(node, child_texts, 12);
                if (!child_texts.empty()) {
                    for (size_t i = 0; i < child_texts.size(); ++i) {
                        if (i > 0) eff_text += " | ";
                        eff_text += child_texts[i];
                    }
                    hoisted = true;
                }
            } else if (!editable && count_interactive_descendants(node, 2) < 2) {
                std::vector<std::string> extra_texts;
                collect_descendant_text(node, extra_texts, 12);
                std::string base_low = to_lower_ascii(eff_text + " " + desc);
                size_t seg_count = eff_text.empty() ? 0 : 1;
                for (const auto& t : extra_texts) {
                    if (seg_count >= 12) break;
                    if (base_low.find(to_lower_ascii(t)) != std::string::npos) continue;
                    if (!eff_text.empty()) eff_text += " | ";
                    eff_text += t;
                    ++seg_count;
                }
            }
        }
        std::string node_bundle = !raw_bundle.empty() ? raw_bundle : hint_fg_bundle;

        bool in_status_bar = false;
        if (has_bounds && state.screen_height >= 1000) {
            if ((b.bottom <= static_cast<int>(state.screen_height * 0.04) && (!(clickable || editable) || node_bundle == "com.ohos.systemui")) ||
                (b.center_y() <= static_cast<int>(state.screen_height * 0.036) && b.bottom <= static_cast<int>(state.screen_height * 0.048) && !editable)) {
                in_status_bar = true;
            }
        }

        bool is_multi_tab = (node_type == "TabBar" || node_type == "Tabs") && has_children && count_interactive_descendants(node, 1) >= 1;
        bool is_multi_action = has_children && !editable && hoisted && is_layout_container_type(node_type) && count_interactive_descendants(node, 2) >= 2;

        bool should_emit = false;
        int64_t replace_idx = -1;
        if (has_bounds && (editable || (b.width() >= 12 && b.height() >= 12)) && !in_status_bar && !is_multi_tab && !is_multi_action &&
            !is_wrapper_container && !is_redundant_nested_target) {
            bool is_fullscreen = b.area() >= screen_area * 0.80 && !editable && is_layout_container_type(node_type);
            bool is_redundant_icon = inside_clickable_parent && node_type == "Image" && own_text.empty();
            bool is_unnamed_scroll = scrollable && !(clickable || long_clickable || editable) && eff_text.empty() && desc.empty();
            bool is_unnamed_wrap = has_children && !editable && is_layout_container_type(node_type) && eff_text.empty() && desc.empty() && el_id.empty();
            if (is_interactive && !is_fullscreen && !is_redundant_icon && !is_unnamed_scroll && !is_unnamed_wrap) {
                std::string bk = make_bkey(b);
                auto it = seen_bounds.find(bk);
                if (it == seen_bounds.end()) {
                    seen_bounds[bk] = candidates.size();
                    should_emit = true;
                } else if ((editable && !candidates[it->second].editable) ||
                           (candidates[it->second].text.empty() && candidates[it->second].desc.empty() &&
                            (!eff_text.empty() || !desc.empty()))) {
                    replace_idx = static_cast<int64_t>(it->second);
                }
            } else if (!inside_clickable_parent && !is_fullscreen && (!eff_text.empty() || !desc.empty()) &&
                       node_type != "RootNode" && node_type != "root") {
                should_emit = true;
            }
        }

        size_t emitted_idx = candidates.size();
        bool tracked_emit = false;
        if (replace_idx >= 0 && has_bounds) {
            size_t ridx = static_cast<size_t>(replace_idx);
            auto& prev = candidates[ridx];
            prev.type = node_type;
            if (!eff_text.empty()) prev.text = eff_text;
            if (!desc.empty()) prev.desc = desc;
            if (!el_id.empty()) prev.id = el_id;
            prev.bounds = b;
            prev.clickable = clickable || long_clickable || prev.clickable;
            prev.scrollable = scrollable || prev.scrollable;
            prev.editable = editable || prev.editable;
            prev.enabled = enabled;
            prev.checked = checked || prev.checked;
            prev.selected = selected || prev.selected;
            if (!node_bundle.empty()) prev.bundle = node_bundle;
            if (!wid.empty()) prev.window_id = wid;
            cand_spans[ridx] = {pre_seq, pre_seq};
            emitted_idx = ridx;
            tracked_emit = true;
        } else if (should_emit && has_bounds) {
            PrunedElement pe;
            pe.type = node_type;
            pe.text = eff_text;
            pe.desc = desc;
            pe.id = el_id;
            pe.bounds = b;
            pe.clickable = clickable || long_clickable;
            pe.editable = editable;
            pe.scrollable = scrollable;
            pe.checked = checked;
            pe.selected = selected;
            pe.enabled = enabled;
            pe.bundle = node_bundle;
            pe.window_id = wid;
            candidates.push_back(std::move(pe));
            cand_spans.push_back({pre_seq, pre_seq});
            tracked_emit = true;
        }

        bool child_inside = inside_clickable_parent ||
                            (should_emit && !is_wrapper_container && (clickable || long_clickable) &&
                             (hoisted || !eff_text.empty() || !desc.empty() ||
                              node_type == "GridItem" || node_type == "ListItem" ||
                              node_type == "Button" || node_type == "MenuItem" || node_type == "TabBar"));
        if (children) {
            for (const auto& ch : *children) self(self, ch, child_inside);
        }
        if (tracked_emit) {
            cand_spans[emitted_idx].second = dfs_seq;
        }

        // Register Z-later same-window occluders (modals, blocking scrims, solid floating panels)
        if (has_bounds && !in_status_bar && node_type != "RootNode" && node_type != "root") {
            bool explicit_modal = is_modal_container_type(node_type) && b.width() >= 100 && b.height() >= 80;
            bool blocking_scrim = clickable && !editable && is_layout_container_type(node_type) && bounds_area_ratio >= 0.35;
            bool solid_floating_panel =
                is_layout_container_type(node_type) && !scrollable && bounds_area_ratio < 0.72 &&
                b.width() >= static_cast<int>(state.screen_width * 0.30) && b.height() >= 60 &&
                (clickable || (inter_desc_count >= 2 && (own_semantic || has_desc_text)));
            if (explicit_modal || blocking_scrim || solid_floating_panel) {
                same_window_occs.push_back({b, pre_seq, wid});
            }
        }
    };

    walk(walk, layout_tree, false);

    // Resolve foreground bundle/ability preferring real app over auxiliary windows
    std::string dominant_bundle;
    int max_bcnt = -1;
    for (const auto& [b, cnt] : bundle_counts) {
        if (b != "com.ohos.sceneboard" && b != "com.ohos.launcher" && b != "com.huawei.hmos.launcher" && cnt > max_bcnt) {
            max_bcnt = cnt;
            dominant_bundle = b;
        }
    }
    int fg_tree_count = (!hint_fg_bundle.empty() && bundle_counts.count(hint_fg_bundle)) ? bundle_counts[hint_fg_bundle] : 0;
    if (!dominant_bundle.empty() &&
        (hint_fg_bundle.empty() || is_auxiliary_fg_bundle(hint_fg_bundle) || (fg_tree_count == 0 && max_bcnt >= 1))) {
        state.fg_bundle = dominant_bundle;
        state.fg_ability = ability_by_bundle.count(dominant_bundle) ? ability_by_bundle[dominant_bundle]
                           : (!hint_fg_ability.empty() ? hint_fg_ability : inferred_ability);
    } else {
        state.fg_bundle = !hint_fg_bundle.empty() ? hint_fg_bundle : inferred_bundle;
        state.fg_ability = !hint_fg_ability.empty() ? hint_fg_ability : inferred_ability;
    }

    // Build window list & detect primary window (prefer foreground app window over IME/permission/overlays)
    std::string primary_wid;
    int max_wscore = -1;
    for (const auto& [wid, wa] : win_map) {
        if (wa.has_ime || wa.has_perm) continue;
        int score = wa.node_count + ((!state.fg_bundle.empty() && wa.bundle == state.fg_bundle) ? 100000 : 0);
        if (score > max_wscore) {
            max_wscore = score;
            primary_wid = wid;
        }
    }
    if (primary_wid.empty()) {
        int max_wcnt = -1;
        for (const auto& [wid, wa] : win_map) {
            if (wa.node_count > max_wcnt) {
                max_wcnt = wa.node_count;
                primary_wid = wid;
            }
        }
    }
    for (const auto& [wid, wa] : win_map) {
        WindowInfo wi;
        wi.id = wid;
        wi.bundle = wa.bundle;
        wi.bounds = wa.bounds;
        if (wa.has_ime) {
            wi.kind = "ime";
            state.ime_visible = true;
        } else if (wa.has_perm) {
            wi.kind = "permission";
            state.overlay_visible = true;
        } else if (win_map.size() >= 2 && wid != primary_wid) {
            wi.kind = "overlay";
            state.overlay_visible = true;
        } else {
            wi.kind = "app";
        }
        state.windows.push_back(std::move(wi));
    }

    // Suppress top foreign heads-up notification banners before sorting
    if (!state.fg_bundle.empty() && !is_auxiliary_fg_bundle(state.fg_bundle) && state.screen_height > 0) {
        int top_lim = static_cast<int>(state.screen_height * 0.22);
        int bot_lim = static_cast<int>(state.screen_height * 0.24);
        int max_h = static_cast<int>(state.screen_height * 0.16);
        std::vector<PrunedElement> filtered;
        std::vector<std::pair<int, int>> filtered_spans;
        filtered.reserve(candidates.size());
        filtered_spans.reserve(candidates.size());
        for (size_t i = 0; i < candidates.size(); ++i) {
            const auto& c = candidates[i];
            bool perm_or_ime = contains_ci(c.bundle, "permissionmanager") || is_ime_bundle(c.bundle);
            bool foreign_top = c.bounds.top <= top_lim && !c.editable && !c.bundle.empty() && c.bundle != state.fg_bundle && !perm_or_ime;
            bool sec_top_strip = win_map.size() >= 2 && !primary_wid.empty() && !c.window_id.empty() &&
                                 c.window_id != primary_wid && !win_map[c.window_id].has_ime && !perm_or_ime &&
                                 !c.editable && c.bounds.top <= top_lim && c.bounds.bottom <= bot_lim && c.bounds.height() <= max_h;
            if (foreign_top || sec_top_strip) {
                state.overlay_visible = true;
                continue;
            }
            filtered.push_back(c);
            filtered_spans.push_back(cand_spans[i]);
        }
        if (!filtered.empty()) {
            candidates = std::move(filtered);
            cand_spans = std::move(filtered_spans);
        }
    }

    // Cross-window & same-window Z-order 5-point occlusion pruning
    if (!candidates.empty()) {
        struct WinOcc {
            std::string window_id;
            Bounds bounds;
        };
        std::vector<WinOcc> win_occs;
        for (const auto& [wid, wa] : win_map) {
            bool is_upper = wa.has_ime || wa.has_perm || (win_map.size() >= 2 && wid != primary_wid);
            if (!is_upper) continue;
            bool has_inter = false;
            Bounds win_box{999999, 999999, -999999, -999999};
            for (const auto& c : candidates) {
                if (c.window_id != wid) continue;
                if (c.clickable || c.editable) has_inter = true;
                if (c.bounds.area() < screen_area * 0.85) {
                    win_box.left = std::min(win_box.left, c.bounds.left);
                    win_box.top = std::min(win_box.top, c.bounds.top);
                    win_box.right = std::max(win_box.right, c.bounds.right);
                    win_box.bottom = std::max(win_box.bottom, c.bounds.bottom);
                }
            }
            for (const auto& occ : same_window_occs) {
                if (occ.window_id == wid && occ.bounds.area() < screen_area * 0.85) {
                    win_box.left = std::min(win_box.left, occ.bounds.left);
                    win_box.top = std::min(win_box.top, occ.bounds.top);
                    win_box.right = std::max(win_box.right, occ.bounds.right);
                    win_box.bottom = std::max(win_box.bottom, occ.bounds.bottom);
                }
            }
            if (has_inter && win_box.width() > 0 && win_box.height() > 0) {
                win_occs.push_back({wid, win_box});
            }
        }

        if (!same_window_occs.empty() || !win_occs.empty()) {
            std::vector<PrunedElement> visible_cands;
            std::vector<std::pair<int, int>> visible_spans;
            visible_cands.reserve(candidates.size());
            visible_spans.reserve(candidates.size());
            for (size_t i = 0; i < candidates.size(); ++i) {
                const auto& c = candidates[i];
                bool occluded = false;
                for (const auto& wo : win_occs) {
                    if (c.window_id != wo.window_id && is_5pt_occluded_by(c.bounds, wo.bounds)) {
                        occluded = true;
                        break;
                    }
                }
                if (!occluded) {
                    int post_seq = cand_spans[i].second;
                    for (const auto& occ : same_window_occs) {
                        bool same_win = occ.window_id.empty() || c.window_id.empty() || occ.window_id == c.window_id;
                        if (same_win && post_seq < occ.pre_seq && is_5pt_occluded_by(c.bounds, occ.bounds)) {
                            occluded = true;
                            break;
                        }
                    }
                }
                if (!occluded) {
                    visible_cands.push_back(c);
                    visible_spans.push_back(cand_spans[i]);
                }
            }
            bool kept_inter = false;
            for (const auto& c : visible_cands) {
                if (c.clickable || c.editable) {
                    kept_inter = true;
                    break;
                }
            }
            if (!visible_cands.empty() && kept_inter) {
                candidates = std::move(visible_cands);
                cand_spans = std::move(visible_spans);
            }
        }
    }

    // Sort top-to-bottom (24px row bucket), left-to-right
    std::stable_sort(candidates.begin(), candidates.end(), [](const PrunedElement& a, const PrunedElement& b) {
        int ra = a.bounds.top / 24;
        int rb = b.bounds.top / 24;
        if (ra != rb) return ra < rb;
        return a.bounds.left < b.bounds.left;
    });

    // Head + mid + tail sampling up to max_elements while reserving static footer summaries
    if (max_elements > 0 && static_cast<int>(candidates.size()) > max_elements) {
        auto pick_head_mid_tail = [](const std::vector<size_t>& pool, size_t cap,
                                     std::vector<size_t>& chosen, std::vector<bool>& picked) {
            if (cap == 0 || pool.empty()) return;
            auto add_idx = [&](size_t idx) {
                if (!picked[idx]) {
                    picked[idx] = true;
                    chosen.push_back(idx);
                }
            };
            if (pool.size() <= cap) {
                for (size_t idx : pool) add_idx(idx);
                return;
            }
            if (cap <= 2) {
                for (size_t i = 0; i < cap; ++i) add_idx(pool[i]);
                return;
            }
            size_t tail_n = std::min(std::max<size_t>(2, cap / 4), pool.size() / 3);
            size_t head_n = std::min(std::max<size_t>(2, cap / 3), pool.size() - tail_n);
            size_t mid_n = (cap > head_n + tail_n) ? (cap - head_n - tail_n) : 0;
            for (size_t i = 0; i < head_n; ++i) add_idx(pool[i]);
            if (mid_n > 0) {
                size_t mid_len = pool.size() - tail_n - head_n;
                if (mid_len <= mid_n) {
                    for (size_t i = head_n; i < pool.size() - tail_n; ++i) add_idx(pool[i]);
                } else {
                    double step = static_cast<double>(mid_len) / static_cast<double>(mid_n);
                    for (size_t j = 0; j < mid_n; ++j) {
                        add_idx(pool[head_n + static_cast<size_t>(static_cast<double>(j) * step)]);
                    }
                }
            }
            for (size_t i = pool.size() - tail_n; i < pool.size(); ++i) add_idx(pool[i]);
        };

        std::vector<size_t> semantic_interactive;
        std::vector<size_t> static_pos;
        std::vector<size_t> other_pos;
        for (size_t i = 0; i < candidates.size(); ++i) {
            bool inter = candidates[i].clickable || candidates[i].editable;
            bool labeled = !candidates[i].text.empty() || !candidates[i].desc.empty() || candidates[i].editable;
            if (inter && labeled) {
                semantic_interactive.push_back(i);
            } else if (inter) {
                other_pos.push_back(i);
            } else if (!candidates[i].text.empty() || !candidates[i].desc.empty()) {
                static_pos.push_back(i);
            } else {
                other_pos.push_back(i);
            }
        }
        size_t static_reserve = static_pos.empty()
                                    ? 0
                                    : std::min(static_pos.size(), static_cast<size_t>(std::max(4, max_elements / 6)));
        size_t semantic_cap = static_cast<size_t>(std::max(0, max_elements - static_cast<int>(static_reserve)));

        std::vector<size_t> chosen;
        chosen.reserve(static_cast<size_t>(max_elements));
        std::vector<bool> picked(candidates.size(), false);
        pick_head_mid_tail(semantic_interactive, semantic_cap, chosen, picked);
        if (static_cast<int>(chosen.size()) < max_elements) {
            pick_head_mid_tail(static_pos, std::min(static_reserve, static_cast<size_t>(max_elements) - chosen.size()), chosen, picked);
        }
        if (static_cast<int>(chosen.size()) < max_elements) {
            pick_head_mid_tail(other_pos, static_cast<size_t>(max_elements) - chosen.size(), chosen, picked);
        }
        for (size_t i = 0; i < candidates.size() && static_cast<int>(chosen.size()) < max_elements; ++i) {
            if (!picked[i]) {
                chosen.push_back(i);
                picked[i] = true;
            }
        }
        std::sort(chosen.begin(), chosen.end());
        std::vector<PrunedElement> capped;
        capped.reserve(chosen.size());
        for (size_t idx : chosen) capped.push_back(std::move(candidates[idx]));
        candidates = std::move(capped);
    }

    int interactive_cnt = 0;
    for (const auto& el : candidates) {
        if (el.clickable || el.editable) ++interactive_cnt;
    }
    if (interactive_cnt >= 4 && !state.visual_reasons.empty()) {
        state.visual_reasons.clear();
    } else if (state.raw_nodes > 0 && interactive_cnt == 0 && state.visual_reasons.empty()) {
        state.visual_reasons.push_back("No interactive ArkUI elements found");
    }
    state.visual_blind_spot = !state.visual_reasons.empty();
    state.elements = std::move(candidates);

    auto t1 = std::chrono::steady_clock::now();
    state.prune_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return state;
}

}  // namespace hm_portal
