#include "bundle_catalog.hpp"

#include <cctype>
#include <fstream>
#include <regex>
#include <set>
#include <sstream>

namespace hm_portal {

BundleCatalog::BundleCatalog(std::string cache_path) : cache_path_(std::move(cache_path)) {}

void BundleCatalog::load_cache() {
    std::ifstream ifs(cache_path_);
    if (!ifs.is_open()) return;
    std::stringstream ss;
    ss << ifs.rdbuf();
    JsonValue parsed;
    if (!JsonParser::try_parse(ss.str(), parsed)) return;
    const JsonArray* arr = parsed.get("apps") ? parsed.get("apps")->as_array() : nullptr;
    if (!arr) return;
    entries_.clear();
    for (const auto& item : *arr) {
        std::string b = item.get_string("bundle");
        if (b.empty()) continue;
        entries_.push_back({b, item.get_string("label"), item.get_string("main_ability")});
    }
}

void BundleCatalog::save_cache() const {
    JsonArray arr;
    for (const auto& e : entries_) {
        JsonObject o;
        o["bundle"] = JsonValue(e.bundle);
        o["label"] = JsonValue(e.label);
        o["main_ability"] = JsonValue(e.main_ability);
        arr.emplace_back(std::move(o));
    }
    JsonObject root;
    root["apps"] = JsonValue(std::move(arr));
    std::ofstream ofs(cache_path_, std::ios::trunc);
    if (ofs.is_open()) {
        ofs << JsonValue(std::move(root)).dump();
    }
}

void BundleCatalog::parse_bm_dump_meta(const std::string& raw, std::string& out_label, std::string& out_ability) {
    out_label.clear();
    out_ability.clear();
    if (raw.empty()) return;

    static const std::regex label_re(R"re("(?:label|appName)"\s*:\s*"([^"]+)")re");
    auto lbegin = std::sregex_iterator(raw.begin(), raw.end(), label_re);
    auto lend = std::sregex_iterator();
    for (auto it = lbegin; it != lend; ++it) {
        std::string val = (*it)[1].str();
        if (!val.empty() && val.rfind("$string:", 0) != 0) {
            out_label = val;
            break;
        }
    }

    static const std::regex main_re(R"re("mainElementName"\s*:\s*"([^"]+)")re");
    std::smatch m;
    if (std::regex_search(raw, m, main_re) && m.size() >= 2) {
        out_ability = m[1].str();
        return;
    }
    static const std::regex fallback_re(R"re("name"\s*:\s*"([^"]*MainAbility)")re");
    if (std::regex_search(raw, m, fallback_re) && m.size() >= 2) {
        out_ability = m[1].str();
    }
}

std::vector<AppEntry> BundleCatalog::get_apps(bool refresh, const ShellRunner& run_shell) {
    if (!refresh && entries_.empty()) {
        load_cache();
    }
    if (!refresh && !entries_.empty()) {
        return entries_;
    }

    std::string dump_all;
    if (!run_shell("bm dump -a", dump_all)) {
        return entries_;
    }

    std::set<std::string> third_party_and_sys;
    std::istringstream iss(dump_all);
    std::string line;
    while (std::getline(iss, line)) {
        size_t b = 0;
        while (b < line.size() && std::isspace(static_cast<unsigned char>(line[b]))) ++b;
        size_t e = line.size();
        while (e > b && std::isspace(static_cast<unsigned char>(line[e - 1]))) --e;
        std::string tok = line.substr(b, e - b);
        if (tok.find('.') != std::string::npos && tok.find(' ') == std::string::npos && tok.rfind("ID", 0) != 0) {
            third_party_and_sys.insert(tok);
        }
    }

    std::vector<AppEntry> next_entries;
    next_entries.reserve(third_party_and_sys.size());
    for (const auto& bundle : third_party_and_sys) {
        if (bundle.rfind("com.atomicservice.", 0) == 0) continue;
        std::string label;
        std::string ability;
        bool is_third_party = bundle.rfind("com.ohos.", 0) != 0 && bundle.rfind("com.huawei.ohos.", 0) != 0;
        if (is_third_party || bundle == "com.huawei.hmos.camera" || bundle == "com.huawei.hmos.notepad" ||
            bundle == "com.huawei.hmos.settings" || bundle == "com.huawei.hmos.browser") {
            std::string meta;
            if (run_shell("bm dump -n " + bundle, meta)) {
                parse_bm_dump_meta(meta, label, ability);
            }
        }
        next_entries.push_back({bundle, label, ability});
    }
    entries_ = std::move(next_entries);
    save_cache();
    return entries_;
}

}  // namespace hm_portal
