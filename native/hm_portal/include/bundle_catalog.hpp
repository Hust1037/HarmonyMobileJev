#pragma once

#include "portal_types.hpp"

#include <functional>
#include <string>
#include <vector>

namespace hm_portal {

class BundleCatalog {
public:
    using ShellRunner = std::function<bool(const std::string& cmd, std::string& out)>;

    explicit BundleCatalog(std::string cache_path = "/data/local/tmp/hm_portal_apps.json");

    void load_cache();
    void save_cache() const;

    // Populate bundle catalog via `bm dump -a` + `bm dump -n` (preferring existing cache unless refresh=true).
    std::vector<AppEntry> get_apps(bool refresh, const ShellRunner& run_shell);

    // Parse human label and main ability from raw `bm dump -n` output.
    static void parse_bm_dump_meta(const std::string& raw, std::string& out_label, std::string& out_ability);

private:
    std::string cache_path_;
    std::vector<AppEntry> entries_;
};

}  // namespace hm_portal
