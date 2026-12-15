#pragma once

#include "portal_types.hpp"

#include <string>

namespace hm_portal {

// Parse raw HarmonyOS `uitest dumpLayout` bounds string `[x1,y1][x2,y2]` into Bounds.
bool parse_harmony_bounds(const std::string& raw, Bounds& out);

// Parse `aa dump -l` stdout to resolve active foreground (bundle, ability), skipping auxiliary shell hosts.
void parse_foreground_from_aa_dump(
    const std::string& aa_out,
    std::string& out_bundle,
    std::string& out_ability
);

// Prune raw ArkUI dumpLayout JSON tree in memory into a compact multi-window PortalState.
PortalState prune_arkui_tree(
    const JsonValue& layout_tree,
    const std::string& hint_fg_bundle = "",
    const std::string& hint_fg_ability = "",
    int max_elements = 80
);

}  // namespace hm_portal
