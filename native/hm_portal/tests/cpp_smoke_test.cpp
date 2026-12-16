#include "bundle_catalog.hpp"
#include "http_server.hpp"
#include "mini_json.hpp"
#include "tree_pruner.hpp"

#include <cassert>
#include <iostream>
#include <string>
#include <vector>

using namespace hm_portal;

namespace {

class MockBackend final : public IPortalBackend {
public:
    HealthInfo health() override {
        HealthInfo h;
        h.ok = true;
        h.backend = "mock";
        h.api_version = 20;
        h.testmode_enabled = true;
        h.uitest_connected = true;
        h.screen_width = 1260;
        h.screen_height = 2844;
        return h;
    }

    bool capture_state(int max_elements, PortalState& out, std::string& err) override {
        const std::string raw = R"({
            "attributes": {"type": "RootNode", "bounds": "[0,0][1260,2844]"},
            "children": [
                {
                    "attributes": {
                        "type": "Row", "bundleName": "com.tencent.wechat", "hostWindowId": "9001",
                        "text": "微信: 新消息", "clickable": "true", "bounds": "[40,140][1220,340]"
                    },
                    "children": []
                },
                {
                    "attributes": {
                        "type": "Row", "bundleName": "com.wudaokou.hippo_hmos", "hostWindowId": "2309",
                        "clickable": "true", "bounds": "[120,240][980,330]"
                    },
                    "children": [
                        {
                            "attributes": {
                                "type": "TextInput", "bundleName": "com.wudaokou.hippo_hmos", "hostWindowId": "2309",
                                "id": "search_box", "hint": "搜索盒马商品", "editable": "true",
                                "bounds": "[120,240][980,330]"
                            },
                            "children": []
                        }
                    ]
                },
                {
                    "attributes": {
                        "type": "Button", "bundleName": "com.wudaokou.hippo_hmos", "hostWindowId": "2309",
                        "text": "盒马鲜生", "clickable": "true", "bounds": "[80,500][600,620]"
                    },
                    "children": []
                }
            ]
        })";
        JsonValue v;
        if (!JsonParser::try_parse(raw, v, &err)) return false;
        out = prune_arkui_tree(v, "com.wudaokou.hippo_hmos", "EntryAbility", max_elements);
        return true;
    }

    bool list_apps(bool /*refresh*/, std::vector<AppEntry>& out, std::string& /*err*/) override {
        out = {
            {"com.wudaokou.hippo_hmos", "盒马", "EntryAbility"},
            {"com.sankuai.hmeituan", "美团", "MainAbility"},
        };
        return true;
    }

    bool execute_action(const JsonValue& req, JsonValue& resp, std::string& /*err*/) override {
        JsonObject o;
        o["ok"] = JsonValue(true);
        o["op"] = JsonValue(req.get_string("op"));
        resp = JsonValue(std::move(o));
        return true;
    }

    bool capture_screenshot(std::vector<uint8_t>& out_png, std::string& /*err*/) override {
        out_png = {0x89, 'P', 'N', 'G'};
        return true;
    }
};

void test_json_parser_and_framing() {
    std::string stream = "{\"ok\":true,\"msg\":\"\\u4f60\\u597d\"}{\"next\":2}";
    size_t n1 = JsonParser::find_complete_prefix_length(stream);
    assert(n1 > 0 && n1 < stream.size());
    JsonValue v1 = JsonParser::parse(stream.substr(0, n1));
    assert(v1.get_bool("ok") == true);
    assert(v1.get_string("msg") == "你好");

    size_t n2 = JsonParser::find_complete_prefix_length(stream, n1);
    assert(n2 == stream.size());
    JsonValue v2 = JsonParser::parse(stream.substr(n1, n2 - n1));
    assert(v2.get_int("next") == 2);
}

void test_aa_dump_and_bm_meta() {
    std::string aa =
        "Mission ID #1\n  bundle name [com.huawei.shell_assistant]\n  main name [MainAbility]\n  state #FOREGROUND\n"
        "Mission ID #2\n  bundle name [com.wudaokou.hippo_hmos]\n  main name [EntryAbility]\n  state #FOREGROUND\n";
    std::string b, a;
    parse_foreground_from_aa_dump(aa, b, a);
    assert(b == "com.wudaokou.hippo_hmos");
    assert(a == "EntryAbility");

    std::string bm = R"({"label":"$string:app_name","appName":"盒马","mainElementName":"EntryAbility"})";
    std::string lbl, ab;
    BundleCatalog::parse_bm_dump_meta(bm, lbl, ab);
    assert(lbl == "盒马");
    assert(ab == "EntryAbility");
}

void test_pruner_and_http_routes() {
    MockBackend backend;
    HttpPortalServer srv(backend);
    int st = 0;
    std::string ctype, body;

    srv.handle_http_request("GET", "/state?max_elements=40", "", st, ctype, body);
    assert(st == 200);
    JsonValue j = JsonParser::parse(body);
    assert(j.get_bool("portal") == true);
    assert(j.get_string("fg_bundle") == "com.wudaokou.hippo_hmos");
    assert(j.get_bool("overlay_visible") == true);
    const JsonArray* els = j.get("elements")->as_array();
    assert(els != nullptr && els->size() == 2);
    // Foreign top banner suppressed; editable TextInput replaced Row wrapper
    assert((*els)[0].get_bool("editable") == true);
    assert((*els)[0].get_string("id") == "search_box");
    assert((*els)[1].get_string("text") == "盒马鲜生");

    srv.handle_http_request("GET", "/apps", "", st, ctype, body);
    assert(st == 200);
    JsonValue apps = JsonParser::parse(body);
    assert(apps.get("apps")->as_array()->size() == 2);

    srv.handle_http_request("POST", "/action", R"({"op":"tap","x":100,"y":200})", st, ctype, body);
    assert(st == 200);
    assert(JsonParser::parse(body).get_bool("ok") == true);
}

void test_pruner_omission_fixes() {
    // 1. Dense screen preserves footer confirm button and footer static text; preserves card subtext + selected;
    //    preserves Web blind spot when only 2 outer buttons exist.
    std::string children = "[";
    for (int i = 0; i < 60; ++i) {
        int col = i % 5;
        int row = i / 5;
        int l = col * 240 + 20;
        int t = row * 90 + 200;
        children += "{\"attributes\":{\"type\":\"Button\",\"text\":\"grid_" + std::to_string(i) +
                    "\",\"clickable\":true,\"bounds\":\"[" + std::to_string(l) + "," + std::to_string(t) + "][" +
                    std::to_string(l + 200) + "," + std::to_string(t + 70) + "]\"},\"children\":[]},";
    }
    children += R"json({"attributes":{"type":"Text","text":"合计 ¥389 共1晚","clickable":false,"bounds":"[40,2480][500,2560]"},"children":[]},)json";
    children += R"json({"attributes":{"type":"Button","text":"确定提交","clickable":true,"bounds":"[700,2480][1180,2600]"},"children":[]}])json";

    JsonValue dense_tree = JsonParser::parse(
        std::string(R"json({"attributes":{"type":"RootNode","bounds":"[0,0][1260,2844]"},"children":)json") + children + "}"
    );
    PortalState dense_st = prune_arkui_tree(dense_tree, "com.demo.app", "MainAbility", 30);
    assert(dense_st.elements.size() <= 30);
    bool has_confirm = false;
    bool has_footer_price = false;
    for (const auto& e : dense_st.elements) {
        if (e.text == "确定提交") has_confirm = true;
        if (e.text == "合计 ¥389 共1晚") has_footer_price = true;
    }
    assert(has_confirm && has_footer_price);

    JsonValue card_tree = JsonParser::parse(R"json({
        "attributes": {"type":"RootNode","bounds":"[0,0][1260,2844]"},
        "children": [
            {
                "attributes": {"type":"ListItem","text":"全季酒店","clickable":true,"selected":true,"bounds":"[40,300][1200,560]"},
                "children": [
                    {"attributes":{"type":"Text","text":"4.8分","bounds":"[80,400][200,450]"},"children":[]},
                    {"attributes":{"type":"Text","text":"¥298起","bounds":"[900,450][1150,520]"},"children":[]}
                ]
            }
        ]
    })json");
    PortalState card_st = prune_arkui_tree(card_tree, "com.demo.app", "MainAbility", 80);
    assert(card_st.elements.size() == 1);
    assert(card_st.elements[0].selected == true);
    assert(card_st.elements[0].text.find("全季酒店") != std::string::npos);
    assert(card_st.elements[0].text.find("4.8分") != std::string::npos);
    assert(card_st.elements[0].text.find("¥298起") != std::string::npos);

    JsonValue web_tree = JsonParser::parse(R"json({
        "attributes": {"type":"RootNode","bounds":"[0,0][1260,2844]"},
        "children": [
            {"attributes":{"type":"Button","text":"返回","clickable":true,"bounds":"[40,140][160,220]"},"children":[]},
            {"attributes":{"type":"Button","text":"分享","clickable":true,"bounds":"[1080,140][1200,220]"},"children":[]},
            {"attributes":{"type":"Web","bounds":"[0,260][1260,2600]"},"children":[]}
        ]
    })json");
    PortalState web_st = prune_arkui_tree(web_tree, "com.demo.app", "MainAbility", 80);
    assert(web_st.visual_blind_spot == true);
}

}  // namespace

int main() {
    test_json_parser_and_framing();
    test_aa_dump_and_bm_meta();
    test_pruner_and_http_routes();
    test_pruner_omission_fixes();
    std::cout << "hm_portal C++ smoke tests PASSED!\n";
    return 0;
}
