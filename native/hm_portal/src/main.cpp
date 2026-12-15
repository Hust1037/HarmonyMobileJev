#include "backend_system_sa.hpp"
#include "backend_uitest.hpp"
#include "http_server.hpp"

#include <csignal>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>

namespace {
hm_portal::HttpPortalServer* g_server = nullptr;

void handle_signal(int /*sig*/) {
    if (g_server) g_server->stop();
}
}  // namespace

int main(int argc, char** argv) {
    std::string host = "127.0.0.1";
    int port = 8015;
    int uitest_port = 8012;
    std::string backend_name = "uitest";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--host" && i + 1 < argc) {
            host = argv[++i];
        } else if (arg == "--port" && i + 1 < argc) {
            port = std::atoi(argv[++i]);
        } else if (arg == "--uitest-port" && i + 1 < argc) {
            uitest_port = std::atoi(argv[++i]);
        } else if (arg == "--backend" && i + 1 < argc) {
            backend_name = argv[++i];
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: hm_portal [--host 127.0.0.1] [--port 8015] [--uitest-port 8012] [--backend uitest|sa]\n";
            return 0;
        }
    }

    std::unique_ptr<hm_portal::IPortalBackend> backend;
    if (backend_name == "sa") {
        backend = std::make_unique<hm_portal::SystemSaBackend>();
    } else {
        backend = std::make_unique<hm_portal::UitestLoopbackBackend>(uitest_port);
    }

    hm_portal::HttpPortalServer server(*backend, host, port);
    g_server = &server;
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);
    std::signal(SIGPIPE, SIG_IGN);

    std::string err;
    if (!server.start(err)) {
        std::cerr << "[hm_portal] start failed: " << err << "\n";
        return 1;
    }
    std::cout << "[hm_portal] listening on " << host << ":" << server.bound_port()
              << " (backend=" << backend_name << ")\n" << std::flush;
    server.run_loop();
    return 0;
}
