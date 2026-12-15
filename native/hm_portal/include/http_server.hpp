#pragma once

#include "backend_iface.hpp"

#include <atomic>
#include <string>

namespace hm_portal {

class HttpPortalServer {
public:
    HttpPortalServer(IPortalBackend& backend, std::string host = "127.0.0.1", int port = 8015);
    ~HttpPortalServer();

    bool start(std::string& err);
    void run_loop();
    void stop();
    int bound_port() const { return bound_port_; }

    // Exposed for unit tests: route one HTTP request directly against backend.
    void handle_http_request(
        const std::string& method,
        const std::string& target,
        const std::string& body,
        int& status_out,
        std::string& content_type_out,
        std::string& body_out
    );

private:
    IPortalBackend& backend_;
    std::string host_;
    int port_;
    int bound_port_ = 0;
    int listen_fd_ = -1;
    std::atomic<bool> running_{false};

    void serve_client(int client_fd);
};

}  // namespace hm_portal
