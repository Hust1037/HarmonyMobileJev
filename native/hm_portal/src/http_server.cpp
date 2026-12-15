#include "http_server.hpp"

#include <arpa/inet.h>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sstream>
#include <sys/socket.h>
#include <sys/types.h>
#include <thread>
#include <unistd.h>

namespace hm_portal {
namespace {

std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string make_error_json(const std::string& msg) {
    JsonObject o;
    o["ok"] = JsonValue(false);
    o["error"] = JsonValue(msg);
    return JsonValue(std::move(o)).dump();
}

int parse_query_int(const std::string& query, const std::string& key, int def_val) {
    std::string pat = key + "=";
    size_t pos = query.find(pat);
    if (pos == std::string::npos) return def_val;
    size_t vs = pos + pat.size();
    size_t ve = query.find('&', vs);
    std::string val = (ve == std::string::npos) ? query.substr(vs) : query.substr(vs, ve - vs);
    if (val.empty()) return def_val;
    return std::atoi(val.c_str());
}

}  // namespace

HttpPortalServer::HttpPortalServer(IPortalBackend& backend, std::string host, int port)
    : backend_(backend), host_(std::move(host)), port_(port) {}

HttpPortalServer::~HttpPortalServer() {
    stop();
}

bool HttpPortalServer::start(std::string& err) {
    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) {
        err = "socket() failed: " + std::string(std::strerror(errno));
        return false;
    }
    int opt = 1;
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port_));
    if (::inet_pton(AF_INET, host_.c_str(), &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    }
    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        err = "bind() failed: " + std::string(std::strerror(errno));
        ::close(listen_fd_);
        listen_fd_ = -1;
        return false;
    }
    if (::listen(listen_fd_, 16) != 0) {
        err = "listen() failed: " + std::string(std::strerror(errno));
        ::close(listen_fd_);
        listen_fd_ = -1;
        return false;
    }
    socklen_t alen = sizeof(addr);
    if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &alen) == 0) {
        bound_port_ = ntohs(addr.sin_port);
    } else {
        bound_port_ = port_;
    }
    running_ = true;
    return true;
}

void HttpPortalServer::stop() {
    running_ = false;
    if (listen_fd_ >= 0) {
        ::shutdown(listen_fd_, SHUT_RDWR);
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
}

void HttpPortalServer::run_loop() {
    while (running_) {
        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&cli), &clen);
        if (cfd < 0) {
            if (errno == EINTR && running_) continue;
            break;
        }
        int flag = 1;
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &flag, sizeof(flag));
        std::thread([this, cfd]() { serve_client(cfd); }).detach();
    }
}

void HttpPortalServer::handle_http_request(
    const std::string& method,
    const std::string& target,
    const std::string& body,
    int& status_out,
    std::string& content_type_out,
    std::string& body_out
) {
    content_type_out = "application/json; charset=utf-8";
    size_t qpos = target.find('?');
    std::string path = (qpos == std::string::npos) ? target : target.substr(0, qpos);
    std::string query = (qpos == std::string::npos) ? "" : target.substr(qpos + 1);

    if (method == "GET" && path == "/health") {
        HealthInfo h = backend_.health();
        JsonObject o;
        o["ok"] = JsonValue(h.ok);
        o["backend"] = JsonValue(h.backend);
        o["arch"] = JsonValue(h.arch);
        o["api_version"] = JsonValue(h.api_version);
        o["testmode_enabled"] = JsonValue(h.testmode_enabled);
        o["uitest_connected"] = JsonValue(h.uitest_connected);
        JsonArray scr;
        scr.emplace_back(h.screen_width);
        scr.emplace_back(h.screen_height);
        o["screen"] = JsonValue(std::move(scr));
        status_out = 200;
        body_out = JsonValue(std::move(o)).dump();
        return;
    }

    if (method == "GET" && path == "/apps") {
        bool refresh = parse_query_int(query, "refresh", 0) != 0;
        std::vector<AppEntry> apps;
        std::string err;
        if (!backend_.list_apps(refresh, apps, err)) {
            status_out = 500;
            body_out = make_error_json(err);
            return;
        }
        JsonArray arr;
        for (const auto& a : apps) {
            JsonObject ao;
            ao["bundle"] = JsonValue(a.bundle);
            ao["label"] = JsonValue(a.label);
            ao["main_ability"] = JsonValue(a.main_ability);
            arr.emplace_back(std::move(ao));
        }
        JsonObject root;
        root["ok"] = JsonValue(true);
        root["apps"] = JsonValue(std::move(arr));
        status_out = 200;
        body_out = JsonValue(std::move(root)).dump();
        return;
    }

    if (method == "GET" && path == "/state") {
        int max_el = parse_query_int(query, "max_elements", 80);
        PortalState st;
        std::string err;
        if (!backend_.capture_state(max_el, st, err)) {
            status_out = 500;
            body_out = make_error_json(err);
            return;
        }
        status_out = 200;
        body_out = st.to_json().dump();
        return;
    }

    if (method == "POST" && path == "/action") {
        JsonValue req_json;
        std::string perr;
        if (!JsonParser::try_parse(body, req_json, &perr) || !req_json.is_object()) {
            status_out = 400;
            body_out = make_error_json("Invalid JSON action body: " + perr);
            return;
        }
        JsonValue resp_json;
        std::string err;
        if (!backend_.execute_action(req_json, resp_json, err)) {
            status_out = 500;
            body_out = make_error_json(err);
            return;
        }
        status_out = 200;
        body_out = resp_json.dump();
        return;
    }

    if (method == "GET" && path == "/screenshot") {
        std::vector<uint8_t> png;
        std::string err;
        if (!backend_.capture_screenshot(png, err)) {
            status_out = 500;
            body_out = make_error_json(err);
            return;
        }
        status_out = 200;
        content_type_out = "image/png";
        body_out.assign(reinterpret_cast<const char*>(png.data()), png.size());
        return;
    }

    status_out = 404;
    body_out = make_error_json("Unknown route: " + method + " " + path);
}

void HttpPortalServer::serve_client(int client_fd) {
    struct timeval tv;
    tv.tv_sec = 30;
    tv.tv_usec = 0;
    ::setsockopt(client_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    std::string buf;
    while (running_) {
        size_t hdr_end = std::string::npos;
        while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
            char tmp[8192];
            ssize_t n = ::recv(client_fd, tmp, sizeof(tmp), 0);
            if (n <= 0) {
                ::close(client_fd);
                return;
            }
            buf.append(tmp, static_cast<size_t>(n));
            if (buf.size() > 4 * 1024 * 1024) {
                ::close(client_fd);
                return;
            }
        }

        std::string hdr = buf.substr(0, hdr_end);
        buf.erase(0, hdr_end + 4);

        std::istringstream hss(hdr);
        std::string req_line;
        std::getline(hss, req_line);
        if (!req_line.empty() && req_line.back() == '\r') req_line.pop_back();
        std::istringstream rls(req_line);
        std::string method, target, version;
        rls >> method >> target >> version;

        size_t content_len = 0;
        bool want_close = (to_lower_ascii(version) == "http/1.0");
        std::string hline;
        while (std::getline(hss, hline)) {
            if (!hline.empty() && hline.back() == '\r') hline.pop_back();
            size_t col = hline.find(':');
            if (col == std::string::npos) continue;
            std::string k = to_lower_ascii(hline.substr(0, col));
            std::string v = hline.substr(col + 1);
            size_t vb = 0;
            while (vb < v.size() && std::isspace(static_cast<unsigned char>(v[vb]))) ++vb;
            v = v.substr(vb);
            if (k == "content-length") {
                content_len = static_cast<size_t>(std::strtoull(v.c_str(), nullptr, 10));
            } else if (k == "connection") {
                std::string lv = to_lower_ascii(v);
                if (lv == "close") want_close = true;
                else if (lv == "keep-alive") want_close = false;
            }
        }

        while (buf.size() < content_len) {
            char tmp[8192];
            ssize_t n = ::recv(client_fd, tmp, sizeof(tmp), 0);
            if (n <= 0) {
                ::close(client_fd);
                return;
            }
            buf.append(tmp, static_cast<size_t>(n));
        }

        std::string body = buf.substr(0, content_len);
        buf.erase(0, content_len);

        int status = 200;
        std::string ctype;
        std::string resp_body;
        handle_http_request(method, target, body, status, ctype, resp_body);

        const char* status_txt = (status == 200) ? "OK" : (status == 400 ? "Bad Request" : (status == 404 ? "Not Found" : "Internal Server Error"));
        std::ostringstream resp_hdr;
        resp_hdr << "HTTP/1.1 " << status << " " << status_txt << "\r\n"
                 << "Content-Type: " << ctype << "\r\n"
                 << "Content-Length: " << resp_body.size() << "\r\n"
                 << "Connection: " << (want_close ? "close" : "keep-alive") << "\r\n\r\n";
        std::string wire = resp_hdr.str();
        wire.append(resp_body);

        size_t sent = 0;
        while (sent < wire.size()) {
            ssize_t n = ::send(client_fd, wire.data() + sent, wire.size() - sent, 0);
            if (n <= 0) {
                ::close(client_fd);
                return;
            }
            sent += static_cast<size_t>(n);
        }

        if (want_close) {
            ::close(client_fd);
            return;
        }
    }
    ::close(client_fd);
}

}  // namespace hm_portal
