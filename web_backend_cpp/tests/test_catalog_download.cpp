// A star catalog counts as installed only once it is unpacked completely, and what is loaded never leaves https.
#include "backend_test_harness.hpp"
#include "services/astap_catalog.hpp"
#include "services/download_manager.hpp"

#include <arpa/inet.h>
#include <atomic>
#include <cstdio>
#include <fstream>
#include <functional>
#include <netinet/in.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

namespace {

/// Answers each connection with what `answer` makes of the request.
class TinyServer {
public:
    explicit TinyServer(std::function<std::string(const std::string&)> answer) : _answer(std::move(answer)) {
        _fd = socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        socklen_t size = sizeof(addr);
        if (bind(_fd, reinterpret_cast<sockaddr*>(&addr), size) != 0 || listen(_fd, 8) != 0) {
            throw TestFailure("no port for the test server");
        }
        getsockname(_fd, reinterpret_cast<sockaddr*>(&addr), &size);
        _port = ntohs(addr.sin_port);
        _thread = std::thread([this]() { serve(); });
    }
    ~TinyServer() {
        shutdown(_fd, SHUT_RDWR);
        _thread.join();
        close(_fd);
    }
    std::string url(const std::string& path) const { return "http://127.0.0.1:" + std::to_string(_port) + path; }
    int requests() const { return _requests; }

private:
    void serve() {
        for (;;) {
            const int peer = accept(_fd, nullptr, nullptr);
            if (peer < 0) return;
            std::string request;
            char buffer[4096];
            while (request.find("\r\n\r\n") == std::string::npos) {
                const ssize_t n = recv(peer, buffer, sizeof(buffer), 0);
                if (n <= 0) break;
                request.append(buffer, static_cast<size_t>(n));
            }
            ++_requests;
            const std::string response = _answer(request);
            send(peer, response.data(), response.size(), MSG_NOSIGNAL);
            close(peer);
        }
    }

    std::function<std::string(const std::string&)> _answer;
    int _fd{-1};
    int _port{0};
    std::atomic<int> _requests{0};
    std::thread _thread;
};

std::string reply(const std::string& status, const std::string& headers, const std::string& body = "") {
    return "HTTP/1.1 " + status + "\r\n" + headers + "Content-Length: " + std::to_string(body.size()) +
           "\r\nConnection: close\r\n\r\n" + body;
}

DownloadOptions once() {
    DownloadOptions options;
    options.retry_count = 0;
    options.timeout_s = 10;
    return options;
}

void test_unpacking(BackendHarness& harness) {
    const fs::path dir = harness.fixture_root() / "unpack";
    const fs::path archive = harness.make_binary_file("unpack/d20_star_database.zip", "archive");
    const auto parts = [](const fs::path& dest, int count) {
        for (int i = 0; i < count; ++i) {
            fs::create_directories(dest / "sub");
            std::ofstream(dest / "sub" / ("d20_010" + std::to_string(i) + ".1476")) << i;
        }
    };
    const auto refuses = [&](auto extract, const std::string& what) {
        bool threw = false;
        try {
            install_astap_catalog(extract, archive, dir, "d20");
        } catch (const std::exception&) {
            threw = true;
        }
        expect_true(threw, what + " is told");
        expect_true(!is_astap_catalog_installed(dir, "d20"), what + " installs nothing");
        expect_true(fs::exists(archive), what + " leaves the archive");
        expect_true(!fs::exists(dir / "d20_0100.1476"), what + " leaves no part among the catalogs");
        expect_true(!fs::exists(dir / ".d20_unpack"), what + " leaves no staging folder");
    };
    refuses([&](const fs::path&, const fs::path& dest, std::string& error) {
        parts(dest, 1);
        error = "disk full";
        return false;
    }, "a broken unpacking");
    refuses([](const fs::path&, const fs::path&, std::string&) { return true; }, "an archive without the catalog");

    install_astap_catalog([&](const fs::path&, const fs::path& dest, std::string&) {
        parts(dest, 3);
        return true;
    }, archive, dir, "d20");
    expect_true(is_astap_catalog_installed(dir, "d20"), "an unpacked catalog is installed");
    expect_true(fs::exists(dir / "d20_0102.1476"), "its files lie in the data directory");
    expect_true(!fs::exists(archive), "its archive is gone");

    discard_astap_archive(archive);
    expect_true(!fs::exists(archive), "without an archive there is nothing to discard");
    harness.make_binary_file("unpack/d20_star_database.zip", "archive");
    discard_astap_archive(archive);
    expect_true(!is_astap_catalog_installed(dir, "d20"), "loaded anew, it is incomplete until it is unpacked");
    expect_equal(static_cast<long>(fs::file_size(archive)), 0L, "and begins at nothing");

    // An old archive of another platform must not keep the catalog incomplete for good; another catalog's stays.
    harness.make_binary_file("unpack/d20_star_database.deb", "archive");
    harness.make_binary_file("unpack/d50_star_database.zip", "archive");
    install_astap_catalog([&](const fs::path&, const fs::path& dest, std::string&) {
        parts(dest, 3);
        return true;
    }, dir / "d20_star_database.deb", dir, "d20");
    expect_true(is_astap_catalog_installed(dir, "d20"), "an old archive beside the new one goes with it");
    expect_true(fs::exists(dir / "d50_star_database.zip"), "another catalog's archive stays");

    // Loaded anew elsewhere, the catalog stays installed until its files are exchanged.
    {
        const AstapArchivePlace broken_off(dir, "d20", true);
        std::ofstream(broken_off.archive()) << "half";
        expect_true(is_astap_catalog_installed(dir, "d20"), "while it is loaded anew the catalog stays installed");
    }
    expect_true(is_astap_catalog_installed(dir, "d20"), "broken off, too");
    expect_true(!fs::exists(dir / ".d20_refetch"), "and the half archive is gone");
    const AstapArchivePlace place(dir, "d20", true);
    const fs::path& refetched = place.archive();
    std::ofstream(refetched) << "archive";
    install_astap_catalog([&](const fs::path&, const fs::path& dest, std::string&) {
        parts(dest, 4);
        return true;
    }, refetched, dir, "d20");
    expect_true(is_astap_catalog_installed(dir, "d20") && fs::exists(dir / "d20_0103.1476"), "the new files take its place");
}

void test_downloads(BackendHarness& harness) {
    const fs::path file = harness.fixture_root() / "downloads" / "file.zip";
    {
        TinyServer elsewhere([](const std::string&) { return reply("200 OK", "", "planted"); });
        TinyServer server([&](const std::string&) {
            return reply("302 Found", "Location: " + elsewhere.url("/planted") + "\r\n", "moved");
        });
        const auto result = download_file_with_retry(server.url("/file"), file, once());
        expect_true(!result.ok, "a redirect without https is refused");
        expect_true(result.error.find("https") != std::string::npos, "and says so: " + result.error);
        expect_equal(static_cast<long>(elsewhere.requests()), 0L, "nobody is asked without https");
        expect_true(!fs::exists(file), "nothing is stored of it");
    }
    {
        // What was loaded completely, but not unpacked, isn't an error when it is continued.
        harness.make_binary_file("downloads/file.zip", "complete");
        TinyServer server([](const std::string&) {
            return reply("416 Range Not Satisfiable", "Content-Range: bytes */8\r\n", "no more");
        });
        const auto result = download_file_with_retry(server.url("/file"), file, once());
        expect_true(result.ok, "a complete file needs nothing more: " + result.error);
        expect_equal(slurp_file(file), "complete", "and stays as it is");
    }
    {
        harness.make_binary_file("downloads/file.zip", "of another file altogether");
        TinyServer server([](const std::string& request) {
            return request.find("Range:") != std::string::npos
                       ? reply("416 Range Not Satisfiable", "Content-Range: bytes */8\r\n")
                       : reply("200 OK", "", "complete");
        });
        auto options = once();
        options.retry_count = 1;
        options.retry_backoff_s = 0.0;
        expect_true(download_file_with_retry(server.url("/file"), file, options).ok, "what can't be continued begins anew");
        expect_equal(slurp_file(file), "complete", "with the right file");
    }
    const auto page = [](const std::string& url) {
        return "<meta http-equiv=\"refresh\" content=\"5; url=" + url + "\">";
    };
    expect_equal(sourceforge_mirror_url(page("https://downloads.sourceforge.net/x"), "asked"),
                 "https://downloads.sourceforge.net/x", "a mirror over https");
    for (const char* url : {"http://downloads.sourceforge.net/x", "http://mirror.example/x", "file:///etc/passwd"}) {
        expect_equal(sourceforge_mirror_url(page(url), "asked"), "asked", std::string("not ") + url);
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 5) return 2;
    BackendHarness harness(argv[1], argv[2], argv[3], argv[4]);
    // Nothing here may reach the net: the proxy isn't there.
    harness.set_env("https_proxy", "http://127.0.0.1:1");
    harness.set_env("HTTPS_PROXY", "http://127.0.0.1:1");
    harness.set_env("no_proxy", "");
    harness.set_env("NO_PROXY", "");
    try {
        harness.start();
        const fs::path dir = harness.fixture_root() / "astap";
        harness.make_binary_file("astap/d05_0101.1476", "complete");
        harness.make_binary_file("astap/d20_star_database.zip", "PK half");
        harness.make_binary_file("astap/d50_star_database.zip", "PK whole");
        harness.make_binary_file("astap/d50_0101.1476", "unpacked in part");
        const auto found = harness.post_json("/api/tools/astrometry/detect", {{"astap_data_dir", dir.string()}});
        expect_equal(found["_http_status"].get<long>(), 200L, "detect status");
        expect_true(found["catalogs"]["d05"].get<bool>(), "an unpacked catalog is installed");
        expect_true(!found["catalogs"]["d20"].get<bool>(), "an archive alone is no catalog");
        expect_true(!found["catalogs"]["d50"].get<bool>(), "one unpacked in part is none either");
        for (const std::string call : {"/api/tools/astrometry/catalog/download", "/api/tools/astrometry/catalog/download/retry"}) {
            for (const std::string id : {"d20", "d50"}) {
                const auto started = harness.post_json(call, {
                    {"astap_data_dir", dir.string()}, {"catalog_id", id}, {"retry_count", 0}, {"timeout_s", 5}});
                expect_equal(started["_http_status"].get<long>(), 202L, call + " goes on with " + id);
                const auto job = harness.wait_for_job(started["job_id"].get<std::string>(), 30.0);
                expect_equal(job["state"].get<std::string>(), "error", "without a net it fails");
                expect_true(fs::exists(dir / (id + "_star_database.zip")), "and keeps what was loaded");
            }
        }
        const auto there = harness.post_json("/api/tools/astrometry/catalog/download", {
            {"astap_data_dir", dir.string()}, {"catalog_id", "d05"}});
        expect_true(there["already_installed"].get<bool>(), "an installed catalog isn't loaded again");

        const auto forced = harness.post_json("/api/tools/astrometry/catalog/download", {
            {"astap_data_dir", dir.string()}, {"catalog_id", "d05"}, {"force_restart", true}, {"retry_count", 0}, {"timeout_s", 5}});
        expect_equal(harness.wait_for_job(forced["job_id"].get<std::string>(), 30.0)["state"].get<std::string>(), "error",
                     "a forced refetch fails without a net");
        const auto still = harness.post_json("/api/tools/astrometry/detect", {{"astap_data_dir", dir.string()}});
        expect_true(still["catalogs"]["d05"].get<bool>(), "a broken refetch leaves the catalog installed");
        expect_true(!fs::exists(dir / ".d05_refetch"), "and nothing behind");

        test_unpacking(harness);
        test_downloads(harness);
    } catch (const std::exception& e) {
        harness.stop();
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
