// Shared values, orders, events and files of the web interface (docs/api/v4_state_orders_de.md).
#include "backend_test_harness.hpp"
#include "ki_test_support.hpp"
#include "v4_store.hpp"

#include <csignal>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <set>
#include <sstream>
#include <sys/wait.h>
#include <thread>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

struct Reply {
    long status{0};
    json body;
    std::string code() const {
        if (!body.is_object() || !body.contains("error")) return {};
        return (body["error"].is_object() ? body["error"] : body).value("code", std::string());
    }
    json details() const { return body["error"]["details"]; }
};

Reply ask(const BackendHarness& backend, const std::string& method, const std::string& path, const std::optional<json>& body = std::nullopt) {
    const auto answer = backend.request(method, path, body ? std::optional<std::string>(body->dump()) : std::nullopt);
    return {answer.status_code, json::parse(answer.body, nullptr, false)};
}

Reply put(const BackendHarness& backend, const std::string& name, const json& base, const json& value) {
    return ask(backend, "PUT", "/api/app/state/v4/" + name, json{{"base_version", base}, {"value", value}, {"by", "test"}});
}

void expect_reply(const Reply& reply, long status, const std::string& code, const std::string& what) {
    expect_equal(reply.status, status, what + ": " + reply.body.dump().substr(0, 400));
    expect_equal(reply.code(), code, what);
}

void wait_until(const std::function<bool()>& done, const std::string& what) {
    for (int i = 0; i < 200; ++i) {
        if (done()) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    throw TestFailure("waited in vain: " + what);
}

/// Sends a request, whole or in part, and hangs up without reading the answer.
void send_and_hang_up(int port, const std::string& path, const std::string& body, std::size_t body_bytes) {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) throw TestFailure("connect failed");
    const std::string text = "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) + "\r\nContent-Type: application/json\r\nContent-Length: " +
                             std::to_string(body.size()) + "\r\n\r\n" + body.substr(0, body_bytes);
    send(fd, text.data(), text.size(), MSG_NOSIGNAL);
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    close(fd);
}

/// Ends the backend as a crash does.
void crash(BackendHarness& backend) {
    kill(backend.pid(), SIGKILL);
    siginfo_t info{};
    waitid(P_PID, static_cast<id_t>(backend.pid()), &info, WEXITED | WNOWAIT);
}

/// A file whose writes fail as on a full disk, until it is gone.
struct FullDisk {
    explicit FullDisk(fs::path at) : path(std::move(at)), kept(path.string() + ".kept") {
        std::error_code ec;
        fs::rename(path, kept, ec);
        fs::create_symlink("/dev/full", path);
    }
    ~FullDisk() {
        std::error_code ec;
        fs::remove(path, ec);
        if (fs::exists(kept)) fs::rename(kept, path, ec);
    }
    fs::path path, kept;
};

std::size_t run_count(const BackendHarness& backend) {
    std::size_t count = 0;
    for (const auto& entry : fs::directory_iterator(backend.fixture_root() / "runs")) count += entry.path().filename().string()[0] != '.' ? 1 : 0;
    return count;
}

std::string id_of(const std::string& name) { return name + std::string(20 - name.size(), '0'); }

void check_values(char** argv) {
    BackendHarness backend(argv[1], argv[2], argv[3], argv[4]);
    backend.start();
    auto reply = ask(backend, "GET", "/api/app/state/v4/plan");
    expect_true(reply.status == 200 && reply.body["version"] == 0 && reply.body["value"].is_null(), "a value that isn't there has version 0");
    reply = put(backend, "plan", 0, {{"input_dir", "/a"}});
    expect_reply(reply, 200, "", "made");
    const auto first = reply.body["version"].get<std::uint64_t>();
    expect_true(first > 0 && reply.body["unchanged"] == false && reply.body["by"] == "test", "the new version");

    reply = put(backend, "plan", 0, {{"input_dir", "/b"}});
    expect_reply(reply, 409, "STATE_CONFLICT", "an old base");
    expect_true(reply.details()["current"]["version"] == first && reply.details()["current"]["value"]["input_dir"] == "/a", "tells what is there now");
    reply = put(backend, "plan", 0, {{"input_dir", "/a"}});
    expect_true(reply.status == 200 && reply.body["unchanged"] == true && reply.body["version"] == first, "the same again after a lost answer");

    // Two devices, the same base: one of them is told.
    for (int round = 0; round < 10; ++round) {
        const auto base = ask(backend, "GET", "/api/app/state/v4/plan").body["version"];
        Reply a, b;
        std::thread one([&] { a = put(backend, "plan", base, {{"device", "a"}, {"round", round}}); });
        std::thread two([&] { b = put(backend, "plan", base, {{"device", "b"}, {"round", round}}); });
        one.join();
        two.join();
        expect_equal(a.status + b.status, 609L, "one is saved, one is refused");
        const auto now = ask(backend, "GET", "/api/app/state/v4/plan").body;
        expect_true(now["value"]["device"] == (a.status == 200 ? "a" : "b"), "the saved one is there");
    }

    expect_reply(ask(backend, "PUT", "/api/app/state/v4/Plan", json{{"base_version", 0}, {"value", 1}}), 400, "STATE_NAME_INVALID", "a name");
    expect_reply(ask(backend, "PUT", "/api/app/state/v4/x", json{{"value", 1}}), 400, "BAD_REQUEST", "no base");
    expect_reply(ask(backend, "PUT", "/api/app/state/v4/x", json{{"base_version", -1}, {"value", 1}}), 400, "BAD_REQUEST", "a base below 0");
    expect_reply(ask(backend, "PUT", "/api/app/state/v4/x", json{{"base_version", 0}}), 400, "BAD_REQUEST", "no value");
    expect_reply(put(backend, "x", 0, std::string(300 * 1024, 'x')), 413, "STATE_TOO_LARGE", "a large value");

    // v3 writes its own state whole; that touches nothing here.
    expect_equal(ask(backend, "POST", "/api/app/ui-state", json{{"state", {{"locale", "de"}}}}).status, 200L, "ui-state");

    const auto before = ask(backend, "GET", "/api/app/state/v4/plan").body;
    {
        const FullDisk full(backend.runtime_dir() / "v4" / "state.json.tmp");
        expect_reply(put(backend, "plan", before["version"], {{"input_dir", "/lost"}}), 503, "STATE_NOT_SAVED", "a full disk");
        expect_true(ask(backend, "GET", "/api/app/state/v4/plan").body == before, "the former value stays");
    }
    backend.restart();
    expect_true(ask(backend, "GET", "/api/app/state/v4/plan").body == before, "also after a restart");
    reply = put(backend, "plan", before["version"], nullptr);
    expect_true(reply.status == 200 && reply.body["version"] == 0, "deleted");
    reply = put(backend, "plan", 0, 1);
    expect_true(reply.body["version"] > before["version"], "a version never comes back");

    backend.halt();
    std::ofstream(backend.runtime_dir() / "v4" / "state.json") << "{\"values\":";
    backend.restart();
    const auto values = ask(backend, "GET", "/api/app/state/v4").body;
    expect_true(values["values"].empty() && values.contains("latest_seq") && values.contains("backend_id"), "a damaged file is put aside");
    expect_true(put(backend, "plan", 0, 2).body["version"] >= reply.body["version"], "and versions still don't go back");
}

/// Long answers, and old orders: what is kept of them. Without a backend.
void check_kept_results(char** argv) {
    BackendHarness folder(argv[1], argv[2], argv[3], argv[4]);
    folder.start();
    folder.halt();
    const fs::path dir = folder.fixture_root() / "store";
    UiEventStore events;
    OrderRequest order;
    order.method = "POST";
    order.path = "/api/x";
    order.checksum = "c";
    const auto at = [&](const std::string& id) { order.id = id_of(id); return order; };
    {
        V4Store store(events);
        store.configure(dir);
        expect_true(!store.accept(at("large")), "accepted");
        store.finish(id_of("large"), 200, json{{"session_id", "s1"}, {"image_base64", std::string(100000, 'A')}}.dump());
        const auto again = store.accept(at("large"));
        expect_true(again && again->body["session_id"] == "s1" && again->body["omitted"] == true && !again->body.contains("image_base64"), "without the picture, with what it is about");

        V4Store second(events);
        second.configure(dir);
        const auto refused = second.accept(at("second"));
        expect_true(refused && refused->body["error"]["code"] == "ORDER_NOT_RECORDED", "two backends don't share the folder");
    }
    // Forty days on.
    std::string text = slurp_file(dir / "orders.jsonl");
    const auto cut = text.find("\"finished_at\":\"") + 15;
    text.replace(cut, 4, "2001");
    // As the version before wrote it, without sums.
    std::string plain;
    std::istringstream lines(text);
    for (std::string line; std::getline(lines, line);) {
        auto order = json::parse(line);
        order.erase("sum");
        order.erase("order_id_sum");
        if (order.contains("order_id")) plain += order.dump() + "\n";
    }
    std::ofstream(dir / "orders.jsonl") << plain;
    V4Store store(events);
    store.configure(dir);
    const auto old = store.accept(at("large"));
    expect_true(old && old->status == 409 && old->body["error"]["code"] == "ORDER_EXPIRED", "the number stays known");
    expect_true(slurp_file(dir / "orders.jsonl").find("session_id") == std::string::npos, "the result doesn't");
}

/// The store alone, on a folder of its own.
struct Folder {
    explicit Folder(char** argv, const std::string& name) : backend(argv[1], argv[2], argv[3], argv[4]) {
        backend.start();
        backend.halt();
        dir = backend.fixture_root() / name;
    }
    fs::path orders() const { return dir / "orders.jsonl"; }
    std::vector<std::string> lines() const {
        std::vector<std::string> out;
        std::istringstream text(slurp_file(orders()));
        for (std::string line; std::getline(text, line);) out.push_back(line);
        return out;
    }
    void write(const std::vector<std::string>& lines) const {
        std::ofstream out(orders(), std::ios::binary | std::ios::trunc);
        for (const auto& line : lines) out << line << "\n";
    }
    std::size_t kept_copies() const {
        std::size_t count = 0;
        for (const auto& entry : fs::directory_iterator(dir)) count += entry.path().filename().string().rfind("orders.jsonl.damaged-", 0) == 0 ? 1 : 0;
        return count;
    }
    BackendHarness backend;
    fs::path dir;
    UiEventStore events;
};

OrderRequest request_of(const std::string& name, const std::map<std::string, std::uint64_t>& plan = {}) {
    OrderRequest order;
    order.id = id_of(name);
    order.method = "POST";
    order.path = "/api/runs/start";
    order.checksum = "sum of " + name;
    order.expected = plan;
    for (const auto& [value, version] : plan) order.claims.push_back(value);
    return order;
}

std::string code_of(const std::optional<V4Answer>& answer) {
    return answer && answer->body.contains("error") ? answer->body["error"]["code"].get<std::string>() : std::string();
}

void check_damage(char** argv) {
    Folder folder(argv, "store");
    const auto fresh = [&] {
        fs::remove_all(folder.dir);
        V4Store store(folder.events);
        store.configure(folder.dir);
        for (const char* name : {"one", "two", "three"}) {
            expect_true(!store.accept(request_of(name)), "taken");
            store.finish(id_of(name), 202, R"({"run_id":"r"})");
        }
    };
    const auto line_with = [&](const std::vector<std::string>& lines, const std::string& text) {
        for (std::size_t i = lines.size(); i-- > 0;)
            if (lines[i].find(text) != std::string::npos) return i;
        throw TestFailure("no line with " + text);
    };
    const auto compact = [&] { V4Store store(folder.events); store.configure(folder.dir); };
    // One character of a finished order, wherever it is: never again in silence.
    fresh();
    compact();
    const auto good = folder.lines();
    const auto hit = line_with(good, id_of("two"));
    for (std::size_t at = 0; at < good[hit].size(); at += 3) {
        auto lines = good;
        lines[hit][at] = lines[hit][at] == 'x' ? 'y' : 'x';
        fs::remove_all(folder.dir);
        fs::create_directories(folder.dir);
        folder.write(lines);
        V4Store store(folder.events);
        store.configure(folder.dir);
        const std::string code = code_of(store.accept(request_of("two")));
        expect_true(code == "ORDER_UNCLEAR" || code == "ORDER_MISMATCH" || code == "ORDER_HISTORY_DAMAGED", "changed at " + std::to_string(at) + ": " + code);
        expect_true(store.order(id_of("two")).status != 404, "not called unknown, changed at " + std::to_string(at));
        expect_equal(store.accept(request_of("one"))->status, 202L, "the others are as they were");
        expect_equal(static_cast<long>(folder.kept_copies()), 1L, "the damaged file is kept");
    }
    // The same in the lines of a file that was never written anew.
    fresh();
    auto lines = folder.lines();
    lines[line_with(lines, id_of("two"))][5] = '#';
    folder.write(lines);
    {
        V4Store store(folder.events);
        store.configure(folder.dir);
        expect_equal(code_of(store.accept(request_of("two"))), "ORDER_UNCLEAR", "what is left of it says that it was taken");
    }

    // A line is gone altogether, in the middle or at the end: the numbering tells.
    for (const std::string gone : {"two", "three"}) {
        lines = good;
        lines.erase(lines.begin() + static_cast<long>(line_with(lines, id_of(gone))));
        fs::remove_all(folder.dir);
        fs::create_directories(folder.dir);
        folder.write(lines);
        json lost;
        {
            V4Store store(folder.events);
            store.configure(folder.dir);
            expect_equal(code_of(store.accept(request_of(gone))), "ORDER_HISTORY_DAMAGED", "a lost number is not carried out");
            expect_equal(store.order(id_of(gone)).status, 503L, "nor called unknown");
            const auto open = store.orders(true, 10).body;
            expect_true(open["open"] == 1 && open["items"][0]["damaged"] == true && open["items"][0]["unknown_orders"] == 1, "everyone sees it: " + open.dump());
            lost = open["items"][0]["order_id"];
        }
        V4Store store(folder.events);
        store.configure(folder.dir);
        expect_equal(code_of(store.accept(request_of("new"))), "ORDER_HISTORY_DAMAGED", "also after a restart");
        expect_equal(static_cast<long>(folder.kept_copies()), 1L, "damage is told once");
        expect_equal(store.release(lost, "test").status, 200L, "somebody has looked");
        expect_true(!store.accept(request_of("new")), "then it goes on");
        expect_equal(store.order(id_of("none")).status, 404L, "and unknown is unknown again");
    }
    {
        V4Store store(folder.events);
        store.configure(folder.dir);
        expect_equal(static_cast<long>(store.orders(true, 10).body["open"]), 1L, "only the one that ran: no new damage");
    }

    // Written by the version before: lines without sums. Only damage is damage.
    const json old = {{"order_id", id_of("old")}, {"n", 1}, {"state", "done"}, {"checksum", "sum of old"}, {"result", {{"status", 202}, {"body", {{"run_id", "r"}}}}},
                      {"claims", json::array()}, {"expected", json::object()}, {"created_at", "2027-01-01T00:00:00Z"}, {"finished_at", "2099-01-01T00:00:00Z"}};
    fs::remove_all(folder.dir);
    fs::create_directories(folder.dir);
    folder.write({old.dump()});
    std::ofstream(folder.orders(), std::ios::app) << "{\"order_id\":\"torn";
    {
        V4Store store(folder.events);
        store.configure(folder.dir);
        expect_equal(store.accept(request_of("old"))->status, 202L, "an old line is read");
        expect_equal(store.order(id_of("torn")).status, 404L, "a cut off end is no damage");
        expect_equal(static_cast<long>(folder.kept_copies()), 0L, "and no copy is kept for it");
    }
    fs::remove_all(folder.dir);
    fs::create_directories(folder.dir);
    std::string broken = old.dump();
    broken[broken.find("done")] = '"';
    folder.write({broken});
    {
        V4Store store(folder.events);
        store.configure(folder.dir);
        expect_equal(code_of(store.accept(request_of("old"))), "ORDER_HISTORY_DAMAGED", "a broken old line");
    }

    // The orders are there, and can't be read: nothing is done, and nothing is called empty.
    fresh();
    const fs::path aside = folder.dir / "aside";
    fs::rename(folder.orders(), aside);
    fs::create_directory(folder.orders());
    V4Store store(folder.events);
    store.configure(folder.dir);
    expect_equal(store.accept(request_of("one"))->status, 503L, "not carried out");
    for (const int status : {store.order(id_of("one")).status, store.orders(false, 10).status, store.values().status, store.value("plan").status})
        expect_equal(static_cast<long>(status), 503L, "not readable is not empty");
    fs::remove(folder.orders());
    fs::rename(aside, folder.orders());
    expect_equal(store.accept(request_of("one"))->status, 202L, "readable again, all is there");

    V4Store second(folder.events);
    second.configure(folder.dir);
    expect_true(second.values().status == 503 && second.orders(false, 10).status == 503, "a folder of another backend doesn't look empty");
}

/// The plan an order used up stays used up when only the orders got to the disk, whatever the numbers are called.
void check_used_plans(char** argv) {
    for (const bool sorted : {true, false}) {
        Folder folder(argv, "store");
        const std::string first = sorted ? "a" : "b", second = sorted ? "b" : "a";
        std::uint64_t v1 = 0, v2 = 0, v3 = 0;
        {
            V4Store store(folder.events);
            store.configure(folder.dir);
            v1 = store.put("plan", 0, "x", "").body["version"];
            // From now on state.json can't be written, orders.jsonl can.
            fs::create_directories(folder.dir / "state.json.tmp" / "in the way");
            expect_true(!store.accept(request_of(first, {{"plan", v1}})), "first");
            store.finish(id_of(first), 202, "{}");
            v2 = store.value("plan").body["version"];
            expect_true(!store.accept(request_of(second, {{"plan", v2}})), "second");
            store.finish(id_of(second), 202, "{}");
            v3 = store.value("plan").body["version"];
            expect_true(json::parse(slurp_file(folder.dir / "state.json"))["values"]["plan"]["version"] == v1, "only the orders are on the disk");
        }
        fs::remove_all(folder.dir / "state.json.tmp");
        V4Store store(folder.events);
        store.configure(folder.dir);
        expect_true(store.value("plan").body["version"] == v3, std::string("the last version holds, sorted ") + (sorted ? "alike" : "the other way"));
        for (const auto used : {v1, v2}) expect_equal(code_of(store.accept(request_of("c", {{"plan", used}}))), "PLAN_CHANGED", "a used plan");
    }
}

void check_ends(char** argv) {
    Folder folder(argv, "store");
    V4Store::Limits limits;
    limits.results = 5;
    limits.tidy_every = 10;
    limits.hung_seconds = 0;
    V4Store store(folder.events);
    store.configure(folder.dir, limits);
    const auto plan = store.put("plan", 0, "x", "").body["version"].get<std::uint64_t>();

    // An error of the backend says nothing of the effect.
    expect_true(!store.accept(request_of("error", {{"plan", plan}})), "taken");
    expect_equal(store.finish(id_of("error"), 500, R"({"error":true})"), "unclear", "5xx");
    expect_equal(code_of(store.accept(request_of("error", {{"plan", plan}}))), "ORDER_UNCLEAR", "not again");
    expect_equal(code_of(store.accept(request_of("other", {{"plan", plan}}))), "ORDER_CLAIMED", "its plan is held");
    expect_true(store.order(id_of("error")).body["result"]["status"] == 500, "its answer is kept for who looks");
    expect_equal(store.release(id_of("error"), "").status, 200L, "released");
    expect_true(!store.accept(request_of("none", {{"plan", plan}})), "the plan is free");
    expect_equal(store.finish(id_of("none"), 503, "{}", V4Store::Effect::none), "refused", "the route knows that nothing was done");
    expect_true(!store.accept(request_of("idle", {{"plan", plan}})), "the plan is still free");
    expect_equal(store.finish(id_of("idle"), 200, R"({"ok":false})", V4Store::Effect::none), "refused", "200 without an effect");

    // A route that hangs: by hand, and only on purpose. It may come to an end all the same.
    expect_true(!store.accept(request_of("hung", {{"plan", plan}})), "taken");
    expect_true(store.order(id_of("hung")).body["hung"] == true, "told");
    expect_equal(code_of(store.release(id_of("hung"), "")), "ORDER_HUNG", "not by mistake");
    expect_true(store.release(id_of("hung"), "", true).body["state"] == "released", "on purpose");
    expect_equal(store.finish(id_of("hung"), 202, R"({"run_id":"late"})"), "released", "its end doesn't undo that");
    const auto late = store.order(id_of("hung")).body;
    expect_true(late["late"] == true && late["result"]["body"]["run_id"] == "late", "but is kept: " + late.dump());
    expect_equal(code_of(store.accept(request_of("next", {{"plan", plan}}))), "PLAN_CHANGED", "and its plan is used up after all");
    {
        Folder patient(argv, "patient");
        V4Store strict(patient.events);
        strict.configure(patient.dir);
        expect_true(!strict.accept(request_of("runs")), "taken");
        expect_equal(code_of(strict.release(id_of("runs"), "", true)), "ORDER_NOT_UNCLEAR", "a route at work is not released");
    }

    // Old answers go while the backend runs, and the file doesn't grow with every change.
    for (int i = 0; i < 60; ++i) {
        const std::string name = "n" + std::to_string(i) + "-";
        const auto taken = store.accept(request_of(name));
        expect_true(!taken, name + " taken: " + (taken ? taken->body.dump() : ""));
        store.finish(id_of(name), 200, R"({"big":")" + std::string(1000, 'x') + "\"}");
    }
    expect_equal(code_of(store.accept(request_of("n0-"))), "ORDER_EXPIRED", "the number stays, the answer goes");
    expect_equal(store.accept(request_of("n59-"))->status, 200L, "a new one stays");
    expect_true(fs::file_size(folder.orders()) < 60 * 1000, "the file is tidied: " + std::to_string(fs::file_size(folder.orders())));
    for (const char* name : {"orders.jsonl", "state.json"}) {
        const auto rights = fs::status(folder.dir / name).permissions() & fs::perms::all;
        expect_true(rights == (fs::perms::owner_read | fs::perms::owner_write), std::string(name) + " is the owner's alone");
    }
}

/// Values that live for one start: made, claimed, used up, deleted.
void check_holds(char** argv) {
    Folder folder(argv, "store");
    V4Store::Limits limits;
    V4Store store(folder.events);
    store.configure(folder.dir, limits);
    const auto make = [&](const std::string& name) { return store.put(name, 0, 1, "").body["version"].get<std::uint64_t>(); };
    const auto v1 = make("hold.a");
    expect_true(!store.accept(request_of("first", {{"hold.a", v1}})), "taken");
    store.finish(id_of("first"), 202, "{}");
    const auto used = store.value("hold.a").body["version"].get<std::uint64_t>();
    expect_equal(store.put("hold.a", used, nullptr, "").status, 200L, "used up, it may go at once");
    const auto late = store.accept(request_of("late", {{"hold.a", v1}}));
    expect_true(code_of(late) == "PLAN_CHANGED" && late->body["error"]["details"]["changed"][0]["current"] == 0, "a deleted value counts as version 0");
    expect_equal(store.accept(request_of("first", {{"hold.a", v1}}))->status, 202L, "the order still tells its answer");
    const auto v2 = make("hold.a");
    expect_true(v2 > used && code_of(store.accept(request_of("late", {{"hold.a", v1}}))) == "PLAN_CHANGED", "made anew it is another one");

    // Forgotten ones don't fill the store: far more than there may be values.
    for (int i = 0; i < 450; ++i) {
        const std::string name = "hold.n" + std::to_string(i);
        const auto put = store.put(name, 0, i, "");
        expect_equal(put.status, 200L, "room for " + name);
        expect_true(!store.accept(request_of("h" + std::to_string(i) + "-", {{name, put.body["version"].get<std::uint64_t>()}})), "taken");
        store.finish(id_of("h" + std::to_string(i) + "-"), 202, "{}");
    }
    expect_true(store.value("hold.a").body["version"] == v2, "one that nobody has used yet stays");
    // One an open order holds stays, however old; an idle one goes.
    fs::remove_all(folder.dir);
    limits.idle_hold_seconds = -1;
    Folder other(argv, "other");
    V4Store quick(other.events);
    quick.configure(other.dir, limits);
    const auto held = quick.put("hold.held", 0, 1, "").body["version"].get<std::uint64_t>();
    expect_true(!quick.accept(request_of("open", {{"hold.held", held}})), "taken");
    quick.put("hold.idle", 0, 1, "");
    quick.put("holding", 0, 1, "");
    quick.put("plan", 0, 1, "");
    expect_true(quick.value("hold.held").body["version"] == held, "held by an open order");
    expect_true(quick.value("hold.idle").body["version"] == 0, "idle");
    expect_true(quick.value("holding").body["version"] > 0, "only hold.*");
}

void check_odd_bodies(char** argv) {
    BackendHarness backend(argv[1], argv[2], argv[3], argv[4]);
    backend.start();
    backend.make_file("lights/a.fit");
    const std::string lights = (backend.fixture_root() / "lights").string();
    const auto send = [&](const std::string& method, const std::string& path, const std::string& body) {
        const auto answer = backend.request(method, path, body);
        return Reply{answer.status_code, json::parse(answer.body, nullptr, false)};
    };
    const std::string deep = std::string(150000, '[') + std::string(150000, ']');
    expect_reply(send("POST", "/api/scan", "{\"order_id\":\"" + id_of("deep") + "\",\"x\":" + deep + "}"), 400, "JSON_TOO_DEEP", "a deep order");
    expect_reply(send("PUT", "/api/app/state/v4/deep", "{\"base_version\":0,\"value\":" + deep + "}"), 400, "JSON_TOO_DEEP", "a deep value");
    expect_equal(send("PUT", "/api/app/state/v4/flat", R"({"base_version":0,"value":")" + std::string(1000, '[') + "\"}").status, 200L, "brackets in a text are text");
    expect_equal(send("GET", "/api/health", "").status, 200L, "the backend is still there");

    // The key with an escape in it is the same key.
    const std::string start = "{\"order\\u005fid\":\"" + id_of("escaped") + "\",\"input_dir\":\"" + lights + "\",\"run_name\":\"escaped\"}";
    expect_true(send("POST", "/api/runs/start", start).body["replayed"] == false, "taken as an order");
    expect_true(send("POST", "/api/runs/start", start).body["replayed"] == true, "once");
    expect_equal(static_cast<long>(run_count(backend)), 1L, "one run");
    for (const std::string body : {"{\"order_id\":\"" + id_of("broken") + "\",", "[{\"order_id\":\"" + id_of("broken") + "\"}]", std::string("{order_id: 1}")})
        expect_reply(send("POST", "/api/runs/none/stop", body), 400, "ORDER_INVALID", "not carried out without its protection: " + body);

    // A stop that ended nothing is no success, and uses nothing up.
    const json version = put(backend, "plan", 0, "x").body["version"];
    const std::string run_id = send("POST", "/api/runs/start", start).body["run_id"];
    wait_until([&] { return ask(backend, "POST", "/api/runs/" + run_id + "/stop", json::object()).body["ok"] == false; }, "the run is over");
    const auto stop = ask(backend, "POST", "/api/runs/" + run_id + "/stop", json{{"order_id", id_of("stop")}, {"expected", {{"plan", version}}}, {"claims", {"plan"}}});
    expect_true(stop.status == 200 && stop.body["ok"] == false && stop.body["order_state"] == "refused", "nothing was stopped: " + stop.body.dump());
    expect_true(ask(backend, "GET", "/api/app/state/v4/plan").body["version"] == version, "the plan is not used up");

    // A route that fails in the backend: nobody knows.
    const json save = {{"order_id", id_of("save")}, {"yaml", "x: 1\n"}, {"path", (backend.fixture_root() / "lights").string()}};
    const fs::path script = backend.fixture_root() / "failing_cli.sh";
    std::ofstream(script) << "#!/bin/sh\n[ \"$1\" = save-config ] && exit 1\nexec '" << argv[2] << "' \"$@\"\n";
    fs::permissions(script, fs::perms::owner_all);
    backend.set_env("TILE_COMPILE_CLI", script.string());
    backend.restart();
    json failing = save;
    failing.erase("path");
    const auto failed = ask(backend, "POST", "/api/config/save", failing);
    expect_true(failed.status == 502 && failed.body["order_state"] == "unclear", "its effect is unknown: " + failed.body.dump());
    expect_reply(ask(backend, "POST", "/api/config/save", failing), 409, "ORDER_UNCLEAR", "never again in silence");
    for (const auto& path : {"/api/orders", "/api/config/save"}) {
        const auto answer = backend.request("POST", path, json{{"yaml", "x: 1\n"}}.dump());
        expect_true(answer.headers.find("Order-Effect") == std::string::npos, "the mark of a route stays inside");
    }
    const auto nothing = backend.request("POST", "/api/runs/" + run_id + "/stop", std::string("{}"));
    expect_true(nothing.headers.find("Order-Effect") == std::string::npos, "also without an order");
}

void check_orders(char** argv) {
    BackendHarness backend(argv[1], argv[2], argv[3], argv[4]);
    backend.set_env("FAKE_TILE_COMPILE_RUNNER_SLEEP_MS", "300");
    backend.start();
    backend.make_file("lights/a.fit");
    const std::string lights = (backend.fixture_root() / "lights").string();
    const fs::path orders = backend.runtime_dir() / "v4" / "orders.jsonl";

    // Once, however often it is sent.
    json start = {{"order_id", id_of("start")}, {"order_by", "Telefon"}, {"input_dir", lights}, {"run_name", "m31"}, {"color_mode", "OSC"}};
    const auto first = ask(backend, "POST", "/api/runs/start", start);
    expect_equal(first.status, 202L, "started: " + first.body.dump());
    expect_true(first.body["replayed"] == false && first.body["order_id"] == start["order_id"], "the answer names the order");
    auto again = ask(backend, "POST", "/api/runs/start", start);
    expect_true(again.status == 202 && again.body["replayed"] == true && again.body["job_id"] == first.body["job_id"], "the first answer again");
    expect_equal(static_cast<long>(run_count(backend)), 1L, "one run");
    auto other = start;
    other["run_name"] = "m32";
    expect_reply(ask(backend, "POST", "/api/runs/start", other), 409, "ORDER_MISMATCH", "another order under the number");
    backend.wait_for_job(first.body["job_id"]);
    backend.restart();
    again = ask(backend, "POST", "/api/runs/start", start);
    expect_true(again.status == 202 && again.body["replayed"] == true && again.body["run_dir"] == first.body["run_dir"], "also after a restart");
    const auto known = ask(backend, "GET", "/api/orders/" + id_of("start")).body;
    expect_true(known["state"] == "done" && known["by"] == "Telefon" && known["subject"]["run_name"] == "m31" && known["result"]["status"] == 202, "looked up: " + known.dump());
    expect_true(slurp_file(orders).find("color_mode") == std::string::npos, "the request itself is not kept");

    // A refusal is an answer too.
    const std::string run_id = first.body["run_id"];
    const json refused = {{"order_id", id_of("same")}, {"input_dir", lights}, {"run_id", run_id}};
    const auto no = ask(backend, "POST", "/api/runs/start", refused);
    expect_true(no.status == 409 && no.body["replayed"] == false, "the run exists already: " + no.body.dump());
    const auto no_again = ask(backend, "POST", "/api/runs/start", refused);
    expect_true(no_again.status == 409 && no_again.code() == no.code() && no_again.body["replayed"] == true, "refused again without a look");

    // Every kind of route. The route doesn't see the fields of the order.
    const json state_body = {{"order_id", id_of("ui")}, {"order_by", "x"}, {"locale", "en"}};
    expect_equal(ask(backend, "POST", "/api/app/ui-state", state_body).status, 200L, "ui-state as an order");
    expect_true(ask(backend, "GET", "/api/app/ui-state").body["state"] == json({{"locale", "en"}}), "only what belongs to the route");
    const std::vector<std::tuple<std::string, std::string, json>> kinds = {
        {"save", "/api/config/save", {{"yaml", "data:\n  color_mode: MONO\n"}}},
        {"grant", "/api/fs/grant-root", {{"path", backend.fixture_root().string()}}},
        {"scan", "/api/scan", {{"input_path", lights}}},
        {"stop", "/api/runs/" + run_id + "/stop", json::object()},
        {"resume", "/api/runs/" + run_id + "/resume", {{"from_phase", "BGE"}}},
        {"raw", "/api/tools/preprocessing/scan", {{"lights_dir", lights}}},
        {"delete", "/api/runs/" + run_id + "/delete", {{"allow_incomplete_snapshot", true}}},
    };
    for (const auto& [name, path, body] : kinds) {
        json order = body;
        order["order_id"] = id_of(name);
        const auto one = ask(backend, "POST", path, order), two = ask(backend, "POST", path, order);
        expect_true(one.status < 500 && one.status != 404 && one.body["replayed"] == false, name + ": " + one.body.dump().substr(0, 300));
        auto expected = one.body;
        expected["replayed"] = true;
        expect_true(two.status == one.status && two.body == expected, name + " again: " + two.body.dump().substr(0, 300));
    }
    expect_equal(static_cast<long>(run_count(backend)), 0L, "deleted, and the second time told the same");
    expect_true(!ask(backend, "POST", "/api/scan", json{{"input_path", lights}}).body.contains("replayed"), "without a number all is as before");

    expect_reply(ask(backend, "POST", "/api/scan", json{{"order_id", "short"}}), 400, "ORDER_INVALID", "a short number");
    expect_reply(ask(backend, "POST", "/api/scan", json{{"order_id", id_of("c")}, {"claims", {"plan"}}}), 400, "ORDER_INVALID", "a claim without a version");
    expect_reply(ask(backend, "POST", "/api/orders/" + id_of("start") + "/release", json{{"order_id", id_of("r")}}), 400, "ORDER_NOT_SUPPORTED", "no order on an order");
    expect_reply(ask(backend, "GET", "/api/orders/" + id_of("none")), 404, "ORDER_NOT_FOUND", "unknown");
    expect_reply(ask(backend, "POST", "/api/orders/" + id_of("start") + "/release", json::object()), 409, "ORDER_NOT_UNCLEAR", "nothing to release");

    // Hung up in the middle of the request: nothing happened, and the same number still works.
    const std::string body = json{{"order_id", id_of("half")}, {"input_dir", lights}, {"run_name", "half"}}.dump();
    send_and_hang_up(backend.port(), "/api/runs/start", body, body.size() / 2);
    expect_reply(ask(backend, "GET", "/api/orders/" + id_of("half")), 404, "ORDER_NOT_FOUND", "half a request");
    expect_equal(static_cast<long>(run_count(backend)), 0L, "half a request starts nothing");
    // Hung up before the answer: the answer is kept.
    send_and_hang_up(backend.port(), "/api/runs/start", body, body.size());
    wait_until([&] { return ask(backend, "GET", "/api/orders/" + id_of("half")).body.value("state", "") == "done"; }, "the order is carried out without a listener");
    expect_true(ask(backend, "POST", "/api/runs/start", json::parse(body)).body["replayed"] == true, "and told when asked again");
    expect_equal(static_cast<long>(run_count(backend)), 1L, "one run of it");

    {
        const FullDisk full(orders);
        expect_reply(ask(backend, "POST", "/api/config/save", json{{"order_id", id_of("full")}, {"yaml", "full: 1\n"}}), 503, "ORDER_NOT_RECORDED", "a full disk");
        expect_true(slurp_file(backend.config_path()).find("full") == std::string::npos, "nothing was done");
    }
    expect_equal(ask(backend, "POST", "/api/config/save", json{{"order_id", id_of("full")}, {"yaml", "full: 1\n"}}).status, 200L, "the same number, once there is room");
    backend.halt();
    std::ofstream(orders, std::ios::app) << "{\"order_id\":\"torn";
    backend.restart();
    expect_true(ask(backend, "POST", "/api/runs/start", start).body["replayed"] == true, "a torn last line spoils nothing");
}

void check_two_devices(char** argv) {
    BackendHarness backend(argv[1], argv[2], argv[3], argv[4]);
    backend.start();
    backend.make_file("lights/a.fit");
    const std::string lights = (backend.fixture_root() / "lights").string();
    const auto start = [&](const std::string& id, const json& version, const std::string& name) {
        return ask(backend, "POST", "/api/runs/start",
                   json{{"order_id", id}, {"expected", {{"plan", version}}}, {"claims", {"plan"}}, {"input_dir", lights}, {"run_name", name}});
    };
    json version = put(backend, "plan", 0, {{"input_dir", lights}}).body["version"];
    for (int round = 0; round < 5; ++round) {
        // Other names, other numbers, the same plan: as from two devices whose names differ by the clock.
        std::vector<Reply> replies(4);
        std::vector<std::thread> threads;
        for (int i = 0; i < 4; ++i)
            threads.emplace_back([&, i] { replies[i] = start(id_of("r" + std::to_string(round) + "d" + std::to_string(i)), version, "r" + std::to_string(round) + "d" + std::to_string(i)); });
        for (auto& thread : threads) thread.join();
        int started = 0;
        for (const auto& reply : replies) {
            started += reply.status == 202 ? 1 : 0;
            expect_true(reply.status == 202 || reply.code() == "ORDER_CLAIMED" || reply.code() == "PLAN_CHANGED", "the others: " + reply.body.dump());
        }
        expect_equal(static_cast<long>(started), 1L, "one of them starts");
        expect_equal(static_cast<long>(run_count(backend)), static_cast<long>(round + 1), "one run");
        const auto now = ask(backend, "GET", "/api/app/state/v4/plan").body;
        expect_true(now["version"] != version && now["value"]["input_dir"] == lights, "the plan is used up, its content stays");
        version = now["version"];
    }
    const auto old = start(id_of("old"), 1, "old");
    expect_reply(old, 409, "PLAN_CHANGED", "an old plan");
    expect_true(old.details()["changed"][0]["current"] == version, "tells the version of now");
    // Refused by the route: nothing is used up. Not by the order: the number is free.
    expect_equal(ask(backend, "POST", "/api/runs/start", json{{"order_id", id_of("bad")}, {"expected", {{"plan", version}}}, {"claims", {"plan"}}}).status, 400L, "no folder");
    expect_equal(start(id_of("old"), version, "good").status, 202L, "the plan and the number still work");
    version = ask(backend, "GET", "/api/app/state/v4/plan").body["version"];
    backend.restart();
    expect_true(ask(backend, "GET", "/api/app/state/v4/plan").body["version"] == version, "used up also after a restart");
}

void check_crash(char** argv) {
    BackendHarness backend(argv[1], argv[2], argv[3], argv[4]);
    backend.start();
    // A CLI that waits while a file is there, so that the route can be caught at work.
    const fs::path wait = backend.fixture_root() / "wait", script = backend.fixture_root() / "slow_cli.sh";
    std::ofstream(script) << "#!/bin/sh\nwhile [ \"$1\" = save-config ] && [ -e '" << wait.string() << "' ]; do sleep 0.05; done\nexec '" << argv[2] << "' \"$@\"\n";
    fs::permissions(script, fs::perms::owner_all);
    backend.set_env("TILE_COMPILE_CLI", script.string());
    backend.restart();
    const fs::path orders = backend.runtime_dir() / "v4" / "orders.jsonl";
    const json version = put(backend, "plan", 0, "x").body["version"];
    const auto save = [&](const std::string& id) {
        return json{{"order_id", id_of(id)}, {"yaml", "by: " + id + "\n"}, {"expected", {{"plan", version}}}, {"claims", {"plan"}}};
    };
    const auto send = [&](const json& order) {
        return std::thread([&backend, order] { try { ask(backend, "POST", "/api/config/save", order); } catch (const std::exception&) {} });
    };
    const auto is = [&](const std::string& id, const std::string& state) {
        wait_until([&] { return ask(backend, "GET", "/api/orders/" + id_of(id)).body.value("state", "") == state; }, id + " " + state);
    };

    std::ofstream(wait) << "";
    auto sender = send(save("crash"));
    is("crash", "running");
    expect_reply(ask(backend, "POST", "/api/config/save", save("crash")), 409, "ORDER_RUNNING", "the same again meanwhile");
    expect_reply(ask(backend, "POST", "/api/config/save", save("second")), 409, "ORDER_CLAIMED", "another device meanwhile");
    crash(backend);
    sender.join();
    fs::remove(wait);
    backend.restart();
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    const std::string config = slurp_file(backend.config_path());
    expect_reply(ask(backend, "POST", "/api/config/save", save("crash")), 409, "ORDER_UNCLEAR", "never done again in silence");
    expect_true(slurp_file(backend.config_path()) == config, "indeed not");
    expect_reply(ask(backend, "POST", "/api/config/save", save("second")), 409, "ORDER_CLAIMED", "its plan is held until somebody looked");
    const auto open = ask(backend, "GET", "/api/orders?state=open").body;
    expect_true(open["open"] == 1 && open["items"].size() == 1 && open["items"][0]["state"] == "unclear", "every device sees it: " + open.dump());
    backend.restart();
    is("crash", "unclear");
    {
        const FullDisk full(orders);
        expect_reply(ask(backend, "POST", "/api/orders/" + id_of("crash") + "/release", json{{"by", "Rechner"}}), 503, "ORDER_NOT_RECORDED", "release on a full disk");
    }
    expect_true(ask(backend, "POST", "/api/orders/" + id_of("crash") + "/release", json{{"by", "Rechner"}}).body["state"] == "released", "released");
    expect_equal(ask(backend, "POST", "/api/orders/" + id_of("crash") + "/release", json::object()).status, 200L, "twice does no harm");
    expect_reply(ask(backend, "POST", "/api/config/save", save("crash")), 409, "ORDER_RELEASED", "its number stays used");

    // The disk is full only when the route has done its work.
    std::ofstream(wait) << "";
    std::optional<FullDisk> full;
    Reply answer;
    std::thread second([&] { answer = ask(backend, "POST", "/api/config/save", save("second")); });
    is("second", "running");
    full.emplace(orders);
    fs::remove(wait);
    second.join();
    expect_equal(answer.status, 200L, "the answer comes all the same");
    full.reset();
    is("second", "done");
    backend.restart();
    is("second", "done");
    expect_true(ask(backend, "GET", "/api/app/state/v4/plan").body["version"] != version, "and its plan is used up");

    std::ofstream(wait) << "";
    json third = save("third");
    third.erase("claims");
    third.erase("expected");
    auto lost = send(third);
    is("third", "running");
    full.emplace(orders);
    fs::remove(wait);
    lost.join();
    crash(backend);
    full.reset();
    backend.restart();
    is("third", "unclear");
}

void check_events(char** argv) {
    BackendHarness backend(argv[1], argv[2], argv[3], argv[4]);
    backend.start();
    const auto features = ask(backend, "GET", "/api/app/constants").body["api_features"];
    for (const char* name : {"state_v4", "orders", "ws_ui_events", "ui_v4"})
        expect_true(std::find(features.begin(), features.end(), json(name)) != features.end(), std::string("api_features: ") + name);

    ki_test::WsClient live(backend.port(), "", "/api/ws/system?events=1"), plain(backend.port(), "", "/api/ws/system");
    auto hello = live.lies();
    expect_true(hello && (*hello)["type"] == "system_heartbeat" && hello->contains("latest_seq"), "a sign of life at once");
    const int seq = (*hello)["latest_seq"];
    auto old = plain.lies();
    expect_true(old && (*old)["type"] == "system_heartbeat" && !old->contains("latest_seq"), "as before without events=1");

    const auto version = put(backend, "plan", 0, "secret text").body["version"];
    backend.make_file("lights/a.fit");
    ask(backend, "POST", "/api/app/ui-state", json{{"order_id", id_of("event")}, {"a", 1}, {"expected", {{"plan", version}}}, {"claims", {"plan"}}});
    std::vector<std::string> seen;
    bool beat = false;
    for (int i = 0; i < 20 && !(beat && seen.size() >= 4); ++i) {
        const auto message = live.lies(7000);
        expect_true(message.has_value(), "the channel speaks");
        expect_true(message->dump().find("secret text") == std::string::npos, "events don't carry the value");
        if ((*message)["type"] == "system_heartbeat") beat = true;
        else if ((*message)["event"] == "app.state_v4.changed") seen.push_back("value");
        else if ((*message)["event"] == "order.changed") seen.push_back((*message)["payload"]["state"]);
    }
    expect_true(beat, "a sign of life while events come");
    expect_true(seen == std::vector<std::string>({"value", "running", "value", "done"}), "each change in its order: " + json(seen).dump());
    const auto next = plain.lies(7000);
    expect_true(next && (*next)["type"] == "system_heartbeat", "no events where nobody asked for them");

    const auto listed = ask(backend, "GET", "/api/app/ui-events?after_seq=" + std::to_string(seq)).body;
    expect_true(listed["items"].size() >= 4 && listed["items"][0]["event"] == "app.state_v4.changed" && listed.contains("backend_id"), "the same by asking");

    // Away for a while: what was missed comes, and what can't come is said.
    ki_test::WsClient back(backend.port(), "", "/api/ws/system?events=1&after_seq=" + std::to_string(seq));
    (void)back.lies();
    const auto missed = back.lies();
    expect_true(missed && (*missed)["type"] == "ui_event" && (*missed)["seq"] == seq + 1, "from where it was");
    ki_test::WsClient ahead(backend.port(), "", "/api/ws/system?events=1&after_seq=999999");
    (void)ahead.lies();
    const auto gap = ahead.lies();
    expect_true(gap && (*gap)["type"] == "ui_events_gap" && (*gap)["latest_seq"] == listed["latest_seq"], "a gap is told");

    const auto backend_id = (*hello)["backend_id"];
    backend.restart();
    expect_true(ask(backend, "GET", "/api/app/state/v4").body["backend_id"] != backend_id, "a restart can be told");
}

void check_files(char** argv) {
    BackendHarness backend(argv[1], argv[2], argv[3], argv[4]);
    backend.start();
    expect_reply(ask(backend, "GET", "/ui/"), 404, "UI_V4_NOT_INSTALLED", "no folder");
    const std::string old_page = backend.get("/v3/").body;
    expect_true(old_page.size() > 100 && backend.get("/").body == old_page, "then the old interface is the start page");
    backend.make_file("web_frontend_v4/index.html", "V4_INDEX");
    backend.make_file("web_frontend_v4_secret.txt", "SECRET");
    const auto expect_file = [&](const std::string& path, const std::string& type, const std::string& cache) {
        const auto answer = backend.get(path);
        expect_equal(answer.status_code, 200L, path);
        expect_true(answer.headers.find("Content-Type: " + type) != std::string::npos, path + " type: " + answer.headers);
        expect_true(answer.headers.find("Cache-Control: " + cache + "\r\n") != std::string::npos, path + " cache: " + answer.headers);
        return answer.body;
    };
    for (const char* path : {"/ui", "/ui/", "/ui/index.html", "/ui/runs/m31"})
        expect_equal(expect_file(path, "text/html", "no-store"), "V4_INDEX", path);
    const std::string forever = "public, max-age=31536000, immutable";
    for (const auto& [name, type, cache] : std::vector<std::tuple<std::string, std::string, std::string>>{
             {"app-K3J7QWER.js", "text/javascript", forever}, {"assets/app.0a1b2c3d4e.css", "text/css", forever}, {"inter-ABCDEFGH.woff2", "font/woff2", forever}, {"app-KXJTQWER.js", "text/javascript", forever}, {"app-abcdefab.js", "text/javascript", "no-cache"},
             {"core-22AA33BB.wasm", "application/wasm", forever}, {"icon.svg", "image/svg+xml", "no-cache"}, {"sw.js", "text/javascript", "no-cache"},
             {"run-overview.js", "text/javascript", "no-cache"}, {"log-20270101.json", "application/json", "no-cache"}}) {
        backend.make_file("web_frontend_v4/" + name, name);
        expect_equal(expect_file("/ui/" + name, type, cache), name, name);
    }
    expect_equal(backend.get("/").body, "V4_INDEX", "the web interface is the start page once it is there");
    expect_true(backend.get("/v3/").body == old_page && backend.get("/v3").body == old_page && backend.get("/v3/index.html").body == old_page, "the old interface is at /v3/");
    expect_reply(ask(backend, "GET", "/ui/app-GONE2345.js"), 404, "NOT_FOUND", "a missing file is not the page");
    for (const char* path : {"/ui/../web_frontend_v4_secret.txt", "/ui//etc/passwd.txt", "/ui/%2e%2e/web_frontend_v4_secret.txt"})
        expect_equal(backend.get(path).status_code, 404L, path);

    // The address of v0.7.0, as on a home screen: to the same place at /ui/, with its query.
    const auto led_to = [&](const std::string& path) {
        const int fd = socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = htons(static_cast<uint16_t>(backend.port()));
        if (connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) throw TestFailure("connect failed");
        const std::string text = "GET " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
        send(fd, text.data(), text.size(), MSG_NOSIGNAL);
        std::string got;
        char buffer[4096];
        for (ssize_t n; (n = recv(fd, buffer, sizeof(buffer), 0)) > 0;) got.append(buffer, static_cast<std::size_t>(n));
        close(fd);
        const auto at = got.find("ocation: ");
        return at == std::string::npos ? got : got.substr(at + 9, got.find("\r\n", at) - at - 9);
    };
    for (const auto& [from, to] : std::vector<std::pair<std::string, std::string>>{
             {"/v4", "/ui/"}, {"/v4/", "/ui/"}, {"/v4?step=lights", "/ui/?step=lights"}, {"/v4/?step=lights&x=%2F", "/ui/?step=lights&x=%2F"}, {"/v4/runs/m31?a=1", "/ui/runs/m31?a=1"}, {"/v4/icons/a.png", "/ui/icons/a.png"}})
        expect_equal(led_to(from), "http://127.0.0.1" + to, from);
    expect_equal(backend.get("/v4/").body, "V4_INDEX", "and it opens there");

    // A fixed address: also published plugins read labels and help here, whatever lies at /ui/.
    backend.make_file("web_frontend_v4/i18n/de.json", "{\"wrong\": 1}");
    for (const std::string language : {"de", "en"}) {
        const auto texts = backend.get("/ui/i18n/" + language + ".json");
        expect_true(texts.status_code == 200 && texts.headers.find("Content-Type: application/json") != std::string::npos, "texts: " + language);
        expect_true(texts.body == slurp_file(fs::path(argv[4]) / "web_frontend_v3" / "i18n" / (language + ".json")) && json::parse(texts.body).contains("param.data.color_mode.label"), "those of the parameters: " + language);
    }
    for (const char* path : {"/ui/i18n/none.json", "/ui/i18n/../index.html", "/ui/i18n/%2e%2e/index.html"}) expect_equal(backend.get(path).status_code, 404L, path);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "usage: " << argv[0] << " <backend> <fake-cli> <fake-runner> <repo-root>\n";
        return 2;
    }
    int failed = 0;
    for (const auto& [name, check] : std::vector<std::pair<std::string, void (*)(char**)>>{
             {"values", check_values}, {"kept results", check_kept_results}, {"damage", check_damage}, {"used plans", check_used_plans}, {"ends", check_ends}, {"holds", check_holds}, {"odd bodies", check_odd_bodies}, {"orders", check_orders}, {"two devices", check_two_devices}, {"crash", check_crash}, {"events", check_events}, {"files", check_files}}) {
        try {
            check(argv);
        } catch (const std::exception& e) {
            std::cerr << "FAIL " << name << ": " << e.what() << "\n";
            ++failed;
        }
    }
    return failed == 0 ? 0 : 1;
}
