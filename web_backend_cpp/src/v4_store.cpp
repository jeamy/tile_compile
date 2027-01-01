#include "v4_store.hpp"

#include "time_utils.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <iostream>
#include <iterator>
#include <random>

#ifdef _WIN32
#include <io.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

using json = nlohmann::json;
namespace stdfs = std::filesystem;

namespace {

constexpr std::size_t kMaxValueBytes = 256 * 1024;
constexpr std::size_t kMaxStateBytes = 4 * 1024 * 1024;
constexpr std::size_t kMaxValues = 200;
constexpr std::size_t kMaxResultBytes = 64 * 1024;
constexpr std::size_t kMaxFieldBytes = 4 * 1024;  ///< of a result that is too large as a whole
constexpr std::size_t kMaxResults = 2000;
constexpr double kResultSeconds = 30.0 * 24 * 3600;

std::string text_of(const json& value) { return value.dump(-1, ' ', false, json::error_handler_t::replace); }

V4Answer error(int status, const std::string& code, const std::string& message, json details = json::object()) {
    return {status, {{"error", {{"code", code}, {"message", message}, {"details", std::move(details)}}}}};
}

/// Writes `text` and has it on the disk when it returns true.
bool write_durably(const stdfs::path& path, const char* mode, const std::string& text) {
    std::FILE* file = std::fopen(path.string().c_str(), mode);
    if (!file) return false;
    bool ok = std::fwrite(text.data(), 1, text.size(), file) == text.size() && std::fflush(file) == 0;
#ifdef _WIN32
    ok = ok && _commit(_fileno(file)) == 0;
#else
    ok = ok && fsync(fileno(file)) == 0;
#endif
    return std::fclose(file) == 0 && ok;
}

/// Replaces `path` whole, or leaves it as it was.
bool replace_durably(const stdfs::path& path, const std::string& text) {
    stdfs::path temp = path;
    temp += ".tmp";
    std::error_code ec;
    if (!write_durably(temp, "wb", text)) {
        stdfs::remove(temp, ec);
        return false;
    }
    stdfs::rename(temp, path, ec);
    if (ec) {
        std::error_code ignored;
        stdfs::remove(temp, ignored);
        return false;
    }
#ifndef _WIN32
    const int dir = ::open(path.parent_path().c_str(), O_RDONLY | O_CLOEXEC);
    if (dir >= 0) {
        (void)fsync(dir);
        ::close(dir);
    }
#endif
    return true;
}

bool is_open(const json& order) {
    const std::string state = order.value("state", std::string());
    return state == "running" || state == "unclear";
}

/// The order as clients see it, in a list or an error without the body of its result.
json shown(const json& order, bool with_body) {
    json out = order;
    out.erase("n");
    out.erase("checksum");
    out.erase("consumed");
    out.erase("expected");
    if (!with_body && out.contains("result") && out["result"].is_object()) out["result"].erase("body");
    return out;
}

V4Answer order_error(const std::string& code, const std::string& message, const json& order) {
    return error(409, code, message, {{"order", shown(order, false)}});
}

}  // namespace

V4Store::V4Store(UiEventStore& events) : _events(events) {
    std::random_device random;
    static constexpr char digits[] = "0123456789abcdef";
    for (int i = 0; i < 16; ++i) _backend_id += digits[random() & 15];
}

V4Store::~V4Store() {
#ifndef _WIN32
    if (_lock_fd >= 0) ::close(_lock_fd);
#endif
}

bool V4Store::valid_name(const std::string& name) {
    if (name.empty() || name.size() > 64 || name[0] < 'a' || name[0] > 'z') return false;
    return std::all_of(name.begin(), name.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '-';
    });
}

bool V4Store::valid_order_id(const std::string& id) {
    return id.size() >= 16 && id.size() <= 64 && std::all_of(id.begin(), id.end(), [](unsigned char c) {
        return c < 0x80 && (std::isalnum(c) || c == '_' || c == '-');
    });
}

void V4Store::configure(const stdfs::path& dir) {
    std::lock_guard<std::mutex> lock(_mutex);
    _dir = dir;
    if (!open_locked())
        std::cerr << "[tile_compile_web_backend] " << dir.string()
                  << " can't be used now, or another backend uses it: shared values and orders are refused until it can." << std::endl;
}

/// Reads the folder once it is ours. Two backends on one folder would forget each other's orders.
bool V4Store::open_locked() {
    if (_open) return true;
    if (_dir.empty()) return false;
    std::error_code ec;
    stdfs::create_directories(_dir, ec);
    if (ec) return false;
#ifndef _WIN32
    if (_lock_fd < 0) _lock_fd = ::open((_dir / "lock").c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    if (_lock_fd < 0) return false;
    // Some network drives know no locks: then it is as without.
    if (flock(_lock_fd, LOCK_EX | LOCK_NB) != 0 && errno == EWOULDBLOCK) return false;
#endif
    load_state_locked();
    load_orders_locked();
    _open = true;
    return true;
}

void V4Store::load_state_locked() {
    const auto path = _dir / "state.json";
    std::error_code ec;
    if (!stdfs::exists(path, ec)) return;
    std::ifstream in(path, std::ios::binary);
    const json saved = json::parse(in, nullptr, false);
    if (!saved.is_object() || !saved.contains("values") || !saved["values"].is_object()) {
        stdfs::path aside = path;
        aside += ".damaged-" + std::to_string(std::time(nullptr));
        stdfs::rename(path, aside, ec);
        std::cerr << "[tile_compile_web_backend] " << path.string() << " can't be read; kept as " << aside.string() << std::endl;
        return;
    }
    if (saved.contains("counter") && saved["counter"].is_number_unsigned()) _counter = saved["counter"].get<std::uint64_t>();
    for (const auto& [name, item] : saved["values"].items()) {
        if (!item.is_object() || !item.contains("version") || !item["version"].is_number_unsigned()) continue;
        _values[name] = {item["version"].get<std::uint64_t>(), item.value("value", json()), item.value("by", std::string()),
                         item.value("updated_at", std::string())};
        _counter = std::max(_counter, _values[name].version);
    }
}

void V4Store::load_orders_locked() {
    std::ifstream in(_dir / "orders.jsonl", std::ios::binary);
    std::size_t unreadable = 0;
    for (std::string line; std::getline(in, line);) {
        if (line.empty()) continue;
        json order = json::parse(line, nullptr, false);
        if (!order.is_object() || !order.contains("order_id") || !order["order_id"].is_string()) {
            ++unreadable;
            continue;
        }
        if (order.contains("n") && order["n"].is_number_unsigned())
            _order_count = std::max(_order_count, order["n"].get<std::uint64_t>());
        const std::string id = order["order_id"].get<std::string>();
        _orders[id] = std::move(order);
    }
    in.close();
    if (unreadable > 0)
        std::cerr << "[tile_compile_web_backend] " << unreadable << " unfinished line(s) in " << (_dir / "orders.jsonl").string() << std::endl;
    bool consumed = false;
    for (auto& [id, order] : _orders) {
        if (order.value("state", std::string()) == "running") {
            order["state"] = "unclear";
            order_changed_locked(order);
        }
        // The values follow the orders: a version used up stays used up if only the order got to the disk.
        const json used = order.value("consumed", json::object());
        for (const auto& [name, version] : used.items()) {
            const auto it = _values.find(name);
            if (!version.is_number_unsigned()) continue;
            _counter = std::max(_counter, version.get<std::uint64_t>());
            const auto before = order.value("expected", json::object()).value(name, std::uint64_t{0});
            if (it == _values.end() || it->second.version != before) continue;
            it->second.version = version.get<std::uint64_t>();
            consumed = true;
        }
    }
    if (consumed) _state_unsaved = !save_state_locked();
    forget_old_results_locked();
    if (!_orders.empty() || unreadable > 0) rewrite_orders_locked();
}

/// Of an old order only the number and what it was is kept.
void V4Store::forget_old_results_locked() {
    std::vector<json*> with_result;
    for (auto& [id, order] : _orders)
        if (order.contains("result")) with_result.push_back(&order);
    std::sort(with_result.begin(), with_result.end(), [](const json* a, const json* b) { return (*a)["n"] > (*b)["n"]; });
    const double now = static_cast<double>(std::time(nullptr));
    for (std::size_t i = 0; i < with_result.size(); ++i) {
        json& order = *with_result[i];
        const auto finished = parse_iso_utc_seconds(order.value("finished_at", std::string()));
        if (i < kMaxResults && finished && now - *finished < kResultSeconds) continue;
        order.erase("result");
        order.erase("subject");
        order["expired"] = true;
    }
}

void V4Store::rewrite_orders_locked() {
    std::vector<const json*> sorted;
    for (const auto& [id, order] : _orders) sorted.push_back(&order);
    std::sort(sorted.begin(), sorted.end(), [](const json* a, const json* b) { return a->value("n", 0ULL) < b->value("n", 0ULL); });
    std::string text;
    for (const json* order : sorted) text += text_of(*order) + "\n";
    // Not possible now: the lines stay as they are, the last one perhaps unfinished.
    _torn_line = !replace_durably(_dir / "orders.jsonl", text);
}

std::uint64_t V4Store::next_version_locked() {
    // From the clock, so that versions also grow after the file was lost.
    const auto now = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    _counter = std::max(_counter + 1, static_cast<std::uint64_t>(now));
    return _counter;
}

bool V4Store::save_state_locked() {
    json values = json::object();
    for (const auto& [name, item] : _values)
        values[name] = {{"version", item.version}, {"value", item.value}, {"by", item.by}, {"updated_at", item.updated_at}};
    return replace_durably(_dir / "state.json", text_of({{"schema", "v4.state.v1"}, {"counter", _counter}, {"values", values}}));
}

bool V4Store::append_locked(const std::string& line) {
    const auto path = _dir / "orders.jsonl";
    std::error_code ec;
    const bool there = stdfs::exists(path, ec);
    const auto size = there ? stdfs::file_size(path, ec) : 0;
    const bool size_known = !ec;
    if (write_durably(path, "ab", (_torn_line ? "\n" : "") + line + "\n")) {
        _torn_line = false;
        return true;
    }
    _torn_line = true;
    if (size_known) stdfs::resize_file(path, size, ec);
    return false;
}

bool V4Store::flush_pending_locked() {
    while (!_pending.empty()) {
        if (!append_locked(_pending.front())) return false;
        _pending.erase(_pending.begin());
    }
    if (_state_unsaved) _state_unsaved = !save_state_locked();
    return true;
}

void V4Store::order_changed_locked(const json& order) {
    _events.push("order.changed", "orders",
                 {{"order_id", order["order_id"]}, {"state", order["state"]}, {"path", order.value("path", std::string())}, {"by", order.value("by", std::string())}});
}

json V4Store::value_json_locked(const std::string& name) const {
    const auto it = _values.find(name);
    const Value value = it == _values.end() ? Value{} : it->second;
    return {{"name", name}, {"version", value.version}, {"value", value.value}, {"by", value.by},
            {"updated_at", value.updated_at.empty() ? json() : json(value.updated_at)}};
}

json V4Store::values() const {
    std::lock_guard<std::mutex> lock(_mutex);
    json out = json::object();
    for (const auto& [name, item] : _values) out[name] = value_json_locked(name);
    return {{"values", out}, {"latest_seq", _events.latest_seq()}, {"backend_id", _backend_id}};
}

json V4Store::value(const std::string& name) const {
    std::lock_guard<std::mutex> lock(_mutex);
    return value_json_locked(name);
}

V4Answer V4Store::put(const std::string& name, std::uint64_t base_version, const json& value, const std::string& by) {
    const std::size_t bytes = text_of(value).size();
    if (bytes > kMaxValueBytes)
        return error(413, "STATE_TOO_LARGE", "the value is too large", {{"limit", kMaxValueBytes}});
    std::lock_guard<std::mutex> lock(_mutex);
    const auto refused = [] { return error(503, "STATE_NOT_SAVED", "the value could not be written to the disk; the former one stays"); };
    if (!open_locked()) return refused();
    const auto it = _values.find(name);
    const std::uint64_t version = it == _values.end() ? 0 : it->second.version;
    if (it == _values.end() ? value.is_null() : it->second.value == value) {
        json same = value_json_locked(name);
        same["unchanged"] = true;
        return {200, same};
    }
    if (version != base_version)
        return error(409, "STATE_CONFLICT", "the value has changed since", {{"current", value_json_locked(name)}});
    if (!value.is_null()) {
        std::size_t total = bytes;
        for (const auto& [other, item] : _values)
            if (other != name) total += text_of(item.value).size();
        if (total > kMaxStateBytes) return error(413, "STATE_TOO_LARGE", "all values together are too large", {{"limit", kMaxStateBytes}});
        if (it == _values.end() && _values.size() >= kMaxValues) return error(413, "STATE_TOO_LARGE", "too many values", {{"limit", kMaxValues}});
    }
    const auto before = _values;
    const auto counter = _counter;
    const std::uint64_t next = next_version_locked();
    if (value.is_null()) _values.erase(name);
    else _values[name] = {next, value, by, utc_now_iso()};
    if (!save_state_locked()) {
        _values = before;
        _counter = counter;
        return refused();
    }
    _state_unsaved = false;
    json now = value_json_locked(name);
    now["unchanged"] = false;
    _events.push("app.state_v4.changed", "app.state_v4", {{"name", name}, {"version", now["version"]}, {"by", by}});
    return {200, now};
}

std::optional<V4Answer> V4Store::accept(const OrderRequest& request) {
    std::lock_guard<std::mutex> lock(_mutex);
    const auto not_recorded = [] { return error(503, "ORDER_NOT_RECORDED", "the order could not be written to the disk; nothing was done"); };
    if (!open_locked()) return not_recorded();
    if (const auto it = _orders.find(request.id); it != _orders.end()) {
        const json& known = it->second;
        if (known.value("checksum", std::string()) != request.checksum)
            return order_error("ORDER_MISMATCH", "this number belongs to another order", known);
        const std::string state = known.value("state", std::string());
        if (state == "running") return order_error("ORDER_RUNNING", "the order is being carried out", known);
        if (state == "unclear") return order_error("ORDER_UNCLEAR", "the backend ended while it carried out this order; look whether it had an effect", known);
        if (state == "released") return order_error("ORDER_RELEASED", "the order was looked up and released; a new attempt needs a new number", known);
        if (!known.contains("result")) return order_error("ORDER_EXPIRED", "the result of this order is no longer kept", known);
        const json& result = known["result"];
        json body = result.value("body", json());
        if (!body.is_object()) body = body.is_null() ? json::object() : json{{"body", body}};
        if (result.value("omitted", false)) body["omitted"] = true;
        body["order_id"] = request.id;
        body["replayed"] = true;
        return V4Answer{result.value("status", 200), body};
    }
    json changed = json::array();
    for (const auto& [name, version] : request.expected) {
        const auto it = _values.find(name);
        const std::uint64_t current = it == _values.end() ? 0 : it->second.version;
        if (current != version) changed.push_back({{"name", name}, {"expected", version}, {"current", current}});
    }
    // First who holds it: while an order is open, its versions still are the expected ones.
    for (const auto& claim : request.claims)
        for (const auto& [id, other] : _orders) {
            if (!is_open(other)) continue;
            const json claims = other.value("claims", json::array());
            if (std::find(claims.begin(), claims.end(), json(claim)) != claims.end())
                return order_error("ORDER_CLAIMED", "another open order uses " + claim, other);
        }
    if (!changed.empty()) return error(409, "PLAN_CHANGED", "what the order was based on has changed", {{"changed", changed}});

    json order = {{"order_id", request.id}, {"n", _order_count + 1}, {"state", "running"}, {"method", request.method}, {"path", request.path},
                  {"by", request.by}, {"subject", request.subject}, {"claims", request.claims}, {"expected", request.expected},
                  {"checksum", request.checksum}, {"created_at", utc_now_iso()}};
    if (!flush_pending_locked() || !append_locked(text_of(order))) return not_recorded();
    ++_order_count;
    order_changed_locked(order);
    _orders[request.id] = std::move(order);
    return std::nullopt;
}

void V4Store::finish(const std::string& id, int status, const std::string& body) {
    std::lock_guard<std::mutex> lock(_mutex);
    const auto it = _orders.find(id);
    if (it == _orders.end()) return;
    json& order = it->second;
    const bool done = status >= 200 && status < 300;
    order["state"] = done ? "done" : "refused";
    order["finished_at"] = utc_now_iso();
    json result = {{"status", status}};
    json parsed = json::parse(body, nullptr, false);
    if (body.size() > kMaxResultBytes) {
        result["omitted"] = true;
        // A picture in the answer is long; what was made, as the number of a session, is short.
        if (parsed.is_object()) {
            for (auto field = parsed.begin(); field != parsed.end();)
                field = text_of(field.value()).size() > kMaxFieldBytes ? parsed.erase(field) : std::next(field);
            if (text_of(parsed).size() <= kMaxResultBytes) result["body"] = std::move(parsed);
        }
    } else if (!parsed.is_discarded()) {
        result["body"] = std::move(parsed);
    } else if (!body.empty()) {
        result["omitted"] = true;
    }
    order["result"] = std::move(result);
    std::vector<std::string> used;
    if (done) {
        json consumed = json::object();
        for (const auto& claim : order["claims"]) {
            const std::string name = claim.get<std::string>();
            const auto value = _values.find(name);
            // Written anew meanwhile: then that is another plan, and not used up.
            if (value == _values.end() || value->second.version != order["expected"].value(name, std::uint64_t{0})) continue;
            value->second.version = next_version_locked();
            consumed[name] = value->second.version;
            used.push_back(name);
        }
        if (!used.empty()) {
            order["consumed"] = std::move(consumed);
            _state_unsaved = true;
        }
    }
    _pending.push_back(text_of(order));
    if (!flush_pending_locked())
        std::cerr << "[tile_compile_web_backend] The end of order " << id << " could not be written yet; if the backend ends before, it counts as unclear." << std::endl;
    for (const auto& name : used)
        _events.push("app.state_v4.changed", "app.state_v4", {{"name", name}, {"version", _values[name].version}, {"by", order.value("by", std::string())}});
    order_changed_locked(order);
}

V4Answer V4Store::orders(bool open_only, std::size_t limit) {
    std::lock_guard<std::mutex> lock(_mutex);
    if (open_locked()) (void)flush_pending_locked();
    std::vector<const json*> found;
    std::size_t open = 0;
    for (const auto& [id, order] : _orders) {
        if (is_open(order)) ++open;
        else if (open_only) continue;
        found.push_back(&order);
    }
    std::sort(found.begin(), found.end(), [](const json* a, const json* b) { return a->value("n", 0ULL) > b->value("n", 0ULL); });
    json items = json::array();
    for (std::size_t i = 0; i < found.size() && i < limit; ++i) items.push_back(shown(*found[i], false));
    return {200, {{"items", items}, {"open", open}}};
}

V4Answer V4Store::order(const std::string& id) {
    std::lock_guard<std::mutex> lock(_mutex);
    if (!open_locked()) return error(503, "ORDER_NOT_RECORDED", "the orders can't be read now");
    (void)flush_pending_locked();
    const auto it = _orders.find(id);
    if (it == _orders.end()) return error(404, "ORDER_NOT_FOUND", "no order has this number");
    return {200, shown(it->second, true)};
}

V4Answer V4Store::release(const std::string& id, const std::string& by) {
    std::lock_guard<std::mutex> lock(_mutex);
    const auto not_recorded = [] { return error(503, "ORDER_NOT_RECORDED", "the release could not be written to the disk"); };
    if (!open_locked()) return not_recorded();
    const auto it = _orders.find(id);
    if (it == _orders.end()) return error(404, "ORDER_NOT_FOUND", "no order has this number");
    const std::string state = it->second.value("state", std::string());
    if (state == "released") return {200, shown(it->second, true)};
    if (state != "unclear") return order_error("ORDER_NOT_UNCLEAR", "only an unclear order is released", it->second);
    json released = it->second;
    released["state"] = "released";
    released["released_by"] = by;
    released["finished_at"] = utc_now_iso();
    if (!flush_pending_locked() || !append_locked(text_of(released))) return not_recorded();
    it->second = std::move(released);
    order_changed_locked(it->second);
    return {200, shown(it->second, true)};
}
