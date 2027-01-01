#include "v4_store.hpp"

#include "sha256_hex.hpp"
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
#include <set>
#include <sstream>

#ifdef _WIN32
#include <io.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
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
constexpr const char* kOrdersSchema = "v4.orders.v2";

std::string text_of(const json& value) { return value.dump(-1, ' ', false, json::error_handler_t::replace); }

V4Answer error(int status, const std::string& code, const std::string& message, json details = json::object()) {
    return {status, {{"error", {{"code", code}, {"message", message}, {"details", std::move(details)}}}}};
}

/// Writes `text` and has it on the disk when it returns true.
bool write_durably(const stdfs::path& path, const char* mode, const std::string& text) {
    std::FILE* file = std::fopen(path.string().c_str(), mode);
    if (!file) return false;
#ifndef _WIN32
    // Answers with paths in them are nobody else's to read. Some drives know no such rights.
    struct stat info {};
    if (fstat(fileno(file), &info) == 0 && S_ISREG(info.st_mode)) (void)fchmod(fileno(file), 0600);
#endif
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

// One line per order, the last one of a number counts. Each line ends with a sum over its text, and the number has one of
// its own: after damage it can be told which order the line was about. The first line says how far the numbering was.

std::string short_sum(const std::string& text) { return sha256_hex(text).substr(0, 16); }

constexpr char kSumKey[] = ",\"sum\":\"";

/// `object` as a line, its sum at the end.
std::string summed(const json& object) {
    std::string text = text_of(object);
    text.pop_back();
    return text + kSumKey + short_sum(text) + "\"}";
}

std::string line_of(const json& order) {
    json line = order;
    line["order_id_sum"] = short_sum(order["order_id"].get<std::string>());
    return summed(line);
}

enum class Sum { right, wrong, none };

Sum check_sum(const std::string& line) {
    const std::size_t key = sizeof(kSumKey) - 1, tail = key + 16 + 2;
    if (line.size() <= tail || line.compare(line.size() - tail, key, kSumKey) != 0 || line.compare(line.size() - 2, 2, "\"}") != 0) return Sum::none;
    return short_sum(line.substr(0, line.size() - tail)) == line.substr(line.size() - 18, 16) ? Sum::right : Sum::wrong;
}

/// The text after `"key":"` in a line that can't be trusted as a whole.
std::string field_in(const std::string& line, const std::string& key) {
    const std::string start = "\"" + key + "\":\"";
    const auto at = line.find(start);
    if (at == std::string::npos) return {};
    const auto end = line.find('"', at + start.size());
    return end == std::string::npos ? std::string() : line.substr(at + start.size(), end - at - start.size());
}

/// The whole file, empty if there is none; nothing if it is there and can't be read.
std::optional<std::string> read_file(const stdfs::path& path) {
    std::error_code ec;
    if (!stdfs::exists(path, ec)) return ec ? std::nullopt : std::optional<std::string>("");
    std::ifstream in(path, std::ios::binary);
    if (!in) return std::nullopt;
    std::ostringstream text;
    if (in.peek() != std::ifstream::traits_type::eof()) text << in.rdbuf();
    if (in.bad() || text.bad()) return std::nullopt;
    return text.str();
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
    out.erase("order_id_sum");
    if (!with_body && out.contains("result") && out["result"].is_object()) out["result"].erase("body");
    return out;
}

/// Seconds since the order was taken; 0 if that can't be told.
double age_of(const json& order) {
    const auto created = parse_iso_utc_seconds(order.value("created_at", std::string()));
    return created ? static_cast<double>(std::time(nullptr)) - *created : 0.0;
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

void V4Store::configure(const stdfs::path& dir, const Limits& limits) {
    std::lock_guard<std::mutex> lock(_mutex);
    _dir = dir;
    _limits = limits;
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
    // What can't be read is not empty: then nothing is answered from it, and the next request tries again.
    if (!load_state_locked() || !load_orders_locked()) {
        _values.clear();
        _orders.clear();
        _order_count = _lost = _counter = 0;
        return false;
    }
    _open = true;
    return true;
}

bool V4Store::load_state_locked() {
    const auto path = _dir / "state.json";
    const auto text = read_file(path);
    if (!text) return false;
    if (text->empty() && !stdfs::exists(path)) return true;
    const json saved = json::parse(*text, nullptr, false);
    if (!saved.is_object() || !saved.contains("values") || !saved["values"].is_object()) {
        stdfs::path aside = path;
        aside += ".damaged-" + std::to_string(std::time(nullptr));
        std::error_code ec;
        stdfs::rename(path, aside, ec);
        if (ec) return false;
        std::cerr << "[tile_compile_web_backend] " << path.string() << " can't be read; kept as " << aside.string() << std::endl;
        return true;
    }
    if (saved.contains("orders") && saved["orders"].is_number_unsigned()) _order_count = saved["orders"].get<std::uint64_t>();
    if (saved.contains("counter") && saved["counter"].is_number_unsigned()) _counter = saved["counter"].get<std::uint64_t>();
    for (const auto& [name, item] : saved["values"].items()) {
        if (!item.is_object() || !item.contains("version") || !item["version"].is_number_unsigned()) continue;
        _values[name] = {item["version"].get<std::uint64_t>(), item.value("value", json()), item.value("by", std::string()),
                         item.value("updated_at", std::string())};
        _counter = std::max(_counter, _values[name].version);
    }
    return true;
}

/// Reads the orders. A line that was cut off at the very end was never answered for: it is harmless. Any other damage may
/// hide an order that had its effect. Whose number is still certain comes back as unclear. For the others one order of the
/// backend's own stands, unclear as well: until somebody has looked, no unknown number is carried out or called unknown.
bool V4Store::load_orders_locked() {
    const auto path = _dir / "orders.jsonl";
    const auto read = read_file(path);
    if (!read) return false;
    const std::string& text = *read;
    std::uint64_t last = _order_count;  // as state.json has it
    bool all_have_sums = false, damaged = false, cut_off = false, unknown_lines = false;
    std::set<std::uint64_t> numbers;
    std::vector<std::string> broken;
    for (std::size_t at = 0, next; at < text.size(); at = next) {
        const auto end = text.find('\n', at);
        const bool whole = end != std::string::npos;
        next = whole ? end + 1 : text.size();
        std::string line = text.substr(at, (whole ? end : text.size()) - at);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        const Sum sum = check_sum(line);
        json order = sum == Sum::wrong || (sum == Sum::none && all_have_sums) ? json() : json::parse(line, nullptr, false);
        if (order.is_object() && at == 0 && order.value("schema", json()) == kOrdersSchema && sum == Sum::right) {
            all_have_sums = true;
            last = std::max(last, order.value("last", std::uint64_t{0}));
            _lost = order.value("lost", std::uint64_t{0});
            continue;
        }
        if (!order.is_object() || !order.contains("order_id") || !order["order_id"].is_string() || !valid_order_id(order["order_id"].get<std::string>())) {
            if (!whole) cut_off = true;
            else broken.push_back(line);
            continue;
        }
        order.erase("sum");
        order.erase("order_id_sum");
        const std::string id = order["order_id"].get<std::string>();
        if (!order.contains("n") || !order["n"].is_number_unsigned()) order["n"] = last + 1;
        last = std::max(last, order["n"].get<std::uint64_t>());
        numbers.insert(order["n"].get<std::uint64_t>());
        _orders[id] = std::move(order);
    }
    for (const auto& line : broken) {
        damaged = true;
        const std::string id = field_in(line, "order_id");
        if (!valid_order_id(id) || field_in(line, "order_id_sum") != short_sum(id)) {
            unknown_lines = true;
            continue;
        }
        if (_orders.count(id)) continue;  // another line of it was whole: running becomes unclear below
        json order = {{"order_id", id}, {"n", ++last}, {"state", "unclear"}, {"damaged", true}, {"claims", json::array()}, {"subject", json::object()}};
        const json hint = json::parse(line, nullptr, false);  // perhaps wrong in one place, and still of help to look it up
        for (const char* field : {"method", "path", "by", "created_at"})
            if (hint.is_object() && hint.contains(field) && hint[field].is_string()) order[field] = hint[field];
        if (hint.is_object() && hint.contains("subject") && hint["subject"].is_object()) order["subject"] = hint["subject"];
        // Its own number is a hole that is accounted for.
        ++_lost;
        numbers.insert(last);
        _orders[id] = std::move(order);
    }
    const std::uint64_t holes = last - std::min<std::uint64_t>(last, numbers.size());
    const bool missing = holes > _lost;
    _order_count = last;
    if (damaged || missing) {
        stdfs::path aside = path;
        aside += ".damaged-" + std::to_string(std::time(nullptr));
        std::error_code ec;
        if (!text.empty() && !write_durably(aside, "wb", text)) return false;
        if (unknown_lines || missing) {
            std::random_device random;
            const std::string id = "damaged-" + std::to_string(std::time(nullptr)) + "-" + std::to_string(random());
            const std::uint64_t count = std::max<std::uint64_t>(missing ? holes - _lost : 0, unknown_lines ? 1 : 0);
            _orders[id] = {{"order_id", id}, {"n", ++_order_count}, {"state", "unclear"}, {"damaged", true}, {"unknown_orders", count},
                           {"claims", json::array()}, {"created_at", utc_now_iso()},
                           {"subject", text.empty() ? json::object() : json{{"path", aside.string()}}}};
        }
        _lost = holes;
        // A plan that one of them used up must not count as unused.
        for (auto& [name, item] : _values) item.version = next_version_locked();
        if (!save_state_locked() || !rewrite_orders_locked()) {
            if (!text.empty()) stdfs::remove(aside, ec);
            return false;
        }
        std::cerr << "[tile_compile_web_backend] " << path.string() << (text.empty() ? " is gone" : " was damaged; kept as " + aside.string())
                  << ". Orders it may hide are unclear until somebody has looked and released them." << std::endl;
    }
    if (cut_off) std::cerr << "[tile_compile_web_backend] The last line of " << path.string() << " was not finished: that order was never carried out." << std::endl;
    bool consumed = false;
    for (auto& [id, order] : _orders) {
        const bool was_running = order.value("state", std::string()) == "running";
        if (was_running) order["state"] = "unclear";
        if (was_running || (is_open(order) && order.value("damaged", false))) order_changed_locked(order);
        // The values follow the orders: a version used up stays used up if only the order got to the disk. Versions only
        // grow, so the largest one counts, whatever the sequence.
        const json used = order.value("consumed", json::object());
        for (const auto& [name, version] : used.items()) {
            if (!version.is_number_unsigned()) continue;
            _counter = std::max(_counter, version.get<std::uint64_t>());
            const auto it = _values.find(name);
            if (it == _values.end() || it->second.version >= version.get<std::uint64_t>()) continue;
            it->second.version = version.get<std::uint64_t>();
            consumed = true;
        }
    }
    if (consumed) _state_unsaved = !save_state_locked();
    (void)forget_old_results_locked();
    if (!text.empty()) (void)rewrite_orders_locked();
    return true;
}

/// Of an old order only the number and what it was is kept.
bool V4Store::forget_old_results_locked() {
    bool changed = false;
    std::vector<json*> with_result;
    for (auto& [id, order] : _orders)
        if (order.contains("result") && !is_open(order)) with_result.push_back(&order);
    std::sort(with_result.begin(), with_result.end(), [](const json* a, const json* b) { return (*a)["n"] > (*b)["n"]; });
    const double now = static_cast<double>(std::time(nullptr));
    for (std::size_t i = 0; i < with_result.size(); ++i) {
        json& order = *with_result[i];
        const auto finished = parse_iso_utc_seconds(order.value("finished_at", std::string()));
        if (i < _limits.results && finished && now - *finished < _limits.result_seconds) continue;
        order.erase("result");
        order.erase("subject");
        order["expired"] = true;
        changed = true;
    }
    return changed;
}

/// Lets old results go while the backend runs, and keeps the file from growing by a line for every change.
void V4Store::tidy_locked() {
    const auto now = std::time(nullptr);
    if (++_since_tidy < _limits.tidy_every && now - _tidied_at < 24 * 3600) return;
    _since_tidy = 0;
    _tidied_at = now;
    if (forget_old_results_locked() || _lines > 2 * _orders.size() + _limits.tidy_every) (void)rewrite_orders_locked();
}

std::string V4Store::header_locked() const { return summed({{"schema", kOrdersSchema}, {"last", _order_count}, {"lost", _lost}}) + "\n"; }

bool V4Store::rewrite_orders_locked() {
    std::vector<const json*> sorted;
    for (const auto& [id, order] : _orders) sorted.push_back(&order);
    std::sort(sorted.begin(), sorted.end(), [](const json* a, const json* b) { return a->value("n", 0ULL) < b->value("n", 0ULL); });
    std::string text = header_locked();
    for (const json* order : sorted) text += line_of(*order) + "\n";
    // Not possible now: the lines stay as they are, the last one perhaps unfinished.
    if (!replace_durably(_dir / "orders.jsonl", text)) return false;
    _torn_line = false;
    _pending.clear();
    _lines = _orders.size() + 1;
    return true;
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
    return replace_durably(_dir / "state.json", text_of({{"schema", "v4.state.v1"}, {"counter", _counter}, {"orders", _order_count}, {"values", values}}));
}

/// Call it only where flush_pending_locked() has succeeded: then no unfinished line stands before.
bool V4Store::append_locked(const std::string& line) {
    const auto path = _dir / "orders.jsonl";
    std::error_code ec;
    const bool there = stdfs::exists(path, ec);
    const auto size = there ? stdfs::file_size(path, ec) : 0;
    const bool size_known = !ec;
    if (write_durably(path, "ab", (size_known && size == 0 ? header_locked() : "") + line + "\n")) {
        ++_lines;
        return true;
    }
    if (size_known) stdfs::resize_file(path, size, ec);
    _torn_line = !size_known || ec;
    return false;
}

bool V4Store::flush_pending_locked() {
    // Written anew, the file holds the pending ends as well.
    if (_torn_line && !rewrite_orders_locked()) return false;
    while (!_pending.empty()) {
        if (!append_locked(_pending.front())) return false;
        _pending.erase(_pending.begin());
    }
    if (_state_unsaved) _state_unsaved = !save_state_locked();
    return true;
}

/// The order that stands for lost ones, while nobody has looked.
const json* V4Store::unknown_orders_locked() const {
    for (const auto& [id, order] : _orders)
        if (order.contains("unknown_orders") && is_open(order)) return &order;
    return nullptr;
}

V4Answer V4Store::history_damaged(const json& order) {
    return error(503, "ORDER_HISTORY_DAMAGED",
                 "the list of orders was damaged, and this number isn't in what is left: it may have had its effect. Nothing was done; look, then release the order named here",
                 {{"order", shown(order, false)}});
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

V4Answer V4Store::values() {
    std::lock_guard<std::mutex> lock(_mutex);
    if (!open_locked()) return error(503, "STATE_UNAVAILABLE", "the shared values can't be read now");
    json out = json::object();
    for (const auto& [name, item] : _values) out[name] = value_json_locked(name);
    return {200, {{"values", out}, {"latest_seq", _events.latest_seq()}, {"backend_id", _backend_id}}};
}

V4Answer V4Store::value(const std::string& name) {
    std::lock_guard<std::mutex> lock(_mutex);
    if (!open_locked()) return error(503, "STATE_UNAVAILABLE", "the shared values can't be read now");
    return {200, value_json_locked(name)};
}

/// Lets go of the short-lived values "hold.*" that nobody can use any more: those an order has used up, and after a day
/// those no open order names. Their versions never come back, so an old request still finds the plan changed.
std::vector<std::string> V4Store::sweep_holds_locked(const std::string& except) {
    std::vector<std::string> gone;
    const auto is_hold = [](const std::string& name) { return name.rfind("hold.", 0) == 0; };
    if (std::none_of(_values.begin(), _values.end(), [&](const auto& item) { return is_hold(item.first); })) return gone;
    std::map<std::string, std::uint64_t> used;
    std::set<std::string> held;
    for (const auto& [id, order] : _orders) {
        if (is_open(order))
            for (const auto& claim : order.value("claims", json::array())) held.insert(claim.get<std::string>());
        if (!order.contains("consumed")) continue;
        for (const auto& [name, version] : order["consumed"].items())
            if (version.is_number_unsigned()) used[name] = std::max(used[name], version.get<std::uint64_t>());
    }
    const double now = static_cast<double>(std::time(nullptr));
    for (auto it = _values.begin(); it != _values.end();) {
        const auto& [name, item] = *it;
        const auto use = used.find(name);
        const bool used_up = use != used.end() && use->second == item.version;
        const auto written = parse_iso_utc_seconds(item.updated_at);
        if (!is_hold(name) || name == except || held.count(name) || !(used_up || (written && now - *written > _limits.idle_hold_seconds))) {
            ++it;
            continue;
        }
        gone.push_back(name);
        it = _values.erase(it);
    }
    return gone;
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
    const auto before = _values;
    const auto counter = _counter;
    const auto swept = sweep_holds_locked(name);
    if (!value.is_null()) {
        std::size_t total = bytes;
        for (const auto& [other, item] : _values)
            if (other != name) total += text_of(item.value).size();
        const bool too_many = it == _values.end() && _values.size() >= kMaxValues;
        if (total > kMaxStateBytes || too_many) {
            _values = before;
            return too_many ? error(413, "STATE_TOO_LARGE", "too many values", {{"limit", kMaxValues}})
                            : error(413, "STATE_TOO_LARGE", "all values together are too large", {{"limit", kMaxStateBytes}});
        }
    }
    const std::uint64_t next = next_version_locked();
    if (value.is_null()) _values.erase(name);
    else _values[name] = {next, value, by, utc_now_iso()};
    if (!save_state_locked()) {
        _values = before;
        _counter = counter;
        return refused();
    }
    _state_unsaved = false;
    for (const auto& gone : swept) _events.push("app.state_v4.changed", "app.state_v4", {{"name", gone}, {"version", 0}, {"by", ""}});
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
        if (state == "unclear") return order_error("ORDER_UNCLEAR", "nobody knows whether this order had its effect; look, then release it", known);
        if (state == "released") return order_error("ORDER_RELEASED", "the order was looked up and released; a new attempt needs a new number", known);
        if (!known.contains("result")) return order_error("ORDER_EXPIRED", "the result of this order is no longer kept", known);
        const json& result = known["result"];
        json body = result.value("body", json());
        if (!body.is_object()) body = body.is_null() ? json::object() : json{{"body", body}};
        if (result.value("omitted", false)) body["omitted"] = true;
        body["order_id"] = request.id;
        body["order_state"] = state;
        body["replayed"] = true;
        return V4Answer{result.value("status", 200), body};
    }
    if (const json* lost = unknown_orders_locked()) return history_damaged(*lost);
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
    if (!flush_pending_locked() || !append_locked(line_of(order))) return not_recorded();
    ++_order_count;
    order_changed_locked(order);
    _orders[request.id] = std::move(order);
    return std::nullopt;
}

std::string V4Store::finish(const std::string& id, int status, const std::string& body, Effect effect) {
    std::lock_guard<std::mutex> lock(_mutex);
    const auto it = _orders.find(id);
    if (it == _orders.end()) return {};
    json& order = it->second;
    // An error of the backend may come after the effect, or in the middle of it.
    if (effect == Effect::by_status) effect = status >= 500 ? Effect::unknown : status >= 200 && status < 300 ? Effect::done : Effect::none;
    const bool done = effect == Effect::done;
    // Released meanwhile, as it hung: that stays, and how it ended is kept beside it.
    if (order["state"] == "released") order["late"] = true;
    else order["state"] = done ? "done" : effect == Effect::none ? "refused" : "unclear";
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
    _pending.push_back(line_of(order));
    if (!flush_pending_locked())
        std::cerr << "[tile_compile_web_backend] The end of order " << id << " could not be written yet; if the backend ends before, it counts as unclear." << std::endl;
    for (const auto& name : used)
        _events.push("app.state_v4.changed", "app.state_v4", {{"name", name}, {"version", _values[name].version}, {"by", order.value("by", std::string())}});
    order_changed_locked(order);
    const std::string state = order["state"];
    tidy_locked();
    return state;
}

V4Answer V4Store::orders(bool open_only, std::size_t limit) {
    std::lock_guard<std::mutex> lock(_mutex);
    if (!open_locked()) return error(503, "ORDER_NOT_RECORDED", "the orders can't be read now");
    (void)flush_pending_locked();
    std::vector<const json*> found;
    std::size_t open = 0;
    for (const auto& [id, order] : _orders) {
        if (is_open(order)) ++open;
        else if (open_only) continue;
        found.push_back(&order);
    }
    std::sort(found.begin(), found.end(), [](const json* a, const json* b) { return a->value("n", 0ULL) > b->value("n", 0ULL); });
    json items = json::array();
    for (std::size_t i = 0; i < found.size() && i < limit; ++i) items.push_back(shown_now_locked(*found[i], false));
    return {200, {{"items", items}, {"open", open}}};
}

V4Answer V4Store::order(const std::string& id) {
    std::lock_guard<std::mutex> lock(_mutex);
    if (!open_locked()) return error(503, "ORDER_NOT_RECORDED", "the orders can't be read now");
    (void)flush_pending_locked();
    const auto it = _orders.find(id);
    if (it == _orders.end()) {
        const json* lost = unknown_orders_locked();
        return lost ? history_damaged(*lost) : error(404, "ORDER_NOT_FOUND", "no order has this number");
    }
    return {200, shown_now_locked(it->second, true)};
}

/// The order as shown(), and whether its route has worked for so long that it probably hangs.
json V4Store::shown_now_locked(const json& order, bool with_body) const {
    json out = shown(order, with_body);
    if (order["state"] == "running" && age_of(order) >= _limits.hung_seconds) out["hung"] = true;
    return out;
}

V4Answer V4Store::release(const std::string& id, const std::string& by, bool force) {
    std::lock_guard<std::mutex> lock(_mutex);
    const auto not_recorded = [] { return error(503, "ORDER_NOT_RECORDED", "the release could not be written to the disk"); };
    if (!open_locked()) return not_recorded();
    const auto it = _orders.find(id);
    if (it == _orders.end()) return error(404, "ORDER_NOT_FOUND", "no order has this number");
    const std::string state = it->second.value("state", std::string());
    if (state == "released") return {200, shown(it->second, true)};
    const bool hung = state == "running" && age_of(it->second) >= _limits.hung_seconds;
    if (state != "unclear" && !hung) return order_error("ORDER_NOT_UNCLEAR", "only an unclear order is released", it->second);
    if (hung && !force)
        return order_error("ORDER_HUNG", "its route still works, or hangs: it may have its effect even later. Look first; force releases it all the same", it->second);
    json released = it->second;
    released["state"] = "released";
    released["released_by"] = by;
    if (hung) released["hung"] = true;
    released["finished_at"] = utc_now_iso();
    if (!flush_pending_locked() || !append_locked(line_of(released))) return not_recorded();
    it->second = std::move(released);
    order_changed_locked(it->second);
    return {200, shown(it->second, true)};
}
