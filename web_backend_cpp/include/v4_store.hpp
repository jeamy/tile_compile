#pragma once
// Shared values and orders of the web interface, kept on disk (docs/api/v4_state_orders_de.md).
//
// An order is one attempt to have an effect, known by a number the client has chosen. It is on disk before
// its route runs: whoever sends the number again gets the first answer, and after a crash the truth, that
// nobody knows how it ended. A number is never forgotten, so no attempt is ever made twice in silence. When the file is
// damaged, that is told, and what may be lost counts as unclear.
#include "ui_event_store.hpp"

#include <cstdint>
#include <filesystem>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

/// @brief An answer made without a route.
struct V4Answer {
    int status{200};
    nlohmann::json body;
};

/// @brief What the order fields of a request say, and what the request would do.
struct OrderRequest {
    std::string id;
    std::string by;
    std::string method;
    std::string path;      ///< without the query
    std::string checksum;  ///< of method, path with query and body
    nlohmann::json subject = nlohmann::json::object();  ///< what a person needs to look up how it ended
    std::map<std::string, std::uint64_t> expected;
    std::vector<std::string> claims;
};

class V4Store {
public:
    explicit V4Store(UiEventStore& events);
    ~V4Store();
    V4Store(const V4Store&) = delete;
    V4Store& operator=(const V4Store&) = delete;

    struct Limits {
        std::size_t results = 2000;                  ///< answers kept
        double result_seconds = 30.0 * 24 * 3600;    ///< and for how long
        double hung_seconds = 3600.0;                ///< no route works as long as this
        std::size_t tidy_every = 100;                ///< ends between two looks for old answers
        double idle_hold_seconds = 24.0 * 3600;      ///< a value "hold.*" no order has used
    };

    /// @brief Names the folder and reads what is there. Orders that were running become unclear.
    void configure(const std::filesystem::path& dir, const Limits& limits);
    void configure(const std::filesystem::path& dir) { configure(dir, Limits{}); }

    /// @brief Differs with every start of the backend.
    const std::string& backend_id() const { return _backend_id; }

    static bool valid_name(const std::string& name);
    static bool valid_order_id(const std::string& id);
    static constexpr std::size_t max_by = 80;

    V4Answer values();
    V4Answer value(const std::string& name);
    V4Answer put(const std::string& name, std::uint64_t base_version, const nlohmann::json& value, const std::string& by);

    /// @brief Writes the order down. Empty: the route may run, and finish() has to follow. Else the answer.
    std::optional<V4Answer> accept(const OrderRequest& request);
    /// @brief What a route has done. by_status: 2xx done, 5xx unknown, all others none.
    enum class Effect { by_status, none, done, unknown };
    /// @brief Notes how the route answered. `body` is what is sent again for the same number. Returns the order's state.
    std::string finish(const std::string& id, int status, const std::string& body, Effect effect = Effect::by_status);
    V4Answer orders(bool open_only, std::size_t limit);
    V4Answer order(const std::string& id);
    /// @brief Frees an unclear order, with `force` also one whose route has hung for long.
    V4Answer release(const std::string& id, const std::string& by, bool force = false);

private:
    struct Value {
        std::uint64_t version{0};
        nlohmann::json value;
        std::string by;
        std::string updated_at;
    };

    bool open_locked();
    bool load_state_locked();
    bool load_orders_locked();
    bool forget_old_results_locked();
    bool rewrite_orders_locked();
    void tidy_locked();
    std::vector<std::string> sweep_holds_locked(const std::string& except);
    std::string header_locked() const;
    const nlohmann::json* unknown_orders_locked() const;
    static V4Answer history_damaged(const nlohmann::json& order);
    nlohmann::json shown_now_locked(const nlohmann::json& order, bool with_body) const;
    bool save_state_locked();
    bool append_locked(const std::string& line);
    bool flush_pending_locked();
    std::uint64_t next_version_locked();
    void order_changed_locked(const nlohmann::json& order);
    nlohmann::json value_json_locked(const std::string& name) const;

    UiEventStore& _events;
    std::string _backend_id;
    mutable std::mutex _mutex;
    std::filesystem::path _dir;
    bool _open{false};
    int _lock_fd{-1};
    std::uint64_t _counter{0};
    std::map<std::string, Value> _values;
    bool _state_unsaved{false};
    std::map<std::string, nlohmann::json> _orders;  ///< as on disk, by number
    std::uint64_t _order_count{0};  ///< the last `n` given
    std::uint64_t _lost{0};         ///< how many `n` no order has, after damage that was told
    Limits _limits;
    std::size_t _lines{0};
    std::size_t _since_tidy{0};
    std::int64_t _tidied_at{0};
    std::vector<std::string> _pending;  ///< how orders ended, still to be written
    bool _torn_line{false};
};
