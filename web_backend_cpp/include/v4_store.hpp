#pragma once
// Shared values and orders of web v4, kept on disk (docs/api/v4_state_orders_de.md).
//
// An order is one attempt to have an effect, known by a number the client has chosen. It is on disk before
// its route runs: whoever sends the number again gets the first answer, and after a crash the truth, that
// nobody knows how it ended. A number is never forgotten, so no attempt is ever made twice in silence.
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

    /// @brief Names the folder and reads what is there. Orders that were running become unclear.
    void configure(const std::filesystem::path& dir);

    /// @brief Differs with every start of the backend.
    const std::string& backend_id() const { return _backend_id; }

    static bool valid_name(const std::string& name);
    static bool valid_order_id(const std::string& id);
    static constexpr std::size_t max_by = 80;

    nlohmann::json values() const;
    nlohmann::json value(const std::string& name) const;
    V4Answer put(const std::string& name, std::uint64_t base_version, const nlohmann::json& value, const std::string& by);

    /// @brief Writes the order down. Empty: the route may run, and finish() has to follow. Else the answer.
    std::optional<V4Answer> accept(const OrderRequest& request);
    /// @brief Notes how the route answered. `body` is what is sent again for the same number.
    void finish(const std::string& id, int status, const std::string& body);
    V4Answer orders(bool open_only, std::size_t limit);
    V4Answer order(const std::string& id);
    V4Answer release(const std::string& id, const std::string& by);

private:
    struct Value {
        std::uint64_t version{0};
        nlohmann::json value;
        std::string by;
        std::string updated_at;
    };

    bool open_locked();
    void load_state_locked();
    void load_orders_locked();
    void forget_old_results_locked();
    void rewrite_orders_locked();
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
    std::uint64_t _order_count{0};
    std::vector<std::string> _pending;  ///< how orders ended, still to be written
    bool _torn_line{false};
};
