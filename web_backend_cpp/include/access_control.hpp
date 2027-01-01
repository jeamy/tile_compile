#pragma once
// Who is asking: the own computer, a paired device, or a stranger (docs/api/v4_access_de.md).
//
// The backend has no accounts. Who sits at the computer may everything; a phone or tablet has to be paired
// there first, and a page or program from elsewhere gets nothing. That a request comes from the own computer
// is therefore judged narrowly: in doubt it doesn't.
#include "access_table.hpp"
#include "v4_store.hpp"

#include <chrono>
#include <ctime>
#include <filesystem>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace access_control {

struct Settings {
    std::string bind_host;    ///< where the backend listens
    int port{0};
    bool network{false};      ///< TILE_COMPILE_NETWORK
    bool proxy{false};        ///< TILE_COMPILE_PROXY: a proxy on this machine passes requests on
    bool container{false};
    std::optional<std::string> docker_bind;  ///< where Docker publishes the port, if told
    int public_port{0};       ///< the published port
    std::string public_addresses;
    std::filesystem::path dir;
    std::chrono::milliseconds code_time{std::chrono::minutes(5)};

    static Settings from_env(const std::string& bind_host, int port, const std::filesystem::path& runtime_dir);
    /// Why the backend must not start like this; empty if it may.
    std::string refusal() const;
    /// True where nothing in a request tells the own computer from others: it has to show the owner's key.
    bool needs_owner_key() const { return network && (proxy || container); }
};

/// What counts of a request. Missing headers are empty.
struct Request {
    std::string peer;  ///< the address at the other end; empty only for calls from inside the backend
    std::string host;
    std::string cookie;
    std::string authorization;
    bool forwarded{false};  ///< any header that proxies add
    bool http_1_0{false};
    bool https{false};      ///< the page was loaded over TLS
    bool mcp{false};        ///< asks /mcp, whose clients have a token of their own
};

struct Caller {
    Level level{Level::everyone};
    std::string device_id;  ///< empty for the own computer and for strangers
    std::string device_name;
    bool ki{false};
    bool is_device() const { return !device_id.empty(); }
};

struct Answer {
    int status{200};
    nlohmann::json body;
    std::string cookie;  ///< for Set-Cookie
};

struct Address {
    std::string address;
    std::string interface;
    std::string kind;  ///< vpn, wifi, lan or other
    std::string url;   ///< without a final slash
};

/// How an interface is called, and whether phones can be told its address.
std::string interface_kind(const std::string& name, const std::string& address);
bool is_offered(const std::string& name, const std::string& address);
bool is_public_address(const std::string& ip);

class Access {
public:
    void configure(const Settings& settings);
    const Settings& settings() const { return _settings; }

    Caller who(const Request& request);
    /// The device as it is now, for a channel that stays open. Nothing if it was revoked.
    std::optional<Caller> device(const std::string& id) const;
    /// Called after a device was revoked or changed.
    void on_change(std::function<void()> listener);

    nlohmann::json me(const Caller& caller) const;
    std::vector<Address> addresses() const;
    Answer make_code(Level level, bool ki, const std::string& address);
    void drop_code();
    Answer pair(const Request& request, const std::string& code, const std::string& name, bool as_key);
    Answer owner(const Request& request, const std::string& key);
    nlohmann::json devices() const;
    Answer change(const std::string& id, const std::optional<std::string>& name, std::optional<Level> level, std::optional<bool> ki);
    Answer revoke(const std::string& id);

    /// A name for a device: one line of up to 80 bytes, or nothing.
    static std::optional<std::string> clean_name(const std::string& name);

private:
    struct Device {
        std::string id, name, kind, check, created_at, last_seen_at, last_address;
        Level level{Level::view};
        bool ki{false};
        std::time_t seen{0}, saved{0};
    };
    struct Code {
        std::string code;
        Level level{Level::view};
        bool ki{false};
        std::chrono::steady_clock::time_point until;
    };
    struct Attempts {
        int wrong{0};
        std::chrono::steady_clock::time_point since;
    };

    bool seems_local(const Request& request) const;
    bool knows_owner(const Request& request) const;
    void load_locked();
    bool save_locked();
    std::optional<Answer> too_many_locked(const std::string& peer);
    Answer wrong_locked(const std::string& peer);
    Caller caller_of(const Device& device) const;
    void changed();

    Settings _settings;
    std::string _owner_key;
    std::string _mcp_token;
    mutable std::mutex _mutex;
    std::map<std::string, Device> _devices;
    std::optional<Code> _code;
    int _code_wrong{0};
    std::map<std::string, Attempts> _attempts;
    std::mutex _listener_mutex;
    std::vector<std::function<void()>> _listeners;
};

}  // namespace access_control
