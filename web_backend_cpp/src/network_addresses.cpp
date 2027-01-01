#include "network_addresses.hpp"

#include "origin_guard.hpp"

#include <algorithm>
#include <filesystem>

#ifndef _WIN32
#include <arpa/inet.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <netinet/in.h>
#endif

std::string interface_kind(const std::string& name, const std::string& address) {
    // wt0: Netbird. 100.64/10 is what Tailscale and Netbird give out.
    for (const char* vpn : {"tailscale", "wt", "wg", "tun", "tap", "utun", "ppp", "zt", "nordlynx", "proton"})
        if (name.rfind(vpn, 0) == 0) return "vpn";
    int v4[4];
    if (tile_compile::ki::grenze_ipv4(address, v4) && v4[0] == 100 && v4[1] >= 64 && v4[1] <= 127) return "vpn";
    std::error_code ec;
    if (name.rfind("wl", 0) == 0 || std::filesystem::exists("/sys/class/net/" + name + "/wireless", ec)) return "wifi";
    for (const char* wired : {"en", "eth", "br", "bond"})
        if (name.rfind(wired, 0) == 0) return "lan";
    return "other";
}

bool is_reachable_address(const std::string& name, const std::string& address) {
    // br-<number> is Docker's, br0 a real bridge.
    for (const char* inner : {"lo", "docker", "br-", "veth", "virbr", "vmnet", "vboxnet", "lxc", "lxdbr", "podman", "cni"})
        if (name.rfind(inner, 0) == 0) return false;
    return !tile_compile::ki::ist_loopback_adresse(address) && !origin_guard::is_public_address(address) && address.rfind("169.254.", 0) != 0;
}

namespace {

/// Every IPv4 address of an interface that is up.
std::vector<NetworkAddress> all_addresses() {
    std::vector<NetworkAddress> out;
#ifndef _WIN32
    ifaddrs* list = nullptr;
    if (getifaddrs(&list) != 0) return out;
    for (const ifaddrs* at = list; at; at = at->ifa_next) {
        if (!at->ifa_addr || at->ifa_addr->sa_family != AF_INET || !(at->ifa_flags & IFF_UP)) continue;
        char text[INET_ADDRSTRLEN] = {};
        inet_ntop(AF_INET, &reinterpret_cast<const sockaddr_in*>(at->ifa_addr)->sin_addr, text, sizeof(text));
        out.push_back({text, at->ifa_name, interface_kind(at->ifa_name, text)});
    }
    freeifaddrs(list);
#endif
    return out;
}

}  // namespace

bool is_own_address(const std::string& address) {
    const auto all = all_addresses();
    return std::any_of(all.begin(), all.end(), [&](const NetworkAddress& one) { return one.address == address; });
}

std::vector<NetworkAddress> network_addresses() {
    auto out = all_addresses();
    std::erase_if(out, [](const NetworkAddress& one) { return !is_reachable_address(one.interface, one.address); });
    return out;
}
