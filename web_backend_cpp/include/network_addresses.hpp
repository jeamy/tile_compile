#pragma once
// The addresses under which other devices at home or in a VPN reach this computer.
#include <string>
#include <vector>

struct NetworkAddress {
    std::string address;
    std::string interface;
    std::string kind;  ///< wifi, lan, vpn or other
};

/// What kind of network an interface belongs to, by its name and address.
std::string interface_kind(const std::string& name, const std::string& address);

/// False for the networks inside this machine, of containers and virtual machines, and for public addresses.
bool is_reachable_address(const std::string& name, const std::string& address);

/// True if an interface of this computer has this IPv4 address now. Always false on Windows.
bool is_own_address(const std::string& address);

/// The private IPv4 addresses of this computer. None on Windows, where start_backend.bat tells them.
std::vector<NetworkAddress> network_addresses();
