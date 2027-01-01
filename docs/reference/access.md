# Access from phones, tablets and other computers

As it comes, the backend answers only the computer it runs on, and asks for no login there. Other devices get in when you
turn the network access on **and** pair each of them. Contract: `docs/api/v4_access_de.md`.

## Turn it on

| How you start it | What to do |
|------------------|------------|
| `start_backend.sh` | `./start_backend.sh --network` listens on all addresses; `--network 192.168.1.5` on one |
| `start_backend.bat` | `start_backend.bat --network` |
| Docker | `./start_gui3_docker.sh --network`, or in `.env`: `TILE_COMPILE_NETWORK=1` and `TILE_COMPILE_DOCKER_BIND=0.0.0.0` |
| your own way | `TILE_COMPILE_NETWORK=1` and `TILE_COMPILE_HOST=0.0.0.0` |

Listening beyond `127.0.0.1` without `TILE_COMPILE_NETWORK=1` is refused: the backend doesn't start and says why.

## Pair a device

1. On the computer open `http://127.0.0.1:8080/pair/`.
2. Choose the address, and what the device may: **look**, or **operate** (start, stop, change the config). With
   *operate* you also decide whether it may ask the AI, which spends your credit.
3. Open the shown address on the device and give it a name. The code is good once and for 5 minutes.

The same page lists the devices and revokes them, at once. Deleting, granting folders, program paths, keys and settings of
the AI, MCP, installations and the devices themselves stay with the computer.

## Which address, and how safe it is

Both kinds of address work; the page says where each one does.

- **Your VPN's address** (Tailscale, Netbird, WireGuard) works at home and away, and is encrypted.
- **The address in your Wi-Fi** works at home, without a VPN on the phone. It is not encrypted: whoever can listen in the same network sees what you see, and can take
  the device's cookie and act as it until you revoke it. Fine in your own network with people you trust; not in guest,
  company or hotel networks.
- A device is paired for one address. To use two, pair it twice.
- **Never forward the port on your router.** Requests from public addresses are refused, but that is a safety net, not a
  way to run it on the internet. In Docker it may not even see where a request came from.

## Behind a TLS proxy

Run the proxy on the same computer and the backend behind it:

```bash
TILE_COMPILE_NETWORK=1 TILE_COMPILE_PROXY=1 \
TILE_COMPILE_ALLOWED_HOSTS=tile.example.org TILE_COMPILE_PUBLIC_ADDRESSES=https://tile.example.org \
./start_backend.sh --no-build
```

The proxy has to hand on `Host` and set `X-Forwarded-Proto` (Caddy does both), and pass WebSockets on.

With `TILE_COMPILE_PROXY=1`, and in Docker with network access, nothing tells the computer's own browser from others. So
it identifies itself once with the owner's key: open `http://127.0.0.1:8080/pair/#owner=<key>`. The key is in
`<access folder>/owner_key`; the Docker script prints the whole link. Keep it to yourself. Delete the file and start again
for a new one. `curl`, the Pi plugin and v3 on that computer need the cookie too then; for programs pair a key (below).

## Programs on another computer

The Pi plugin, a script: pair it as a device, and ask for a key instead of a cookie.

```bash
curl -X POST http://192.168.1.5:8080/api/access/pair -H 'Content-Type: application/json' \
  -d '{"code":"K7QF-3MXA","name":"Pi","as":"key"}'
curl -H 'Authorization: Bearer tcd_…' http://192.168.1.5:8080/api/runs
```

## Settings

| Variable | Meaning | Default |
|----------|---------|---------|
| `TILE_COMPILE_NETWORK` | `1`: let paired devices in | off |
| `TILE_COMPILE_HOST` | address to listen on | `127.0.0.1` |
| `TILE_COMPILE_PROXY` | `1`: a proxy on this computer stands in front | off |
| `TILE_COMPILE_PUBLIC_ADDRESSES` | addresses to offer for pairing, comma separated; needed in Docker and behind a proxy | found by itself |
| `TILE_COMPILE_ACCESS_DIR` | folder of the devices and the owner's key | `<runtime>/access` |
| `TILE_COMPILE_ALLOWED_HOSTS` | host names, see [Docker](docker.md#host-names-reverse-proxy-other-web-pages) | none |

On Windows the backend doesn't find its addresses itself: set `TILE_COMPILE_PUBLIC_ADDRESSES`.

If a request is refused that should not be: `401 ACCESS_REQUIRED` on the computer itself means that it didn't come
directly, for example through a proxy or under another name than `localhost` or `127.0.0.1`.
