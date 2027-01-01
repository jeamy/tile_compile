#!/usr/bin/env python3
"""Smoke test of a package: the start page is the web interface with its files, and the old one is there. Usage: check_web_pages.py <port>"""
import re
import sys
from urllib.request import urlopen

base = f"http://127.0.0.1:{sys.argv[1]}"


def page(path):
    with urlopen(base + path, timeout=10) as answer:
        return answer.url, answer.read().decode("utf-8", "replace")


def need(ok, what):
    if not ok:
        raise SystemExit(f"web page check failed: {what}")


url, start = page("/")
need(url.endswith("/ui/"), f"/ leads to {url}, not to the web interface. Is web_frontend_v4 in the package?")
need(page("/ui/")[1] == start, "/ui/ is not the start page")
files = re.findall(r'(?:src|href)="(?:\./|/ui/)?([^":]+\.(?:js|css))"', start)
need(files, "the start page names no script")
for name in files:
    need(len(page("/ui/" + name)[1]) > 100, f"/ui/{name} is empty")
need("MIT License" in page("/ui/LICENSES.txt")[1], "LICENSES.txt is missing")
need("<title>" in page("/v3/")[1] and page("/v3/")[1] != start, "/v3/ is not the old interface")
need(page("/v4/")[0].endswith("/ui/"), "/v4/, the address of v0.7.0, does not lead to /ui/")
for language in ("de", "en"):
    need("param.data.color_mode.label" in page(f"/ui/i18n/{language}.json")[1], f"/ui/i18n/{language}.json has no texts of the parameters")
print("web pages: the web interface is at /ui/, the old one at /v3/")
