#!/usr/bin/env python3
"""Smoke test of a package: the start page is web v4 with its files, and the old interface is there. Usage: check_web_pages.py <port>"""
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
need(url.endswith("/v4/"), f"/ leads to {url}, not to web v4. Is web_frontend_v4 in the package?")
need(page("/v4/")[1] == start, "/v4/ is not the start page")
files = re.findall(r'(?:src|href)="(?:\./|/v4/)?([^":]+\.(?:js|css))"', start)
need(files, "the start page names no script")
for name in files:
    need(len(page("/v4/" + name)[1]) > 100, f"/v4/{name} is empty")
need("MIT License" in page("/v4/LICENSES.txt")[1], "LICENSES.txt is missing")
need("<title>" in page("/ui/")[1] and page("/ui/")[1] != start, "/ui/ is not the old interface")
print("web pages: v4 is the start page, v3 is at /ui/")
