"""One-off: find out how the social-media / news feed is delivered. Stop the bot first (one connection per team).

    python -m src.optibook_bot.feed_probe --seconds 60

Prints: optibook version, every client method that looks feed-related (+ its signature and docstring),
then polls every zero-argument candidate for `--seconds` and prints the raw objects it returns.
"""
from __future__ import annotations
import argparse
import inspect
import time

WORDS = ("feed", "social", "news", "post", "message", "tweet", "media")


def candidates(obj):
    out = []
    for name in sorted(dir(obj)):
        if name.startswith("_") or not any(w in name.lower() for w in WORDS):
            continue
        attr = getattr(obj, name, None)
        if callable(attr):
            out.append((name, attr))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=60)
    a = ap.parse_args()
    import optibook
    from optibook.synchronous_client import Exchange
    print("optibook", getattr(optibook, "__version__", "?"), "at", optibook.__file__)
    for name, fn in candidates(Exchange):
        try:
            sig = str(inspect.signature(fn))
        except (TypeError, ValueError):
            sig = "(?)"
        print(f"  {name}{sig}: {(inspect.getdoc(fn) or '').splitlines()[0:1]}")
    e = Exchange()
    e.connect()
    print("connected:", e.is_connected())
    polls = []
    for name, fn in candidates(e):
        try:
            params = [p for p in inspect.signature(fn).parameters.values()
                      if p.default is inspect.Parameter.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        except (TypeError, ValueError):
            params = []
        if not params and name.startswith(("poll", "get")):
            polls.append((name, fn))
    print("polling:", [n for n, _ in polls])
    end, shown_dir, counts = time.time() + a.seconds, False, {n: 0 for n, _ in polls}
    while time.time() < end:
        for name, fn in polls:
            try:
                res = fn()
            except Exception as ex:
                print(f"{name} raised {type(ex).__name__}: {ex}")
                continue
            items = list(res) if isinstance(res, (list, tuple)) else ([res] if res else [])
            for it in items:
                counts[name] += 1
                print(f"[{time.strftime('%H:%M:%S')}] {name}: {it!r}"[:600])
                if not shown_dir:
                    shown_dir = True
                    print("   fields:", [f for f in dir(it) if not f.startswith("_")])
        time.sleep(0.5)
    print("items per method:", counts)
    e.disconnect()


if __name__ == "__main__":
    main()
