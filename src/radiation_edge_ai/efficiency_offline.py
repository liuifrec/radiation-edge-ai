"""The three Python socket audit events blocked by the historical ground-mission policy."""
import sys


EVENTS = ("socket.connect", "socket.getaddrinfo", "socket.sendto")


def install(enabled):
    counts = dict.fromkeys(EVENTS, 0)
    if enabled:
        def guard(event, args):
            if event in counts:
                counts[event] += 1
                raise RuntimeError("Network unavailable during the offline microscopy replay")
        sys.addaudithook(guard)
    return {"enabled":bool(enabled), "audit_events":list(EVENTS), "blocked_calls":counts,
            "scope":"Python audit events in this process after CLI admission, before model initialization"}
