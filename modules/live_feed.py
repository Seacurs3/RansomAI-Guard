"""
Live feed for the RansomGuard email gateway.

A tiny thread-safe event bus shared between the async SMTP gateway (which
publishes an event every time an email / attachment passes through it) and the
Flask Brain (which streams those events to the live UI over Server-Sent
Events). Keeps the last N events so a freshly-opened browser sees recent
history immediately.
"""

import queue
import threading
import time
from collections import deque


class LiveFeed:
    def __init__(self, maxlen: int = 300):
        self._events = deque(maxlen=maxlen)
        self._subscribers: list[queue.Queue] = []
        self._lock = threading.Lock()
        self._seq = 0

    def publish(self, event_type: str, **data) -> dict:
        """Record an event and fan it out to all live subscribers."""
        with self._lock:
            self._seq += 1
            event = {
                "seq":  self._seq,
                "ts":   time.strftime("%H:%M:%S"),
                "type": event_type,
                **data,
            }
            self._events.append(event)
            dead = []
            for q in self._subscribers:
                try:
                    q.put_nowait(event)
                except queue.Full:
                    dead.append(q)
            for q in dead:
                self._subscribers.remove(q)
        return event

    def history(self) -> list[dict]:
        with self._lock:
            return list(self._events)

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=200)
        with self._lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)


# Process-wide singleton shared by the gateway and the Flask app.
feed = LiveFeed()
