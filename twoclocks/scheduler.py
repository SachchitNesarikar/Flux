"""Scheduling policies. Pure Python: no torch, so tests and the simulator
drive exactly the code that the engine runs.

A policy sees streams with these fields:
  prefill_left   prompt chunks still to run (0 once decoding)
  tokens_left    output tokens still to launch
  last_launch    logical time of the stream's latest decode launch
  admitted       admission sequence number
and returns the stream that gets the next forward.
"""


class TwoClockPolicy:
    """Alternate between two clocks.

    Inter-token clock: the `protected` oldest decoding streams each get one
    token per cycle, so the pause between their tokens is bounded by one cycle.
    First-token clock: the rest of the cycle is background forwards. They go to
    prefill first: the oldest prompt, or the shortest remaining one while
    requests are queued. Streams outside the protected set decode only when no
    prefill is waiting.

    A cycle has a cost budget, in units of one decode. The fewer streams are
    decoding, the more prefill fits in it. The budget is larger when at least
    `crowd` streams are active: then more newcomers gain from each chunk.

    When requests are queued behind a full active set, a slot is worth more
    than a new token, so spare decode goes to the stream closest to finishing.
    """

    CHUNK_COST = 1.4            # one prefill chunk in decodes, measured on a T4

    def __init__(self, protected=4, quiet=5.5, busy=6.9, crowd=7, shortest_first=True):
        self.shortest_first = shortest_first
        self.protected, self.quiet, self.busy, self.crowd = protected, quiet, busy, crowd
        self.cycle = []
        self.spare = 0

    def choose(self, streams, queued):
        while True:
            while self.cycle:
                s = self.cycle.pop(0)
                if s in streams and s.tokens_left > 0:
                    return s
            if self.spare > 0:
                self.spare -= 1
                s = self._background(streams, queued)
                if s is not None:
                    return s
                self.spare = 0
            decoding = [s for s in streams if s.prefill_left == 0 and s.tokens_left > 0]
            if not decoding and not any(s.prefill_left for s in streams):
                return None
            decoding.sort(key=lambda s: s.admitted)
            self.guarded = decoding[:self.protected]
            self.cycle = list(self.guarded)
            budget = self.busy if len(streams) >= self.crowd else self.quiet
            self.spare = max(1, int((budget - len(self.guarded)) / self.CHUNK_COST + 1e-6))

    def _background(self, streams, queued):
        prefill = [s for s in streams if s.prefill_left]
        if prefill:
            if queued and self.shortest_first:      # a short prompt frees its slot sooner
                return min(prefill, key=lambda s: (s.prefill_left, s.admitted))
            return min(prefill, key=lambda s: s.admitted)
        rest = [s for s in streams if s.tokens_left > 0 and s not in self.guarded]
        if not rest:
            return None
        if queued:
            return min(rest, key=lambda s: (s.tokens_left, s.admitted))
        return min(rest, key=lambda s: (s.last_launch, s.admitted))


class ReferencePolicy:
    """The baseline order: every decoder once, then one chunk of the oldest prefill."""

    def __init__(self):
        self.cycle = []

    def choose(self, streams, queued):
        while True:
            while self.cycle:
                s = self.cycle.pop(0)
                if s in streams and (s.prefill_left or s.tokens_left > 0):
                    return s
            decoding = [s for s in streams if s.prefill_left == 0 and s.tokens_left > 0]
            prefill = [s for s in streams if s.prefill_left]
            if not decoding and not prefill:
                return None
            by_age = lambda s: s.admitted
            self.cycle = sorted(decoding, key=by_age) + sorted(prefill, key=by_age)[:1]
