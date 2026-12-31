"""Judge adapter. See twoclocks/engine.py for the engine."""
from twoclocks.engine import make


def make_engine(context, variant):
    return make(context, variant)
