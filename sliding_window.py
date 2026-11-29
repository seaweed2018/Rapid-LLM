"""Shared single-GPU sliding-window rules; w includes the current token."""

def window_config(timing):
    raw = getattr(timing, "_raw_model_config", None)
    return getattr(getattr(getattr(raw, "model_config", None), "attention", None), "window", None)


def layer_kinds(window, layers):
    if window is None:
        return ["dense"] * layers
    return ["dense" if window.local_global_interval == 1
            or (i + 1) % window.local_global_interval == 0
            or (window.last_layer_global and i == layers - 1)
            else "local" for i in range(layers)]


def causal_tiles(length, query_tile, kv_tile, window=None):
    """Count tiles intersecting the causal band, including partially masked tiles."""
    count = 0
    for start in range(0, length, query_tile):
        end = min(length, start + query_tile) - 1
        first = max(0, start - window + 1) // kv_tile if window else 0
        count += end // kv_tile - first + 1
    return count
