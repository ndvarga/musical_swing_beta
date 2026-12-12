"""
Layer timeline: up to 3 audio layers (the AudioEngine's 3 slots), each
coming in at its own start point on the swing intensity (x_norm, 0..1).

The Controller needs slot 1 lowest, so layers are sorted by start into
slots 1..3, and each start becomes that slot's threshold (T1..T3 in the
ControlConfig). Starts are kept MIN_GAP apart: each layer fades in between
its start and the next layer's start (see control.py). Unused slots sit at
1.0, so the topmost layer fades in all the way to full swing.

No web code here: test_server.py wraps this in its /api/timeline routes.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List

from .audio import AudioEngine
from .config import ControlConfig

MAX_LAYERS = 3
MIN_GAP = 0.05    # smallest gap between starts (the Controller's default hysteresis)
MAX_START = 0.95  # leaves the topmost layer some room to fade in


def normalize_starts(starts: List[float]) -> List[float]:
    """Sorted starts, pushed apart to MIN_GAP and capped at MAX_START (same rule as the /audio page)."""
    s = sorted(min(MAX_START, max(0.0, float(t))) for t in starts)
    for i in range(1, len(s)):
        s[i] = max(s[i], s[i - 1] + MIN_GAP)
    for i in reversed(range(len(s))):
        s[i] = min(s[i], MAX_START if i == len(s) - 1 else s[i + 1] - MIN_GAP)
    return [round(t, 3) for t in s]


class LayerTimeline:
    """
    The timeline lives in the engine's slot assignments and the
    ControlConfig's T1..T3;
    this class reads/writes those, and saves/restores them to a json file at `path`.
    """

    def __init__(self, audio: AudioEngine, ctrl_cfg: ControlConfig, path: Path):
        self.audio = audio
        self.ctrl_cfg = ctrl_cfg
        self.path = Path(path)

    def thresholds(self) -> List[float]:
        return [self.ctrl_cfg.T1, self.ctrl_cfg.T2, self.ctrl_cfg.T3]

    def layers(self) -> List[dict]:
        """[{file, start, cap from [0.0, 1.0]}] for the slots in use, lowest start first."""
        return [{"file": f, "start": round(t, 3), "cap": round(g, 5)}
                for f, t, g in zip(self.audio.current_assignments(), self.thresholds(), self.audio.get_layer_caps()) if f]

    def apply(self, layers: List[dict]) -> None:
        """
        Puts [{file, start, cap}] (any order, at most MAX_LAYERS) on the engine:
        sorted by start into slots 1..3, empty slots cleared and parked at 1.0.
        Only reloads a slot whose file changed. Raises like
        AudioEngine.assign_layer does (ValueError/FileNotFoundError for a bad
        name, RuntimeError/OSError for a file that won't decode).
        """
        if len(layers) > MAX_LAYERS:
            raise ValueError(f"The timeline holds at most {MAX_LAYERS} layers")
        layers = sorted(layers, key=lambda l: l["start"])
        starts = normalize_starts([l["start"] for l in layers])
        current = self.audio.current_assignments()
        for i in range(MAX_LAYERS):
            f = layers[i]["file"] if i < len(layers) else None
            if f != current[i]:
                self.audio.assign_layer(i, f)
            g = layers[i]["cap"] if i < len(layers) else 1.0
            self.audio.set_layer_cap(i, g)
        self.ctrl_cfg.T1, self.ctrl_cfg.T2, self.ctrl_cfg.T3 = starts + [1.0] * (MAX_LAYERS - len(starts))

    def save(self) -> None:
        self.path.write_text(json.dumps({"layers": self.layers()}))

    def load(self) -> None:
        """Restores the saved timeline (or tidies the default one); unloadable files are skipped."""
        try:
            saved = json.loads(self.path.read_text())
        except (OSError, ValueError):
            saved = {}
        if "layers" in saved:
            layers = saved["layers"]
        else:
            layers = self.layers()
        ok = []
        for l in layers[:MAX_LAYERS]:
            try:
                self.audio.resolve_library_file(l["file"])
                ok.append({"file": l["file"], "start": float(l["start"]), "cap": float(l.get("cap", 1.0))})
            except Exception as e:
                print(f"Timeline: skipped {l}: {e}")
        try:
            self.apply(ok)
        except Exception as e:
            print(f"Timeline: couldn't restore: {e}")
