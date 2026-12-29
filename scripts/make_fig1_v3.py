"""Toy LIF simulation behind Figure 1 (synthetic, illustrative).

Rebuilt to the interface that make_fig1_mpl.py expects:
  T, CLEAN[n], spikes(kind) -> per input neuron (kept, removed, added),
  SIM[kind] -> (t, v, out), classify(kind) -> (matched, false, missed).

One LIF neuron (threshold 1, hard reset to 0, leak 0.9 per time step, so tau = -1/ln 0.9)
receives three input trains. Each input spike adds W to the membrane. The clean input is three
bursts of seven spikes. Deletion removes 11 of the 21 spikes (round(0.5 * 21)), insertion adds 11,
and the swap (move) does both.
"""
from __future__ import annotations

import numpy as np

T = 120.0
DT = 0.02
TAU = -1.0 / np.log(0.9)  # ~9.5 steps: same leak as the trained models
W = 0.48
VTH = 1.0
TOL = 3.0  # an edited output spike within TOL of a clean one counts as matched

_BURSTS = (10.0, 50.0, 88.0)
_OFFSETS = (0.0, 2.0, 3.0, 5.0, 6.5, 8.0, 13.0)
_DELETE = ({3, 4, 5, 6}, {1, 4, 5, 6}, {0, 3, 5})  # indices into _OFFSETS, per burst (4 + 4 + 3)
_ADD = (14.0, 29.0, 31.0, 32.0, 35.0, 67.0, 69.0, 70.0, 72.0, 92.0, 108.0)  # 11 spikes

CLEAN: list[list[float]] = [[], [], []]
_REMOVED: list[list[float]] = [[], [], []]
for b, start in enumerate(_BURSTS):
    for i, off in enumerate(_OFFSETS):
        n = i % 3
        CLEAN[n].append(start + off)
        if i in _DELETE[b]:
            _REMOVED[n].append(start + off)
_ADDED: list[list[float]] = [[], [], []]
for i, s in enumerate(_ADD):
    _ADDED[i % 3].append(s)


def spikes(kind: str) -> list[tuple[list[float], list[float], list[float]]]:
    """Per input neuron: (kept, removed, added) spike times for an edit kind."""
    out = []
    for n in range(3):
        removed = _REMOVED[n] if kind in ("delete", "move") else []
        added = _ADDED[n] if kind in ("insert", "move") else []
        kept = [s for s in CLEAN[n] if s not in removed]
        out.append((kept, removed, added))
    return out


def _simulate(times: list[float]) -> tuple[np.ndarray, np.ndarray, list[float]]:
    t = np.arange(0.0, T + DT / 2, DT)
    counts = np.zeros(len(t))
    for s in times:
        counts[int(round(s / DT))] += 1
    decay = np.exp(-DT / TAU)
    v = np.zeros(len(t))
    out: list[float] = []
    V = 0.0
    for i in range(len(t)):
        V = V * decay + W * counts[i]
        v[i] = V
        if V >= VTH:  # keep the peak in the trace, reset on the next sample
            out.append(float(t[i]))
            V = 0.0
    return t, v, out


def _inputs(kind: str) -> list[float]:
    return sorted(s for kept, _, added in spikes(kind) for s in kept + added)


SIM = {kind: _simulate(_inputs(kind)) for kind in ("clean", "delete", "insert", "move")}

# Panel (a) primer: five inputs spaced so that integrate, leak, fire and reset are each visible on
# their own (the third input crosses threshold at t = 10; the last two leak away).
PRIMER = (2.0, 7.0, 10.0, 23.0, 27.0)
SIM["primer"] = _simulate(list(PRIMER))


def classify(kind: str) -> tuple[list[float], list[float], list[float]]:
    """Edited output spikes that match a clean one, false ones, and clean ones that went missing."""
    clean = list(SIM["clean"][2])
    edited = list(SIM[kind][2])
    matched, false = [], []
    free = clean.copy()
    for s in edited:
        near = [c for c in free if abs(c - s) <= TOL]
        if near:
            free.remove(min(near, key=lambda c: abs(c - s)))
            matched.append(s)
        else:
            false.append(s)
    return matched, false, free
