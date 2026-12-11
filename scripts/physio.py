"""Readers for PhysioNet file formats, numpy only: WFDB headers, signals (formats 16 and 212),
MIT annotation files, and EDF / EDF+ (signals and annotations)."""
import datetime, pathlib, re

import numpy as np


def header(path):
    """A WFDB .hea file as {fs, n, signals: [{file, fmt, gain, baseline, name}], comments}."""
    lines = pathlib.Path(path).read_text(errors="replace").splitlines()
    comments = [l[1:].strip() for l in lines if l.startswith("#")]
    lines = [l for l in lines if l.strip() and not l.startswith("#")]
    first = lines[0].split()
    n_sig = int(first[1])
    fs = float(first[2].split("/")[0]) if len(first) > 2 else 250.0
    n = int(first[3]) if len(first) > 3 else None
    signals = []
    for line in lines[1:1 + n_sig]:
        p = line.split()
        m = re.match(r"([-\d.eE+]+)(?:\(([-\d]+)\))?", p[2]) if len(p) > 2 else None
        gain = float(m.group(1)) if m else 0.0
        zero = int(p[4]) if len(p) > 4 else 0
        baseline = int(m.group(2)) if m and m.group(2) else zero
        signals.append({"file": p[0], "fmt": p[1], "gain": gain or 200.0, "baseline": baseline,
                        "name": " ".join(p[8:]) if len(p) > 8 else f"sig{len(signals)}"})
    return {"fs": fs, "n": n, "signals": signals, "comments": comments}


def signals(hea_path):
    """All signals of a WFDB record in physical units (float32, samples x signals) and its header.
    Supports one .dat file per record in format 16 or 212."""
    hea_path = pathlib.Path(hea_path)
    h = header(hea_path)
    n_sig = len(h["signals"])
    fmt = h["signals"][0]["fmt"].split("x")[0].split(":")[0].split("+")[0]
    raw = (hea_path.parent / h["signals"][0]["file"]).read_bytes()
    if fmt == "16":
        d = np.frombuffer(raw[: len(raw) // 2 * 2], dtype="<i2").astype(np.int32)
    elif fmt == "212":
        b = np.frombuffer(raw[: len(raw) // 3 * 3], dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        d = np.empty(2 * len(b), dtype=np.int32)
        d[0::2] = b[:, 0] | ((b[:, 1] & 0x0F) << 8)
        d[1::2] = b[:, 2] | ((b[:, 1] & 0xF0) << 4)
        d[d > 2047] -= 4096
    else:
        raise ValueError(f"format {fmt} not supported")
    d = d[: len(d) // n_sig * n_sig].reshape(-1, n_sig)
    if h["n"]:
        d = d[: h["n"]]
    out = np.empty(d.shape, dtype=np.float32)
    for i, s in enumerate(h["signals"]):
        out[:, i] = (d[:, i] - s["baseline"]) / s["gain"]
    return out, h


def annotations(path):
    """An MIT-format annotation file as (sample indices, codes, aux strings).
    Codes are WFDB's: 1 N, 2 L, 3 R, 4 a, 5 V, 6 F, 7 J, 8 A, 9 S, 10 E, 11 j, 12 /, 13 Q,
    28 rhythm change (the rhythm is in aux, like "(AFIB"), 34 e, 38 f..."""
    w = np.fromfile(path, dtype="<u2").astype(np.int64)
    t, i = 0, 0
    times, codes, aux = [], [], []
    while i < len(w):
        a, v = int(w[i]) >> 10, int(w[i]) & 0x3FF
        i += 1
        if a == 0 and v == 0:
            break
        if a == 59:  # SKIP: a 32-bit interval follows, high 16 bits first
            skip = (int(w[i]) << 16) | int(w[i + 1])
            if skip >= 1 << 31:
                skip -= 1 << 32
            t += skip
            i += 2
            continue
        if a in (60, 61, 62):  # NUM, SUB, CHN
            continue
        if a == 63:  # AUX: v bytes follow, padded to an even count
            words = (v + 1) // 2
            text = w[i:i + words].astype("<u2").tobytes()[:v].decode("latin-1").rstrip("\x00")
            i += words
            if aux:
                aux[-1] = text
            continue
        t += v
        times.append(t)
        codes.append(a)
        aux.append("")
    return np.array(times, dtype=np.int64), np.array(codes, dtype=np.int64), aux


class EDF:
    """An EDF or EDF+ file. .labels, .fs (per signal), .start (datetime), .signal(label) in physical
    units (float32), .annotations() as [(onset s, duration s, text)] from the 'EDF Annotations' signal."""

    def __init__(self, path):
        raw = pathlib.Path(path).read_bytes()
        ns = int(raw[252:256])
        self.duration = float(raw[244:252])
        field = lambda start, width, i: raw[start + width * i:start + width * (i + 1)].decode("latin-1").strip()
        o = 256
        self.labels = [field(o, 16, i) for i in range(ns)]
        o += ns * (16 + 80 + 8)
        num = lambda s: float(s) if s else 0.0
        pmin = [num(field(o, 8, i)) for i in range(ns)]
        pmax = [num(field(o + 8 * ns, 8, i)) for i in range(ns)]
        dmin = [num(field(o + 16 * ns, 8, i)) for i in range(ns)]
        dmax = [num(field(o + 24 * ns, 8, i)) for i in range(ns)]
        o += ns * (32 + 80)
        self.samples = [int(field(o, 8, i)) for i in range(ns)]
        self.scale = list(zip(pmin, pmax, dmin, dmax))
        self.fs = [s / self.duration if self.duration else 0.0 for s in self.samples]
        try:
            d, t = raw[168:176].decode(), raw[176:184].decode()
            day, month, year = (int(x) for x in d.split("."))
            hh, mm, ss = (int(x) for x in t.split("."))
            self.start = datetime.datetime(1900 + year if year >= 85 else 2000 + year, month, day, hh, mm, ss)
        except ValueError:
            self.start = None
        width = sum(self.samples)
        body = raw[256 * (ns + 1):]
        n_records = len(body) // (2 * width)
        self.data = np.frombuffer(body, dtype="<i2", count=n_records * width).reshape(n_records, width)

    def index(self, label):
        return self.labels.index(label)

    def signal(self, label):
        i = label if isinstance(label, int) else self.index(label)
        start = sum(self.samples[:i])
        pmin, pmax, dmin, dmax = self.scale[i]
        dig = self.data[:, start:start + self.samples[i]].astype(np.float32).ravel()
        return (dig - dmin) * ((pmax - pmin) / (dmax - dmin)) + pmin

    def annotations(self):
        out = []
        for i, label in enumerate(self.labels):
            if label != "EDF Annotations":
                continue
            start = sum(self.samples[:i])
            text = self.data[:, start:start + self.samples[i]].tobytes().decode("latin-1")
            for tal in text.split("\x00"):
                parts = tal.split("\x14")
                if len(parts) < 3:
                    continue
                head = parts[0].split("\x15")
                try:
                    onset = float(head[0])
                except ValueError:
                    continue
                duration = float(head[1]) if len(head) > 1 and head[1] else 0.0
                out += [(onset, duration, t) for t in parts[1:-1] if t]
        return out
