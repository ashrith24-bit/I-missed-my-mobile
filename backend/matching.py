"""Scoring engine: text + attributes + location + time + image colour signature."""
import io, math, re
try:
    from PIL import Image
except ImportError:  # image scoring is skipped without Pillow
    Image = None

STOP = set("a an the and or of with on in at my is was it its has have i to for near very small large found lost".split())
SYN = {"cellphone": "phone", "mobile": "phone", "smartphone": "phone", "iphone": "phone", "android": "phone",
       "rucksack": "backpack", "bag": "backpack", "knapsack": "backpack", "keychain": "key", "purse": "wallet",
       "navy": "blue", "grey": "gray", "silver": "gray", "broken": "crack", "cracked": "crack"}
WEIGHTS = {"text": .30, "attr": .15, "loc": .25, "time": .15, "img": .15}


def tok(s):
    out = set()
    for w in re.sub(r"[^a-z0-9 ]", " ", (s or "").lower()).split():
        if w in STOP:
            continue
        w = w[:-1] if w.endswith("s") else w
        out.add(SYN.get(w, w))
    return out


def _overlap(a, b, how):
    if not a or not b:
        return None
    n = len(a & b)
    return n / math.sqrt(len(a) * len(b)) if how == "cos" else n / min(len(a), len(b))


def haversine_km(lat1, lng1, lat2, lng2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lng2 - lng1)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(a))


def color_hist(data: bytes):
    """64-bin RGB histogram (4 levels per channel) of a 32x32 thumbnail."""
    if not Image or not data:
        return None
    try:
        im = Image.open(io.BytesIO(data)).convert("RGB").resize((32, 32))
    except Exception:
        return None
    h = [0.0] * 64
    for r, g, b in im.getdata():
        h[(r >> 6) * 16 + (g >> 6) * 4 + (b >> 6)] += 1
    return [v / 1024 for v in h]


def dominant_colors(h):
    def name(r, g, b):
        mx, mn = max(r, g, b), min(r, g, b); d = mx - mn
        if mx < 70: return "black"
        if mn > 190: return "white"
        if d < 35: return "silver" if mx > 140 else "gray"
        hu = (((g - b) / d + 6) % 6 if mx == r else (b - r) / d + 2 if mx == g else (r - g) / d + 4) * 60
        if mx < 120 and hu < 50: return "brown"
        for lim, n in ((20, "red"), (45, "orange"), (70, "yellow"), (170, "green"), (200, "cyan"), (260, "blue"), (300, "purple"), (340, "pink")):
            if hu < lim: return n
        return "red"
    top = sorted(range(64), key=lambda i: -h[i])[:4]
    names = []
    for i in top:
        if h[i] > .08:
            n = name((i >> 4 & 3) * 64 + 32, (i >> 2 & 3) * 64 + 32, (i & 3) * 64 + 32)
            if n not in names: names.append(n)
    return " / ".join(names[:2])


def score(lost, found):
    """lost/found: dicts with title, description, category, lat, lng, event_time (epoch s), attrs, hist."""
    text = _overlap(tok(lost["title"] + " " + lost["description"]), tok(found["title"] + " " + found["description"]), "cos") or 0
    if lost["category"] != found["category"]:
        text *= .3
    attr = _overlap(tok(" ".join(lost["attrs"].values())), tok(" ".join(found["attrs"].values())), "min")
    d = haversine_km(lost["lat"], lost["lng"], found["lat"], found["lng"])
    loc = math.exp(-d / 3)
    dt = (found["event_time"] - lost["event_time"]) / 3600
    time = .1 if dt < -2 else math.exp(-max(dt, 0) / 72)
    img = None
    if lost.get("hist") and found.get("hist"):
        img = sum(min(a, b) for a, b in zip(lost["hist"], found["hist"]))
    parts = {"text": text, "attr": attr, "loc": loc, "time": time, "img": img}
    used = {k: w for k, w in WEIGHTS.items() if parts[k] is not None}
    total = sum(w * parts[k] for k, w in used.items()) / sum(used.values())
    return {"total": round(total, 4), "distance_km": round(d, 2), **{k: (None if v is None else round(v, 3)) for k, v in parts.items()}}
