"""Refound API: intake -> AI extraction -> matching agent -> notify -> verify -> handoff."""
import json, os, random, sqlite3, time, uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import List
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import ai, matching

DB = os.getenv("DB_PATH", "refound.db")
UPLOADS = Path("uploads"); UPLOADS.mkdir(exist_ok=True)
FRONT = Path(__file__).resolve().parent.parent / "frontend"
NOTIFY_AT, CANDIDATE_AT, MAX_TRIES, PASS_RATIO = .60, .40, 3, .60

SCHEMA = """
CREATE TABLE IF NOT EXISTS items(id TEXT PRIMARY KEY, type TEXT, title TEXT, category TEXT, description TEXT,
  location TEXT, lat REAL, lng REAL, event_time REAL, contact TEXT, attrs TEXT, hist TEXT, photo TEXT,
  qa TEXT, closed INTEGER DEFAULT 0, created REAL);
CREATE TABLE IF NOT EXISTS matches(id TEXT PRIMARY KEY, lost_id TEXT, found_id TEXT, score REAL, breakdown TEXT,
  status TEXT, tries INTEGER DEFAULT 0, handoff TEXT, UNIQUE(lost_id, found_id));
CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, kind TEXT, msg TEXT);
CREATE TABLE IF NOT EXISTS notifications(id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, to_user TEXT, msg TEXT);
"""


def db():
    c = sqlite3.connect(DB); c.row_factory = sqlite3.Row; return c


def run(sql, args=()):
    with closing(db()) as c, c:
        return c.execute(sql, args).lastrowid


def rows(sql, args=()):
    with closing(db()) as c:
        return [dict(r) for r in c.execute(sql, args)]


with closing(db()) as _c:
    _c.executescript(SCHEMA)


def event(kind, msg): run("INSERT INTO events(ts,kind,msg) VALUES(?,?,?)", (time.time(), kind, msg))


def notify(to, msg):
    """Persist the notification. Plug email/SMS/push providers in here."""
    run("INSERT INTO notifications(ts,to_user,msg) VALUES(?,?,?)", (time.time(), to, msg))


def load(row):
    r = dict(row)
    for k in ("attrs", "hist", "qa"):
        r[k] = json.loads(r[k]) if r.get(k) else ({} if k == "attrs" else None)
    return r


def public(item):
    """Strip everything a claimant must never see (answers, histogram, contact)."""
    return {k: item[k] for k in ("id", "type", "title", "category", "description", "location", "lat", "lng",
                                 "event_time", "attrs", "photo", "closed")}


# ---------- agent ----------
def agent_scan(item):
    event("Intake", f"Received {item['type']} report “{item['title']}” at {item['location']}.")
    others = [load(r) for r in rows("SELECT * FROM items WHERE type!=? AND closed=0", (item["type"],))]
    event("Search", f"Comparing with {len(others)} open {'found' if item['type']=='lost' else 'lost'} reports.")
    created = []
    for o in others:
        lost, found = (item, o) if item["type"] == "lost" else (o, item)
        s = matching.score(lost, found)
        if s["total"] < CANDIDATE_AT:
            continue
        status = "notified" if s["total"] >= NOTIFY_AT else "candidate"
        try:
            run("INSERT INTO matches(id,lost_id,found_id,score,breakdown,status) VALUES(?,?,?,?,?,?)",
                (uuid.uuid4().hex[:10], lost["id"], found["id"], s["total"], json.dumps(s), status))
        except sqlite3.IntegrityError:
            continue
        created.append(s["total"])
        if status == "notified":
            notify(f"owner:{lost['id']}", f"Possible match for “{lost['title']}”: found at {found['location']} ({round(s['total']*100)}%). Answer a few questions to claim it.")
            notify(f"finder:{found['id']}", f"Someone may own “{found['title']}”. We verify before sharing any details.")
            event("Notify", f"Alerted both parties: “{lost['title']}” ↔ “{found['title']}” ({round(s['total']*100)}%).")
        else:
            event("Hold", f"“{lost['title']}” ↔ “{found['title']}” is {round(s['total']*100)}%, below the notify threshold.")
    if not created:
        event("Result", "No candidates yet. New reports will be checked automatically.")
    return created


# ---------- API ----------
app = FastAPI(title="Refound")


def parse_time(s):
    try:
        d = datetime.fromisoformat(s)
        return (d if d.tzinfo else d.astimezone()).timestamp()
    except Exception:
        return time.time()


@app.post("/api/extract")
def extract(title: str = Form(""), description: str = Form(""), location: str = Form(""), photo: UploadFile = File(None)):
    data = photo.file.read() if photo else None
    hist = matching.color_hist(data) if data else None
    out = ai.extract(title, description, location, data, photo.content_type if photo else "image/jpeg", hist)
    if hist and not out["attrs"].get("color"):
        out["attrs"]["color"] = matching.dominant_colors(hist)
    return out


@app.post("/api/items")
def create_item(type: str = Form(...), title: str = Form(...), category: str = Form("other"), description: str = Form(""),
                location: str = Form(...), lat: float = Form(...), lng: float = Form(...), event_time: str = Form(""),
                contact: str = Form(""), attrs: str = Form(""), qa: str = Form("[]"), photo: UploadFile = File(None)):
    if type not in ("lost", "found"):
        raise HTTPException(422, "type must be lost or found")
    qa_list = [x for x in json.loads(qa) if len(x) == 2 and x[0].strip() and x[1].strip()]
    if type == "found" and not qa_list:
        raise HTTPException(422, "Found items need at least one private verification question and answer.")
    data, path = (photo.file.read() if photo else None), None
    if data:
        if len(data) > 8_000_000: raise HTTPException(413, "Photo too large (8 MB max)")
        path = f"{uuid.uuid4().hex}.jpg"; (UPLOADS / path).write_bytes(data)
    hist = matching.color_hist(data) if data else None
    a = json.loads(attrs) if attrs else {}
    if not any(a.values()):  # reporter did not review extraction: do it automatically
        a = ai.extract(title, description, location, data, photo.content_type if photo else "image/jpeg", hist)["attrs"]
        if hist and not a.get("color"): a["color"] = matching.dominant_colors(hist)
    item = {"id": uuid.uuid4().hex[:10], "type": type, "title": title.strip()[:120], "category": category,
            "description": description.strip()[:1000], "location": location, "lat": lat, "lng": lng,
            "event_time": parse_time(event_time), "contact": contact, "attrs": a, "hist": hist, "photo": path, "qa": qa_list}
    run("INSERT INTO items VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,0,?)",
        (item["id"], type, item["title"], category, item["description"], location, lat, lng, item["event_time"], contact,
         json.dumps(a), json.dumps(hist) if hist else None, path, json.dumps(qa_list), time.time()))
    created = agent_scan(item)
    return {"item": public(item), "matches_created": len(created)}


@app.get("/api/items")
def list_items(): return [public(load(r)) for r in rows("SELECT * FROM items ORDER BY created DESC")]


@app.get("/api/matches")
def list_matches():
    out = []
    for m in rows("SELECT * FROM matches ORDER BY score DESC"):
        lost = load(rows("SELECT * FROM items WHERE id=?", (m["lost_id"],))[0])
        found = load(rows("SELECT * FROM items WHERE id=?", (m["found_id"],))[0])
        out.append({**m, "breakdown": json.loads(m["breakdown"]), "handoff": json.loads(m["handoff"]) if m["handoff"] else None,
                    "lost": public(lost), "found": public(found),
                    # questions (never answers) are shown only once the match is notified
                    "questions": [q for q, _ in found["qa"]] if m["status"] == "notified" else [],
                    "attempts_left": MAX_TRIES - m["tries"]})
    return out


def get_match(mid):
    r = rows("SELECT * FROM matches WHERE id=?", (mid,))
    if not r: raise HTTPException(404, "Match not found")
    return r[0]


class Answers(BaseModel):
    answers: List[str]


@app.post("/api/matches/{mid}/verify")
def verify(mid: str, body: Answers):
    m = get_match(mid)
    if m["status"] != "notified": raise HTTPException(409, f"Match is {m['status']}, cannot verify")
    found = load(rows("SELECT * FROM items WHERE id=?", (m["found_id"],))[0])
    ok = sum(ai.judge(q, a, body.answers[i] if i < len(body.answers) else "") for i, (q, a) in enumerate(found["qa"]))
    ratio, tries = ok / len(found["qa"]), m["tries"] + 1
    status = "verified" if ratio >= PASS_RATIO else "blocked" if tries >= MAX_TRIES else "notified"
    run("UPDATE matches SET tries=?, status=? WHERE id=?", (tries, status, mid))
    if status == "verified":
        event("Verify", f"Ownership of “{found['title']}” verified."); notify(f"finder:{found['id']}", "Owner verified. Choose a handoff point and time.")
    elif status == "blocked":
        event("Verify", f"Claim on “{found['title']}” locked after {MAX_TRIES} failed attempts; flagged for review.")
    else:
        event("Verify", f"Answers did not match (attempt {tries}/{MAX_TRIES}).")
    return {"status": status, "attempts_left": max(0, MAX_TRIES - tries)}  # never reveals ratio or answers


class Handoff(BaseModel):
    point: str
    slot: str


@app.post("/api/matches/{mid}/handoff")
def handoff(mid: str, body: Handoff):
    m = get_match(mid)
    if m["status"] != "verified": raise HTTPException(409, "Ownership must be verified first")
    h = {"point": body.point, "slot": body.slot, "code": f"{random.SystemRandom().randrange(10**6):06d}"}
    run("UPDATE matches SET status='scheduled', handoff=? WHERE id=?", (json.dumps(h), mid))
    for who in (f"owner:{m['lost_id']}", f"finder:{m['found_id']}"):
        notify(who, f"Handoff booked: {h['point']}, {h['slot']}. Code {h['code']}.")
    event("Handoff", f"Scheduled at {h['point']}, {h['slot']}; one-time code issued.")
    return h


@app.post("/api/matches/{mid}/recover")
def recover(mid: str):
    m = get_match(mid)
    if m["status"] != "scheduled": raise HTTPException(409, "Handoff must be scheduled first")
    run("UPDATE matches SET status='recovered' WHERE id=?", (mid,))
    run("UPDATE items SET closed=1 WHERE id IN (?,?)", (m["lost_id"], m["found_id"]))
    run("UPDATE matches SET status='closed' WHERE id!=? AND status!='recovered' AND (lost_id=? OR found_id=?)", (mid, m["lost_id"], m["found_id"]))
    event("Closed", "Item recovered; reports closed and other candidates withdrawn.")
    return {"status": "recovered"}


@app.get("/api/log")
def get_log(): return rows("SELECT * FROM events ORDER BY id DESC LIMIT 200")


@app.get("/api/notifications")
def get_notes(): return rows("SELECT * FROM notifications ORDER BY id DESC LIMIT 200")


@app.get("/api/photo/{name}")
def photo(name: str):
    p = UPLOADS / Path(name).name
    if not p.exists(): raise HTTPException(404)
    return FileResponse(p)


@app.post("/api/dev/seed")
def seed():
    if os.getenv("DEV") != "1": raise HTTPException(404)
    now = datetime.now(timezone.utc).timestamp()
    demo = [("Black smartphone", "phone", "Black smartphone with cracked screen protector, found on a bench", "Central Station", 10.000, 20.000, 5, [["What is on the lock screen?", "golden retriever puppy"]]),
            ("Blue rucksack", "bag", "Navy blue rucksack with laptop sleeve and a panda keychain", "City Library", 10.009, 20.0225, 20, [["What is attached to the zipper?", "panda keychain"]]),
            ("Keys with red tag", "keys", "Set of keys on a ring with a red tag", "Riverside Park", 9.982, 20.036, 8, [["What is written on the tag?", "Flat 4B"]])]
    for t, c, d, loc, la, ln, ago, qa in demo:
        create_item("found", t, c, d, loc, la, ln, datetime.fromtimestamp(now - ago * 3600).isoformat(), "", "", json.dumps(qa), None)
    return {"seeded": len(demo)}


@app.get("/")
def index(): return FileResponse(FRONT / "index.html")
app.mount("/static", StaticFiles(directory=FRONT), name="static")
