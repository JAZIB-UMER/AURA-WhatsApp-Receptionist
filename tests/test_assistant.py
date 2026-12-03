"""The AI agent (app/services/assistant.py): its tools, the safety rules kept in code, the reply checks and the
fallback to the classic engine. Offline: the LLM is a script of answers, the calendar and Redis are fakes.

Run:  python tests/test_assistant.py
"""
import json
import os
import sys
import tempfile
import types
from datetime import timedelta

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
os.environ["AURA_DB"] = os.path.join(tempfile.mkdtemp(), "assistant_test.db")   # never touch the real database


def mod(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


class FakeRedis(dict):
    def setex(s, k, t, v): s[k] = v
    def set(s, k, v, nx=False, ex=None):
        if nx and k in s:
            return None
        s[k] = v
        return True
    def get(s, k): return dict.get(s, k)
    def delete(s, *ks): [s.pop(k, None) for k in ks]
    def lpush(s, k, v): s.setdefault(k, []).insert(0, v)


class FakeSched:
    def __init__(s, *a, **k): pass
    def start(s): pass
    def add_job(s, *a, **k): pass
    def remove_job(s, i): pass


class RequestException(Exception):
    pass


class ConnectionError_(RequestException):
    pass


REDIS = FakeRedis()
mod("redis", Redis=lambda **kw: REDIS)
mod("apscheduler"); mod("apscheduler.schedulers")
mod("apscheduler.schedulers.background", BackgroundScheduler=FakeSched)
mod("dotenv", load_dotenv=lambda *a, **k: None)
mod("requests", RequestException=RequestException, ConnectionError=ConnectionError_, post=None)
mod("google"); mod("google.oauth2", service_account=None)
mod("googleapiclient"); mod("googleapiclient.discovery", build=None)

from app.services import agent, assistant, config, db, escalation, nlu, reminder  # noqa: E402
from app.services.datetime_parser import today_pkt  # noqa: E402

checks = []


def check(name, cond, detail=""):
    checks.append(bool(cond))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + ("" if cond else f"  -> {detail}"))


# ---------------------------------------------------------------- fakes: calendar, alerts, classic engine's model
BUSY = {}            # date -> [(start, end)]
EVENTS = {}
ALERTS = []


def fake_book(**kw):
    eid = f"EV{len(EVENTS) + 1}"
    EVENTS[eid] = kw
    return {"success": True, "event_id": eid}


def fake_cancel(event_id, calendar_id=None):
    EVENTS.pop(event_id, None)
    return True


assistant.get_busy = agent.get_busy = lambda d, cal=None: list(BUSY.get(d, []))
agent.book_appointment = fake_book
agent.cancel_appointment = reminder.cancel_appointment = fake_cancel
escalation.send_message = lambda phone, text, session=None: ALERTS.append(text) or True
escalation.send_email = lambda to, subject, body: True
nlu.intent_model.predict = lambda text: ("greeting", 0.99) if "salam" in text.lower() else ("book_appointment", 0.4)
REAL_ASK_GEMINI = nlu._ask_gemini
nlu._ask_gemini = lambda text: {}
nlu.entity_model.extract = lambda text, name_needs_cue=True: None

# ---------------------------------------------------------------- fake LLM: a script of answers
SCRIPT = []          # each item: a dict message, or a function(messages) -> dict message, or None (provider fails)
SEEN = []            # the messages list of every call


def fake_complete(provider, messages, can_switch=False):
    SEEN.append(json.loads(json.dumps(messages)))
    if not SCRIPT:
        raise AssertionError("the fake LLM ran out of scripted answers")
    item = SCRIPT.pop(0)
    return item(messages) if callable(item) else item


assistant._complete = fake_complete
assistant._configured = lambda: [("fake", "http://fake", "key", "model")]
config.save({"conversation_mode": "ai"})        # these tests are about the AI agent mode (Hybrid: test_hybrid.py)


def tool(tool_name, **args):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": f"call_{tool_name}_{len(SEEN)}", "type": "function", "function": {"name": tool_name, "arguments": json.dumps(args)}}]}


def say(text):
    return {"role": "assistant", "content": text}


# ---------------------------------------------------------------- a test business (open every day 10 AM - 8 PM)
bid = db.create_business("Glow Salon", "glow", "secret1", business_type="Salon", whatsapp_session="s1",
                         calendar_id="glow@cal", owner_phone="03001111111", open_days=[0, 1, 2, 3, 4, 5, 6],
                         open_time="10:00", close_time="20:00",
                         custom_questions=[{"question": "Aap ki age?", "type": "number", "required": True}])
db.replace_services(bid, [{"name": "Haircut", "price": 500, "duration_min": 30},
                          {"name": "Pedicure", "price": 2000, "duration_min": 30}])
SALON = db.get_business(bid)
DAY = (today_pkt() + timedelta(days=2)).isoformat()
SERVICES = db.list_services(bid)


def new_turn(phone, message, history=(), turn_no=1, draft=None, lang="ur"):
    convo = {"turn": turn_no, "history": [{"role": "user", "content": m} for m in history], "draft": draft}
    return assistant.Turn(SALON, phone, message, SERVICES, convo, lang)


def reset(phone):
    for key in list(REDIS):
        if phone in key:
            REDIS.pop(key)


# ================================================================= tools
print("check_availability")
t = new_turn("p1", "kal")
r = t.check_availability({"date": DAY, "service": "Haircut"})
check("lists free times of an open day", r.get("open") and r["free_windows"] and r["some_free_start_times"])
r = t.check_availability({"date": DAY, "time": "18:00", "service": "Haircut"})
check("a free time is free", r.get("free") is True and r["time"] == "6:00 PM")
from datetime import datetime  # noqa: E402
from app.services.datetime_parser import PKT  # noqa: E402
start = datetime.fromisoformat(f"{DAY}T18:00").replace(tzinfo=PKT)
BUSY[DAY] = [(start, start + timedelta(minutes=30))]
r = t.check_availability({"date": DAY, "time": "18:00", "service": "Haircut"})
check("a booked time is not free, with the nearest free times", r.get("free") is False
      and r["reason"] == "already booked" and r["nearest_free"]["times"])
r = t.check_availability({"date": DAY, "time": "21:00"})
check("after closing time -> outside opening hours", r.get("free") is False and "opening hours" in r["reason"])
BUSY.clear()
check("a past date is refused", "past" in t.check_availability({"date": "2020-01-01"}).get("error", ""))
check("an unknown service is refused with the list", "Haircut" in t.check_availability(
    {"date": DAY, "service": "Massage"}).get("error", ""))
check("natural dates/times still work ('6 pm')", t.check_availability(
    {"date": DAY, "time": "6 pm"}).get("time") == "6:00 PM")
assistant.get_busy = lambda d, cal=None: None
check("calendar unreadable -> calendar_unavailable", t.check_availability({"date": DAY})["error"] == "calendar_unavailable")
assistant.get_busy = agent.get_busy

print("prepare_booking: only what the customer really said")
args = {"service": "Haircut", "date": DAY, "time": "18:00", "name": "Ali Raza", "answers": ["28"]}
t = new_turn("p2", "28", history=["kal haircut", "6 baje", "Ali Raza"])
r = t.prepare_booking(args)
check("all details known -> ok, with the details to show", r.get("ok") and r["details"]["price"] == "Rs 500"
      and r["details"]["Aap ki age?"] == "28")
check("the draft remembers the turn it was shown in", t.convo["draft"]["turn"] == 1 and t.prepared)
t = new_turn("p2", "28", history=["kal haircut", "6 baje"])
r = t.prepare_booking(args)
check("a name the customer never wrote is refused (no made-up names)",
      not r.get("ok") and any("name" in p for p in r["fix_these"]))
t = new_turn("p2", "Ali Raza", history=["kal haircut 6 baje"])
r = t.prepare_booking({**args, "answers": ["25"]})
check("an answer the customer never gave is refused (the AI invented '25' in a real run)",
      not r.get("ok") and any("hasn't given this answer" in p for p in r["fix_these"]))
r = t.prepare_booking({**args, "answers": ["[age will be filled]"]})
check("a placeholder answer is refused", not r.get("ok"))
t = new_turn("p2", "Ali Raza", history=["kal haircut 6 baje"])
r = t.prepare_booking({**args, "answers": []})
check("a missing required answer -> ask the customer", not r.get("ok")
      and any("not answered yet" in p for p in r["fix_these"]))
t = new_turn("p2", "28 saal", history=["kal haircut 6 baje", "Ali Raza"])
check("'28 saal' passed as '28 years' still counts (the number matters)",
      t.prepare_booking({**args, "answers": ["28 years"]}).get("ok"))
t = new_turn("p2", "Ali Raza", history=["Haircut kal 6 baje"])
r = t.prepare_booking({**args, "answers": ["Ali Raza"]})
check("the name isn't accepted as the answer to another question", not r.get("ok"))
t = new_turn("p2", "Ali Raza", history=["Haircut kal 6 baje", "28"])
check("lowercase names are tidied ('ali raza' -> 'Ali Raza')",
      t.prepare_booking({**args, "name": "ali raza"}) and t.convo["draft"]["name"] == "Ali Raza")
BUSY[DAY] = [(start, start + timedelta(minutes=30))]
t = new_turn("p2", "28", history=["kal haircut", "6 baje", "Ali Raza"])
r = t.prepare_booking(args)
check("a taken time can't be prepared (free times offered instead)",
      not r.get("ok") and r["time_not_free"]["nearest_free"])
BUSY.clear()

print("confirm_booking: only after the customer saw the details and agreed")
draft_turn = new_turn("p3", "28", history=["kal haircut", "6 baje", "Ali Raza"])
draft_turn.prepare_booking(args)
draft = draft_turn.convo["draft"]
t = new_turn("p3", "28", history=["kal haircut", "6 baje", "Ali Raza"], turn_no=1, draft=dict(draft))
check("in the same message the details were prepared -> refused",
      "hasn't seen" in t.confirm_booking({}).get("error", "") and not EVENTS)
for message, why in [("shukriya", "thanks is not a yes"), ("nahi", "a no"), ("haan lekin 7 baje", "another time"),
                     ("rehne do", "stop")]:
    t = new_turn("p3", message, turn_no=2, draft=dict(draft))
    check(f"'{message}' -> refused ({why})", t.confirm_booking({}).get("error") and not EVENTS)
t = new_turn("p3", "haan kar do", turn_no=2, draft=dict(draft))
r = t.confirm_booking({})
booking = db.upcoming_bookings(bid, "p3")
check("'haan kar do' in the next message -> booked", r.get("ok") and len(booking) == 1 and len(EVENTS) == 1
      and booking[0]["answers"] == {"Aap ki age?": "28"} and t.booked and t.convo["draft"] is None)
t = new_turn("p3", "haan", turn_no=3, draft=None)
check("confirming twice is impossible (no draft left)", "no booking is prepared" in t.confirm_booking({})["error"])

t = new_turn("p4", "yes", turn_no=2, draft={**draft, "turn": 1})
BUSY[DAY] = [(start, start + timedelta(minutes=30))]
r = t.confirm_booking({})
check("the slot was taken meanwhile -> not booked, free times offered", not r.get("ok")
      and "time_not_free_any_more" in r and not db.upcoming_bookings(bid, "p4"))
BUSY.clear()

print("re-preparing the same details keeps 'already shown'")
t = new_turn("p5", "haan", history=["kal haircut", "6 baje", "Ali Raza", "28"], turn_no=2, draft={**draft, "turn": 1})
r = t.prepare_booking(args)
check("identical details -> the customer already saw them", t.convo["draft"]["turn"] == 1
      and "already seen" in r["next"])
r = t.confirm_booking({})
check("... so 'haan' can confirm them in this message", r.get("ok"))
t = new_turn("p6", "7 baje kar do", history=["kal haircut", "6 baje", "Ali Raza", "28", "7"], turn_no=2,
             draft={**draft, "turn": 1})
t.prepare_booking({**args, "time": "19:00"})
check("changed details -> new, must be shown again", t.convo["draft"]["turn"] == 2
      and "hasn't seen" in t.confirm_booking({}).get("error", ""))

print("moving and cancelling")
old = db.upcoming_bookings(bid, "p3")[0]
t = new_turn("p3", "7 baje kar dein", turn_no=4)
check("moving someone else's booking is refused", "not one of" in t.prepare_booking(
    {**args, "time": "19:00", "reschedule_booking_id": db.upcoming_bookings(bid, "p5")[0]["id"]}).get("error", ""))
r = t.prepare_booking({"date": DAY, "time": "19:00", "reschedule_booking_id": old["id"]})
check("moving own booking: service, name and answers carried over", r.get("ok") and r["details"]["name"] == "Ali Raza"
      and r["details"]["service"] == "Haircut" and "moving_from" in r["details"])
t2 = new_turn("p3", "haan", turn_no=5, draft=t.convo["draft"])
r = t2.confirm_booking({})
check("moved: new time booked, old one marked rescheduled", r.get("ok") and "moved_from" in r
      and db.get_booking(old["id"])["status"] == "rescheduled" and db.upcoming_bookings(bid, "p3")[0]["time"] == "19:00")
moved = db.upcoming_bookings(bid, "p3")[0]
t = new_turn("p3", "cancel kar dein", turn_no=6)
check("cancelling an unknown id is refused, with the real ones", "#" in t.prepare_cancel({"booking_ids": [999]})["error"])
r = t.prepare_cancel({"booking_ids": [moved["id"]]})
check("prepare_cancel -> asks first, nothing cancelled", r.get("ok") and db.get_booking(moved["id"])["status"] == "booked")
check("confirm_cancel in the same message -> refused", "hasn't seen" in t.confirm_cancel({}).get("error", ""))
t2 = new_turn("p3", "haan cancel kar do", turn_no=7, draft=t.convo["draft"])
r = t2.confirm_cancel({})
check("'haan cancel kar do' next -> cancelled", r.get("ok") and db.get_booking(moved["id"])["status"] == "cancelled")

print("escalation")
t = new_turn("p7", "owner se baat karni hai")
n = len(ALERTS)
t.escalate_to_owner({"reason": "wants the owner"})
t.escalate_to_owner({"reason": "again"})
check("the owner is alerted once, not twice", len(ALERTS) == n + 1)

print("bad tool calls never crash")
t = new_turn("p8", "x")
check("unknown tool -> error", "no tool" in t.call("delete_everything", "{}")["error"])
check("broken JSON -> error", "valid JSON" in t.call("check_availability", "{not json")["error"])
check("wrong argument types -> handled", "error" in t.call("prepare_cancel", json.dumps({"booking_ids": "abc"})))

# ================================================================= reply checks
print("replies are checked before they are sent")
t = new_turn("p9", "kal haircut")
check("Hindi script is refused", assistant._reply_problem(t, "जी हाँ, कल शाम 6 बजे") is not None)
t_en = new_turn("p9", "can I book a haircut", lang="en")
check("an English customer must get English", assistant._reply_problem(
    t_en, "Ji haan, kal haircut ho sakta hai, aap ka naam kya hai?") is not None)
check("an English reply to an English customer passes", assistant._reply_problem(
    t_en, "Sure! What time would suit you tomorrow?") is None)
check("an invented price is refused", "not one of the listed prices" in assistant._reply_problem(
    t, "Haircut sirf Rs 300 ka hai") or "")
check("listed prices pass ('Rs 2,000')", assistant._reply_problem(t, "Pedicure Rs 2,000 ka hai.") is None)
check("'booked' without a booking is refused (even as *confirm* ho gaya)",
      assistant._reply_problem(t, "Aapka appointment *confirm* ho gaya hai!") is not None)
check("'shift kar diya' without moving is refused (found in a real run)",
      assistant._reply_problem(t, "Pedicure ko 5 PM par shift kar diya hai.") is not None)
check("asking to confirm details that weren't prepared is refused (found in a real run)",
      "without prepare_booking" in (assistant._reply_problem(t, "• Haircut\n• Kal 6 PM\n\nConfirm kar doon?") or ""))
check("asking to confirm a cancellation that wasn't prepared is refused",
      "prepare_cancel" in (assistant._reply_problem(t, "Please confirm you want to cancel the Haircut?") or ""))
check("normal questions pass ('Kaunsa time theek rahega?')", assistant._reply_problem(t, "Kaunsa time theek rahega?") is None)
check("formatting tidied for WhatsApp", assistant._tidy("**Haircut**\n---\n- 6 PM\n\n\n\nOk") == "*Haircut*\n\n• 6 PM\n\nOk")

# ================================================================= whole messages through process_message
print("whole conversations through process_message (AI mode)")
reset("c1")
SCRIPT[:] = [say("Wa alaikum assalam! Hum aap ki kya madad kar sakte hain?")]
out = agent.process_message(SALON, "c1", "Assalam o alaikum")
check("the AI's words are the reply (no template)", out == "Wa alaikum assalam! Hum aap ki kya madad kar sakte hain?")
check("the system prompt has the real facts (services, prices, dates)", "Haircut | Rs 500 | 30 min" in SEEN[-1][0]["content"]
      and DAY in SEEN[-1][0]["content"] and "Aap ki age?" in SEEN[-1][0]["content"])

SCRIPT[:] = [tool("check_availability", date=DAY, time="18:00", service="Haircut"),
             say("Ji, 6 baje free hai. Aap ka naam?")]
agent.process_message(SALON, "c1", "kal haircut 6 baje")
check("tool results go back to the AI", SEEN[-1][-1]["role"] == "tool" and '"free": true' in SEEN[-1][-1]["content"])
SCRIPT[:] = [say("Shukriya Ali bhai! Aap ki age?")]
agent.process_message(SALON, "c1", "Ali Raza")
SCRIPT[:] = [tool("prepare_booking", service="Haircut", date=DAY, time="18:00", name="Ali Raza", answers=["28"]),
             tool("confirm_booking"),
             say("Ye details theek hain? Haircut, 6 PM, Rs 500. Confirm kar doon?")]
agent.process_message(SALON, "c1", "28")
check("the AI can't confirm in the same message it prepared in", not db.upcoming_bookings(bid, "c1")
      and "hasn't seen" in SEEN[-1][-1]["content"])
SCRIPT[:] = [tool("confirm_booking"), say("✅ Ho gaya! Haircut kal 6 PM. Shukriya!")]
out = agent.process_message(SALON, "c1", "haan kar do")
check("'haan kar do' next -> booked, and the AI's own words confirm it",
      len(db.upcoming_bookings(bid, "c1")) == 1 and out.startswith("✅ Ho gaya"))
memory = json.loads(REDIS.get(f"ai:{bid}:c1"))
check("the chat is remembered for the next message (no AI notes in it)", memory["history"][-2]["content"] == "haan kar do"
      and memory["turn"] == 5)

print("a wrong reply gets one retry")
SCRIPT[:] = [say("Booking ho gayi ✅"), say("Hum ne abhi booking nahi ki. Kaunsa time theek rahega?")]
reset("c2")
out = agent.process_message(SALON, "c2", "kal 5 baje pedicure")
check("a false 'booked' is never sent; the corrected reply is",
      "Booking ho gayi" not in out and "[AURA check" in SEEN[-1][-1]["content"])
SCRIPT[:] = [say("Booking ho gayi ✅"), say("Booking ho gayi ✅")]
REDIS.delete(f"lastreply:{bid}:c3")
reset("c3")
out = agent.process_message(SALON, "c3", "Assalam o alaikum")
check("still wrong after the retry -> the classic engine answers instead", "Booking ho gayi" not in out and out)

print("when no AI answers, the classic engine does")
reset("c4")
SCRIPT[:] = [None]
out = agent.process_message(SALON, "c4", "Assalam o alaikum")
check("provider down -> AURA still replies (classic)", "madad" in out.lower() or "salam" in out.lower())
check("... and the AI will know that exchange later", json.loads(REDIS.get(f"ai:{bid}:c4"))["history"][-1]["content"] == out)

reset("c5")
SCRIPT[:] = [tool("prepare_booking", service="Haircut", date=DAY, time="18:00", name="Sara", answers=["30"]), None]
agent.process_message(SALON, "c5", "Sara, 30, kal 6 baje haircut")
check("provider failed after preparing -> the unseen draft is dropped",
      json.loads(REDIS.get(f"ai:{bid}:c5") or "{}").get("draft") is None)

reset("c6")
d6 = {**draft, "turn": 1, "name": "Sara Khan", "answers": {"Aap ki age?": "31"}}
REDIS.setex(f"ai:{bid}:c6", 100, json.dumps({"turn": 1, "history": [], "draft": d6}))
SCRIPT[:] = [tool("confirm_booking"), None]
out = agent.process_message(SALON, "c6", "yes please")
check("provider failed AFTER booking -> the customer is still told it's booked",
      out.startswith("✅") and len(db.upcoming_bookings(bid, "c6")) == 1)

print("an AI outage in the middle of a chat (replays a real WhatsApp chat)")
reset("c10")
d10 = {**draft, "turn": 1, "time": "12:00", "name": "Uzair", "answers": {"Aap ki age?": "20"}}
REDIS.setex(f"ai:{bid}:c10", 100, json.dumps({"turn": 3, "history": [{"role": "user", "content": "Uzair, 20"}],
                                               "draft": d10}))
SCRIPT[:] = [None]
out = agent.process_message(SALON, "c10", "Booking he confirm krdein")
check("AI down + a clear yes to details already shown -> booked in code (not a new 'Kaunsi service?')",
      out.startswith("✅") and "Kaunsi service" not in out and len(db.upcoming_bookings(bid, "c10")) == 1)

reset("c11")
from app.services import llm  # noqa: E402
ai_calls = []
real_groq, nlu._ask_gemini = llm._groq, REAL_ASK_GEMINI
llm._groq = lambda *a, **k: ai_calls.append(1) or {}
SCRIPT[:] = [None]
agent.process_message(SALON, "c11", "koi discount hy")
check("the classic fallback makes no AI calls (a slow Gemini made a real chat hang 20 s)", ai_calls == [])
llm._groq, nlu._ask_gemini = real_groq, lambda text: {}

reset("c12")
SCRIPT[:] = [None]
agent.process_message(SALON, "c12", "haircut kal 6 baje")
from app.services.state import get_state  # noqa: E402
check("during the outage the classic engine started a booking", get_state(bid, "c12")["intent"] == "book_appointment")
SCRIPT[:] = [say("Ji, Haircut kal 6 baje. Aap ka naam?")]
out = agent.process_message(SALON, "c12", "acha")
check("AI back -> the AI answers again (not stuck in classic templates)", out == "Ji, Haircut kal 6 baje. Aap ka naam?"
      and get_state(bid, "c12")["intent"] is None)
check("... and it knows what was said during the outage", "haircut kal 6 baje" in json.dumps(SEEN[-1]))

reset("c13")
d13 = {**draft, "turn": 1, "time": "13:00", "name": "Ali Raza", "answers": {"Aap ki age?": "28"}}
REDIS.setex(f"ai:{bid}:c13", 100, json.dumps({"turn": 1, "history": [], "draft": d13}))
SCRIPT[:] = [tool("prepare_booking", service="Haircut", date=DAY, time="13:00", name="Ali Raza", answers=["28"]), None]
agent.process_message(SALON, "c13", "hmm")
check("a failed message keeps the details the customer already saw", (json.loads(REDIS.get(f"ai:{bid}:c13"))
                                                                    .get("draft") or {}).get("time") == "13:00")

t = new_turn("p9", "kab open hote ho?")
t.context = "Open: Mon–Sat, 10:00 AM – 8:00 PM"
check("a wrong time is refused ('raat 8:00 AM' in a real chat)",
      "8:00 AM" in (assistant._reply_problem(t, "Hum 10:00 AM se raat 8:00 AM tak open hain.") or ""))
check("the right times pass", assistant._reply_problem(t, "Hum 10:00 AM se 8:00 PM tak open hain.") is None)

print("the admin's switch, restart and memory limits")
config.save({"conversation_mode": "classic"})
reset("c7")
SCRIPT[:] = []
out = agent.process_message(SALON, "c7", "Assalam o alaikum")
check("classic mode -> the AI isn't asked at all", out and not SCRIPT and REDIS.get(f"ai:{bid}:c7") is None)
config.save({"conversation_mode": "ai"})

REDIS.setex(f"ai:{bid}:c8", 100, json.dumps({"turn": 3, "history": [{"role": "user", "content": "x"}], "draft": None}))
SCRIPT[:] = [say("Ji, nayi shuruaat. Kya madad karein?")]
agent.process_message(SALON, "c8", "menu")
check("'menu' starts the AI conversation afresh", json.loads(REDIS.get(f"ai:{bid}:c8"))["turn"] == 1)

REDIS.setex(f"ai:{bid}:c9", 100, json.dumps({"turn": 30, "draft": None, "history": [
    {"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(40)]}))
SCRIPT[:] = [say("Ji?")]
agent.process_message(SALON, "c9", "hello")
check(f"only the last {assistant.HISTORY_LIMIT} messages are kept",
      len(json.loads(REDIS.get(f"ai:{bid}:c9"))["history"]) == assistant.HISTORY_LIMIT)

print("rate limits")


class Resp:
    def __init__(self, code, headers=None, body=None):
        self.status_code, self.headers, self._body = code, headers or {}, body or {}
        self.text = json.dumps(self._body)
    def json(self): return self._body


import importlib  # noqa: E402
fresh = importlib.reload(assistant)          # the real _complete again (the fakes above replaced it)
calls, slept = [], []
ok_body = {"choices": [{"message": {"role": "assistant", "content": "hi", "reasoning": "thinking"}}],
           "usage": {"total_tokens": 10}}
sys.modules["requests"].post = lambda *a, **k: (calls.append(1), Resp(429, {"retry-after": "3"}) if len(calls) == 1
                                                else Resp(200, body=ok_body))[1]
fresh.time = types.SimpleNamespace(sleep=lambda s: slept.append(s), monotonic=fresh.time.monotonic)
out = fresh._complete(("groq", "u", "k", "openai/gpt-oss-120b"), [], can_switch=False)
check("a short rate limit is waited out when no other provider can help", out == {"role": "assistant", "content": "hi"}
      and slept and len(calls) == 2)
calls.clear()
out = fresh._complete(("groq", "u", "k", "m"), [], can_switch=True)
check("... but with Gemini available it switches at once (faster), resting Groq at most 30 s", out is None
      and len(calls) == 1 and 0 < llm.resting("groq") <= fresh.MAX_REST)
llm._unavailable_until["groq"] = 0.0


def dropped_then_ok(*a, **k):
    calls.append(1)
    if len(calls) == 1:
        raise ConnectionError_("Connection aborted.")
    return Resp(200, body=ok_body)


calls.clear()
sys.modules["requests"].post = dropped_then_ok
out = fresh._complete(("gemini", "u", "k", "m"), [])
check("a dropped connection is retried once (Gemini dropped one in a real chat)", out and len(calls) == 2)


def timeout(*a, **k):
    raise RequestException("Read timed out")


sys.modules["requests"].post = timeout
out = fresh._complete(("gemini", "u", "k", "m"), [])
check("a timeout -> no reply, and Gemini rests so the next message doesn't wait on it again",
      out is None and llm.resting("gemini") > 0)

print(f"\n{sum(checks)}/{len(checks)} checks passed")
sys.exit(0 if all(checks) else 1)
