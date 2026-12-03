"""Hybrid mode (CALM-style, the default): trained models + the step-by-step engine decide, ONE AI call per message
gives the reply a natural voice (app/services/responder.py). Offline: the AI, calendar and Redis are fakes.

Run:  python tests/test_hybrid.py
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
os.environ["AURA_DB"] = os.path.join(tempfile.mkdtemp(), "hybrid_test.db")   # never touch the real database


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


class FakeSched:
    def __init__(s, *a, **k): pass
    def start(s): pass
    def add_job(s, *a, **k): pass
    def remove_job(s, i): pass


class RequestException(Exception):
    pass


REDIS = FakeRedis()
mod("redis", Redis=lambda **kw: REDIS)
mod("apscheduler"); mod("apscheduler.schedulers")
mod("apscheduler.schedulers.background", BackgroundScheduler=FakeSched)
mod("dotenv", load_dotenv=lambda *a, **k: None)
mod("requests", RequestException=RequestException, ConnectionError=RequestException, post=None)
mod("google"); mod("google.oauth2", service_account=None)
mod("googleapiclient"); mod("googleapiclient.discovery", build=None)

from app.services import agent, config, db, llm, nlu, reminder, responder  # noqa: E402
from app.services.datetime_parser import today_pkt  # noqa: E402
from app.services.state import get_state  # noqa: E402

checks = []


def check(name, cond, detail=""):
    checks.append(bool(cond))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + ("" if cond else f"  -> {detail}"))


# ---------------------------------------------------------------- fakes
EVENTS = {}
agent.get_busy = lambda d, cal=None: []
agent.book_appointment = lambda **kw: (EVENTS.update({f"EV{len(EVENTS) + 1}": kw}), {"success": True,
                                                                                    "event_id": f"EV{len(EVENTS)}"})[1]
agent.cancel_appointment = reminder.cancel_appointment = lambda event_id, calendar_id=None: True
agent.confirmation_meaning = lambda text: {}


def fake_predict(text):
    t = text.lower()
    if "salam" in t or "hello" in t:
        return "greeting", 0.99
    if "cancel" in t:
        return "cancel_booking", 0.99
    if "book" in t or "appointment" in t:
        return "book_appointment", 0.98
    return "book_appointment", 0.40


nlu.intent_model.predict = fake_predict
nlu._ask_gemini = lambda text: {}
nlu.entity_model.extract = lambda text, name_needs_cue=True: None

AI_CALLS = []                      # every prompt sent to the (fake) AI
REWRITE = {"fn": None}             # how the fake AI rewrites a prepared reply: fn(prepared) -> reply


def prepared_of(prompt):
    return prompt.split("<<<\n", 1)[1].rsplit("\n>>>", 1)[0]


def fake_ask_json(prompt, temperature=0.2):
    if llm.is_offline() or llm.resting("groq"):        # like the real ask_json: no call offline / while resting
        return {}
    AI_CALLS.append(prompt)
    if "PREPARED REPLY" in prompt:
        return {"reply": REWRITE["fn"](prepared_of(prompt))} if REWRITE["fn"] else {}
    if prompt.startswith("Translate"):
        return {"text": prompt.split("Message:\n", 1)[1].split("\n\nAnswer with JSON", 1)[0]
                .replace("Kaunsi service chahiye?", "Which service would you like?")}
    if "Customer's message:" in prompt:                # the side-answer call (only as a fallback)
        return {"reply": "Haircut sab se sasti hai, Rs 500.", "understood": True}
    return {}


llm.ask_json = fake_ask_json
config.save({"groq_api_key": "gsk_test_key_for_offline_tests", "conversation_mode": "hybrid"})


def natural(prepared):
    """A good rewrite: friendlier words around the same facts."""
    return ("Ji zaroor! 😊\n" + prepared.replace("[[ANSWER]]", "Hum samajhte hain, Haircut sirf Rs 500 ka hai.")
            .replace("Kaunsi service chahiye?", "Aap kaunsi service lena chahenge?"))


# ---------------------------------------------------------------- a business open every day, 10 AM - 8 PM
bid = db.create_business("Glow Salon", "glow", "secret1", business_type="Salon", whatsapp_session="s1",
                         calendar_id="glow@cal", owner_phone="03001111111", open_days=[0, 1, 2, 3, 4, 5, 6],
                         open_time="10:00", close_time="20:00")
db.replace_services(bid, [{"name": "Haircut", "price": 500, "duration_min": 30},
                          {"name": "Pedicure", "price": 2000, "duration_min": 30}])
SALON = db.get_business(bid)
SERVICES = db.list_services(bid)


def chat(phone, message):
    AI_CALLS.clear()
    return agent.process_message(SALON, phone, message)


# ================================================================= one natural reply per message
print("one AI call per message gives the engine's reply a natural voice")
REWRITE["fn"] = natural
out = chat("h1", "Assalam o alaikum")
check("Hybrid is the default mode", config.get("conversation_mode") == "hybrid")
check("a greeting -> the rewritten (natural) reply", out.startswith("Ji zaroor! 😊") and "• Appointment booking" in out)
check("exactly one AI call", len(AI_CALLS) == 1, len(AI_CALLS))
check("the prompt is small (fits the free tier: ~8 messages a minute)", len(AI_CALLS[0]) < 3500, len(AI_CALLS[0]))

out = chat("h1", "haircut book karni hai")
check("the engine still decides the step (asks the day), the AI only words it",
      "Kab aana chahenge" in out or "Kis din" in out and get_state(bid, "h1")["collected"]["service"] == "Haircut")
check("... in one call, with the recent chat in the prompt", len(AI_CALLS) == 1 and "Assalam o alaikum" in AI_CALLS[0])

out = chat("h1", "Rates boht zaida hein")
check("a price complaint mid-booking -> answered inside the same single call", len(AI_CALLS) == 1
      and "Haircut sirf Rs 500" in out and "[[ANSWER]]" not in out, out)
check("... and it doesn't count as a failed turn", get_state(bid, "h1")["failed_turns"] == 0)
check("... the prompt told the AI to answer it from the facts", "Replace [[ANSWER]]" in AI_CALLS[0])

day = (today_pkt() + timedelta(days=2)).isoformat()
from app.services.datetime_parser import describe  # noqa: E402
weekday = describe(day, "12:00").split()[0]
chat("h1", f"{weekday} 6 baje")
out = chat("h1", "Ali Raza")
check("the summary keeps every detail", "• Service: Haircut (Rs 500)" in out and "Ali Raza" in out and "6:00 PM" in out,
      out)
out = chat("h1", "haan")
booking = db.upcoming_bookings(bid, "h1")
check("'haan' -> booked by the engine (not by the AI)", len(booking) == 1 and booking[0]["time"] == "18:00"
      and "✅" in out)

# ================================================================= the checks on a rewrite
print("a rewrite must keep every fact")
summary = ("*Ye booking confirm kar doon?*\n• Service: Haircut (Rs 500)\n• Waqt: Friday 4 Dec, 5:15 PM\n"
           "• Naam: Ali Raza\n\nReply *yes* — ya batayein kya change karna hai.")
good = ("Ali bhai, ye details dekh lein:\n• Service: Haircut (Rs 500)\n• Time: Friday, 4 Dec at 5:15 PM\n"
        "• Name: Ali Raza\n\nConfirm kar doon?")
P = lambda rewrite, prepared=summary, lang="ur": responder.problem(prepared, rewrite, SERVICES, lang, SALON)  # noqa
check("natural wording with the same facts passes", P(good) is None, P(good))
check("a changed price is refused", P(good.replace("Rs 500", "Rs 400")) is not None)
check("a changed time is refused", P(good.replace("5:15", "5:30")) is not None)
check("AM/PM swapped is refused", P(good.replace("5:15 PM", "5:15 AM")) is not None)
check("a changed name is refused", P(good.replace("Ali Raza", "Ali Khan")) is not None)
check("a dropped bullet line is refused", P(good.replace("• Name: Ali Raza\n", "")) is not None)
check("a renamed service is refused", P(good.replace("Haircut", "Hair cut")) is not None)
check("saying it's booked when it isn't is refused", P(good + "\n✅ Booking confirm ho gayi!") is not None)
check("Hindi script is refused", P(good + " धन्यवाद") is not None)
check("an English customer must get English", P(good, lang="en") is not None)
check("a number that isn't a fact is refused", P(good + " 20% discount bhi hai!") is not None)
check("a leftover [[ANSWER]] is refused", P("[[ANSWER]]\n\n" + good, "[[ANSWER]]\n\n" + summary) is not None)
check("the answer part may use the listed prices", P("Haircut sirf Rs 500 ka hai.\n\nKab aana chahenge?",
                                                     "[[ANSWER]]\n\nKab aana chahenge?") is None)
check("a correct confirmation keeps its ✅", P("✅ Ho gaya Ali bhai! Booking confirm ho gayi.\n• Service: Haircut (Rs 500)"
                                              "\n• Waqt: Friday 4 Dec, 5:15 PM\n• Naam: Ali Raza",
                                              "✅ *Booking confirm ho gayi!*\n• Service: Haircut (Rs 500)\n"
                                              "• Waqt: Friday 4 Dec, 5:15 PM\n• Naam: Ali Raza") is None)

print("a refused rewrite -> AURA's own (correct) reply")
REWRITE["fn"] = lambda prepared: prepared.replace("Rs 500", "Rs 300")          # a wrong price
out = chat("h2", "haircut ka rate kya hai")
check("the wrong rewrite isn't sent; the engine's reply is", "Rs 300" not in out and "Rs 500" in out, out)
REWRITE["fn"] = lambda prepared: prepared                                     # leaves [[ANSWER]] in
chat("h3", "haircut book karni hai")
out = chat("h3", "Rates boht zaida hein")
check("a rewrite that leaves [[ANSWER]] -> the side answer is still written", "[[ANSWER]]" not in out
      and "Rs 500" in out, out)

print("no AI answering -> the engine replies at once, with no AI calls")
llm.rest("groq", 60)
REWRITE["fn"] = natural
out = chat("h4", "haircut book karni hai")
check("no AI calls at all", AI_CALLS == [], len(AI_CALLS))
check("the engine's own reply (no [[ANSWER]] marker ever shown)", out and "[[ANSWER]]" not in out)
out = chat("h4", "Rates boht zaida hein")
check("a side remark during an outage gets a plain correct line", "[[ANSWER]]" not in out and AI_CALLS == [], out)
llm._unavailable_until["groq"] = 0.0

print("English customers")
REWRITE["fn"] = lambda prepared: "Sure! " + prepared.replace("Kaunsi service chahiye?", "Which service would you like?")
out = chat("h5", "I would like to book an appointment please")
check("English customer -> English rewrite", out.startswith("Sure!") and "Which service would you like?" in out, out)
REWRITE["fn"] = lambda prepared: "Ji zaroor! " + prepared                     # Roman Urdu for an English customer
out = chat("h6", "I would like to book an appointment please")
check("an Urdu rewrite for an English customer is refused -> translated instead",
      "Which service would you like?" in out and not out.startswith("Ji zaroor"), out)

print("found in a live run at human pace")
REWRITE["fn"] = natural
out = chat("h8", "yaar mujhe haircut karwana tha lekin rates bohat zaida hein aap ke")
check("'haircut karwana tha lekin rates zaida' -> the worry answered AND the Haircut booking started",
      "Rs 500" in out and get_state(bid, "h8")["collected"]["service"] == "Haircut"
      and get_state(bid, "h8")["intent"] == "book_appointment", out)
nlu.entity_model.extract = lambda text, name_needs_cue=True: (            # the trained tagger finds the name
    {"date": None, "time": None, "service": None, "name": "Bilal Ahmed"} if "Bilal" in text else None)
out = chat("h8", "naam Bilal Ahmed hai")
nlu.entity_model.extract = lambda text, name_needs_cue=True: None
check("a name given early ('naam Bilal Ahmed hai') is kept, not just acknowledged",
      get_state(bid, "h8")["collected"]["name"] == "Bilal Ahmed")
for remark in ("acha", "parking hai?", "wifi hai?", "ac hai?"):
    out = chat("h9", "haircut book karni hai") if remark == "acha" else chat("h9", remark)
check("answering several side remarks in a row is a conversation, not a 'stuck' loop (no restart, no owner alert)",
      get_state(bid, "h9")["intent"] == "book_appointment" and "atak gayi" not in out, out)
check("an untranslated Urdu line for an English customer is refused ('Age bataein apni')",
      P("Age bataein apni", "Age bataein apni", "en") is not None)
check("... a proper English line passes", P("What is your age?", "Age bataein apni", "en") is None)

print("the admin's switch")
config.save({"conversation_mode": "classic"})
out = chat("h7", "Assalam o alaikum")
check("classic mode -> no rewrite call", not any("PREPARED REPLY" in p for p in AI_CALLS))
config.save({"conversation_mode": "hybrid"})

print(f"\n{sum(checks)}/{len(checks)} checks passed")
sys.exit(0 if all(checks) else 1)
