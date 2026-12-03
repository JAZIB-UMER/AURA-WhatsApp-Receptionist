"""AURA's AI receptionist: an LLM holds the whole conversation; AURA's own code does, and checks, every action.

How one customer message is answered
  1. The LLM (Groq, else Gemini; both through the OpenAI-style chat API) gets the business's facts
     (services, prices, hours, the owner's questions), today's date, the customer's upcoming bookings,
     the chat so far and the new message.
  2. When it needs something it calls one of AURA's tools: check_availability, prepare_booking,
     confirm_booking, prepare_cancel, confirm_cancel, escalate_to_owner. The tools use the same code as the
     classic engine (Google Calendar, opening hours, database, reminders, emails) and answer with facts,
     or with an error the LLM has to sort out with the customer.
  3. Its reply is checked before it is sent: no Hindi or other scripts, no prices that aren't listed, and no
     "booked" / "cancelled" unless that really happened. A bad reply gets one retry.

Safety rules kept in code, not left to the LLM
  * Two steps for anything that changes a booking: prepare_* shows the details, confirm_* does it, and
    confirm_* only works in a LATER customer message than the one in which the details were prepared
    (so the customer has always seen them), and not if that message says no or names another time.
  * Every booking is checked against the calendar and opening hours, and again right before it is made.
  * If no AI is reachable (no key, rate limit, network), respond() returns None and the classic
    step-by-step engine answers instead, so the customer always gets a reply.
"""
import json
import re
import time
import traceback
from datetime import date, datetime, timedelta

import requests

from app.services import agent, config, customer_mail, db, llm
from app.services.business import (
    DEFAULT_DURATION, format_price, free_slots, free_windows, hours_text, is_open_day, match_service, overlaps,
    suggest, within_hours,
)
from app.services.calendar import get_busy
from app.services.datetime_parser import PKT, describe, parse_date, parse_time, today_pkt
from app.services.escalation import REPEAT_WINDOW_HOURS, escalate
from app.services.language import detect as detect_language
from app.services.questions import check_answer
from app.services.reminder import booking_line, cancel_booking_by_id
from app.services.state import SESSION_TTL, r as redis_client

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
TIMEOUT = 20
MAX_STEPS = 6                 # LLM calls in one turn (each tool round is one)
HISTORY_LIMIT = 16            # chat messages kept (8 back-and-forths); older ones are dropped
MAX_DAYS_AHEAD = 90


# ----------------------------------------------------------------- providers
# Which providers are resting (after a rate limit, timeout or dropped connection) is shared with llm.py and
# nlu.py through llm.rest() / llm.resting().

MAX_PAUSE_WAIT = 20          # all providers resting for at most this long: wait, rather than drop to classic
MAX_REST = 30                # a per-minute limit clears in seconds; never rest a provider longer than this
SHORT_WAIT = 10              # a rate limit that clears within this many seconds is waited out (once)


def _configured() -> list:
    found = []
    if config.get("groq_api_key"):
        found.append(("groq", GROQ_URL, config.get("groq_api_key"), config.get("chat_model")))
    if config.get("gemini_api_key"):
        found.append(("gemini", GEMINI_URL, config.get("gemini_api_key"), config.get("gemini_model")))
    return found


def configured() -> bool:
    """Is any AI provider set up (whether or not it is answering right now)?"""
    return bool(_configured())


def _providers() -> list:
    """Providers to try now. If all are resting for a short while, wait for the first one back."""
    found = _configured()
    ready = [p for p in found if not llm.resting(p[0])]
    if ready or not found:
        return ready
    first = min(found, key=lambda p: llm.resting(p[0]))
    wait = llm.resting(first[0])
    if wait > MAX_PAUSE_WAIT:
        return []
    time.sleep(wait + 0.2)
    return [first]


def available() -> bool:
    """Is an AI provider set up and not resting for long?"""
    return any(llm.resting(p[0]) <= MAX_PAUSE_WAIT for p in _configured())


def _complete(provider: tuple, messages: list, can_switch: bool = False) -> "dict | None":
    """One chat-completion call. The assistant message, or None on any problem (never raises).
    can_switch: another provider can take over, so a rate limit isn't waited out (faster reply)."""
    name, url, key, model = provider
    body = {"model": model, "messages": messages, "tools": TOOLS, "temperature": 0.3,
            "max_completion_tokens": 1000}           # Groq reserves the maximum against the free limits
    if (name == "groq" and "gpt-oss" in model) or name == "gemini":
        body["reasoning_effort"] = "low"          # fewer tokens (free tiers count them) and faster: 2 s vs 9 s
    response = None
    for attempt in range(2):
        try:
            response = requests.post(url, timeout=TIMEOUT, headers={"Authorization": f"Bearer {key}"}, json=body)
        except requests.ConnectionError as e:       # dropped connection: usually fine a moment later
            print(f"[AI] {name} connection problem: {str(e)[:120]}")
            if attempt == 0:
                time.sleep(0.5)
                continue
            llm.rest(name, MAX_REST)
            return None
        except requests.RequestException as e:      # timeout etc.: let the next provider answer
            print(f"[AI] {name} unavailable: {str(e)[:120]}")
            llm.rest(name, MAX_REST)
            return None
        if response.status_code == 400 and attempt == 0 and "tool" in response.text.lower():
            print(f"[AI] {name} made an invalid tool call; asking again")       # e.g. null for an optional field
            continue
        if response.status_code != 429:
            break
        try:                                      # free-tier limit (tokens or requests per minute)
            wait = float(response.headers.get("retry-after") or MAX_REST)
        except ValueError:
            wait = MAX_REST
        if attempt == 0 and wait <= SHORT_WAIT and not can_switch:
            print(f"[AI] {name} rate limit: waiting {wait:.0f}s")
            time.sleep(wait + 0.5)
            continue
        llm.rest(name, min(max(wait, 2), MAX_REST))
        print(f"[AI] {name} rate limit reached; resting it for {min(max(wait, 2), MAX_REST):.0f}s")
        return None
    if response is None or response.status_code != 200:
        if response is not None:
            print(f"[AI] {name} answered {response.status_code}: {response.text[:200]}")
        return None
    try:
        data = response.json()
        message = data["choices"][0]["message"]
    except (ValueError, KeyError, IndexError, TypeError):
        return None
    print(f"[AI] {name}: {(data.get('usage') or {}).get('total_tokens', '?')} tokens")
    message.pop("reasoning", None)                # Groq's thinking text: not sent back
    return message


# ----------------------------------------------------------------- conversation memory (Redis)

def _key(business_id: int, phone: str) -> str:
    return f"ai:{business_id}:{phone}"


def _load(business_id: int, phone: str) -> dict:
    try:
        data = json.loads(redis_client.get(_key(business_id, phone)) or "{}")
    except (ValueError, TypeError):
        data = {}
    return {"turn": int(data.get("turn") or 0), "history": list(data.get("history") or []),
            "draft": data.get("draft")}


def _save(business_id: int, phone: str, convo: dict):
    redis_client.setex(_key(business_id, phone), SESSION_TTL, json.dumps(convo, ensure_ascii=False))


def forget(business_id: int, phone: str):
    """Start the conversation afresh ('menu', 'restart')."""
    redis_client.delete(_key(business_id, phone))


def remember(business_id: int, phone: str, message: str, reply: str):
    """A message the classic engine answered (no AI at that moment): kept so the AI knows it later."""
    try:
        convo = _load(business_id, phone)
        convo["turn"] += 1
        convo["history"] = (convo["history"] + [{"role": "user", "content": message},
                                                {"role": "assistant", "content": reply}])[-HISTORY_LIMIT:]
        _save(business_id, phone, convo)
    except Exception as e:
        print(f"[AI] Could not keep the chat history: {e}")


# ----------------------------------------------------------------- what the LLM is told

SYSTEM_PROMPT = """You are AURA, WhatsApp receptionist of "__NAME__"__TYPE__, Pakistan. Chat like a warm, polite human
receptionist; book, move and cancel appointments with your tools. Now: __NOW__.
LANGUAGE: __LANG__; switch if the customer switches. Urdu ONLY in English letters (Roman Urdu); never Hindi or Urdu script.
STYLE: short WhatsApp messages (1-4 lines), speak as "hum"/"we", *bold* with single asterisks, "•" bullets only for
lists. Not a form: ask one or two things at a time, use what they already said, and never announce later steps.

FACTS (only these; service names exactly as written):
Services (name | price | duration):
__SERVICES__
Open: __HOURS__
Dates (never work out weekdays yourself): __DAYS__
__QUESTIONS____EMAIL__CUSTOMER: __CUSTOMER__

RULES:
- If the customer asks something (price, timing, a doubt), answer it first, then continue.
- Booking needs, in this order: service, day and time, name__NEEDS__. Never assume a name or an answer.
- Never call a time free or suggest times without check_availability; if taken, offer the free times it gives.
  Never say "I'll check" or "one second": check now with the tool, then answer.
- With everything known: prepare_booking, show its details and ask to confirm. confirm_booking only after they
  agree in a later message; if they change something, prepare_booking again.
- Move: prepare_booking with reschedule_booking_id. Cancel: prepare_cancel, ask, confirm_cancel when they agree.
- Never say booked/moved/cancelled unless confirm_booking/confirm_cancel just succeeded.
- Only listed prices. Discounts are the owner's decision; if price worries them, mention a cheaper listed service.
- Not in the facts (address, parking, staff, payment...): say you don't have that info, they can ask the owner on
  this number. Never invent.
- Only if they ask for a person/owner, complain, or you truly can't help: escalate_to_owner, and tell them the
  owner will contact them here. Not for normal questions, bookings or cancellations.
- Small talk: answer briefly and kindly, then offer help.
- Never mention tools, "preparing" or other internal steps to the customer.__NO_SERVICES__"""

LANG_NAMES = {"en": "English", "ur": "Roman Urdu"}


def _clock(hhmm: str) -> str:
    return datetime.strptime(hhmm, "%H:%M").strftime("%I:%M %p").lstrip("0")


def _day(date_iso: str) -> str:
    """'Friday 4 Dec'"""
    return describe(date_iso, "12:00").split(",")[0]


def _system_prompt(business: dict, services: list, phone: str, lang: str, convo: dict) -> str:
    now = datetime.now(PKT)
    today = now.date()
    days = []
    for offset in range(10):
        d = today + timedelta(days=offset)
        label = {0: " today", 1: " tomorrow/kal", 2: " parso"}.get(offset, "")
        closed = "" if is_open_day(business, d.isoformat()) else " CLOSED"
        days.append(f"{d:%a %d %b}={d.isoformat()}{label}{closed}")
    service_lines = "\n".join(f"- {s['name']} | {format_price(s['price']) if s.get('price') else 'price not set'} | "
                              f"{s.get('duration_min') or DEFAULT_DURATION} min" for s in services) or "- (none yet)"
    questions = business.get("custom_questions") or []
    question_text = ""
    if questions:
        question_text = "Owner's questions for new bookings (ask after the name, one at a time, in the customer's " \
                        "language; pass the customer's own words to prepare_booking in this order): " + \
            "; ".join(f"\"{q['question']}\" ({'' if q['type'] == 'text' else q['type'] + ', '}"
                      f"{'required' if q['required'] else 'optional'})" for q in questions) + "\n"
    email_text = ("Then ask new customers for an email for a confirmation email (optional; email='skip' if they "
                  "decline).\n" if business.get("asks_email") else "")

    customer = []
    upcoming = db.upcoming_bookings(business["id"], phone)
    if upcoming:
        customer.append("Upcoming bookings: " + "; ".join(f"#{b['id']} {booking_line(b)}" for b in upcoming))
    else:
        customer.append("No upcoming bookings.")
    last_name = db.last_customer_name(business["id"], phone)
    if last_name:
        customer.append(f"Name on their last booking: {last_name}")
    draft = convo.get("draft")
    if draft and draft.get("kind") == "booking":
        customer.append(f"Waiting for their OK to these booking details: {_draft_text(draft)}")
    elif draft and draft.get("kind") == "cancel":
        customer.append(f"Waiting for their OK to cancel booking(s): {', '.join('#' + str(i) for i in draft['ids'])}")

    prompt = (SYSTEM_PROMPT.replace("__NAME__", business["name"])
              .replace("__TYPE__", f" ({business['business_type']})" if business.get("business_type") else "")
              .replace("__NOW__", f"{now:%A %d %B %Y, %I:%M %p}")
              .replace("__LANG__", LANG_NAMES.get(lang, LANG_NAMES["ur"]) + " (the customer's language)")
              .replace("__SERVICES__", service_lines)
              .replace("__HOURS__", hours_text(business))
              .replace("__DAYS__", "; ".join(days))
              .replace("__QUESTIONS__", question_text)
              .replace("__EMAIL__", email_text)
              .replace("__CUSTOMER__", " ".join(customer))
              .replace("__NEEDS__", ", owner's questions" if questions else "")
              .replace("__NO_SERVICES__", "" if services else
                       "\n- There are no services online yet: say booking isn't available online right now and "
                       "they can contact the owner on this number. Don't try to book."))
    return prompt


def _draft_text(draft: dict) -> str:
    parts = [draft["service"], f"{_day(draft['date'])}, {_clock(draft['time'])}"]
    if draft.get("price"):
        parts.append(format_price(draft["price"]))
    parts.append(f"name {draft['name']}")
    parts += [f"{q} {a}" for q, a in (draft.get("answers") or {}).items() if a]
    if draft.get("email"):
        parts.append(f"email {draft['email']}")
    if draft.get("reschedule_of"):
        parts.append(f"(moving booking #{draft['reschedule_of']})")
    return " | ".join(parts)


# ----------------------------------------------------------------- tools

def _fn(name: str, description: str, properties: dict, required: list) -> dict:
    return {"type": "function", "function": {"name": name, "description": description,
                                             "parameters": {"type": "object", "properties": properties,
                                                            "required": required}}}


_DATE = {"type": "string", "description": "YYYY-MM-DD (from the Dates list)"}
_TIME = {"type": "string", "description": "HH:MM, 24-hour (6 PM = 18:00)"}
TOOLS = [
    _fn("check_availability", "Free times on a date, or whether one time is free. Use before offering or "
        "accepting any time. Leave out fields you don't know (never send null).",
        {"date": _DATE, "time": {**_TIME, "description": "HH:MM, 24-hour; leave out to list the free times"},
         "service": {"type": "string", "description": "service name; leave out if not chosen yet"}}, ["date"]),
    _fn("prepare_booking", "Check all booking details and get them ready. Show the returned details to the "
        "customer and ask them to confirm; nothing is booked yet.",
        {"service": {"type": "string"}, "date": _DATE, "time": _TIME,
         "name": {"type": "string", "description": "the customer's name as they gave it"},
         "answers": {"type": "array", "items": {"type": "string"},
                     "description": "the customer's answers to the owner's questions, in the order listed"},
         "email": {"type": "string", "description": "customer's email, or 'skip'"},
         "reschedule_booking_id": {"type": "integer", "description": "when moving an existing booking"}},
        ["service", "date", "time", "name"]),
    _fn("confirm_booking", "Book the prepared details. Only after the customer agreed to them in a later message.",
        {}, []),
    _fn("prepare_cancel", "Get a cancellation ready (shows what will be cancelled). Ask the customer to confirm.",
        {"booking_ids": {"type": "array", "items": {"type": "integer"}}}, ["booking_ids"]),
    _fn("confirm_cancel", "Cancel the prepared booking(s). Only after the customer agreed in a later message.",
        {}, []),
    _fn("escalate_to_owner", "Alert the business owner to contact this customer (they want a person, have a "
        "complaint, or you can't help).", {"reason": {"type": "string", "description": "one short sentence"}},
        ["reason"]),
]


class Turn:
    """One customer message being answered: the tools, and what they did."""

    def __init__(self, business: dict, phone: str, message: str, services: list, convo: dict, lang: str):
        self.business, self.phone, self.message, self.services = business, phone, message, services
        self.convo, self.lang = convo, lang
        self.booked: "dict | None" = None       # the booking, when confirm_booking succeeded in this turn
        self.cancelled = []           # bookings cancelled in this turn
        self.prepared: "dict | None" = None     # draft prepared in this turn
        self.escalated = False
        self.context = ""             # everything the AI was given this turn (for checking times in its reply)

    # ------------------------------------------------------------- helpers
    def _service(self, value):
        text = str(value or "").strip()
        for s in self.services:
            if s["name"].lower() == text.lower():
                return s
        return match_service(text, self.services) if text else None

    def _service_error(self, value) -> dict:
        return {"error": f"'{value}' is not one of the services. Services: "
                         + ", ".join(s["name"] for s in self.services)}

    @staticmethod
    def _date(value):
        text = str(value or "").strip()
        try:
            day = date.fromisoformat(text) if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text) else None
        except ValueError:
            day = None
        if day is None and text:
            parsed = parse_date(text)
            day = date.fromisoformat(parsed) if parsed else None
        if day is None:
            return None, "date must be YYYY-MM-DD from the Dates list"
        today = today_pkt()
        if day < today:
            return None, f"{day.isoformat()} is in the past"
        if day > today + timedelta(days=MAX_DAYS_AHEAD):
            return None, f"bookings can be made up to {MAX_DAYS_AHEAD} days ahead"
        return day.isoformat(), None

    @staticmethod
    def _time(value):
        text = str(value or "").strip().lower()
        m = re.fullmatch(r"([01]?\d|2[0-3])[:.]([0-5]\d)", text)
        if m:
            return f"{int(m.group(1)):02d}:{m.group(2)}", None
        parsed = parse_time(text) if text else None
        if parsed:
            return parsed, None
        return None, "time must be HH:MM in 24-hour format (6 PM = 18:00)"

    def _busy(self, date_iso: str, ignore_booking: "dict | None" = None):
        busy = get_busy(date_iso, self.business.get("calendar_id"))
        if busy is None or not ignore_booking or ignore_booking["date"] != date_iso:
            return busy
        start = datetime.strptime(f"{ignore_booking['date']} {ignore_booking['time']}",
                                  "%Y-%m-%d %H:%M").replace(tzinfo=PKT)
        end = start + timedelta(minutes=ignore_booking["duration_min"])
        return [(s, e) for s, e in busy if not (s == start and e == end)]     # its own slot doesn't block it

    def _slot(self, date_iso: str, time_hm: str, duration: int, ignore_booking=None) -> dict:
        """{'free': True} or {'free': False, 'reason', 'nearest_free'} or {'error': 'calendar_unavailable'}."""
        busy = self._busy(date_iso, ignore_booking)
        if busy is None:
            return CALENDAR_ERROR
        start = datetime.strptime(f"{date_iso} {time_hm}", "%Y-%m-%d %H:%M").replace(tzinfo=PKT)
        if not is_open_day(self.business, date_iso):
            reason = f"closed on {_day(date_iso).split()[0]}s"
        elif start <= datetime.now(PKT):
            reason = "that time has already passed"
        elif not within_hours(self.business, date_iso, time_hm, duration):
            reason = f"outside opening hours ({hours_text(self.business)})"
        elif overlaps(start, start + timedelta(minutes=duration), busy):
            reason = "already booked"
        else:
            return {"free": True}
        day, slots = suggest(self.business, date_iso, time_hm, duration,
                             lambda d: self._busy(d, ignore_booking), limit=4)
        result = {"free": False, "reason": reason}
        if slots:
            result["nearest_free"] = {"date": day, "day": _day(day), "times": [_clock(s) for s in slots]}
        else:
            result["nearest_free"] = "nothing free in the next week"
        return result

    def _said(self, value: str) -> bool:
        """Did the customer write this (a name, an answer, an email) in this chat? Stops the AI from filling
        in details itself. Numbers must match exactly; words must mostly appear."""
        said = " ".join([m["content"] for m in self.convo["history"] if m.get("role") == "user"] + [self.message])
        said = said.lower()
        value = str(value or "").lower().strip()
        if not value:
            return False
        if "@" in value:
            return value in said
        numbers = re.findall(r"\d+", value)
        if numbers:                                 # "28 years" for "28 saal": the number is what matters
            return all(re.search(rf"(?<!\d){n}(?!\d)", said) for n in numbers)
        words = [w for w in re.findall(r"[^\W\d_]+", value) if len(w) > 1]
        if not words:
            return False
        found = sum(1 for w in words if re.search(rf"\b{re.escape(w)}\b", said))
        return found * 2 >= len(words) and found >= 1

    def _said_twice(self, value: str) -> bool:
        """The customer sent this text as two separate messages (e.g. their name, then the same as an answer)."""
        sent = [m["content"] for m in self.convo["history"] if m.get("role") == "user"] + [self.message]
        return sum(1 for m in sent if value.lower() in m.lower()) >= 2

    def _active_booking(self, booking_id):
        try:
            wanted = int(booking_id)
        except (TypeError, ValueError):
            return None
        return next((b for b in db.upcoming_bookings(self.business["id"], self.phone) if b["id"] == wanted), None)

    def _agrees(self) -> "str | None":
        """None if the customer's current message can be an OK to the prepared details, else why not."""
        draft = self.convo.get("draft")
        if not draft:
            return "nothing is prepared yet"
        if draft.get("turn", 0) >= self.convo["turn"]:
            return ("the customer hasn't seen these details yet: show them and ask; confirm only after they agree "
                    "in their next message")
        text = self.message
        if draft["kind"] == "booking":
            if agent._wants_to_stop(text):
                return "the customer's message does not agree (they want to stop)"
            new_time = parse_time(text)
            if new_time and int(new_time[:2]) % 12 != int(draft["time"][:2]) % 12:
                return (f"the customer mentioned another time ({_clock(new_time)}): prepare_booking again with the "
                        "new details and ask again")
            new_date = parse_date(text)
            if new_date and new_date != draft["date"]:
                return (f"the customer mentioned another day ({_day(new_date)}): prepare_booking again with the new "
                        "details and ask again")
        words = agent._words(text)
        if words & agent.NO_WORDS and not words & {"cancel", "cancell", "kardo", "krdo"}:
            return "the customer's message says no"
        if not (words & agent.YES_WORDS or agent.YES_RE.search(text) or AGREE_RE.search(text)):
            return ("the customer hasn't clearly agreed in this message; ask them to confirm the details (e.g. 'haan' "
                    "or 'yes')")
        return None

    # ------------------------------------------------------------- the tools
    def check_availability(self, args: dict) -> dict:
        date_iso, error = self._date(args.get("date"))
        if error:
            return {"error": error}
        duration = DEFAULT_DURATION
        if args.get("service"):
            svc = self._service(args["service"])
            if not svc:
                return self._service_error(args["service"])
            duration = int(svc.get("duration_min") or DEFAULT_DURATION)
        if args.get("time"):
            time_hm, error = self._time(args["time"])
            if error:
                return {"error": error}
            result = self._slot(date_iso, time_hm, duration)
            return {"date": date_iso, "day": _day(date_iso), "time": _clock(time_hm), **result}
        if not is_open_day(self.business, date_iso):
            return {"date": date_iso, "day": _day(date_iso), "open": False, "opening_hours": hours_text(self.business)}
        busy = self._busy(date_iso)
        if busy is None:
            return CALENDAR_ERROR
        slots = free_slots(self.business, date_iso, duration, busy)
        result = {"date": date_iso, "day": _day(date_iso), "open": True,
                  "free_windows": free_windows(self.business, date_iso, duration, busy),
                  "some_free_start_times": [_clock(s) for s in agent._spread(slots, 8)]}
        if not slots:
            day, later = suggest(self.business, date_iso, None, duration, self._busy, limit=4)
            result["nearest_free"] = ({"date": day, "day": _day(day), "times": [_clock(s) for s in later]}
                                      if later else "nothing free in the next week")
        return result

    def prepare_booking(self, args: dict) -> dict:
        problems = []
        old = None
        if args.get("reschedule_booking_id") not in (None, "", 0):
            old = self._active_booking(args["reschedule_booking_id"])
            if not old:
                return {"error": "that is not one of this customer's upcoming bookings"}
        svc = self._service(args.get("service") or (old or {}).get("service"))
        if not svc:
            return self._service_error(args.get("service"))
        date_iso, error = self._date(args.get("date"))
        problems += [error] if error else []
        time_hm, error = self._time(args.get("time"))
        problems += [error] if error else []

        name = " ".join(str(args.get("name") or (old or {}).get("customer_name") or "").split())[:60]
        known_names = {(old or {}).get("customer_name") or "", db.last_customer_name(self.business["id"], self.phone)
                       or ""}
        if not name or re.search(r"\d", name) or not agent._looks_like_name(name):
            problems.append("ask the customer for their name (a real name, not a placeholder)")
        elif name.lower() not in {n.lower() for n in known_names if n} and not self._said(name):
            problems.append("the customer hasn't told you this name: ask for their name")
        elif name == name.lower():
            name = name.title()

        answers = {}
        questions = self.business.get("custom_questions") or []
        given = _answers_in_order(args.get("answers"), questions)
        old_answers = (old or {}).get("answers") or {}
        for i, q in enumerate(questions):
            from_customer = bool(str(given[i] or "").strip())
            raw = given[i] if from_customer else old_answers.get(q["question"], "")
            answer, problem = check_answer(q, str(raw or ""))
            if not problem and from_customer and answer and name and answer.lower() == name.lower() \
                    and q["type"] == "text" and not self._said_twice(answer):
                problems.append(f"question \"{q['question']}\": '{answer}' is the customer's name, not the answer; "
                                f"ask them this question")
                continue
            if not problem and from_customer and answer and not self._said(answer):
                problems.append(f"question \"{q['question']}\": the customer hasn't given this answer; ask them, "
                                f"and pass their own words (never fill in an answer yourself)")
                continue
            if problem:
                problems.append(f"question \"{q['question']}\": " + ("not answered yet, ask the customer"
                                                                    if not str(raw or "").strip() else problem))
            else:
                answers[q["question"]] = answer

        email = (old or {}).get("customer_email") or ""
        if self.business.get("asks_email") and not old:
            raw = str(args.get("email") or "").strip()
            if not raw:
                email = db.last_customer_email(self.business["id"], self.phone)
                if email is None:
                    problems.append("ask for the customer's email for a confirmation email (optional: pass "
                                    "'skip' if they don't want to give it)")
            else:
                email, problem = check_answer(customer_mail.EMAIL_QUESTION, raw)
                if problem:
                    problems.append(f"email: {problem}")
                elif email and not self._said(email):
                    problems.append("the customer hasn't given this email: ask them (or pass 'skip')")
        if problems:
            return {"ok": False, "fix_these": problems}

        duration = int(svc.get("duration_min") or DEFAULT_DURATION)
        slot = self._slot(date_iso, time_hm, duration, ignore_booking=old)
        if "error" in slot:
            return slot
        if not slot["free"]:
            return {"ok": False, "time_not_free": slot}

        draft = {"kind": "booking", "turn": self.convo["turn"], "service": svc["name"], "price": svc.get("price"),
                 "date": date_iso, "time": time_hm, "duration": duration, "name": name, "answers": answers,
                 "email": email or "", "reschedule_of": old["id"] if old else None}
        draft["turn"] = _shown_turn(self.convo.get("draft"), draft)
        self.convo["draft"] = self.prepared = draft
        details = {"service": svc["name"], "price": format_price(svc["price"]) if svc.get("price") else None,
                   "day": _day(date_iso), "time": _clock(time_hm), "name": name}
        details.update({q: a for q, a in answers.items() if a})
        if draft["email"]:
            details["email"] = draft["email"]
        if old:
            details["moving_from"] = booking_line(old)
        if draft["turn"] < self.convo["turn"]:          # the same details the customer already saw
            return {"ok": True, "details": details,
                    "next": "The customer has already seen exactly these details. If their message agrees, call "
                            "confirm_booking now; otherwise ask them to confirm."}
        return {"ok": True, "details": details,
                "next": "Show these details to the customer and ask if you should confirm. Nothing is booked yet."}

    def confirm_booking(self, args: dict) -> dict:
        draft = self.convo.get("draft")
        if not draft or draft.get("kind") != "booking":
            return {"error": "no booking is prepared; call prepare_booking first"}
        why_not = self._agrees()
        if why_not:
            return {"error": why_not}
        old = None
        if draft.get("reschedule_of"):
            old = self._active_booking(draft["reschedule_of"])
            if not old:
                self.convo["draft"] = None
                return {"error": "the booking being moved is no longer active"}
        slot = self._slot(draft["date"], draft["time"], draft["duration"], ignore_booking=old)   # taken meanwhile?
        if "error" in slot:
            return slot
        if not slot["free"]:
            self.convo["draft"] = None
            return {"ok": False, "time_not_free_any_more": slot,
                    "next": "Apologise, offer the free times, and prepare_booking again."}
        placed = agent.place_booking(self.business, self.phone, draft["name"], draft["service"], draft["date"],
                                     draft["time"], draft["duration"], draft["answers"], draft["email"] or None,
                                     reschedule_of=draft.get("reschedule_of"))
        self.convo["draft"] = None
        if placed is None:
            self._pass_to_owner("calendar_unavailable", f"Booking request: {_draft_text(draft)}. The calendar "
                                "refused it; book it manually and check Settings → Check calendar.")
            return {"ok": False, "error": "the calendar did not accept the booking",
                    "next": "Apologise: the request was passed to the owner, who will confirm on this number."}
        booking, moved_from, emailed = placed
        self.booked = booking
        result = {"ok": True, "booked": {"service": booking["service"], "day": _day(booking["date"]),
                                         "time": _clock(booking["time"]), "name": booking["customer_name"]},
                  "reminder": "AURA sends a WhatsApp reminder before the appointment"}
        if moved_from:
            result["moved_from"] = booking_line(moved_from)
        if emailed:
            result["confirmation_email_sent_to"] = customer_mail.customer_email(self.business, booking)
        return result

    def prepare_cancel(self, args: dict) -> dict:
        ids = args.get("booking_ids")
        ids = ids if isinstance(ids, list) else [ids]
        bookings = [self._active_booking(i) for i in ids]
        if not ids or None in bookings:
            upcoming = db.upcoming_bookings(self.business["id"], self.phone)
            return {"error": "use ids of this customer's upcoming bookings: "
                             + ("; ".join(f"#{b['id']} {booking_line(b)}" for b in upcoming) or "they have none")}
        draft = {"kind": "cancel", "turn": self.convo["turn"], "ids": [b["id"] for b in bookings]}
        draft["turn"] = _shown_turn(self.convo.get("draft"), draft)
        self.convo["draft"] = self.prepared = draft
        if draft["turn"] < self.convo["turn"]:          # the customer was already asked about exactly these
            return {"ok": True, "will_cancel": [booking_line(b) for b in bookings],
                    "next": "The customer was already asked about cancelling exactly these. If their message agrees, "
                            "call confirm_cancel now; otherwise ask them to confirm."}
        return {"ok": True, "will_cancel": [booking_line(b) for b in bookings],
                "next": "Ask the customer to confirm the cancellation. Nothing is cancelled yet."}

    def confirm_cancel(self, args: dict) -> dict:
        draft = self.convo.get("draft")
        if not draft or draft.get("kind") != "cancel":
            return {"error": "no cancellation is prepared; call prepare_cancel first"}
        why_not = self._agrees()
        if why_not:
            return {"error": why_not}
        self.convo["draft"] = None
        done = [b for b in (cancel_booking_by_id(self.business, i) for i in draft["ids"]) if b]
        self.cancelled = done
        if not done:
            return {"ok": False, "error": "already cancelled or moved earlier"}
        return {"ok": True, "cancelled": [booking_line(b) for b in done]}

    def escalate_to_owner(self, args: dict) -> dict:
        self.escalated = True
        if self._pass_to_owner("human_request", str(args.get("reason") or "")[:300]):
            return {"ok": True, "note": "the owner was alerted and will contact the customer on this number"}
        return {"ok": True, "note": "the owner was already alerted recently and will contact them"}

    def _pass_to_owner(self, kind: str, detail: str) -> bool:
        if db.recent_open_escalation(self.business["id"], self.phone, kind, hours=REPEAT_WINDOW_HOURS):
            return False
        escalate(self.business, self.phone, kind, detail)
        return True

    def call(self, name: "str | None", raw_args) -> dict:
        tool = TOOL_METHODS.get(name or "")
        if tool is None:
            return {"error": f"there is no tool '{name}'"}
        try:
            args = json.loads(raw_args or "{}") if isinstance(raw_args, str) else dict(raw_args or {})
            if not isinstance(args, dict):
                raise ValueError
        except (ValueError, TypeError):
            return {"error": "the arguments were not valid JSON"}
        try:
            result = tool(self, args)
        except Exception:
            traceback.print_exc()
            result = {"error": "something went wrong on AURA's side; try once more, else escalate_to_owner"}
        print(f"[AI] {name}({json.dumps(args, ensure_ascii=False)[:150]}) -> "
              f"{json.dumps(result, ensure_ascii=False)[:200]}")
        return result


def _shown_turn(old: "dict | None", new: dict) -> int:
    """The same details prepared again (the AI re-checking before confirming) keep the turn in which the customer
    first saw them; anything changed counts as new, so the customer must see it before it can be confirmed."""
    if old and {k: v for k, v in old.items() if k != "turn"} == {k: v for k, v in new.items() if k != "turn"}:
        return min(old.get("turn", new["turn"]), new["turn"])
    return new["turn"]


# A clear OK to prepared details, besides the yes-words the classic engine knows ("haan", "ok", "theek hai", ...)
AGREE_RE = re.compile(r"\bbook\s*(it|kar|kr|karo|kardo|kar\s*do|kar\s*dein|now)\b|\bconfirm\b|\bproceed\b|"
                      r"\bgo\s*ahead\b|\bsounds\s*(good|great|fine)\b|\blooks\s*(good|fine|ok)\b|\bchalo\b|"
                      r"\bthat'?s\s*(fine|good|great|perfect|ok)\b|\bfine\b|\bgreat\b|\bcorrect\b|\bsure\b|\bplease\s*do\b|"
                      r"\b(cancel|kar|kr)\s*(do|dein|den|dijiye|it)\b", re.IGNORECASE)


def _answers_in_order(given, questions: list) -> list:
    """The LLM's answers as a list in question order. Accepts a list, or a {question: answer} object (matched by
    question text, a part of it, or its number)."""
    if isinstance(given, list):
        values = [str(v) if v is not None else "" for v in given]
        return (values + [""] * len(questions))[:len(questions)]
    out = [""] * len(questions)
    if isinstance(given, dict):
        for key, value in given.items():
            k = str(key).strip().lower()
            for i, q in enumerate(questions):
                text = q["question"].lower()
                if not out[i] and (k == text or k == str(i + 1) or (len(k) > 3 and (k in text or text in k))):
                    out[i] = str(value or "")
                    break
    return out


CALENDAR_ERROR = {"error": "calendar_unavailable",
                  "next": "The booking calendar can't be read right now. Apologise and offer to pass the request to "
                          "the owner (escalate_to_owner), who will confirm on this number."}
TOOL_METHODS = {"check_availability": Turn.check_availability, "prepare_booking": Turn.prepare_booking,
                "confirm_booking": Turn.confirm_booking, "prepare_cancel": Turn.prepare_cancel,
                "confirm_cancel": Turn.confirm_cancel, "escalate_to_owner": Turn.escalate_to_owner}


# ----------------------------------------------------------------- checking the reply

OTHER_SCRIPT_RE = re.compile(r"[ऀ-ॿ]")                  # Devanagari (Hindi)
URDU_SCRIPT_RE = re.compile(r"[؀-ۿ]")
PRICE_RE = re.compile(r"(?:\bRs\.?|\bPKR|₨)\s*([\d,]+)|\b([\d,]+)\s*(?:rs\b|rupees?\b|rupay\b|pkr\b)", re.IGNORECASE)
DONE = r"(ho\s*gay[ia]|ho\s*chuk[ia]|(kar|kr)\s*d(i|ia|iya|ii|ya)\b)"          # "ho gayi", "kar diya", ...
BOOKED_CLAIM_RE = re.compile(
    rf"\bbook\s*{DONE}|\bbooking\s*(ho\s*gayi|confirm\s*{DONE})|\bconfirm\s*{DONE}|\b(shift|move|change)\s*{DONE}|"
    r"\b(has|have)\s*been\s*(booked|confirmed|rescheduled|moved)\b|\b(i|we)('ve|\s*have)\s*(booked|confirmed)\b|"
    r"\bis\s*now\s*(booked|confirmed)\b|\b(appointment|booking)\s*(is\s*)?(now\s*)?confirmed\b|"
    r"\b(appointment|booking)\s*(ho\s*gayi|ho\s*gaya|pakki\s*ho)\b", re.IGNORECASE)
# "Shall I confirm this booking?", "Confirm kar doon?", "Book kar dein?", "Should I go ahead?"
ASK_CONFIRM_RE = re.compile(r"\bconfirm\s*(kar\w*|kr\w*|this|it|the|you|your|karna)\b|\bconfirm\s*\?|"
                            r"\b(shall|should|can)\s*(i|we)\s*(go\s*ahead|book|confirm|cancel)\b|\bgo\s*ahead\b|"
                            r"\b(book|cancel)\s*(kar|kr)\s*(du|dun|doon|dein|den|dain|lein|lun|loon)\b", re.IGNORECASE)
CANCEL_CLAIM_RE = re.compile(rf"\bcancel\s*{DONE}|"
                             r"\b(has|have)\s*been\s*cancell?ed\b|\b(i|we)('ve|\s*have)\s*cancell?ed\b|"
                             r"\bis\s*now\s*cancell?ed\b", re.IGNORECASE)


CLOCK_RE = re.compile(r"\b(1[0-2]|0?[1-9])[:.]([0-5]\d)\s*([ap])\.?\s*m\b", re.IGNORECASE)


def _clocks(text: str) -> set:
    """'8:00 PM', '10:30 am', '6.00pm' -> {'8:00 PM', '10:30 AM', '6:00 PM'}"""
    return {f"{int(h)}:{m} {ap.upper()}M" for h, m, ap in CLOCK_RE.findall(text or "")}


def _reply_problem(turn: Turn, text: str) -> "str | None":
    """Why this reply must not be sent (the LLM gets one chance to fix it), else None."""
    if not text.strip():
        return "The reply was empty."
    if OTHER_SCRIPT_RE.search(text) or (URDU_SCRIPT_RE.search(text) and not URDU_SCRIPT_RE.search(turn.message)):
        return "Write only in Roman Urdu (English letters) or English. No Hindi/Devanagari or Urdu script."
    if turn.lang == "en" and detect_language(text) == "ur":
        return "The customer writes in English: write the whole reply in English."
    text = re.sub(r"[*_~`]", "", text)                 # "*confirm* ho gaya" is still a claim
    wrong_times = _clocks(text) - _clocks(turn.context)
    if wrong_times:                                    # "raat 8:00 AM" for 8:00 PM (seen in a real chat)
        return (f"{', '.join(sorted(wrong_times))} is not a time from the facts or the tools. Use the exact times "
                f"(check AM/PM).")
    prices = {int(s["price"]) for s in turn.services if s.get("price")}
    for m in PRICE_RE.finditer(text):
        value = (m.group(1) or m.group(2) or "").replace(",", "")
        if value.isdigit() and int(value) not in prices:
            return f"Rs {value} is not one of the listed prices. Use only the listed prices."
    draft = turn.convo.get("draft") or {}
    upcoming = db.upcoming_bookings(turn.business["id"], turn.phone)
    if BOOKED_CLAIM_RE.search(text) and not turn.booked and (draft.get("kind") == "booking" or not upcoming):
        return ("Nothing was booked in this message: a booking is made only by confirm_booking, after the customer "
                "agreed to the details. Don't say it's booked.")
    asks_ok = "?" in text and ASK_CONFIRM_RE.search(text)
    if asks_ok and re.search(r"cancel", text, re.IGNORECASE) and draft.get("kind") != "cancel" and not turn.cancelled:
        return ("You asked to confirm a cancellation without prepare_cancel. Call prepare_cancel first (it checks the "
                "booking), then ask.")
    if asks_ok and not re.search(r"cancel", text, re.IGNORECASE) and draft.get("kind") != "booking" \
            and not turn.booked:
        return ("You showed booking details to confirm without prepare_booking. Call prepare_booking first (it checks "
                "the details and the calendar), then show what it returns.")
    if CANCEL_CLAIM_RE.search(text) and not turn.cancelled and (draft.get("kind") == "cancel" or upcoming):
        return ("Nothing was cancelled in this message: only confirm_cancel cancels, after the customer agreed. "
                "If you mean an earlier cancellation, say it was cancelled before.")
    return None


def _tidy(text: str) -> str:
    """WhatsApp formatting: *bold* (not **bold**), no markdown headings, no long blank gaps."""
    text = re.sub(r"[   ]", " ", text)           # the model's no-break spaces ("Rs 500")
    text = re.sub(r"\*\*(.+?)\*\*", r"*\1*", text)
    text = re.sub(r"^\s*#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*[-–—_*=]{3,}\s*$", "", text, flags=re.MULTILINE)       # "---" separator lines
    text = re.sub(r"^(\s*)[-*]\s+", r"\1• ", text, flags=re.MULTILINE)         # "- item" -> "• item"
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _with_details(turn: Turn, text: str) -> str:
    """After prepare_booking the customer must see what they are agreeing to: if the reply left out the service
    or the time, add the details below it."""
    draft = turn.prepared
    if not draft or draft.get("kind") != "booking" or turn.booked:
        return text
    hour = str(int(_clock(draft["time"]).split(":")[0]))
    if draft["service"].lower() in text.lower() and re.search(rf"\b{hour}\b", text):
        return text
    lines = [f"• {draft['service']}" + (f" ({format_price(draft['price'])})" if draft.get("price") else ""),
             f"• {_day(draft['date'])}, {_clock(draft['time'])}", f"• {draft['name']}"]
    return f"{text}\n\n" + "\n".join(lines)


def _after_actions(turn: Turn) -> str:
    """The provider failed after a booking/cancellation was already made: say what happened (no AI needed)."""
    en = turn.lang == "en"
    if turn.booked:
        b = turn.booked
        when = f"{_day(b['date'])}, {_clock(b['time'])}"
        return (f"✅ Your booking is confirmed: {b['service']}, {when}. We'll send you a reminder before it."
                if en else f"✅ Aap ki booking confirm ho gayi: {b['service']}, {when}. Appointment se pehle "
                           f"reminder aa jayega.")
    if turn.cancelled:
        lines = "\n".join(f"• {booking_line(b)}" for b in turn.cancelled)
        return f"✅ Cancelled:\n{lines}" if en else f"✅ Booking cancel kar di gayi:\n{lines}"
    if turn.escalated:
        return ("We've told the owner, who will contact you on this number." if en
                else "Hum ne owner ko bata diya hai, woh isi number par aap se rabta karenge.")
    return ""


# ----------------------------------------------------------------- answering one message

def _run(provider: tuple, messages: list, turn: Turn, can_switch: bool = False) -> "str | None":
    messages = list(messages)
    corrected = False
    for _ in range(MAX_STEPS):
        message = _complete(provider, messages, can_switch)
        if message is None:
            return None
        calls = message.get("tool_calls") or []
        if calls:
            messages.append({"role": "assistant", "content": message.get("content") or "", "tool_calls": calls})
            for call in calls:
                function = call.get("function") or {}
                result = turn.call(function.get("name"), function.get("arguments"))
                messages.append({"role": "tool", "tool_call_id": call.get("id"),
                                 "content": json.dumps(result, ensure_ascii=False)})
            continue
        text = _tidy(message.get("content") or "")
        turn.context = " ".join(str(m.get("content") or "") for m in messages)
        problem = _reply_problem(turn, text)
        if problem and not corrected:
            corrected = True
            print(f"[AI] Reply not sent ({problem}): {text[:150]!r}")
            messages += [{"role": "assistant", "content": text},
                         {"role": "user", "content": f"[AURA check, not from the customer] Your reply was not sent. "
                                                     f"{problem} Write the reply to the customer again."}]
            continue
        if problem:
            print(f"[AI] Reply still wrong after a retry ({problem}); not used")
            return None
        return _with_details(turn, text)
    print("[AI] Too many steps for one message; not used")
    return None


def respond(business: dict, phone: str, message: str, lang: str = "ur") -> "str | None":
    """AURA's reply written by the AI agent, or None when no AI could answer (the classic engine answers)."""
    providers = _providers()
    if not providers:
        return None
    bid = business["id"]
    convo = _load(bid, phone)
    draft_before = convo.get("draft")
    convo["turn"] += 1
    services = db.list_services(bid)
    note = "reply in English" if lang == "en" else "reply in Roman Urdu (English letters)"
    base = ([{"role": "system", "content": _system_prompt(business, services, phone, lang, convo)}]
            + convo["history"] + [{"role": "user", "content": f"{message}\n\n[AURA note: {note}]"}])
    turn = Turn(business, phone, message, services, convo, lang)
    reply = None
    for i, provider in enumerate(providers):
        reply = _run(provider, base, turn, can_switch=i < len(providers) - 1)
        if reply is not None:
            break
        if turn.booked or turn.cancelled or turn.escalated:      # something already happened: report it
            reply = _after_actions(turn)
            break
    if reply is None:
        if turn.prepared:                    # details prepared but never shown: back to what the customer saw
            convo["draft"] = draft_before
            convo["turn"] -= 1
            _save(bid, phone, convo)
        return None
    convo["history"] = (convo["history"] + [{"role": "user", "content": message},
                                            {"role": "assistant", "content": reply}])[-HISTORY_LIMIT:]
    _save(bid, phone, convo)
    return reply


def confirm_without_ai(business: dict, phone: str, message: str, lang: str = "ur") -> "str | None":
    """No AI is answering right now, but the customer clearly agrees to booking (or cancellation) details the AI
    showed them: carry it out with the same checks, and say so. None if there is nothing to confirm."""
    bid = business["id"]
    convo = _load(bid, phone)
    draft = convo.get("draft")
    if not draft:
        return None
    convo["turn"] += 1
    turn = Turn(business, phone, message, db.list_services(bid), convo, lang)
    if draft.get("kind") == "booking":
        turn.confirm_booking({})
    else:
        turn.confirm_cancel({})
    if not (turn.booked or turn.cancelled):
        return None
    reply = _after_actions(turn)
    convo["history"] = (convo["history"] + [{"role": "user", "content": message},
                                            {"role": "assistant", "content": reply}])[-HISTORY_LIMIT:]
    _save(bid, phone, convo)
    print(f"[AI] No AI available; confirmed the prepared {draft.get('kind')} in code")
    return reply
