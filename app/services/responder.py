"""Hybrid mode (CALM-style): the natural voice on top of AURA's step-by-step engine.

  1. Understanding: AURA's trained models + rules (the LLM only when they are unsure, as before).
  2. Flow: the classic engine decides what happens: which detail to ask, calendar checks, summary, booking.
     It prepares its reply. Where the customer said something outside the steps (small talk, "rates zyada
     hain", "parking hai?"), it leaves the marker [[ANSWER]] instead of calling the AI itself.
  3. Voice (this module): ONE LLM call rewrites the prepared reply in natural Roman Urdu or English and writes
     the [[ANSWER]] part from the business's facts.

The rewrite is checked before it is sent: the same numbers (prices, times, dates), the same bullet lines and
details (service, name, ...), no "booked" the engine didn't say, no other scripts, English for English
customers. If it fails a check, or no AI is answering, the prepared reply is sent instead, so a customer
never gets a wrong fact, only a plainer sentence.
"""
import json
import re
from collections import Counter

from app.services import config, db, llm
from app.services.business import format_price, hours_text
from app.services.language import ROMAN_URDU, detect as detect_language
from app.services.state import SESSION_TTL, r as redis_client

ANSWER = "[[ANSWER]]"            # where the customer's side remark gets its answer
MEMORY = 6                       # recent messages the voice sees (3 back-and-forths)

PROMPT = """You are AURA, the WhatsApp receptionist of "__NAME__"__TYPE__ in Pakistan.
AURA's booking system has prepared the reply below. Rewrite it so it sounds like a warm, polite human
receptionist chatting on WhatsApp, in __LANG__.

FACTS (the only facts you may use):
Services: __SERVICES__
Open: __HOURS__

Recent chat:
__CHAT__
Customer's new message: "__MESSAGE__"

PREPARED REPLY:
<<<
__PREPARED__
>>>

Rules:
- Keep its meaning and every detail EXACTLY: all numbers, prices, times, dates, service names, the customer's
  name and every bullet line (you may translate only the words around them). Keep its final question or request.
- Don't add new offers, steps, questions or facts. Never say something is booked, moved or cancelled unless the
  prepared reply says so.
- __ANSWER_RULE__
- Don't greet (Salam, Hello...) unless the customer greeted in this message.
- Natural and short: no more than the prepared reply plus one or two short sentences. Speak as "hum"/"we".
  Bold with single *asterisks*. Roman Urdu only in English letters, never Hindi or Urdu script.

Answer with JSON only: {"reply": "..."}"""

ANSWER_RULE = ("Replace [[ANSWER]] with a short natural answer to the customer's message, using only the FACTS: "
               "small talk -> answer warmly; a price worry -> acknowledge it, name the cheapest listed service with "
               "its price, discounts are the owner's decision; anything the facts don't cover (address, parking, "
               "staff...) -> say you don't have that information and they can ask the owner on this number.")
NO_ANSWER_RULE = "If the customer greeted or thanked you, you may answer that in a few words first."

LANG_NAMES = {"en": "English. The prepared reply is in Roman Urdu: translate ALL of it into English, including the "
                    "labels and any question the owner wrote (e.g. 'Age bataein apni' -> 'What is your age?')",
              "ur": "Roman Urdu (Urdu in English letters, the way Pakistanis text)"}

# Without an AI: a plain answer for the [[ANSWER]] part, by what the customer said
FALLBACK_ANSWERS = (
    (re.compile(r"\b(kya|kia|kiya)\s*(haal|hal)|\bkaise|\bkese|how\s*are\s*(you|u)|khair", re.I),
     "Alhamdulillah, hum theek hain, shukriya! 😊"),
    (re.compile(r"costly|expensive|pricey|mehe?n?g|mhng|zyada|zaida|ziada|high|discount|sast|cheap|budget|kam", re.I),
     "Hamare rates fixed hain; discount ka faisla owner karte hain."),
)
FALLBACK_OTHER = "Is baare mein mere paas maloomat nahi; aap owner se isi number par pooch sakte hain."


# ----------------------------------------------------------------- the voice's short memory

def _key(business_id: int, phone: str) -> str:
    return f"talk:{business_id}:{phone}"


def _recent(business_id: int, phone: str) -> list:
    try:
        return list(json.loads(redis_client.get(_key(business_id, phone)) or "[]"))
    except (ValueError, TypeError):
        return []


def _remember(business_id: int, phone: str, message: str, reply: str):
    try:
        recent = (_recent(business_id, phone) + [["Customer", message], ["AURA", reply]])[-MEMORY:]
        redis_client.setex(_key(business_id, phone), SESSION_TTL, json.dumps(recent, ensure_ascii=False))
    except Exception as e:
        print(f"[Voice] Could not keep the recent chat: {e}")


def forget(business_id: int, phone: str):
    redis_client.delete(_key(business_id, phone))


# ----------------------------------------------------------------- availability

def available() -> bool:
    """Is an AI set up and answering (not resting after a rate limit or a failure)?"""
    return llm.groq_ready() or bool(config.get("gemini_api_key") and not llm.resting("gemini"))


# ----------------------------------------------------------------- checks

NUMBER_RE = re.compile(r"\d+(?:[.,:]\d+)*")
OTHER_SCRIPT_RE = re.compile(r"[ऀ-ॿ؀-ۿ]")
DONE_RE = re.compile(r"\b(book|confirm|cancel|shift)\w*\s*(ho\s*gay[ia]|ho\s*chuk[ia]|(kar|kr)\s*d(i|ia|iya|ya)\b)|"
                     r"\b(has|have)\s*been\s*(booked|confirmed|cancell?ed|moved|rescheduled)\b|"
                     r"\b(booking|appointment)\s*(is\s*)?(now\s*)?(confirmed|cancell?ed)\b|✅", re.IGNORECASE)


CLOCK_RE = re.compile(r"\b(1[0-2]|0?[1-9])[:.]([0-5]\d)\s*([ap])\.?\s*m\b", re.IGNORECASE)


def _numbers(text: str) -> Counter:
    """Every number, as a count ('04 Dec' and '4 Dec' are the same 4; 'Rs 1,000' is 1000)."""
    found = []
    for n in NUMBER_RE.findall(text):
        n = n.replace(",", "")
        found.append(n.lstrip("0") or "0" if n.isdigit() else n)
    return Counter(found)


def _clocks(text: str) -> set:
    return {f"{int(h)}:{m} {ap.upper()}M" for h, m, ap in CLOCK_RE.findall(text or "")}


def _words(text: str) -> list:
    return re.findall(r"[^\W_]+", text.lower())


def _plain(text: str) -> str:
    return re.sub(r"[*_~`]", "", text)


def _details(prepared: str) -> list:
    """What must survive word for word: the value of every '• Label: value' line (service, time, name, ...)."""
    values = []
    for line in _plain(prepared).splitlines():
        m = re.match(r"\s*•\s*[^:]{1,30}:\s*(.+)$", line)
        if m and m.group(1).strip() not in ("—", "-"):
            values.append(m.group(1).strip())
    return values


# Roman Urdu words that never appear in an English sentence (unlike "he", "main", "par", "ye"...)
URDU_MARKERS = (ROMAN_URDU - {"he", "main", "par", "pe", "han", "ho", "hon", "ye", "ki", "ka", "ke", "ko", "se", "kam",
                              "sab", "bhai", "ji", "jee", "salam", "walaikum", "assalam", "ap", "hum", "kar", "kr",
                              "den", "wo", "toh", "aur"}) | {
    "bataein", "batayein", "bataiye", "apni", "apna", "kijiye", "dijiye", "chahenge", "karein", "kardoon",
    "doon", "dun", "waqt", "naam", "liye", "gayi", "gaya", "jayega", "hamari", "hamare", "aapko"}


def _urdu_words(text: str, services: list) -> list:
    """Clear Roman Urdu words in a reply that should be English (service names don't count)."""
    allowed = {w for s in services for w in _words(s["name"])}
    return [w for w in _words(_plain(text)) if w in URDU_MARKERS and w not in allowed]


def problem(prepared: str, rewrite: str, services: list, lang: str, business: dict) -> "str | None":
    """Why this rewrite must not be sent, else None."""
    if not rewrite.strip():
        return "empty"
    if ANSWER in rewrite:
        return "left [[ANSWER]] in"
    if OTHER_SCRIPT_RE.search(rewrite):
        return "used Hindi/Urdu script"
    if lang == "en" and (detect_language(rewrite) == "ur" or _urdu_words(rewrite, services)):
        return f"not English ({', '.join(_urdu_words(rewrite, services)[:3])})"
    body = prepared.replace(ANSWER, "")
    facts = " ".join(f"{s['name']} {format_price(s['price']) if s.get('price') else ''} {s.get('duration_min', '')}"
                     for s in services) + " " + hours_text(business)
    have, kept = _numbers(_plain(body)), _numbers(_plain(rewrite))
    lost = [n for n, count in have.items() if kept[n] < count]
    if lost:
        return f"lost or changed a number ({lost[0]})"
    extra = [n for n in kept if n not in have and n not in _numbers(facts)]
    if extra:
        return f"added a number that isn't a fact ({extra[0]})"
    wrong = _clocks(_plain(rewrite)) - _clocks(_plain(body)) - _clocks(facts)
    if wrong:
        return f"a time that isn't a fact ({sorted(wrong)[0]}; AM/PM?)"
    if body.count("•") != rewrite.count("•"):
        return "changed the bullet lines"
    said = set(_words(_plain(rewrite)))
    missing = [v for v in _details(body) if not set(_words(v)) <= said]
    if missing:
        return f"changed a detail ({missing[0]})"
    names = [s["name"] for s in services if s["name"].lower() in body.lower()]
    if any(n.lower() not in rewrite.lower() for n in names):
        return "renamed a service"
    if DONE_RE.search(_plain(rewrite)) and not DONE_RE.search(_plain(body)):
        return "said something was done that wasn't"
    if len(rewrite) > len(body) * 2 + 300:
        return "too long"
    return None


# ----------------------------------------------------------------- the rewrite

def _prompt(business: dict, services: list, recent: list, message: str, prepared: str, lang: str) -> str:
    service_text = "; ".join(f"{s['name']} {format_price(s['price']) if s.get('price') else ''} "
                             f"({s.get('duration_min') or 30} min)" for s in services) or "none listed yet"
    chat = "\n".join(f"{who}: {text[:300]}" for who, text in recent) or "(new conversation)"
    return (PROMPT.replace("__NAME__", business["name"])
            .replace("__TYPE__", f" ({business['business_type']})" if business.get("business_type") else "")
            .replace("__LANG__", LANG_NAMES.get(lang, LANG_NAMES["ur"]))
            .replace("__SERVICES__", service_text).replace("__HOURS__", hours_text(business))
            .replace("__CHAT__", chat).replace("__MESSAGE__", message.replace('"', "'")[:500])
            .replace("__PREPARED__", prepared)
            .replace("__ANSWER_RULE__", ANSWER_RULE if ANSWER in prepared else NO_ANSWER_RULE))


def _fill_answer(prepared: str, message: str, business: dict, services: list, lang: str, ai: bool) -> str:
    """The prepared reply with [[ANSWER]] written: by the AI's side-answer call if possible, else a plain line."""
    if ANSWER not in prepared:
        return prepared
    answer = None
    if ai:
        from app.services.agent import chat_reply_now       # (agent imports this module)
        answer = chat_reply_now(message, business, services, lang)
    if not answer:
        answer = next((text for pattern, text in FALLBACK_ANSWERS if pattern.search(message)), FALLBACK_OTHER)
    return prepared.replace(ANSWER, answer).strip()


def naturalize(business: dict, phone: str, message: str, prepared: str, lang: str) -> str:
    """The customer's reply: the prepared reply rewritten naturally (one AI call), or the prepared reply itself
    (made complete) when no AI answers or the rewrite fails a check."""
    bid = business["id"]
    services = db.list_services(bid)
    reply = None
    if available() and not llm.is_offline():
        data = llm.ask_json(_prompt(business, services, _recent(bid, phone), message, prepared, lang), temperature=0.3)
        rewrite = str(data.get("reply") or "").strip()
        why = problem(prepared, rewrite, services, lang, business) if rewrite else "no answer"
        if why is None:
            reply = rewrite
        else:
            print(f"[Voice] Rewrite not used ({why}): {rewrite[:120]!r}")
    if reply is None:                                 # plain but correct: AURA's own reply
        reply = _fill_answer(prepared, message, business, services, lang, ai=available())
        if lang == "en" and available():
            reply = _english(reply, services, business)
    _remember(bid, phone, message, reply)
    return reply


def _english(text: str, services: list, business: dict) -> str:
    """AURA's own reply translated for an English customer, accepted only if it keeps every fact."""
    data = llm.ask_json(llm.TRANSLATE_PROMPT.replace("__TEXT__", text), temperature=0)
    english = str(data.get("text") or "").strip()
    why = problem(text, english, services, "en", business) if english else "no answer"
    if why:
        print(f"[Voice] Translation not used ({why}): {english[:120]!r}")
        return text
    return english
