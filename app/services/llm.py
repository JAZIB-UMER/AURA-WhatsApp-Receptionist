"""The AI that writes AURA's conversational replies (the trained models still do the understanding).

Providers, tried in order: Groq (chat model, default openai/gpt-oss-120b; the same key as voice notes) ->
Gemini -> nothing (the caller then uses AURA's fixed reply). Every call asks for JSON, has a short timeout,
and never raises, so a missing key, a rate limit or a network problem only means "no AI reply".

Used for:
  converse()     small talk, objections ("too much costly"), side questions, unclear messages
  to_english()   AURA's reply in English for customers who write English (numbers and layout kept)
  meaning()      what an unclear reply to "confirm kar doon?" means
"""
import contextvars
import hashlib
import json
import re
import time
from contextlib import contextmanager

import requests

from app.services import config

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
TIMEOUT = 20

# Provider health, shared by everything that calls an AI (this module, nlu.py, assistant.py): after a rate limit,
# timeout or dropped connection a provider rests briefly, so the next message doesn't wait on it again.
_unavailable_until = {"groq": 0.0, "gemini": 0.0}
_offline = contextvars.ContextVar("aura_ai_offline", default=False)


def rest(provider: str, seconds: float):
    _unavailable_until[provider] = max(_unavailable_until.get(provider, 0.0), time.monotonic() + seconds)


def resting(provider: str) -> float:
    """Seconds until this provider is tried again (0 = ready)."""
    return max(0.0, _unavailable_until.get(provider, 0.0) - time.monotonic())


@contextmanager
def offline():
    """No AI calls inside this block: the classic engine answering during an AI outage stays fast."""
    token = _offline.set(True)
    try:
        yield
    finally:
        _offline.reset(token)


def is_offline() -> bool:
    return _offline.get()


# Groq's limits are per model: when the chat model is at its per-minute limit, this one (with its own limit)
# answers before the slower Gemini. AURA's checks on every reply keep the smaller model safe.
GROQ_BACKUP_MODEL = "openai/gpt-oss-20b"
MAX_ANSWER_TOKENS = 800          # thinking + a WhatsApp reply in JSON fit easily
MAX_MODEL_REST = 600             # a daily limit can need minutes; never rest a model longer than this


def _retry_after(response) -> float:
    """Groq's retry-after (seconds), within 5 s .. 10 min (per-minute limits clear fast, daily ones slower)."""
    try:
        return min(max(float((getattr(response, "headers", None) or {}).get("retry-after") or 30), 5), MAX_MODEL_REST)
    except (TypeError, ValueError):
        return 30


def _groq_models() -> list:
    main = config.get("chat_model")
    return [main] + ([GROQ_BACKUP_MODEL] if main != GROQ_BACKUP_MODEL else [])


def groq_ready() -> bool:
    """A Groq key is saved and one of its models is answering (not resting after a limit or a failure)."""
    return bool(config.get("groq_api_key")) and not resting("groq") and \
        any(not resting(f"groq:{m}") for m in _groq_models())


def _groq(prompt: str, temperature: float) -> dict:
    key = config.get("groq_api_key")
    if not key or resting("groq"):
        return {}
    for model in _groq_models():
        if resting(f"groq:{model}"):
            continue
        # max_completion_tokens: Groq reserves the whole maximum against the free limits before answering, so
        # without one (the default is huge) requests are refused even while most of the budget is unused.
        body = {"model": model, "temperature": temperature, "response_format": {"type": "json_object"},
                "max_completion_tokens": MAX_ANSWER_TOKENS, "messages": [{"role": "user", "content": prompt}]}
        if "gpt-oss" in model:
            body["reasoning_effort"] = "low"      # fewer tokens (the free tier counts them) and a faster answer
        try:
            response = requests.post(GROQ_CHAT_URL, timeout=TIMEOUT, headers={"Authorization": f"Bearer {key}"},
                                     json=body)
            if response.status_code == 429:               # this model's free limit: rest it as long as Groq says
                wait = _retry_after(response)
                rest(f"groq:{model}", wait)
                print(f"[AI] Groq {model} rate limit reached; resting it {wait:.0f} s")
                continue
            if response.status_code != 200:
                print(f"[AI] Groq answered {response.status_code}: {response.text[:150]}")
                return {}
            result = response.json()
            data = json.loads(result["choices"][0]["message"]["content"])
            print(f"[AI] Groq {model}: {(result.get('usage') or {}).get('total_tokens', '?')} tokens")
            return data if isinstance(data, dict) else {}
        except (requests.RequestException, ValueError, KeyError, IndexError) as e:
            print(f"[AI] Groq unavailable: {str(e)[:120]}")
            if isinstance(e, requests.RequestException):
                rest("groq", 30)
            return {}
    return {}


def ask_json(prompt: str, temperature: float = 0.2) -> dict:
    """A JSON answer from Groq, else Gemini, else {} (also {} inside offline())."""
    if is_offline():
        return {}
    data = _groq(prompt, temperature)
    if data:
        return data
    from app.services.nlu import _gemini_json            # (nlu imports this module too)
    return _gemini_json(prompt, temperature=temperature)


# ----------------------------------------------------------------- conversation
CONVERSE_PROMPT = """You are AURA, the WhatsApp receptionist of "__NAME__"__TYPE__ in Pakistan.
Reply to the customer like a warm, polite, helpful human receptionist: natural, 1 to 3 short sentences, no
lists. Write in __LANG__ (the customer's own language). Speak for the business as "hum"/"we", never "main"/"I".

Facts about the business. These are the ONLY facts you may state; use service names exactly as written:
- Services: __SERVICES__
- Open: __HOURS__
__PROGRESS__
Rules:
- Small talk ("kia haal hai", "how are you", "thanks"): answer warmly, then offer to help with a booking.
- Price objections ("too much costly", "mehenga hai", "discount?"): acknowledge politely, mention a cheaper service
  from the list if there is one (with its exact price), and say discounts are the owner's decision. Never offer a
  discount or a price that is not listed.
- Questions the facts don't answer (parking, address, experience, staff, payment methods...): say honestly that you
  don't have that information and that they can ask the owner on this number. Don't guess or invent anything.
- You cannot book, cancel or change anything yourself. If a booking is in progress, do NOT end with a question:
  AURA asks the next booking question right after your reply. Otherwise invite them to continue.
- If they want time to think or will reply later, say that's fine, no hurry.
- Never repeat the customer's words back as a greeting. No "Hum I ..." mixes: one language per sentence.

Customer's message: "__TEXT__"

Answer with JSON only: {"reply": "...", "understood": true | false}
"understood" is false only if the message is meaningless to you."""

LANG_NAMES = {"en": "English", "ur": "Roman Urdu (Urdu written in English letters, the way Pakistanis text)"}


def converse(text: str, business: dict, services: str, hours: str, lang: str = "ur",
             progress: str = "") -> "str | None":
    """A natural reply for a message outside the booking steps, from the business's real facts only.
    None if no AI is available or the message is meaningless."""
    prompt = (CONVERSE_PROMPT.replace("__NAME__", business["name"])
              .replace("__TYPE__", f" ({business['business_type']})" if business.get("business_type") else "")
              .replace("__SERVICES__", services or "none listed yet").replace("__HOURS__", hours)
              .replace("__LANG__", LANG_NAMES.get(lang, LANG_NAMES["ur"]))
              .replace("__PROGRESS__", f"- Booking in progress: {progress}\n" if progress else "")
              .replace("__TEXT__", text.replace('"', "'")[:500]))
    data = ask_json(prompt, temperature=0.3)
    reply = str(data.get("reply") or "").strip()
    if not reply or data.get("understood") is False:
        return None
    if not _numbers_ok(reply, services + " " + hours):
        print(f"[AI] Reply mentioned a number that isn't in the business facts; not used: {reply!r}")
        return None
    print(f"[AI] Reply for {text!r}")
    return reply[:700]


# ----------------------------------------------------------------- English replies
TRANSLATE_PROMPT = """Translate this WhatsApp message from a receptionist from Roman Urdu into natural, polite English.
Keep EXACTLY as they are: every line break, every bullet (•), every *bold* and _italic_ marker, every number, price,
time, date, name, service name and emoji. Translate the words into natural English a receptionist would
write (no repeated words like "please ... please"). If a line is already English, keep it.

Message:
__TEXT__

Answer with JSON only: {"text": "..."}"""

_translations: dict = {}          # text hash -> English (templates repeat a lot; saves free-tier quota)


def to_english(text: str, keep: "list | None" = None) -> str:
    """AURA's reply in English, with the same numbers, bullets and lines. The original if translating fails
    or anything important would change. keep: names (services) that must stay exactly as written."""
    if not text.strip():
        return text
    keep = [k for k in (keep or []) if k and k in text]
    key = hashlib.sha1(text.encode("utf-8")).hexdigest()
    if key in _translations:
        return _translations[key]
    prompt = TRANSLATE_PROMPT.replace("__TEXT__", text)
    if keep:
        prompt += "\nThese names must stay exactly as written (don't correct or reorder them): " + "; ".join(keep)
    data = ask_json(prompt, temperature=0)
    english = str(data.get("text") or "").strip()
    if not english or not _same_shape(text, english) or not all(k in english for k in keep):
        return text
    if len(_translations) > 500:
        _translations.clear()
    _translations[key] = english
    return english


NUMBER_RE = re.compile(r"\d+(?:[.,:]\d+)*")


def _numbers(text: str) -> list:
    return sorted(n.replace(",", "") for n in NUMBER_RE.findall(text))


def _same_shape(original: str, translated: str) -> bool:
    """Same numbers (prices, times, dates), same bullets and (nearly) the same lines."""
    return (_numbers(original) == _numbers(translated)
            and original.count("•") == translated.count("•")
            and abs(len(original.strip().splitlines()) - len(translated.strip().splitlines())) <= 1)


def _numbers_ok(reply: str, facts: str) -> bool:
    """Every number in an AI reply must come from the business facts (no invented prices or years)."""
    allowed = {n.replace(",", "") for n in NUMBER_RE.findall(facts)}
    return all(n.replace(",", "") in allowed for n in NUMBER_RE.findall(reply))
