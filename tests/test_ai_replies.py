"""Language detection and the AI reply layer (Groq -> Gemini -> AURA's own reply). Offline: the AI is faked.

Run:  python tests/test_ai_replies.py
"""
import os
import sys
import tempfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["AURA_DB"] = os.path.join(tempfile.mkdtemp(), "ai_test.db")   # never touch the real database

from app.services import config, llm  # noqa: E402
from app.services.language import detect  # noqa: E402

checks = []


def check(name, cond, detail=""):
    checks.append(bool(cond))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + ("" if cond else f"  -> {detail}"))


print("Which language the customer writes")
cases = {
    "I want to book a haircut tomorrow": "en", "that's too expensive for me": "en", "how much does it cost?": "en",
    "kal haircut karwana hai": "ur", "mujhe appointment chahiye": "ur", "kia haal hy": "ur", "too much costly yaar": "en", "ye bohat mehenga hai": "ur",
    "haircut book kar do": "ur", "کل تین بجے": "ur", "ok": None, "3": None, "haircut": None, "yes": None,
}
for text, want in cases.items():
    check(f"{text!r} -> {want}", detect(text) == want, detect(text))

print("English replies keep every number, bullet and line")
summary = "*Ye booking confirm kar doon?*\n• Service: Pedicure (Rs 2,000)\n• Waqt: Saturday 6 Dec, 4:00 PM\n\nReply *yes*"
good = "*Shall I confirm this booking?*\n• Service: Pedicure (Rs 2,000)\n• Time: Saturday 6 Dec, 4:00 PM\n\nReply *yes*"
with mock.patch.object(llm, "ask_json", return_value={"text": good}):
    llm._translations.clear()
    check("a faithful translation is used", llm.to_english(summary) == good)
for bad, why in [(good.replace("2,000", "200"), "a changed price"), (good.replace("4:00", "5:00"), "a changed time"),
                 (good.replace("• Time", "Time"), "a lost bullet"), ("", "no answer")]:
    with mock.patch.object(llm, "ask_json", return_value={"text": bad}):
        llm._translations.clear()
        check(f"{why} -> AURA's own reply is kept", llm.to_english(summary) == summary)
with mock.patch.object(llm, "ask_json", return_value={"text": good}) as ai:
    llm._translations.clear()
    llm.to_english(summary)
    llm.to_english(summary)
    check("the same reply is translated once (saves free-tier quota)", ai.call_count == 1)
menu = "*Kaunsi service chahiye?*\n• Haircut Detailed — Rs 1,000 (45 min)\n• Menicure — Rs 1,500 (30 min)"
renamed = "*Which service would you like?*\n• Detailed Haircut — Rs 1,000 (45 min)\n• Manicure — Rs 1,500 (30 min)"
with mock.patch.object(llm, "ask_json", return_value={"text": renamed}):
    llm._translations.clear()
    check("a translation that renames the owner's services is not used",
          llm.to_english(menu, keep=["Haircut Detailed", "Menicure", "Pedicure"]) == menu)

print("AI replies may only use the business's facts")
BUSINESS = {"name": "Glow Salon", "business_type": "Salon"}
SERVICES = "Haircut — Rs 500 (30 min); Pedicure — Rs 2,000 (30 min)"
HOURS = "Mon–Sat, 10:00 AM – 8:00 PM"
with mock.patch.object(llm, "ask_json", return_value={"reply": "Haircut sirf Rs 500 ka hai, book kar doon?",
                                                      "understood": True}):
    check("a reply with listed prices is used", llm.converse("mehenga hai", BUSINESS, SERVICES, HOURS)
          == "Haircut sirf Rs 500 ka hai, book kar doon?")
with mock.patch.object(llm, "ask_json", return_value={"reply": "Hum 5 saal se kaam kar rahe hain!", "understood": True}):
    check("an invented number ('5 saal') -> not used", llm.converse("kitne saal se?", BUSINESS, SERVICES, HOURS) is None)
with mock.patch.object(llm, "ask_json", return_value={"reply": "Aap ko Rs 300 discount mil jaye ga", "understood": True}):
    check("an invented price / discount -> not used", llm.converse("discount?", BUSINESS, SERVICES, HOURS) is None)
with mock.patch.object(llm, "ask_json", return_value={"reply": "?", "understood": False}):
    check("a meaningless message -> no AI reply", llm.converse("asdf", BUSINESS, SERVICES, HOURS) is None)
with mock.patch.object(llm, "ask_json", return_value={}) as ai:
    llm.converse("too expensive", BUSINESS, SERVICES, HOURS, lang="en")
    prompt = ai.call_args[0][0]
    check("the prompt asks for the customer's language and lists the real facts",
          "Write in English" in prompt and "Rs 2,000" in prompt and "10:00 AM" in prompt)

print("Provider chain: Groq -> Gemini -> nothing")


class Resp:
    def __init__(self, status, content=""):
        self.status_code, self.text = status, content
        self._content = content

    def json(self):
        return {"choices": [{"message": {"content": self._content}}]}


config.save({"groq_api_key": "gsk_test_key_0123456789"})
llm._unavailable_until["groq"] = 0
with mock.patch.object(llm.requests, "post", return_value=Resp(200, '{"reply": "from groq"}')), \
        mock.patch("app.services.nlu._gemini_json", return_value={"reply": "from gemini"}) as gem:
    check("Groq answers first", llm.ask_json("x") == {"reply": "from groq"} and not gem.called)
with mock.patch.object(llm.requests, "post", return_value=Resp(429, "rate limit")), \
        mock.patch("app.services.nlu._gemini_json", return_value={"reply": "from gemini"}):
    check("Groq rate limit -> Gemini", llm.ask_json("x") == {"reply": "from gemini"})
with mock.patch.object(llm.requests, "post", return_value=Resp(200, '{"reply": "from groq"}')) as post, \
        mock.patch("app.services.nlu._gemini_json", return_value={"reply": "from gemini"}):
    check("after a rate limit Groq rests a minute (no hammering)", llm.ask_json("x") == {"reply": "from gemini"}
          and not post.called)
llm._unavailable_until["groq"] = 0
with mock.patch.object(llm.requests, "post", side_effect=llm.requests.ConnectionError("down")), \
        mock.patch("app.services.nlu._gemini_json", return_value={}):
    check("both down -> {} (AURA then uses its own reply)", llm.ask_json("x") == {})
check("default chat model", config.get("chat_model") == "openai/gpt-oss-120b")

print(f"\n{sum(checks)}/{len(checks)} checks passed")
sys.exit(0 if all(checks) else 1)
