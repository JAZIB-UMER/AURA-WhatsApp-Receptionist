"""Which language the customer writes in, so AURA answers in the same one.

"en"  English              ("I want to book a haircut tomorrow")
"ur"  Roman Urdu / mixed    ("kal haircut karwana hai"), and Urdu script
None  can't tell            ("ok", "3", "haircut") -> keep the conversation's language

A simple word count, no AI call: free and instant. Roman Urdu words win ties, because mixed messages
("mujhe appointment chahiye") should get Roman Urdu replies.
"""
import re

URDU_SCRIPT = re.compile(r"[؀-ۿݐ-ݿ]")
WORD = re.compile(r"[a-z']+")

ROMAN_URDU = {
    "hai", "hain", "hy", "he", "ho", "hon", "hoon", "hun", "tha", "thi", "kya", "kia", "kiya", "kyun", "kab", "kahan",
    "kaise", "kesay", "kese", "kitna", "kitne", "kitni", "mujhe", "mjhe", "mera", "meri", "mere", "aap", "ap", "apka",
    "apki", "aapka", "aapki", "hum", "humein", "kal", "parso", "aaj", "abhi", "baje", "bje", "bajay", "bajy", "subah",
    "sham", "raat", "dopahar", "chahiye", "chahye", "chaiye", "chahta", "chahti", "karna", "karni", "karwana",
    "karwani", "krna", "krni", "kar", "kr", "karo", "kro", "karein", "kardo", "kardein", "krdo", "dein", "den",
    "nahi", "nai", "nhi", "haan", "han", "ji", "jee", "acha", "achha", "theek", "thik", "shukriya", "bhai", "yaar",
    "wala", "wali", "ka", "ki", "ke", "ko", "se", "mein", "main", "par", "pe", "bhi", "aur", "lekin", "agar", "toh",
    "ye", "yeh", "wo", "woh", "koi", "kuch", "sab", "batao", "batayein", "bataen", "bata", "sakta", "sakti",
    "sakte", "hoga", "hogi", "mehenga", "mehnga", "sasta", "kam", "zyada", "ziada", "salam", "walaikum", "assalam",
}
ENGLISH = {
    "i", "i'd", "i'm", "want", "would", "like", "need", "can", "could", "you", "your", "please", "the", "a", "an",
    "is", "are", "am", "was", "for", "at", "on", "in", "of", "my", "what", "when", "where", "how", "which",
    "much", "many", "tomorrow", "today", "tonight", "morning", "evening", "afternoon", "available", "book", "booking",
    "cancel", "reschedule", "change", "time", "price", "cost", "costs", "expensive", "cheap", "thanks", "thank",
    "yes", "no", "it", "this", "that", "does", "have", "has", "there", "any", "with", "and", "or", "but", "not",
    "don't", "will", "should", "hello", "hi", "hey", "good", "great", "sure", "okay", "too", "very", "just", "make",
    "get", "be", "it's", "we", "our", "us", "open", "close", "closed", "next", "week", "monday", "friday",
}


def detect(text: str):
    """'en', 'ur' or None (not enough words to tell)."""
    if URDU_SCRIPT.search(text or ""):
        return "ur"
    words = WORD.findall((text or "").lower())
    ur = sum(w in ROMAN_URDU for w in words)
    en = sum(w in ENGLISH for w in words)
    if ur >= 1 and ur >= en:
        return "ur"
    if en >= 2 and en > ur:
        return "en"
    return None
