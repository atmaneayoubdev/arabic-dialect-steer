"""Small, conservative lexicons used for data QA and as a secondary dialect metric.

EMIRATI: words that are dialectal (not MSA) and typical of Emirati Arabic. Ambiguous items that also exist in MSA
(e.g. حق، لين، زين، ريال، سير، عيال) are deliberately excluded.
OTHER_DIALECT: frequent markers of non-Emirati varieties (Saudi/Najdi, Egyptian, Levantine, Maghrebi), used to
flag drift towards the wrong dialect.
"""
import re

EMIRATI = {
    # want / need
    "ابا", "أبا", "ابي", "أبي", "تبا", "تبي", "يبا", "يبي", "نبا", "نبي", "تبون", "يبون", "ابغي", "أبغي", "تبغي", "بغيت",
    # question words / adverbs
    "شو", "شوه", "ليش", "شلون", "وين", "منو", "ياتو", "الحين", "هالحين", "وايد", "شوي", "شوية", "عقب", "باكر",
    "الياي", "اليايه", "هني", "هنيه", "بعدني", "عسب", "علشان", "عشان", "بس", "هيه", "ايه",
    # negation
    "مب", "مُب", "موب",
    # greetings / politeness
    "شحالك", "شحالج", "شحالكم", "شحالكن", "شلونك", "شلونج", "شخبارك", "السموحة", "مشكور", "مشكورة", "ابشر", "ابشري",
    "فمان", "هلا",
    # verbs and ج→ي forms
    "يرمس", "ارمس", "نرمس", "ترمس", "رمست", "رمسني", "يسوي", "اسوي", "نسوي", "تسوي", "سويت", "بسوي", "ياي", "يايه",
    "ييي", "تيي", "اييب", "ييب", "ياب", "يبت", "بييب", "يلس", "يالس", "يديد", "يديدة", "مسيد", "يامعة", "يوعان",
    "تحاتي", "يحاتي", "انطر", "عطني", "عطيني", "بسير", "اسير", "أسير", "نسير", "تسير", "يسير", "سرت",
    # pronouns / possessives / with
    "انته", "انتي", "انتو", "انتوا", "وياك", "وياج", "وياي", "ويانا", "وياكم", "وياه", "وياها", "حقي", "حقك", "حقج",
    "حقكم", "حقنا", "هذيلا", "هذيل", "ذيك", "هاي",
    # nouns
    "بيزات", "يهال", "دوام", "موتر", "ياهل", "قطوة", "ريوق", "هالحزة", "زاهب", "برع", "يباله", "يبالها", "يبالك",
    "عيبني", "عيبك", "عيبتني", "يايين", "ياكم", "ياني", "ياك", "طرش", "يطرش", "اطرش", "بطرش", "نطرش", "طرشت",
    "تطرش", "هالشهر", "هالمرة", "شحال", "امايه", "اليديد", "اليديدة", "الياية", "يديدة",
}

OTHER_DIALECT = {
    # Saudi / Najdi specific
    "وش", "ايش", "إيش", "ابغى", "أبغى", "تبغى", "يبغى", "مرة",
    # Egyptian
    "عايز", "عاوز", "ازيك", "إزيك", "كده", "كدا", "دلوقتي", "اوي", "أوي", "ليه", "بتاع", "بتاعي", "مش", "عشان",
    # Levantine
    "بدي", "بدك", "هلق", "هلأ", "كتير", "شي", "منيح", "هيك", "ليك",
    # Maghrebi
    "بزاف", "واش", "كيفاش", "دابا", "علاش", "ديال",
}
# "عشان" is Gulf and Egyptian; keep it Emirati-side only. "ابي/أبي" (= my father in MSA) is too ambiguous.
OTHER_DIALECT -= {"عشان", "شي", "مرة"}
EMIRATI -= {"ابي", "أبي", "أبا", "حقي", "حقك", "حقكم", "حقنا"}  # MSA homographs (my father / my right)

_TOK = re.compile("[ء-غـ-ْٱ-ۓ]+")  # Arabic letters (+harakat), no punctuation
_PROCLITICS = ("وبال", "وال", "بال", "فال", "ال", "و", "ف")
_ENCLITICS = ("كم", "هم", "ها", "نا", "ني", "ك", "ج", "ه", "ي")


def tokens(text: str) -> list[str]:
    return _TOK.findall(text)


def _norm(w: str) -> str:
    return re.sub(r"[\u0640\u064B-\u0652]", "", w)


def _candidates(w: str):
    yield w
    stems = [w] + [w[len(p):] for p in _PROCLITICS if w.startswith(p) and len(w) - len(p) >= 2]
    for s in stems[1:]:
        yield s
    for s in stems:
        for e in _ENCLITICS:
            if s.endswith(e) and len(s) - len(e) >= 3:
                yield s[: -len(e)]


def is_marker(w: str, lex: set[str]) -> bool:
    return any(c in lex for c in _candidates(_norm(w)))


def count_markers(text: str, lex: set[str]) -> int:
    return sum(1 for w in tokens(text) if is_marker(w, lex))


def marker_rate(text: str, lex: set[str] = EMIRATI) -> float:
    """Markers per 100 Arabic words."""
    t = tokens(text)
    return 100.0 * count_markers(text, lex) / max(len(t), 1)


def arabic_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if "؀" <= c <= "ۿ") / len(letters)


_AR = re.compile(r"[^ء-غف-ي\s]")


def normalize(t: str) -> str:
    t = re.sub(r"[ً-ْـ]", "", t)  # harakat, tatweel
    t = re.sub("[أإآ]", "ا", t).replace("ى", "ي")
    t = _AR.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


