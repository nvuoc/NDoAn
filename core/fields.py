"""Chuẩn hóa lời khách và tách số, giờ đón, thành phần địa chỉ."""

import re
import unicodedata
from datetime import date, datetime, time, timedelta, timezone

from .models import AddressParts, TimeChange, TimeClarification


def folded_text(text: str) -> str:
    return "".join(
        char for char in unicodedata.normalize("NFD", text.casefold().replace("đ", "d"))
        if not unicodedata.combining(char)
    )


def normalized(text: str) -> str:
    return " ".join(folded_text(text).split())


def clean(text: str) -> str:
    return re.sub(r"[^\w/]+", " ", normalized(text)).strip()


def contains(label, detail):
    return bool(detail) and f" {detail} " in f" {label} "


# Số dùng chung cho giờ hẹn, số nhà và số hành khách.
WORDS = {"không": 0, "một": 1, "mốt": 1, "hai": 2, "ba": 3, "bốn": 4, "tư": 4,
         "năm": 5, "lăm": 5, "sáu": 6, "bảy": 7, "bẩy": 7, "tám": 8, "chín": 9}
DIGIT = "(?:" + "|".join(WORDS) + ")"
NUMBER = rf"(?:\d{{1,3}}|(?:{DIGIT} mươi|mười)(?: {DIGIT})?|{DIGIT})"


def number(word):
    if word.isdigit():
        return int(word)
    if word in WORDS:
        return WORDS[word]
    tens, _, units = word.replace("mười", "một mươi").partition(" mươi")
    return WORDS[tens] * 10 + WORDS.get(units.strip(), 0)


# Giờ đón theo múi giờ Việt Nam.
VIETNAM = timezone(timedelta(hours=7))
DAY = (r"(?:ngày kia|ngày mốt|(?:ngày )?mai|(?:hôm )?nay|ngày \d{1,2}[/.-]\d{1,2}(?:[/.-]\d{4})?"
       r"|ngày \d{1,2} tháng \d{1,2}(?: năm \d{4})?)")
PERIOD = r"(?:sáng|trưa|chiều|tối|đêm)"
DATE_PART = rf"(?:{PERIOD}\s+)?{DAY}"
CLOCK = rf"(?P<hour>{NUMBER})\s*(?:giờ|(?<![^\W\d_])h(?=\b|\d)|:)(?:\s*(?P<minute>rưỡi|{NUMBER})(?:\s*phút)?)?"
WHEN = re.compile(rf"\b(?:(?P<before>{DATE_PART})[ ,]+)?(?:lúc\s+)?{CLOCK}"
                  rf"(?:\s+(?P<period>{PERIOD}))?(?:\s+(?P<after>{DAY}))?\b")
RELATIVE = re.compile(rf"\b(?:sau\s+(?P<n>nửa|{NUMBER})\s*(?P<unit>phút|tiếng|giờ)(?P<half> rưỡi)?"
                      rf"|(?P<count>nửa|{NUMBER})\s*(?P<later>phút|tiếng|giờ)(?P<plus> rưỡi)?\s+nữa)\b")
NOW = re.compile(r"\b(?:đi ngay|đón ngay(?!\s+(?:tại|ở|trước|sau)\b)|đi bây giờ|đón bây giờ|ngay bây giờ)\b")
DAY_ONLY = re.compile(rf"\b(?:{PERIOD}\s+(?:nay|{DAY})|{DAY})\b")


def pickup_label(state):
    if state.pickup_time_mode == "now":
        return "đi ngay"
    local = datetime.fromisoformat(state.scheduled_pickup_at_utc).astimezone(VIETNAM)
    return f"{local:%H} giờ {local:%M} ngày {local:%d/%m/%Y}"


def resolve_day(phrase, today):
    if "mai" in phrase:
        return today + timedelta(days=1)
    if "kia" in phrase or "mốt" in phrase:
        return today + timedelta(days=2)
    if match := re.search(r"(\d{1,2})(?:[/.-]| tháng )(\d{1,2})(?:(?:[/.-]| năm )(\d{4}))?", phrase):
        return date(int(match[3] or today.year), int(match[2]), int(match[1]))
    return today


def clarification(prompt, day=None, period=""):
    return TimeChange(clarification=TimeClarification(prompt=prompt, day=day.isoformat() if day else None,
                                                     period=period))


def remaining(text, match):
    before = re.sub(r"\b(?:vào lúc|vào|lúc|hẹn lúc)\s*$", "", text[:match.start()], flags=re.I)
    rest = (before.rstrip(" ,") + " " + text[match.end():].lstrip(" ,")).strip(" ,.!?")
    if re.fullmatch(r"(?i)(?:(?:thôi|vậy|cho|mình|tôi|em|muốn|xin|hãy|đón|đi|đổi|sang|"
                    r"hẹn|giờ|lại|xe|đặt|mới|lịch|là|vào|nhé|nha|ạ|thành|thời|gian|giúp)\s*)*", rest):
        return ""
    return rest


def extract_time(text, started_at, hint=None):
    """Trả thay đổi đã kiểm tra và phần lời còn lại để tra địa điểm/chọn xe."""
    text = unicodedata.normalize("NFC", text)
    plain = text.lower()
    local = datetime.fromtimestamp(started_at, VIETNAM)
    correction = re.search(r"\b(?:không phải|không đi|đừng đón).+?\b(?:mà là|mà|đổi sang|thay vào đó)\s+", plain)
    if correction:
        return extract_time(text[correction.end():], started_at, hint)
    if re.search(r"\b(?:không|đừng|chưa muốn)\s+(?:phải |muốn |đổi sang )?(?:đi|đón|hẹn)\b", plain):
        return None, text
    matches = list(WHEN.finditer(plain))
    relative = RELATIVE.search(plain)
    if relative:
        matches = [m for m in matches if not (relative.start() <= m.start() and m.end() <= relative.end())]
    if len(matches) > 1 or (matches and relative):
        return clarification("Bạn muốn chọn giờ nào làm giờ đón?"), ""
    if matches and re.search(r"\b(?:chuyến bay|giờ bay|cất cánh|hạ cánh|có mặt|đến nơi|giờ đến|bây giờ là)\b", plain):
        return clarification("Mình cần giờ xe đón bạn. Bạn muốn lên xe lúc nào?"), ""
    # Ask for a calendar date rather than silently drop an unsupported qualifier.
    if re.search(r"\b(?:tuần (?:sau|tới)|(?:thứ (?:hai|ba|tư|năm|sáu|bảy)|chủ nhật))\b", plain) and (
            WHEN.search(plain) or re.search(r"\b(?:hẹn|đón (?:vào|lúc)|đi vào)\b", plain)):
        return clarification("Bạn nói ngày, tháng và giờ cụ thể để mình hẹn đúng lịch nhé."), ""
    if match := NOW.search(plain):
        return TimeChange(), remaining(text, match)
    if match := relative:
        value = match["n"] or match["count"]
        count = 0.5 if value == "nửa" else number(value)
        if match["half"] or match["plus"]:
            count += 0.5
        minutes = count if (match["unit"] or match["later"]) == "phút" else 60 * count
        scheduled = local + timedelta(minutes=minutes)
    else:
        match = matches[0] if matches else None
        if not match and hint and re.fullmatch(NUMBER, plain):
            return extract_time(text + " giờ", started_at, hint)
        if not match:
            day_match = DAY_ONLY.search(plain)
            if not day_match or (day_match[0] in {"mai", "nay"} and
                                 not re.fullmatch(r"(?:đón |đi |hẹn |để )?mai(?: nhé)?", plain)):
                return None, text
            try:
                day = resolve_day(day_match[0], local.date())
            except ValueError:
                return clarification("Bạn nói lại ngày và giờ đón giúp mình nhé."), remaining(text, day_match)
            period = re.search(PERIOD, day_match[0])
            return clarification("Bạn muốn đón lúc mấy giờ?", day, period[0] if period else ""), remaining(text, day_match)
        day_text = match["before"] or match["after"] or ""
        # “Bạch Mai lúc bảy giờ” contains a venue name, not a relative date.
        if match["before"] == "mai" and re.search(r"\b(?:bạch|hoàng|thanh|ngọc)\s+$", plain[:match.start()]):
            match = WHEN.search(plain, match.start() + 3)
            day_text = match["after"] or ""
        period = match["period"] or next(iter(re.findall(PERIOD, day_text)), "")
        try:
            day = (date.fromisoformat(hint.day) if hint and hint.day and not day_text
                   else resolve_day(day_text, local.date()))
            period = period or (hint.period if hint and not day_text else "")
            hour = number(match["hour"])
            minute = 30 if match["minute"] == "rưỡi" else number(match["minute"] or "0")
            if period in {"chiều", "tối", "trưa", "đêm"} and 1 <= hour < 12:
                hour += 12
            if period == "đêm" and hour == 12:
                hour = 0
            scheduled = datetime.combine(day, time(hour, minute), VIETNAM)
        except ValueError:
            return clarification("Giờ hoặc ngày vừa nói chưa hợp lệ. Bạn muốn đón lúc nào?"), remaining(text, match)
    if scheduled <= local:
        change = clarification("Giờ đó đã qua. Bạn muốn đi ngay hay hẹn giờ nào khác?")
    else:
        change = TimeChange(pickup_time_mode="scheduled",
                            scheduled_pickup_at_utc=scheduled.astimezone(timezone.utc).isoformat(timespec="seconds"))
    return change, remaining(text, match)


# Kiểm tra và chỉnh từng thành phần địa chỉ.
PREFIXES = {
    "house_number": r"so nha|so", "alley": r"ngo|ngach|hem",
    "street": r"duong|pho|dai lo|quoc lo|tinh lo", "ward": r"phuong|xa|thi tran",
    "district": r"quan|huyen|thi xa", "province": r"tinh|thanh pho|tp",
    "entrance": r"cong(?! (?:vien|ty|an|nghiep|nghe|trinh)\b)|loi vao|cua vao",
}
COMPONENT = re.compile(r"\b(?:" + "|".join(f"(?P<{key}>{pattern})" for key, pattern in PREFIXES.items()) + r")\s+")
GEOGRAPHY = re.compile(r"\b(?:tinh|thanh pho|tp|phuong|xa|quan|huyen)\s+\S")
PLUS_CODE = re.compile(r"\b[A-Z0-9]{4,8}\+[A-Z0-9]{2,3}\b", re.I)
NOT_AN_ADDRESS = re.compile(
    r"\b(?:cho tôi|đưa tôi|đón tôi|đón ở|đón tại|đặt xe|muốn đi|muốn đến|"
    r"từ .+ (?:đến|đi|tới)|đi đến|đi tới|đi qua|xe (?:bốn|bảy|4|7) chỗ|"
    r"bao nhiêu|mấy giờ|không phải|à nhầm|hay là|hoặc|ừm|ờ)\b|"
    r"(?:^| )đi | đến |^từ | giờ(?: |$)", re.I)


def unsafe_query(value):
    """Loại câu đặt xe, lựa chọn mâu thuẫn và từ quá chung trước khi tra bản đồ."""
    text = " ".join(value.split())
    return (not text or bool(NOT_AN_ADDRESS.search(text)) or
            text.casefold() in {"à", "ừ", "dạ", "vâng", "nhà ga", "bến xe", "sân bay", "bệnh viện", "trường học"})


def address_parts(text):
    text = unicodedata.normalize("NFC", text).strip(" ,.")
    text = normalize_numbers(text)
    matches = list(COMPONENT.finditer(folded_text(text)))
    values = {}
    if not matches:
        return AddressParts(name=text) if text else AddressParts()
    prefix = text[:matches[0].start()].strip(" ,")
    if prefix:
        values["name"] = prefix
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        segment = text[match.start():end].strip(" ,.")
        if match.lastgroup == "house_number" and (m := re.fullmatch(r"(số(?: nhà)? [0-9A-Za-z/]+) (.+)",segment,re.I)):
            segment, values["street"] = m.groups()
        values[match.lastgroup] = segment
    return AddressParts(**values)


def query_parts(parts):
    labels = {"house_number": "số", "alley": "ngõ", "street": "đường", "ward": "phường",
              "district": "quận", "province": "tỉnh", "entrance": "cổng"}
    values = []
    for key, value in parts.model_dump().items():
        if not value:
            continue
        if key in PREFIXES and not re.match(r"^(?:" + PREFIXES[key] + r")\b", folded_text(value)):
            value = labels[key] + " " + value
        values.append(value)
    return ", ".join(values)


def edit_parts(original, patch, clear=()):
    values = original.model_dump()
    values.update({key: None for key in clear})
    values.update(patch.model_dump(exclude_none=True))
    return AddressParts(**values)


def spoken_address(text):
    return re.sub(r"\s+", " ", PLUS_CODE.sub("", text)).strip(" ,")


def has_explicit_geography(text):
    return bool(GEOGRAPHY.search(folded_text(text)))


# Giữ phần tên đường khi khách chỉ sửa số nhà.
HOUSE_WORD = rf"(?:{DIGIT} trăm(?: (?:linh |lẻ )?{NUMBER})?|{NUMBER})"
SPOKEN_NO = re.compile(
    rf"\b(?P<label>số(?: nhà)?|ngõ|ngách|hẻm|cổng) +(?P<n>{HOUSE_WORD})\b"
    rf"(?: (?:gạch chéo|trên) (?P<sub>{HOUSE_WORD})\b)?(?: (?P<letter>[a-z])\b)?", re.I)


def normalize_numbers(text):
    def value(word):
        first,sep,remaining = word.lower().partition(" trăm")
        if not sep:
            return str(number(first))
        rest = re.sub(r"^(linh|lẻ) ", "", remaining.strip())
        return str(number(first)*100 + (number(rest) if rest else 0))
    def convert(m):
        if re.match(r" (?:một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mươi|trăm|nghìn)\b",text[m.end():],re.I):
            return m[0]
        suffix = "/"+value(m["sub"]) if m["sub"] else ""
        return m["label"]+" "+value(m["n"])+suffix+(m["letter"] or "").upper()
    return SPOKEN_NO.sub(convert,unicodedata.normalize("NFC",text))
