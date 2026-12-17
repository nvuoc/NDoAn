"""Trích xuất ý định đặt xe bằng Qwen qua API streaming cục bộ."""

import asyncio
from contextvars import ContextVar
import json
import logging
import re
import unicodedata
from dataclasses import dataclass, replace
from time import perf_counter
from uuid import uuid4
from .telemetry import timed, ms, measure, failure

import httpx
from pydantic import ValidationError

from .dialogue import topics
from .fields import WHEN, clean, contains, extract_time, folded_text, unsafe_query
from .models import CHANGE, Focus, Interpretation, LandmarkMention, LocationChange, ROLES, VehicleChange
from .vietmap import HOUSE


LOG = logging.getLogger(__name__)
AFFIRM = re.compile(
    r"(?:(?:da|vang|uh|u|ok|okay) )?(?:dong y|xac nhan|dong y tao cuoc|xac nhan tao cuoc|"
    r"dung|dung roi|dung the|chinh xac|tao cuoc|dat xe di|tao cuoc di|"
    r"co|da|vang|uh|u|ok|okay|duoc|duoc roi)(?: (?:nhe|nha|a|nhe ban|giup minh|di))?"
)
NUMBERS = {"1": 1, "mot": 1, "nhat": 1, "dau tien": 1, "2": 2, "hai": 2, "nhi": 2, "3": 3, "ba": 3}
CHOICE_NUMBER = re.compile(
    r"(?:(?:chon|di|cai|muc|so|thu|phuong an|lua chon|goi y) )*"
    r"([123]|mot|nhat|dau tien|hai|nhi|ba)(?: (?:di|thoi))?(?: (?:nhe|nha|a))?"
)
INVALID_CHOICE_NUMBER = re.compile(r"(?:(?:chon|cai|muc|so|thu|phuong an|lua chon|goi y) )+"
                                   r"(?:\d+|khong|bon|tu|nam|sau|bay|tam|chin|muoi)(?: (?:di|thoi))?")
CHOICE_INTRO = re.compile(r"^(?:vay )?(?:(?:toi|minh|em) )?(?:muon )?(?:chon |lay |cho (?:minh|toi) )")
CHOICE_COURTESY = re.compile(r" (?:nhe|nha|a)$")
CHOICE_ROLE_PREFIX = re.compile(r"diem (don|den)(?: la)? (.+)")
CHOICE_ROLE_SUFFIX = re.compile(r"(.+) (?:cho|lam|o|cua) diem (don|den)(?: (?:nhe|nha|a))?")
CHOICE_ROLES = {"don": "pickup", "den": "dropoff"}
RELATIVE_DESCRIPTION = re.compile(r"^(?:o )?(?:gan|doi dien|phia sau|phia truoc|ben canh|cach)\b")
RELATION = re.compile(r"\b(?:(?P<opposite>doi dien|phia ben kia)|"
                      r"(?P<behind>phia sau|sau lung|o sau|^sau(?=\s+(?!\d|khi\b)))|"
                      r"(?P<in_front>phia truoc|truoc mat|o truoc|^truoc(?=\s+(?!\d|khi\b)))|"
                      r"(?P<beside>ben canh|sat ben|ke ben|canh(?!\s+sat\b))|"
                      r"(?P<near>gan)|(?P<distance>cach)(?!\s+(?:mang|ly)\b))\b")
BOOKING_CLAUSE_PATTERN = (
    r"[,;.!?]+\s*(?=(?:den |toi |lay xe|xe |chon xe|di |don |diem ))|[;.!?]+|"
    r"\b(?:(?:va|roi)\s+)?(?:(?P<pickup>diem don|don (?:toi |minh |em |khach )?(?:o|tai)|"
    r"don(?: (?:toi|minh|em|khach))?(?=\s+(?:gan|doi dien|phia sau|phia truoc|ben canh|canh|cach|sau|truoc)\b))|"
    r"(?P<dropoff>diem den|di (?:den|toi)|dua (?:toi |minh |em )?(?:den|toi)%s))"
    r"(?:\s+(?:la|o|tai))?\s+|\b(?:(?:va|roi)\s+)?(?:lay|chon|muon) xe\b"
)
BOOKING_CLAUSE = re.compile(BOOKING_CLAUSE_PATTERN % "")
COMPOUND_BOOKING_CLAUSE = re.compile(BOOKING_CLAUSE_PATTERN % "|den")
DISTANCE_HEAD = re.compile(r"^(?:khoang |tam )?\d+\s*(?:km|kilomet|ki lo met|m|met)\b\s*")
DISTANCE_TAIL = re.compile(r"\s+(?:khoang |tam )?\d+\s*(?:km|kilomet|ki lo met|m|met)\b.*$")
LOCATION_UNKNOWN = {
    "khong biet", "toi khong biet", "minh khong biet", "khong ro", "chua ro", "khong nho",
    "toi khong nho", "minh khong nho", "chi biet vay", "chi nho vay", "khong biet so nha",
    "khong ro so nha", "khong nho so nha", "khong biet cong nao", "khong ro cong nao",
    "chi biet den do", "cu giu mo ta", "giu mo ta", "luu mo ta", "khong co dia chi cu the",
}
SUGGEST_LANDMARK = re.compile(r"(?:goi y|tim)(?: giup minh)? (?:mot )?(?:(?:dia )?diem neo|moc|dia danh)"
                              r"(?: (?:gan|quanh) (?:(?:diem (don|den))|(?:day|do)|(?:khu vuc nay)))?")
CHANGE_FIELDS = (*ROLES, "vehicle")
PROMPT = """Bạn hiểu lời nói tiếng Việt cho tổng đài đặt xe. Trả duy nhất JSON. Không trả lời khách.
intent thuộc allowed_intents. Khi khách cung cấp dữ liệu, intent update, changes gồm TẤT CẢ trường được nói, mỗi trường một lần.
- pickup là nơi khách đang đứng hoặc nơi đón, sau 'từ'. dropoff là nơi muốn đến, sau 'đi/đến/tới'. Không đảo vai dù nói đích trước. Nếu chỉ đọc địa chỉ, dùng focus.
- Bỏ lời lịch sự, từ đệm, phần lặp hoặc nói dở. Khi tự sửa chỉ lấy ý cuối rõ ràng. Không lấy phần phủ định. Nếu phân vân giữa hai nơi, chỉ phủ định hoặc không rõ, dùng unclear hoặc reject, không changes.
- text phải trích đúng cụm địa chỉ gốc, giữ số nhà viết bằng chữ, ngõ, cổng, quan hệ vị trí và tên riêng. Không thêm địa bàn. Tách xe khỏi địa chỉ. Không dùng số nhà làm choice.
- Địa điểm mới dùng replace. Bổ sung mốc dùng refine. Sửa thành phần dùng patch, kèm parts chỉ chứa trường khách sửa (name,house_number,alley,street,ward,district,province,entrance,description), clear chỉ cho mục yêu cầu xóa.
- Chỉ choose khi chọn đề xuất hiện có (choice=1,role). Chỉ confirm khi đồng ý rõ ràng, nếu vừa đồng ý vừa sửa thì update. Không tự xác nhận, hủy hoặc giữ vị trí. Giữ mô tả là retain, không biết địa chỉ location_unknown, kết quả khác next. Đặt lại dùng restart, keep chỉ gồm trường muốn giữ.
Ví dụ: 'ờ đón tôi ở ga Huế đi chợ Đông Ba xe bốn chỗ nhé'
{"intent":"update","changes":[{"field":"pickup","operation":"replace","text":"ga Huế"},{"field":"dropoff","operation":"replace","text":"chợ Đông Ba"},{"field":"vehicle","operation":"replace","seats":4}]}
'cho tôi đi à cho tôi đến sân bay Nội Bài ạ'
{"intent":"update","changes":[{"field":"dropoff","operation":"replace","text":"sân bay Nội Bài"}]}
"""

TIME_PROMPT = """
Khách nói cả thời gian. Ngoài changes, thêm khóa pickup_time ở cấp ngoài cùng, giá trị là cụm chỉ giờ đón chép nguyên văn theo đúng thứ tự gồm cả ngày, buổi. Không tính ngày. Nếu sửa giờ thì chỉ lấy cụm giờ sau cùng được chọn. Bỏ qua giờ bị phủ định. Không đưa giờ vào text địa điểm.
Ví dụ 'mai 8 giờ đón ở ga Huế' → {"intent":"update","pickup_time":"mai 8 giờ","changes":[{"field":"pickup","operation":"replace","text":"ga Huế"}]}
"""
REVIEW_PROMPT = """Bạn phân tích lời khách đặt xe tiếng Việt. Trả một đối tượng JSON. Không trả lời khách, không thực hiện giao dịch.
Chỉ xét nội dung được nói trong utterance, dùng context để hiểu vai trò. Bỏ từ đệm, lặp và ý bỏ dở. Đọc HẾT câu, lấy ý đã tự sửa cuối cùng. Nếu nêu yêu cầu sau lời phủ định, ưu tiên yêu cầu đó.
intent update khi có dữ liệu. changes gồm mọi trường mới, mỗi trường một lần. Mỗi địa điểm trích text nguyên văn gồm số nhà viết bằng chữ, tên riêng, cổng và quan hệ vị trí. Không thêm địa bàn, không sửa chính tả. pickup là chỗ đang đứng, đón hoặc đi từ. dropoff là đích muốn đi đến. Khi chỉ đọc địa chỉ và lời lịch sự, bắt buộc dùng context.focus.
operation replace nếu nêu nơi mới hoặc trường còn trống. Chỉ refine khi bổ sung mốc vào nơi đã biết. patch khi sửa thành phần, kèm parts chỉ chứa trường cần sửa (name,house_number,alley,street,ward,district,province,entrance,description), clear cho trường cần xóa.
Nếu chỉ phủ nhận một nơi thì reject. Khi phân vân giữa hai nơi, thiếu thông tin hoặc nói vô nghĩa thì unclear. cancel chỉ khi đích danh yêu cầu hủy cuốc. confirm chỉ khi đồng ý rõ ràng, không kèm sửa. choose chỉ khi chọn đề xuất hiện tại, choice=1 kèm role. Không biết địa chỉ location_unknown. Giữ mô tả retain. Kết quả khác next. Đặt lại restart kèm keep. Các intent khác theo allowed_intents.
Ví dụ:
'đón mình tại ga Huế đi chợ Đông Ba xe bốn chỗ' → {"intent":"update","changes":[{"field":"pickup","operation":"replace","text":"ga Huế"},{"field":"dropoff","operation":"replace","text":"chợ Đông Ba"},{"field":"vehicle","operation":"replace","seats":4}]}
'cho em tới chợ Hôm à không nhầm đi Lăng Bác' → {"intent":"update","changes":[{"field":"dropoff","operation":"replace","text":"Lăng Bác"}]}
'không phải đón em ở phố Huế nhé' → {"intent":"update","changes":[{"field":"pickup","operation":"replace","text":"phố Huế"}]}
focus pickup, 'Nhà hát Lớn bạn ơi' → {"intent":"update","changes":[{"field":"pickup","operation":"replace","text":"Nhà hát Lớn"}]}"""


@dataclass(frozen=True)
class LanguageResult:
    interpretation: Interpretation
    rejected_fields: tuple[Focus, ...] = ()
    issue: str | None = None
    raw_response: str | None = None


def explicit_confirmation(text):
    return bool(AFFIRM.fullmatch(clean(text)))


def voice_control(text):
    plain = CHOICE_COURTESY.sub("", clean(text))
    if plain in {"dat cuoc moi", "tao cuoc moi", "bat dau cuoc moi", "dat xe moi", "cuoc moi"}:
        return "new_draft"
    if plain in {"tat mic", "tat micro", "dung nghe", "dung tro chuyen"}:
        return "mic_off"
    # Zipformer can hear “phóng to bản đồ” as “phóng tàu bản đồ”.
    if plain in {"phong to", "phong to ban do", "phong lon ban do", "phong tau ban do",
                 "zoom in", "zoom vao", "zoom vao ban do"}:
        return "zoom_in"
    if plain in {"thu nho", "thu nho ban do", "thu be ban do", "zoom out", "zoom ra", "zoom ra ban do"}:
        return "zoom_out"
    if plain in {"doc tuyen duong", "doc tuyen", "doc lo trinh"}:
        return "route_read"
    if plain in {"thu lai tuyen", "tra lai tuyen duong", "thu lai tuyen duong", "tra lai tuyen"}:
        return "route_retry"
    return None


def choice_request(plain):
    role = None
    if suffix := CHOICE_ROLE_SUFFIX.fullmatch(plain):
        plain, role_word = suffix.groups()
        role = CHOICE_ROLES[role_word]
    elif prefix := CHOICE_ROLE_PREFIX.fullmatch(plain):
        role_word, plain = prefix.groups()
        role = CHOICE_ROLES[role_word]
    brief = CHOICE_INTRO.sub("", plain, count=1)
    ordinal = CHOICE_NUMBER.fullmatch(brief)
    names = {plain, brief, CHOICE_COURTESY.sub("", plain), CHOICE_COURTESY.sub("", brief)}
    return role, NUMBERS[ordinal[1]] if ordinal else None, names


def short_command(text):
    plain = clean(text)
    brief = CHOICE_COURTESY.sub("", plain)
    if AFFIRM.fullmatch(plain) or plain in {"dong y huy", "xac nhan huy", "dung va du", "dung roi du roi", "du va dung"}:
        return Interpretation(intent="confirm")
    if plain in {"khong", "sai", "chua dung", "khong dung", "khong phai", "khong huy", "dung huy", "khong huy nua"}:
        return Interpretation(intent="reject")
    if plain in {"ket qua khac", "dia diem khac", "goi y khac", "tim ket qua khac", "cai khac"}:
        return Interpretation(intent="next")
    if brief in {"huy", "huy di", "huy cuoc", "huy cuoc xe", "huy ban nhap", "huy dat xe", "huy yeu cau", "thoi huy di", "khong dat nua"}:
        return Interpretation(intent="cancel")
    landmark_request = SUGGEST_LANDMARK.fullmatch(brief)
    if landmark_request:
        return Interpretation(intent="suggest_landmarks", role=CHOICE_ROLES.get(landmark_request[1]))
    if plain in {"dung moc gan dung", "lay moc gan dung", "dung vi tri gan dung"}:
        return Interpretation(intent="location_unknown")
    if plain in LOCATION_UNKNOWN or brief in LOCATION_UNKNOWN:
        return Interpretation(intent="retain" if "giu mo ta" in plain or "luu mo ta" in plain else "location_unknown")
    for intent, phrases in (
        ("vehicles", {"co nhung xe nao", "co xe nao", "co nhung loai xe nao"}),
        ("more", {"doc them", "nghe them", "doc them lua chon", "doc lai lua chon", "doc cac lua chon", "doc lai", "noi lai"}),
        ("address", {"doc dia chi", "doc dia chi day du", "dia chi day du"}),
        ("retry", {"thu lai", "tra lai", "tra cuu lai"}),
    ):
        if plain in phrases:
            return Interpretation(intent=intent)
    role, number, _ = choice_request(plain)
    if number is not None:
        return Interpretation(intent="choose", choice=number, role=role)
    seats = re.fullmatch(r"(?:vay )?(?:(?:cho minh|cho toi|minh chon|chon|lay|doi sang) )?(?:xe |loai )?(4|7|bon|bay) cho(?: (?:nhe|nha|a))?", plain)
    if seats or plain in {"loai rong hon", "cho minh loai rong hon", "xe rong hon"}:
        number = 4 if seats and seats[1] in {"4", "bon"} else 7
        return Interpretation(intent="update", changes=[VehicleChange(field="vehicle", operation="replace", seats=number)])
    return None


def choice_matches(request, turn):
    explicit_role, number, names = request
    if number is not None:
        role = explicit_role or turn.focus
        if explicit_role is None and not turn.choices.get(role):
            visible = [key for key, choices in turn.choices.items() if choices]
            if len(visible) == 1:
                role = visible[0]
        return [(role, number)] if number <= len(turn.choices.get(role, ())) else []

    names = {name for name in names if name and not RELATIVE_DESCRIPTION.match(name)}
    exact = []
    for role, choices in turn.choices.items():
        if explicit_role and role != explicit_role:
            continue
        for index, option in enumerate(choices, 1):
            labels = {clean(option.spoken_label), clean(option.display_label)}
            if labels & names:
                exact.append((role, index))
    return exact

def local_named_choice(text, turn):
    if not any(turn.choices.values()):
        return None
    request = choice_request(clean(text))
    matches = choice_matches(request, turn)
    if len(matches) == 1:
        role, index = matches[0]
        return LanguageResult(Interpretation(intent="choose", choice=index, role=role))
    if matches:
        return LanguageResult(Interpretation(intent="unclear"), issue="ambiguous_choice")
    if any(INVALID_CHOICE_NUMBER.fullmatch(name) for name in request[2]):
        return LanguageResult(Interpretation(intent="unclear"), issue="invalid_choice")
    return None


def checked_choice(parsed, text, turn):
    if (clean(text) in {"trong so mot", "trong so 1", "cho den so mot", "cho den so 1"}
            and parsed.choice == 1 and turn.choices.get(turn.focus)):
        return LanguageResult(Interpretation(intent="choose", choice=1, role=turn.focus))
    matches = choice_matches(choice_request(clean(text)), turn)
    if len(matches) == 1:
        role, index = matches[0]
        if parsed.choice == index and parsed.role in (None, role):
            return LanguageResult(Interpretation(intent="choose", choice=index, role=role))
    elif matches:
        return LanguageResult(Interpretation(intent="unclear"), issue="ambiguous_choice")
    return LanguageResult(Interpretation(intent="unclear"), issue="invalid_choice")


def contextual_command(text, draft, turn):
    """Deterministic, source-preserving commands; never autocorrect venue names."""
    original = unicodedata.normalize("NFC", text).strip()
    plain = clean(original)
    if draft.status in {"cancelled", "booked"}:
        if plain in {"dat cuoc moi", "tao cuoc moi", "bat dau cuoc moi", "dat xe moi", "cuoc moi",
                     "dat lai tu dau", "bat dau lai", "moi hoan toan", "khong giu gi", "tu dau"}:
            return Interpretation(intent="restart")
        if (re.match(r"^(?:chi )?giu\b", plain) or
                draft.status == "cancelled" and re.fullmatch(r"(?:diem don|diem den|loai xe)(?: va (?:diem don|diem den|loai xe))*", plain)):
            keep = [role for phrase, role in [("diem don", "pickup"), ("diem den", "dropoff"), ("loai xe", "vehicle")]
                    if phrase in plain]
            if "giu xe" in plain and "vehicle" not in keep:
                keep.append("vehicle")
            if "gio" in plain or "thoi gian" in plain:
                keep.append("pickup_time")
            if plain in {"giu tat ca", "giu nguyen", "giu het"}:
                keep = ["pickup", "dropoff", "vehicle", "pickup_time"]
            if keep:
                return Interpretation(intent="restart", keep=keep)
        if draft.status == "cancelled" and plain in {"tat ca", "het"}:
            return Interpretation(intent="restart", keep=["pickup", "dropoff", "vehicle", "pickup_time"])
    if any(turn.choices.values()) and plain in {"trong so mot", "trong so 1", "cho den so mot", "cho den so 1"}:
        return Interpretation(intent="choose", choice=1, role=turn.focus)
    return None


def relation_match(text):
    for match in RELATION.finditer(folded_text(text)):
        if match[0] != "canh" or text[match.start():match.end()].casefold() in {"cạnh", "canh"}:
            return match
    return None


def relative_location(text, change, *, compound=False):
    original = unicodedata.normalize("NFC", text)
    folded = folded_text(original)
    start, field = 0, None
    matches = []
    booking_clause = COMPOUND_BOOKING_CLAUSE if compound else BOOKING_CLAUSE
    for delimiter in (*booking_clause.finditer(folded), None):
        end = delimiter.start() if delimiter else len(original)
        clause = original[start:end].strip(" ,")
        if field in (None, change.field) and contains(clean(clause), clean(change.text)):
            description = folded_text(clause)
            relation = relation_match(clause)
            if relation:
                anchor_start, anchor_end = relation.end(), len(clause)
                suffix = description[anchor_start:]
                prefix_spaces = len(suffix) - len(suffix.lstrip())
                anchor_start += prefix_spaces
                suffix = description[anchor_start:]
                if relation.lastgroup == "distance":
                    if prefix := DISTANCE_HEAD.match(suffix):
                        anchor_start += prefix.end()
                    elif ending := DISTANCE_TAIL.search(suffix):
                        anchor_end = anchor_start + ending.start()
                if (ending := CHOICE_COURTESY.search(description)) and clause[ending.start():].strip() in {
                    "nhé", "nha", "ạ", "nhe", "a",
                }:
                    anchor_end = min(anchor_end, ending.start())
                anchor = clause[anchor_start:anchor_end].strip(" ,") or None
                matches.append((field, clause, LandmarkMention(relation=relation.lastgroup, text=anchor)))
        if delimiter:
            start, field = delimiter.end(), delimiter.lastgroup
    if not matches:
        return change.model_copy(update={"landmark": None})
    scoped = [match for match in matches if match[0] == change.field] or matches
    _, description, mention = scoped[0]
    return change.model_copy(update={"text": description, "landmark": mention})


def exact_address_before_relation(text):
    if not (relation := relation_match(text)):
        return None
    prefix = text[:relation.start()].strip(" ,")
    plain = clean(prefix)
    if (house := HOUSE.match(plain)) and len(plain[house.end():].split()) >= 2:
        return prefix
    return None


@timed("rules", "parse_result")
def parse_result(raw, text, turn, draft=None):
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise ValueError("Interpreted turn must be an object")
    time_phrase = payload.pop("pickup_time", None)
    items = payload.pop("changes", [])
    if isinstance(items,list):
        time_items=[x for x in items if isinstance(x,dict) and x.get("field")=="pickup_time"]
        if time_items:
            if len(time_items)!=1 or time_phrase or not time_items[0].get("text"):
                raise ValueError("ambiguous time")
            time_phrase=time_items[0]["text"]
            items=[x for x in items if x is not time_items[0]]
    if not isinstance(items, list) or len(items) > len(CHANGE_FIELDS):
        raise ValueError("Interpreted changes must be a list of at most three items")
    parsed = Interpretation.model_validate(payload)
    if parsed.intent in {"fare", "capacity", "distance", "duration", "recap", "code"}:
        return LanguageResult(parsed)
    if not items and not time_phrase:
        if parsed.intent == "update":
            return LanguageResult(Interpretation(intent="unclear"), issue="empty_update")
        if parsed.intent == "choose":
            return checked_choice(parsed, text, turn)
        return LanguageResult(parsed)

    # Validate each field independently so one bad change cannot discard the others.
    fields = [item.get("field") if isinstance(item, dict) else None for item in items]
    plain = clean(text)
    changes = []
    accepted = set()
    for field, item in zip(fields, items):
        if field not in CHANGE_FIELDS or fields.count(field) != 1:
            continue
        try:
            change = CHANGE.validate_python(item)
        except ValidationError:
            continue
        if isinstance(change, LocationChange):
            if not clean(change.text) or not contains(plain, clean(change.text)):
                continue
            if any(not contains(plain, clean(value)) for value in change.parts.model_dump(exclude_none=True).values()):
                continue
            if change.clear and not re.search(r"\b(?:bo|xoa|khong giu)\b", plain):
                continue
            if draft and change.operation == "refine" and not getattr(draft,field).raw_text:
                change = change.model_copy(update={"operation":"replace"})
            if change.operation != "patch":
                # Never let a later clause leak back into a model-extracted location.
                # Preserve a spatial qualifier immediately adjoining the extracted span.
                location=change.text
                position=folded_text(text).find(folded_text(location))
                if position > 0:
                    prefix=text[:position].rstrip()
                    relation=relation_match(prefix)
                    if relation and relation.end()==len(prefix):
                        location=prefix[relation.start():]+" "+location
                        change=change.model_copy(update={"text":location})
                change = relative_location(location, change)
            elif not change.clear and not change.parts.model_dump(exclude_none=True):
                continue
        elif isinstance(change, VehicleChange):
            if not re.search(r"\b(?:4|bon)\b" if change.seats==4 else r"\b(?:7|bay|rong hon)\b",plain):
                continue
        changes.append(change)
        accepted.add(change.field)

    if time_phrase and parsed.intent=="update":
        if not isinstance(time_phrase,str) or not contains(clean(text),clean(time_phrase)):
            return LanguageResult(Interpretation(intent="unclear"), issue="invalid_response")
        timing, rest = extract_time(time_phrase,turn.started_at,draft.pending_time_hint if draft else None)
        if not timing or rest:
            return LanguageResult(Interpretation(intent="unclear"), issue="invalid_response")
        changes.append(timing)
    rejected = tuple(field for field in CHANGE_FIELDS if field in fields and field not in accepted)
    interpretation = Interpretation(intent="update" if changes else "unclear", changes=changes)
    issue = "invalid_changes" if rejected else None
    return LanguageResult(interpretation, rejected_fields=rejected, issue=issue)


class BookingLanguage:
    def __init__(self, client: httpx.AsyncClient, base_url: str, model: str):
        self.client = client
        self.base_url = base_url
        self.model = model
        self.slot = asyncio.Lock()
        self.log = ContextVar("language_trace", default=None)

    async def interpret(self, text, draft, turn):
        with measure("rules", "normalize"):
            text = " ".join(unicodedata.normalize("NFC",text).split())
        information = topics(text)
        if information:
            return LanguageResult(Interpretation(intent=information[0]))
        if clean(text) in {"nhac lai", "nhac lai cau hoi"}:
            return LanguageResult(Interpretation(intent="more"))
        if draft.status in {"collecting","awaiting_confirmation"}:
            if re.match(r"^(?:(?:vay|the) )?(?:neu|gia su|lieu)\b",clean(text)):
                return LanguageResult(Interpretation(intent="unclear"),issue="hypothetical")
            with measure("rules", "extract_time"):
                timing, remainder = extract_time(text,turn.started_at,draft.pending_time_hint)
            if timing:
                if re.search(r"\b(?:duoc khong|phai khong|hay khong|la may gio)\b",clean(text)):
                    return LanguageResult(Interpretation(intent="unclear"),issue="time_inquiry")
                multiple = len(list(WHEN.finditer(text.lower()))) > 1
                if not remainder and not multiple:
                    return LanguageResult(Interpretation(intent="update",changes=[timing]))
                # Give the model the complete turn. Never remove the time before extraction.
                result = await self.interpret_fields(text,draft,turn)
                if result.interpretation.intent != "update":
                    return result
                fields = [c for c in result.interpretation.changes if c.field!="pickup_time"]
                proposed = next((c for c in result.interpretation.changes if c.field=="pickup_time"),None)
                # Only a clearly corrected clock may replace the ambiguous clock prompt.
                if multiple and proposed and not re.search(r"\b(?:nhầm|không|đổi|thôi)\b",text,re.I):
                    proposed=None
                validated = proposed if multiple and proposed else timing
                return replace(result,interpretation=Interpretation(intent="update",changes=[*fields,validated]))
        return await self.interpret_fields(text,draft,turn)

    async def interpret_fields(self, text, draft, turn):
        started = perf_counter()
        with measure("rules", "command"):
            direct = short_command(text) or contextual_command(text, draft, turn)
        if direct:
            result = checked_choice(direct, text, turn) if direct.intent == "choose" else LanguageResult(direct)
        else:
            result = local_named_choice(text, turn) or await self.interpret_model(text, draft, turn)
            if result.issue == "missing_vehicle" or (not result.interpretation.changes and result.issue in {
                    "invalid_choice", "invalid_response", "empty_update", "missed_correction", "wrong_focus",
                    "unsafe_location", "unsafe_cancel", "incomplete_trip", "unresolved_edit"}):
                # A single corrected request, never a loop. Preserve the heard text.
                retry = await self.interpret_model(text, draft, turn, repair=result.issue)
                if self.log.get():
                    self.log.get()("parser_retry", issue=result.issue, status="failed" if retry.issue else "recovered",
                                   retry_issue=retry.issue)
                if result.issue=="missing_vehicle":
                    vehicle=next((c for c in retry.interpretation.changes if isinstance(c,VehicleChange)),None)
                    if vehicle and not retry.issue:
                        result=replace(result,interpretation=Interpretation(intent="update",
                            changes=[*result.interpretation.changes,vehicle]),issue=None)
                    else:
                        result=replace(result,rejected_fields=(*result.rejected_fields,"vehicle"))
                elif not retry.issue:
                    result = retry
        valid=[]
        rejected=list(result.rejected_fields)
        for change in result.interpretation.changes:
            if isinstance(change,LocationChange) and unsafe_query(change.text):
                rejected.append(change.field)
            else:
                valid.append(change)
        if rejected:
            result=replace(result,interpretation=Interpretation(intent="update" if valid else "unclear",changes=valid),
                           rejected_fields=tuple(rejected),issue="unsafe_location")
        if self.log.get():
            self.log.get()("field_parser",source="local" if direct else "model" if result.raw_response else "context",
                           issue=result.issue,rejected_fields=result.rejected_fields)
        if result.issue:
            LOG.info("booking_language_rejected reason=%s elapsed_ms=%.0f", result.issue, (perf_counter() - started) * 1000)
        return result

    async def interpret_model(self, text, draft, turn, *, repair=None):
        context = {"focus": turn.focus, "xe": draft.vehicle_seats, "status": draft.status}
        context["question"] = draft.pending_question.model_dump(include={"kind", "role"}) if draft.pending_question else None
        context["allowed_intents"] = ["update", "confirm", "cancel", "reject", "next", "retain", "location_unknown",
                                      "vehicles", "more", "address", "retry", "suggest_landmarks", "unclear",
                                      "fare", "capacity", "distance", "duration", "recap", "code"]
        if draft.status in {"cancelled", "booked"}:
            context["allowed_intents"].append("restart")
        if any(turn.choices.values()):
            context["allowed_intents"].append("choose")
        if repair:
            context["previous_error"] = repair
            context["instruction"] = ("Kiểm tra lại ý cuối của khách. Phủ định nơi cũ không phải hủy cuốc. "
                "Nếu khách sửa hoặc nói lại thì trích địa điểm mới sau phần bỏ dở. "
                "Nếu chỉ đọc tên kèm lời lịch sự thì dùng focus. Không rõ thì unclear. Không tự điền.")
        if repair == "missing_vehicle":
            context["instruction"]="Trích cả loại xe khách đã chọn vào changes, field vehicle, operation replace, seats 4 hoặc 7."
        for role in ROLES:
            slot = getattr(draft, role)
            context[role] = {"known": slot.label(spoken=True)[:110],
                             "choices": [option.spoken_label[:100] for option in turn.choices[role]]}
        raw = ""
        try:
            payload = {"context": context, "utterance": text}
            prompt = PROMPT
            if repair in {"wrong_focus","missed_correction","unsafe_cancel"}:
                prompt = REVIEW_PROMPT
                if repair=="wrong_focus" and turn.focus in ROLES:
                    payload = {"context":context, "assistant_question":
                               "Bạn muốn đón ở đâu?" if turn.focus=="pickup" else "Bạn muốn đến đâu?",
                               "utterance":text}
            if repair in {"incomplete_trip","unresolved_edit"}:
                prompt = REVIEW_PROMPT
                context["instruction"]="Đọc hết câu. Lấy đủ điểm đón và điểm đến nếu có cả hai. Chỉ dùng địa chỉ thay thế sau khi khách nói nhầm. Câu nhờ đón lịch sự là update."
            if extract_time(text,turn.started_at,draft.pending_time_hint)[0]:
                prompt += TIME_PROMPT
                if repair:
                    prompt = """Trích đủ yêu cầu đặt xe khách nói bằng tiếng Việt. Trả JSON {"intent":"update","changes":[{"field":"pickup","operation":"replace","text":"địa chỉ đón"},{"field":"dropoff","operation":"replace","text":"địa chỉ đến"},{"field":"vehicle","operation":"replace","seats":4}],"pickup_time":"giờ đón"}. Bỏ mục không có. Chép địa chỉ và thời gian nguyên văn, không thêm dữ kiện. Khi khách nói nhầm, lấy ý cuối. Nếu không rõ trả {"intent":"unclear"}."""
                if repair and len(list(WHEN.finditer(text.lower())))>1:
                    prompt = """Bạn nghe câu tự sửa giờ đón xe. Nếu khách đổi ý rõ ràng, chỉ trích cụm giờ mới gồm cả ngày và buổi nguyên văn. Không tính giờ. Trả {"intent":"update","pickup_time":"cụm giờ mới"}. Nếu khách nói nhiều lựa chọn chưa chốt thì trả {"intent":"unclear"}. Không xóa địa chỉ đã có."""
                    payload = {"utterance": text}
            raw = await self.complete(prompt,payload,self.log.get())
            if self.log.get():
                self.log.get()("qwen_interpretation",repair=repair,raw_response=raw)
            result = parse_result(raw,text,turn,draft)
            parsed = result.interpretation
            # A refusal is not authorization to open the cancellation dialog.
            # Check the proposed edit against the original utterance before applying any change.
            denied = re.search(r"\bkhông (?:đi|đến|tới|về) (.+?) nữa[.!? ]*$",text,re.I)
            points=[c for c in parsed.changes if isinstance(c, LocationChange)]
            correction=re.search(r"\bà nhầm\b",text,re.I)
            if correction and any(not contains(clean(text[correction.end():]),clean(c.text))
                                  and clean(text[:correction.start()]).endswith(clean(c.text)) for c in points):
                result=LanguageResult(Interpretation(intent="unclear"),issue="unresolved_edit")
            elif len(points)==1 and re.search(r"\b(?:đón|từ)\b.+\bđi đến\b",text,re.I):
                result=LanguageResult(Interpretation(intent="unclear"),issue="incomplete_trip")
            elif parsed.intent=="retain" and not any(getattr(draft,k).raw_text for k in ROLES):
                result=LanguageResult(Interpretation(intent="unclear"),issue="unresolved_edit")
            elif denied and (parsed.intent in {"cancel","reject","unclear"} or any(
                    isinstance(c,LocationChange) and clean(c.text)==clean(denied[1]) for c in parsed.changes)):
                result=LanguageResult(Interpretation(intent="reject"))
            elif parsed.intent=="retain" and short_command(text) is None:
                # The model can ask about retention, but cannot grant consent itself.
                result=LanguageResult(Interpretation(intent="location_unknown"))
            elif parsed.intent=="cancel" and not re.search(r"\b(?:hủy|huỷ|huy|bỏ cuốc|bỏ chuyến)\b",text,re.I):
                result=LanguageResult(Interpretation(intent="unclear"),issue="unsafe_cancel")
            elif parsed.intent in {"reject","unclear"} and len(text.split())>=6 and not repair and not re.search(r"\b(?:hay|hoặc)\b",text,re.I):
                result=LanguageResult(Interpretation(intent="unclear"),issue="missed_correction")
            elif (not repair and parsed.intent=="update" and
                  re.search(r"\b(?:4|7|bốn|bảy) chỗ\b",text,re.I) and
                  not any(isinstance(c,VehicleChange) for c in parsed.changes)):
                result=replace(result,issue="missing_vehicle")
            elif len(parsed.changes)==1 and isinstance(parsed.changes[0],LocationChange):
                change=parsed.changes[0]
                if unsafe_query(change.text):
                    result=LanguageResult(Interpretation(intent="unclear"),issue="unsafe_location")
                elif (turn.focus in ROLES and change.field!=turn.focus and
                      (clean(text)+" ").startswith(clean(change.text)+" ")):
                    result=LanguageResult(Interpretation(intent="unclear"),issue="wrong_focus")
            if result.interpretation.intent == "confirm" and not explicit_confirmation(text) and clean(text) not in {"dong y huy", "xac nhan huy"}:
                result = LanguageResult(Interpretation(intent="unclear"), issue="unspoken_confirmation")
        except (httpx.HTTPError, TimeoutError):
            result = LanguageResult(Interpretation(intent="unclear"), issue="qwen_unavailable")
        except (ValidationError, ValueError, TypeError, AttributeError):
            result = LanguageResult(Interpretation(intent="unclear"), issue="invalid_response")
        return replace(result, raw_response=raw)

    async def complete(self, prompt, payload, log=None):
        body = {
            "model": self.model, "stream": True, "temperature": 0, "max_tokens": 330,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": prompt},
                         {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
        }
        parts = []
        start = perf_counter()
        request_id = uuid4().hex
        data = dict(component="qwen", operation="rag" if "sources" in payload else "interpret",
                    request_id=request_id, status="ok")
        if log:
            log("qwen_started", request_id=request_id, model=self.model)
        try:
            async with self.slot:
                data["queue_ms"] = ms(start)
                request = perf_counter()
                async with asyncio.timeout(24), self.client.stream(
                    "POST", f"{self.base_url}/chat/completions", json=body, timeout=12,
                ) as response:
                    data["http_status"] = response.status_code
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if line == "data: [DONE]":
                            break
                        if not line.startswith("data: "):
                            continue
                        chunk = json.loads(line[6:])
                        if not isinstance(chunk, dict) or not isinstance(chunk.get("choices", []), list):
                            raise ValueError("Invalid Qwen stream")
                        timings = chunk.get("timings") or {}
                        if not isinstance(timings, dict):
                            timings = {}
                        for key in ("prompt_n", "predicted_n", "cache_n", "prompt_ms", "predicted_ms",
                                    "prompt_per_second", "predicted_per_second"):
                            if type(timings.get(key)) in (int, float):
                                data[key] = timings[key]
                        for choice in chunk.get("choices", []):
                            if not isinstance(choice, dict) or not isinstance(choice.get("delta", {}), dict):
                                raise ValueError("Invalid Qwen delta")
                            content = choice.get("delta", {}).get("content")
                            if isinstance(content, str) and content:
                                if not parts:
                                    data["ttft_ms"] = ms(request)
                                    if log:
                                        log("qwen_first_content", request_id=request_id, ttft_ms=data["ttft_ms"])
                                parts.append(content)
            if not parts:
                data.update(status="error", error_type="EmptyResponse")
            if "prompt_ms" in data and "predicted_ms" in data:
                data["inference_ms"] = round(data["prompt_ms"] + data["predicted_ms"], 4)
            return "".join(parts)
        except BaseException as exc:
            data.update(failure(exc))
            raise
        finally:
            if log:
                if "queue_ms" in data:
                    data["request_ms"] = ms(request)
                else:
                    data["queue_ms"] = ms(start)
                log("qwen_finished", **data, elapsed_ms=ms(start))
                log("debug_qwen", request_id=request_id, body=body, raw_response="".join(parts))
