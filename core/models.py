"""Kiểu dữ liệu đặt xe, kiểm tra tính hợp lệ và lưu trữ SQLite."""

import hashlib
import json
import sqlite3
from .telemetry import TracedConnection, timed
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter, model_validator


Role = Literal["pickup", "dropoff"]
ROLES = ("pickup", "dropoff")
Focus = Literal["pickup", "dropoff", "vehicle"]
KeepField = Literal["pickup", "dropoff", "vehicle", "pickup_time"]
Seats = Literal[4, 7]
LocationQuality = Literal["verified", "approximate", "text_only"]
Coordinate = Annotated[float, Field(ge=-90, le=90)]
Longitude = Annotated[float, Field(ge=-180, le=180)]
Revision = Annotated[int, Field(ge=0)]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=350)]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Point(Model):
    lat: Coordinate
    lng: Longitude


class PlaceCandidate(Model):
    approximate: bool = False
    candidate_id: str
    provider_ref: str
    display_label: str
    spoken_label: str
    kind: Literal["area", "address", "poi", "entrance"]


class ResolvedPlace(Point):
    provider_ref: str
    full_label: str
    spoken_label: str


class LandmarkMention(Model):
    relation: Literal["near", "opposite", "behind", "in_front", "beside", "distance"]
    text: Text | None = None


class AddressParts(Model):
    name: Text | None = None
    house_number: Text | None = None
    alley: Text | None = None
    street: Text | None = None
    ward: Text | None = None
    district: Text | None = None
    province: Text | None = None
    entrance: Text | None = None
    description: Text | None = None


class PendingQuestion(Model):
    question_id: str = Field(default_factory=lambda: uuid4().hex)
    kind: Literal["location", "retain", "cancel", "restart", "clarify", "pickup_time"]
    role: Role | None = None
    generation: Revision | None = None
    candidate_id: str | None = None
    revision: Revision = 0
    heard_text: str = ""


class Lookup(Model):
    kind: Literal["search", "place", "area"]
    generation: Revision
    candidate: PlaceCandidate | None = None
    area_requested: bool = False
    refreshed: bool = False
    purpose: Literal["location", "landmark"] = "location"
    query: str | None = None
    action_id: str | None = None

    @model_validator(mode="after")
    def check_candidate(self):
        if (self.kind == "search") != (self.candidate is None):
            raise ValueError("Tra cứu địa điểm cần đúng ứng viên.")
        return self


class LocationSlot(Model):
    raw_text: str = ""
    status: Literal["empty", "searching", "area_only", "choosing", "resolving", "resolved", "lookup_error"] = "empty"
    generation: Revision = 0
    area_hint: ResolvedPlace | None = None
    candidates: list[PlaceCandidate] = Field(default_factory=list, max_length=3)
    resolved: ResolvedPlace | None = None
    proposal: ResolvedPlace | None = None
    parts: AddressParts = Field(default_factory=AddressParts)
    pending_lookup: Lookup | None = None
    clarification_count: Revision = 0
    quality: LocationQuality | None = None
    landmark: LandmarkMention | None = None
    reference: ResolvedPlace | None = None
    choice_purpose: Literal["location", "landmark"] = "location"

    @property
    def ready(self):
        return self.status == "resolved"

    @property
    def location_quality(self) -> LocationQuality | None:
        return (self.quality or "verified") if self.ready else None

    @property
    def location_label(self):
        return self.label(spoken=False)

    def label(self, *, spoken):
        if self.location_quality == "approximate":
            if spoken:
                return self.raw_text
            reference = self.resolved.full_label
            return f"{self.raw_text} (vị trí ước lượng theo mốc {reference})"
        if self.location_quality == "text_only":
            return f"{self.raw_text} (chưa có tọa độ)"
        if self.resolved:
            return self.resolved.spoken_label if spoken else self.resolved.full_label
        return self.raw_text

    @model_validator(mode="after")
    def check_lookup(self):
        if self.quality == "text_only":
            if not self.ready or self.resolved is not None or not self.raw_text.strip():
                raise ValueError("Điểm chỉ có mô tả cần giữ nguyên lời khách, không có tọa độ.")
        elif self.ready != (self.resolved is not None) or (self.quality is not None and not self.ready):
            raise ValueError("Trạng thái điểm và dữ liệu tọa độ không khớp.")
        if self.pending_lookup and self.pending_lookup.generation != self.generation:
            raise ValueError("Phiên bản tra cứu không khớp.")
        if self.status in {"searching", "resolving", "lookup_error"} and not self.pending_lookup:
            raise ValueError("Thiếu dữ liệu tra cứu.")
        if self.status == "choosing" and not self.candidates:
            raise ValueError("Danh sách chọn địa điểm đang trống.")
        return self


class PickupTime(Model):
    pickup_time_mode: Literal["now", "scheduled"] = "now"
    scheduled_pickup_at_utc: str | None = None

    @model_validator(mode="after")
    def check_pickup_time(self):
        if (self.pickup_time_mode == "scheduled") != bool(self.scheduled_pickup_at_utc):
            raise ValueError("Giờ đón không khớp với chế độ hẹn.")
        if self.scheduled_pickup_at_utc and datetime.fromisoformat(self.scheduled_pickup_at_utc).utcoffset() != timedelta(0):
            raise ValueError("Giờ hẹn phải lưu theo UTC.")
        return self


class TimeClarification(Model):
    day: str | None = None
    period: str = ""
    prompt: str


class DraftState(PickupTime):
    pending_time_hint: TimeClarification | None = None
    pickup: LocationSlot = Field(default_factory=LocationSlot)
    dropoff: LocationSlot = Field(default_factory=LocationSlot)
    vehicle_seats: Seats | None = None
    focus: Focus = "pickup"
    map_focus: Role = "pickup"
    summary_revision: Revision | None = None
    vehicle_clarifications: Revision = 0
    pending_question: PendingQuestion | None = None
    suspended_question: PendingQuestion | None = None
    failure_count: Revision = 0
    last_understood: str = ""
    restart_text: str = ""


class BookingDraft(DraftState):
    draft_id: str
    revision: Revision = 0
    status: Literal["collecting", "awaiting_confirmation", "booked", "cancelled"] = "collecting"

    @model_validator(mode="after")
    def check_summary(self):
        if self.status in {"awaiting_confirmation", "booked"} and (
            not self.pickup.ready or not self.dropoff.ready or not self.vehicle_seats
            or self.summary_revision != self.revision or self.revision < 1
        ):
            raise ValueError("Bản tóm tắt không khớp với bản nháp.")
        if self.status in {"collecting", "cancelled"} and self.summary_revision is not None:
            raise ValueError("Bản nháp chưa có tóm tắt để xác nhận.")
        return self


class BookingReceipt(PickupTime):
    booking_code: str
    draft_id: str
    confirmed_revision: Annotated[int, Field(ge=1)]
    created_at_utc: str
    pickup_label: str
    pickup_lat: Coordinate | None
    pickup_lng: Longitude | None
    dropoff_label: str
    dropoff_lat: Coordinate | None
    dropoff_lng: Longitude | None
    vehicle_seats: Seats
    pickup_quality: LocationQuality = "verified"
    dropoff_quality: LocationQuality = "verified"
    status: Literal["booked", "cancelled"] = "booked"
    cancelled_at_utc: str | None = None

    @model_validator(mode="after")
    def check_coordinates(self):
        for role in ROLES:
            lat, lng = getattr(self, f"{role}_lat"), getattr(self, f"{role}_lng")
            required = getattr(self, f"{role}_quality") != "text_only"
            if required != (lat is not None) or required != (lng is not None):
                raise ValueError("Chất lượng địa điểm không khớp với tọa độ biên nhận.")
        return self


class Action(Model):
    action_id: UUID


class SubmitText(Action):
    type: Literal["submit_text"]
    text: Text
    summary_revision: Revision | None = None
    question_id: str | None = None


class SelectCandidate(Action):
    type: Literal["select_candidate"]
    role: Role
    generation: Revision
    candidate_id: UUID


class SelectVehicle(Action):
    type: Literal["select_vehicle"]
    vehicle_seats: Seats


class Confirm(Action):
    type: Literal["confirm"]
    summary_revision: Revision


class Cancel(Action):
    type: Literal["cancel"]


class RetryLookup(Action):
    type: Literal["retry_lookup"]
    role: Role
    generation: Revision


class AnswerQuestion(Action):
    type: Literal["answer_question"]
    question_id: str
    accept: bool


class RestartDraft(Action):
    type: Literal["restart_draft"]
    keep: list[KeepField] = Field(default_factory=list, max_length=4)


BookingAction = SubmitText | SelectCandidate | SelectVehicle | Confirm | Cancel | RetryLookup | AnswerQuestion | RestartDraft
ACTION = TypeAdapter(Annotated[BookingAction, Field(discriminator="type")])


class LocationChange(Model):
    field: Role
    operation: Literal["replace", "refine", "patch"]
    text: Text
    area: bool = False
    landmark: LandmarkMention | None = None
    parts: AddressParts = Field(default_factory=AddressParts)
    clear: list[Literal["name", "house_number", "alley", "street", "ward", "district", "province", "entrance", "description"]] = Field(default_factory=list)


class VehicleChange(Model):
    field: Literal["vehicle"]
    operation: Literal["replace"]
    seats: Seats


class TimeChange(PickupTime):
    field: Literal["pickup_time"] = "pickup_time"
    clarification: TimeClarification | None = None


Change = Annotated[LocationChange | VehicleChange | TimeChange, Field(discriminator="field")]
CHANGE = TypeAdapter(Change)


class Interpretation(Model):
    intent: Literal["update", "confirm", "cancel", "choose", "vehicles", "more", "address", "retry",
                    "suggest_landmarks", "location_unknown", "retain", "reject", "next", "restart", "unclear",
                    "fare", "capacity", "distance", "duration", "recap", "code"]
    changes: list[Change] = Field(default_factory=list, max_length=4)
    choice: Annotated[int, Field(ge=1, le=3)] | None = None
    role: Role | None = None
    keep: list[KeepField] = Field(default_factory=list, max_length=4)

    @model_validator(mode="after")
    def check_changes(self):
        if len({change.field for change in self.changes}) != len(self.changes):
            raise ValueError("Mỗi mục chỉ có thể thay đổi một lần trong một lượt.")
        return self


# Lưu bản nháp, thao tác đã xử lý và biên nhận.
class BookingError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


BASE_SCHEMA = """
CREATE TABLE IF NOT EXISTS drafts (
    draft_id TEXT PRIMARY KEY NOT NULL,
    revision INTEGER NOT NULL CHECK (revision >= 0),
    status TEXT NOT NULL CHECK (status IN ('collecting', 'awaiting_confirmation', 'booked', 'cancelled')),
    state_json TEXT NOT NULL CHECK (json_valid(state_json)),
    updated_at_utc TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS processed_actions (
    draft_id TEXT NOT NULL REFERENCES drafts(draft_id),
    action_id TEXT NOT NULL,
    payload_hash TEXT NOT NULL,
    PRIMARY KEY (draft_id, action_id)
);
"""

BOOKINGS_SCHEMA = """
CREATE TABLE bookings (
    draft_id TEXT PRIMARY KEY NOT NULL REFERENCES drafts(draft_id),
    booking_code TEXT NOT NULL UNIQUE,
    confirmed_revision INTEGER NOT NULL CHECK (confirmed_revision >= 1),
    created_at_utc TEXT NOT NULL,
    pickup_label TEXT NOT NULL,
    pickup_lat REAL CHECK (pickup_lat BETWEEN -90 AND 90),
    pickup_lng REAL CHECK (pickup_lng BETWEEN -180 AND 180),
    dropoff_label TEXT NOT NULL,
    dropoff_lat REAL CHECK (dropoff_lat BETWEEN -90 AND 90),
    dropoff_lng REAL CHECK (dropoff_lng BETWEEN -180 AND 180),
    vehicle_seats INTEGER NOT NULL CHECK (vehicle_seats IN (4, 7)),
    pickup_quality TEXT NOT NULL DEFAULT 'verified' CHECK (pickup_quality IN ('verified', 'approximate', 'text_only')),
    dropoff_quality TEXT NOT NULL DEFAULT 'verified' CHECK (dropoff_quality IN ('verified', 'approximate', 'text_only')),
    CHECK ((pickup_quality = 'text_only') = (pickup_lat IS NULL) AND
           (pickup_quality = 'text_only') = (pickup_lng IS NULL)),
    CHECK ((dropoff_quality = 'text_only') = (dropoff_lat IS NULL) AND
           (dropoff_quality = 'text_only') = (dropoff_lng IS NULL))
)
"""


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class BookingStore:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version in {1, 2, 3}:
                backups = path.parent / "backups"
                backups.mkdir(exist_ok=True)
                destination = backups / f"{path.stem}-v{version}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}.sqlite3"
                with closing(sqlite3.connect(destination)) as backup:
                    db.backup(backup)
            if db.execute("PRAGMA user_version").fetchone()[0] == 0:
                db.execute("PRAGMA journal_mode = WAL")
            db.execute("BEGIN IMMEDIATE")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                for statement in BASE_SCHEMA.strip().rstrip(";").split(";"):
                    db.execute(statement)
                db.execute(BOOKINGS_SCHEMA)
            elif version == 1:
                db.execute("ALTER TABLE bookings RENAME TO bookings_v1")
                db.execute(BOOKINGS_SCHEMA)
                db.execute("""
                    INSERT INTO bookings (
                        draft_id, booking_code, confirmed_revision, created_at_utc,
                        pickup_label, pickup_lat, pickup_lng, dropoff_label, dropoff_lat, dropoff_lng, vehicle_seats
                    )
                    SELECT draft_id, booking_code, confirmed_revision, created_at_utc,
                           pickup_label, pickup_lat, pickup_lng, dropoff_label, dropoff_lat, dropoff_lng, vehicle_seats
                      FROM bookings_v1
                """)
                db.execute("DROP TABLE bookings_v1")
            elif version not in {2, 3, 4}:
                raise RuntimeError("Phiên bản SQLite đặt xe chưa được hỗ trợ.")
            if version < 3:
                db.execute("ALTER TABLE bookings ADD COLUMN status TEXT NOT NULL DEFAULT 'booked' CHECK (status IN ('booked', 'cancelled'))")
                db.execute("ALTER TABLE bookings ADD COLUMN cancelled_at_utc TEXT")
                db.execute("ALTER TABLE processed_actions ADD COLUMN result_json TEXT")
                # Old resolved drafts have never passed the new per-point confirmation.
                for row in db.execute("SELECT draft_id, state_json FROM drafts WHERE status IN ('collecting', 'awaiting_confirmation')").fetchall():
                    state = json.loads(row["state_json"])
                    for role in ("pickup", "dropoff"):
                        slot = state.get(role, {})
                        if slot.get("status") == "resolved":
                            point = slot.get("resolved")
                            old_quality = slot.get("quality")
                            slot.update(status="choosing" if point else "area_only", resolved=None, quality=None)
                            if old_quality in {"approximate", "text_only"}:
                                slot.update(status="area_only", candidates=[], proposal=None)
                                if point:
                                    slot["reference"] = point
                            elif point:
                                slot["raw_text"] = slot.get("raw_text") or point["full_label"]
                                slot["proposal"] = point
                                slot["candidates"] = [PlaceCandidate(candidate_id=uuid4().hex,
                                    provider_ref=point["provider_ref"], display_label=point["full_label"],
                                    spoken_label=point["spoken_label"], kind="poi").model_dump()]
                        state[role] = slot
                    state["summary_revision"] = None
                    db.execute("UPDATE drafts SET status='collecting', state_json=? WHERE draft_id=?",
                               (json.dumps(state, ensure_ascii=False), row["draft_id"]))
                db.execute("PRAGMA user_version = 3")
            if version < 4:
                db.execute("ALTER TABLE bookings ADD COLUMN pickup_time_mode TEXT NOT NULL DEFAULT 'now' CHECK (pickup_time_mode IN ('now','scheduled'))")
                db.execute("ALTER TABLE bookings ADD COLUMN scheduled_pickup_at_utc TEXT")
                db.execute("PRAGMA user_version = 4")

    def connect(self):
        db = sqlite3.connect(self.path, timeout=0.5, factory=TracedConnection)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        return db

    @staticmethod
    def read_draft(db, draft_id):
        row = db.execute("SELECT * FROM drafts WHERE draft_id = ?", (draft_id,)).fetchone()
        if row is None:
            raise BookingError("draft_not_found", "Không tìm thấy bản nháp.")
        state = DraftState.model_validate_json(row["state_json"])
        return BookingDraft(**state.model_dump(), draft_id=draft_id,
                            status=row["status"], revision=row["revision"])

    @staticmethod
    def read_receipt(db, draft_id):
        row = db.execute("SELECT * FROM bookings WHERE draft_id = ?", (draft_id,)).fetchone()
        return BookingReceipt.model_validate(dict(row)) if row else None

    @timed("sqlite", "read_state")
    def get(self, draft_id, *, create=False):
        with closing(self.connect()) as db, db:
            if create:
                db.execute(
                    "INSERT OR IGNORE INTO drafts VALUES (?, 0, 'collecting', ?, ?)",
                    (draft_id, DraftState().model_dump_json(), utc_now()),
                )
            else:
                db.execute("BEGIN")
            return self.read_draft(db, draft_id), self.read_receipt(db, draft_id)

    @staticmethod
    def payload_hash(action: BookingAction):
        return hashlib.sha256(action.model_dump_json(exclude={"action_id"}).encode()).hexdigest()

    def is_duplicate(self, db, draft_id, action):
        row = db.execute(
            "SELECT payload_hash FROM processed_actions WHERE draft_id = ? AND action_id = ?",
            (draft_id, str(action.action_id)),
        ).fetchone()
        if row and row["payload_hash"] != self.payload_hash(action):
            raise BookingError("action_conflict", "Mã thao tác đã được dùng cho nội dung khác.")
        return row is not None

    def was_processed(self, draft_id, action):
        with closing(self.connect()) as db:
            return self.is_duplicate(db, draft_id, action)

    def action_result(self, draft_id, action):
        with closing(self.connect()) as db:
            row = db.execute("SELECT result_json FROM processed_actions WHERE draft_id=? AND action_id=?",
                             (draft_id, str(action.action_id))).fetchone()
            return json.loads(row[0]) if row and row[0] else {}

    @timed("sqlite", "transaction")
    def apply(self, draft_id, mutate, *, action=None):
        """Mutate synchronously against the latest row and publish only after commit."""
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            draft = self.read_draft(db, draft_id)
            receipt = self.read_receipt(db, draft_id)
            if action and self.is_duplicate(db, draft_id, action):
                return draft, receipt, None
            original = draft.model_dump_json()
            effect = mutate(draft)
            if draft.status == "booked" and receipt is None:
                receipt = self.insert_receipt(db, draft)
            if draft.status == "cancelled" and receipt and receipt.status != "cancelled":
                db.execute("UPDATE bookings SET status='cancelled', cancelled_at_utc=? WHERE draft_id=?",
                           (utc_now(), draft_id))
                receipt = self.read_receipt(db, draft_id)
            if effect and effect.restart_keep is not None:
                new_id = str(uuid4())
                new = DraftState()
                new.restart_text = draft.restart_text
                for field in set(effect.restart_keep):
                    if field == "vehicle":
                        new.vehicle_seats = draft.vehicle_seats
                    elif field == "pickup_time":
                        scheduled = draft.scheduled_pickup_at_utc
                        if scheduled and datetime.fromisoformat(scheduled) > datetime.now(timezone.utc):
                            new.pickup_time_mode = "scheduled"
                            new.scheduled_pickup_at_utc = scheduled
                    else:
                        slot = getattr(draft, field).model_copy(deep=True)
                        if not slot.ready:
                            slot.pending_lookup = None
                            slot.candidates = []
                            slot.proposal = None
                            slot.status = "area_only" if slot.raw_text else "empty"
                        setattr(new, field, slot)
                db.execute("INSERT INTO drafts VALUES (?, 1, 'collecting', ?, ?)",
                           (new_id, new.model_dump_json(), utc_now()))
                effect.new_draft_id = new_id
            if original != draft.model_dump_json():
                draft = BookingDraft.model_validate(draft.model_dump())
                state_json = DraftState.model_validate(
                    draft.model_dump(exclude={"draft_id", "revision", "status"}),
                ).model_dump_json()
                db.execute(
                    "UPDATE drafts SET revision = ?, status = ?, state_json = ?, updated_at_utc = ? WHERE draft_id = ?",
                    (draft.revision, draft.status, state_json, utc_now(), draft_id),
                )
            if action:
                db.execute("INSERT INTO processed_actions(draft_id,action_id,payload_hash,result_json) VALUES (?, ?, ?, ?)", (
                    draft_id, str(action.action_id), self.payload_hash(action),
                    json.dumps({"new_draft_id": effect.new_draft_id}) if effect and effect.new_draft_id else None,
                ))
            return draft, receipt, effect

    @staticmethod
    def insert_receipt(db, draft):
        pickup, dropoff = draft.pickup, draft.dropoff
        assert pickup.ready and dropoff.ready and draft.vehicle_seats
        receipt = BookingReceipt(
            draft_id=draft.draft_id, booking_code=f"HX-{uuid4().hex[:10].upper()}",
            confirmed_revision=draft.revision, created_at_utc=utc_now(),
            pickup_label=pickup.location_label,
            pickup_lat=pickup.resolved.lat if pickup.resolved else None,
            pickup_lng=pickup.resolved.lng if pickup.resolved else None,
            pickup_quality=pickup.location_quality,
            dropoff_label=dropoff.location_label,
            dropoff_lat=dropoff.resolved.lat if dropoff.resolved else None,
            dropoff_lng=dropoff.resolved.lng if dropoff.resolved else None,
            dropoff_quality=dropoff.location_quality,
            vehicle_seats=draft.vehicle_seats,
            pickup_time_mode=draft.pickup_time_mode, scheduled_pickup_at_utc=draft.scheduled_pickup_at_utc,
        )
        db.execute(
            """INSERT INTO bookings (
                draft_id, booking_code, confirmed_revision, created_at_utc,
                pickup_label, pickup_lat, pickup_lng, dropoff_label, dropoff_lat, dropoff_lng,
                vehicle_seats, pickup_quality, dropoff_quality, pickup_time_mode, scheduled_pickup_at_utc
            ) VALUES (:draft_id, :booking_code, :confirmed_revision,
            :created_at_utc, :pickup_label, :pickup_lat, :pickup_lng, :dropoff_label,
            :dropoff_lat, :dropoff_lng, :vehicle_seats, :pickup_quality, :dropoff_quality, :pickup_time_mode, :scheduled_pickup_at_utc)""", receipt.model_dump(),
        )
        return receipt
