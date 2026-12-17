"""Điều phối thao tác đặt xe, gợi ý tiếp theo và các lượt tra cứu có phiên bản."""

import asyncio
import logging
import sqlite3
from .telemetry import scope, measure, ms, emit
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from time import perf_counter, time
from uuid import NAMESPACE_URL, uuid5

from . import dialogue
from .fields import (
    address_parts, clarification, clean, contains, edit_parts, normalize_numbers, pickup_label,
    query_parts, spoken_address,
)
from .language import exact_address_before_relation, explicit_confirmation, relation_match
from .models import (
    ROLES, AnswerQuestion, BookingError, Confirm, LandmarkMention, LocationChange, LocationSlot,
    Lookup, PendingQuestion, RestartDraft, RetryLookup, SelectCandidate, SelectVehicle, SubmitText,
    TimeChange, VehicleChange,
)
from .vietmap import HANOI, MapError, gate_match, spoken_route


LOG = logging.getLogger(__name__)
LABELS = {"pickup": "điểm đón", "dropoff": "điểm đến"}
VEHICLES = "Có xe 4 chỗ và xe 7 chỗ."
NEW_DRAFT_HINT = "Bạn có thể nói đặt cuốc mới."
STORING_ERROR = "Chưa đọc hoặc lưu được bản nháp. Bạn thử lại nhé."


def active_lookup(slot):
    return slot.status in {"searching", "resolving"}


def resolve_candidate(slot, candidate, action_id, *, kind="place", purpose="location", query=None, refreshed=False):
    slot.status = "resolving"
    slot.pending_lookup = Lookup(kind=kind, generation=slot.generation, candidate=candidate,
                                 purpose=purpose, query=query, refreshed=refreshed, action_id=action_id)


def waiting(draft):
    return any(active_lookup(getattr(draft, role)) for role in ROLES)


def refresh(draft):
    if draft.pending_question and draft.pending_question.kind == "cancel":
        return
    if draft.status == "cancelled":
        if not draft.pending_question or draft.pending_question.kind != "restart":
            draft.pending_question = PendingQuestion(kind="restart", revision=draft.revision)
        return
    if draft.status == "booked":
        return
    if draft.pending_time_hint:
        draft.status = "collecting"
        draft.summary_revision = None
        if not draft.pending_question or draft.pending_question.kind != "pickup_time":
            draft.pending_question = PendingQuestion(kind="pickup_time", revision=draft.revision)
        return
    if draft.pickup.ready and draft.dropoff.ready and draft.vehicle_seats:
        draft.status = "awaiting_confirmation"
        draft.summary_revision = draft.revision
        draft.pending_question = None
        return
    draft.status = "collecting"
    draft.summary_revision = None
    missing = [role for role in ROLES if not getattr(draft, role).ready]
    if not draft.vehicle_seats:
        missing.append("vehicle")
    if draft.focus not in missing:
        draft.focus = missing[0]
    role = draft.focus if draft.focus in ROLES else None
    slot = getattr(draft, role) if role else None
    kind = "location" if slot and slot.status == "choosing" else "clarify"
    previous = draft.pending_question
    if (previous and previous.kind == "retain" and role == previous.role
            and slot.generation == previous.generation):
        return
    candidate_id = slot.candidates[0].candidate_id if slot and slot.status == "choosing" else None
    if not previous or (previous.kind, previous.role, previous.generation, previous.candidate_id) != (
            kind, role, slot.generation if slot else None, candidate_id):
        draft.pending_question = PendingQuestion(kind=kind, role=role,
            generation=slot.generation if slot else None, candidate_id=candidate_id, revision=draft.revision)


def question(draft, receipt=None, *, spoken=False, route=None):
    pending = draft.pending_question
    if pending and pending.kind == "cancel":
        target = ("cuốc xe này" if spoken else f"cuốc {receipt.booking_code}") if receipt else "yêu cầu đặt xe đang nhập"
        return f"Bạn muốn hủy {target} đúng không? Nói đồng ý hủy hoặc không hủy nhé."
    if draft.status == "cancelled":
        prefix = f"Mình đã nghe {draft.restart_text}. " if draft.restart_text else "Đã hủy yêu cầu. "
        available = [LABELS[role] for role in ROLES if getattr(draft, role).raw_text or getattr(draft, role).ready]
        if draft.vehicle_seats:
            available.append("loại xe")
        if draft.scheduled_pickup_at_utc:
            available.append("giờ hẹn")
        if available:
            return prefix + "Bạn muốn đặt lại từ đầu hay giữ " + ", ".join(available) + " nào?"
        return prefix + "Bạn muốn đặt cuốc mới từ đâu?"
    if pending and pending.kind == "retain":
        slot = getattr(draft, pending.role)
        reference = slot.reference or slot.area_hint
        if reference:
            return f"Lấy mốc {reference.spoken_label} để ước tính tuyến nhé?"
        return f"Mình giữ {LABELS[pending.role]} là {slot.raw_text} nhé?"
    if pending and pending.kind == "clarify" and pending.heard_text:
        return f"Mình nghe {pending.heard_text}. Bạn muốn dùng tên này làm {LABELS[pending.role]} đúng không? Nếu sai, bạn nói lại tên và tỉnh thành nhé."
    if receipt:
        if spoken:
            route_text = " " + spoken_route(route) if route and route["status"] == "ready" else ""
            return f"Đã đặt xe, {pickup_label(receipt)}. Mã cuốc {dialogue.spoken_code(receipt.booking_code)}.{route_text}"
        return f"Đã lưu yêu cầu. Mã cuốc là {receipt.booking_code}. {NEW_DRAFT_HINT}"
    if draft.pending_time_hint:
        return draft.pending_time_hint.prompt
    if waiting(draft):
        return "Mình đang tra địa điểm."
    if draft.summary_revision is not None:
        pickup = draft.pickup.label(spoken=spoken)
        dropoff = draft.dropoff.label(spoken=spoken)
        return f"Đón ở {pickup}, đến {dropoff}, xe {draft.vehicle_seats} chỗ, {pickup_label(draft)}. Mình tạo cuốc này nhé?"
    if draft.focus == "vehicle":
        return "Bạn muốn xe 4 chỗ hay xe 7 chỗ?"
    role = draft.focus
    slot = getattr(draft, role)
    label = LABELS[role]
    if slot.status == "lookup_error":
        return f"Chưa tra được {label} qua VietMap. Bạn nói thử lại, bổ sung địa chỉ, hoặc nói giữ mô tả nhé."
    if slot.status == "choosing":
        return choice_question(slot, label, spoken=spoken)
    if slot.raw_text:
        reference = slot.reference or slot.area_hint
        area_name = reference.spoken_label if reference else slot.raw_text
        if reference:
            return f"Bạn có địa chỉ cụ thể ở {area_name}, hay dùng mốc gần đúng?"
        return f"Bạn có tên đường hoặc mốc gần {slot.raw_text} không?"
    return "Bạn muốn đón ở đâu?" if role == "pickup" else "Bạn muốn đến đâu?"


def choice_question(slot, label, *, spoken):
    purpose = f"mốc tham chiếu cho {label}" if slot.choice_purpose == "landmark" else label
    first = slot.candidates[0]
    name = spoken_address(first.display_label) if spoken else first.display_label
    if first.approximate:
        marker = first.spoken_label if spoken else name
        if clean(marker).startswith(clean(slot.raw_text)):
            return f"{label.capitalize()} ở {marker}, đúng không?"
        return f"Dùng mốc {marker} gần {slot.raw_text} nhé?"
    return f"Mình tìm thấy {name}. Dùng làm {purpose} đúng không? Bạn có thể nói đúng, sửa địa chỉ hoặc kết quả khác."


@dataclass(frozen=True)
class Choice:
    candidate_id: str
    spoken_label: str
    display_label: str


@dataclass(frozen=True)
class Turn:
    focus: str
    generations: dict
    choices: dict
    summary_revision: int | None
    question_id: str | None = None
    question_kind: str | None = None
    started_at: float = field(default_factory=time)
    valid: Callable[[], bool] | None = field(default=None, compare=False, repr=False)

    @classmethod
    def capture(cls, draft, summary_revision=None, started_at=None):
        slots = {role: getattr(draft, role) for role in ROLES}
        return cls(draft.focus, {role: slot.generation for role, slot in slots.items()}, {
            role: tuple(Choice(option.candidate_id, option.spoken_label, option.display_label)
                        for option in slot.candidates[:1]) if role == draft.focus and draft.status == "collecting" and slot.status == "choosing" else ()
            for role, slot in slots.items()
        }, summary_revision, draft.pending_question.question_id if draft.pending_question else None,
           draft.pending_question.kind if draft.pending_question else None, time() if started_at is None else started_at)


@dataclass
class Effect:
    text: str | None = None
    show_vehicles: bool = False
    announce: bool = True
    follow_up: bool = False
    # An explicit question replaces the normal prompt for this update.
    prompt: str | None = None
    action_id: str | None = None
    restart_keep: list | None = None
    new_draft_id: str | None = None
    playback_kind: str = "notice"
    next_step: str | None = None


def clarify_change(field):
    if field == "vehicle":
        return Effect(text="Mình chưa rõ loại xe bạn muốn.", prompt="Bạn muốn xe 4 chỗ hay xe 7 chỗ?",
                      show_vehicles=True)
    label = LABELS[field]
    return Effect(text=f"Mình chưa xác định được {label} bạn muốn.", prompt=f"Bạn nói lại {label} giúp mình nhé?")


class BookingService:
    def __init__(self, store, places, language, publish, *, events=None, route_view=None):
        self.route_view = route_view
        self.store = store
        self.places = places
        self.language = language
        self.publish = publish
        self.events = events
        self.lookups = {}
        self.action_locks = {}
        self.pending_clarifications = {}
        self.graph = dialogue.build_graph(self, Effect)

    def record(self, event, draft_id, **fields):
        if self.events:
            self.events.record(event, draft_id=draft_id, **fields)

    def open(self, draft_id, *, create=False):
        with scope(self.events, draft_id):
            self.store.get(draft_id, create=create)
            draft, receipt, _ = self.store.apply(draft_id, refresh)
        self.kick(draft)
        return draft, receipt

    async def perform(self, draft_id, action, turn=None):
        with scope(self.events, draft_id, action.action_id):
            with measure("booking", "perform"):
                return await self._perform(draft_id, action, turn)

    async def _perform(self, draft_id, action, turn):
        action_id = str(action.action_id)
        try:
            lock = self.action_locks.setdefault(draft_id, asyncio.Lock())
            queued = perf_counter()
            async with lock:
                emit("component_timing", component="booking", operation="draft_lock", status="ok",
                     queue_ms=ms(queued), elapsed_ms=ms(queued))
                if self.store.was_processed(draft_id, action):
                    self.record("duplicate_action", draft_id, action_id=action_id)
                    draft, receipt = self.open(draft_id)
                    saved = self.store.action_result(draft_id, action)
                    if saved.get("new_draft_id"):
                        await self.resume_restart(saved["new_draft_id"], draft_id, action_id)
                        self.publish(draft, receipt, Effect(new_draft_id=saved["new_draft_id"]))
                    return draft, receipt
                initial, _ = self.store.get(draft_id)
                if isinstance(action, SubmitText):
                    turn = turn or Turn.capture(initial, action.summary_revision)
                    pending = initial.pending_question
                    supplied_question = action.question_id or turn.question_id
                    if supplied_question != (pending.question_id if pending else None):
                        raise BookingError("stale_question", "Câu hỏi đã thay đổi. Bạn trả lời câu hỏi hiện tại giúp mình nhé.")
                    if turn.question_id != supplied_question or any(
                            getattr(initial, key).generation != value for key, value in turn.generations.items()):
                        raise BookingError("stale_question", "Địa điểm hoặc câu hỏi vừa thay đổi.")

                def trace(event, **fields):
                    self.record(event, draft_id, action_id=action_id, graph_version="1", **fields)

                trace("graph_started", state=initial.model_dump(mode="json"))
                started_graph = perf_counter()
                state = await self.graph.ainvoke({"initial": initial, "action": action, "turn": turn, "log": trace})
                emit("component_timing", component="graph", operation="total", elapsed_ms=ms(started_graph), status="ok")
                draft, receipt, effect = state["outcome"]
                current, saved = self.store.get(draft_id)
                if current != draft or (turn and turn.valid and not turn.valid() and not effect.new_draft_id):
                    self.kick(current)
                    return current, saved
                self.record("state_touched", draft_id, action_id=action_id,
                            previous_status=initial.status, status=draft.status,
                            previous_revision=initial.revision, revision=draft.revision, state=draft.model_dump(mode="json"))
        except sqlite3.Error as exc:
            emit("storage_failed", error_type=type(exc).__name__, error_code=getattr(exc, "sqlite_errorname", None))
            LOG.warning("booking_action_storage_error")
            try:
                draft, receipt = self.store.get(draft_id)
            except sqlite3.Error:
                raise BookingError("storage_error", STORING_ERROR) from None
            is_confirm = isinstance(action, Confirm) or (
                isinstance(action, SubmitText) and explicit_confirmation(action.text)
            )
            if not receipt or not is_confirm:
                raise BookingError("storage_error", STORING_ERROR) from None
            effect = Effect()
        if effect:
            if effect.new_draft_id:
                await self.resume_restart(effect.new_draft_id, draft_id, action_id)
            effect.action_id = action_id
            if effect.prompt and waiting(draft):
                # Lookup updates must carry the clarification until the remaining results settle.
                self.pending_clarifications[draft_id] = effect
            else:
                self.pending_clarifications.pop(draft_id, None)
            self.publish(draft, receipt, effect)
        self.kick(draft)
        return draft, receipt

    async def resume_restart(self, target_id, source_id, action_id):
        new, _ = self.open(target_id)
        if new.restart_text:
            await self.perform(target_id, SubmitText(type="submit_text",
                action_id=uuid5(NAMESPACE_URL, f"restart:{source_id}:{action_id}"), text=new.restart_text))

    async def suggest_landmarks(self, draft, requested_role, action_id):
        role = requested_role or (draft.focus if draft.focus in ROLES else draft.map_focus)
        slot = getattr(draft, role)
        center = slot.resolved or slot.reference or slot.area_hint
        label = LABELS[role]
        if not center:
            return Effect(text=f"Bạn cho mình tên đường, phường hoặc một địa danh gần {label} để mình tra mốc nhé.")
        started = perf_counter()
        candidates = await self.places.nearby(center)
        self.record("landmark_suggested", draft.draft_id, action_id=action_id, role=role,
                    results=[option.display_label for option in candidates],
                    elapsed_ms=round((perf_counter() - started) * 1000))
        if not candidates:
            return Effect(text=f"Chưa có gợi ý quanh {center.spoken_label}. Bạn có thể đọc tên một biển hiệu hoặc cổng ở gần đó.",
                          follow_up=True)
        names = candidates[0].spoken_label
        return Effect(text=f"Một mốc quanh {center.spoken_label} theo VietMap là {names}. "
                           "Nếu bạn thấy mốc đó, hãy nói tên mốc và vị trí của bạn so với mốc.",
                      follow_up=True)

    def advise(self, draft, action, result):
        parsed = result.interpretation
        _, receipt = self.store.get(draft.draft_id)
        route = self.route_view(draft, receipt) if self.route_view else None
        questions = dialogue.topics(action.text) or [parsed.intent]
        text = " ".join(dialogue.answer(topic, action.text, draft, receipt, route) for topic in questions)
        return Effect(text=text, show_vehicles="capacity" in questions, follow_up=not receipt or bool(draft.pending_question))

    @staticmethod
    def request_cancel(draft):
        if draft.status == "cancelled":
            return Effect()
        if not draft.pending_question or draft.pending_question.kind != "cancel":
            draft.suspended_question = draft.pending_question
            draft.pending_question = PendingQuestion(kind="cancel", revision=draft.revision)
        return Effect()

    def confirm_action(self, draft, action, result, turn):
        if result and clean(action.text) in {"dong y huy", "xac nhan huy"} and (
                not draft.pending_question or draft.pending_question.kind != "cancel"):
            return Effect(text="Bạn muốn hủy cuốc phải không? Hãy nói hủy cuốc để bắt đầu.", follow_up=True)
        if isinstance(action, AnswerQuestion):
            return self.answer(draft, action.question_id, action.accept)
        if draft.pending_question and draft.pending_question.kind == "cancel":
            if result:
                return self.answer(draft, draft.pending_question.question_id, result.interpretation.intent == "confirm")
            raise BookingError("stale_summary", "Bạn cần trả lời câu hỏi hủy trước.")
        if draft.status == "booked":
            return Effect(announce=False)
        if isinstance(action, Confirm):
            return self.confirm(draft, action.summary_revision)
        return self.apply_text(draft, action, result, turn)

    def clarify(self, draft, action, result, turn):
        if result and result.issue == "hypothetical":
            return Effect(text="Bạn muốn hỏi về chi phí, thời gian đi hay loại xe?", follow_up=True)
        if result and result.issue == "time_inquiry":
            return Effect(text=f"Giờ đón hiện tại là {pickup_label(draft)}. Để đổi, bạn nói hẹn đón lúc mấy giờ nhé.",
                          follow_up=True)
        if draft.pending_question and draft.pending_question.kind == "cancel":
            return Effect()
        return self.apply_text(draft, action, result, turn)

    def update_booking(self, draft, action, result, turn):
        if isinstance(action, RestartDraft):
            if draft.status not in {"cancelled", "booked"}:
                raise BookingError("draft_open", "Bạn xác nhận hủy yêu cầu hiện tại trước khi đặt lại nhé.")
            return Effect(restart_keep=action.keep)
        parsed = result.interpretation if result else None
        pending = draft.pending_question
        if pending and pending.kind == "cancel":
            if parsed and parsed.changes:
                if draft.status == "booked":
                    draft.restart_text = action.text
                    return Effect(prompt="Cuốc này đã có mã. Bạn muốn hủy cuốc này để đặt lại với thông tin vừa sửa đúng không?")
                draft.pending_question = draft.suspended_question
                draft.suspended_question = None
            else:
                return Effect()
        if parsed and parsed.intent == "restart" and draft.status in {"cancelled", "booked"}:
            return Effect(restart_keep=parsed.keep)
        if draft.status == "cancelled":
            if parsed and parsed.changes:
                draft.restart_text = action.text
                if not any(getattr(draft, role).raw_text for role in ROLES) and not draft.vehicle_seats:
                    return Effect(restart_keep=[])
                return Effect()
            if parsed and parsed.intent == "unclear" and result.issue not in {"qwen_unavailable", "invalid_response"}:
                draft.restart_text = action.text
            return Effect()
        if draft.status == "booked":
            if result and result.interpretation.intent == "more":
                return Effect()
            if isinstance(action, Confirm) or (result and result.interpretation.intent == "confirm"):
                return Effect(announce=False)
            raise BookingError("draft_closed", "Cuốc đã được lưu. Bạn có thể bắt đầu cuốc mới.")
        if isinstance(action, SelectCandidate):
            self.select(draft, action.role, action.generation, action.candidate_id.hex, str(action.action_id))
        elif isinstance(action, SelectVehicle):
            self.set_vehicle(draft, action.vehicle_seats)
        elif isinstance(action, RetryLookup):
            self.retry(draft, action.role, action.generation, str(action.action_id))
        else:
            return self.apply_text(draft, action, result, turn)
        refresh(draft)
        return Effect()

    def apply_text(self, draft, action, result, turn):
        parsed = result.interpretation
        if (parsed.intent == "confirm" and draft.pending_question and
                (draft.pending_question.kind == "retain" or draft.pending_question.heard_text)):
            return self.answer(draft, draft.pending_question.question_id, True)
        if parsed.changes:
            draft.restart_text = ""
            if any(isinstance(change, LocationChange) for change in parsed.changes):
                draft.pending_question = None
            draft.failure_count = 0
            draft.last_understood = action.text
            for change in parsed.changes:
                if isinstance(change, VehicleChange):
                    self.set_vehicle(draft, change.seats)
                elif isinstance(change, TimeChange):
                    draft.pending_time_hint = change.clarification
                    if draft.pending_question and draft.pending_question.kind == "pickup_time":
                        draft.pending_question = None
                    if not change.clarification:
                        draft.pickup_time_mode = change.pickup_time_mode
                        draft.scheduled_pickup_at_utc = change.scheduled_pickup_at_utc
                    draft.revision += 1
                else:
                    self.replace_location(draft, change, turn, action)
            refresh(draft)
        if result.rejected_fields:
            effect = clarify_change(result.rejected_fields[0])
            effect.text = f"Mình nghe bạn nói {action.text}. " + effect.text
            return effect
        if result.issue == "unparsed_remainder":
            return Effect(text="Mình đã nghe phần giờ đón. Bạn nhắc lại phần còn lại giúp mình nhé.", follow_up=True)
        if parsed.changes:
            if any(isinstance(change, TimeChange) for change in parsed.changes) and not draft.pending_time_hint and draft.summary_revision is None:
                return Effect(text=f"Mình đã ghi nhận {pickup_label(draft)}.", follow_up=True)
            return Effect()
        if draft.pending_time_hint:
            return Effect()
        intent = parsed.intent
        role = parsed.role or (turn.focus if turn.focus in ROLES else None)
        slot = getattr(draft, role) if role else None
        choices = turn.choices[role] if role else ()
        if intent == "reject":
            if draft.pending_question and draft.pending_question.heard_text:
                return self.answer(draft, draft.pending_question.question_id, False)
            if draft.pending_question and draft.pending_question.kind == "retain":
                draft.pending_question = None
                refresh(draft)
            return Effect(text="Bạn muốn sửa phần nào của địa chỉ?", prompt="Bạn nói tên đường, phường hoặc địa điểm thay thế nhé.")
        if intent == "next" and slot and slot.status == "choosing":
            if len(slot.candidates) > 1:
                slot.candidates.pop(0)
                slot.proposal = None
                slot.generation += 1
                resolve_candidate(slot, slot.candidates[0], str(action.action_id), purpose=slot.choice_purpose)
                draft.pending_question = None
                draft.revision += 1
                refresh(draft)
                return Effect()
            return Effect(text="Mình chưa có kết quả khác.", prompt="Bạn bổ sung tên đường hoặc tỉnh thành để mình tra lại nhé.")
        if intent == "confirm" and explicit_confirmation(action.text):
            if slot and choices and draft.status != "awaiting_confirmation":
                if len(choices) == 1:
                    self.select(draft, role, turn.generations[role], choices[0].candidate_id, str(action.action_id))
                    refresh(draft)
                    return Effect()
                return Effect(text="Bạn hãy nói số thứ tự để mình chọn đúng địa điểm.", follow_up=True)
            if draft.status == "awaiting_confirmation":
                return self.confirm(draft, turn.summary_revision)
        if intent == "choose":
            self.select(draft, role, turn.generations[role], choices[parsed.choice - 1].candidate_id,
                        str(action.action_id))
            refresh(draft)
            return Effect()
        if intent == "retry":
            if not slot or slot.status != "lookup_error":
                role = next((key for key in ROLES if getattr(draft, key).status == "lookup_error"), None)
            if role:
                self.retry(draft, role, turn.generations[role], str(action.action_id))
                return Effect()
        if intent in {"location_unknown", "retain"} and slot and slot.raw_text and not slot.ready and not active_lookup(slot):
            if slot.generation != turn.generations[role]:
                raise BookingError("stale_candidates", "Địa điểm vừa thay đổi. Bạn nói lại phần cần bổ sung nhé.")
            if intent == "location_unknown" or slot.reference or slot.area_hint:
                draft.pending_question = PendingQuestion(kind="retain", role=role, generation=slot.generation,
                                                         revision=draft.revision)
                return Effect()
            self.finish_location(draft, role)
            refresh(draft)
            return Effect()
        if intent == "vehicles":
            return Effect(text=VEHICLES, show_vehicles=True, follow_up=not waiting(draft))
        if intent == "more":
            return Effect()
        if intent == "address":
            roles = (role,) if parsed.role else ROLES
            places = [f"{LABELS[key].capitalize()} ở {getattr(draft, key).location_label}"
                      for key in roles if getattr(draft, key).ready]
            if places:
                return Effect(text=". ".join(places) + ".", follow_up=True)
        if intent == "unclear" and draft.status == "collecting" and not waiting(draft):
            draft.failure_count += 1
            if slot and not slot.ready:
                draft.focus = role
            elif draft.focus == "vehicle":
                draft.vehicle_clarifications += 1
        if intent == "unclear":
            draft.restart_text = ""
            notice = f"Mình nghe bạn nói {action.text}. Mình chưa hiểu rõ phần cần thay đổi."
            if result.issue == "invalid_choice":
                notice = f"Mình nghe {action.text}, nhưng chưa xác định được lựa chọn. Hiện chỉ có một địa điểm đang đề xuất."
            elif result.issue == "ambiguous_choice":
                notice = "Có nhiều gợi ý khớp. Bạn nói số thứ tự và điểm đón hoặc điểm đến giúp mình nhé."
            elif result.issue == "qwen_unavailable":
                notice = "Mình chưa xử lý được yêu cầu. Bạn thử lại nhé."
            # Never turn the entire unparsed utterance into a proposed address.
            if result.issue in {"unsafe_cancel","unsafe_location","wrong_focus","missed_correction"}:
                return Effect(text="Bạn nói lại riêng điểm đón hoặc điểm đến muốn sửa nhé.",follow_up=True)
            if draft.failure_count >= 2:
                if draft.focus == "vehicle":
                    return Effect(prompt="Bạn có thể nói lấy xe bốn chỗ, hoặc hỏi xe nào đủ cho số người đi cùng.")
                target = LABELS.get(role, "loại xe")
                known = slot.raw_text if slot else str(draft.vehicle_seats or "")
                return Effect(text=notice, prompt=f"Mình đã hiểu {target} là {known or 'chưa có thông tin'}. Bạn nói riêng tên địa điểm và tỉnh thành, hoặc phần cần sửa giúp mình nhé.")
            return Effect(text=notice, follow_up=True)
        return Effect()

    @staticmethod
    def replace_location(draft, change, turn, action=None):
        slot = getattr(draft, change.field)
        action_id = str(action.action_id) if action else None
        refining = change.operation in {"refine", "patch"}
        if slot.generation != turn.generations[change.field]:
            raise BookingError("stale_candidates", "Địa điểm vừa thay đổi. Bạn nói lại phần cần bổ sung nhé.")
        refined = refining and bool(slot.raw_text)
        raw_text = change.text
        query = (exact_address_before_relation(change.text) if change.landmark else None) or change.text
        landmark = change.landmark or (slot.landmark if refined else None)
        parts = slot.parts if any(slot.parts.model_dump().values()) else address_parts(slot.raw_text)
        if change.operation == "patch":
            parts = edit_parts(parts, change.parts, change.clear)
            raw_text = query = query_parts(parts)
            landmark = change.landmark
            if change.parts.entrance and parts.name and not landmark:
                relation = "behind" if "sau" in clean(change.parts.entrance) else "near"
                landmark = LandmarkMention(relation=relation, text=parts.name)
        if change.operation == "refine" and refined and not contains(clean(raw_text), clean(slot.raw_text)):
            if landmark and not change.landmark:
                raw_text = f"{slot.raw_text}, {change.text}"[:350]
                if landmark.text and gate_match(query) and not contains(clean(query), clean(landmark.text)):
                    query = f"{query} {landmark.text}"[:350]
            elif not contains(clean(slot.raw_text), clean(raw_text)):
                raw_text = f"{change.text} {slot.raw_text}"[:350]
                query = raw_text
        generation = slot.generation + 1
        if not raw_text.strip():
            setattr(draft, change.field, LocationSlot(generation=generation))
            draft.focus = draft.map_focus = change.field
            draft.revision += 1
            return
        if draft.focus == "vehicle" or not getattr(draft, draft.focus).raw_text or draft.summary_revision is not None:
            draft.focus = change.field
        setattr(draft, change.field, LocationSlot(
            raw_text=raw_text, status="searching", generation=generation,
            parts=parts if change.operation == "patch" else address_parts(raw_text),
            landmark=landmark,
            pending_lookup=Lookup(kind="search", generation=generation,
                                  area_requested=change.area and landmark is None,
                                  query=query, action_id=action_id),
            clarification_count=0,
        ))
        draft.map_focus = change.field
        draft.revision += 1

    @staticmethod
    def set_vehicle(draft, seats):
        if draft.vehicle_seats != seats:
            draft.vehicle_seats = seats
            draft.vehicle_clarifications = 0
            draft.revision += 1

    @staticmethod
    def select(draft, role, generation, candidate_id, action_id=None):
        slot = getattr(draft, role)
        candidate = slot.candidates[0] if slot.candidates and slot.candidates[0].candidate_id == candidate_id else None
        if role != draft.focus or slot.status != "choosing" or slot.generation != generation or not candidate:
            raise BookingError("stale_candidates", "Danh sách đã đổi. Bạn chọn lại trong danh sách hiện tại nhé.")
        if slot.proposal:
            if slot.choice_purpose == "landmark":
                slot.reference = slot.proposal
                BookingService.ask_or_retain(draft, role)
            else:
                if candidate.approximate:
                    BookingService.finish_location(draft, role, approximate=slot.proposal)
                else:
                    BookingService.finish_location(draft, role, verified=slot.proposal)
            draft.pending_question = None
            return
        query = slot.landmark.text if slot.choice_purpose == "landmark" and slot.landmark else None
        resolve_candidate(slot, candidate, action_id, purpose=slot.choice_purpose, query=query)
        draft.revision += 1
        draft.focus = role
        draft.map_focus = role

    @staticmethod
    def retry(draft, role, generation, action_id=None):
        slot = getattr(draft, role)
        if slot.status != "lookup_error" or slot.generation != generation:
            raise BookingError("stale_candidates", "Không còn lượt tra cứu này để thử lại.")
        slot.status = "searching" if slot.pending_lookup.kind == "search" else "resolving"
        slot.pending_lookup = slot.pending_lookup.model_copy(update={"action_id": action_id})
        draft.focus = role

    @staticmethod
    def finish_location(draft, role, *, verified=None, approximate=None):
        slot = getattr(draft, role)
        slot.resolved = verified or approximate
        slot.quality = "verified" if verified else "approximate" if approximate else "text_only"
        slot.status = "resolved"
        slot.clarification_count = 0
        slot.pending_lookup = None
        slot.candidates = []
        slot.proposal = None
        draft.pending_question = None
        slot.generation += 1
        draft.revision += 1
        draft.map_focus = role

    @staticmethod
    def ask_or_retain(draft, role):
        slot = getattr(draft, role)
        slot.clarification_count += 1
        slot.status = "area_only"
        slot.pending_lookup = None
        slot.proposal = None
        slot.candidates = []

    @staticmethod
    def search_landmark(draft, role, pending):
        slot = getattr(draft, role)
        if slot.reference or not (slot.landmark and slot.landmark.text):
            BookingService.ask_or_retain(draft, role)
            return
        slot.generation += 1
        slot.status = "searching"
        slot.pending_lookup = Lookup(kind="search", generation=slot.generation, purpose="landmark",
                                     query=slot.landmark.text, action_id=pending.action_id)

    @staticmethod
    def confirm(draft, summary_revision):
        if draft.status != "awaiting_confirmation" or summary_revision != draft.summary_revision:
            raise BookingError("stale_summary", "Bạn xác nhận lại sau khi xem hoặc nghe hết tóm tắt hiện tại nhé.")
        if draft.scheduled_pickup_at_utc and datetime.fromisoformat(draft.scheduled_pickup_at_utc) <= datetime.now(timezone.utc):
            draft.pending_time_hint = clarification("Giờ đón đã qua. Bạn muốn đi ngay hay hẹn giờ nào khác?").clarification
            draft.revision += 1
            refresh(draft)
            return Effect()
        draft.status = "booked"
        return Effect()

    @staticmethod
    def answer(draft, question_id, accept):
        pending = draft.pending_question
        if not pending or pending.question_id != question_id:
            raise BookingError("stale_question", "Câu hỏi đã đổi. Bạn xác nhận lại câu hỏi hiện tại nhé.")
        if pending.kind == "cancel":
            if accept:
                return BookingService.cancel(draft)
            draft.pending_question = draft.suspended_question
            draft.suspended_question = None
            refresh(draft)
            return Effect(text="Mình giữ yêu cầu hiện tại.", follow_up=True)
        if pending.kind == "clarify" and pending.heard_text:
            if accept:
                BookingService.replace_location(draft, LocationChange(field=pending.role, operation="replace",
                    text=pending.heard_text), Turn.capture(draft))
            draft.pending_question = None
            refresh(draft)
            return Effect() if accept else Effect(prompt="Bạn nói lại tên địa điểm và tỉnh thành nhé.")
        if pending.kind in {"location", "retain"}:
            slot = getattr(draft, pending.role)
            if slot.generation != pending.generation:
                raise BookingError("stale_candidates", "Địa điểm đã thay đổi. Bạn xác nhận lại nhé.")
            if not accept:
                draft.pending_question = None
                refresh(draft)
                return Effect(prompt="Bạn muốn sửa phần nào của địa chỉ?")
            if pending.kind == "retain":
                BookingService.finish_location(draft, pending.role, approximate=slot.reference or slot.area_hint)
            else:
                BookingService.select(draft, pending.role, pending.generation, pending.candidate_id)
            refresh(draft)
            return Effect()
        return Effect()

    @staticmethod
    def cancel(draft):
        draft.status = "cancelled"
        draft.pending_time_hint = None
        draft.summary_revision = None
        draft.revision += 1
        draft.suspended_question = None
        draft.pending_question = PendingQuestion(kind="restart", revision=draft.revision)
        for role in ROLES:
            slot = getattr(draft, role)
            if slot.pending_lookup:
                slot.pending_lookup = None
                slot.status = "area_only" if slot.area_hint else "empty"
        return Effect()

    def kick(self, draft):
        if draft.status != "collecting":
            return
        for role in ROLES:
            slot = getattr(draft, role)
            if not active_lookup(slot):
                continue
            pending = slot.pending_lookup
            key = (draft.draft_id, role, pending.generation, pending.kind, pending.purpose)
            task = self.lookups.get(key)
            if task and not task.done():
                continue
            other = draft.dropoff if role == "pickup" else draft.pickup
            focus = slot.reference or slot.area_hint or other.resolved or other.area_hint or HANOI
            task = self.lookups[key] = asyncio.create_task(self.lookup(draft.draft_id, role, slot, focus))
            task.add_done_callback(lambda done, key=key, action_id=pending.action_id:
                                   self.lookup_done(key, done, action_id))

    def lookup_done(self, key, task, action_id):
        if self.lookups.get(key) is task:
            self.lookups.pop(key)
        if not task.cancelled() and task.exception():
            LOG.error("booking_lookup_failed %s", type(task.exception()).__name__)
            if self.events:
                self.events.record_exception("lookup_exception", task.exception(), draft_id=key[0], role=key[1],
                                             generation=key[2], kind=key[3], purpose=key[4], action_id=action_id)

    async def lookup(self, draft_id, role, slot, focus):
        with scope(self.events, draft_id, slot.pending_lookup.action_id, role=role, generation=slot.generation):
            with measure("vietmap", "lookup"):
                await self._lookup(draft_id, role, slot, focus)

    async def _lookup(self, draft_id, role, slot, focus):
        pending = slot.pending_lookup
        result = None
        error = None
        started = perf_counter()
        query = pending.query or slot.raw_text
        lookup_id = f"{draft_id}:{role}:{pending.generation}:{pending.kind}:{pending.purpose}"
        fields = {"role": role, "kind": pending.kind, "purpose": pending.purpose,
                  "generation": pending.generation, "action_id": pending.action_id, "lookup_id": lookup_id}
        query=normalize_numbers(query)
        self.record("lookup_started", draft_id, role=role, kind=pending.kind,
                    generation=pending.generation, purpose=pending.purpose, action_id=pending.action_id,
                    lookup_id=lookup_id, query=query)
        try:
            if pending.kind == "search" and pending.purpose == "landmark":
                result = await self.places.search_reference(query, focus)
            elif pending.kind == "search":
                result = await self.places.search(query, focus, pending.area_requested)
                fields["candidates"] = [c.model_dump(exclude={"provider_ref"}) for c in result.candidates]
                fields["decisions"] = getattr(result, "decisions", ())
                fields["search_requests"] = (0 if "unsafe_query" in fields["decisions"] else
                                             1 + sum(mark in fields["decisions"] for mark in ("retry_without_prefix", "locality_fallback")))
            else:
                area = pending.kind == "area" or pending.candidate.kind == "area"
                result = await self.places.resolve(pending.candidate, query, area=area)
        except MapError as exc:
            error = exc
        fields["elapsed_ms"] = round((perf_counter() - started) * 1000)
        try:
            draft, receipt, effect = self.store.apply(draft_id, lambda current: self.apply_lookup(
                current, role, pending, result, error,
            ))
        except sqlite3.Error:
            LOG.warning("booking_lookup_storage_error")
            self.record("lookup_finished", draft_id, **fields, applied=False, error="storage_error")
            # The committed pending lookup is still available on the next open.
            try:
                draft, receipt = self.store.get(draft_id)
            except sqlite3.Error:
                return
            self.publish(draft, receipt, Effect(text=STORING_ERROR, action_id=pending.action_id))
            return
        self.record("lookup_finished", draft_id, **fields, state=draft.model_dump(mode="json"), applied=effect is not None,
                    error=str(error) if error else None, http_status=error.status if error else None,
                    slot_status=getattr(draft, role).status, quality=getattr(draft, role).location_quality)
        if effect:
            effect.action_id = pending.action_id
            clarification = self.pending_clarifications.get(draft_id)
            if clarification:
                if waiting(draft):
                    effect = replace(clarification, announce=False)
                else:
                    self.pending_clarifications.pop(draft_id)
                    if effect.text:
                        clarification = replace(clarification, text=f"{effect.text} {clarification.text}")
                    effect = clarification
            self.publish(draft, receipt, effect)
            self.kick(draft)

    @staticmethod
    def apply_lookup(draft, role, pending, result, error):
        slot = getattr(draft, role)
        if draft.status != "collecting" or not active_lookup(slot) or slot.pending_lookup != pending:
            return None
        if error:
            if pending.kind != "search" and error.status in {400, 404, 410} and not pending.refreshed:
                slot.generation += 1
                slot.status = "searching"
                slot.candidates = []
                slot.pending_lookup = Lookup(kind="search", generation=slot.generation, refreshed=True,
                                             area_requested=pending.kind == "area", purpose=pending.purpose,
                                             query=pending.query, action_id=pending.action_id)
            else:
                slot.status = "lookup_error"
                slot.clarification_count = max(slot.clarification_count, 1)
                refresh(draft)
                return Effect(text=str(error) + f" Bạn có thể thử tra lại {LABELS[role]}.", announce=not waiting(draft))
        elif pending.kind == "search":
            automatic = result.automatic
            same_as_reference = automatic and slot.reference and automatic.provider_ref == slot.reference.provider_ref
            query = pending.query or slot.raw_text
            substitutes_reference = (automatic and slot.landmark and pending.purpose == "location" and
                                     relation_match(query) and not contains(clean(automatic.display_label), clean(query)))
            if automatic and not pending.refreshed and not substitutes_reference and not (slot.landmark and same_as_reference):
                resolve_candidate(slot, automatic, pending.action_id, purpose=pending.purpose, query=pending.query)
            elif pending.purpose == "location" and slot.landmark:
                BookingService.search_landmark(draft, role, pending)
            elif result.area:
                slot.candidates = result.candidates
                resolve_candidate(slot, result.area, pending.action_id, kind="area",
                                  query=pending.query, refreshed=pending.refreshed)
            elif result.candidates and not slot.clarification_count:
                if pending.purpose == "location":
                    slot.clarification_count = 1
                slot.candidates = result.candidates
                slot.choice_purpose = pending.purpose
                resolve_candidate(slot, slot.candidates[0], pending.action_id, purpose=pending.purpose, query=pending.query)
            else:
                BookingService.ask_or_retain(draft, role)
        else:
            slot.pending_lookup = None
            if pending.purpose == "landmark":
                if result and slot.candidates:
                    slot.proposal = result
                    slot.status = "choosing"
                else:
                    slot.reference = result or slot.reference
                    BookingService.ask_or_retain(draft, role)
                if result:
                    draft.map_focus = role
            elif pending.kind == "area":
                slot.area_hint = result or slot.area_hint
                if result:
                    draft.map_focus = role
                    if contains(clean(result.full_label), clean(pending.query or slot.raw_text)):
                        slot.reference = result
                if slot.candidates and not slot.clarification_count:
                    slot.clarification_count = 1
                    slot.choice_purpose = "location"
                    resolve_candidate(slot, slot.candidates[0], pending.action_id, query=pending.query)
                else:
                    BookingService.ask_or_retain(draft, role)
            elif result:
                slot.proposal = result
                slot.status = "choosing"
                if not slot.candidates:
                    slot.candidates = [pending.candidate]
                draft.map_focus = role
                draft.revision += 1
            elif slot.landmark:
                BookingService.search_landmark(draft, role, pending)
            else:
                BookingService.ask_or_retain(draft, role)
        refresh(draft)
        return Effect(announce=not waiting(draft))

    async def aclose(self):
        tasks = list(self.lookups.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
