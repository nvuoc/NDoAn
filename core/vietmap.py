"""Tra địa điểm, phân biệt ứng viên và tính tuyến qua VietMap."""

import asyncio
import json
import logging
import math
import re
import sqlite3
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from difflib import SequenceMatcher
from time import perf_counter
from .telemetry import measure, emit, ms, scope, timed
from uuid import uuid4

import httpx

from .fields import PREFIXES, address_parts, clean, contains, has_explicit_geography, normalize_numbers, unsafe_query
from .models import PlaceCandidate, Point, ResolvedPlace


LOG = logging.getLogger(__name__)


class MapError(Exception):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class VietMap:
    def __init__(self, client: httpx.AsyncClient, key: str):
        self.client = client
        self.key = key

    async def get(self, operation: str, params: list[tuple[str, str]]):
        with measure("vietmap", operation) as stats:
            try:
                result = await self._get(operation, params, stats)
            except MapError as exc:
                stats["http_status"] = exc.status or stats.get("http_status")
                stats["reason_code"] = ("missing_key" if not self.key else
                                        "http" if (exc.status or 0) >= 400 else "invalid_response" if exc.status else "network")
                raise
            emit("debug_http", operation=operation, params=params, response=result, http_status=stats["http_status"])
            return result

    async def _get(self, operation, params, stats):
        if not self.key:
            raise MapError("Chưa cấu hình khóa VietMap.")
        started = perf_counter()
        try:
            response = await self.client.get(
                f"https://maps.vietmap.vn/api/{operation}/v4",
                params=[("apikey", self.key), *params],
            )
            stats.update(request_ms=ms(started), http_status=response.status_code)
        except httpx.RequestError as exc:
            stats.update(request_ms=ms(started), network_error=type(exc).__name__)
            LOG.warning("VietMap %s lỗi kết nối elapsed_ms=%.0f",
                        operation, (perf_counter() - started) * 1000)
            raise MapError("Hiện không kết nối được với VietMap.") from None
        LOG.info("VietMap %s HTTP %d elapsed_ms=%.0f",
                 operation, response.status_code, (perf_counter() - started) * 1000)
        if response.status_code in (401, 403):
            raise MapError("VietMap từ chối khóa truy cập.", response.status_code)
        if response.status_code in (423, 429):
            raise MapError("VietMap đã hết hạn mức hoặc dịch vụ chưa được bật.", response.status_code)
        if response.is_error:
            raise MapError("VietMap hiện không trả được kết quả.", response.status_code)
        try:
            parsed = perf_counter()
            result = response.json()
            stats["postprocess_ms"] = ms(parsed)
            return result
        except ValueError:
            raise MapError("VietMap trả về dữ liệu không đọc được.", response.status_code) from None

    async def autocomplete(self, query: str, focus: str | None = None, *, display_type: int | None = None):
        if len(query.strip()) < 2:
            raise MapError("Bạn cho tôi tên hoặc địa chỉ cụ thể hơn nhé.")
        params = [("text", query)]
        if focus:
            params.append(("focus", focus))
        if display_type is not None:
            params.append(("display_type", str(display_type)))
        data = await self.get("autocomplete", params)
        if not isinstance(data, list):
            raise MapError("VietMap trả về danh sách không hợp lệ.")
        return data

    async def place_details(self, ref: str) -> dict:
        data = await self.get("place", [("refid", ref)])
        try:
            lat, lng = float(data["lat"]), float(data["lng"])
            if -90 <= lat <= 90 and -180 <= lng <= 180:
                return {**data, "lat": lat, "lng": lng}
        except (KeyError, TypeError, ValueError):
            pass
        raise MapError("VietMap không trả tọa độ hợp lệ cho địa điểm này.")

    async def route_path(self, origin: str, destination: str, vehicle: str) -> dict:
        data = await self.get("route", [
            ("point", origin), ("point", destination), ("vehicle", vehicle),
        ])
        try:
            path = data["paths"][0]
            if data.get("code") not in (None, "OK") or not isinstance(path, dict):
                raise ValueError
            return path
        except (KeyError, IndexError, TypeError, ValueError):
            raise MapError("VietMap không tìm được tuyến giữa hai điểm này.") from None


# Tra cứu và phân biệt địa điểm.
HANOI = Point(lat=21.0285, lng=105.8542)
NEARBY_RADIUS_M = 500
NEARBY_QUERIES = ("cửa hàng tiện lợi", "trạm xăng")
ADMIN = re.compile(r"^(?:quan|huyen|phuong|xa|tinh|thanh pho|thi tran|thi xa|khu vuc)\s+")
ROAD = re.compile(r"^(?:duong|pho|dai lo|quoc lo|tinh lo)\s+")
POI = re.compile(r"^(?:ga|ben xe|san bay|truong|dai hoc|benh vien|khach san|cho|toa nha|trung tam|nha tho|chua|cong vien|sieu thi|cua hang)\s+")
HOUSE = re.compile(r"^(?:so\s+)?(\d+[a-z]?(?:/\d+[a-z]?)*)\b")
GATE = re.compile(r"\b(?:cong(?! (?:vien|ty|an|truong|nghiep|nghe|trinh)\b)|loi vao|cua vao)\b")


def address_terms(label):
    label = clean(normalize_numbers(label))
    return re.sub(r"\bso (?:nha )?(?=\d)", "", label)


def gate_match(label):
    masked = re.sub(r"\b(?:công|cộng|cống|còng|cóng)\b", "xxxx", label.casefold())
    return GATE.search(address_terms(masked))


def geography_matches(query, label):
    label = address_terms(label)
    parts = address_parts(query)
    for field in ("province", "district", "ward"):
        value = getattr(parts, field)
        if value:
            name = re.sub(r"^(?:" + PREFIXES[field] + r")\s+", "", clean(value))
            if not contains(label, name):
                return False
    return True


WIDE = re.compile(r"^(?:hồ|bãi biển|khu du lịch|công viên)\s+",re.I)
PUBLIC_MARK = re.compile(r"^(?:dai phun nuoc|cong(?: so \d+)?|loi vao|quang truong) ")
GENERIC = {"nha ga","ben xe","san bay","benh vien","truong hoc","cong vien"}

def primary_name(text):
    # Administrative qualifiers are checked separately, never used as a POI name.
    return re.split(r"\s+(?:phuong|quan|huyen|thanh pho|tinh|xa)\s+",address_terms(text),maxsplit=1)[0]

def is_marker(query, name):
    prefix = PUBLIC_MARK.match(name)
    return bool(prefix and WIDE.match(query) and
                (name[prefix.end():]+" ").startswith(primary_name(query)+" "))

def street_match(query, label):
    """0 = exact, 1 = probable ASR spelling, 2 = reject. Require the same house."""
    wanted = address_terms(query)
    head, _, admin = label.partition(",")
    found = address_terms(head)
    h1, h2 = HOUSE.match(wanted), HOUSE.match(found)
    if not h1 or not h2 or h1[1] != h2[1]:
        return 2

    def tokens(value):
        return re.sub(r"^(?:duong|pho) ", "", value.strip()).split()

    left, right = tokens(wanted[h1.end():]), tokens(found[h2.end():])
    if not right:
        return 2
    # Require any extra locality words in the administrative part of the result.
    if len(left) > len(right):
        tail = " ".join(left[len(right):])
        if not contains(clean(admin), tail):
            return 2
        left = left[:len(right)]
    if left == right:
        return 0
    if len(right) < 3 or len(left) != len(right):
        return 2
    diff = [(x,y) for x,y in zip(left,right) if x != y]
    if (len(diff) == 1 and diff[0][0][0] == diff[0][1][0]
            and SequenceMatcher(None, " ".join(left), " ".join(right)).ratio() >= 0.8):
        return 1
    return 2


def candidate_matches(query, candidate):
    asked = address_terms(query)
    label = address_terms(candidate.display_label)
    short = address_terms(candidate.spoken_label)
    if not geography_matches(query, candidate.display_label):
        return False
    house = HOUSE.match(asked)
    if asked in GENERIC:
        return False
    if house:
        return candidate.kind == "address" and street_match(query,candidate.display_label) < 2
    if is_marker(query,short):
        return True
    gate = gate_match(query)
    if gate:
        if candidate.kind != "entrance":
            return False
        gate_detail = asked[gate.end():].strip()
        gate_name = gate_match(candidate.spoken_label)
        named_gate = short[gate_name.end():].strip() if gate_name else ""
        if not gate_detail or contains(label, gate_detail):
            return True
        if (house := HOUSE.match(gate_detail)) and named_gate:
            rest=gate_detail[house.end():].strip()
            return contains(named_gate,house[1]) and (not rest or contains(label,rest))
        return False
    goal=primary_name(query)
    if not goal or goal in GENERIC:
        return False
    if candidate.kind == "entrance" and " — " in candidate.spoken_label:
        short=address_terms(candidate.spoken_label.split(" — ",1)[1])
    if WIDE.match(query) and short!=goal:
        return False
    if (short+" ").startswith(goal+" "):
        return True
    # Provider may put a street or city in display only.
    return len(short.split())>=2 and (goal+" ").startswith(short+" ") and contains(label,goal)


def place_candidate(item):
    if not isinstance(item, dict):
        return None
    ref, label = item.get("ref_id"), item.get("display")
    if not isinstance(ref, str) or not ref or not isinstance(label, str) or not label.strip():
        return None
    name = item.get("name")
    name = name.strip() if isinstance(name, str) and name.strip() else label.split(",", 1)[0]
    return PlaceCandidate(candidate_id=uuid4().hex, provider_ref=ref, display_label=label,
                          spoken_label=name, kind=BookingPlaces.kind(item, name))


def disambiguate_labels(candidates):
    names = Counter(clean(option.spoken_label) for option in candidates)
    for option in candidates:
        if names[clean(option.spoken_label)] > 1:
            option.spoken_label = option.display_label
    return candidates


def entrances(item, place):
    entries = item.get("entry_points")
    if not isinstance(entries, list):
        return []
    options = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        ref, name = entry.get("ref_id"), entry.get("name")
        if isinstance(ref, str) and ref and isinstance(name, str) and name.strip():
            spoken = name if contains(clean(name), clean(place.spoken_label)) else f"{name} — {place.spoken_label}"
            options.append(PlaceCandidate(candidate_id=uuid4().hex, provider_ref=ref, kind="entrance",
                                          display_label=f"{name} — {place.display_label}", spoken_label=spoken))
    return options


@dataclass
class SearchResult:
    candidates: list[PlaceCandidate]
    area: PlaceCandidate | None = None
    automatic: PlaceCandidate | None = None
    decisions: tuple = ()


class BookingPlaces:
    def __init__(self, api: VietMap):
        self.api = api

    async def search(self, query: str, focus: Point, area_requested: bool) -> SearchResult:
        query=normalize_numbers(query)
        if unsafe_query(query):
            return SearchResult([],decisions=("unsafe_query",))
        center = None if has_explicit_geography(query) else f"{focus.lat},{focus.lng}"
        items = await self.api.autocomplete(query, center, display_type=5)
        result = self.rank(query, items, area_requested)
        if "ambiguous_province" in result.decisions:
            # Keep VietMap relevance order within the local search area.
            for item in items:
                candidate = place_candidate(item)
                if not candidate or candidate.kind != "poi" or not candidate_matches(query, candidate):
                    continue
                distance = item.get("distance")
                if isinstance(distance, (int, float)) and 0 <= distance <= 20:
                    candidate.approximate = True
                    return SearchResult([candidate], automatic=candidate,
                                        decisions=("ambiguous_province", "local_poi"))
        # Retry a numbered address once without the spoken prefix. Never substitute a store.
        if not result.candidates and not result.area and "ambiguous_province" not in result.decisions:
            compact = re.sub(r"^số(?: nhà)? (?=\d)", "", query, flags=re.I)
            if compact != query:
                extra = await self.api.autocomplete(compact, center, display_type=5)
                second = self.rank(query, extra, area_requested)
                second.decisions = (*result.decisions, "retry_without_prefix", *second.decisions)
                result = second
        if result.candidates or result.area or "ambiguous_province" in result.decisions:
            return result
        parts = address_parts(query)
        locality = ", ".join(value for value in (parts.ward, parts.district, parts.province) if value)
        if locality and address_terms(locality) != address_terms(query):
            items = await self.api.autocomplete(locality, None, display_type=5)
            area = self.rank(locality, items, True).area
            if area and geography_matches(query, area.display_label):
                return SearchResult([], area=area, decisions=(*result.decisions, "locality_fallback"))
            result.decisions = (*result.decisions, "locality_fallback")
        return result

    @staticmethod
    @timed("vietmap", "rank")
    def rank(query, items, area_requested):
        options = {}
        area = None
        asked = address_terms(query)
        asked_gate = gate_match(query)
        house = HOUSE.match(asked)
        allow_nearby = bool(house and has_explicit_geography(query))
        street = ROAD.sub("", primary_name(asked[house.end():].strip())) if allow_nearby else ""
        nearby_addresses = []
        decisions=[]
        for item in items:
            candidate = place_candidate(item)
            if not candidate:
                continue
            if not geography_matches(query, candidate.display_label):
                decisions.append("wrong_area")
                continue
            if is_marker(query,address_terms(candidate.spoken_label)):
                candidate.approximate=True
            elif not asked_gate and not candidate_matches(query,candidate):
                if allow_nearby:
                    if candidate.kind == "area" and ROAD.sub("", address_terms(candidate.spoken_label)) == street:
                        area = area or candidate
                        continue
                    nearby_house = HOUSE.match(address_terms(candidate.display_label))
                    if candidate.kind == "address" and nearby_house:
                        comparable = nearby_house[1] + asked[house.end():]
                        if street_match(comparable, candidate.display_label) == 0:
                            wanted = int(re.match(r"\d+", house[1])[0])
                            found = int(re.match(r"\d+", nearby_house[1])[0])
                            nearby_addresses.append((abs(wanted - found), candidate))
                            continue
                decisions.append("name_or_number_mismatch")
                continue
            ref = candidate.provider_ref
            if not candidate.approximate and area_requested and not HOUSE.match(asked) and not asked_gate and not POI.match(asked):
                candidate.kind = "area"
            kind = candidate.kind
            if kind == "area" or (WIDE.match(query) and not candidate.approximate):
                if WIDE.match(query) and not asked_gate:
                    for entry in entrances(item,candidate):
                        entry.approximate=True
                        options.setdefault(entry.provider_ref,entry)
                if area is None:
                    area = candidate
                continue
            entries = [] if candidate.approximate or HOUSE.match(asked) else entrances(item, candidate)
            if entries:
                for entry in entries:
                    options.setdefault(entry.provider_ref, entry)
            elif kind == "poi" and asked_gate and area is None:
                area = candidate
            else:
                options.setdefault(ref, candidate)
        eligible=[o for o in options.values() if o.approximate or candidate_matches(query,o)]
        eligible.sort(key=lambda o:(o.approximate,street_match(query,o.display_label),address_terms(o.spoken_label)!=asked,len(o.spoken_label)))
        if not has_explicit_geography(query):
            cities={m[1] for o in eligible if (m:=re.search(
                r"(?:^|,)\s*(?:tỉnh|thành phố) ([^,]+)$",o.display_label.casefold()))}
            if len(cities)>1:
                return SearchResult([],decisions=("ambiguous_province",))
        candidates=disambiguate_labels(eligible[:3])
        if candidates and (house or candidates[0].approximate):
            area = None
        elif not candidates and nearby_addresses:
            area = min(nearby_addresses, key=lambda entry: entry[0])[1]
            decisions.append("nearby_address")
        decisions.extend("nearby" if o.approximate else "matched" for o in candidates)
        automatic = None
        if len(candidates) == 1:
            option = candidates[0]
            if (option.kind != "entrance" or asked_gate) and (
                contains(address_terms(option.display_label), asked)
                or contains(asked, address_terms(option.spoken_label)) and option.kind == "entrance"
            ):
                automatic = option
        return SearchResult(candidates, area, automatic, tuple(decisions))

    async def search_reference(self, query, focus):
        query=normalize_numbers(query)
        if unsafe_query(query):
            return SearchResult([])
        asked = address_terms(query)
        if len(asked) < 2 or asked in {"day", "do", "kia", "cho nay", "cho do", "cho kia"}:
            return SearchResult([])
        center = None if has_explicit_geography(query) else f"{focus.lat},{focus.lng}"
        items = await self.api.autocomplete(query, center, display_type=5)
        options = {}
        asked_gate = gate_match(query)
        for item in items:
            place = place_candidate(item)
            if not place:
                continue
            options_for_item = [place, *entrances(item, place)] if asked_gate else [place]
            for option in options_for_item:
                if candidate_matches(query, option) and (
                    asked == address_terms(option.spoken_label) or contains(address_terms(option.display_label), asked)
                ):
                    options.setdefault(option.provider_ref, option)
        candidates = disambiguate_labels(list(options.values())[:3])
        automatic = None
        if len(candidates) == 1 and contains(asked, address_terms(candidates[0].spoken_label)):
            automatic = candidates[0]
        return SearchResult(candidates, automatic=automatic)

    async def nearby(self, focus: Point):
        center = f"{focus.lat},{focus.lng}"
        fixed = [("focus", center), ("circle_center", center), ("circle_radius", str(NEARBY_RADIUS_M)),
                 ("layers", "POI"), ("display_type", "5")]
        results = await asyncio.gather(*(self.api.get("autocomplete", [("text", query), *fixed])
                                         for query in NEARBY_QUERIES), return_exceptions=True)
        options = {}
        for items in results:
            if not isinstance(items, list):
                continue
            for item in items:
                option = place_candidate(item)
                if option and option.kind == "poi":
                    distance = item.get("distance")
                    if isinstance(distance, (float, int)) and not 0 <= distance <= NEARBY_RADIUS_M / 1000:
                        continue
                    options.setdefault(clean(option.display_label), option)
        return disambiguate_labels(list(options.values())[:3])

    @staticmethod
    def kind(item, name):
        plain_name = clean(name)
        if gate_match(name):
            return "entrance"
        if HOUSE.match(plain_name):
            return "address"
        boundaries = item.get("boundaries")
        if isinstance(boundaries, list) and any(
            plain_name in {clean(str(boundary.get(field, ""))) for field in ("name", "full_name")}
            for boundary in boundaries if isinstance(boundary, dict)
        ):
            return "area"
        if ADMIN.match(plain_name) or ROAD.match(plain_name):
            return "area"
        return "poi"

    async def resolve(self, candidate: PlaceCandidate, query: str, *, area: bool) -> ResolvedPlace | None:
        data = await self.api.place_details(candidate.provider_ref)
        display = data.get("display")
        full_label = display.strip() if isinstance(display, str) and display.strip() else candidate.display_label
        query=normalize_numbers(query)
        if not geography_matches(query,full_label):
            return None
        local_poi = (candidate.kind == "poi" and candidate_matches(query, candidate)
                     and contains(address_terms(full_label), primary_name(query)))
        if candidate.approximate and not (local_poi or is_marker(query,address_terms(full_label))
                                          or (" — " in candidate.spoken_label and
                                              contains(clean(full_label),clean(candidate.spoken_label.split(" — ")[0])))):
            return None
        if HOUSE.match(address_terms(query)):
            if not area and (candidate.kind != "address" or street_match(query, full_label) == 2):
                return None
        if not area and candidate.kind == "address":
            house = HOUSE.match(clean(query)) or HOUSE.match(clean(candidate.spoken_label))
            if house and data.get("hs_num") and clean(str(data["hs_num"]))!=house[1]:
                return None
            if house and clean(str(data.get("hs_num") or "")) != house[1] and not contains(
                clean(str(data.get("address") or full_label).split(",", 1)[0]), house[1],
            ):
                return None
        if not area and candidate.kind == "poi":
            street, name = clean(str(data.get("street") or "")), clean(str(data.get("name") or ""))
            if not candidate.approximate and not contains(clean(full_label),primary_name(query)):
                return None
            if name and not candidate.approximate and not ((name+" ").startswith(primary_name(query)+" ")
                    or (primary_name(query)+" ").startswith(name+" ") and len(name.split())>=2):
                return None
            if (street and not name and not data.get("hs_num")) or (name and (
                ADMIN.match(name) or name == street
            )):
                return None
        if candidate.kind == "entrance" or not contains(clean(full_label), clean(candidate.spoken_label)):
            full_label = candidate.display_label if full_label == candidate.display_label else f"{candidate.spoken_label}, {full_label}"
        try:
            return ResolvedPlace(provider_ref=candidate.provider_ref, full_label=full_label,
                                 spoken_label=candidate.spoken_label, lat=data["lat"], lng=data["lng"])
        except (KeyError, ValueError):
            raise MapError("VietMap không trả tọa độ hợp lệ cho địa điểm này.") from None


# Tính tuyến cho hai điểm đã xác nhận và lưu tuyến cùng biên nhận.
ROUTE_SCHEMA = """
CREATE TABLE IF NOT EXISTS booking_routes (
    draft_id TEXT PRIMARY KEY REFERENCES bookings(draft_id),
    status TEXT NOT NULL CHECK (status IN ('pending', 'ready', 'error')),
    result_json TEXT,
    action_id TEXT,
    CHECK ((status = 'ready') = (result_json IS NOT NULL))
)
"""


def decode_polyline(encoded):
    if not isinstance(encoded, str) or not 2 <= len(encoded) <= 600_000:
        raise ValueError("Thiếu hình học tuyến.")
    coordinates = []
    lat = lng = value = shift = 0
    latitude_next = True
    for char in encoded:
        digit = ord(char) - 63
        if not 0 <= digit <= 63 or shift > 30:
            raise ValueError("Polyline không hợp lệ.")
        value |= (digit & 31) << shift
        if digit >= 32:
            shift += 5
            continue
        delta = ~(value >> 1) if value & 1 else value >> 1
        if latitude_next:
            lat += delta
        else:
            lng += delta
            if abs(lat) > 9_000_000 or abs(lng) > 18_000_000:
                raise ValueError("Tọa độ tuyến nằm ngoài phạm vi.")
            coordinates.append([lng / 100_000, lat / 100_000])
        latitude_next = not latitude_next
        value = shift = 0
    if shift or not latitude_next or len(coordinates) < 2:
        raise ValueError("Polyline chưa hoàn chỉnh.")
    return coordinates


def route_data(path):
    try:
        distance = float(path["distance"])
        duration = float(path["time"])
        if not all(math.isfinite(value) and value >= 0 for value in (distance, duration)):
            raise ValueError
        coordinates = decode_polyline(path["points"])
        steps = path.get("instructions")
        instructions = [step["text"].strip()[:350] for step in steps
                        if isinstance(step, dict) and isinstance(step.get("text"), str)
                        and step["text"].strip()] if isinstance(steps, list) else []
    except (KeyError, TypeError, ValueError, OverflowError):
        raise MapError("VietMap không trả được dữ liệu tuyến hợp lệ.") from None
    return {"distance_m": distance, "duration_ms": round(duration), "coordinates": coordinates,
            "instructions": instructions}


def has_endpoints(receipt):
    return all(getattr(receipt, key) is not None
               for key in ("pickup_lat", "pickup_lng", "dropoff_lat", "dropoff_lng"))


def rounded_estimate(route):
    """Round presentation values upward while keeping provider data for billing."""
    return math.ceil(route["distance_m"] / 1000), max(1, math.ceil(route["duration_ms"] / 300_000)) * 5


def spoken_route(route):
    status = route["status"]
    if status == "unavailable":
        return "Chưa thể vẽ tuyến vì có địa điểm chỉ lưu theo mô tả."
    if status == "error":
        return "Chưa tra được tuyến VietMap. Bạn có thể nói thử lại tuyến."
    if status == "pending":
        return "Mình đang tra tuyến VietMap. Bạn có thể hỏi lại sau."
    distance, minutes = rounded_estimate(route)
    return f"Khoảng {distance} ki lô mét, {minutes} phút."


@dataclass
class Preview:
    key: tuple
    task: asyncio.Task | None = None
    result: dict | None = None


def preview_key(draft):
    points = (draft.pickup, draft.dropoff)
    if draft.status == "cancelled" or not all(p.ready and p.resolved for p in points):
        return None
    return tuple((p.generation, p.resolved.lat, p.resolved.lng) for p in points)


class BookingRoutes:
    def __init__(self, store, maps, publish, events=None):
        self.store = store
        self.maps = maps
        self.publish = publish
        self.events = events
        self.tasks = {}
        self.previews = {}
        with closing(self.store.connect()) as db, db:
            db.execute(ROUTE_SCHEMA)

    def view(self, receipt, *, summary_only=False):
        if receipt is None or receipt.status == "cancelled":
            return None
        if not has_endpoints(receipt):
            return {"status": "unavailable"}
        try:
            with closing(self.store.connect()) as db:
                row = db.execute("SELECT status, result_json FROM booking_routes WHERE draft_id = ?",
                                 (receipt.draft_id,)).fetchone()
        except sqlite3.Error:
            LOG.exception("booking_route_read_failed")
            return {"status": "error"}
        if row is None:
            return {"status": "pending"}
        route = {"status": row["status"]}
        if row["result_json"]:
            route.update(json.loads(row["result_json"]))
            if summary_only:
                route.pop("instructions", None)
        return route

    def current(self, draft, receipt):
        if receipt:
            return self.view(receipt, summary_only=True)
        if draft.status == "cancelled" or not (draft.pickup.ready and draft.dropoff.ready):
            return None
        key = preview_key(draft)
        if key is None:
            return {"status": "unavailable"}
        preview = self.previews.get(draft.draft_id)
        if preview and preview.key == key and preview.result:
            return {k: v for k, v in preview.result.items() if k != "instructions"}
        return {"status": "pending"}

    def discard_preview(self, draft_id):
        preview = self.previews.pop(draft_id, None)
        if preview and preview.task and not preview.task.done():
            preview.task.cancel()

    def update(self, draft, receipt, *, retry=False, action_id=None):
        draft_id = draft.draft_id
        key = preview_key(draft)
        preview = self.previews.get(draft_id)
        if preview and preview.key != key:
            self.discard_preview(draft_id)
            preview = None
        if receipt:
            if receipt.status == "cancelled":
                self.cancel(draft_id)
            else:
                self.kick(receipt, retry=retry, action_id=action_id)
        elif key and (not preview or retry and preview.result and preview.result["status"] == "error"):
            preview = self.previews[draft_id] = Preview(key)
            preview.task = asyncio.create_task(self.fetch_preview(draft_id, preview, action_id))

    async def request(self, origin, destination):
        async with asyncio.timeout(8):
            path = await self.maps.route_path(origin, destination, "car")
        return route_data(path)

    async def fetch_preview(self, draft_id, preview, action_id=None):
        with scope(self.events, draft_id, action_id):
            with measure("vietmap", "route_preview") as stats:
                await self._preview(draft_id, preview)
                if preview.result and preview.result["status"] == "error":
                    stats["status"] = "error"

    async def _preview(self, draft_id, preview):
        start, end = preview.key
        try:
            data = await self.request(f"{start[1]},{start[2]}", f"{end[1]},{end[2]}")
            preview.result = {"status": "ready", **data}
        except (MapError, TimeoutError):
            preview.result = {"status": "error"}
        if self.previews.get(draft_id) is preview and draft_id not in self.tasks:
            self.publish(draft_id)

    def kick(self, receipt, *, retry=False, action_id=None):
        if receipt is None or receipt.status == "cancelled" or not has_endpoints(receipt) or receipt.draft_id in self.tasks:
            return
        draft_id = receipt.draft_id
        try:
            with closing(self.store.connect()) as db, db:
                row = db.execute("SELECT status, action_id FROM booking_routes WHERE draft_id = ?",
                                 (draft_id,)).fetchone()
                if row is None:
                    db.execute("INSERT OR IGNORE INTO booking_routes(draft_id, status, action_id) VALUES (?, 'pending', ?)",
                               (draft_id, action_id))
                elif row["status"] == "error" and retry:
                    db.execute("UPDATE booking_routes SET status = 'pending', action_id = ? WHERE draft_id = ?",
                               (action_id, draft_id))
                elif row["status"] == "pending":
                    action_id = row["action_id"]
                else:
                    return
                preview = self.previews.get(draft_id)
                if preview and preview.result and preview.result["status"] == "ready":
                    data = {k: v for k, v in preview.result.items() if k != "status"}
                    db.execute("UPDATE booking_routes SET status='ready', result_json=? WHERE draft_id=?",
                               (json.dumps(data, ensure_ascii=False), draft_id))
                    self.previews.pop(draft_id)
                    if self.events:
                        self.events.record("route_finished", draft_id=draft_id, action_id=action_id,
                                           status="ready", source="cached_preview")
                    return
        except sqlite3.Error:
            LOG.exception("booking_route_schedule_failed")
            return
        preview = self.previews.pop(draft_id, None)
        task = asyncio.create_task(self.fetch(receipt, action_id, preview))
        self.tasks[draft_id] = task
        task.add_done_callback(lambda finished: self.finished(draft_id, finished))

    def cancel(self, draft_id):
        if task := self.tasks.get(draft_id):
            task.cancel()

    def finished(self, draft_id, task):
        if self.tasks.get(draft_id) is task:
            self.tasks.pop(draft_id)
        if not task.cancelled() and (error := task.exception()) is not None:
            LOG.error("booking_route_task_failed", exc_info=error)

    async def fetch(self, receipt, action_id, preview=None):
        with scope(self.events, receipt.draft_id, action_id):
            with measure("vietmap", "route_total"):
                await self._fetch(receipt, action_id, preview)

    async def _fetch(self, receipt, action_id, preview=None):
        draft_id = receipt.draft_id
        fields = {"draft_id": draft_id, "action_id": action_id, "confirmed_revision": receipt.confirmed_revision}
        started = perf_counter()
        if self.events:
            self.events.record("route_started", **fields)
        status, result, http_status = "error", None, None
        try:
            if preview:
                await preview.task
            if preview and preview.result and preview.result["status"] == "ready":
                result = {k: v for k, v in preview.result.items() if k != "status"}
            else:
                result = await self.request(f"{receipt.pickup_lat},{receipt.pickup_lng}",
                                            f"{receipt.dropoff_lat},{receipt.dropoff_lng}")
            status = "ready"
        except MapError as exc:
            http_status = exc.status
        except TimeoutError:
            LOG.warning("booking_route_timeout")
        elapsed_ms = round((perf_counter() - started) * 1000)
        try:
            with closing(self.store.connect()) as db, db:
                changed = db.execute(
                    "UPDATE booking_routes SET status = ?, result_json = ? WHERE draft_id = ? AND status = 'pending'",
                    (status, json.dumps(result, ensure_ascii=False) if result else None, draft_id),
                ).rowcount
        except sqlite3.Error:
            emit("storage_failed", operation="save_route")
            LOG.exception("booking_route_save_failed")
            return
        if self.events:
            self.events.record("route_finished", **fields, elapsed_ms=elapsed_ms, status=status, http_status=http_status)
        if changed:
            self.publish(draft_id)

    async def aclose(self):
        tasks = list(self.tasks.values()) + [item.task for item in self.previews.values() if item.task]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
