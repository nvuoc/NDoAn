const HANOI = [105.8542, 21.0285];
const SDK = "https://unpkg.com/@vietmap/vietmap-gl-js@6.0.1/dist/vietmap-gl";
const MAP_STYLE = "https://maps.vietmap.vn/maps/styles/tm/style.json";
const ROUTE_SOURCE = "booking-route";
const animationDuration = () => matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : 500;

function routeFeature(coordinates) {
  return { type: "FeatureCollection", features: coordinates.length ? [{
    type: "Feature", properties: {}, geometry: { type: "LineString", coordinates },
  }] : [] };
}

function loadSdk() {
  const css = document.createElement("link");
  css.rel = "stylesheet";
  css.href = `${SDK}.css`;
  document.head.append(css);
  return new Promise((resolve, reject) => {
    const script = document.createElement("script");
    const timer = setTimeout(reject, 10000);
    script.src = `${SDK}.js`;
    script.onload = () => { clearTimeout(timer); resolve(window.vietmapgl); };
    script.onerror = () => { clearTimeout(timer); reject(); };
    document.head.append(script);
  });
}

export class BookingMap {
  constructor(report = () => {}) {
    this.placeholder = document.querySelector("#map-placeholder");
    this.status = document.querySelector("#map-status");
    this.label = document.querySelector("#map-label");
    this.vehicles = document.querySelector("#vehicles");
    this.markers = [];
    this.report = report;
    this.reportedIssues = new Set();
  }

  async init(key) {
    if (!key) {
      this.status.textContent = "Chưa cấu hình bản đồ. Bạn vẫn có thể chọn địa điểm bằng giọng nói.";
      this.reportIssue("map_config_failed");
      return;
    }
    try {
      this.sdk = await loadSdk();
      this.map = new this.sdk.Map({ container: "map", style: `${MAP_STYLE}?apikey=${encodeURIComponent(key)}`,
        center: HANOI, zoom: 12, maxZoom: 19, attributionControl: false });
      this.map.on("load", () => {
        this.map.addSource(ROUTE_SOURCE, { type: "geojson", data: routeFeature([]) });
        for (const [id, color, width] of [["route-outline", "#fffefa", 8], ["route-line", "#146bc1", 5]]) {
          this.map.addLayer({ id, type: "line", source: ROUTE_SOURCE,
            layout: { "line-join": "round", "line-cap": "round" },
            paint: { "line-color": color, "line-width": width } });
        }
        this.ready = true;
        this.placeholder.hidden = true;
        this.refresh(true);
        const observer = new ResizeObserver(() => {
          this.map.resize();
          if (!this.manualZoom) this.frame(0);
        });
        observer.observe(document.querySelector(".map-panel"));
      });
      this.map.on("error", () => {
        if (this.ready) this.reportIssue("map_tile_failed");
        else this.unavailable("map_tile_failed");
      });
      setTimeout(() => { if (!this.ready) this.unavailable("map_tile_failed"); }, 12000);
    } catch {
      this.unavailable("map_init_failed");
    }
  }

  reportIssue(code) {
    if (this.reportedIssues.has(code)) return;
    this.reportedIssues.add(code);
    this.report(code);
  }

  unavailable(code) {
    this.status.textContent = "Bản đồ nền chưa tải được. Bạn vẫn có thể chọn địa điểm bằng giọng nói.";
    this.placeholder.hidden = false;
    this.reportIssue(code);
  }

  update(state) {
    this.state = state;
    const focus = state[state.map_focus];
    let label = "Địa điểm đặt xe · Việt Nam";
    if (state.route?.status === "ready") label = "Lộ trình VietMap";
    else if (!focus?.resolved && focus?.reference) label = focus.reference.full_label;
    else if (!focus?.resolved && focus?.area_hint) label = focus.area_hint.full_label;
    else if (state.pickup.resolved && state.dropoff.resolved) label = "Điểm đón và điểm đến";
    else if (state.pickup.resolved || state.dropoff.resolved) label = "Địa điểm đã chọn";
    this.label.textContent = label;
    this.refresh();
  }

  refresh(force = false) {
    if (!this.ready || !this.state) return;
    const { pickup, dropoff, map_focus: focus } = this.state;
    const slot = this.state[focus];
    const points = [];
    if (pickup.resolved) points.push(["pickup", "Đón", pickup.resolved, pickup.quality]);
    if (dropoff.resolved) points.push(["dropoff", "Đến", dropoff.resolved, dropoff.quality]);
    if (slot?.proposal) points.push(["proposal", "Đề xuất, chưa xác nhận", slot.proposal]);
    if (!slot?.resolved && slot?.reference) points.push(["reference", "Mốc", slot.reference]);
    else if (!slot?.resolved && slot?.area_hint) points.push(["area", "Khu vực", slot.area_hint]);
    const route = this.state.route;
    const coordinates = route?.status === "ready" && route.coordinates?.length > 1 ? route.coordinates : [];
    const routeSignature = JSON.stringify(coordinates);
    const routeChanged = force || routeSignature !== this.routeSignature;
    if (routeChanged) {
      this.map.getSource(ROUTE_SOURCE).setData(routeFeature(coordinates));
      this.routeCoordinates = coordinates;
      this.routeSignature = routeSignature;
    }
    const geometry = JSON.stringify(points.map(([role, , point]) => [role, point.lng, point.lat]));
    const geometryChanged = routeChanged || this.geometry !== geometry;
    this.geometry = geometry;
    const signature = JSON.stringify(points);
    const vehiclesChanged = this.vehiclesHidden !== this.vehicles.hidden;
    this.vehiclesHidden = this.vehicles.hidden;
    if (geometryChanged) this.manualZoom = false;
    if (geometryChanged || (vehiclesChanged && !this.manualZoom)) {
      this.points = points;
      this.frame();
    }
    if (!force && signature === this.signature) return;
    this.signature = signature;
    this.points = points;
    this.markers.forEach(marker => marker.remove());
    this.markers = points.map(([role, title, point, quality], index) => {
      const marker = document.createElement("div");
      marker.className = "map-pin";
      marker.dataset.role = role;
      marker.textContent = quality === "approximate" ? `${title} gần đúng` : title;
      marker.title = point.full_label;
      const same = points.some(([, , other], position) => position !== index && other.lat === point.lat && other.lng === point.lng);
      return new this.sdk.Marker({ element: marker, anchor: "bottom", offset: same ? [index ? 27 : -27, 0] : [0, 0] })
        .setLngLat([point.lng, point.lat]).addTo(this.map);
    });
  }

  zoomBy(amount) {
    if (!this.ready) return "unavailable";
    this.map.stop();
    const current = this.map.getZoom();
    const zoom = Math.min(this.map.getMaxZoom(), Math.max(this.map.getMinZoom(), current + amount));
    if (Math.abs(zoom - current) < 0.001) return "limit";
    this.manualZoom = true;
    this.map.jumpTo({ zoom });
    return "applied";
  }

  frame(duration = animationDuration()) {
    if (!this.ready) return;
    const points = this.points || [];
    const focus = points.find(([role]) => role === "reference" || role === "area");
    const mapSize = this.map.getContainer().getBoundingClientRect();
    const narrow = matchMedia("(max-width: 760px)").matches;
    const padding = { top: 70, bottom: 66, left: 54, right: 54 };
    if (!this.vehicles.hidden) {
      if (narrow) padding.bottom = Math.min(this.vehicles.offsetHeight + 44, mapSize.height - 120);
      else padding.right = Math.min(this.vehicles.offsetWidth + 44, mapSize.width - 120);
    }
    if (this.routeCoordinates?.length || (points.length === 2 && !focus)) {
      const bounds = new this.sdk.LngLatBounds();
      points.forEach(([, , point]) => bounds.extend([point.lng, point.lat]));
      for (const coordinate of this.routeCoordinates || []) bounds.extend(coordinate);
      this.map.fitBounds(bounds, { padding, duration, maxZoom: 16 });
      return;
    }
    const point = (focus || points[0])?.[2];
    this.map.easeTo({ center: point ? [point.lng, point.lat] : HANOI,
      zoom: point ? focus?.[0] === "area" ? 13.6 : 16 : 12, duration, padding });
  }
}
