/* ============================================================
   TravelAI — Leaflet itinerary map view
   ============================================================ */
(function () {
  "use strict";

  var DAY_COLORS = [
    "#0d9488", // teal (accent)
    "#0891b2", // cyan
    "#7c3aed", // violet
    "#d97706", // amber
    "#e11d48", // rose
    "#2563eb", // blue
    "#16a34a"  // green
  ];

  var CATEGORY_LABELS = {
    sight: "Sight",
    food: "Food",
    hotel: "Stay",
    transit: "Transit",
    activity: "Activity",
    other: "Stop"
  };

  function el(tag, cls, text) {
    var node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = text;
    return node;
  }

  function colorForDay(day) {
    var idx = Math.max(0, (Number(day) || 1) - 1) % DAY_COLORS.length;
    return DAY_COLORS[idx];
  }

  function validPoints(points) {
    if (!Array.isArray(points)) return [];
    return points.filter(function (p) {
      return p &&
        typeof p.lat === "number" && isFinite(p.lat) &&
        typeof p.lng === "number" && isFinite(p.lng);
    });
  }

  function buildPopupNode(pt) {
    var box = el("div", "map-popup");
    var meta = el(
      "div",
      "map-popup-meta",
      "Day " + (pt.day || 1) + " · " + (CATEGORY_LABELS[pt.category] || "Stop")
    );
    meta.style.color = colorForDay(pt.day);
    box.appendChild(meta);
    box.appendChild(el("strong", "map-popup-title", pt.name || "Stop"));
    if (pt.display_name && pt.display_name !== pt.name) {
      box.appendChild(el("div", "map-popup-addr", pt.display_name));
    }
    return box;
  }

  function renderMap(container, rawPoints) {
    container.innerHTML = "";

    var points = validPoints(rawPoints);
    if (!points.length) {
      var empty = el("div", "map-empty");
      empty.appendChild(el("strong", null, "No map stops available"));
      empty.appendChild(
        el(
          "p",
          null,
          "No geocodable stops were returned for this itinerary. Try asking for specific landmarks, neighborhoods, or hotels."
        )
      );
      container.appendChild(empty);
      return {
        invalidateSize: function () {},
        destroy: function () {}
      };
    }

    if (typeof window.L === "undefined") {
      var missing = el("div", "map-empty");
      missing.appendChild(el("strong", null, "Map library unavailable"));
      missing.appendChild(el("p", null, "Leaflet failed to load from CDN."));
      container.appendChild(missing);
      return {
        invalidateSize: function () {},
        destroy: function () {}
      };
    }

    var L = window.L;

    /* Collect distinct days for the day filter bar */
    var days = [];
    points.forEach(function (pt) {
      var d = Number(pt.day) || 1;
      if (days.indexOf(d) === -1) days.push(d);
    });
    days.sort(function (a, b) { return a - b; });

    var toolbar = el("div", "map-toolbar");
    var dayPills = el("div", "map-day-pills");
    toolbar.appendChild(dayPills);
    toolbar.appendChild(
      el("span", "map-count", points.length + (points.length === 1 ? " stop" : " stops"))
    );
    container.appendChild(toolbar);

    var canvas = el("div", "map-canvas");
    container.appendChild(canvas);

    var stopList = el("div", "map-stops-list");
    container.appendChild(stopList);

    var map = L.map(canvas, { scrollWheelZoom: false });
    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 19,
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">OpenStreetMap</a> contributors'
    }).addTo(map);

    var entries = points.map(function (pt, idx) {
      var color = colorForDay(pt.day);
      var icon = L.divIcon({
        className: "map-pin-wrap",
        html: '<span class="map-pin" style="background:' + color + '">' + (idx + 1) + "</span>",
        iconSize: [28, 28],
        iconAnchor: [14, 14],
        popupAnchor: [0, -14]
      });

      var marker = L.marker([pt.lat, pt.lng], { icon: icon });
      marker.bindPopup(buildPopupNode(pt));
      marker.addTo(map);

      var chip = el("button", "map-stop-chip");
      chip.type = "button";
      var dot = el("span", "map-stop-dot");
      dot.style.background = color;
      chip.appendChild(dot);
      chip.appendChild(el("span", "map-stop-day", "D" + (pt.day || 1)));
      chip.appendChild(el("span", "map-stop-name", pt.name));
      chip.addEventListener("click", function () {
        if (!map.hasLayer(marker)) {
          selectDay(null);
        }
        map.setView([pt.lat, pt.lng], Math.max(map.getZoom(), 14), { animate: true });
        marker.openPopup();
      });
      stopList.appendChild(chip);

      return { point: pt, marker: marker, chip: chip, day: Number(pt.day) || 1 };
    });

    /* Draw subtle route polylines connecting stops within each day */
    var routesByDay = {};
    days.forEach(function (d) {
      var dayCoords = entries
        .filter(function (e) { return e.day === d; })
        .map(function (e) { return [e.point.lat, e.point.lng]; });
      if (dayCoords.length >= 2) {
        routesByDay[d] = L.polyline(dayCoords, {
          color: colorForDay(d),
          weight: 2.5,
          opacity: 0.72,
          dashArray: "5, 6"
        }).addTo(map);
      }
    });

    function fitEntries(visible) {
      if (!visible.length) return;
      if (visible.length === 1) {
        var only = visible[0].point;
        map.setView([only.lat, only.lng], 14);
        return;
      }
      var bounds = L.latLngBounds(visible.map(function (e) {
        return [e.point.lat, e.point.lng];
      }));
      map.fitBounds(bounds, { padding: [36, 36], maxZoom: 15 });
    }

    var pillButtons = [];
    function selectDay(targetDay) {
      pillButtons.forEach(function (item) {
        item.btn.classList.toggle("is-active", item.day === targetDay);
      });

      Object.keys(routesByDay).forEach(function (dKey) {
        var dNum = Number(dKey);
        var line = routesByDay[dKey];
        var showLine = targetDay === null || dNum === targetDay;
        if (showLine && !map.hasLayer(line)) line.addTo(map);
        if (!showLine && map.hasLayer(line)) map.removeLayer(line);
      });

      var visible = [];
      entries.forEach(function (entry) {
        var show = targetDay === null || entry.day === targetDay;
        if (show) {
          if (!map.hasLayer(entry.marker)) entry.marker.addTo(map);
          entry.chip.hidden = false;
          visible.push(entry);
        } else {
          if (map.hasLayer(entry.marker)) map.removeLayer(entry.marker);
          entry.chip.hidden = true;
        }
      });

      fitEntries(visible);
    }

    if (days.length > 1) {
      var allBtn = el("button", "map-day-pill is-active", "All days");
      allBtn.type = "button";
      allBtn.addEventListener("click", function () { selectDay(null); });
      dayPills.appendChild(allBtn);
      pillButtons.push({ day: null, btn: allBtn });

      days.forEach(function (d) {
        var btn = el("button", "map-day-pill", "Day " + d);
        btn.type = "button";
        btn.addEventListener("click", function () { selectDay(d); });
        dayPills.appendChild(btn);
        pillButtons.push({ day: d, btn: btn });
      });
    } else {
      dayPills.appendChild(el("span", "map-day-label", "Day " + days[0] + " stops"));
    }

    fitEntries(entries);

    return {
      invalidateSize: function () {
        map.invalidateSize();
        fitEntries(entries.filter(function (e) { return map.hasLayer(e.marker); }));
      },
      destroy: function () {
        map.remove();
      }
    };
  }

  window.TravelMap = {
    render: renderMap
  };
})();
