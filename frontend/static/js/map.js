/* ============================================================
   TravelAI — Leaflet itinerary map view
   ============================================================ */
(function () {
  "use strict";

  var FALLBACK_DAY_COLORS = [
    "#D7263D", // line-1
    "#F2A900", // line-2
    "#1B998B", // line-3
    "#2E5EAA", // line-4
    "#8E44AD", // line-5
    "#E36414"  // line-6
  ];

  function readDayColors() {
    var cs = window.getComputedStyle ? getComputedStyle(document.documentElement) : null;
    var cols = [];
    for (var i = 1; i <= 6; i++) {
      var val = cs ? cs.getPropertyValue("--line-" + i).trim() : "";
      cols.push(val || FALLBACK_DAY_COLORS[i - 1]);
    }
    return cols;
  }

  var DAY_COLORS = readDayColors();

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

  function contrastTextFor(hexOrRgb) {
    var s = String(hexOrRgb || "").trim();
    var r = 0, g = 0, b = 0;
    if (s.charAt(0) === "#" && (s.length === 7 || s.length === 4)) {
      if (s.length === 4) {
        r = parseInt(s[1] + s[1], 16);
        g = parseInt(s[2] + s[2], 16);
        b = parseInt(s[3] + s[3], 16);
      } else {
        r = parseInt(s.slice(1, 3), 16);
        g = parseInt(s.slice(3, 5), 16);
        b = parseInt(s.slice(5, 7), 16);
      }
    } else {
      var m = s.match(/(\d+),\s*(\d+),\s*(\d+)/);
      if (m) {
        r = parseInt(m[1], 10);
        g = parseInt(m[2], 10);
        b = parseInt(m[3], 10);
      }
    }
    function lin(c) {
      var v = c / 255;
      return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
    }
    var lum = 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b);
    return lum > 0.179 ? "#16232B" : "#ffffff";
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
      "Day " + (pt.day || 1) + ", " + (CATEGORY_LABELS[pt.category] || "Stop")
    );
    var dot = el("span", "map-popup-dot");
    dot.style.background = colorForDay(pt.day);
    meta.insertBefore(dot, meta.firstChild);
    box.appendChild(meta);
    box.appendChild(el("strong", "map-popup-title", pt.name || "Stop"));
    if (pt.display_name && pt.display_name !== pt.name) {
      box.appendChild(el("div", "map-popup-addr", pt.display_name));
    }
    return box;
  }

  function renderEmptyState(container, title, body) {
    container.innerHTML = "";
    var empty = el("div", "map-empty");
    empty.appendChild(el("strong", null, title));
    empty.appendChild(el("p", null, body));
    container.appendChild(empty);
  }

  var LEAFLET_CSS = "https://unpkg.com/leaflet@1.9.4/dist/leaflet.css";
  var LEAFLET_CSS_HASH = "sha256-p4NxAoJBhIIN+hmNHrzRCf9tD/miZyoHS5obTRR9BMY=";
  var LEAFLET_JS  = "https://unpkg.com/leaflet@1.9.4/dist/leaflet.js";
  var LEAFLET_JS_HASH = "sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo=";

  var leafletPromise = null;

  function ensureLeafletLoaded() {
    if (typeof window.L !== "undefined") {
      return Promise.resolve(window.L);
    }
    if (leafletPromise) return leafletPromise;

    leafletPromise = new Promise(function (resolve, reject) {
      if (!document.querySelector('link[data-leaflet-css]')) {
        var link = document.createElement("link");
        link.rel = "stylesheet";
        link.href = LEAFLET_CSS;
        link.integrity = LEAFLET_CSS_HASH;
        link.crossOrigin = "";
        link.setAttribute("data-leaflet-css", "1");
        document.head.appendChild(link);
      }

      var existingScript = document.querySelector('script[data-leaflet-js]');
      if (existingScript) {
        existingScript.addEventListener("load", function () { resolve(window.L); });
        existingScript.addEventListener("error", function () { reject(new Error("Leaflet failed to load")); });
        return;
      }

      var script = document.createElement("script");
      script.src = LEAFLET_JS;
      script.integrity = LEAFLET_JS_HASH;
      script.crossOrigin = "";
      script.async = true;
      script.setAttribute("data-leaflet-js", "1");
      script.addEventListener("load", function () {
        if (window.L) resolve(window.L);
        else reject(new Error("Leaflet loaded without global L"));
      });
      script.addEventListener("error", function () {
        leafletPromise = null;
        reject(new Error("Could not load map library"));
      });
      document.head.appendChild(script);
    });

    return leafletPromise;
  }

  function renderMap(container, rawPoints, opts) {
    container.innerHTML = "";
    opts = opts || {};
    DAY_COLORS = readDayColors();

    var points = validPoints(rawPoints);
    var pendingStops = Array.isArray(opts.pendingStops) ? opts.pendingStops.slice() : [];
    var geocodeFn = typeof opts.geocodeFn === "function" ? opts.geocodeFn : null;
    var onResolved = typeof opts.onResolved === "function" ? opts.onResolved : null;
    var canLazyGeocode = Boolean(geocodeFn && pendingStops.length);

    if (!points.length && !canLazyGeocode) {
      renderEmptyState(
        container,
        "No map stops listed",
        "This itinerary did not name specific venues to plot. Ask in a follow-up to include landmark, hotel, or neighbourhood names."
      );
      return {
        invalidateSize: function () {},
        getPoints: function () { return points.slice(); },
        destroy: function () {}
      };
    }

    var destroyed = false;
    var map = null;
    var entries = [];
    var toolbar = el("div", "map-toolbar");
    var dayPills = el("div", "map-day-pills");
    var countLabel = el("span", "map-count", "Loading map...");
    toolbar.appendChild(dayPills);
    toolbar.appendChild(countLabel);
    container.appendChild(toolbar);

    var canvas = el("div", "map-canvas");
    container.appendChild(canvas);

    var stopList = el("div", "map-stops-list");
    container.appendChild(stopList);

    function mountWithLeaflet(L) {
      if (destroyed) return;
      var routesByDay = {};
      var pillButtons = [];
      var activeDay = null;
      var seenDays = [];

      map = L.map(canvas, { scrollWheelZoom: false });
      L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
        maxZoom: 19,
        attribution: '&copy; <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">OpenStreetMap</a> contributors'
      }).addTo(map);
      if (!points.length) {
        map.setView([20, 0], 2);
      }

    function haversineKm(aLat, aLng, bLat, bLng) {
      var R = 6371;
      var toRad = Math.PI / 180;
      var dLat = (bLat - aLat) * toRad;
      var dLng = (bLng - aLng) * toRad;
      var s = Math.sin(dLat / 2) * Math.sin(dLat / 2) +
        Math.cos(aLat * toRad) * Math.cos(bLat * toRad) *
        Math.sin(dLng / 2) * Math.sin(dLng / 2);
      return 2 * R * Math.atan2(Math.sqrt(s), Math.sqrt(1 - s));
    }

    function routeDistanceKm() {
      var total = 0;
      seenDays.forEach(function (d) {
        if (activeDay !== null && d !== activeDay) return;
        var dayEntries = entries.filter(function (e) { return e.day === d; });
        for (var i = 1; i < dayEntries.length; i++) {
          total += haversineKm(
            dayEntries[i - 1].point.lat,
            dayEntries[i - 1].point.lng,
            dayEntries[i].point.lat,
            dayEntries[i].point.lng
          );
        }
      });
      return total;
    }

    function updateCountText(donePending, totalPending) {
      var n = entries.length;
      var km = routeDistanceKm();
      var base = n + (n === 1 ? " stop" : " stops") + (km >= 0.2 ? ", ~" + km.toFixed(1) + " km route" : "");
      if (totalPending > 0 && donePending < totalPending) {
        countLabel.textContent = base + ", locating " + donePending + " of " + totalPending + "...";
        countLabel.classList.add("is-loading");
      } else {
        countLabel.textContent = base;
        countLabel.classList.remove("is-loading");
      }
    }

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

    function rebuildDayPills() {
      dayPills.innerHTML = "";
      pillButtons = [];
      if (!seenDays.length) return;

      if (seenDays.length > 1) {
        var allBtn = el("button", "map-day-pill" + (activeDay === null ? " is-active" : ""), "All days");
        allBtn.type = "button";
        allBtn.addEventListener("click", function () { selectDay(null); });
        dayPills.appendChild(allBtn);
        pillButtons.push({ day: null, btn: allBtn });

        seenDays.forEach(function (d) {
          var btn = el("button", "map-day-pill" + (activeDay === d ? " is-active" : ""), "Day " + d);
          btn.type = "button";
          btn.addEventListener("click", function () { selectDay(d); });
          dayPills.appendChild(btn);
          pillButtons.push({ day: d, btn: btn });
        });
      } else {
        dayPills.appendChild(el("span", "map-day-label", "Day " + seenDays[0] + " stops"));
      }
    }

    function refreshDayPolyline(d) {
      var dayCoords = entries
        .filter(function (e) { return e.day === d; })
        .map(function (e) { return [e.point.lat, e.point.lng]; });
      if (routesByDay[d]) {
        if (map.hasLayer(routesByDay[d])) map.removeLayer(routesByDay[d]);
        delete routesByDay[d];
      }
      if (dayCoords.length >= 2) {
        var line = L.polyline(dayCoords, {
          color: colorForDay(d),
          weight: 4,
          opacity: 0.9,
          lineCap: "round",
          lineJoin: "round"
        });
        if (activeDay === null || activeDay === d) {
          line.addTo(map);
        }
        routesByDay[d] = line;
      }
    }

    function selectDay(targetDay) {
      activeDay = targetDay;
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
          entry.row.hidden = false;
          visible.push(entry);
        } else {
          if (map.hasLayer(entry.marker)) map.removeLayer(entry.marker);
          entry.row.hidden = true;
        }
      });

      fitEntries(visible);
    }

    function setHighlighted(targetEntry, on) {
      entries.forEach(function (e) {
        var active = on && e === targetEntry;
        e.row.classList.toggle("is-highlighted", active);
        var mEl = e.marker && e.marker.getElement ? e.marker.getElement() : null;
        if (mEl) {
          var pin = mEl.querySelector(".map-pin");
          if (pin) pin.classList.toggle("is-highlighted", active);
        }
        if (e.marker && e.marker.setZIndexOffset) {
          e.marker.setZIndexOffset(active ? 800 : 0);
        }
      });
    }

    function addPoint(pt, shouldFit) {
      if (destroyed) return;
      var dayNum = Number(pt.day) || 1;
      var idx = entries.length;
      var color = colorForDay(dayNum);

      var pinFg = contrastTextFor(color);
      var icon = L.divIcon({
        className: "map-pin-wrap",
        html: '<span class="map-pin" style="background:' + color + ";color:" + pinFg + '">' + (idx + 1) + "</span>",
        iconSize: [24, 24],
        iconAnchor: [12, 12],
        popupAnchor: [0, -12]
      });

      var marker = L.marker([pt.lat, pt.lng], { icon: icon });
      marker.bindPopup(buildPopupNode(pt));
      if (activeDay === null || activeDay === dayNum) {
        marker.addTo(map);
      }

      var row = el("div", "map-stop-row");
      row.hidden = !(activeDay === null || activeDay === dayNum);

      var chip = el("button", "map-stop-chip");
      chip.type = "button";
      var dot = el("span", "map-stop-dot");
      dot.style.background = color;
      chip.appendChild(dot);
      chip.appendChild(el("span", "map-stop-day", "Day " + dayNum));
      chip.appendChild(el("span", "map-stop-name", pt.name));
      row.appendChild(chip);

      var gmaps = el("a", "map-stop-gmaps", "Google Maps");
      gmaps.href = "https://www.google.com/maps/search/?api=1&query=" + encodeURIComponent(pt.lat + "," + pt.lng);
      gmaps.target = "_blank";
      gmaps.rel = "noopener";
      gmaps.setAttribute("aria-label", "Open " + (pt.name || "stop") + " in Google Maps");
      row.appendChild(gmaps);

      stopList.appendChild(row);

      var entry = { point: pt, marker: marker, row: row, chip: chip, day: dayNum };
      entries.push(entry);

      chip.addEventListener("mouseenter", function () { setHighlighted(entry, true); });
      chip.addEventListener("mouseleave", function () { setHighlighted(entry, false); });
      chip.addEventListener("focus", function () { setHighlighted(entry, true); });
      chip.addEventListener("blur", function () { setHighlighted(entry, false); });
      chip.addEventListener("click", function () {
        if (!map.hasLayer(marker)) {
          selectDay(null);
        }
        setHighlighted(entry, true);
        map.setView([pt.lat, pt.lng], Math.max(map.getZoom(), 14), { animate: true });
        marker.openPopup();
      });

      marker.on("click", function () {
        setHighlighted(entry, true);
        if (row.scrollIntoView) {
          row.scrollIntoView({ behavior: "smooth", block: "nearest" });
        }
      });

      if (seenDays.indexOf(dayNum) === -1) {
        seenDays.push(dayNum);
        seenDays.sort(function (a, b) { return a - b; });
        rebuildDayPills();
      }
      refreshDayPolyline(dayNum);

      if (shouldFit) {
        fitEntries(entries.filter(function (e) { return map.hasLayer(e.marker); }));
      }
    }

    points.forEach(function (pt) {
      addPoint(pt, false);
    });
    if (entries.length) {
      fitEntries(entries);
    }

    var totalPending = canLazyGeocode ? pendingStops.length : 0;
    updateCountText(0, totalPending);

    if (canLazyGeocode) {
      var donePending = 0;
      var chain = Promise.resolve();
      pendingStops.forEach(function (stop) {
        chain = chain.then(function () {
          if (destroyed) return;
          return geocodeFn(stop)
            .then(function (resolved) {
              if (destroyed) return;
              donePending += 1;
              if (resolved && typeof resolved.lat === "number" && typeof resolved.lng === "number") {
                addPoint(resolved, true);
                if (onResolved) onResolved(resolved, stop);
              }
              updateCountText(donePending, totalPending);
            })
            .catch(function () {
              if (destroyed) return;
              donePending += 1;
              updateCountText(donePending, totalPending);
            });
        });
      });

      chain.then(function () {
        if (destroyed) return;
        updateCountText(totalPending, totalPending);
        if (!entries.length) {
          map.remove();
          renderEmptyState(
            container,
            "No map stops listed",
            "Could not find coordinates for these stop names. Try adding clearer street or neighbourhood names in a follow-up."
          );
        }
      });
    }

    }

    ensureLeafletLoaded()
      .then(mountWithLeaflet)
      .catch(function () {
        if (destroyed) return;
        renderEmptyState(
          container,
          "Map library unavailable",
          "Could not load the interactive map script. Check your connection and click the Map tab again."
        );
      });

    return {
      invalidateSize: function () {
        if (destroyed || !map) return;
        map.invalidateSize();
        var visibleEntries = entries.filter(function (e) { return map.hasLayer(e.marker); });
        if (visibleEntries.length === 1) {
          map.setView([visibleEntries[0].point.lat, visibleEntries[0].point.lng], 14);
        } else if (visibleEntries.length > 1 && window.L) {
          var bounds = window.L.latLngBounds(visibleEntries.map(function (e) {
            return [e.point.lat, e.point.lng];
          }));
          map.fitBounds(bounds, { padding: [36, 36], maxZoom: 15 });
        }
      },
      getPoints: function () {
        return entries.length ? entries.map(function (e) { return e.point; }) : points.slice();
      },
      destroy: function () {
        destroyed = true;
        if (map) map.remove();
      }
    };
  }

  window.TravelMap = {
    render: renderMap
  };
})();
