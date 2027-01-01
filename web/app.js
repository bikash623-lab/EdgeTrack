// Short way to find an element on the page
function el(id) {
    return document.getElementById(id);
}

// Change text only when it is different
function setText(id, text) {
    text = String(text);
    if (el(id).textContent !== text) el(id).textContent = text;
}

// ---------- 1. Status in the top bar ----------
// color is "good", "waiting" or "bad"
function showStatus(text, color) {
    setText("connection", text);
    el("connection").className = color;
}

// What to show for each status the server sends
var STATUS = {
    starting: ["Starting camera...", "waiting"],
    running: ["Live", "good"],
    stopped: ["Camera stopped", "bad"],
    error: ["Server error", "bad"]
};

// ---------- 2. Detection table ----------
function showDetections(detections) {
    var rows = el("rows");
    rows.textContent = ""; // clear the old rows

    detections.forEach(function (d) {
        var percent = Math.round(d.conf * 100) + "%";
        var row = rows.insertRow();
        if (d.cls.startsWith("defective")) row.className = "defect";

        row.insertCell().textContent = d.id === null ? "-" : d.id; // no track ID yet
        row.insertCell().textContent = d.cls.replaceAll("_", " ");

        var cell = row.insertCell();
        cell.textContent = percent;

        var bar = document.createElement("div");
        var fill = document.createElement("div");
        bar.className = "bar";
        fill.style.width = percent;
        bar.appendChild(fill);
        cell.appendChild(bar);
    });
}

// ---------- 3. Recently seen ----------
var MAX_RECENT = 20;     // how many objects the list keeps
var UPDATES_NEEDED = 5;  // about 1 second in view, so quick mistakes are skipped
var updatesSeen = {};    // object ID -> how many updates it has been in

function showRecent(detections) {
    detections.forEach(function (d) {
        if (d.id === null) return;
        updatesSeen[d.id] = (updatesSeen[d.id] || 0) + 1;
        if (updatesSeen[d.id] !== UPDATES_NEEDED) return; // too early, or already listed

        var item = document.createElement("li");
        var name = document.createElement("span");
        var time = document.createElement("time");
        if (d.cls.startsWith("defective")) item.className = "defect";
        name.textContent = d.id + "  " + d.cls.replaceAll("_", " ");
        time.textContent = new Date().toLocaleTimeString();
        item.append(name, time);

        el("recent").prepend(item); // newest first
        if (el("recent").children.length > MAX_RECENT) el("recent").lastChild.remove();
    });
}

// Start the list again when the count is reset, here or in another window
var lastResets = 0;

function clearRecent() {
    updatesSeen = {};
    el("recent").textContent = "";
}

el("reset").onclick = function () {
    clearRecent();
    el("reset").disabled = true;
    fetch("/reset", { method: "POST" }).catch(function () {}).then(function () {
        el("reset").disabled = false;
    });
};

// ---------- 4. Dashboard / Settings / Best crops tabs ----------
var currentTab = "dashboard";

function showTab(name) {
    ["dashboard", "settings", "gallery"].forEach(function (page) {
        el(page).hidden = page !== name;
        el("tab-" + page).setAttribute("aria-selected", String(page === name));
    });
    // One video for the first two pages: move it to the page that is open.
    // The gallery has no video, so stop the stream there (the server then stops drawing it).
    if (name === "gallery") {
        el("video").removeAttribute("src");
    } else {
        el(name + "-video").appendChild(el("video"));
        if (currentTab === "gallery") el("video").src = "/stream?" + Date.now();
    }
    currentTab = name;
    history.replaceState(null, "", name === "dashboard" ? location.pathname : "#" + name);
    if (name === "settings") loadSettings();
    if (name === "gallery") loadGallery();
}

el("tab-dashboard").onclick = function () { showTab("dashboard"); };
el("tab-settings").onclick = function () { showTab("settings"); };
el("tab-gallery").onclick = function () { showTab("gallery"); };

// ---------- 4b. Best crops (only servers that save crops have this page) ----------
var collapsedClasses = {};           // classes the user folded away
var galleryKey = null;            // null = nothing drawn yet (an empty list must still be drawn once)

function loadGallery() {
    fetch("/crops").then(function (reply) {
        if (!reply.ok) throw new Error("no gallery");
        return reply.json();
    }).then(function (data) {
        el("tab-gallery").hidden = false;
        setText("gallery-count", data.saved ? "(" + data.saved + " saved)" : "");
        var key = data.crops.map(function (c) { return c.url; }).join("|");
        if (key === galleryKey) return;               // nothing new: do not redraw
        galleryKey = key;
        var grid = el("crop-grid");
        grid.textContent = "";
        if (data.crops.length === 0) {
            var none = document.createElement("p");
            none.className = "hint";
            none.textContent = "Nothing saved yet. A picture is saved when an object leaves the view.";
            grid.appendChild(none);
        }

        // one section per class, the class with the most pictures first
        var groups = {};
        data.crops.forEach(function (c) { (groups[c.cls] = groups[c.cls] || []).push(c); });
        Object.keys(groups).sort(function (x, y) {
            return groups[y].length - groups[x].length || (x < y ? -1 : 1);
        }).forEach(function (cls) {
            var section = document.createElement("details");
            var heading = document.createElement("summary");
            var count = document.createElement("span");
            var cards = document.createElement("div");
            section.className = "crop-group";
            section.open = !collapsedClasses[cls];
            section.ontoggle = function () { collapsedClasses[cls] = !section.open; };   // remember it across refreshes
            heading.textContent = cls.replaceAll("_", " ");
            count.textContent = groups[cls].length;
            heading.appendChild(count);
            cards.className = "crop-group-grid";
            groups[cls].forEach(function (c) {
                var card = document.createElement("figure");
                var image = document.createElement("img");
                var caption = document.createElement("figcaption");
                var title = document.createElement("strong");
                var detail = document.createElement("span");
                image.src = c.url;
                image.loading = "lazy";
                image.alt = c.cls + " " + c.id;
                title.textContent = c.cls.replaceAll("_", " ") + " #" + c.id;
                detail.textContent = "sharpness " + Math.round(c.sharpness) + " | seen " + c.seen + " frames";
                caption.append(title, detail);
                card.append(image, caption);
                cards.appendChild(card);
            });
            section.append(heading, cards);
            grid.appendChild(section);
        });
    }).catch(function () {});                         // old server without /crops: the tab stays hidden
}

setInterval(function () { if (currentTab === "gallery") loadGallery(); }, 2000);
loadGallery();                                         // shows the tab if the server has the page

// ---------- 5. Settings ----------
var MODEL_NAMES = { coco: "Everyday objects", parcel: "Parcels" };
var settings = null;     // the settings shown on the page
var saveTimer = null;

function loadSettings() {
    fetch("/settings").then(function (reply) {
        return reply.json();
    }).then(function (data) {
        settings = data.settings;
        // Only offer models that are installed
        el("use").querySelectorAll("option").forEach(function (option) {
            option.hidden = option.value !== "all" && Object.keys(data.classes).length > 0
                && !(option.value in data.classes);
        });
        // Only one model installed: no model choice, no second confidence slider
        var modelCount = Object.keys(data.classes).length;
        el("model-card").hidden = modelCount > 0 && modelCount < 2;
        el("parcel-controls").hidden = modelCount > 0 && !("parcel" in data.classes);
        el("use").value = settings.use;
        ["coco", "parcel"].forEach(function (name) {
            el("conf-" + name).value = settings.conf[name];
        });
        el("iou").value = settings.iou;
        showValues();
        showClasses(data.classes);
    }).catch(function () {
        el("saved").textContent = "Could not load settings";
    });
}

function showValues() {
    ["conf-coco", "conf-parcel", "iou"].forEach(function (id) {
        el(id + "-value").textContent = Number(el(id).value).toFixed(2);
    });
}

function showClasses(classes) {
    var box = el("classes");
    if (Object.keys(classes).length === 0) return; // models not loaded yet
    box.textContent = "";

    Object.keys(classes).forEach(function (model) {
        var group = document.createElement("fieldset");
        group.className = "class-group";
        group.dataset.model = model;

        var title = document.createElement("legend");
        title.className = "group-title";
        title.textContent = MODEL_NAMES[model] || model;
        [["All", true], ["None", false]].forEach(function (pair) {
            var button = document.createElement("button");
            button.type = "button";
            button.textContent = pair[0];
            button.onclick = function () { tickAll(group, pair[1]); };
            title.appendChild(button);
        });
        group.appendChild(title);

        var list = document.createElement("div");
        list.className = "class-list";
        classes[model].forEach(function (name) {
            var label = document.createElement("label");
            var tick = document.createElement("input");
            tick.type = "checkbox";
            tick.value = name;
            tick.checked = !settings.ignore.includes(name);
            tick.onchange = settingsChanged;
            label.append(tick, name.replaceAll("_", " "));
            list.appendChild(label);
        });
        group.appendChild(list);
        box.appendChild(group);
    });
}

function tickAll(group, checked) {
    group.querySelectorAll("input").forEach(function (tick) { tick.checked = checked; });
    settingsChanged();
}

// Wait until the user stops moving a slider, then save once
function settingsChanged() {
    showValues();
    el("saved").textContent = "Saving...";
    clearTimeout(saveTimer);
    saveTimer = setTimeout(saveSettings, 300);
}

function saveSettings() {
    var ignore = [];
    el("classes").querySelectorAll("input:not(:checked)").forEach(function (tick) {
        ignore.push(tick.value);
    });
    var wanted = {
        use: el("use").value,
        conf: { coco: Number(el("conf-coco").value), parcel: Number(el("conf-parcel").value) },
        iou: Number(el("iou").value),
        ignore: ignore
    };
    fetch("/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(wanted)
    }).then(function (reply) {
        el("saved").textContent = reply.ok ? "Saved" : "Could not save";
    }).catch(function () {
        el("saved").textContent = "Could not save";
    });
}

["use", "conf-coco", "conf-parcel", "iou"].forEach(function (id) {
    el(id).addEventListener("input", settingsChanged);
});

// ---------- 6. Live connection to the server ----------
var lostConnection = false;

function connect() {
    var protocol = location.protocol === "https:" ? "wss://" : "ws://";
    var socket = new WebSocket(protocol + location.host + "/ws");

    socket.onopen = function () {
        clearRecent(); // a restarted server counts IDs from 1 again
        if (lostConnection) {
            el("video").src = "/stream?" + Date.now(); // start the video again
            lostConnection = false;
        }
    };

    // Every time the server sends numbers, update the page
    socket.onmessage = function (event) {
        var stats = JSON.parse(event.data); // text -> usable data
        var status = STATUS[stats.status] || [stats.status, "waiting"];
        var running = stats.status === "running";

        showStatus(status[0], status[1]);
        var names = (stats.models || []).map(function (m) { return MODEL_NAMES[m] || m; });
        setText("preview-info", running
            ? names.join(" + ") + " | In view: " + stats.tracked_now + " | " + stats.fps + " FPS"
            : status[0]);
        // The class list arrives once the models have loaded
        if (running && !el("settings").hidden && el("classes").querySelector("p")) loadSettings();

        setText("now", running ? stats.tracked_now : "-");
        if (stats.resets !== lastResets) clearRecent(); // the count was reset
        lastResets = stats.resets;
        setText("total", stats.total_unique);
        setText("fps", running ? stats.fps : "-");
        setText("ms", running ? Math.round(stats.infer_ms) : "-");
        showDetections(running ? stats.detections : []);
        if (running) showRecent(stats.detections);
    };

    // If the connection drops, say so and try again after 2 seconds
    socket.onclose = function () {
        lostConnection = true;
        showStatus("Disconnected, trying again...", "bad");
        ["now", "fps", "ms"].forEach(function (id) { setText(id, "-"); });
        showDetections([]);
        setTimeout(connect, 2000);
    };
}

connect();
if (location.hash === "#settings") showTab("settings");
if (location.hash === "#gallery") showTab("gallery");