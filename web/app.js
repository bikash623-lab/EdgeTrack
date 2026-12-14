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

// ---------- 4. Live connection to the server ----------
var lostConnection = false;

function connect() {
    var protocol = location.protocol === "https:" ? "wss://" : "ws://";
    var socket = new WebSocket(protocol + location.host + "/ws");

    socket.onopen = function () {
        updatesSeen = {}; // a restarted server counts IDs from 1 again
        el("recent").textContent = "";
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
        setText("now", running ? stats.tracked_now : "-");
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