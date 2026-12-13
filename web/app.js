// 1. Open a live connection to the server
var socket = new WebSocket("ws://" + location.host + "/ws");

// 2. When the connection opens, says so
socket.onopen = function() {
    document.getElementById("connection").textContent = "live";
} 

// 3. Every time the server sends numbers, update the page
socket.onmessage - function (event) {
    var stats = JSON.parse(event.data); // text -> usable data

    document.getElementById("fps").textContent = stats.fps;
    document.getElementById("ms").textContent = stats.infer_ms;
    document.getElementById("now").textContent = stats.tracked_now;
    document.getElementById("total").textContent = stats.total_unique;


    // Build one table row for each detection

    var html = "";
    for (var i = 0; i < stats.detections.length; i++){
        var d = stats.detections[i];
        html += "<tr><td>" + d.id + "</td><td>" + d.cls + "</td><td>" + d.conf + "</td></tr>";
    }
    document.getElementById("rows").innerHTML = html;
};

// 4. if the connection drops, say so
socket.onclose = function() {
    document.getElementById("connection").textContent = "disconnected";
}