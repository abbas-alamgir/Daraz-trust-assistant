// Popup: shows whether the local server answers. No page data is touched here.
const dot = document.getElementById("dot");
const text = document.getElementById("serverText");

function check() {
  dot.className = "dot"; text.textContent = "Checking the local server…";
  chrome.runtime.sendMessage({ type: "HEALTH" }, (resp) => {
    if (chrome.runtime.lastError || !resp) { dot.className = "dot bad"; text.textContent = "The extension's background worker did not answer."; return; }
    if (resp.ok && resp.status === "ok") { dot.className = "dot ok"; text.textContent = "Server reachable at " + resp.origin; }
    else { dot.className = "dot bad"; text.textContent = resp.error || "Unexpected answer from the server."; }
  });
}
document.getElementById("recheck").addEventListener("click", check);
document.getElementById("options").addEventListener("click", () => chrome.runtime.openOptionsPage());
check();
