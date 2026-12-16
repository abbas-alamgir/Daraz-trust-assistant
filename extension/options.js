// Options page: stores three settings in chrome.storage.local (never synced to any account).
const DT = self.DarazTrust;
const url = document.getElementById("backendUrl");
const remember = document.getElementById("rememberReviewers");
const related = document.getElementById("useRelatedPrices");
const msg = document.getElementById("message");

const say = (text, cls) => { msg.textContent = text; msg.className = "message " + (cls || ""); };

chrome.storage.local.get(DT.DEFAULTS, (s) => { url.value = s.backendUrl; remember.checked = !!s.rememberReviewers; related.checked = !!s.useRelatedPrices; });

document.getElementById("save").addEventListener("click", () => {
  const origin = DT.validBackend(url.value);
  if (!origin) { say("Not saved: use http://127.0.0.1:PORT or http://localhost:PORT only.", "bad"); return; }
  chrome.storage.local.set({ backendUrl: origin, rememberReviewers: remember.checked, useRelatedPrices: related.checked }, () => { url.value = origin; say("Saved.", "ok"); });
});

document.getElementById("test").addEventListener("click", () => {
  const origin = DT.validBackend(url.value);
  if (!origin) { say("Use http://127.0.0.1:PORT or http://localhost:PORT only.", "bad"); return; }
  chrome.storage.local.set({ backendUrl: origin }, () => {
    chrome.runtime.sendMessage({ type: "HEALTH" }, (resp) => {
      if (chrome.runtime.lastError || !resp) say("The background worker did not answer.", "bad");
      else if (resp.ok && resp.status === "ok") say("Connected to " + resp.origin, "ok");
      else say(resp.error || "Unexpected answer.", "bad");
    });
  });
});
