const $ = (selector) => document.querySelector(selector);
const LABELS = ["negative", "neutral", "positive"];
const form = $("form");
const input = $("textarea");
const button = $("button[type=submit]");
const status = $("#status");
const worker = new Worker("./worker.js", { type: "module" });
let ready = false;
let waiting = false; // a comment was sent and its answer has not arrived

// The tweets used in training had names and links hidden in this way.
const hideNames = (text) =>
  text
    .replace(/https?:\/\/\S+|www\.\S+/gi, "HTTPURL")
    .replace(/@\w+/g, "@USER")
    .trim();

function show(scores) {
  const best = LABELS.reduce((a, b) => (scores[b] > scores[a] ? b : a));
  for (const label of LABELS) {
    const stroke = $(`[data-label=${label}]`);
    stroke.style.setProperty("--share", scores[label]);
    stroke.classList.toggle("best", label === best);
    stroke.querySelector("output").textContent = `${Math.round(scores[label] * 100)}%`;
  }
  return best;
}

function send() {
  const text = hideNames(input.value);
  if (!text || waiting) return;
  waiting = true;
  button.disabled = true;
  worker.postMessage({ type: "answer", text });
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  if (ready) {
    if (!input.value.trim()) {
      status.textContent = "Write a sentence first, or pick an example below.";
      input.focus();
      return;
    }
    return send();
  }
  button.disabled = true;
  button.textContent = "Loading";
  status.textContent = "Starting the download.";
  worker.postMessage({ type: "load" });
});

input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && ready) {
    event.preventDefault();
    form.requestSubmit();
  }
});

for (const example of document.querySelectorAll(".examples button")) {
  example.addEventListener("click", () => {
    input.value = example.textContent;
    if (ready) send();
    else input.focus();
  });
}

worker.onmessage = ({ data }) => {
  if (data.type === "progress") {
    const mb = (bytes) => Math.round(bytes / 1e6);
    status.textContent =
      data.loaded < data.total || data.total < 1e8 // the small files arrive first
        ? `Downloading the model: ${mb(data.loaded)} of ${mb(data.total)} MB`
        : "Downloaded. Getting it ready, which can take half a minute.";
    form.style.setProperty("--loaded", data.loaded / data.total);
    return;
  }
  button.disabled = false;
  if (data.type === "ready") {
    ready = true;
    form.classList.add("ready");
    button.textContent = "Read the mood";
    status.textContent = "The model is ready.";
    if (input.value.trim()) send();
  } else if (data.type === "answer") {
    waiting = false;
    const best = show(data.scores);
    const sure = Math.round(data.scores[best] * 100);
    const time = Math.max(1, Math.round(data.milliseconds));
    status.textContent = `Sounds ${best}, ${sure}% confidence. Answered in ${time} ms on your device.`;
  } else {
    waiting = false;
    const loading = data.during === "load";
    if (loading) button.textContent = "Try the download again";
    status.textContent = loading
      ? "The model could not be loaded. Check your connection, or try a computer with more memory."
      : "This text could not be read. Try a shorter sentence.";
    console.error(data.message);
  }
};

worker.onerror = () => {
  button.disabled = false;
  button.textContent = "Reload the page";
  button.type = "button";
  button.onclick = () => location.reload();
  status.textContent = "The model could not start. Check your connection, then reload the page.";
};
