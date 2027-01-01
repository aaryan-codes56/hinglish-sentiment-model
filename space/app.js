import { EXAMPLES, SIZE } from "./config.js";

const $ = (selector) => document.querySelector(selector);
const MOODS = {
  negative: ["नाराज़", "Negative"], // naaraaz, upset
  neutral: ["ठीक-ठाक", "Neutral"], // theek-thaak, so-so
  positive: ["खुश", "Positive"], // khush, happy
};
const form = $("form");
const input = $("textarea");
const button = $("button[type=submit]");
const status = $("#status");
const worker = new Worker("./worker.js", { type: "module" });
let ready = false;
let waiting = false; // a sentence was sent and its answer has not arrived

// The tweets used in training had names and links hidden in this way.
const hideNames = (text) =>
  text
    .replace(/https?:\/\/\S+|www\.\S+/gi, "HTTPURL")
    .replace(/@\w+/g, "@USER")
    .trim();

const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;

/** Count from the number on the page to the new one. */
function count(output, to) {
  const from = parseInt(output.textContent) || 0;
  const start = performance.now();
  const run = (output.run = (output.run ?? 0) + 1); // a newer answer stops this count
  const step = (now) => {
    if (output.run !== run) return;
    const done = calm ? 1 : Math.min(1, Math.max(0, (now - start) / 500));
    output.textContent = `${Math.round(from + (to - from) * (1 - (1 - done) ** 3))}%`;
    if (done < 1) requestAnimationFrame(step);
  };
  step(start);
}

function show(scores) {
  const best = Object.keys(MOODS).reduce((a, b) => (scores[b] > scores[a] ? b : a));
  for (const label of Object.keys(MOODS)) {
    const stroke = $(`[data-label=${label}]`);
    stroke.style.setProperty("--share", scores[label]);
    stroke.classList.toggle("best", label === best);
    count(stroke.querySelector("output"), Math.round(scores[label] * 100));
  }
  const word = $(".word");
  if (word.textContent && $(".mood").dataset.mood !== best) {
    form.classList.remove("opening");
    word.classList.remove("changed");
    void word.offsetWidth; // lets the same animation start again
    word.classList.add("changed");
  }
  $(".mood").dataset.mood = best;
  [$(".word").textContent, $(".name").textContent] = MOODS[best];
  return `${MOODS[best][1]}, ${Math.round(scores[best] * 100)}% confidence.`;
}

function bringIntoView() {
  // On a phone the answer is below the examples.
  if ($(".mood").getBoundingClientRect().top > innerHeight * 0.6) {
    $(".mood").scrollIntoView({ behavior: calm ? "auto" : "smooth" });
  }
}

function markExample() {
  for (const example of document.querySelectorAll(".examples button")) {
    example.setAttribute("aria-pressed", example.textContent === input.value);
  }
}

function send() {
  const text = hideNames(input.value);
  if (!text || waiting) return;
  waiting = true;
  button.disabled = true;
  worker.postMessage({ type: "answer", text });
}

for (const { text, scores } of EXAMPLES) {
  const item = document.createElement("li");
  const example = document.createElement("button");
  example.type = "button";
  example.textContent = text;
  example.addEventListener("click", () => {
    if (waiting) return;
    input.value = text;
    markExample();
    if (ready) return send();
    const answer = show(scores);
    if (!button.disabled) status.textContent = `${answer} This answer was saved earlier.`;
    bringIntoView();
  });
  item.append(example);
  $(".examples").append(item);
}
for (const list of document.querySelectorAll(".strokes, .bars, .sizes")) {
  [...list.children].forEach((item, turn) => item.style.setProperty("--turn", turn));
}
form.classList.add("opening");

// Charts grow when they are first scrolled into view.
document.body.classList.add("later");
const watcher = new IntersectionObserver(
  (entries) => {
    for (const { isIntersecting, target } of entries) {
      if (isIntersecting) target.classList.add("seen");
    }
  },
  { threshold: 0.25 },
);
for (const chart of document.querySelectorAll(".bars, .sizes")) watcher.observe(chart);

input.value = EXAMPLES[0].text;
markExample();
show(EXAMPLES[0].scores);

input.addEventListener("input", markExample);
input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && ready) {
    event.preventDefault();
    form.requestSubmit();
  }
});

form.addEventListener("submit", (event) => {
  event.preventDefault();
  if (ready) {
    if (input.value.trim()) return send();
    status.textContent = "Write a sentence first, or pick an example.";
    return input.focus();
  }
  button.disabled = true;
  button.textContent = "Loading";
  status.textContent = `Downloading the model (${SIZE} MB).`;
  form.classList.remove("opening");
  form.classList.add("loading");
  worker.postMessage({ type: "load" });
});

worker.onmessage = ({ data }) => {
  if (data.type === "progress") {
    const mb = (bytes) => Math.round(bytes / 1e6);
    if (data.total < SIZE * 1e6) return; // the small files arrive first
    status.textContent =
      data.loaded < data.total
        ? `Downloading the model: ${mb(data.loaded)} of ${mb(data.total)} MB.`
        : "Downloaded. Getting it ready, which can take half a minute.";
    form.style.setProperty("--loaded", data.loaded / data.total);
    return;
  }
  button.disabled = false;
  form.classList.remove("loading");
  if (data.type === "ready") {
    ready = true;
    form.classList.add("ready");
    button.textContent = "Read the mood";
    status.textContent = "The model is ready.";
    if (input.value.trim()) send();
  } else if (data.type === "answer") {
    waiting = false;
    const time = Math.max(1, Math.round(data.milliseconds));
    status.textContent = `${show(data.scores)} Answered in ${time} ms on your device.`;
    bringIntoView();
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
  form.classList.remove("loading");
  button.disabled = false;
  button.textContent = "Reload the page";
  button.type = "button";
  button.onclick = () => location.reload();
  status.textContent = "The model could not start. Check your connection, then reload the page.";
};
