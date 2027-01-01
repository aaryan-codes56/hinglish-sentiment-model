// Runs the model away from the page, so the page never freezes. Nothing typed is sent anywhere.
import { env, pipeline } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.4.0";
import { LOCAL, MODEL } from "./config.js";

env.allowLocalModels = LOCAL;
env.allowRemoteModels = !LOCAL;
if (LOCAL) env.localModelPath = "/models/";

let classify;

async function load() {
  const files = {};
  classify = await pipeline("text-classification", MODEL, {
    dtype: "q8",
    device: "wasm",
    progress_callback: (event) => {
      if (event.status !== "progress" || !event.total) return;
      files[event.file] = [event.loaded, event.total];
      const sum = (i) => Object.values(files).reduce((total, file) => total + file[i], 0);
      postMessage({ type: "progress", loaded: sum(0), total: sum(1) });
    },
  });
  await classify("acha"); // the first answer is slower, so it is not shown
  postMessage({ type: "ready" });
}

async function answer(text) {
  const start = performance.now();
  const result = await classify(text, { top_k: 3 });
  const milliseconds = performance.now() - start;
  const scores = Object.fromEntries(result.map(({ label, score }) => [label, score]));
  postMessage({ type: "answer", scores, milliseconds });
}

onmessage = async ({ data }) => {
  try {
    await (data.type === "load" ? load() : answer(data.text));
  } catch (error) {
    postMessage({ type: "error", during: data.type, message: String(error?.message ?? error) });
  }
};
