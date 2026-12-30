// Isolated live-text lifecycle; speech recognition, microphone and API responses are controlled.
import assert from "node:assert/strict";
import { withBrowserPage } from "./browserHarness.js";

const apiBase = "http://127.0.0.1:8000";
process.env.VITE_API_BASE_URL = apiBase;

await withBrowserPage(async ({ page, baseUrl }) => {
  const errors = [];
  const pending = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.evaluateOnNewDocument(() => {
    window.recognitions = [];
    window.SpeechRecognition = class {
      constructor() { window.recognitions.push(this); this.starts = []; }
      start(track) { this.starts.push(track?.kind); }
      stop() { this.stopped = true; }
      abort() { this.aborted = true; }
    };
    window.say = (text) => window.recognitions.at(-1).onresult({
      results: [Object.assign([{ transcript: text }], { isFinal: false })],
    });
    navigator.mediaDevices.getUserMedia = async () => {
      const context = new AudioContext();
      const oscillator = context.createOscillator();
      const output = context.createMediaStreamDestination();
      oscillator.connect(output);
      oscillator.start();
      return output.stream;
    };
  });
  await page.setRequestInterception(true);
  const headers = {
    "Access-Control-Allow-Origin": "*", "Access-Control-Allow-Methods": "POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type",
  };
  page.on("request", (request) => {
    if (!request.url().startsWith(apiBase + "/")) return void request.continue();
    if (request.method() === "OPTIONS") return void request.respond({ status: 204, headers });
    pending.push(request);
  });
  const respond = async (status, body) => {
    while (!pending.length) await new Promise((resolve) => setTimeout(resolve, 20));
    await pending.shift().respond({ status, headers, contentType: "application/json", body: JSON.stringify(body) });
  };
  const clickButton = async (label) => {
    const handle = await page.waitForFunction((text) => [...document.querySelectorAll("button")]
      .find((button) => button.textContent.trim() === text && !button.disabled), {}, label);
    await handle.click();
  };
  const liveText = () => page.$eval(".live-text p", (node) => node.textContent);
  const answer = () => page.$eval("#candidate-answer", (input) => input.value);
  const toggle = ".live-text-toggle input";
  const record = async (words) => {
    await clickButton("Start voice answer");
    await page.waitForSelector(".live-text");
    await page.evaluate((text) => window.say(text), words);
    await page.waitForFunction((text) => document.querySelector(".live-text p").textContent === text, {}, words);
    await new Promise((resolve) => setTimeout(resolve, 400));
    await clickButton("Stop and transcribe");
  };
  const transcript = {
    text: "Saya membangun model klasifikasi.", language: "id", language_probability: 0,
    audio_duration_ms: 1200, processing_duration_ms: 300, model: "groq/whisper-large-v3-turbo",
  };

  await page.goto(baseUrl, { waitUntil: "networkidle0" });
  assert.equal(await page.$eval(toggle, (input) => input.disabled), true, "auto-detect cannot use live text");
  await page.select(".voice-language select", "id");
  assert.equal(await page.$eval(toggle, (input) => input.checked), false, "live text is opt-in");
  await clickButton("Enable microphone");

  await clickButton("Start voice answer");
  await page.waitForSelector(".voice-state.recording");
  assert.equal(await page.evaluate(() => window.recognitions.length), 0, "no browser recognition without opt-in");
  await new Promise((resolve) => setTimeout(resolve, 400));
  await clickButton("Stop and transcribe");
  await respond(200, transcript);
  await page.waitForSelector(".voice-state.ready");
  assert.equal(await answer(), transcript.text);

  await page.click(toggle);
  await record("saya membangun");
  assert.deepEqual(await page.evaluate(() => window.recognitions[0].starts), ["audio"]);
  assert.equal(await page.evaluate(() => window.recognitions[0].lang), "id-ID");
  assert.equal(await page.evaluate(() => window.recognitions[0].stopped), true);
  assert.equal(await answer(), transcript.text, "draft words never enter the answer on their own");
  assert.equal(await liveText(), "saya membangun", "draft stays visible until the final version arrives");
  await respond(200, transcript);
  await page.waitForSelector(".voice-state.ready");
  assert.equal(await page.$(".live-text"), null, "the final transcript replaces the draft");
  assert.equal(await answer(), `${transcript.text} ${transcript.text}`);

  await record("jawaban yang hampir hilang");
  await respond(429, { detail: { code: "transcriber_rate_limited", message: "The transcription limit was reached." } });
  await page.waitForSelector(".voice-state.error");
  await clickButton("Use this text");
  assert.ok((await answer()).endsWith("jawaban yang hampir hilang"));
  assert.equal(await page.$(".live-text"), null);

  await clickButton("Start voice answer");
  await page.waitForSelector(".live-text");
  await page.evaluate(() => window.recognitions.at(-1).onerror({ error: "network" }));
  await page.waitForFunction(() => document.querySelector(".voice-state").textContent.includes("Your recording continues"));
  assert.ok(await page.$(".voice-state.recording"), "a live-text failure never stops the recording");
  await clickButton("Stop microphone");
  assert.equal(await page.$(".live-text"), null);

  await page.reload({ waitUntil: "networkidle0" });
  assert.equal(await page.$eval(toggle, (input) => input.checked), true, "the choice is remembered");
  assert.deepEqual(errors, []);
  console.log("PASS live text: opt-in, recorded track, draft replacement, failed transcription, speech-service failure, and remembered choice.");
});
