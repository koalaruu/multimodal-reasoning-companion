import assert from "node:assert/strict";
import test from "node:test";
import {
  liveTextSupport,
  loadLiveTextEnabled,
  saveLiveTextEnabled,
  startLiveTranscript,
} from "./liveTranscript.js";

function fakeRecognition() {
  const instances = [];
  class FakeRecognition {
    constructor() {
      this.startedWith = [];
      this.stopped = 0;
      this.aborted = 0;
      instances.push(this);
    }
    start(track) {
      this.startedWith.push(track);
    }
    stop() {
      this.stopped += 1;
    }
    abort() {
      this.aborted += 1;
    }
    say(...results) {
      this.onresult({
        results: results.map(([transcript, isFinal]) =>
          Object.assign([{ transcript }], { isFinal }),
        ),
      });
    }
  }
  return { FakeRecognition, instances };
}

function start(overrides = {}) {
  const { FakeRecognition, instances } = fakeRecognition();
  const texts = [];
  const unavailable = [];
  const pending = [];
  const live = startLiveTranscript({
    Recognition: FakeRecognition,
    language: "id",
    track: "mic-track",
    onText: (text) => texts.push(text),
    onUnavailable: () => unavailable.push(true),
    schedule: (callback) => pending.push(callback),
    ...overrides,
  });
  return { instances, live, pending, recognition: instances[0], texts, unavailable };
}

test("live text listens to the recorded microphone track in the chosen language", () => {
  const { recognition } = start();
  assert.equal(recognition.lang, "id-ID");
  assert.equal(recognition.continuous, true);
  assert.equal(recognition.interimResults, true);
  assert.deepEqual(recognition.startedWith, ["mic-track"]);
  assert.equal(start({ language: "en" }).recognition.lang, "en-US");
});

test("interim words are shown and later replaced by their final version", () => {
  const { recognition, texts } = start();
  recognition.say(["saya mem", false]);
  recognition.say(["saya membangun model", true], ["  untuk ", false]);
  assert.deepEqual(texts, ["saya mem", "saya membangun model untuk"]);
});

test("a pause that ends browser recognition resumes without losing words", () => {
  const { pending, recognition, texts, unavailable } = start();
  recognition.say(["bagian pertama", true]);
  recognition.onerror({ error: "no-speech" });
  recognition.onend();
  pending.shift()();
  recognition.say(["bagian kedua", false]);

  assert.equal(recognition.startedWith.length, 2);
  assert.equal(texts.at(-1), "bagian pertama bagian kedua");
  assert.deepEqual(unavailable, []);
});

test("a blocked speech service is reported once and is not retried", () => {
  const { pending, recognition, unavailable } = start();
  recognition.onerror({ error: "network" });
  recognition.onend();
  assert.equal(unavailable.length, 1);
  assert.equal(pending.length, 0);
});

test("a recognition start failure never escapes to the recorder", () => {
  class BrokenRecognition {
    start() {
      throw new Error("start failed");
    }
  }
  const { unavailable } = start({ Recognition: BrokenRecognition });
  assert.equal(unavailable.length, 1);
});

test("stopping keeps the last words but does not restart", () => {
  const { live, pending, recognition, texts } = start();
  live.stop();
  recognition.say(["kata terakhir", true]);
  recognition.onend();
  assert.equal(recognition.stopped, 1);
  assert.deepEqual(texts, ["kata terakhir"]);
  assert.equal(pending.length, 0);
});

test("stopping during the restart delay does not reopen the microphone", () => {
  const { live, pending, recognition } = start();
  recognition.onend();
  live.stop();
  pending.shift()();
  assert.equal(recognition.startedWith.length, 1);
});

test("cancelling ignores words that arrive afterwards", () => {
  const { live, recognition, texts } = start();
  live.cancel();
  recognition.say(["terlambat", true]);
  assert.equal(recognition.aborted, 1);
  assert.deepEqual(texts, []);
});

test("live text needs browser support and one chosen language", () => {
  const { FakeRecognition } = fakeRecognition();
  assert.equal(liveTextSupport("id", { SpeechRecognition: FakeRecognition }), "available");
  assert.equal(liveTextSupport("en", { webkitSpeechRecognition: FakeRecognition }), "available");
  assert.equal(liveTextSupport("auto", { SpeechRecognition: FakeRecognition }), "language-required");
  assert.equal(liveTextSupport("id", {}), "unsupported");
});

test("live text stays off until the candidate turns it on", () => {
  const values = new Map();
  const storage = {
    getItem: (key) => values.get(key) ?? null,
    setItem: (key, value) => values.set(key, value),
  };
  assert.equal(loadLiveTextEnabled(storage), false);
  saveLiveTextEnabled(true, storage);
  assert.equal(loadLiveTextEnabled(storage), true);
  saveLiveTextEnabled(false, storage);
  assert.equal(loadLiveTextEnabled(storage), false);
  assert.equal(loadLiveTextEnabled(undefined), false);
});
