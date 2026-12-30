import assert from "node:assert/strict";
import test from "node:test";
import {
  DEFAULT_VOICE_LANGUAGE,
  formatDetectedLanguage,
  loadVoiceLanguage,
  saveVoiceLanguage,
} from "./voiceLanguage.js";

function memoryStorage(initial = {}) {
  const values = new Map(Object.entries(initial));
  return {
    getItem: (key) => values.get(key) ?? null,
    setItem: (key, value) => values.set(key, value),
  };
}

const blockedStorage = {
  getItem() {
    throw new Error("storage blocked");
  },
  setItem() {
    throw new Error("storage blocked");
  },
};

test("the last chosen voice language is remembered", () => {
  const storage = memoryStorage();
  assert.equal(loadVoiceLanguage(storage), DEFAULT_VOICE_LANGUAGE);
  saveVoiceLanguage("id", storage);
  assert.equal(loadVoiceLanguage(storage), "id");
});

test("an unknown stored language falls back to auto-detect", () => {
  const storage = memoryStorage();
  saveVoiceLanguage("fr", storage);
  assert.equal(loadVoiceLanguage(storage), "auto");
});

test("blocked browser storage never breaks voice input", () => {
  assert.equal(loadVoiceLanguage(blockedStorage), "auto");
  assert.doesNotThrow(() => saveVoiceLanguage("en", blockedStorage));
});

test("detected language hides a confidence the provider did not report", () => {
  assert.equal(
    formatDetectedLanguage({ language: "id", language_probability: 0.98 }),
    "Bahasa Indonesia (98%)",
  );
  assert.equal(
    formatDetectedLanguage({ language: "en", language_probability: 0 }),
    "English",
  );
});
