export const DEFAULT_VOICE_LANGUAGE = "auto";

export const VOICE_LANGUAGES = [
  { id: "auto", label: "Auto-detect" },
  { id: "id", label: "Bahasa Indonesia" },
  { id: "en", label: "English" },
];

const STORAGE_KEY = "voice-language";

function isVoiceLanguage(language) {
  return VOICE_LANGUAGES.some(({ id }) => id === language);
}

export function loadVoiceLanguage(storage = globalThis.localStorage) {
  try {
    const stored = storage.getItem(STORAGE_KEY);
    return isVoiceLanguage(stored) ? stored : DEFAULT_VOICE_LANGUAGE;
  } catch {
    return DEFAULT_VOICE_LANGUAGE;
  }
}

export function saveVoiceLanguage(language, storage = globalThis.localStorage) {
  try {
    storage.setItem(STORAGE_KEY, language);
  } catch {
    // The choice still applies to this visit when storage is blocked.
  }
}

export function formatDetectedLanguage({ language, language_probability }) {
  const label =
    VOICE_LANGUAGES.find(({ id }) => id === language)?.label ?? language;
  // Groq does not report a confidence, so the API sends 0.
  return language_probability > 0
    ? `${label} (${Math.round(language_probability * 100)}%)`
    : label;
}
