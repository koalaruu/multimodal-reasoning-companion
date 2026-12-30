const LOCALES = { en: "en-US", id: "id-ID" };
const RESTART_DELAY_MS = 300;
const STORAGE_KEY = "live-text";
// The browser ends recognition after a silence; the answer is still going on.
const PAUSE_ERRORS = new Set(["aborted", "no-speech"]);

export function getSpeechRecognition(scope = globalThis) {
  return scope.SpeechRecognition ?? scope.webkitSpeechRecognition ?? null;
}

export function liveTextSupport(language, scope = globalThis) {
  if (!getSpeechRecognition(scope)) return "unsupported";
  return LOCALES[language] ? "available" : "language-required";
}

// Off by default: the browser may send audio to its own cloud speech service.
export function loadLiveTextEnabled(storage = globalThis.localStorage) {
  try {
    return storage.getItem(STORAGE_KEY) === "on";
  } catch {
    return false;
  }
}

export function saveLiveTextEnabled(enabled, storage = globalThis.localStorage) {
  try {
    storage.setItem(STORAGE_KEY, enabled ? "on" : "off");
  } catch {
    // The choice still applies to this visit when storage is blocked.
  }
}

function joinWords(...parts) {
  return parts.join(" ").replace(/\s+/g, " ").trim();
}

export function startLiveTranscript({
  Recognition,
  language,
  track,
  onText,
  onUnavailable,
  schedule = setTimeout,
}) {
  let listening = true;
  let cancelled = false;
  let earlierText = "";
  let currentText = "";

  const giveUp = () => {
    if (!listening) return;
    listening = false;
    onUnavailable();
  };

  const recognition = new Recognition();
  recognition.lang = LOCALES[language];
  recognition.continuous = true;
  recognition.interimResults = true;

  const listen = () => {
    if (!listening) return;
    try {
      // Chrome hears nothing unless it gets the track that is being recorded.
      recognition.start(track);
    } catch {
      giveUp();
    }
  };

  recognition.onresult = (event) => {
    if (cancelled) return;
    currentText = joinWords(
      ...Array.from(event.results, (result) => result[0].transcript),
    );
    onText(joinWords(earlierText, currentText));
  };
  recognition.onerror = (event) => {
    if (!PAUSE_ERRORS.has(event.error)) giveUp();
  };
  recognition.onend = () => {
    earlierText = joinWords(earlierText, currentText);
    currentText = "";
    if (listening) schedule(listen, RESTART_DELAY_MS);
  };

  listen();

  return {
    stop() {
      listening = false;
      recognition.stop();
    },
    cancel() {
      listening = false;
      cancelled = true;
      recognition.abort();
    },
  };
}
