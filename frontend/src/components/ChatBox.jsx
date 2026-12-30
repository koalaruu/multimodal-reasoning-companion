import { useEffect, useRef } from "react";

const LIVE_TEXT_LABELS = {
  recording: "Live text (draft)",
  transcribing: "Live text (preparing the final version...)",
  error: "Transcription failed, but the live text was kept",
};

function LiveText({ live, status, disabled, onAccept }) {
  const label = LIVE_TEXT_LABELS[status];
  if (!label || (!live.text && (status !== "recording" || live.status !== "on"))) {
    return null;
  }
  return (
    <div className="live-text">
      <strong>{label}</strong>
      <p>{live.text || "Listening..."}</p>
      {status === "error" && (
        <button className="secondary-button" type="button" onClick={onAccept} disabled={disabled}>
          Use this text
        </button>
      )}
    </div>
  );
}

export default function ChatBox({
  title = "Interview practice",
  messages,
  draft,
  onDraftChange,
  onSubmit,
  sending,
  openingBusy = false,
  hasFailedAnswer = false,
  ended,
  liveText,
  voiceStatus,
  onAcceptLiveText,
}) {
  const messageListRef = useRef(null);

  useEffect(() => {
    const list = messageListRef.current;
    list?.scrollTo({
      top: list.scrollHeight,
      behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth",
    });
  }, [messages, sending]);

  function handleSubmit(event) {
    event.preventDefault();
    const answer = draft.trim();
    if (answer && !sending && !openingBusy && !ended) {
      onSubmit(answer);
    }
  }

  return (
    <section className="chat-panel" aria-labelledby="practice-heading">
      <div className="panel-heading chat-heading">
        <div>
          <p className="eyebrow">Interview practice</p>
          <h2 id="practice-heading">{title}</h2>
        </div>
        <span className={`session-status ${ended ? "ended" : "active"}`}>
          {ended ? "Session ended" : "Session active"}
        </span>
      </div>

      <div className="message-list" ref={messageListRef} aria-live="polite" aria-busy={sending}>
        {messages.map((message) => (
          <article
            className={`message ${message.role} ${message.status ?? ""}`}
            key={message.id}
          >
            <span className="message-role">
              {message.role === "assistant" ? "Interviewer" : "You"}
            </span>
            <p>{message.text}</p>
            {message.status === "failed" && (
              <span className="message-delivery" role="status">
                Send failed. Edit your answer below and retry; this message is not in the confirmed session.
              </span>
            )}
            {message.source && (
              <span className={`reply-source ${message.source}`}>
                {message.source.replaceAll("_", " ")}
              </span>
            )}
          </article>
        ))}
        {sending && (
          <div className="thinking" role="status">
            <span />
            <span />
            <span />
            <span className="sr-only">Preparing the next response</span>
          </div>
        )}
      </div>

      <form className="answer-form" onSubmit={handleSubmit}>
        <label htmlFor="candidate-answer">Your answer</label>
        {hasFailedAnswer && (
          <p className="retry-note" id="retry-answer-note">
            Edit this answer if needed, then retry. The failed message will be updated, not duplicated.
          </p>
        )}
        <textarea
          id="candidate-answer"
          aria-describedby={hasFailedAnswer ? "retry-answer-note" : undefined}
          value={draft}
          onChange={(event) => onDraftChange(event.target.value)}
          placeholder={
            ended
              ? "Reset the session to continue practicing."
              : "Share your answer, using relevant experience where appropriate..."
          }
          rows="4"
          disabled={sending || openingBusy || ended}
        />
        <LiveText
          live={liveText}
          status={voiceStatus}
          disabled={sending || openingBusy || ended}
          onAccept={onAcceptLiveText}
        />
        <div className="form-footer">
          <span>{draft.length} characters</span>
          <button
            className="primary-button"
            type="submit"
            disabled={!draft.trim() || sending || openingBusy || ended}
          >
            {openingBusy ? "Generating opening..." : sending ? "Sending..." : hasFailedAnswer ? "Retry answer" : "Send answer"}
          </button>
        </div>
      </form>
    </section>
  );
}
