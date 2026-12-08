/** Payload of the `live-transcript` event from the Rust backend. */
export interface LiveTranscriptPayload {
  sessionId: number;
  committed: string;
  tentative: string;
  isFinal: boolean;
}

export interface LiveTranscriptState {
  /** Highest session seen. Events of older sessions are ignored. */
  sessionId: number;
  /** Whether that session is over: finalized, or replaced by a new recording. */
  closed: boolean;
  committed: string;
  tentative: string;
}

export const initialLiveTranscript: LiveTranscriptState = {
  sessionId: 0,
  closed: true,
  committed: "",
  tentative: "",
};

/** Clear the text for a new recording and stop accepting the previous one. */
export const resetLiveTranscript = (
  state: LiveTranscriptState,
): LiveTranscriptState => ({
  ...initialLiveTranscript,
  sessionId: state.sessionId,
});

export const applyLiveTranscript = (
  state: LiveTranscriptState,
  payload: LiveTranscriptPayload,
): LiveTranscriptState => {
  const stale =
    payload.sessionId < state.sessionId ||
    (payload.sessionId === state.sessionId && state.closed);
  if (stale) return state;

  return {
    sessionId: payload.sessionId,
    closed: payload.isFinal,
    committed: payload.committed,
    tentative: payload.tentative,
  };
};
