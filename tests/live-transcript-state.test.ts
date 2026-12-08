import { expect, test } from "bun:test";
import {
  applyLiveTranscript,
  initialLiveTranscript,
  resetLiveTranscript,
  type LiveTranscriptPayload,
} from "../src/overlay/liveTranscriptState";

const payload = (
  sessionId: number,
  committed: string,
  tentative = "",
  isFinal = false,
): LiveTranscriptPayload => ({ sessionId, committed, tentative, isFinal });

test("shows the newest committed and tentative text of a session", () => {
  let state = applyLiveTranscript(
    initialLiveTranscript,
    payload(1, "", "hello"),
  );
  state = applyLiveTranscript(state, payload(1, "hello", "world"));

  expect(state.committed).toBe("hello");
  expect(state.tentative).toBe("world");
});

test("keeps the final text and ignores later partials of that session", () => {
  let state = applyLiveTranscript(initialLiveTranscript, payload(1, "", "a"));
  state = applyLiveTranscript(state, payload(1, "Done.", "", true));

  expect(applyLiveTranscript(state, payload(1, "", "stale"))).toBe(state);
  expect(state.committed).toBe("Done.");
  expect(state.tentative).toBe("");
});

test("a new recording clears the text and rejects the previous session", () => {
  const first = applyLiveTranscript(initialLiveTranscript, payload(1, "old"));
  const reset = resetLiveTranscript(first);

  expect(reset.committed).toBe("");
  expect(applyLiveTranscript(reset, payload(1, "old"))).toBe(reset);
  expect(applyLiveTranscript(reset, payload(2, "new")).committed).toBe("new");
});

test("ignores events of sessions older than the current one", () => {
  const second = applyLiveTranscript(initialLiveTranscript, payload(2, "b"));

  expect(applyLiveTranscript(second, payload(1, "a", "", true))).toBe(second);
});
