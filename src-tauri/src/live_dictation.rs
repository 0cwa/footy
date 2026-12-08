//! Live dictation: while a recording is running, periodically transcribe what
//! has been captured so far and show it in the recording overlay.
//!
//! Audio is committed at speech pauses (or, in nonstop speech, cut with a small
//! overlap). On stop the pasted result reuses that work: only audio the
//! partials have not covered is transcribed.
//!
//! A streaming model needs none of that: it is fed each new piece of audio
//! once, and on stop only has to take the rest.

use crate::audio_toolkit::AudioSnapshot;
use crate::managers::audio::{pad_short_audio, AudioRecordingManager};
use crate::managers::transcription::{clean_transcript, StreamingLease, TranscriptionManager};
use crate::settings::get_settings;
use log::{info, warn};
use serde::Serialize;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter, Manager};
use transcribe_cpp::{RunOptions, Stream, StreamOptions};

const SAMPLE_RATE: usize = 16_000;
/// Do not transcribe until half a second has been captured.
const MIN_TOTAL_SAMPLES: usize = SAMPLE_RATE / 2;
/// Nor again until a further quarter second has arrived.
const MIN_NEW_SAMPLES: usize = SAMPLE_RATE / 4;
/// A speech pause commits the audio before it once there is this much.
const MIN_PAUSE_COMMIT_SAMPLES: usize = 3 * SAMPLE_RATE;
/// Longer uncommitted audio than this is split even without a pause, to keep
/// each update fast.
const MAX_WINDOW_SAMPLES: usize = 8 * SAMPLE_RATE;
/// Roughly how much audio one such split takes off the front of the window.
const COMMIT_SAMPLES: usize = 6 * SAMPLE_RATE;
/// The commit boundary is the quietest frame this far around `COMMIT_SAMPLES`.
const BOUNDARY_SEARCH_SAMPLES: usize = 2 * SAMPLE_RATE;
const BOUNDARY_FRAME_SAMPLES: usize = SAMPLE_RATE * 30 / 1000;
/// Audio transcribed on both sides of a boundary so no word is lost there.
const OVERLAP_SAMPLES: usize = SAMPLE_RATE;
const TICK_INTERVAL: Duration = Duration::from_millis(650);
/// How often a streaming model is given the newly recorded audio.
const STREAM_INTERVAL: Duration = Duration::from_millis(200);

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LiveTranscriptPayload {
    pub session_id: u64,
    pub committed: String,
    pub tentative: String,
    pub is_final: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct LiveText {
    pub committed: String,
    pub tentative: String,
}

/// The incremental transcription of one recording.
///
/// `committed_text` followed by `last_tentative_text` is always the transcript
/// of the first `last_transcribed_samples` samples.
#[derive(Default)]
pub struct LiveDictationState {
    committed_text: String,
    /// Where the audio not yet committed starts.
    committed_sample_offset: usize,
    /// Whether that audio repeats the end of the committed audio.
    committed_with_overlap: bool,
    /// An overlapping cut was committed without the two transcripts agreeing
    /// on the repeated words, so `committed_text` may be garbled there.
    overlap_merge_uncertain: bool,
    last_transcribed_samples: usize,
    last_tentative_text: String,
    /// Recording length at the previous update, to notice that it stopped
    /// growing.
    last_seen_samples: usize,
}

impl LiveDictationState {
    /// First sample of the recording that the next [`advance`](Self::advance)
    /// needs.
    pub fn committed_sample_offset(&self) -> usize {
        self.committed_sample_offset
    }

    /// Process the recording so far. `snapshot` starts at
    /// [`committed_sample_offset`](Self::committed_sample_offset).
    /// `transcribe` returns `None` when it cannot run yet. Returns the new
    /// text, or `None` when there is nothing to update.
    pub fn advance<F>(
        &mut self,
        snapshot: &AudioSnapshot,
        mut transcribe: F,
    ) -> anyhow::Result<Option<LiveText>>
    where
        F: FnMut(&[f32]) -> anyhow::Result<Option<String>>,
    {
        let total_samples = snapshot.total_samples;
        let new_samples = total_samples.saturating_sub(self.last_transcribed_samples);
        // The buffer stops growing when the speaker pauses. Transcribe whatever
        // is left then, however short, so that stopping needs no more work.
        let stalled = new_samples > 0 && total_samples == self.last_seen_samples;
        self.last_seen_samples = total_samples;
        if total_samples < MIN_TOTAL_SAMPLES || (new_samples < MIN_NEW_SAMPLES && !stalled) {
            return Ok(None);
        }

        let mut window = snapshot.samples.as_slice();
        let earliest_commit = self.committed_sample_offset + MIN_PAUSE_COMMIT_SAMPLES;
        let pause = snapshot
            .pause_offsets
            .iter()
            .copied()
            .filter(|&pause| pause >= earliest_commit && pause <= total_samples)
            .max();

        if let Some(pause) = pause {
            let length = pause - self.committed_sample_offset;
            if !self.split_long_audio(&mut window, length, &mut transcribe)? {
                return Ok(None);
            }
            let length = pause - self.committed_sample_offset;
            let Some(text) = transcribe(&window[..length])? else {
                return Ok(None);
            };
            self.commit(&text, pause, pause, false);
            window = &window[length..];
        }

        let length = window.len();
        if !self.split_long_audio(&mut window, length, &mut transcribe)? {
            return Ok(None);
        }

        let tentative = if window.is_empty() {
            String::new()
        } else {
            let Some(text) = transcribe(window)? else {
                return Ok(None);
            };
            text
        };
        self.last_transcribed_samples = total_samples;
        self.last_tentative_text = tentative;

        let merged = self.merge(&self.last_tentative_text);
        Ok(Some(LiveText {
            committed: merged.kept,
            tentative: merged.added,
        }))
    }

    /// While the first `length` samples of `window` are too long for one
    /// transcription, commit a piece off the front. Returns false if
    /// `transcribe` could not run.
    fn split_long_audio<F>(
        &mut self,
        window: &mut &[f32],
        mut length: usize,
        transcribe: &mut F,
    ) -> anyhow::Result<bool>
    where
        F: FnMut(&[f32]) -> anyhow::Result<Option<String>>,
    {
        while length > MAX_WINDOW_SAMPLES {
            let boundary = commit_boundary(&window[..length]);
            let Some(text) = transcribe(&window[..boundary])? else {
                return Ok(false);
            };
            let consumed = boundary - OVERLAP_SAMPLES;
            let end = self.committed_sample_offset + boundary;
            self.commit(&text, end, end - OVERLAP_SAMPLES, true);
            *window = &window[consumed..];
            length -= consumed;
        }
        Ok(true)
    }

    /// Add the transcript of the audio up to `end`. The audio not yet committed
    /// now starts at `next_offset`.
    fn commit(&mut self, text: &str, end: usize, next_offset: usize, with_overlap: bool) {
        let merged = self.merge(text);
        self.overlap_merge_uncertain |= merged.uncertain;
        self.committed_text = merged.text();
        self.committed_sample_offset = next_offset;
        self.committed_with_overlap = with_overlap;
        self.last_transcribed_samples = end;
        self.last_tentative_text.clear();
    }

    /// The committed text and what `next`, the transcript of the audio after
    /// it, adds to it.
    fn merge(&self, next: &str) -> Merged {
        if self.committed_with_overlap {
            split_overlap(&self.committed_text, next)
        } else {
            Merged {
                kept: self.committed_text.clone(),
                added: next.trim().to_string(),
                uncertain: false,
            }
        }
    }
}

/// The transcript of a finished recording, reusing what live dictation already
/// transcribed. `final_samples` holds the `raw_sample_count` recorded samples,
/// plus any padding. The whole recording is transcribed instead if the pieces
/// cannot be joined reliably.
pub fn finalize_transcript<F>(
    state: &LiveDictationState,
    final_samples: Vec<f32>,
    raw_sample_count: usize,
    mut transcribe: F,
) -> anyhow::Result<String>
where
    F: FnMut(Vec<f32>) -> anyhow::Result<String>,
{
    if state.overlap_merge_uncertain {
        warn!("An overlapping cut could not be matched, transcribing in full");
        return transcribe(final_samples);
    }

    let has_text = !state.committed_text.is_empty() || !state.last_tentative_text.is_empty();
    if raw_sample_count > 0 && state.last_transcribed_samples == raw_sample_count && has_text {
        let merged = state.merge(&state.last_tentative_text);
        if merged.uncertain {
            warn!("The last partial could not be matched, transcribing in full");
            return transcribe(final_samples);
        }
        info!("Live dictation already covers the recording");
        return Ok(merged.text());
    }

    let offset = state.committed_sample_offset;
    if offset > 0 {
        if offset == raw_sample_count {
            info!("Live dictation already committed the whole recording");
            return Ok(state.committed_text.clone());
        }

        if let Some(tail) = final_samples.get(offset..raw_sample_count) {
            let mut tail = tail.to_vec();
            info!(
                "Transcribing the last {} of {raw_sample_count} samples",
                tail.len()
            );
            pad_short_audio(&mut tail);
            match transcribe(tail) {
                Ok(text) => {
                    let merged = state.merge(&text);
                    if !merged.uncertain {
                        return Ok(merged.text());
                    }
                    warn!("The tail could not be matched, transcribing in full");
                }
                Err(error) => warn!("Failed to transcribe the tail, retrying in full: {error}"),
            }
        }
    }

    transcribe(final_samples)
}

/// Pick a quiet place to cut, so the boundary rarely falls inside a word.
fn commit_boundary(window: &[f32]) -> usize {
    let energy = |start: usize| -> f32 {
        window[start..start + BOUNDARY_FRAME_SAMPLES]
            .iter()
            .map(|sample| sample * sample)
            .sum()
    };

    (COMMIT_SAMPLES - BOUNDARY_SEARCH_SAMPLES..COMMIT_SAMPLES + BOUNDARY_SEARCH_SAMPLES)
        .step_by(BOUNDARY_FRAME_SAMPLES)
        .filter(|start| start + BOUNDARY_FRAME_SAMPLES <= window.len())
        .min_by(|&a, &b| energy(a).total_cmp(&energy(b)))
        .map_or(COMMIT_SAMPLES, |start| start + BOUNDARY_FRAME_SAMPLES / 2)
}

/// Committed text joined to the transcript of the audio after it.
#[derive(Debug, PartialEq)]
struct Merged {
    /// The committed text to keep.
    kept: String,
    /// What the newer transcript adds to it.
    added: String,
    /// The audio overlapped and both transcripts have words, but none of them
    /// line up.
    uncertain: bool,
}

impl Merged {
    fn text(&self) -> String {
        join_words(&self.kept, &self.added)
    }
}

/// Remove the words that `next` repeats from the end of `committed` because
/// their audio overlapped.
///
/// A word cut in half at the boundary can be misheard, so up to two trailing
/// committed words and one leading new word may be dropped, but only when at
/// least two words line up.
fn split_overlap(committed: &str, next: &str) -> Merged {
    const MAX_OVERLAP_WORDS: usize = 12;

    let old: Vec<&str> = committed.split_whitespace().collect();
    let new: Vec<&str> = next.split_whitespace().collect();
    let key = |word: &&str| {
        word.trim_matches(|c: char| !c.is_alphanumeric())
            .to_lowercase()
    };

    for length in (1..=MAX_OVERLAP_WORDS).rev() {
        for (dropped, skipped) in [(0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (2, 1)] {
            if (length < 2 && dropped + skipped > 0)
                || length + dropped > old.len()
                || length + skipped > new.len()
            {
                continue;
            }
            let end = old.len() - dropped;
            if old[end - length..end]
                .iter()
                .map(key)
                .eq(new[skipped..skipped + length].iter().map(key))
            {
                return Merged {
                    kept: old[..end].join(" "),
                    added: new[skipped + length..].join(" "),
                    uncertain: false,
                };
            }
        }
    }

    Merged {
        kept: committed.to_string(),
        added: next.trim().to_string(),
        uncertain: !old.is_empty() && !new.is_empty(),
    }
}

fn join_words(first: &str, second: &str) -> String {
    match (first.is_empty(), second.is_empty()) {
        (true, _) => second.to_string(),
        (_, true) => first.to_string(),
        _ => format!("{first} {second}"),
    }
}

/// A transcription that takes audio as it is recorded.
pub trait StreamingTranscriber {
    /// Add newly recorded audio and return the committed and tentative text of
    /// everything so far.
    fn feed(&mut self, samples: &[f32]) -> anyhow::Result<(String, String)>;
    /// End the audio and return the whole transcript.
    fn finalize(self) -> anyhow::Result<String>;
}

/// A loaded model that can start a [`StreamingTranscriber`]. Dropping the
/// transcriber without finalizing it abandons the audio.
pub trait StreamingEngine {
    type Stream<'a>: StreamingTranscriber
    where
        Self: 'a;

    fn begin_stream(&mut self) -> anyhow::Result<Self::Stream<'_>>;
}

impl StreamingTranscriber for Stream<'_> {
    fn feed(&mut self, samples: &[f32]) -> anyhow::Result<(String, String)> {
        Stream::feed(self, samples)?;
        let text = self.text();
        Ok((text.committed, text.tentative))
    }

    fn finalize(mut self) -> anyhow::Result<String> {
        Stream::finalize(&mut self)?;
        // `full` is authoritative; the committed text is never revised.
        Ok(self.text().full)
    }
}

impl StreamingEngine for StreamingLease<'_> {
    type Stream<'a>
        = Stream<'a>
    where
        Self: 'a;

    fn begin_stream(&mut self) -> anyhow::Result<Stream<'_>> {
        Ok(self
            .session()
            .stream(&RunOptions::default(), &StreamOptions::default())?)
    }
}

/// The overlay puts a space between the two texts, so move a word that is only
/// partly committed into the tentative one.
fn split_at_word_boundary(mut committed: String, mut tentative: String) -> (String, String) {
    if !tentative.is_empty() && !tentative.starts_with(char::is_whitespace) {
        let boundary = committed
            .char_indices()
            .rev()
            .find(|(_, c)| c.is_whitespace())
            .map_or(0, |(index, c)| index + c.len_utf8());
        tentative.insert_str(0, &committed.split_off(boundary));
    }
    (committed, tentative)
}

/// Stream one recording. `finish` delivers the recorded audio when it has
/// stopped, and disconnects if the recording is abandoned instead.
///
/// Returns the final text, or `None` if there is none: the recording was
/// abandoned, the model was not ready before it stopped, or streaming failed.
fn stream_worker<E: StreamingEngine, C: Fn(&str) -> String>(
    finish: &mpsc::Receiver<Vec<f32>>,
    interval: Duration,
    mut acquire: impl FnMut() -> Option<E>,
    snapshot: impl Fn(usize) -> Option<AudioSnapshot>,
    cleaner: impl Fn() -> C,
    publish: impl Fn(LiveText),
) -> Option<String> {
    // The model may still be loading. Audio recorded meanwhile is kept by the
    // recorder, so nothing is lost by waiting.
    let mut engine = loop {
        if let Some(engine) = acquire() {
            break engine;
        }
        let Err(RecvTimeoutError::Timeout) = finish.recv_timeout(interval) else {
            return None;
        };
    };
    let mut stream = engine
        .begin_stream()
        .map_err(|error| warn!("Failed to start streaming: {error}"))
        .ok()?;

    let mut fed_samples = 0;
    let mut shown = LiveText::default();
    loop {
        match finish.recv_timeout(interval) {
            Err(RecvTimeoutError::Timeout) => {
                let Some(recorded) = snapshot(fed_samples) else {
                    continue;
                };
                if recorded.samples.is_empty() {
                    continue;
                }
                let (committed, tentative) = stream
                    .feed(&recorded.samples)
                    .map_err(|error| warn!("Streaming transcription failed: {error}"))
                    .ok()?;
                fed_samples = recorded.total_samples;

                let (committed, tentative) = split_at_word_boundary(committed, tentative);
                let clean = cleaner();
                let text = LiveText {
                    committed: clean(&committed),
                    tentative: clean(&tentative),
                };
                if text != shown {
                    shown = text.clone();
                    publish(text);
                }
            }
            Ok(audio) => {
                let rest = audio.get(fed_samples..).unwrap_or_default();
                let fed = if rest.is_empty() {
                    Ok(())
                } else {
                    stream.feed(rest).map(drop)
                };
                return fed
                    .and_then(|()| stream.finalize())
                    .map(|text| cleaner()(&text))
                    .map_err(|error| warn!("Failed to finish streaming: {error}"))
                    .ok();
            }
            Err(RecvTimeoutError::Disconnected) => return None,
        }
    }
}

enum Worker {
    Chunked {
        stop: mpsc::Sender<()>,
        handle: JoinHandle<LiveDictationState>,
    },
    /// Takes the recorded audio once it has stopped. Dropping the sender
    /// abandons the stream.
    Streaming {
        finish: mpsc::Sender<Vec<f32>>,
        handle: JoinHandle<Option<String>>,
    },
}

/// A session that has been told to stop.
pub struct StoppedSession {
    pub session_id: u64,
    worker: Worker,
}

impl StoppedSession {
    /// The transcript of the finished recording, after waiting for any
    /// inference the worker has in progress. Arguments are those of
    /// [`finalize_transcript`].
    pub fn final_transcript<F>(
        self,
        final_samples: Vec<f32>,
        raw_sample_count: usize,
        mut transcribe: F,
    ) -> anyhow::Result<String>
    where
        F: FnMut(Vec<f32>) -> anyhow::Result<String>,
    {
        match self.worker {
            Worker::Chunked { handle, .. } => {
                let state = handle.join().unwrap_or_else(|_| {
                    warn!("The live dictation worker panicked");
                    LiveDictationState::default()
                });
                finalize_transcript(&state, final_samples, raw_sample_count, transcribe)
            }
            Worker::Streaming { finish, handle } => {
                let recorded = final_samples
                    .get(..raw_sample_count)
                    .unwrap_or(&final_samples);
                // Fails only if the worker has already given up.
                let _ = finish.send(recorded.to_vec());
                match handle.join() {
                    Ok(Some(text)) => Ok(text),
                    outcome => {
                        if outcome.is_err() {
                            warn!("The streaming worker panicked");
                        }
                        info!("The recording was not streamed, transcribing in full");
                        transcribe(final_samples)
                    }
                }
            }
        }
    }
}

struct RunningSession {
    id: u64,
    worker: Worker,
}

#[derive(Default)]
struct Sessions {
    last_id: u64,
    /// The session whose worker may publish partials.
    running: Option<RunningSession>,
    /// A stopped session that is still owed its final transcript.
    awaiting_final: Option<u64>,
}

impl Sessions {
    fn is_running(&self, session_id: u64) -> bool {
        matches!(&self.running, Some(session) if session.id == session_id)
    }

    /// Signal the running worker to stop, without waiting for it. A streaming
    /// worker is abandoned if the returned session is dropped.
    fn stop_running(&mut self) -> Option<StoppedSession> {
        let session = self.running.take()?;
        if let Worker::Chunked { stop, .. } = &session.worker {
            let _ = stop.send(());
        }
        Some(StoppedSession {
            session_id: session.id,
            worker: session.worker,
        })
    }
}

/// Owns the background worker of the current live dictation session.
///
/// Events are published while the session lock is held, so nothing from an
/// ended session can be published after `stop` or `cancel` returns.
#[derive(Clone, Default)]
pub struct LiveDictationController {
    sessions: Arc<Mutex<Sessions>>,
}

impl LiveDictationController {
    fn lock(&self) -> MutexGuard<'_, Sessions> {
        self.sessions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Start live dictation for the recording owned by `binding_id`.
    pub fn start(&self, app: &AppHandle, binding_id: &str) {
        let recordings = Arc::clone(&app.state::<Arc<AudioRecordingManager>>());
        let transcriptions = Arc::clone(&app.state::<Arc<TranscriptionManager>>());
        let binding_id = binding_id.to_string();
        let app = app.clone();
        let overlay = app.clone();
        let publish = move |payload| emit_to_overlay(&overlay, payload);

        if transcriptions.is_streaming_model_selected() {
            self.start_streaming_with(
                move |finish, publish| {
                    stream_worker(
                        finish,
                        STREAM_INTERVAL,
                        || transcriptions.try_lease_streaming_session(),
                        |from_sample| recordings.snapshot_samples(&binding_id, from_sample),
                        || {
                            let settings = get_settings(&app);
                            move |text: &str| clean_transcript(text, &settings)
                        },
                        publish,
                    )
                },
                publish,
            );
        } else {
            self.start_with(
                TICK_INTERVAL,
                move |from_sample| recordings.snapshot_samples(&binding_id, from_sample),
                move |audio| transcriptions.transcribe_partial(audio),
                publish,
            );
        }
    }

    /// Replace any running session with the one `spawn` starts.
    fn register(&self, spawn: impl FnOnce(Self, u64) -> Worker) -> u64 {
        // Held until the new session is registered, so its worker sees it.
        let mut sessions = self.lock();
        sessions.stop_running();
        sessions.awaiting_final = None;
        sessions.last_id += 1;
        let session_id = sessions.last_id;
        sessions.running = Some(RunningSession {
            id: session_id,
            worker: spawn(self.clone(), session_id),
        });

        session_id
    }

    fn publish_partial<E>(&self, session_id: u64, text: LiveText, publish: &E)
    where
        E: Fn(LiveTranscriptPayload),
    {
        let sessions = self.lock();
        if sessions.is_running(session_id) {
            publish(LiveTranscriptPayload {
                session_id,
                committed: text.committed,
                tentative: text.tentative,
                is_final: false,
            });
        }
    }

    /// `work` runs [`stream_worker`], whose partials go to the given callback.
    fn start_streaming_with<W, E>(&self, work: W, publish: E) -> u64
    where
        W: FnOnce(&mpsc::Receiver<Vec<f32>>, &dyn Fn(LiveText)) -> Option<String> + Send + 'static,
        E: Fn(LiveTranscriptPayload) + Send + 'static,
    {
        let (finish, finished) = mpsc::channel();
        self.register(|controller, session_id| {
            let handle = thread::spawn(move || {
                work(&finished, &|text| {
                    controller.publish_partial(session_id, text, &publish)
                })
            });
            Worker::Streaming { finish, handle }
        })
    }

    fn start_with<S, T, E>(&self, interval: Duration, snapshot: S, transcribe: T, publish: E) -> u64
    where
        S: Fn(usize) -> Option<AudioSnapshot> + Send + 'static,
        T: Fn(Vec<f32>) -> anyhow::Result<Option<String>> + Send + 'static,
        E: Fn(LiveTranscriptPayload) + Send + 'static,
    {
        let (stop, stop_rx) = mpsc::channel();
        self.register(|controller, session_id| {
            let handle = thread::spawn(move || {
                let mut state = LiveDictationState::default();
                // A slow machine rests at least as long as its last update
                // took, so inference never runs back to back.
                let mut last_duration = Duration::ZERO;
                while let Err(RecvTimeoutError::Timeout) =
                    stop_rx.recv_timeout(interval.max(last_duration))
                {
                    let Some(recorded) = snapshot(state.committed_sample_offset()) else {
                        continue;
                    };
                    let started = Instant::now();
                    let update = state.advance(&recorded, |audio| {
                        if controller.lock().is_running(session_id) {
                            transcribe(audio.to_vec())
                        } else {
                            Ok(None)
                        }
                    });
                    last_duration = started.elapsed();
                    match update {
                        Ok(Some(text)) => controller.publish_partial(session_id, text, &publish),
                        Ok(None) => {}
                        Err(error) => warn!("Live transcription failed: {error}"),
                    }
                }
                state
            });
            Worker::Chunked { stop, handle }
        })
    }

    /// Stop publishing partials, without waiting for the worker. Returns the
    /// session to get the [`final_transcript`](StoppedSession::final_transcript)
    /// from and to pass to [`emit_final`](Self::emit_final), or `None` if none
    /// was running.
    pub fn stop(&self) -> Option<StoppedSession> {
        let mut sessions = self.lock();
        let session = sessions.stop_running()?;
        sessions.awaiting_final = Some(session.session_id);
        Some(session)
    }

    /// Abandon the current session, including any pending final transcript.
    pub fn cancel(&self) {
        let mut sessions = self.lock();
        sessions.stop_running();
        sessions.awaiting_final = None;
    }

    /// Show the finished transcript, unless the session was cancelled or a
    /// newer one has started.
    pub fn emit_final(&self, app: &AppHandle, session_id: u64, final_text: &str) {
        self.finish_with(session_id, final_text, |payload| {
            emit_to_overlay(app, payload)
        });
    }

    fn finish_with<E>(&self, session_id: u64, final_text: &str, publish: E)
    where
        E: FnOnce(LiveTranscriptPayload),
    {
        let mut sessions = self.lock();
        if sessions.awaiting_final != Some(session_id) {
            return;
        }
        sessions.awaiting_final = None;
        publish(LiveTranscriptPayload {
            session_id,
            committed: final_text.to_string(),
            tentative: String::new(),
            is_final: true,
        });
    }
}

fn emit_to_overlay(app: &AppHandle, payload: LiveTranscriptPayload) {
    if let Err(error) = app.emit_to("recording_overlay", "live-transcript", payload) {
        warn!("Failed to send the live transcript to the overlay: {error}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::get_default_settings;

    const SECOND: usize = SAMPLE_RATE;

    /// Audio in which every second holds its own index as the sample value, so
    /// a fake engine can tell which seconds it was given.
    fn numbered_audio(seconds: usize) -> Vec<f32> {
        (0..seconds * SECOND)
            .map(|sample| (sample / SECOND) as f32 / 1000.0)
            .collect()
    }

    /// One word per second of audio that is at least half present.
    fn words_in(audio: &[f32]) -> String {
        audio
            .chunk_by(|a, b| a == b)
            .filter(|run| run.len() >= SECOND / 2)
            .map(|run| format!("w{}", (run[0] * 1000.0).round() as usize))
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn numbered_words(seconds: usize) -> String {
        (0..seconds)
            .map(|second| format!("w{second}"))
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// What the recorder would report for a recording holding `audio`.
    fn recorded(state: &LiveDictationState, audio: &[f32], pauses: &[usize]) -> AudioSnapshot {
        let from = state.committed_sample_offset();
        AudioSnapshot {
            samples: audio[from..].to_vec(),
            total_samples: audio.len(),
            pause_offsets: pauses.iter().copied().filter(|&p| p > from).collect(),
        }
    }

    fn advance(state: &mut LiveDictationState, audio: &[f32]) -> Option<LiveText> {
        advance_with_pauses(state, audio, &[]).0
    }

    /// Also returns the length of each piece of audio that was transcribed.
    fn advance_with_pauses(
        state: &mut LiveDictationState,
        audio: &[f32],
        pauses: &[usize],
    ) -> (Option<LiveText>, Vec<usize>) {
        let snapshot = recorded(state, audio, pauses);
        let mut lengths = Vec::new();
        let text = state
            .advance(&snapshot, |audio| {
                lengths.push(audio.len());
                Ok(Some(words_in(audio)))
            })
            .unwrap();
        (text, lengths)
    }

    #[test]
    fn waits_for_enough_new_audio() {
        let mut state = LiveDictationState::default();
        let audio = numbered_audio(3);

        assert!(advance(&mut state, &audio[..MIN_TOTAL_SAMPLES - 1]).is_none());
        assert_eq!(
            advance(&mut state, &audio[..SECOND]).unwrap().tentative,
            "w0"
        );
        assert!(advance(&mut state, &audio[..SECOND + MIN_NEW_SAMPLES - 1]).is_none());
        assert_eq!(
            advance(&mut state, &audio[..2 * SECOND]).unwrap().tentative,
            "w0 w1"
        );
    }

    #[test]
    fn retries_the_same_audio_while_the_model_is_not_ready() {
        let mut state = LiveDictationState::default();
        let audio = numbered_audio(2);

        let snapshot = recorded(&state, &audio, &[]);
        let skipped = state.advance(&snapshot, |_| Ok(None)).unwrap();
        assert!(skipped.is_none());
        assert_eq!(advance(&mut state, &audio).unwrap().tentative, "w0 w1");
    }

    #[test]
    fn long_recordings_commit_older_audio_without_losing_or_repeating_words() {
        let mut state = LiveDictationState::default();
        let audio = numbered_audio(65);
        let mut largest_window = 0;

        for seconds in 1..=65 {
            let snapshot = recorded(&state, &audio[..seconds * SECOND], &[]);
            let text = state
                .advance(&snapshot, |audio| {
                    largest_window = largest_window.max(audio.len());
                    Ok(Some(words_in(audio)))
                })
                .unwrap()
                .unwrap();
            assert_eq!(
                join_words(&text.committed, &text.tentative),
                numbered_words(seconds)
            );
        }

        assert!(state.committed_sample_offset() > 30 * SECOND);
        assert!(largest_window <= MAX_WINDOW_SAMPLES);
    }

    #[test]
    fn a_large_backlog_is_committed_in_bounded_pieces() {
        let mut state = LiveDictationState::default();
        let audio = numbered_audio(70);
        let mut largest_window = 0;

        let snapshot = recorded(&state, &audio, &[]);
        let text = state
            .advance(&snapshot, |audio| {
                largest_window = largest_window.max(audio.len());
                Ok(Some(words_in(audio)))
            })
            .unwrap()
            .unwrap();

        assert_eq!(
            join_words(&text.committed, &text.tentative),
            numbered_words(70)
        );
        assert!(largest_window <= MAX_WINDOW_SAMPLES);
    }

    #[test]
    fn a_speech_pause_commits_the_audio_before_it_without_overlap() {
        let mut state = LiveDictationState::default();
        let audio = numbered_audio(6);

        // A pause too soon after the start commits nothing.
        let (_, lengths) = advance_with_pauses(&mut state, &audio[..3 * SECOND], &[2 * SECOND]);
        assert_eq!(lengths, [3 * SECOND]);
        assert_eq!(state.committed_sample_offset(), 0);

        let pauses = [2 * SECOND, 4 * SECOND];
        let (text, lengths) = advance_with_pauses(&mut state, &audio, &pauses);
        assert_eq!(lengths, [4 * SECOND, 2 * SECOND]);
        assert_eq!(state.committed_sample_offset(), 4 * SECOND);
        assert!(!state.committed_with_overlap);
        let text = text.unwrap();
        assert_eq!(text.committed, "w0 w1 w2 w3");
        assert_eq!(text.tentative, "w4 w5");
    }

    #[test]
    fn a_pause_at_the_end_of_the_recording_needs_no_tentative_text() {
        let mut state = LiveDictationState::default();
        let audio = numbered_audio(4);

        let (text, lengths) = advance_with_pauses(&mut state, &audio, &[4 * SECOND]);

        assert_eq!(lengths, [4 * SECOND]);
        assert_eq!(text.unwrap().committed, "w0 w1 w2 w3");
        assert_eq!(state.last_tentative_text, "");
        assert_eq!(state.last_transcribed_samples, 4 * SECOND);
    }

    #[test]
    fn a_long_backlog_with_a_pause_stays_in_bounded_pieces() {
        let mut state = LiveDictationState::default();
        let audio = numbered_audio(40);

        let (text, lengths) = advance_with_pauses(&mut state, &audio, &[20 * SECOND]);

        let text = text.unwrap();
        assert_eq!(
            join_words(&text.committed, &text.tentative),
            numbered_words(40)
        );
        assert!(lengths.iter().all(|&length| length <= MAX_WINDOW_SAMPLES));
    }

    #[test]
    fn short_trailing_speech_is_transcribed_once_the_recording_stops_growing() {
        let mut state = LiveDictationState::default();
        let audio = numbered_audio(2);
        let end = SECOND + MIN_NEW_SAMPLES - 1;

        assert!(advance(&mut state, &audio[..SECOND]).is_some());
        assert!(advance(&mut state, &audio[..end]).is_none());
        assert!(advance(&mut state, &audio[..end]).is_some());
        assert_eq!(state.last_transcribed_samples, end);
        // Nothing new is left, so further updates do no work.
        assert!(advance(&mut state, &audio[..end]).is_none());
    }

    /// Finalize, returning the transcript and each piece of audio the
    /// transcriber was given.
    fn finalize(state: &LiveDictationState, audio: &[f32]) -> (String, Vec<Vec<f32>>) {
        let mut calls = Vec::new();
        let text = finalize_transcript(state, audio.to_vec(), audio.len(), |audio| {
            let text = words_in(&audio);
            calls.push(audio);
            Ok(text)
        })
        .unwrap();
        (text, calls)
    }

    #[test]
    fn a_recording_the_partials_cover_is_finished_without_inference() {
        let audio = numbered_audio(6);

        let mut state = LiveDictationState::default();
        advance_with_pauses(&mut state, &audio, &[4 * SECOND]);
        assert_eq!(finalize(&state, &audio), (numbered_words(6), vec![]));

        // Committed right up to the end.
        let mut state = LiveDictationState::default();
        advance_with_pauses(&mut state, &audio, &[6 * SECOND]);
        assert_eq!(finalize(&state, &audio), (numbered_words(6), vec![]));

        // A short recording is compared by its length before padding.
        let short = &audio[..SECOND * 3 / 4];
        let mut state = LiveDictationState::default();
        advance(&mut state, short);
        let mut padded = short.to_vec();
        pad_short_audio(&mut padded);
        let text = finalize_transcript(&state, padded, short.len(), |_| panic!("inference"));
        assert_eq!(text.unwrap(), "w0");
    }

    #[test]
    fn only_the_tail_after_a_pause_commit_is_transcribed() {
        let audio = numbered_audio(8);
        let mut state = LiveDictationState::default();
        advance_with_pauses(&mut state, &audio[..6 * SECOND], &[4 * SECOND]);

        let (text, calls) = finalize(&state, &audio);

        assert_eq!(text, numbered_words(8));
        assert_eq!(calls, [audio[4 * SECOND..].to_vec()]);
    }

    #[test]
    fn only_the_tail_after_an_overlapping_cut_is_transcribed() {
        let audio = numbered_audio(11);
        let mut state = LiveDictationState::default();
        advance(&mut state, &audio[..10 * SECOND]);
        let offset = state.committed_sample_offset();
        assert!(offset > 0);
        assert!(state.committed_with_overlap);

        let (text, calls) = finalize(&state, &audio);

        // The repeated words in the overlap appear once.
        assert_eq!(text, numbered_words(11));
        assert_eq!(calls, [audio[offset..].to_vec()]);
    }

    #[test]
    fn a_short_tail_is_padded() {
        let audio = numbered_audio(5);
        let mut state = LiveDictationState::default();
        advance_with_pauses(&mut state, &audio[..4 * SECOND], &[4 * SECOND]);

        let (_, calls) = finalize(&state, &audio[..4 * SECOND + SECOND / 2]);

        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].len(), SECOND * 5 / 4);
    }

    #[test]
    fn the_whole_recording_is_transcribed_when_the_tail_fails() {
        let audio = numbered_audio(8);
        let mut state = LiveDictationState::default();
        advance_with_pauses(&mut state, &audio[..6 * SECOND], &[4 * SECOND]);
        let mut lengths = Vec::new();

        let text = finalize_transcript(&state, audio.clone(), audio.len(), |audio| {
            lengths.push(audio.len());
            anyhow::ensure!(lengths.len() > 1, "tail failed");
            Ok(words_in(&audio))
        })
        .unwrap();

        assert_eq!(text, numbered_words(8));
        assert_eq!(lengths, [4 * SECOND, 8 * SECOND]);
    }

    #[test]
    fn the_whole_recording_is_transcribed_when_an_overlap_does_not_match() {
        let audio = numbered_audio(21);
        // Every piece of audio is heard as different words.
        let disagreeing = |recorded_samples: usize| {
            let mut state = LiveDictationState::default();
            let snapshot = recorded(&state, &audio[..recorded_samples], &[]);
            let mut calls = 0;
            state
                .advance(&snapshot, |_| {
                    calls += 1;
                    Ok(Some(format!("a{calls} b{calls}")))
                })
                .unwrap();
            assert!(state.committed_with_overlap);
            state
        };
        let finish = |state: &LiveDictationState, samples: usize| {
            let mut lengths = Vec::new();
            let text = finalize_transcript(state, audio[..samples].to_vec(), samples, |audio| {
                lengths.push(audio.len());
                Ok(words_in(&audio))
            })
            .unwrap();
            assert_eq!(text, numbered_words(samples / SECOND));
            lengths
        };

        // One cut: only the text after it disagrees with the committed text.
        let state = disagreeing(10 * SECOND);
        assert!(!state.overlap_merge_uncertain);
        let tail = 11 * SECOND - state.committed_sample_offset();
        assert_eq!(finish(&state, 11 * SECOND), [tail, 11 * SECOND]);
        // The last partial covers the recording but does not match either.
        assert_eq!(finish(&state, 10 * SECOND), [10 * SECOND]);

        // Two cuts that disagree with each other, so the tail is not tried.
        let state = disagreeing(20 * SECOND);
        assert!(state.overlap_merge_uncertain);
        assert_eq!(finish(&state, 21 * SECOND), [21 * SECOND]);
    }

    #[test]
    fn the_whole_recording_is_transcribed_when_it_is_shorter_than_expected() {
        let audio = numbered_audio(6);
        let mut state = LiveDictationState::default();
        advance_with_pauses(&mut state, &audio, &[4 * SECOND]);

        // Shorter than what was committed.
        let (text, calls) = finalize(&state, &audio[..3 * SECOND]);
        assert_eq!(text, numbered_words(3));
        assert_eq!(calls, [audio[..3 * SECOND].to_vec()]);

        // Fewer samples than the recorder claims.
        let short = audio[..5 * SECOND].to_vec();
        let text = finalize_transcript(&state, short, 7 * SECOND, |audio| Ok(words_in(&audio)));
        assert_eq!(text.unwrap(), numbered_words(5));
    }

    #[test]
    fn the_whole_recording_is_transcribed_when_nothing_was_committed() {
        let audio = numbered_audio(3);
        let mut state = LiveDictationState::default();
        advance(&mut state, &audio[..2 * SECOND]);

        let (text, calls) = finalize(&state, &audio);

        assert_eq!(text, numbered_words(3));
        assert_eq!(calls, [audio]);
    }

    #[test]
    fn final_text_follows_the_filler_removal_setting_on_every_path() {
        let mut settings = get_default_settings();
        settings.post_process_enabled = false;
        settings.app_language = "en".to_string();
        let audio = numbered_audio(8);

        for enabled in [true, false] {
            settings.filler_removal_enabled = enabled;
            let transcribe = |_: &[f32]| clean_transcript("um hello", &settings);
            let chunk = if enabled { "hello" } else { "um hello" };
            let live = |recorded_samples: usize, pauses: &[usize]| {
                let mut state = LiveDictationState::default();
                let snapshot = recorded(&state, &audio[..recorded_samples], pauses);
                state
                    .advance(&snapshot, |audio| Ok(Some(transcribe(audio))))
                    .unwrap();
                state
            };
            let finish = |state: LiveDictationState| {
                finalize_transcript(&state, audio.clone(), audio.len(), |audio| {
                    Ok(transcribe(&audio))
                })
                .unwrap()
            };

            // No inference, tail only, and the whole recording.
            assert_eq!(finish(live(audio.len(), &[])), chunk);
            assert_eq!(
                finish(live(6 * SECOND, &[4 * SECOND])),
                format!("{chunk} {chunk}")
            );
            assert_eq!(finish(LiveDictationState::default()), chunk);
        }
    }

    #[test]
    fn overlap_merging_handles_punctuation_and_words_cut_at_the_boundary() {
        let split = |committed, next| split_overlap(committed, next);
        let parts = |kept: &str, added: &str| Merged {
            kept: kept.to_string(),
            added: added.to_string(),
            uncertain: false,
        };

        assert_eq!(
            split("We went to the store.", "The store, and then home"),
            parts("We went to the store.", "and then home")
        );
        // The last committed word was heard only in part.
        assert_eq!(
            split("we went to the sto", "to the store today"),
            parts("we went to the", "store today")
        );
        // So was the first word of the new audio.
        assert_eq!(
            split("we went to the store", "o the store today"),
            parts("we went to the store", "today")
        );
        assert_eq!(
            split("one two", "three four"),
            Merged {
                uncertain: true,
                ..parts("one two", "three four")
            }
        );
        // With one side empty there is nothing to match.
        assert_eq!(split("", "hello"), parts("", "hello"));
        assert_eq!(split("hello", ""), parts("hello", ""));
    }

    #[test]
    fn live_text_follows_the_filler_removal_setting_without_post_processing() {
        let mut settings = get_default_settings();
        settings.post_process_enabled = false;
        settings.app_language = "en".to_string();
        let audio = vec![0.0; SECOND];
        let live = |settings: &crate::settings::AppSettings| {
            let mut state = LiveDictationState::default();
            let snapshot = recorded(&state, &audio, &[]);
            state
                .advance(&snapshot, |_| {
                    Ok(Some(clean_transcript("um hello uh there", settings)))
                })
                .unwrap()
                .unwrap()
                .tentative
        };

        assert_eq!(live(&settings), "hello there");

        settings.filler_removal_enabled = false;
        assert_eq!(live(&settings), "um hello uh there");
    }

    fn start_test_session(
        controller: &LiveDictationController,
    ) -> (u64, mpsc::Receiver<LiveTranscriptPayload>) {
        let (publish, published) = mpsc::channel();
        let session_id = controller.start_with(
            Duration::from_millis(5),
            |from| {
                Some(AudioSnapshot {
                    samples: numbered_audio(1)[from..].to_vec(),
                    total_samples: SECOND,
                    pause_offsets: Vec::new(),
                })
            },
            |audio| Ok(Some(words_in(&audio))),
            move |payload| {
                let _ = publish.send(payload);
            },
        );
        (session_id, published)
    }

    fn stop_id(controller: &LiveDictationController) -> Option<u64> {
        controller.stop().map(|session| session.session_id)
    }

    #[test]
    fn publishes_partials_then_one_final_for_a_stopped_session() {
        let controller = LiveDictationController::default();
        let (session_id, published) = start_test_session(&controller);

        let partial = published.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(partial.session_id, session_id);
        assert_eq!(partial.tentative, "w0");
        assert!(!partial.is_final);

        assert_eq!(stop_id(&controller), Some(session_id));
        assert_eq!(stop_id(&controller), None);
        let mut finals = Vec::new();
        controller.finish_with(session_id, "Done.", |payload| finals.push(payload));
        controller.finish_with(session_id, "Again.", |payload| finals.push(payload));

        assert_eq!(
            finals,
            vec![LiveTranscriptPayload {
                session_id,
                committed: "Done.".to_string(),
                tentative: String::new(),
                is_final: true,
            }]
        );
    }

    #[test]
    fn cancelled_and_replaced_sessions_publish_nothing_more() {
        let controller = LiveDictationController::default();
        let (first, first_published) = start_test_session(&controller);
        let (second, _second_published) = start_test_session(&controller);
        assert!(second > first);

        // Replacing a session ends its worker, which drops the sender.
        let deadline = Instant::now() + Duration::from_secs(2);
        while first_published.recv_timeout(Duration::from_millis(50))
            != Err(RecvTimeoutError::Disconnected)
        {
            assert!(Instant::now() < deadline, "old worker kept running");
        }

        assert_eq!(stop_id(&controller), Some(second));
        controller.cancel();
        controller.finish_with(second, "ignored", |_| panic!("cancelled session"));
        controller.finish_with(first, "ignored", |_| panic!("replaced session"));
    }

    #[test]
    fn stop_does_not_wait_for_an_inference_in_progress() {
        let controller = LiveDictationController::default();
        let (entered_tx, entered) = mpsc::channel();
        let (release, release_rx) = mpsc::channel::<()>();
        let (publish, published) = mpsc::channel();
        controller.start_with(
            Duration::from_millis(5),
            |_| {
                Some(AudioSnapshot {
                    samples: numbered_audio(1),
                    total_samples: SECOND,
                    pause_offsets: Vec::new(),
                })
            },
            move |_| {
                let _ = entered_tx.send(());
                let _ = release_rx.recv();
                Ok(Some("late".to_string()))
            },
            move |payload| {
                let _ = publish.send(payload);
            },
        );

        entered.recv_timeout(Duration::from_secs(2)).unwrap();
        let session = controller.stop().unwrap();
        release.send(()).unwrap();

        // The final transcript uses what the in-flight inference produced,
        // which was not published.
        let text = session.final_transcript(numbered_audio(1), SECOND, |_| panic!("inference"));
        assert_eq!(text.unwrap(), "late");
        assert_eq!(
            published.recv_timeout(Duration::from_secs(2)),
            Err(RecvTimeoutError::Disconnected)
        );
    }

    /// What a fake streaming engine was asked to do.
    #[derive(Default)]
    struct FakeLog {
        feeds: Vec<Vec<f32>>,
        finalized: bool,
        /// The engine was dropped, which returns the real one to the manager.
        returned: bool,
    }

    #[derive(Clone, Copy, PartialEq)]
    enum Fault {
        BeginError,
        FeedError,
        FeedPanic,
    }

    /// A streaming engine that always hears `committed` and `tentative`.
    struct FakeEngine {
        log: Arc<Mutex<FakeLog>>,
        committed: &'static str,
        tentative: &'static str,
        fault: Option<Fault>,
    }

    impl FakeEngine {
        fn new(log: &Arc<Mutex<FakeLog>>) -> Self {
            Self {
                log: Arc::clone(log),
                committed: "um hello ",
                tentative: "uh there",
                fault: None,
            }
        }
    }

    impl Drop for FakeEngine {
        fn drop(&mut self) {
            self.log.lock().unwrap().returned = true;
        }
    }

    impl StreamingEngine for FakeEngine {
        type Stream<'a> = &'a mut FakeEngine;

        fn begin_stream(&mut self) -> anyhow::Result<&mut FakeEngine> {
            anyhow::ensure!(self.fault != Some(Fault::BeginError), "begin failed");
            Ok(self)
        }
    }

    impl StreamingTranscriber for &mut FakeEngine {
        fn feed(&mut self, samples: &[f32]) -> anyhow::Result<(String, String)> {
            assert!(self.fault != Some(Fault::FeedPanic), "feed panicked");
            anyhow::ensure!(self.fault != Some(Fault::FeedError), "feed failed");
            self.log.lock().unwrap().feeds.push(samples.to_vec());
            Ok((self.committed.to_string(), self.tentative.to_string()))
        }

        fn finalize(self) -> anyhow::Result<String> {
            self.log.lock().unwrap().finalized = true;
            Ok(format!("{}{}", self.committed, self.tentative))
        }
    }

    /// Distinct sample values, so the audio fed can be compared exactly.
    fn ramp(length: usize) -> Vec<f32> {
        (0..length).map(|sample| sample as f32).collect()
    }

    fn snapshot_of(length: usize, from: usize) -> AudioSnapshot {
        AudioSnapshot {
            samples: ramp(length).split_off(from),
            total_samples: length,
            pause_offsets: Vec::new(),
        }
    }

    /// Run the streaming worker over a recording that has each of `lengths` in
    /// turn and stops at `final_length`.
    fn stream_recording(
        engine: impl Fn() -> FakeEngine,
        lengths: &[usize],
        final_length: usize,
        clean: impl Fn(&str) -> String,
    ) -> (Option<String>, Vec<LiveText>) {
        let (finish, finished) = mpsc::channel();
        let remaining = std::cell::RefCell::new(lengths.iter());
        let published = std::cell::RefCell::new(Vec::new());
        let text = stream_worker(
            &finished,
            Duration::from_millis(1),
            || Some(engine()),
            |from| match remaining.borrow_mut().next() {
                Some(&length) => Some(snapshot_of(length, from)),
                None => {
                    finish.send(ramp(final_length)).unwrap();
                    None
                }
            },
            || |text: &str| clean(text),
            |text| published.borrow_mut().push(text),
        );
        (text, published.into_inner())
    }

    #[test]
    fn streaming_feeds_every_sample_exactly_once() {
        let log = Arc::default();

        // The second update brings no new audio.
        let (text, published) = stream_recording(
            || FakeEngine::new(&log),
            &[100, 100, 250],
            400,
            str::to_string,
        );

        assert_eq!(text.unwrap(), "um hello uh there");
        // Unchanged text is published only once.
        assert_eq!(published.len(), 1);
        let log = log.lock().unwrap();
        let lengths: Vec<_> = log.feeds.iter().map(Vec::len).collect();
        assert_eq!(lengths, [100, 150, 150]);
        assert_eq!(log.feeds.concat(), ramp(400));
        assert!(log.finalized && log.returned);
    }

    #[test]
    fn stopping_with_everything_fed_only_finalizes() {
        let log = Arc::default();

        stream_recording(|| FakeEngine::new(&log), &[300], 300, str::to_string);

        let log = log.lock().unwrap();
        assert_eq!(log.feeds, [ramp(300)]);
        assert!(log.finalized);
    }

    #[test]
    fn streamed_text_follows_the_filler_removal_setting_without_post_processing() {
        let mut settings = get_default_settings();
        settings.post_process_enabled = false;
        settings.app_language = "en".to_string();

        for (enabled, committed, tentative) in
            [(true, "hello", "there"), (false, "um hello", "uh there")]
        {
            settings.filler_removal_enabled = enabled;
            let log = Arc::default();

            let (text, published) = stream_recording(
                || FakeEngine::new(&log),
                &[100],
                100,
                |text| clean_transcript(text, &settings),
            );

            assert_eq!(
                published,
                [LiveText {
                    committed: committed.to_string(),
                    tentative: tentative.to_string(),
                }]
            );
            assert_eq!(text.unwrap(), format!("{committed} {tentative}"));
        }
    }

    #[test]
    fn a_partly_committed_word_stays_whole() {
        let split = |committed: &str, tentative: &str| {
            split_at_word_boundary(committed.to_string(), tentative.to_string())
        };
        let parts = |a: &str, b: &str| (a.to_string(), b.to_string());

        assert_eq!(split("say hel", "lo there"), parts("say ", "hello there"));
        assert_eq!(split("hel", "lo"), parts("", "hello"));
        assert_eq!(split("say hello", " there"), parts("say hello", " there"));
        assert_eq!(split("say ", "hello"), parts("say ", "hello"));
        assert_eq!(split("say hello", ""), parts("say hello", ""));
    }

    /// Start a streaming session over a 100 sample recording. `ready` says
    /// whether the model is loaded.
    fn start_streaming_session(
        controller: &LiveDictationController,
        log: &Arc<Mutex<FakeLog>>,
        ready: bool,
        fault: Option<Fault>,
    ) -> mpsc::Receiver<LiveTranscriptPayload> {
        let (publish, published) = mpsc::channel();
        let log = Arc::clone(log);
        controller.start_streaming_with(
            move |finish, publish| {
                stream_worker(
                    finish,
                    Duration::from_millis(5),
                    || {
                        ready.then(|| {
                            let mut engine = FakeEngine::new(&log);
                            engine.fault = fault;
                            engine
                        })
                    },
                    |from| Some(snapshot_of(100, from)),
                    || str::to_string,
                    publish,
                )
            },
            move |payload| {
                let _ = publish.send(payload);
            },
        );
        published
    }

    #[test]
    fn a_streamed_recording_finishes_with_only_the_audio_not_yet_fed() {
        let controller = LiveDictationController::default();
        let log = Arc::default();
        let published = start_streaming_session(&controller, &log, true, None);
        let partial = published.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(!partial.is_final);

        let session = controller.stop().unwrap();
        // 160 recorded samples, then padding that is not part of the recording.
        let mut samples = ramp(160);
        samples.resize(200, 0.0);
        let text = session.final_transcript(samples, 160, |_| panic!("batch inference"));

        assert_eq!(text.unwrap(), "um hello uh there");
        let log = log.lock().unwrap();
        assert_eq!(log.feeds, [ramp(100), ramp(160).split_off(100)]);
        assert!(log.finalized && log.returned);
    }

    #[test]
    fn cancelling_a_stream_abandons_it_without_finalizing() {
        let controller = LiveDictationController::default();
        let log: Arc<Mutex<FakeLog>> = Arc::default();
        let published = start_streaming_session(&controller, &log, true, None);
        published.recv_timeout(Duration::from_secs(2)).unwrap();

        controller.cancel();

        // The worker ends, dropping its sender, and publishes nothing more.
        assert_eq!(
            published.recv_timeout(Duration::from_secs(2)),
            Err(RecvTimeoutError::Disconnected)
        );
        let log = log.lock().unwrap();
        assert!(!log.finalized && log.returned);
    }

    /// Stop a streaming session that cannot deliver a transcript and check that
    /// the whole recording is transcribed instead.
    fn assert_transcribed_in_full(ready: bool, fault: Option<Fault>) {
        let controller = LiveDictationController::default();
        let log = Arc::default();
        let _published = start_streaming_session(&controller, &log, ready, fault);

        let session = controller.stop().unwrap();
        let text = session.final_transcript(ramp(160), 160, |audio| {
            assert_eq!(audio, ramp(160));
            Ok("batch".to_string())
        });

        assert_eq!(text.unwrap(), "batch");
        let log = log.lock().unwrap();
        assert!(!log.finalized);
        // An engine that was taken is given back, even after a failure.
        assert_eq!(log.returned, ready);
    }

    #[test]
    fn a_recording_that_could_not_be_streamed_is_transcribed_in_full() {
        // The model never became ready, and the stream failed.
        assert_transcribed_in_full(false, None);
        assert_transcribed_in_full(true, Some(Fault::FeedError));
    }

    #[test]
    fn a_recording_is_transcribed_in_full_when_the_stream_cannot_start() {
        assert_transcribed_in_full(true, Some(Fault::BeginError));
    }

    #[test]
    fn a_recording_is_transcribed_in_full_when_streaming_panics() {
        assert_transcribed_in_full(true, Some(Fault::FeedPanic));
    }

    #[test]
    fn payload_is_camel_case_for_the_overlay() {
        let json = serde_json::to_value(LiveTranscriptPayload {
            session_id: 3,
            committed: "a".to_string(),
            tentative: "b".to_string(),
            is_final: false,
        })
        .unwrap();

        assert_eq!(
            json,
            serde_json::json!({
                "sessionId": 3,
                "committed": "a",
                "tentative": "b",
                "isFinal": false
            })
        );
    }
}
