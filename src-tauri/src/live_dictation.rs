//! Live dictation: while a recording is running, periodically transcribe what
//! has been captured so far and show it in the recording overlay.
//!
//! The partial text is only a preview. The pasted result still comes from one
//! transcription of the whole recording.

use crate::managers::audio::AudioRecordingManager;
use crate::managers::transcription::TranscriptionManager;
use log::warn;
use serde::Serialize;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter, Manager};

const SAMPLE_RATE: usize = 16_000;
/// Do not transcribe until half a second has been captured.
const MIN_TOTAL_SAMPLES: usize = SAMPLE_RATE / 2;
/// Nor again until a further quarter second has arrived.
const MIN_NEW_SAMPLES: usize = SAMPLE_RATE / 4;
/// Longer uncommitted audio than this is split, to keep each update fast.
const MAX_WINDOW_SAMPLES: usize = 12 * SAMPLE_RATE;
/// Roughly how much audio one commit takes off the front of the window.
const COMMIT_SAMPLES: usize = 8 * SAMPLE_RATE;
/// The commit boundary is the quietest frame this far around `COMMIT_SAMPLES`.
const BOUNDARY_SEARCH_SAMPLES: usize = 2 * SAMPLE_RATE;
const BOUNDARY_FRAME_SAMPLES: usize = SAMPLE_RATE * 30 / 1000;
/// Audio transcribed on both sides of a boundary so no word is lost there.
const OVERLAP_SAMPLES: usize = SAMPLE_RATE;
const TICK_INTERVAL: Duration = Duration::from_millis(650);

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LiveTranscriptPayload {
    pub session_id: u64,
    pub committed: String,
    pub tentative: String,
    pub is_final: bool,
}

#[derive(Debug, PartialEq)]
pub struct LiveText {
    pub committed: String,
    pub tentative: String,
}

/// The incremental transcription of one recording.
#[derive(Default)]
pub struct LiveDictationState {
    committed_text: String,
    committed_sample_offset: usize,
    last_total_samples: usize,
}

impl LiveDictationState {
    /// First sample of the recording that the next [`advance`](Self::advance)
    /// needs.
    pub fn committed_sample_offset(&self) -> usize {
        self.committed_sample_offset
    }

    /// Process the recording so far. `window` holds the samples from
    /// [`committed_sample_offset`](Self::committed_sample_offset) to
    /// `total_samples`. `transcribe` returns `None` when it cannot run yet.
    /// Returns the new text, or `None` when there is nothing to update.
    pub fn advance<F>(
        &mut self,
        mut window: &[f32],
        total_samples: usize,
        mut transcribe: F,
    ) -> anyhow::Result<Option<LiveText>>
    where
        F: FnMut(&[f32]) -> anyhow::Result<Option<String>>,
    {
        if total_samples < MIN_TOTAL_SAMPLES
            || total_samples.saturating_sub(self.last_total_samples) < MIN_NEW_SAMPLES
        {
            return Ok(None);
        }

        while window.len() > MAX_WINDOW_SAMPLES {
            let boundary = commit_boundary(window);
            let Some(text) = transcribe(&window[..boundary])? else {
                return Ok(None);
            };
            let (kept, added) = split_overlap(&self.committed_text, &text);
            self.committed_text = join_words(&kept, &added);

            let consumed = boundary - OVERLAP_SAMPLES;
            self.committed_sample_offset += consumed;
            window = &window[consumed..];
        }

        let Some(text) = transcribe(window)? else {
            return Ok(None);
        };
        self.last_total_samples = total_samples;

        let (committed, tentative) = split_overlap(&self.committed_text, &text);
        Ok(Some(LiveText {
            committed,
            tentative,
        }))
    }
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

/// Remove the words that `next` repeats from the end of `committed` because
/// their audio overlapped. Returns the committed text to keep and the new part
/// of `next`.
///
/// A word cut in half at the boundary can be misheard, so up to two trailing
/// committed words and one leading new word may be dropped, but only when at
/// least two words line up.
fn split_overlap(committed: &str, next: &str) -> (String, String) {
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
                return (old[..end].join(" "), new[skipped + length..].join(" "));
            }
        }
    }

    (committed.to_string(), next.trim().to_string())
}

fn join_words(first: &str, second: &str) -> String {
    match (first.is_empty(), second.is_empty()) {
        (true, _) => second.to_string(),
        (_, true) => first.to_string(),
        _ => format!("{first} {second}"),
    }
}

#[derive(Default)]
struct Sessions {
    last_id: u64,
    /// The session whose worker may publish partials, and its stop channel.
    running: Option<(u64, mpsc::Sender<()>)>,
    /// A stopped session that is still owed its final transcript.
    awaiting_final: Option<u64>,
}

impl Sessions {
    fn is_running(&self, session_id: u64) -> bool {
        matches!(&self.running, Some((id, _)) if *id == session_id)
    }

    fn stop_running(&mut self) -> Option<u64> {
        let (session_id, stop) = self.running.take()?;
        let _ = stop.send(());
        Some(session_id)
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

        self.start_with(
            TICK_INTERVAL,
            move |from_sample| recordings.snapshot_samples(&binding_id, from_sample),
            move |audio| transcriptions.transcribe_partial(audio),
            move |payload| emit_to_overlay(&app, payload),
        );
    }

    fn start_with<S, T, E>(&self, interval: Duration, snapshot: S, transcribe: T, publish: E) -> u64
    where
        S: Fn(usize) -> Option<(Vec<f32>, usize)> + Send + 'static,
        T: Fn(Vec<f32>) -> anyhow::Result<Option<String>> + Send + 'static,
        E: Fn(LiveTranscriptPayload) + Send + 'static,
    {
        let (stop_tx, stop_rx) = mpsc::channel();
        let session_id = {
            let mut sessions = self.lock();
            sessions.stop_running();
            sessions.awaiting_final = None;
            sessions.last_id += 1;
            sessions.running = Some((sessions.last_id, stop_tx));
            sessions.last_id
        };

        let controller = self.clone();
        // Not joined: `stop` must not wait for an inference in progress.
        thread::spawn(move || {
            let mut state = LiveDictationState::default();
            // A slow machine rests at least as long as its last update took,
            // so inference never runs back to back.
            let mut last_duration = Duration::ZERO;
            while let Err(RecvTimeoutError::Timeout) =
                stop_rx.recv_timeout(interval.max(last_duration))
            {
                let Some((window, total)) = snapshot(state.committed_sample_offset()) else {
                    continue;
                };
                let started = Instant::now();
                let update = state.advance(&window, total, |audio| {
                    if controller.lock().is_running(session_id) {
                        transcribe(audio.to_vec())
                    } else {
                        Ok(None)
                    }
                });
                last_duration = started.elapsed();
                match update {
                    Ok(Some(text)) => {
                        let sessions = controller.lock();
                        if sessions.is_running(session_id) {
                            publish(LiveTranscriptPayload {
                                session_id,
                                committed: text.committed,
                                tentative: text.tentative,
                                is_final: false,
                            });
                        }
                    }
                    Ok(None) => {}
                    Err(error) => warn!("Live transcription failed: {error}"),
                }
            }
        });

        session_id
    }

    /// Stop publishing partials. Returns the session to pass to
    /// [`emit_final`](Self::emit_final), or `None` if none was running.
    pub fn stop(&self) -> Option<u64> {
        let mut sessions = self.lock();
        let session_id = sessions.stop_running()?;
        sessions.awaiting_final = Some(session_id);
        Some(session_id)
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
    use crate::managers::transcription::clean_transcript;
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

    fn advance(state: &mut LiveDictationState, audio: &[f32]) -> Option<LiveText> {
        let window = &audio[state.committed_sample_offset()..];
        state
            .advance(window, audio.len(), |audio| Ok(Some(words_in(audio))))
            .unwrap()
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

        let skipped = state.advance(&audio, audio.len(), |_| Ok(None)).unwrap();
        assert!(skipped.is_none());
        assert_eq!(advance(&mut state, &audio).unwrap().tentative, "w0 w1");
    }

    #[test]
    fn long_recordings_commit_older_audio_without_losing_or_repeating_words() {
        let mut state = LiveDictationState::default();
        let audio = numbered_audio(65);
        let mut largest_window = 0;

        for seconds in 1..=65 {
            let recorded = &audio[..seconds * SECOND];
            let window = &recorded[state.committed_sample_offset()..];
            let text = state
                .advance(window, recorded.len(), |audio| {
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

        let text = state
            .advance(&audio, audio.len(), |audio| {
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
    fn overlap_merging_handles_punctuation_and_words_cut_at_the_boundary() {
        let split = |committed, next| split_overlap(committed, next);
        let parts = |a: &str, b: &str| (a.to_string(), b.to_string());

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
            parts("one two", "three four")
        );
        assert_eq!(split("", "hello"), parts("", "hello"));
    }

    #[test]
    fn live_text_follows_the_filler_removal_setting_without_post_processing() {
        let mut settings = get_default_settings();
        settings.post_process_enabled = false;
        settings.app_language = "en".to_string();
        let audio = vec![0.0; SECOND];
        let live = |settings: &crate::settings::AppSettings| {
            LiveDictationState::default()
                .advance(&audio, audio.len(), |_| {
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
            |from| Some((numbered_audio(1)[from..].to_vec(), SECOND)),
            |audio| Ok(Some(words_in(&audio))),
            move |payload| {
                let _ = publish.send(payload);
            },
        );
        (session_id, published)
    }

    #[test]
    fn publishes_partials_then_one_final_for_a_stopped_session() {
        let controller = LiveDictationController::default();
        let (session_id, published) = start_test_session(&controller);

        let partial = published.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(partial.session_id, session_id);
        assert_eq!(partial.tentative, "w0");
        assert!(!partial.is_final);

        assert_eq!(controller.stop(), Some(session_id));
        assert_eq!(controller.stop(), None);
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

        assert_eq!(controller.stop(), Some(second));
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
            |_| Some((numbered_audio(1), SECOND)),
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
        assert!(controller.stop().is_some());
        release.send(()).unwrap();

        assert_eq!(
            published.recv_timeout(Duration::from_secs(2)),
            Err(RecvTimeoutError::Disconnected)
        );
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
