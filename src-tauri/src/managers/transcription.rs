use crate::audio_toolkit::apply_custom_words;
use crate::audio_toolkit::text::{apply_filler_removal, filler_language};
use crate::managers::audio::{pad_short_audio, AudioRecordingManager};
use crate::managers::model::{EngineType, ModelManager};
use crate::settings::{get_settings, AppSettings, ModelUnloadTimeout, OrtAcceleratorSetting};
use anyhow::Result;
use log::{debug, error, info, warn};
use serde::Serialize;
use specta::Type;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, TryLockError};
use std::thread;
use std::time::{Duration, SystemTime};
use tauri::{AppHandle, Emitter, Manager};
use transcribe_cpp::{Model, RunOptions, Session};
use transcribe_rs::onnx::{
    parakeet::{ParakeetModel, ParakeetParams, TimestampGranularity},
    Quantization,
};

#[derive(Clone, Debug, Serialize)]
pub struct ModelStateEvent {
    pub event_type: String,
    pub model_id: Option<String>,
    pub model_name: Option<String>,
    pub error: Option<String>,
}

enum LoadedEngine {
    Parakeet(ParakeetModel),
    /// The session keeps its transcribe.cpp model alive.
    ParakeetStreaming(Session),
}

/// Holds the loaded engine while allowing inference to check it out without
/// keeping the mutex locked. A checked-out engine still counts as loaded, and
/// an unload or model switch during inference makes the checked-out one stale.
struct EngineSlot<E> {
    engine: Option<E>,
    generation: u64,
    checked_out: bool,
}

impl<E> EngineSlot<E> {
    fn new() -> Self {
        Self {
            engine: None,
            generation: 0,
            checked_out: false,
        }
    }

    fn is_loaded(&self) -> bool {
        self.engine.is_some() || self.checked_out
    }

    /// Load (`Some`) or unload (`None`) the engine.
    fn replace(&mut self, engine: Option<E>) {
        self.engine = engine;
        self.generation += 1;
        self.checked_out = false;
    }

    fn check_out(&mut self) -> Option<(E, u64)> {
        let engine = self.engine.take()?;
        self.checked_out = true;
        Some((engine, self.generation))
    }

    /// Return a checked-out engine. A stale one is dropped.
    fn check_in(&mut self, engine: E, generation: u64) {
        if generation == self.generation {
            self.engine = Some(engine);
            self.checked_out = false;
        }
    }

    /// Forget a checked-out engine that must not be reused. Returns false if it
    /// was already replaced.
    fn discard(&mut self, generation: u64) -> bool {
        if generation != self.generation {
            return false;
        }
        self.replace(None);
        true
    }
}

/// Local text cleanup shared by live partials and final transcripts. It does
/// not depend on LLM post-processing.
pub(crate) fn clean_transcript(text: &str, settings: &AppSettings) -> String {
    // Apply word correction if custom words are configured
    let corrected = if settings.custom_words.is_empty() {
        text.to_string()
    } else {
        apply_custom_words(
            text,
            &settings.custom_words,
            settings.word_correction_threshold,
        )
    };

    // Filter out filler words and hallucinations
    apply_filler_removal(
        &corrected,
        settings.filler_removal_enabled,
        filler_language(&settings.selected_language, &settings.app_language),
        &settings.custom_filler_words,
    )
}

/// RAII guard that clears the `is_loading` flag and notifies waiters on drop.
/// Ensures the loading flag is always reset, even on early returns or panics.
pub struct LoadingGuard {
    is_loading: Arc<Mutex<bool>>,
    loading_condvar: Arc<Condvar>,
}

impl Drop for LoadingGuard {
    fn drop(&mut self) {
        let mut is_loading = self.is_loading.lock().unwrap();
        *is_loading = false;
        self.loading_condvar.notify_all();
    }
}

/// The streaming engine, checked out for one live recording. It holds the
/// inference lock, so no other transcription runs until this is dropped, which
/// returns the engine. One that was unloaded or switched meanwhile is freed.
pub struct StreamingLease<'a> {
    manager: &'a TranscriptionManager,
    session: Option<Session>,
    generation: u64,
    _inference: MutexGuard<'a, ()>,
}

impl StreamingLease<'_> {
    pub fn session(&mut self) -> &mut Session {
        self.session.as_mut().expect("present until the drop")
    }
}

impl Drop for StreamingLease<'_> {
    fn drop(&mut self) {
        let Some(session) = self.session.take() else {
            return;
        };
        if thread::panicking() {
            self.manager
                .discard_panicked_engine(self.generation, "Panic during live streaming");
        } else {
            self.manager
                .lock_engine()
                .check_in(LoadedEngine::ParakeetStreaming(session), self.generation);
            self.manager.touch_activity();
        }
    }
}

#[derive(Clone)]
pub struct TranscriptionManager {
    engine: Arc<Mutex<EngineSlot<LoadedEngine>>>,
    /// Serialises model loading and inference between live partials, final
    /// transcriptions, imports and retries.
    inference_lock: Arc<Mutex<()>>,
    model_manager: Arc<ModelManager>,
    app_handle: AppHandle,
    current_model_id: Arc<Mutex<Option<String>>>,
    last_activity: Arc<AtomicU64>,
    shutdown_signal: Arc<AtomicBool>,
    watcher_handle: Arc<Mutex<Option<thread::JoinHandle<()>>>>,
    is_loading: Arc<Mutex<bool>>,
    loading_condvar: Arc<Condvar>,
}

impl TranscriptionManager {
    pub fn new(app_handle: &AppHandle, model_manager: Arc<ModelManager>) -> Result<Self> {
        // Send transcribe.cpp diagnostics to the app log instead of stderr.
        transcribe_cpp::init_logging();

        let manager = Self {
            engine: Arc::new(Mutex::new(EngineSlot::new())),
            inference_lock: Arc::new(Mutex::new(())),
            model_manager,
            app_handle: app_handle.clone(),
            current_model_id: Arc::new(Mutex::new(None)),
            last_activity: Arc::new(AtomicU64::new(Self::now_ms())),
            shutdown_signal: Arc::new(AtomicBool::new(false)),
            watcher_handle: Arc::new(Mutex::new(None)),
            is_loading: Arc::new(Mutex::new(false)),
            loading_condvar: Arc::new(Condvar::new()),
        };

        // Start the idle watcher
        {
            let app_handle_cloned = app_handle.clone();
            let manager_cloned = manager.clone();
            let shutdown_signal = manager.shutdown_signal.clone();
            let handle = thread::spawn(move || {
                debug!("Idle watcher thread started");
                while !shutdown_signal.load(Ordering::Relaxed) {
                    thread::sleep(Duration::from_secs(10)); // Check every 10 seconds

                    // Check shutdown signal again after sleep
                    if shutdown_signal.load(Ordering::Relaxed) {
                        break;
                    }

                    let settings = get_settings(&app_handle_cloned);
                    let timeout = settings.model_unload_timeout;

                    // Skip Immediately — that variant is handled by
                    // maybe_unload_immediately() after each transcription.
                    // Treating it as 0s here would unload the model mid-recording.
                    if timeout == ModelUnloadTimeout::Immediately {
                        continue;
                    }

                    // While recording, keep the idle timer fresh so the
                    // model is never unloaded mid-session.
                    let is_recording = app_handle_cloned
                        .try_state::<Arc<AudioRecordingManager>>()
                        .map_or(false, |a| a.is_recording());
                    let is_transcribing = matches!(
                        manager_cloned.inference_lock.try_lock(),
                        Err(std::sync::TryLockError::WouldBlock)
                    );
                    if is_recording || is_transcribing {
                        manager_cloned.touch_activity();
                        continue;
                    }

                    if let Some(limit_seconds) = timeout.to_seconds() {
                        let last = manager_cloned.last_activity.load(Ordering::Relaxed);
                        let now_ms = TranscriptionManager::now_ms();
                        let idle_ms = now_ms.saturating_sub(last);
                        let limit_ms = limit_seconds * 1000;

                        if idle_ms > limit_ms {
                            // idle -> unload
                            if manager_cloned.is_model_loaded() {
                                let unload_start = std::time::Instant::now();
                                info!(
                                    "Model idle for {}s (limit: {}s), unloading",
                                    idle_ms / 1000,
                                    limit_seconds
                                );
                                match manager_cloned.unload_model() {
                                    Ok(()) => {
                                        let unload_duration = unload_start.elapsed();
                                        info!(
                                            "Model unloaded due to inactivity (took {}ms)",
                                            unload_duration.as_millis()
                                        );
                                    }
                                    Err(e) => {
                                        error!("Failed to unload idle model: {}", e);
                                    }
                                }
                            }
                        }
                    }
                }
                debug!("Idle watcher thread shutting down gracefully");
            });
            *manager.watcher_handle.lock().unwrap() = Some(handle);
        }

        Ok(manager)
    }

    /// Lock the engine mutex, recovering from poison if a previous transcription panicked.
    fn lock_engine(&self) -> MutexGuard<'_, EngineSlot<LoadedEngine>> {
        self.engine.lock().unwrap_or_else(|poisoned| {
            warn!("Engine mutex was poisoned by a previous panic, recovering");
            poisoned.into_inner()
        })
    }

    fn lock_inference(&self) -> MutexGuard<'_, ()> {
        self.inference_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn is_model_loaded(&self) -> bool {
        self.lock_engine().is_loaded()
    }

    pub fn is_model_loading(&self) -> bool {
        *self
            .is_loading
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn is_model_loaded_for(&self, model_id: &str) -> bool {
        self.get_current_model().as_deref() == Some(model_id) && self.is_model_loaded()
    }

    /// Atomically check whether a model load is in progress and, if not, mark
    /// one as starting. Returns a [`LoadingGuard`] whose [`Drop`] impl will
    /// clear the flag and wake waiters. Returns `None` if a load is already in
    /// progress.
    pub fn try_start_loading(&self) -> Option<LoadingGuard> {
        let mut is_loading = self.is_loading.lock().unwrap();
        if *is_loading {
            return None;
        }
        *is_loading = true;
        Some(LoadingGuard {
            is_loading: self.is_loading.clone(),
            loading_condvar: self.loading_condvar.clone(),
        })
    }

    pub fn unload_model(&self) -> Result<()> {
        let unload_start = std::time::Instant::now();
        debug!("Starting to unload model");

        {
            let mut engine = self.lock_engine();
            // Dropping the engine frees all resources
            engine.replace(None);
        }
        {
            let mut current_model = self.current_model_id.lock().unwrap();
            *current_model = None;
        }

        // Emit unloaded event
        let _ = self.app_handle.emit(
            "model-state-changed",
            ModelStateEvent {
                event_type: "unloaded".to_string(),
                model_id: None,
                model_name: None,
                error: None,
            },
        );

        let unload_duration = unload_start.elapsed();
        debug!(
            "Model unloaded manually (took {}ms)",
            unload_duration.as_millis()
        );
        Ok(())
    }

    fn now_ms() -> u64 {
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_millis() as u64
    }

    /// Reset the idle timer to now.
    fn touch_activity(&self) {
        self.last_activity.store(Self::now_ms(), Ordering::Relaxed);
    }

    /// Unloads the model immediately if the setting is enabled and the model is loaded
    pub fn maybe_unload_immediately(&self, context: &str) {
        let settings = get_settings(&self.app_handle);
        if settings.model_unload_timeout == ModelUnloadTimeout::Immediately
            && self.is_model_loaded()
        {
            info!("Immediately unloading model after {}", context);
            if let Err(e) = self.unload_model() {
                warn!("Failed to immediately unload model: {}", e);
            }
        }
    }

    pub fn load_model(&self, model_id: &str) -> Result<()> {
        let load_start = std::time::Instant::now();
        debug!("Starting to load model: {}", model_id);

        // Emit loading started event
        let _ = self.app_handle.emit(
            "model-state-changed",
            ModelStateEvent {
                event_type: "loading_started".to_string(),
                model_id: Some(model_id.to_string()),
                model_name: None,
                error: None,
            },
        );

        let model_info = self
            .model_manager
            .get_model_info(model_id)
            .ok_or_else(|| anyhow::anyhow!("Model not found: {}", model_id))?;

        if !model_info.is_downloaded {
            let error_msg = "Model not downloaded";
            let _ = self.app_handle.emit(
                "model-state-changed",
                ModelStateEvent {
                    event_type: "loading_failed".to_string(),
                    model_id: Some(model_id.to_string()),
                    model_name: Some(model_info.name.clone()),
                    error: Some(error_msg.to_string()),
                },
            );
            return Err(anyhow::anyhow!(error_msg));
        }

        let model_path = self.model_manager.get_model_path(model_id)?;

        // Create appropriate engine based on model type
        let emit_loading_failed = |error_msg: &str| {
            let _ = self.app_handle.emit(
                "model-state-changed",
                ModelStateEvent {
                    event_type: "loading_failed".to_string(),
                    model_id: Some(model_id.to_string()),
                    model_name: Some(model_info.name.clone()),
                    error: Some(error_msg.to_string()),
                },
            );
        };

        let loaded_engine = match model_info.engine_type {
            EngineType::Parakeet => ParakeetModel::load(&model_path, &Quantization::Int8)
                .map(LoadedEngine::Parakeet)
                .map_err(|e| e.to_string()),
            EngineType::ParakeetStreaming => Model::load(&model_path)
                .and_then(|model| model.session())
                .map(LoadedEngine::ParakeetStreaming)
                .map_err(|e| e.to_string()),
        }
        .map_err(|e| {
            let error_msg = format!("Failed to load parakeet model {}: {}", model_id, e);
            emit_loading_failed(&error_msg);
            anyhow::anyhow!(error_msg)
        })?;

        // Update the current engine and model ID
        {
            let mut engine = self.lock_engine();
            engine.replace(Some(loaded_engine));
        }
        {
            let mut current_model = self.current_model_id.lock().unwrap();
            *current_model = Some(model_id.to_string());
        }

        // Reset idle timer so the watcher doesn't immediately unload a just-loaded model
        self.touch_activity();

        // Emit loading completed event
        let _ = self.app_handle.emit(
            "model-state-changed",
            ModelStateEvent {
                event_type: "loading_completed".to_string(),
                model_id: Some(model_id.to_string()),
                model_name: Some(model_info.name.clone()),
                error: None,
            },
        );

        let load_duration = load_start.elapsed();
        debug!(
            "Successfully loaded transcription model: {} (took {}ms)",
            model_id,
            load_duration.as_millis()
        );
        Ok(())
    }

    /// Load a model without allowing a panic in the inference backend to leave
    /// the manager permanently stuck in its loading state.
    fn load_model_safely(&self, model_id: &str) -> Result<()> {
        match catch_unwind(AssertUnwindSafe(|| self.load_model(model_id))) {
            Ok(result) => result,
            Err(payload) => {
                let panic_message = if let Some(message) = payload.downcast_ref::<&str>() {
                    (*message).to_string()
                } else if let Some(message) = payload.downcast_ref::<String>() {
                    message.clone()
                } else {
                    "unknown panic".to_string()
                };
                let error_message = format!("Model loader panicked: {panic_message}");
                let model_name = self
                    .model_manager
                    .get_model_info(model_id)
                    .map(|model| model.name);
                let _ = self.app_handle.emit(
                    "model-state-changed",
                    ModelStateEvent {
                        event_type: "loading_failed".to_string(),
                        model_id: Some(model_id.to_string()),
                        model_name,
                        error: Some(error_message.clone()),
                    },
                );
                Err(anyhow::anyhow!(error_message))
            }
        }
    }

    /// Ensure the selected model is ready. If another thread is loading it,
    /// wait for that attempt; otherwise load it on the current thread.
    pub fn ensure_model_loaded(&self) -> Result<()> {
        let model_id = get_settings(&self.app_handle).selected_model;
        if model_id.trim().is_empty() {
            return Err(anyhow::anyhow!(
                "No transcription model is selected. Please select a downloaded model."
            ));
        }

        if self.is_model_loaded_for(&model_id) {
            return Ok(());
        }

        if let Some(_loading_guard) = self.try_start_loading() {
            self.load_model_safely(&model_id)?;
        } else {
            let mut is_loading = self
                .is_loading
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            while *is_loading {
                is_loading = self
                    .loading_condvar
                    .wait(is_loading)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            }
        }

        if self.is_model_loaded_for(&model_id) {
            Ok(())
        } else {
            Err(anyhow::anyhow!(
                "The selected transcription model '{}' failed to load.",
                model_id
            ))
        }
    }

    /// Kicks off selected-model loading in a background thread. The loading
    /// guard is moved into the thread so it always resets the state and wakes
    /// waiters, including when the model backend panics.
    pub fn initiate_model_load(&self) {
        let model_id = get_settings(&self.app_handle).selected_model;
        if model_id.trim().is_empty() || self.is_model_loaded_for(&model_id) {
            return;
        }

        let Some(loading_guard) = self.try_start_loading() else {
            return;
        };

        let self_clone = self.clone();
        thread::spawn(move || {
            let _loading_guard = loading_guard;
            if let Err(e) = self_clone.load_model_safely(&model_id) {
                error!("Failed to load model '{}': {}", model_id, e);
            }
        });
    }

    pub fn get_current_model(&self) -> Option<String> {
        let current_model = self.current_model_id.lock().unwrap();
        current_model.clone()
    }

    pub fn transcribe(&self, audio: Vec<f32>) -> Result<String> {
        #[cfg(debug_assertions)]
        if std::env::var("HANDY_FORCE_TRANSCRIPTION_FAILURE").is_ok() {
            return Err(anyhow::anyhow!(
                "Simulated transcription failure (HANDY_FORCE_TRANSCRIPTION_FAILURE)"
            ));
        }

        // Update last activity timestamp
        self.touch_activity();

        let st = std::time::Instant::now();

        debug!("Audio vector length: {}", audio.len());

        if audio.is_empty() {
            debug!("Empty audio vector");
            self.maybe_unload_immediately("empty audio");
            return Ok(String::new());
        }

        let _inference = self.lock_inference();

        // Never enter inference without the selected model. This also makes
        // direct callers (imports and retries) safe even if they forgot to
        // start a background preload first.
        self.ensure_model_loaded()?;

        // Get current settings for configuration
        let settings = get_settings(&self.app_handle);

        let raw_text = self.run_inference(&audio)?;
        let final_result = clean_transcript(&raw_text, &settings);

        let et = std::time::Instant::now();
        let translation_note = if settings.translate_to_english {
            " (translated)"
        } else {
            ""
        };
        info!(
            "Transcription completed in {}ms{}",
            (et - st).as_millis(),
            translation_note
        );

        if final_result.is_empty() {
            info!("Transcription result is empty");
        } else {
            info!("Transcription result: {}", final_result);
        }

        self.maybe_unload_immediately("transcription");

        Ok(final_result)
    }

    /// Transcribe a snapshot of an in-progress recording. Returns `Ok(None)`
    /// without loading anything when no model is ready, and never unloads it.
    pub fn transcribe_partial(&self, mut audio: Vec<f32>) -> Result<Option<String>> {
        if audio.is_empty() || !self.is_model_loaded() {
            return Ok(None);
        }

        let _inference = self.lock_inference();
        // The model may have been unloaded while we waited.
        if !self.is_model_loaded() {
            return Ok(None);
        }
        self.touch_activity();

        // Match the padding applied to short final recordings.
        pad_short_audio(&mut audio);

        let settings = get_settings(&self.app_handle);
        let raw_text = self.run_inference(&audio)?;
        Ok(Some(clean_transcript(&raw_text, &settings)))
    }

    /// Whether the selected model transcribes audio as it arrives.
    pub fn is_streaming_model_selected(&self) -> bool {
        let model_id = get_settings(&self.app_handle).selected_model;
        self.model_manager
            .get_model_info(&model_id)
            .is_some_and(|model| model.supports_streaming)
    }

    /// Check out the selected streaming engine for a live recording. Returns
    /// `None` without waiting while it is not loaded or something else is
    /// transcribing.
    pub fn try_lease_streaming_session(&self) -> Option<StreamingLease<'_>> {
        let inference = match self.inference_lock.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => return None,
        };
        if !self.is_model_loaded_for(&get_settings(&self.app_handle).selected_model) {
            return None;
        }

        let mut slot = self.lock_engine();
        if !matches!(slot.engine, Some(LoadedEngine::ParakeetStreaming(_))) {
            return None;
        }
        let Some((LoadedEngine::ParakeetStreaming(session), generation)) = slot.check_out() else {
            return None;
        };
        drop(slot);
        self.touch_activity();

        Some(StreamingLease {
            manager: self,
            session: Some(session),
            generation,
            _inference: inference,
        })
    }

    /// Forget an engine that panicked, unless it was already replaced.
    fn discard_panicked_engine(&self, generation: u64, reason: &str) {
        error!("{reason}. Model has been unloaded.");
        if !self.lock_engine().discard(generation) {
            return;
        }

        // Clear the model ID so it will be reloaded on next attempt
        let mut current_model = self
            .current_model_id
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *current_model = None;
        drop(current_model);

        let _ = self.app_handle.emit(
            "model-state-changed",
            ModelStateEvent {
                event_type: "unloaded".to_string(),
                model_id: None,
                model_name: None,
                error: Some(reason.to_string()),
            },
        );
    }

    /// Run the engine over `audio`. The caller must hold `inference_lock`.
    fn run_inference(&self, audio: &[f32]) -> Result<String> {
        // Take the engine out so we own it during transcription. No mutex is
        // held during the engine call.
        // If the engine panics, we simply don't put it back (effectively unloading it)
        // instead of poisoning the mutex.
        let checked_out = self.lock_engine().check_out();
        let Some((mut engine, generation)) = checked_out else {
            return Err(anyhow::anyhow!(
                "Model failed to load after auto-load attempt. Please check your model settings."
            ));
        };

        // Perform transcription with the appropriate engine.
        // Parakeet handles language internally via its built-in model.
        // We use catch_unwind to prevent engine panics from poisoning the mutex,
        // which would make the app hang indefinitely on subsequent operations.
        let transcribe_result = catch_unwind(AssertUnwindSafe(|| -> Result<String> {
            match &mut engine {
                LoadedEngine::Parakeet(parakeet_engine) => {
                    let params = ParakeetParams {
                        timestamp_granularity: Some(TimestampGranularity::Segment),
                        ..Default::default()
                    };
                    parakeet_engine
                        .transcribe_with(audio, &params)
                        .map(|result| result.text)
                        .map_err(|e| anyhow::anyhow!("Parakeet transcription failed: {}", e))
                }
                LoadedEngine::ParakeetStreaming(session) => session
                    .run(audio, &RunOptions::default())
                    .map(|transcript| transcript.text)
                    .map_err(|e| anyhow::anyhow!("Parakeet transcription failed: {}", e)),
            }
        }));

        match transcribe_result {
            Ok(inner_result) => {
                // Success or normal error — put the engine back
                self.lock_engine().check_in(engine, generation);
                inner_result
            }
            Err(panic_payload) => {
                // Engine panicked — do NOT put it back (it's in an unknown state).
                // The engine is dropped here, effectively unloading it.
                let panic_msg = if let Some(s) = panic_payload.downcast_ref::<&str>() {
                    s.to_string()
                } else if let Some(s) = panic_payload.downcast_ref::<String>() {
                    s.clone()
                } else {
                    "unknown panic".to_string()
                };
                self.discard_panicked_engine(
                    generation,
                    &format!("Transcription engine panicked: {panic_msg}"),
                );

                Err(anyhow::anyhow!(
                    "Transcription engine panicked: {}. The model has been unloaded and will reload on next attempt.",
                    panic_msg
                ))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::get_default_settings;

    #[test]
    fn checked_out_engine_still_counts_as_loaded() {
        let mut slot = EngineSlot::new();
        assert!(!slot.is_loaded());
        slot.replace(Some("a"));

        let (engine, generation) = slot.check_out().unwrap();
        assert!(slot.is_loaded());
        slot.check_in(engine, generation);
        assert_eq!(slot.engine, Some("a"));
    }

    #[test]
    fn unload_or_switch_during_inference_drops_the_stale_engine() {
        let mut slot = EngineSlot::new();
        slot.replace(Some("a"));
        let (engine, generation) = slot.check_out().unwrap();
        slot.replace(None);
        assert!(!slot.is_loaded());
        slot.check_in(engine, generation);
        assert!(!slot.is_loaded());

        slot.replace(Some("a"));
        let (engine, generation) = slot.check_out().unwrap();
        slot.replace(Some("b"));
        slot.check_in(engine, generation);
        assert_eq!(slot.engine, Some("b"));
        assert!(!slot.discard(generation));
        assert!(slot.is_loaded());
    }

    #[test]
    fn filler_removal_works_without_post_processing() {
        let mut settings = get_default_settings();
        settings.post_process_enabled = false;
        settings.app_language = "en".to_string();
        let text = "um so uh this works";

        assert_eq!(clean_transcript(text, &settings), "so this works");

        settings.filler_removal_enabled = false;
        assert_eq!(clean_transcript(text, &settings), text);
    }

    #[test]
    fn filler_language_follows_the_spoken_language() {
        let mut settings = get_default_settings();
        settings.app_language = "en".to_string();
        settings.selected_language = "pt".to_string();

        // "um" is a real word in Portuguese.
        assert_eq!(
            clean_transcript("um gato bonito", &settings),
            "um gato bonito"
        );

        settings.selected_language = "auto".to_string();
        assert_eq!(clean_transcript("um gato bonito", &settings), "gato bonito");
    }
}

/// Apply the user's accelerator preferences to the transcribe-rs global atomics.
/// Called on startup and whenever the user changes the setting.
pub fn apply_accelerator_settings(app: &tauri::AppHandle) {
    use transcribe_rs::accel;

    let settings = get_settings(app);

    // Only ORT accelerator is relevant for Parakeet (ONNX Runtime) models
    let ort_pref = match settings.ort_accelerator {
        OrtAcceleratorSetting::Auto => accel::OrtAccelerator::Auto,
        OrtAcceleratorSetting::Cpu => accel::OrtAccelerator::CpuOnly,
        OrtAcceleratorSetting::Cuda => accel::OrtAccelerator::Cuda,
        OrtAcceleratorSetting::DirectMl => accel::OrtAccelerator::DirectMl,
        OrtAcceleratorSetting::Rocm => accel::OrtAccelerator::Rocm,
    };
    accel::set_ort_accelerator(ort_pref);
    info!("ORT accelerator set to: {}", ort_pref);
}

#[derive(Serialize, Clone, Debug, Type)]
pub struct AvailableAccelerators {
    pub ort: Vec<String>,
}

/// Return which accelerators are compiled into this build.
/// Only ORT accelerators are available in this Parakeet-only build.
pub fn get_available_accelerators() -> AvailableAccelerators {
    use transcribe_rs::accel::OrtAccelerator;

    let ort_options: Vec<String> = OrtAccelerator::available()
        .into_iter()
        .map(|a| a.to_string())
        .collect();

    AvailableAccelerators { ort: ort_options }
}

impl Drop for TranscriptionManager {
    fn drop(&mut self) {
        // Skip shutdown unless this is the very last clone. TranscriptionManager
        // is cloned by initiate_model_load() and the watcher thread — those
        // clones dropping must not kill the watcher. The watcher thread holds
        // its own clone, so engine's strong_count is always >= 2 while the
        // watcher is alive. When it reaches 1, only this instance remains
        // and we can safely shut down.
        if Arc::strong_count(&self.engine) > 1 {
            return;
        }

        // Signal the watcher thread to shutdown
        self.shutdown_signal.store(true, Ordering::Relaxed);

        // Wait for the thread to finish gracefully
        if let Some(handle) = self.watcher_handle.lock().unwrap().take() {
            if let Err(e) = handle.join() {
                warn!("Failed to join idle watcher thread: {:?}", e);
            } else {
                debug!("Idle watcher thread joined successfully");
            }
        }
    }
}
