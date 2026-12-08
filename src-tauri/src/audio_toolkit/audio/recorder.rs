use std::{
    io::Error,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc, Mutex,
    },
    time::Duration,
};

use cpal::{
    traits::{DeviceTrait, HostTrait, StreamTrait},
    Device, Sample, SizedSample,
};

use crate::audio_toolkit::{
    audio::{AudioVisualiser, FrameResampler},
    constants,
    vad::{self, VadFrame},
    VoiceActivityDetector,
};

enum Cmd {
    Start,
    Stop(mpsc::Sender<Vec<f32>>),
    /// Copy the samples recorded so far, from `from_sample` on, without
    /// draining them.
    Snapshot {
        from_sample: usize,
        reply: mpsc::Sender<AudioSnapshot>,
    },
    Shutdown,
}

enum AudioChunk {
    Samples(Vec<f32>),
    EndOfStream,
}

/// The recording in progress, as seen from some sample offset.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AudioSnapshot {
    /// The samples from the requested offset on.
    pub samples: Vec<f32>,
    /// Length of the whole recording so far.
    pub total_samples: usize,
    /// Places after the requested offset where speech stopped, as offsets into
    /// the whole recording.
    pub pause_offsets: Vec<usize>,
}

/// What the consumer has kept of the recording in progress.
#[derive(Default)]
struct Capture {
    processed_samples: Vec<f32>,
    pause_offsets: Vec<usize>,
    was_in_speech: bool,
}

impl Capture {
    fn clear(&mut self) {
        self.processed_samples.clear();
        self.pause_offsets.clear();
        self.was_in_speech = false;
    }

    fn snapshot(&self, from_sample: usize) -> AudioSnapshot {
        AudioSnapshot {
            samples: self
                .processed_samples
                .get(from_sample..)
                .unwrap_or_default()
                .to_vec(),
            total_samples: self.processed_samples.len(),
            pause_offsets: self
                .pause_offsets
                .iter()
                .copied()
                .filter(|&offset| offset > from_sample)
                .collect(),
        }
    }
}

pub struct AudioRecorder {
    device: Option<Device>,
    cmd_tx: Option<mpsc::Sender<Cmd>>,
    worker_handle: Option<std::thread::JoinHandle<()>>,
    vad: Option<Arc<Mutex<Box<dyn vad::VoiceActivityDetector>>>>,
    level_cb: Option<Arc<dyn Fn(Vec<f32>) + Send + Sync + 'static>>,
}

impl AudioRecorder {
    pub fn new() -> Result<Self, Box<dyn std::error::Error>> {
        Ok(AudioRecorder {
            device: None,
            cmd_tx: None,
            worker_handle: None,
            vad: None,
            level_cb: None,
        })
    }

    pub fn with_vad(mut self, vad: Box<dyn VoiceActivityDetector>) -> Self {
        self.vad = Some(Arc::new(Mutex::new(vad)));
        self
    }

    pub fn with_level_callback<F>(mut self, cb: F) -> Self
    where
        F: Fn(Vec<f32>) + Send + Sync + 'static,
    {
        self.level_cb = Some(Arc::new(cb));
        self
    }

    pub fn open(&mut self, device: Option<Device>) -> Result<(), Box<dyn std::error::Error>> {
        if self.worker_handle.is_some() {
            return Ok(()); // already open
        }

        let (sample_tx, sample_rx) = mpsc::channel::<AudioChunk>();
        let (cmd_tx, cmd_rx) = mpsc::channel::<Cmd>();
        let (init_tx, init_rx) = mpsc::sync_channel::<Result<(), String>>(1);

        let host = crate::audio_toolkit::get_cpal_host();
        let device = match device {
            Some(dev) => dev,
            None => host
                .default_input_device()
                .ok_or_else(|| Error::new(std::io::ErrorKind::NotFound, "No input device found"))?,
        };

        let thread_device = device.clone();
        let vad = self.vad.clone();
        // Move the optional level callback into the worker thread
        let level_cb = self.level_cb.clone();

        let worker = std::thread::spawn(move || {
            let stop_flag = Arc::new(AtomicBool::new(false));
            let stop_flag_for_stream = stop_flag.clone();
            let init_result = (|| -> Result<(cpal::Stream, u32), String> {
                let config = AudioRecorder::get_preferred_config(&thread_device)
                    .map_err(|e| format!("Failed to fetch preferred config: {e}"))?;

                let sample_rate = config.sample_rate().0;
                let channels = config.channels() as usize;

                log::info!(
                    "Using device: {:?}\nSample rate: {}\nChannels: {}\nFormat: {:?}",
                    thread_device.name(),
                    sample_rate,
                    channels,
                    config.sample_format()
                );

                let stream = match config.sample_format() {
                    cpal::SampleFormat::U8 => AudioRecorder::build_stream::<u8>(
                        &thread_device,
                        &config,
                        sample_tx,
                        channels,
                        stop_flag_for_stream,
                    )
                    .map_err(|e| format!("Failed to build input stream: {e}"))?,
                    cpal::SampleFormat::I8 => AudioRecorder::build_stream::<i8>(
                        &thread_device,
                        &config,
                        sample_tx,
                        channels,
                        stop_flag_for_stream,
                    )
                    .map_err(|e| format!("Failed to build input stream: {e}"))?,
                    cpal::SampleFormat::I16 => AudioRecorder::build_stream::<i16>(
                        &thread_device,
                        &config,
                        sample_tx,
                        channels,
                        stop_flag_for_stream,
                    )
                    .map_err(|e| format!("Failed to build input stream: {e}"))?,
                    cpal::SampleFormat::I32 => AudioRecorder::build_stream::<i32>(
                        &thread_device,
                        &config,
                        sample_tx,
                        channels,
                        stop_flag_for_stream,
                    )
                    .map_err(|e| format!("Failed to build input stream: {e}"))?,
                    cpal::SampleFormat::F32 => AudioRecorder::build_stream::<f32>(
                        &thread_device,
                        &config,
                        sample_tx,
                        channels,
                        stop_flag_for_stream,
                    )
                    .map_err(|e| format!("Failed to build input stream: {e}"))?,
                    sample_format => {
                        return Err(format!("Unsupported sample format: {sample_format:?}"));
                    }
                };

                stream
                    .play()
                    .map_err(|e| format!("Failed to start microphone stream: {e}"))?;

                Ok((stream, sample_rate))
            })();

            match init_result {
                Ok((stream, sample_rate)) => {
                    let _ = init_tx.send(Ok(()));
                    // Keep the stream alive while we process samples.
                    run_consumer(sample_rate, vad, sample_rx, cmd_rx, level_cb, stop_flag);
                    drop(stream);
                }
                Err(error_message) => {
                    log::error!("{error_message}");
                    let _ = init_tx.send(Err(error_message));
                }
            }
        });

        match init_rx.recv() {
            Ok(Ok(())) => {
                self.device = Some(device);
                self.cmd_tx = Some(cmd_tx);
                self.worker_handle = Some(worker);
                Ok(())
            }
            Ok(Err(error_message)) => {
                let _ = worker.join();
                let kind = if is_microphone_access_denied(&error_message) {
                    std::io::ErrorKind::PermissionDenied
                } else {
                    std::io::ErrorKind::Other
                };
                Err(Box::new(Error::new(kind, error_message)))
            }
            Err(recv_error) => {
                let _ = worker.join();
                Err(Box::new(Error::new(
                    std::io::ErrorKind::Other,
                    format!("Failed to initialize microphone worker: {recv_error}"),
                )))
            }
        }
    }

    pub fn start(&self) -> Result<(), Box<dyn std::error::Error>> {
        let tx = self
            .cmd_tx
            .as_ref()
            .ok_or_else(|| Error::new(std::io::ErrorKind::NotConnected, "Recorder is not open"))?;
        tx.send(Cmd::Start)?;
        Ok(())
    }

    pub fn stop(&self) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        let tx = self
            .cmd_tx
            .as_ref()
            .ok_or_else(|| Error::new(std::io::ErrorKind::NotConnected, "Recorder is not open"))?;
        let (resp_tx, resp_rx) = mpsc::channel();
        tx.send(Cmd::Stop(resp_tx))?;
        resp_rx
            .recv_timeout(Duration::from_secs(5))
            .map_err(|error| {
                Box::new(Error::new(
                    std::io::ErrorKind::TimedOut,
                    format!("Timed out while stopping recorder: {error}"),
                )) as Box<dyn std::error::Error>
            })
    }

    /// Queue a snapshot of the current recording. The caller waits on the
    /// returned channel, so it can release its own locks first.
    pub fn request_snapshot(&self, from_sample: usize) -> Option<mpsc::Receiver<AudioSnapshot>> {
        let tx = self.cmd_tx.as_ref()?;
        let (reply, reply_rx) = mpsc::channel();
        tx.send(Cmd::Snapshot { from_sample, reply }).ok()?;
        Some(reply_rx)
    }

    pub fn close(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        if let Some(tx) = self.cmd_tx.take() {
            let _ = tx.send(Cmd::Shutdown);
        }
        if let Some(h) = self.worker_handle.take() {
            let _ = h.join();
        }
        self.device = None;
        Ok(())
    }

    fn build_stream<T>(
        device: &cpal::Device,
        config: &cpal::SupportedStreamConfig,
        sample_tx: mpsc::Sender<AudioChunk>,
        channels: usize,
        stop_flag: Arc<AtomicBool>,
    ) -> Result<cpal::Stream, cpal::BuildStreamError>
    where
        T: Sample + SizedSample + Send + 'static,
        f32: cpal::FromSample<T>,
    {
        let mut output_buffer = Vec::new();
        let mut eos_sent = false;

        let stream_cb = move |data: &[T], _: &cpal::InputCallbackInfo| {
            handle_input_block(
                data,
                channels,
                &stop_flag,
                &mut eos_sent,
                &mut output_buffer,
                &sample_tx,
            );
        };

        device.build_input_stream(
            &config.clone().into(),
            stream_cb,
            |err| log::error!("Stream error: {}", err),
            None,
        )
    }

    fn get_preferred_config(
        device: &cpal::Device,
    ) -> Result<cpal::SupportedStreamConfig, Box<dyn std::error::Error>> {
        // Prefer the device's native/default sample rate and let the FrameResampler
        // in run_consumer() downsample to 16kHz. If the backend can't provide a
        // default config (seen with some PipeWire/Pulse setups), fall back to
        // enumerating supported configs instead of failing to start recording.
        let default_config = match device.default_input_config() {
            Ok(config) => Some(config),
            Err(e) => {
                log::warn!("Could not fetch default input config ({e}), trying supported configs");
                None
            }
        };
        let target_rate = default_config.as_ref().map(|config| config.sample_rate());

        let supported_configs = match device.supported_input_configs() {
            Ok(configs) => configs,
            Err(e) => {
                if let Some(default_config) = default_config {
                    log::warn!("Could not enumerate input configs ({e}), using device default");
                    return Ok(default_config);
                }
                return Err(Box::new(e));
            }
        };

        let score_format = |fmt: cpal::SampleFormat| match fmt {
            cpal::SampleFormat::F32 => 4,
            cpal::SampleFormat::I16 => 3,
            cpal::SampleFormat::I32 => 2,
            _ => 1,
        };
        let choose_rate = |range: &cpal::SupportedStreamConfigRange| {
            if let Some(rate) = target_rate {
                if range.min_sample_rate() <= rate && range.max_sample_rate() >= rate {
                    return rate;
                }
            }
            for rate in [
                cpal::SampleRate(48_000),
                cpal::SampleRate(44_100),
                cpal::SampleRate(16_000),
            ] {
                if range.min_sample_rate() <= rate && range.max_sample_rate() >= rate {
                    return rate;
                }
            }
            range.min_sample_rate()
        };

        let mut best_config: Option<(cpal::SupportedStreamConfigRange, cpal::SampleRate)> = None;
        for config_range in supported_configs {
            let rate = choose_rate(&config_range);
            match &best_config {
                None => best_config = Some((config_range, rate)),
                Some((current, current_rate)) => {
                    let current_format_score = score_format(current.sample_format());
                    let candidate_format_score = score_format(config_range.sample_format());
                    let current_rate_score = if *current_rate == cpal::SampleRate(48_000) {
                        1
                    } else {
                        0
                    };
                    let candidate_rate_score = if rate == cpal::SampleRate(48_000) {
                        1
                    } else {
                        0
                    };

                    if (candidate_format_score, candidate_rate_score)
                        > (current_format_score, current_rate_score)
                    {
                        best_config = Some((config_range, rate));
                    }
                }
            }
        }

        if let Some((config, rate)) = best_config {
            return Ok(config.with_sample_rate(rate));
        }

        if let Some(default_config) = default_config {
            log::warn!("No supported input configs found, using device default");
            return Ok(default_config);
        }

        Err("No supported input configs found".into())
    }
}

/// Body of the cpal input callback, extracted for testing without a device.
/// The block that first observes the stop flag was captured before the stop, so
/// it is forwarded before the end-of-stream sentinel; later blocks are dropped
/// until the flag clears.
fn handle_input_block<T>(
    data: &[T],
    channels: usize,
    stop_flag: &AtomicBool,
    eos_sent: &mut bool,
    output_buffer: &mut Vec<f32>,
    sample_tx: &mpsc::Sender<AudioChunk>,
) where
    T: Sample,
    f32: cpal::FromSample<T>,
{
    let stopping = stop_flag.load(Ordering::Relaxed);
    if stopping && *eos_sent {
        return;
    }

    output_buffer.clear();

    if channels == 1 {
        output_buffer.extend(data.iter().map(|&sample| sample.to_sample::<f32>()));
    } else {
        let frame_count = data.len() / channels;
        output_buffer.reserve(frame_count);

        for frame in data.chunks_exact(channels) {
            let mono_sample = frame
                .iter()
                .map(|&sample| sample.to_sample::<f32>())
                .sum::<f32>()
                / channels as f32;
            output_buffer.push(mono_sample);
        }
    }

    if sample_tx
        .send(AudioChunk::Samples(output_buffer.clone()))
        .is_err()
        && !stopping
    {
        log::error!("Failed to send samples");
    }

    if stopping {
        let _ = sample_tx.send(AudioChunk::EndOfStream);
        *eos_sent = true;
    } else {
        *eos_sent = false;
    }
}

pub fn is_microphone_access_denied(error_message: &str) -> bool {
    let normalized = error_message.to_lowercase();
    normalized.contains("access is denied")
        || normalized.contains("permission denied")
        || normalized.contains("0x80070005")
}

pub fn is_no_input_device_error(error_message: &str) -> bool {
    let normalized = error_message.to_lowercase();
    normalized.contains("no input device found")
        || (normalized.contains("failed to fetch preferred config")
            && normalized.contains("coreaudio"))
}

#[cfg(test)]
mod tests {
    use super::{
        handle_input_block, is_microphone_access_denied, is_no_input_device_error, run_consumer,
        AudioChunk, AudioRecorder, AudioSnapshot, Cmd,
    };
    use crate::audio_toolkit::vad::{SmoothedVad, VadFrame, VoiceActivityDetector};
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc, Mutex,
    };
    use std::time::{Duration, Instant};

    #[test]
    fn unopened_recorder_commands_return_errors() {
        let recorder = AudioRecorder::new().unwrap();
        assert!(recorder.start().is_err());
        assert!(recorder.stop().is_err());
    }

    #[test]
    fn callback_forwards_boundary_block_before_end_of_stream() {
        let (tx, rx) = mpsc::channel();
        let stop_flag = AtomicBool::new(false);
        let mut eos_sent = false;
        let mut output_buffer = Vec::new();

        handle_input_block::<f32>(
            &[0.1],
            1,
            &stop_flag,
            &mut eos_sent,
            &mut output_buffer,
            &tx,
        );
        assert!(matches!(rx.try_recv(), Ok(AudioChunk::Samples(_))));
        assert!(rx.try_recv().is_err());

        stop_flag.store(true, Ordering::Relaxed);
        handle_input_block::<f32>(
            &[0.5, 0.5],
            1,
            &stop_flag,
            &mut eos_sent,
            &mut output_buffer,
            &tx,
        );
        match rx.try_recv() {
            Ok(AudioChunk::Samples(samples)) => assert_eq!(samples, vec![0.5, 0.5]),
            _ => panic!("boundary block must be forwarded, not dropped"),
        }
        assert!(matches!(rx.try_recv(), Ok(AudioChunk::EndOfStream)));

        handle_input_block::<f32>(
            &[0.9],
            1,
            &stop_flag,
            &mut eos_sent,
            &mut output_buffer,
            &tx,
        );
        assert!(rx.try_recv().is_err(), "blocks after EOS must be dropped");
    }

    #[test]
    fn consumer_processes_stop_without_waiting_for_an_audio_sample() {
        let (sample_tx, sample_rx) = mpsc::channel();
        let (cmd_tx, cmd_rx) = mpsc::channel();
        let stop_flag = Arc::new(AtomicBool::new(false));
        let worker_stop_flag = Arc::clone(&stop_flag);
        let worker = std::thread::spawn(move || {
            run_consumer(16_000, None, sample_rx, cmd_rx, None, worker_stop_flag)
        });

        let (reply_tx, reply_rx) = mpsc::channel();
        cmd_tx.send(Cmd::Stop(reply_tx)).unwrap();

        let deadline = Instant::now() + Duration::from_secs(1);
        while !stop_flag.load(Ordering::Relaxed) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            stop_flag.load(Ordering::Relaxed),
            "consumer did not process the stop command while the microphone was idle"
        );

        // Complete the stop drain and verify that it replies promptly.
        sample_tx.send(AudioChunk::EndOfStream).unwrap();
        assert!(reply_rx.recv_timeout(Duration::from_secs(1)).is_ok());

        cmd_tx.send(Cmd::Shutdown).unwrap();
        worker.join().unwrap();
    }

    #[test]
    fn snapshot_copies_from_an_offset_without_draining_the_recording() {
        let (sample_tx, sample_rx) = mpsc::channel();
        let (cmd_tx, cmd_rx) = mpsc::channel();
        let stop_flag = Arc::new(AtomicBool::new(false));
        let worker_stop_flag = Arc::clone(&stop_flag);
        let worker = std::thread::spawn(move || {
            run_consumer(16_000, None, sample_rx, cmd_rx, None, worker_stop_flag)
        });
        let snapshot = |from_sample| {
            let (reply, reply_rx) = mpsc::channel();
            cmd_tx.send(Cmd::Snapshot { from_sample, reply }).unwrap();
            reply_rx.recv_timeout(Duration::from_secs(1)).unwrap()
        };

        cmd_tx.send(Cmd::Start).unwrap();
        // The reply also proves that Start was processed before audio arrives.
        assert_eq!(snapshot(0), AudioSnapshot::default());

        // Two 30ms frames at 16kHz.
        sample_tx
            .send(AudioChunk::Samples(vec![0.25; 960]))
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(1);
        while snapshot(0).total_samples < 960 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }

        let expected = |samples: usize| AudioSnapshot {
            samples: vec![0.25; samples],
            total_samples: 960,
            pause_offsets: Vec::new(),
        };
        assert_eq!(snapshot(0), expected(960));
        assert_eq!(snapshot(900), expected(60));
        assert_eq!(snapshot(5_000), expected(0));

        let (reply, reply_rx) = mpsc::channel();
        cmd_tx.send(Cmd::Stop(reply)).unwrap();
        sample_tx.send(AudioChunk::EndOfStream).unwrap();
        let stopped = reply_rx.recv_timeout(Duration::from_secs(3)).unwrap();
        assert_eq!(stopped.len(), 960, "snapshots must not drain audio");
        assert_eq!(snapshot(0), AudioSnapshot::default());

        cmd_tx.send(Cmd::Shutdown).unwrap();
        worker.join().unwrap();
    }

    /// Treats every silent frame as noise.
    struct AmplitudeVad;

    impl VoiceActivityDetector for AmplitudeVad {
        fn push_frame<'a>(&'a mut self, frame: &'a [f32]) -> anyhow::Result<VadFrame<'a>> {
            Ok(if frame[0] == 0.0 {
                VadFrame::Noise
            } else {
                VadFrame::Speech(frame)
            })
        }
    }

    #[test]
    fn pause_offsets_mark_each_end_of_speech_once_per_recording() {
        const FRAME: usize = 480;
        let (sample_tx, sample_rx) = mpsc::channel();
        let (cmd_tx, cmd_rx) = mpsc::channel();
        let stop_flag = Arc::new(AtomicBool::new(false));
        let vad: Box<dyn VoiceActivityDetector> = Box::new(AmplitudeVad);
        let worker = std::thread::spawn(move || {
            let vad = Some(Arc::new(Mutex::new(vad)));
            run_consumer(16_000, vad, sample_rx, cmd_rx, None, stop_flag)
        });
        let snapshot = |from_sample| {
            let (reply, reply_rx) = mpsc::channel();
            cmd_tx.send(Cmd::Snapshot { from_sample, reply }).unwrap();
            reply_rx.recv_timeout(Duration::from_secs(1)).unwrap()
        };
        let send = |level: f32, frames: usize| {
            sample_tx
                .send(AudioChunk::Samples(vec![level; frames * FRAME]))
                .unwrap();
        };
        let wait_for = |total_samples| {
            let deadline = Instant::now() + Duration::from_secs(1);
            while snapshot(0).total_samples < total_samples && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(5));
            }
        };
        let record = || {
            cmd_tx.send(Cmd::Start).unwrap();
            assert_eq!(snapshot(0), AudioSnapshot::default());
            // Leading silence adds no pause, each later run of speech adds one
            // when silence follows it, however long, and the last run, with no
            // silence after it, adds none.
            send(0.0, 2);
            send(0.5, 2);
            send(0.0, 3);
            send(0.5, 1);
            send(0.0, 2);
            send(0.5, 1);
            wait_for(4 * FRAME);
        };
        let stop = || {
            let (reply, reply_rx) = mpsc::channel();
            cmd_tx.send(Cmd::Stop(reply)).unwrap();
            sample_tx.send(AudioChunk::EndOfStream).unwrap();
            reply_rx.recv_timeout(Duration::from_secs(3)).unwrap()
        };

        record();
        assert_eq!(snapshot(0).pause_offsets, vec![2 * FRAME, 3 * FRAME]);
        // Only the pauses after the requested offset are reported.
        assert_eq!(snapshot(2 * FRAME).pause_offsets, vec![3 * FRAME]);

        assert_eq!(stop().len(), 4 * FRAME);
        assert_eq!(snapshot(0), AudioSnapshot::default());

        // A new recording starts without the previous samples and pauses, even
        // if the one before it was never stopped.
        record();
        record();
        assert_eq!(snapshot(0).pause_offsets, vec![2 * FRAME, 3 * FRAME]);

        stop();
        cmd_tx.send(Cmd::Shutdown).unwrap();
        worker.join().unwrap();
    }

    #[test]
    fn smoothed_vad_marks_a_pause_only_after_its_hangover() {
        const FRAME: usize = 480;
        let (sample_tx, sample_rx) = mpsc::channel();
        let (cmd_tx, cmd_rx) = mpsc::channel();
        let stop_flag = Arc::new(AtomicBool::new(false));
        // No prefill, two frames of hangover, speech from the first voiced frame.
        let vad: Box<dyn VoiceActivityDetector> =
            Box::new(SmoothedVad::new(Box::new(AmplitudeVad), 0, 2, 1));
        let worker = std::thread::spawn(move || {
            let vad = Some(Arc::new(Mutex::new(vad)));
            run_consumer(16_000, vad, sample_rx, cmd_rx, None, stop_flag)
        });
        let snapshot = || {
            let (reply, reply_rx) = mpsc::channel();
            cmd_tx
                .send(Cmd::Snapshot {
                    from_sample: 0,
                    reply,
                })
                .unwrap();
            reply_rx.recv_timeout(Duration::from_secs(1)).unwrap()
        };

        cmd_tx.send(Cmd::Start).unwrap();
        assert_eq!(snapshot(), AudioSnapshot::default());
        // The one silent frame is bridged, the four are not.
        for (level, frames) in [(0.5, 2), (0.0, 1), (0.5, 1), (0.0, 4), (0.5, 1)] {
            sample_tx
                .send(AudioChunk::Samples(vec![level; frames * FRAME]))
                .unwrap();
        }
        let deadline = Instant::now() + Duration::from_secs(1);
        while snapshot().total_samples < 7 * FRAME && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }

        let recorded = snapshot();
        assert_eq!(recorded.total_samples, 7 * FRAME);
        assert_eq!(recorded.pause_offsets, vec![6 * FRAME]);

        cmd_tx.send(Cmd::Shutdown).unwrap();
        worker.join().unwrap();
    }

    #[test]
    fn detects_access_is_denied() {
        assert!(is_microphone_access_denied("Access is denied"));
    }

    #[test]
    fn detects_permission_denied() {
        assert!(is_microphone_access_denied("permission denied"));
    }

    #[test]
    fn detects_windows_error_code() {
        assert!(is_microphone_access_denied("WASAPI error: 0x80070005"));
    }

    #[test]
    fn does_not_match_unrelated_errors() {
        assert!(!is_microphone_access_denied("device not found"));
    }

    #[test]
    fn detects_no_input_device() {
        assert!(is_no_input_device_error("No input device found"));
    }

    #[test]
    fn detects_coreaudio_config_error() {
        assert!(is_no_input_device_error(
            "Failed to fetch preferred config: A backend-specific error has occurred: An unknown error unknown to the coreaudio-rs API occurred"
        ));
    }

    #[test]
    fn does_not_match_other_errors_for_no_device() {
        assert!(!is_no_input_device_error("permission denied"));
        assert!(!is_no_input_device_error("device not found"));
    }
}

fn run_consumer(
    in_sample_rate: u32,
    vad: Option<Arc<Mutex<Box<dyn vad::VoiceActivityDetector>>>>,
    sample_rx: mpsc::Receiver<AudioChunk>,
    cmd_rx: mpsc::Receiver<Cmd>,
    level_cb: Option<Arc<dyn Fn(Vec<f32>) + Send + Sync + 'static>>,
    stop_flag: Arc<AtomicBool>,
) {
    let mut frame_resampler = FrameResampler::new(
        in_sample_rate as usize,
        constants::WHISPER_SAMPLE_RATE as usize,
        Duration::from_millis(30),
    );

    let mut capture = Capture::default();
    let mut recording = false;

    // ---------- spectrum visualisation setup ---------------------------- //
    const BUCKETS: usize = 16;
    const WINDOW_SIZE: usize = 512;
    let mut visualizer = AudioVisualiser::new(
        in_sample_rate,
        WINDOW_SIZE,
        BUCKETS,
        400.0,  // vocal_min_hz
        4000.0, // vocal_max_hz
    );

    fn handle_frame(
        samples: &[f32],
        recording: bool,
        vad: &Option<Arc<Mutex<Box<dyn vad::VoiceActivityDetector>>>>,
        capture: &mut Capture,
    ) {
        if !recording {
            return;
        }

        if let Some(vad_arc) = vad {
            let mut det = vad_arc.lock().unwrap();
            match det.push_frame(samples).unwrap_or(VadFrame::Speech(samples)) {
                VadFrame::Speech(buf) => {
                    capture.processed_samples.extend_from_slice(buf);
                    capture.was_in_speech = true;
                }
                VadFrame::Noise => {
                    if std::mem::take(&mut capture.was_in_speech) {
                        capture.pause_offsets.push(capture.processed_samples.len());
                    }
                }
            }
        } else {
            capture.processed_samples.extend_from_slice(samples);
        }
    }

    loop {
        // Commands must not depend on another microphone callback arriving.
        // Some PipeWire/ALSA devices stop delivering samples when suspended or
        // reconfigured; the old recv() loop then waited forever and left the
        // whole transcription coordinator stuck in its Processing stage.
        while let Ok(cmd) = cmd_rx.try_recv() {
            match cmd {
                Cmd::Start => {
                    stop_flag.store(false, Ordering::Relaxed);
                    capture.clear();
                    recording = true;
                    visualizer.reset();
                    if let Some(v) = &vad {
                        v.lock().unwrap().reset();
                    }
                }
                Cmd::Stop(reply_tx) => {
                    recording = false;
                    stop_flag.store(true, Ordering::Relaxed);

                    // Drain all remaining audio until the producer confirms end-of-stream.
                    // If the backend has already stopped calling us, continue after the
                    // timeout instead of wedging the application.
                    loop {
                        match sample_rx.recv_timeout(Duration::from_secs(2)) {
                            Ok(AudioChunk::Samples(remaining)) => {
                                frame_resampler.push(&remaining, &mut |frame: &[f32]| {
                                    handle_frame(frame, true, &vad, &mut capture)
                                });
                            }
                            Ok(AudioChunk::EndOfStream) => break,
                            Err(_) => {
                                log::warn!("Timed out waiting for EndOfStream from audio callback");
                                break;
                            }
                        }
                    }

                    frame_resampler
                        .finish(&mut |frame: &[f32]| handle_frame(frame, true, &vad, &mut capture));

                    let _ = reply_tx.send(std::mem::take(&mut capture.processed_samples));
                    capture.clear();

                    // Resume the audio callback so the consumer loop can continue
                    // receiving chunks (important for always-on microphone mode).
                    stop_flag.store(false, Ordering::Relaxed);
                }
                Cmd::Snapshot { from_sample, reply } => {
                    let _ = reply.send(capture.snapshot(from_sample));
                }
                Cmd::Shutdown => {
                    stop_flag.store(true, Ordering::Relaxed);
                    return;
                }
            }
        }

        let chunk = match sample_rx.recv_timeout(Duration::from_millis(50)) {
            Ok(chunk) => chunk,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        };

        let raw = match chunk {
            AudioChunk::Samples(samples) => samples,
            AudioChunk::EndOfStream => continue,
        };

        // ---------- spectrum processing ---------------------------------- //
        if let Some(buckets) = visualizer.feed(&raw) {
            if let Some(cb) = &level_cb {
                cb(buckets);
            }
        }

        // ---------- existing pipeline ------------------------------------ //
        frame_resampler.push(&raw, &mut |frame: &[f32]| {
            handle_frame(frame, recording, &vad, &mut capture)
        });
    }
}
