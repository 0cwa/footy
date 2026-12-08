import { listen, type EventCallback } from "@tauri-apps/api/event";
import React, { useEffect, useLayoutEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import {
  MicrophoneIcon,
  TranscriptionIcon,
  CancelIcon,
} from "../components/icons";
import "./RecordingOverlay.css";
import { commands } from "@/bindings";
import i18n, { syncLanguageFromSettings } from "@/i18n";
import { getLanguageDirection } from "@/lib/utils/rtl";
import {
  applyLiveTranscript,
  initialLiveTranscript,
  resetLiveTranscript,
  type LiveTranscriptPayload,
} from "./liveTranscriptState";

type OverlayState = "recording" | "transcribing" | "processing";

/** Payload of the `overlay-config` event, sent before each `show-overlay`. */
interface OverlayConfig {
  liveDictation: boolean;
  position: "top" | "bottom";
}

const RecordingOverlay: React.FC = () => {
  const { t } = useTranslation();
  const [isVisible, setIsVisible] = useState(false);
  const [state, setState] = useState<OverlayState>("recording");
  const [config, setConfig] = useState<OverlayConfig>({
    liveDictation: false,
    position: "bottom",
  });
  const [transcript, setTranscript] = useState(initialLiveTranscript);
  const [levels, setLevels] = useState<number[]>(Array(16).fill(0));
  const smoothedLevelsRef = useRef<number[]>(Array(16).fill(0));
  const transcriptRef = useRef<HTMLDivElement>(null);
  const direction = getLanguageDirection(i18n.language);

  useEffect(() => {
    let disposed = false;
    // Identifies the latest show or hide, so a slow show cannot undo it.
    let latestRequest = 0;
    const unlisteners: Array<() => void> = [];

    const subscribe = async <T,>(event: string, handler: EventCallback<T>) => {
      const unlisten = await listen<T>(event, handler);
      if (disposed) {
        unlisten();
      } else {
        unlisteners.push(unlisten);
      }
    };

    // Listen for show-overlay event from Rust
    subscribe<OverlayState>("show-overlay", async (event) => {
      const request = ++latestRequest;
      // Reset before awaiting so the previous transcript never flashes and
      // early partials of this recording are not wiped.
      if (event.payload === "recording") {
        setTranscript(resetLiveTranscript);
      }
      // Sync language from settings each time overlay is shown
      await syncLanguageFromSettings();
      if (disposed || request !== latestRequest) return;
      setState(event.payload);
      setIsVisible(true);
    });

    // Listen for hide-overlay event from Rust
    subscribe("hide-overlay", () => {
      latestRequest++;
      setIsVisible(false);
    });

    subscribe<OverlayConfig>("overlay-config", (event) => {
      setConfig(event.payload);
    });

    subscribe<LiveTranscriptPayload>("live-transcript", (event) => {
      setTranscript((current) => applyLiveTranscript(current, event.payload));
    });

    // Listen for mic-level updates
    subscribe<number[]>("mic-level", (event) => {
      // Apply smoothing to reduce jitter
      const smoothed = smoothedLevelsRef.current.map((prev, i) => {
        const target = event.payload[i] || 0;
        return prev * 0.7 + target * 0.3; // Smooth transition
      });

      smoothedLevelsRef.current = smoothed;
      setLevels(smoothed.slice(0, 9));
    });

    return () => {
      disposed = true;
      unlisteners.forEach((unlisten) => unlisten());
    };
  }, []);

  // Keep the newest words in view.
  useLayoutEffect(() => {
    const viewport = transcriptRef.current;
    if (viewport) {
      viewport.scrollTop = viewport.scrollHeight;
    }
  }, [transcript, config.liveDictation, isVisible]);

  const getIcon = () => {
    if (state === "recording") {
      return <MicrophoneIcon />;
    } else {
      return <TranscriptionIcon />;
    }
  };

  const controls = (
    <>
      <div className="overlay-left">{getIcon()}</div>

      <div className="overlay-middle">
        {state === "recording" && (
          <div className="bars-container">
            {levels.map((v, i) => (
              <div
                key={i}
                className="bar"
                style={{
                  height: `${Math.min(20, 4 + Math.pow(v, 0.7) * 16)}px`, // Cap at 20px max height
                  transition: "height 60ms ease-out, opacity 120ms ease-out",
                  opacity: Math.max(0.2, v * 1.7), // Minimum opacity for visibility
                }}
              />
            ))}
          </div>
        )}
        {state === "transcribing" && (
          <div className="transcribing-text">{t("overlay.transcribing")}</div>
        )}
        {state === "processing" && (
          <div className="transcribing-text">{t("overlay.processing")}</div>
        )}
      </div>

      <div className="overlay-right">
        {state === "recording" && (
          <div
            className="cancel-button"
            onClick={() => {
              commands.cancelOperation();
            }}
          >
            <CancelIcon />
          </div>
        )}
      </div>
    </>
  );

  const visibility = isVisible ? "fade-in" : "";

  if (!config.liveDictation) {
    return (
      <div dir={direction} className={`recording-overlay ${visibility}`}>
        {controls}
      </div>
    );
  }

  const hasText = transcript.committed !== "" || transcript.tentative !== "";

  return (
    <div
      dir={direction}
      className={`live-overlay live-overlay-${config.position} ${visibility}`}
    >
      <div className="live-transcript" ref={transcriptRef}>
        {hasText ? (
          <p dir="auto">
            <span className="live-committed">{transcript.committed}</span>
            {transcript.committed && transcript.tentative ? " " : null}
            <span className="live-tentative">{transcript.tentative}</span>
          </p>
        ) : (
          state === "recording" && (
            <p className="live-placeholder">{t("overlay.listening")}</p>
          )
        )}
      </div>
      <div className="live-controls">{controls}</div>
    </div>
  );
};

export default RecordingOverlay;
