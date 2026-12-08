import React from "react";
import { useTranslation } from "react-i18next";
import { ToggleSwitch } from "../ui/ToggleSwitch";
import { useSettings } from "../../hooks/useSettings";

interface LiveDictationToggleProps {
  descriptionMode?: "inline" | "tooltip";
  grouped?: boolean;
}

export const LiveDictationToggle: React.FC<LiveDictationToggleProps> =
  React.memo(({ descriptionMode = "tooltip", grouped = false }) => {
    const { t } = useTranslation();
    const { getSetting, updateSetting, isUpdating } = useSettings();

    const enabled = getSetting("live_dictation_enabled") ?? false;

    return (
      <ToggleSwitch
        checked={enabled}
        onChange={(enabled) => updateSetting("live_dictation_enabled", enabled)}
        isUpdating={isUpdating("live_dictation_enabled")}
        label={t("settings.advanced.liveDictation.label")}
        description={t("settings.advanced.liveDictation.description")}
        descriptionMode={descriptionMode}
        grouped={grouped}
      />
    );
  });
