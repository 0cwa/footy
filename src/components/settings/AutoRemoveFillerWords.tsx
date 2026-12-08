import React from "react";
import { useTranslation } from "react-i18next";
import { ToggleSwitch } from "../ui/ToggleSwitch";
import { useSettings } from "../../hooks/useSettings";

interface AutoRemoveFillerWordsProps {
  descriptionMode?: "inline" | "tooltip";
  grouped?: boolean;
}

export const AutoRemoveFillerWords: React.FC<AutoRemoveFillerWordsProps> =
  React.memo(({ descriptionMode = "tooltip", grouped = false }) => {
    const { t } = useTranslation();
    const { getSetting, updateSetting, isUpdating } = useSettings();

    const enabled = getSetting("filler_removal_enabled") ?? true;

    return (
      <ToggleSwitch
        checked={enabled}
        onChange={(enabled) => updateSetting("filler_removal_enabled", enabled)}
        isUpdating={isUpdating("filler_removal_enabled")}
        label={t("settings.advanced.fillerRemoval.label")}
        description={t("settings.advanced.fillerRemoval.description")}
        descriptionMode={descriptionMode}
        grouped={grouped}
      />
    );
  });
