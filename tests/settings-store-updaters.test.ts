import { afterAll, expect, test } from "bun:test";
import { useSettingsStore } from "../src/stores/settingsStore";

const calls: Array<[string, unknown]> = [];
const previousWindow = (globalThis as { window?: unknown }).window;
(globalThis as { window?: unknown }).window = {
  __TAURI_INTERNALS__: {
    invoke: async (command: string, args: unknown) => {
      calls.push([command, args]);
      return null;
    },
  },
};

afterAll(() => {
  (globalThis as { window?: unknown }).window = previousWindow;
});

test("live dictation and filler removal toggles reach their commands", async () => {
  const { updateSetting } = useSettingsStore.getState();

  await updateSetting("live_dictation_enabled", true);
  await updateSetting("filler_removal_enabled", false);

  expect(calls).toEqual([
    ["change_live_dictation_enabled_setting", { enabled: true }],
    ["change_filler_removal_enabled_setting", { enabled: false }],
  ]);
});
