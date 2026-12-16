// @vitest-environment jsdom

import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { SettingsView } from "./SettingsView";

vi.mock("../api/client", () => ({
  api: {
    getVlmSettings: vi.fn(async () => ({
      enabled: true,
      api_base: "https://api.ultralytics.com",
      model: "vlm-4b",
      timeout_seconds: 60,
      api_key_configured: true,
    })),
  },
}));

let root: Root | undefined;
let container: HTMLDivElement | undefined;

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

beforeEach(() => {
  container = document.createElement("div");
  document.body.append(container);
  root = createRoot(container);
});

afterEach(() => {
  act(() => root?.unmount());
  container?.remove();
});

describe("SettingsView VLM tab", () => {
  it("renders the VLM settings panel instead of the general panel", async () => {
    await act(async () => {
      root?.render(
        <SettingsView
          tab="vlm"
          locale="zh"
          onLocaleChange={vi.fn()}
          showBrandBar
          onBrandBarChange={vi.fn()}
          onTabChange={vi.fn()}
        />,
      );
    });

    expect(container?.textContent).toContain("云端 VLM 标注建议");
    expect(container?.textContent).toContain("启用云端 VLM");
    expect(container?.querySelector("#brand-bar-visible")).toBeNull();
  });
});
