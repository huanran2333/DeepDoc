import { createSystem, defaultConfig, defineConfig } from "@chakra-ui/react";

const config = defineConfig({
  globalCss: {
    "html, body, #root": {
      minHeight: "100%",
    },
    body: {
      margin: "0",
      bg: "background",
      color: "text",
      fontFamily: "body",
    },
  },
  theme: {
    tokens: {
      radii: {
        control: { value: "10px" },
        panel: { value: "18px" },
      },
      shadows: {
        panel: { value: "0 12px 36px rgba(28, 53, 101, 0.045)" },
      },
      fontSizes: {
        pageTitle: { value: "1.75rem" },
      },
    },
    semanticTokens: {
      colors: {
        background: {
          value: { _light: "#f6f8fc", _dark: "#0c1424" },
        },
        surface: {
          value: { _light: "#ffffff", _dark: "#151f30" },
        },
        navSurface: {
          value: { _light: "#f0f4fb", _dark: "#111b2c" },
        },
        surfaceMuted: {
          value: { _light: "#f8faff", _dark: "#1b2940" },
        },
        text: {
          value: { _light: "#17233c", _dark: "#f2f6ff" },
        },
        muted: {
          value: { _light: "#65748f", _dark: "#a6b4cb" },
        },
        primary: {
          value: { _light: "#2563eb", _dark: "#7cabff" },
        },
        secondary: {
          value: { _light: "#415776", _dark: "#b5c4de" },
        },
        border: {
          value: { _light: "#e1e8f3", _dark: "#304159" },
        },
        borderStrong: {
          value: { _light: "#b6c6dd", _dark: "#6c7f9d" },
        },
        success: {
          value: { _light: "{colors.green.700}", _dark: "{colors.green.300}" },
        },
        warning: {
          value: { _light: "{colors.orange.700}", _dark: "{colors.orange.300}" },
        },
        error: {
          value: { _light: "{colors.red.700}", _dark: "{colors.red.300}" },
        },
      },
      fonts: {
        body: {
          value: "Inter, 'Noto Sans SC', 'Microsoft YaHei UI', ui-sans-serif, system-ui, sans-serif",
        },
        heading: {
          value: "Inter, 'Noto Sans SC', 'Microsoft YaHei UI', ui-sans-serif, system-ui, sans-serif",
        },
      },
    },
  },
});

export const system = createSystem(defaultConfig, config);
