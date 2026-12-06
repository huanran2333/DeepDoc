import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const backendTarget = process.env.VITE_BACKEND_TARGET || "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      "/auth": backendTarget,
      "/chat": backendTarget,
      "/documents": backendTarget,
      "/document-search": backendTarget,
      "/document-categories": backendTarget,
      "/document-tags": backendTarget,
      "/knowledge-bases": backendTarget,
      "/agent": backendTarget,
      "/memories": backendTarget,
      "/retrieval": backendTarget,
    },
  },
});
