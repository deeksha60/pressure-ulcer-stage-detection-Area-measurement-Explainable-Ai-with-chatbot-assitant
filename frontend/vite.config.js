import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    // If 5173 is busy (common when a previous dev server is still running),
    // let Vite pick the next available port instead of crashing.
    strictPort: false,
  },
});

