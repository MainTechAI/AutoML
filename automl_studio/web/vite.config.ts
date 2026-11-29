import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The built UI is committed to ../static so `python -m automl_studio` works without Node.
// During development run the Python server on 8765 and `npm run dev`; API calls are proxied.
// `npm run build:hosted` builds the online interface (Vercel) into dist-hosted: same UI, the API on the user's
// computer or the recorded demo (see README.md).
export default defineConfig(({ mode }) => ({
  plugins: [react()],
  define: { __HOSTED__: JSON.stringify(mode === "hosted") },  // a literal, so the local build drops the demo
  build: mode === "hosted"
    ? { outDir: "dist-hosted", emptyOutDir: true, chunkSizeWarningLimit: 800 }
    : { outDir: "../static", emptyOutDir: true, chunkSizeWarningLimit: 800 },
  server: { proxy: { "/api": "http://127.0.0.1:8765" } },
}));
