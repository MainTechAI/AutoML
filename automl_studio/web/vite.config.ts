import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The built UI is committed to ../static so `python -m automl_studio` works without Node.
// During development run the Python server on 8765 and `npm run dev`; API calls are proxied.
export default defineConfig({
  plugins: [react()],
  build: { outDir: "../static", emptyOutDir: true, chunkSizeWarningLimit: 800 },
  server: { proxy: { "/api": "http://127.0.0.1:8765" } },
});
