import { defaultClientConditions, defineConfig } from "vite";
import preact from "@preact/preset-vite";

// Cross-origin isolation enables multi-threaded WebAssembly (2-4x faster inference).
const isolation = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "credentialless",
};

export default defineConfig({
  plugins: [preact()],
  // Use the ONNX Runtime build that loads its WebAssembly from /ort/ (avoids bundling a second 15 MB copy).
  resolve: { conditions: ["onnxruntime-web-use-extern-wasm", ...defaultClientConditions] },
  base: "./",
  server: { headers: isolation, proxy: { "/api": "http://127.0.0.1:8000" } },
  preview: { headers: isolation },
  optimizeDeps: { exclude: ["onnxruntime-web"] },
  worker: { format: "es" },
  build: { target: "es2022", chunkSizeWarningLimit: 900, assetsInlineLimit: 0 },
});
