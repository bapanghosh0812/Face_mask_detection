// Copies the ONNX models (from ../models) and the ONNX Runtime WebAssembly files
// into public/ so Vite serves them as static, cacheable assets.
import { cpSync, mkdirSync, existsSync, readdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const web = join(dirname(fileURLToPath(import.meta.url)), "..");
const models = join(web, "..", "models");
const ortDist = join(web, "node_modules", "onnxruntime-web", "dist");

mkdirSync(join(web, "public", "models"), { recursive: true });
mkdirSync(join(web, "public", "ort"), { recursive: true });

for (const f of readdirSync(models)) {
  if (f.endsWith(".onnx") || f.endsWith(".json")) cpSync(join(models, f), join(web, "public", "models", f));
}
for (const f of ["ort-wasm-simd-threaded.wasm", "ort-wasm-simd-threaded.mjs"]) {
  if (!existsSync(join(ortDist, f))) throw new Error(`missing ${f} — run npm install`);
  cpSync(join(ortDist, f), join(web, "public", "ort", f));
}
console.log("✓ models + ONNX Runtime files synced to public/");
