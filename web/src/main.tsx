import { render } from "preact";
import "@fontsource-variable/atkinson-hyperlegible-next";
import "@fontsource-variable/noto-sans-devanagari";
import "./styles.css";
import { App } from "./app";
import { probeServer } from "./lib/util";
import { pipeline } from "./engine/pipeline";

render(<App />, document.getElementById("app")!);
probeServer();

// Development-only handle for automated testing in the browser console.
if (import.meta.env.DEV) (window as unknown as { __maskguard: unknown }).__maskguard = { pipeline };

// Offline support + cross-origin isolation on static hosts (see public/sw.js).
if ("serviceWorker" in navigator && import.meta.env.PROD) {
  navigator.serviceWorker.register("sw.js").then(() => {
    if (!self.crossOriginIsolated && navigator.serviceWorker.controller === null && !sessionStorage.getItem("mg-coi")) {
      sessionStorage.setItem("mg-coi", "1");
      navigator.serviceWorker.addEventListener("controllerchange", () => location.reload(), { once: true });
    }
  }).catch(() => {});
}
