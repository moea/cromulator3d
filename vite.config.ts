import { defineConfig } from "vite";

// Relative asset paths, so the built site works under /cromulator3d/ on GitHub
// Pages (or any other sub-path) as well as at the root of a dev server.
export default defineConfig({ base: "./" });
