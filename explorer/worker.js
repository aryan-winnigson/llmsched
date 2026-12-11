// Module worker: runs the REAL llmsched package (stdlib-only Python) inside Pyodide.
// JS never re-implements any model; it only renders what Python returns.
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

let api = null;
const ready = (async () => {
  postMessage({ status: "Loading Python runtime (Pyodide 314.0.8)…" });
  const py = await loadPyodide();
  postMessage({ status: "Loading the simulator package…" });
  const buf = await (await fetch("llmsched.zip")).arrayBuffer();
  py.unpackArchive(buf, "zip", { extractDir: "/home/pyodide/lib" });
  py.runPython("import sys; sys.path.insert(0, '/home/pyodide/lib'); import llmsched.api as api");
  api = py.globals.get("api");
  const ver = py.runPython("import sys; sys.version.split()[0]");
  postMessage({ status: "ready", python: ver });
})().catch((e) => postMessage({ status: "error", error: String(e) }));

self.onmessage = async (e) => {
  await ready;
  const { id, fn, args } = e.data;
  try {
    const t0 = performance.now();
    const result = api[fn](...args);
    postMessage({ id, result, ms: performance.now() - t0 });
  } catch (err) {
    postMessage({ id, error: String(err) });
  }
};
