// The setup / loading / error screens (local files) talk to the main process through window.drill.
// The server's own page gets nothing from here.
const { contextBridge, ipcRenderer } = require("electron");

if (location.protocol === "file:") {
  const on = (channel) => (cb) => {
    const h = (_e, payload) => cb(payload);
    ipcRenderer.on(channel, h);
    return () => ipcRenderer.removeListener(channel, h);
  };
  contextBridge.exposeInMainWorld("drill", {
    boot: () => ipcRenderer.invoke("boot"),
    installPython: (gpu) => ipcRenderer.invoke("python:install", { gpu }),
    useIso: (p) => ipcRenderer.invoke("iso:use", p),
    chooseIso: () => ipcRenderer.invoke("iso:choose"),
    chooseReplayDir: () => ipcRenderer.invoke("replay:choose"),
    buildSim: () => ipcRenderer.invoke("sim:build"),
    skipSim: () => ipcRenderer.invoke("sim:skip"),
    listModels: () => ipcRenderer.invoke("models:list"),
    downloadModels: (chars) => ipcRenderer.invoke("models:download", { chars }),
    skipModels: () => ipcRenderer.invoke("models:skip"),
    cancel: () => ipcRenderer.invoke("cancel"),
    startServer: () => ipcRenderer.invoke("server:start"),
    openLogs: () => ipcRenderer.invoke("logs:open"),
    quit: () => ipcRenderer.invoke("app:quit"),
    onLog: on("log"),
    onStep: on("step"),
    onProgress: on("progress"),
  });
}
