"use strict";
// Same transport the overlay page and host page use under WebView2
// (window.ipc.postMessage), named popupHost here.
const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("popupHost", {
  send: json => ipcRenderer.send("chidoripop:send", String(json)),
});
