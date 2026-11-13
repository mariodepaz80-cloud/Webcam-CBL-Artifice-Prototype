const ollamaProxy = {
  "/api/ollama": {
    target: "http://127.0.0.1:11434",
    changeOrigin: true,
    rewrite: (path) => path.replace(/^\/api\/ollama/, "")
  }
};

export default {
  server: {
    host: "127.0.0.1",
    proxy: ollamaProxy
  },
  preview: {
    host: "127.0.0.1",
    proxy: ollamaProxy
  }
};
