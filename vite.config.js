export default {
  server: {
    host: "localhost",
    strictPort: true,
    proxy: {
      "/api/ollama": {
        target: "http://127.0.0.1:11434",
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api\/ollama/, "")
      }
    }
  },
  preview: {
    host: "localhost",
    strictPort: true
  }
};
