(() => {
  class ApiError extends Error {
    constructor(message, status = 0) { super(message); this.status = status; }
  }

  const base = () => String(window.APP_CONFIG.API_BASE || "").replace(/\/$/, "");

  async function request(path, { timeout = 15000, ...options } = {}) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), timeout);
    try {
      const res = await fetch(base() + path, {
        ...options,
        signal: ctrl.signal,
        headers: { "Content-Type": "application/json", ...(options.headers || {}) }
      });
      if (!res.ok) {
        let detail = "";
        try { const j = await res.json(); detail = j.detail || j.error || ""; } catch (_) { /* no body */ }
        if (Array.isArray(detail)) detail = detail.map((d) => d.msg).join("; ");
        const error = new ApiError(`HTTP ${res.status}${detail ? ": " + detail : ""}`, res.status);
        error.detail = detail;
        throw error;
      }
      return await res.json();
    } catch (err) {
      if (err instanceof ApiError) throw err;
      throw new ApiError(err.name === "AbortError" ? "Request timed out" : "Cannot reach the backend", 0);
    } finally {
      clearTimeout(timer);
    }
  }

  window.API = {
    health: () => request("/api/health", { timeout: 4000 }),
    startResearch: (topic, description, maxPapers) =>
      request("/api/research", {
        method: "POST",
        timeout: 60000, // the topic is checked by the LLM before the job starts
        body: JSON.stringify({ topic, description, max_papers: maxPapers })
      }),
    getConfig: () => request("/api/config", { timeout: 4000 }),
    getResearch: (jobId) => request(`/api/research/${encodeURIComponent(jobId)}`)
  };
})();