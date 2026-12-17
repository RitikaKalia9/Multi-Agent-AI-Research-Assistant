
// Edit this file to change the backend URL or the agent list.

// Automatically detect local or deployed environment.
const isLocal =
  window.location.hostname === "localhost" ||
  window.location.hostname === "127.0.0.1";

window.APP_CONFIG = {
  API_BASE: (
    window.BACKEND_URL ||
    (isLocal
      ? "http://127.0.0.1:8000"
      : "https://multi-agent-ai-research-assistant-72sc.onrender.com")
  ).replace(/\/$/, ""),

  POLL_INTERVAL_MS: 2000,
  HEALTH_INTERVAL_MS: 10000
};

console.log("Backend URL:", window.APP_CONFIG.API_BASE);

// Order = real pipeline order. `key` must match the agent keys your backend reports.
window.AGENTS = [
  {
    key: "ml_discovery", name: "Research Agent", role: "Search, hybrid ranking and clustering",
    color: "#F472B6", rgb: "244,114,182", icon: "search",
    responsibility: "Searches arXiv and the web, ranks and clusters the papers into themes, and drafts the research overview."
  },
  {
    key: "literature_analyst", name: "Analysis Agent", role: "Literature analysis",
    color: "#A78BFA", rgb: "167,139,250", icon: "chart",
    responsibility: "Compares papers, extracts common findings and trends, and identifies research gaps."
  },
  {
    key: "fact_checker", name: "Decision Agent", role: "Claim verification",
    color: "#F59E0B", rgb: "245,158,11", icon: "shield",
    responsibility: "Reviews every claim, separates supported findings from unverified ones and flags what needs checking."
  },
  {
    key: "report_writer", name: "Writing Agent", role: "Report writing",
    color: "#06B6D4", rgb: "6,182,212", icon: "pen",
    responsibility: "Combines all outputs into a structured Markdown report with citations."
  }
];
