# Multi-Agent AI Research Assistant

Four CrewAI agents (Researcher, Literature Analyst, Fact Checker, Report
Writer) collaborate sequentially through Groq to produce a research report.

## Setup (Windows PowerShell)

    python -m venv venv
    .\venv\Scripts\Activate.ps1
    pip install -r requirements.txt

Copy `.env.example` to `.env` and add your Groq API key.

## Run

    python main.py

Reports are saved as Markdown in the `outputs/` folder.

## Workflow

Topic -> Researcher -> Literature Analyst -> Fact Checker -> Report Writer -> Report

## Note

The Fact Checker has no internet access in Phase 1. It flags claims that need
verification; it does not externally verify them.

Terminal 1: backend

powershell
$env:PYTHONUTF8 = "1"
uvicorn api:app --host 127.0.0.1 --port 8000

Don’t add --reload. It would restart the server and kill a running research job.

Terminal 2: frontend (open a new terminal, no venv needed)

powershell
cd frontend
python -m http.server 5500