"""
main.py  —  AutoEval360 Entry Point
─────────────────────────────────────
Run this to start everything:

    python main.py
    python main.py --repo https://github.com/owner/repo
    python main.py --repo https://github.com/owner/repo --port 5001
    python main.py --repo https://github.com/owner/repo --proposal proposal.pdf
    python main.py --repo https://github.com/owner/repo --proposal proposal.docx --port 5001

For live webhook monitoring, set WEBHOOK_BASE_URL in .env:
    WEBHOOK_BASE_URL=https://abc123.ngrok-free.app
"""

import os
import sys
import argparse
from dotenv import load_dotenv

# Load .env before anything else
load_dotenv()

from orchestrator import AutoEval360Crew

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="AutoEval360 — GitHub Repository Analyzer"
    )
    parser.add_argument(
        "--repo", "-r",
        default="",
        help="GitHub repository URL (e.g. https://github.com/owner/repo)",
    )
    parser.add_argument(
        "--port", "-p",
        type=int,
        default=5001,
        help="Port for the Flask API server (default: 5001)",
    )
    parser.add_argument(
        "--webhook-url", "-w",
        default="",
        help="Public webhook base URL (e.g. https://abc123.ngrok-free.app). "
             "Overrides WEBHOOK_BASE_URL in .env",
    )
    parser.add_argument(
        "--proposal",
        default="",
        help="Path to proposal document (PDF / DOCX / PPTX). "
             "When provided, the architecture graph is derived from the proposal "
             "instead of from keyword scanning.",
    )
    args = parser.parse_args()

    # Webhook base URL priority: CLI arg > .env > localhost fallback
    webhook_base_url = (
        args.webhook_url
        or os.getenv("WEBHOOK_BASE_URL", "")
        or f"http://localhost:{args.port}"
    )

    # Validate proposal file if provided
    proposal_path = args.proposal.strip()
    if proposal_path:
        proposal_path = os.path.abspath(proposal_path)
        if not os.path.exists(proposal_path):
            print(f"ERROR: Proposal file not found: {proposal_path}")
            sys.exit(1)
        ext = os.path.splitext(proposal_path)[1].lower()
        if ext not in (".pdf", ".docx", ".doc", ".pptx", ".ppt", ".txt"):
            print(f"ERROR: Unsupported proposal format '{ext}'. Use PDF, DOCX, or PPTX.")
            sys.exit(1)

    print("\n" + "═" * 60)
    print("  AutoEval360 — Starting up")
    print("═" * 60)
    print(f"  Repo URL      : {args.repo or '(will prompt)'}")
    print(f"  API Port      : {args.port}")
    print(f"  Webhook URL   : {webhook_base_url}/webhook")
    print(f"  Proposal File : {proposal_path or '(none — using keyword detection)'}")
    print(f"  Groq Key      : {'✓ found' if os.getenv('GROQ_API_KEY') else '✗ missing'}")
    print(f"  GitHub Token  : {'✓ found' if os.getenv('GITHUB_TOKEN') else '✗ missing'}")
    print(f"  Webhook Secret: {'✓ found' if os.getenv('WEBHOOK_SECRET') else '✗ missing'}")
    print("═" * 60 + "\n")

    crew = AutoEval360Crew(
        repo_url=args.repo,
        api_key=os.getenv("GROQ_API_KEY", ""),
        port=args.port,
        webhook_base_url=webhook_base_url,
    )

    # Inject proposal path into shared memory BEFORE run()
    # so RepositoryAgent picks it up and runs Tools 7 & 8 first
    if proposal_path:
        crew.memory.update("proposal_file_path", proposal_path)
        print(f"  Proposal loaded → Tools 7 & 8 will run before repo analysis\n")

    crew.run()