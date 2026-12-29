"""CLI entrypoint for seeding DB, building RAG index, running agent queries, and exporting QLoRA datasets."""

from __future__ import annotations

import argparse
import asyncio
import json

import uvicorn

from text_to_sql.api.app import AppContainer
from text_to_sql.config import Settings
from text_to_sql.db.seed_enterprise_db import seed_enterprise_db


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="text-to-sql",
        description="Production Text-to-SQL AI Agent powered by Google Antigravity SDK",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    seed_cmd = sub.add_parser("seed", help="Initialize the enterprise demo SQLite warehouse.")
    seed_cmd.add_argument("--overwrite", action="store_true")

    sub.add_parser("index", help="Extract schema metadata and rebuild the RAG vector index.")

    ask_cmd = sub.add_parser("ask", help="Run a natural language query through the Google Agent.")
    ask_cmd.add_argument("question", type=str)
    ask_cmd.add_argument("--backend", type=str, default=None, choices=["gemini", "vertex", "vllm", "offline"])

    sub.add_parser("export-finetune", help="Export approved/corrected queries as ChatML JSONL.")

    serve_cmd = sub.add_parser("serve", help="Start the FastAPI REST server and Web Console.")
    serve_cmd.add_argument("--host", type=str, default=None)
    serve_cmd.add_argument("--port", type=int, default=None)

    args = parser.parse_args()
    settings = Settings()

    if args.command == "seed":
        path = seed_enterprise_db(
            db_path=settings.resolve_path(settings.db_path),
            historical_queries_path=settings.resolve_path(settings.historical_queries_path),
            overwrite=args.overwrite,
        )
        print(f"Enterprise database ready at: {path}")
        return

    if args.command == "serve":
        uvicorn.run(
            "text_to_sql.api.app:app",
            host=args.host or settings.api_host,
            port=args.port or settings.api_port,
            log_level=settings.log_level.lower(),
        )
        return

    container = AppContainer(settings)

    if args.command == "index":
        stats = container.rebuild_index()
        print(json.dumps(stats, indent=2))
    elif args.command == "ask":
        result = asyncio.run(
            container.agent_service.query(args.question, backend_override=args.backend)
        )
        print(result.model_dump_json(indent=2))
    elif args.command == "export-finetune":
        print(container.telemetry.export_finetuning_jsonl())


if __name__ == "__main__":
    main()
