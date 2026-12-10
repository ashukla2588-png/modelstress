"""Run one image question and optionally append the result to a JSONL file."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from modelstress.providers import (
    FREE_ROUTER,
    MockProvider,
    OllamaProvider,
    OpenRouterProvider,
    ProviderError,
    free_vision_models,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list-models", help="List current free OpenRouter vision model IDs")
    ask = commands.add_parser("ask", help="Send one image and question")
    ask.add_argument("--provider", choices=("openrouter", "mock", "ollama"), default="openrouter")
    ask.add_argument("--model", help="Model ID or local Ollama model tag")
    ask.add_argument("--image", type=Path, required=True)
    ask.add_argument("--question", required=True)
    ask.add_argument("--output", type=Path, help="Append the result to this JSONL file")
    args = parser.parse_args()

    try:
        if args.command == "list-models":
            print("\n".join(free_vision_models()))
            return
        if args.provider == "openrouter":
            provider = OpenRouterProvider(args.model or FREE_ROUTER)
        elif args.provider == "ollama":
            if not args.model:
                ask.error("--model is required for Ollama")
            provider = OllamaProvider(args.model)
        else:
            provider = MockProvider(model=args.model or "mock-vision")

        response = provider.answer(args.image, args.question)
        record = json.dumps({"image": str(args.image), "question": args.question, **asdict(response)})
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("a", encoding="utf-8") as output:
                output.write(record + "\n")
        print(record)
    except (ProviderError, OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
