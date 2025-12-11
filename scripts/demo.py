#!/usr/bin/env python3
import argparse
import asyncio
import json
import sys
from datetime import datetime

import httpx

API_BASE_URL = "http://localhost:8000"
DEFAULT_USER_ID = "demo_user"
API_KEY = "123456789"

class Colors:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'

def print_colored(text: str, color: str = Colors.ENDC) -> None:
    print(f"{color}{text}{Colors.ENDC}")

def print_header(text: str) -> None:
    print()
    print_colored("=" * 60, Colors.CYAN)
    print_colored(f"  {text}", Colors.BOLD + Colors.CYAN)
    print_colored("=" * 60, Colors.CYAN)
    print()

def print_json(data: dict) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False))

async def check_health(client: httpx.AsyncClient) -> bool:
    try:
        response = await client.get(f"{API_BASE_URL}/health")
        response.raise_for_status()
        data = response.json()
        return data.get("status") == "healthy"
    except Exception as e:
        print_colored(f"API connection error: {e}", Colors.RED)
        return False

async def send_query(
    client: httpx.AsyncClient,
    query: str,
    user_id: str = DEFAULT_USER_ID,
    conversation_id: str | None = None,
    api_key: str | None = None
) -> dict | None:
    payload = {
        "user_id": user_id,
        "query": query
    }
    if conversation_id:
        payload["conversation_id"] = conversation_id
    headers = {"Content-Type": "application/json"}
    real_api_key = api_key if api_key is not None else API_KEY
    if real_api_key:
        headers["X-API-Key"] = real_api_key
    try:
        response = await client.post(
            f"{API_BASE_URL}/query",
            json=payload,
            headers=headers
        )
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as e:
        print_colored(f"HTTP Error: {e.response.status_code}", Colors.RED)
        if e.response.status_code == 401:
            print_colored("Invalid or missing API Key", Colors.RED)
        print(e.response.text)
        return None
    except Exception as e:
        print_colored(f"Error: {e}", Colors.RED)
        return None

async def get_stats(client: httpx.AsyncClient) -> dict | None:
    try:
        response = await client.get(f"{API_BASE_URL}/stats")
        response.raise_for_status()
        return response.json()
    except Exception as e:
        print_colored(f"Error getting stats: {e}", Colors.RED)
        return None

async def demo_single_query(query: str) -> None:
    print_header("Demo: Single Query")
    async with httpx.AsyncClient(timeout=30.0) as client:
        print_colored("Checking API connection...", Colors.YELLOW)
        if not await check_health(client):
            print_colored("API not available. Run 'python main.py'", Colors.RED)
            return
        print_colored("API available", Colors.GREEN)
        print()
        print_colored(f"Sending query: \"{query}\"", Colors.BLUE)
        print()
        result = await send_query(client, query)
        if result:
            print_colored("Response received:", Colors.GREEN)
            print_json(result)
            print()
            print_colored(
                "Full response will be sent to the configured callback URL.",
                Colors.YELLOW
            )
            print_colored(
                "Check webhook logs: docker-compose logs -f webhook",
                Colors.YELLOW
            )

async def demo_conversation() -> None:
    print_header("Demo: Conversation with Memory")
    queries = [
        "¿Qué smartphones tienen disponibles?",
        "¿Cuál tiene la mejor cámara?",
        "¿Y cuánto cuesta?",
        "¿Tienen garantía?",
        "De qué hemos hablado?"
    ]
    async with httpx.AsyncClient(timeout=30.0) as client:
        if not await check_health(client):
            print_colored("API not available.", Colors.RED)
            return
        import uuid
        conversation_id = str(uuid.uuid4())
        print_colored(f"Conversation ID: {conversation_id[:8]}...\n", Colors.CYAN)
        for i, query in enumerate(queries, 1):
            print_colored(f"[{i}/{len(queries)}] User: {query}", Colors.CYAN)
            result = await send_query(
                client, query,
                conversation_id=conversation_id
            )
            if result:
                print_colored(
                    f"  Request ID: {result.get('request_id', 'N/A')[:8]}...",
                    Colors.GREEN
                )
            else:
                print_colored(f"  Error sending query", Colors.RED)
            print()
            await asyncio.sleep(2)
        print_colored(
            "Check the webhook, the last question should recall the context.",
            Colors.YELLOW
        )

async def demo_batch() -> None:
    print_header("Demo: Batch Queries")
    queries = [
        "¿Cuál es el mejor smartphone para fotografía?",
        "Busco auriculares con cancelación de ruido",
        "¿Tienen laptops para programar?",
        "Necesito un monitor para gaming",
        "¿Qué tablet me recomiendan para dibujo?",
    ]
    async with httpx.AsyncClient(timeout=30.0) as client:
        if not await check_health(client):
            print_colored("API not available.", Colors.RED)
            return
        print_colored(f"Sending {len(queries)} queries...\n", Colors.YELLOW)
        for i, query in enumerate(queries, 1):
            print_colored(f"[{i}/{len(queries)}] {query}", Colors.CYAN)
            result = await send_query(client, query, user_id=f"batch_user_{i}")
            if result:
                print_colored(
                    f"  Request ID: {result.get('request_id', 'N/A')[:8]}...",
                    Colors.GREEN
                )
            else:
                print_colored(f"  Error", Colors.RED)
            await asyncio.sleep(0.5)
        print()
        print_colored("All queries queued. Check the webhook for responses.", Colors.YELLOW)

async def demo_stats() -> None:
    print_header("Demo: System Stats")
    async with httpx.AsyncClient(timeout=30.0) as client:
        if not await check_health(client):
            print_colored("API not available.", Colors.RED)
            return
        stats = await get_stats(client)
        if stats:
            print_colored("Current statistics:", Colors.GREEN)
            print_json(stats)

async def demo_interactive() -> None:
    print_header("Demo: Interactive Mode with Memory")
    print_colored("Type your questions about products.", Colors.YELLOW)
    print_colored("The system will keep context between questions.", Colors.YELLOW)
    print_colored("Type 'salir', 'exit', or 'q' to quit.\n", Colors.YELLOW)
    async with httpx.AsyncClient(timeout=30.0) as client:
        if not await check_health(client):
            print_colored("API not available.", Colors.RED)
            return
        import uuid
        conversation_id = str(uuid.uuid4())
        print_colored(f"Conversation started: {conversation_id[:8]}...\n", Colors.CYAN)
        while True:
            try:
                query = input(f"{Colors.CYAN}You: {Colors.ENDC}").strip()
                if query.lower() in ['salir', 'exit', 'quit', 'q']:
                    print_colored("\nExiting.", Colors.GREEN)
                    break
                if not query:
                    continue
                result = await send_query(
                    client, query,
                    conversation_id=conversation_id,
                    api_key=None
                )
                if result:
                    request_id = result.get('request_id', 'N/A')
                    print_colored(
                        f"Processing... (ID: {request_id[:8]}...)",
                        Colors.YELLOW
                    )
                    print_colored(
                        "Response will arrive at the webhook.\n",
                        Colors.YELLOW
                    )
                else:
                    print_colored("Error sending message\n", Colors.RED)
            except KeyboardInterrupt:
                print_colored("\n\nExiting.", Colors.GREEN)
                break
            except EOFError:
                break

def main():
    parser = argparse.ArgumentParser(
        description="QA Agentic RAG system demo",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/demo.py
  python scripts/demo.py --query "¿Tienen laptops?"
  python scripts/demo.py --batch
  python scripts/demo.py --conversation
  python scripts/demo.py --stats
        """
    )
    parser.add_argument(
        "--query", "-q",
        type=str,
        help="Single query to send"
    )
    parser.add_argument(
        "--batch", "-b",
        action="store_true",
        help="Send example batch queries"
    )
    parser.add_argument(
        "--conversation", "-c",
        action="store_true",
        help="Demo multi-turn conversation"
    )
    parser.add_argument(
        "--stats", "-s",
        action="store_true",
        help="Show system statistics"
    )
    parser.add_argument(
        "--url",
        type=str,
        default="http://localhost:8000",
        help="Base URL for the API (default: http://localhost:8000)"
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="API Key to use (header X-API-Key)"
    )
    args = parser.parse_args()
    global API_BASE_URL
    API_BASE_URL = args.url
    global API_KEY
    if args.api_key is not None:
        API_KEY = args.api_key
    if args.query:
        asyncio.run(demo_single_query(args.query))
    elif args.batch:
        asyncio.run(demo_batch())
    elif args.conversation:
        asyncio.run(demo_conversation())
    elif args.stats:
        asyncio.run(demo_stats())
    else:
        asyncio.run(demo_interactive())

if __name__ == "__main__":
    main()
