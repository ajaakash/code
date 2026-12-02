"""Run the AutoCare two-agent vehicle service desk."""
 
import argparse
 
from config import (
    POLICY_TEXT,
    REQUESTS,
)
 
from knowledge import (
    chunk_policy,
    build_index,
)
 
from tools import GarageCentre
 
from agents import (
    PolicyAgent,
    GarageAgent,
)
 
from coordinator import (
    Coordinator,
    summarize,
)
 
from oci_genai import (
    make_llm,
    make_embedder,
)
 
 
def run_check():
    llm = make_llm()
 
    reply = llm.invoke(
        "Reply with exactly: OCI Generative AI is working."
    )
 
    print(reply.content.strip())
 
    embedder = make_embedder()
 
    vector = embedder.embed_query(
        "hello"
    )
 
    print(
        "Embedding size:",
        len(vector),
    )
 
 
def build_system():
    embedder = make_embedder()
 
    chunks = chunk_policy(
        POLICY_TEXT
    )
 
    index = build_index(
        chunks,
        embedder,
    )
 
    print(
        "Indexed chunks:",
        len(index),
    )
 
    llm = make_llm()
 
    garage = GarageCentre()
 
    policy_agent = PolicyAgent(
        llm,
        embedder,
        index,
    )
 
    garage_agent = GarageAgent(
        llm,
        garage,
    )
 
    coordinator = Coordinator(
        policy_agent,
        garage_agent,
    )
 
    return coordinator, garage
 
 
def print_result(result):
    print()
 
    print(
        f"Request: {result['request']}"
    )
 
    print(
        f"[{result['agent']}] "
        f"{result['status']} "
        f"({result['priority']})"
    )
 
    print(
        f"Answer: {result['answer']}"
    )
 
 
def run_batch():
    coordinator, garage = build_system()
 
    results = coordinator.run_batch(
        REQUESTS
    )
 
    for result in results:
        print_result(result)
 
    print()
 
    print(
        "Summary:",
        summarize(results),
    )
 
    print(
        "Tickets:",
        garage.tickets,
    )
 
    print(
        "Bays left:",
        garage.bays,
    )
 
    print(
        "A2A messages:",
        len(coordinator.log),
    )
 
 
def run_interactive():
    coordinator, _ = build_system()
 
    while True:
        text = input(
            "Service request (or exit): "
        ).strip()
 
        if (
            not text
            or text.lower() in {
                "exit",
                "quit",
            }
        ):
            break
 
        result = coordinator.process(text)
 
        print_result(result)
 
 
def main():
    parser = argparse.ArgumentParser()
 
    parser.add_argument(
        "--check",
        action="store_true",
    )
 
    parser.add_argument(
        "--interactive",
        action="store_true",
    )
 
    args = parser.parse_args()
 
    if args.check:
        run_check()
 
    elif args.interactive:
        run_interactive()
 
    else:
        run_batch()
 
 
if __name__ == "__main__":
    main()
