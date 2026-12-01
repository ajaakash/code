# ============================================================
# knowledge.py
# ============================================================
 
from config import (
    ENDPOINT,
    COMPARTMENT_ID,
    MODEL_ID,
    EMBED_MODEL_ID,
    SOURCE,
    TOP_K,
    MIN_SCORE,
)
 
 
def _make_client():
    import oci
 
    return oci.generative_ai_inference.GenerativeAiInferenceClient(
        oci.config.from_file(),
        service_endpoint=ENDPOINT,
        retry_strategy=oci.retry.DEFAULT_RETRY_STRATEGY,
        timeout=(10, 120),
    )
 
 
def make_llm(temperature=0.0, max_tokens=200):
    from langchain_oci import ChatOCIGenAI
 
    client = _make_client()
 
    return ChatOCIGenAI(
        model_id=MODEL_ID,
        service_endpoint=ENDPOINT,
        compartment_id=COMPARTMENT_ID,
        client=client,
        model_kwargs={
            "temperature": temperature,
            "max_tokens": max_tokens,
        },
    )
 
 
def make_embedder():
    from langchain_oci import OCIGenAIEmbeddings
 
    client = _make_client()
 
    return OCIGenAIEmbeddings(
        model_id=EMBED_MODEL_ID,
        service_endpoint=ENDPOINT,
        compartment_id=COMPARTMENT_ID,
        client=client,
    )
 
 
def chunk_policy(text, source=SOURCE):
    chunks = []
 
    blocks = [block.strip() for block in text.split("\n\n") if block.strip()]
 
    for i, block in enumerate(blocks, start=1):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        clean_text = " ".join(lines)
 
        topic = clean_text.split(":", 1)[0].strip() if ":" in clean_text else clean_text
 
        chunks.append(
            {
                "chunk_id": f"policy-{i:02d}",
                "text": clean_text,
                "metadata": {
                    "source": source,
                    "topic": topic,
                },
            }
        )
 
    return chunks
 
 
def cosine(a, b):
    import math
 
    if not a or not b:
        return 0.0
 
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
 
    if norm_a == 0 or norm_b == 0:
        return 0.0
 
    return dot / (norm_a * norm_b)
 
 
def build_index(chunks, embedder):
    texts = [chunk["text"] for chunk in chunks]
    vectors = embedder.embed_documents(texts)
 
    index = []
 
    for chunk, vector in zip(chunks, vectors):
        item = dict(chunk)
        item["metadata"] = dict(chunk.get("metadata", {}))
        item["vector"] = vector
        index.append(item)
 
    return index
 
 
def retrieve(index, question, embedder, k=TOP_K, min_score=MIN_SCORE):
    query_vector = embedder.embed_query(question)
 
    hits = []
 
    for item in index:
        score = round(cosine(item["vector"], query_vector), 4)
 
        if score >= min_score:
            hits.append(
                {
                    "chunk_id": item["chunk_id"],
                    "text": item["text"],
                    "score": score,
                }
            )
 
    hits.sort(key=lambda x: x["score"], reverse=True)
    return hits[:k]
 
 
# ============================================================
# tools.py
# ============================================================
 
import copy
import re
 
from config import (
    SERVICES,
    PRICES,
    SLOTS,
    VEHICLES,
    FIRST_BOOKING_ID,
)
 
 
def parse_request(text):
    vehicle_match = re.search(r"\b[A-Z]{2}\d{2}[A-Z]{2}\d{4}\b", text)
 
    vehicle_id = vehicle_match.group(0) if vehicle_match else None
 
    day_match = re.search(
        r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
        text,
        re.IGNORECASE,
    )
    day = day_match.group(1).lower() if day_match else None
 
    lower = text.lower()
 
    if "book" in lower:
        intent = "book"
    elif "status" in lower:
        intent = "status"
    else:
        intent = "policy"
 
    if "express" in lower:
        service = "express"
    else:
        service = "standard"
 
    question = text
    if vehicle_id and text.startswith(vehicle_id):
        question = text[len(vehicle_id):].lstrip()
        if question.startswith(":"):
            question = question[1:].lstrip()
 
    return {
        "vehicle_id": vehicle_id,
        "intent": intent,
        "service": service,
        "day": day,
        "question": question.strip(),
    }
 
 
def missing_fields(request):
    needed = ["vehicle_id"]
 
    if request["intent"] == "book":
        needed.append("day")
 
    return [field for field in needed if request.get(field) is None]
 
 
class WorkshopDesk:
    def __init__(self, slots=None, vehicles=None):
        self.slots = copy.deepcopy(SLOTS if slots is None else slots)
        self.vehicles = copy.deepcopy(VEHICLES if vehicles is None else vehicles)
        self.bookings = []
        self.next_booking_id = FIRST_BOOKING_ID
 
    def job_status(self, vehicle_id):
        if vehicle_id not in self.vehicles:
            raise ValueError(f"Unknown vehicle: {vehicle_id}")
 
        vehicle = self.vehicles[vehicle_id]
 
        return {
            "vehicle_id": vehicle_id,
            "owner": vehicle["owner"],
            "model": vehicle["model"],
            "job": vehicle["job"],
        }
 
    def book_service(self, vehicle_id, day, service="standard"):
        if vehicle_id not in self.vehicles:
            raise ValueError(f"Unknown vehicle: {vehicle_id}")
 
        if service not in SERVICES:
            raise ValueError(f"Unknown service: {service}")
 
        free = self.slots.get(service, {}).get(day, 0)
 
        if free <= 0:
            return {
                "status": "unavailable",
                "service": service,
                "day": day,
            }
 
        self.slots[service][day] -= 1
 
        vehicle = self.vehicles[vehicle_id]
 
        booking = {
            "status": "booked",
            "booking_id": f"MM-{self.next_booking_id}",
            "vehicle_id": vehicle_id,
            "owner": vehicle["owner"],
            "service": service,
            "day": day,
            "price": PRICES[service],
        }
 
        self.next_booking_id += 1
        self.bookings.append(booking)
 
        return booking
 
 
def make_tools(desk):
    return {
        "job_status": desk.job_status,
        "book_service": desk.book_service,
    }
 
 
def run_tool(tools, name, args):
    if name not in tools:
        return {
            "ok": False,
            "error": f"Unknown tool: {name}",
        }
 
    try:
        result = tools[name](**args)
 
        return {
            "ok": True,
            "result": result,
        }
 
    except (ValueError, TypeError) as error:
        return {
            "ok": False,
            "error": str(error),
        }
 
 
# ============================================================
# agents.py
# ============================================================
 
import copy
 
from config import FALLBACK, POLICY_PROMPT, NOTE_PROMPT
from knowledge import retrieve
from tools import parse_request, missing_fields, make_tools, run_tool
 
 
def make_message(sender, receiver, task, payload):
    return {
        "from": sender,
        "to": receiver,
        "task": task,
        "payload": copy.deepcopy(payload),
    }
 
 
def _reply_text(reply):
    content = getattr(reply, "content", reply)
 
    if isinstance(content, str):
        return content.strip()
 
    return str(content).strip()
 
 
class PolicyAgent:
    name = "policy"
 
    def __init__(self, llm, embedder, index):
        self.llm = llm
        self.embedder = embedder
        self.index = index
 
    def handle(self, message):
        question = message["payload"]["question"]
 
        hits = retrieve(
            self.index,
            question,
            self.embedder,
        )
 
        if not hits:
            return {
                "from": "policy",
                "status": "no_answer",
                "answer": FALLBACK,
                "data": [],
            }
 
        context = "\n".join(
            f"[{hit['chunk_id']}] {hit['text']}"
            for hit in hits
        )
 
        prompt = POLICY_PROMPT.format(
            context=context,
            question=question,
        )
 
        reply = self.llm.invoke(prompt)
 
        return {
            "from": "policy",
            "status": "answered",
            "answer": _reply_text(reply),
            "data": [hit["chunk_id"] for hit in hits],
        }
 
 
class WorkshopAgent:
    name = "workshop"
 
    def __init__(self, llm, desk):
        self.llm = llm
        self.desk = desk
        self.tools = make_tools(desk)
 
    def handle(self, message):
        output = run_tool(
            self.tools,
            message["task"],
            message["payload"],
        )
 
        if not output["ok"]:
            return {
                "from": "workshop",
                "status": "failed",
                "answer": f"Request failed: {output['error']}",
                "data": None,
            }
 
        result = output["result"]
 
        if result.get("status") == "unavailable":
            service = result["service"]
            day = result["day"]
 
            return {
                "from": "workshop",
                "status": "unavailable",
                "answer": f"No {service} slot on {day}.",
                "data": result,
            }
 
        prompt = NOTE_PROMPT.format(
            task=message["task"],
            result=result,
        )
 
        reply = self.llm.invoke(prompt)
 
        status = result.get("status", "done")
 
        return {
            "from": "workshop",
            "status": status,
            "answer": _reply_text(reply),
            "data": result,
        }
 
 
class Coordinator:
    def __init__(self, policy_agent, workshop_agent):
        self.policy_agent = policy_agent
        self.workshop_agent = workshop_agent
        self.log = []
 
    def _send(self, agent, message):
        self.log.append(message)
        reply = agent.handle(message)
        self.log.append(reply)
        return reply
 
    def process(self, text):
        request = parse_request(text)
        missing = missing_fields(request)
 
        if missing:
            return {
                "request": text,
                "agent": None,
                "status": "invalid",
                "service": None,
                "answer": "Missing: " + ", ".join(missing),
            }
 
        if request["intent"] == "policy":
            message = make_message(
                "coordinator",
                "policy",
                "answer_policy",
                {
                    "vehicle_id": request["vehicle_id"],
                    "question": request["question"],
                },
            )
 
            reply = self._send(self.policy_agent, message)
 
            return {
                "request": text,
                "agent": "policy",
                "status": reply["status"],
                "service": None,
                "answer": reply["answer"],
            }
 
        if request["intent"] == "status":
            message = make_message(
                "coordinator",
                "workshop",
                "job_status",
                {
                    "vehicle_id": request["vehicle_id"],
                },
            )
 
            reply = self._send(self.workshop_agent, message)
 
            return {
                "request": text,
                "agent": "workshop",
                "status": reply["status"],
                "service": None,
                "answer": reply["answer"],
            }
 
        message = make_message(
            "coordinator",
            "workshop",
            "book_service",
            {
                "vehicle_id": request["vehicle_id"],
                "day": request["day"],
                "service": request["service"],
            },
        )
 
        reply = self._send(self.workshop_agent, message)
        final_service = request["service"]
 
        if reply["status"] == "unavailable" and request["service"] == "express":
            fallback_message = make_message(
                "coordinator",
                "workshop",
                "book_service",
                {
                    "vehicle_id": request["vehicle_id"],
                    "day": request["day"],
                    "service": "standard",
                },
            )
 
            reply = nd(self.workshop_agent, fallback_message)
            final_service = "standard"
 
        return {
            "request": text,
            "agent": "workshop",
            "status": reply["status"],
            "service": final_service,
            "answer": reply["answer"],
        }
 
 
def summarize(results):
    counts = {}
 
    for result in results:
        status = result["status"]
        counts[status] = counts.get(status, 0) + 1
 
    return dict(sorted(counts.items()))
 
 
# ============================================================
# main.py
# ============================================================
 
import sys
 
from config import POLICY_TEXT, REQUESTS
from knowledge import (
    make_llm,
    make_embedder,
    chunk_policy,
    build_index,
)
from tools import WorkshopDesk
from agents import PolicyAgent, WorkshopAgent, Coordinator, summarize
 
 
def build():
    chunks = chunk_policy(POLICY_TEXT)
 
    llm = make_llm()
    embedder = make_embedder()
 
    index = build_index(chunks, embedder)
 
    print(f"Indexed chunks: {len(index)}")
 
    desk = WorkshopDesk()
 
    policy_agent = PolicyAgent(
        llm,
        embedder,
        index,
    )
 
    workshop_agent = WorkshopAgent(
        llm,
        desk,
    )
 
    coordinator = Coordinator(
        policy_agent,
        workshop_agent,
    )
 
    return coordinator, desk
 
 
def print_result(result):
    print()
    print(f"Request: {result['request']}")
    print(
        f"[{result['agent']}] {result['status']} "
        f"(service: {result['service']})"
    )
    print(f"Answer: {result['answer']}")
 
 
def run_demo():
    coordinator, desk = build()
 
    results = []
 
    for text in REQUESTS:
        result = coordinator.process(text)
        results.append(result)
        print_result(result)
 
    print()
    print(f"Summary: {summarize(results)}")
    print(f"Bookings: {desk.bookings}")
    print(
        "Express slots left: "
        f"{desk.slots.get('express', {})}"
    )
    print(f"A2A messages: {len(coordinator.log)}")
 
 
def run_interactive():
    coordinator, _ = build()
 
    while True:
        text = input("Service request (or exit): ").strip()
 
        if not text or text.lower() in {"exit", "quit"}:
            break
 
        result = coordinator.process(text)
        print_result(result)
 
 
def run_check():
    llm = make_llm()
    reply = llm.invoke("Reply with exactly: OCI Generative AI is working.")
 
    content = getattr(reply, "content", reply)
 
    if not isinstance(content, str):
        content = str(content)
 
    print(content.strip())
 
    embedder = make_embedder()
    vector = embedder.embed_query("hello")
 
    print(f"Embedding size: {len(vector)}")
 
 
if __name__ == "__main__":
    if "--check" in sys.argv:
        run_check()
 
    elif "--interactive" in sys.argv:
        run_interactive()
 
    else:
        run_demo()
