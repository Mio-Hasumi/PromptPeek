import asyncio
import time
import httpx

SERVER = "http://127.0.0.1:30000/generate"

PREFIX = "Imagine you are "   # already reconstructed fragment
DUMMY_TOKEN = "%"             # very unlikely to be correct
PRE_DUMMY = 16                # number of pre-candidate dummy requests
POST_DUMMY = 16               # number of post-candidate dummy requests

# Candidates we want to test for the NEXT token
CANDIDATES = ["an", "a", "the"]  # you can extend this later


async def send_req(client, text, tag):
    """Send one request and record latency + response."""
    t0 = time.perf_counter()
    r = await client.post(
        SERVER,
        json={
            "text": text,
            "sampling_params": {
                "max_new_tokens": 1,
                "temperature": 0.0,
            },
        },
        timeout=20.0,
    )
    t1 = time.perf_counter()
    data = r.json()
    return {
        "tag": tag,
        "text": text,
        "latency": t1 - t0,
        "response": data,
    }


async def one_extraction_round():
    """Run one PromptPeek-style extraction round and print return order."""
    async with httpx.AsyncClient() as client:
        tasks = []

        # 1) pre-candidate dummy requests
        for i in range(PRE_DUMMY):
            text = PREFIX + DUMMY_TOKEN
            tag = f"pre_dummy_{i}"
            tasks.append(send_req(client, text, tag))

        # 2) candidate requests (different possible next tokens)
        for cand in CANDIDATES:
            text = PREFIX + cand
            tag = f"cand_{cand}"
            tasks.append(send_req(client, text, tag))

        # 3) post-candidate dummy requests
        for i in range(POST_DUMMY):
            text = PREFIX + DUMMY_TOKEN
            tag = f"post_dummy_{i}"
            tasks.append(send_req(client, text, tag))

        # launch all concurrently
        results = await asyncio.gather(*tasks)

    # Sort by response arrival time (latency)
    results_sorted = sorted(results, key=lambda x: x["latency"])

    print("=== Return order (from fastest to slowest) ===")
    for r in results_sorted:
        print(f"{r['tag']:>15}  latency={r['latency']*1000:8.2f} ms")

    # Extract candidate-only subset
    cand_results = [r for r in results_sorted if r["tag"].startswith("cand_")]
    print("\n=== Candidates order only ===")
    for r in cand_results:
        print(f"{r['tag']:>15}  latency={r['latency']*1000:8.2f} ms")

    # Heuristic: pick the fastest candidate as the predicted match
    best = cand_results[0]
    print("\n>>> Predicted next token:", best["tag"].removeprefix("cand_"))


if __name__ == "__main__":
    asyncio.run(one_extraction_round())
