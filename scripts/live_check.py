"""Black-box acceptance test of a running Feedback Insight instance.

Calls the public JSON API exactly as an outside client would and checks the
answers against the lab requirements: three SCD techniques, input validation,
error handling and batch processing. Needs only the Python standard library.

Usage:
    python scripts/live_check.py                      # the deployed Space
    python scripts/live_check.py http://127.0.0.1:7860
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request

BASE = (sys.argv[1] if len(sys.argv) > 1 else "https://johnthedon-feedbacklens.hf.space").rstrip("/")
TOPICS = "product quality, price, delivery, customer service, ease of use"
LONG = (
    "I ordered the wireless headphones two weeks ago. The sound quality is honestly amazing "
    "for the price and the battery lasts for days. However, the delivery was a mess: the "
    "courier missed two delivery slots and the box arrived dented. When I contacted support "
    "they apologised straight away and refunded the shipping fee, which I appreciated. I would "
    "buy from this shop again, but I hope they change their courier."
)
results: list[bool] = []


def call(endpoint: str, *inputs: object) -> dict:
    """POST the inputs, then read the event stream and return the answer envelope."""
    url = f"{BASE}/gradio_api/call/{endpoint}"
    request = urllib.request.Request(
        url,
        data=json.dumps({"data": list(inputs)}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        event_id = json.load(response)["event_id"]
    with urllib.request.urlopen(f"{url}/{event_id}", timeout=180) as response:
        body = response.read().decode()
    event, data = "", None
    for block in body.split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        if "event" in lines:
            event, data = lines["event"], lines.get("data")
    if event != "complete":
        raise RuntimeError(f"{endpoint} ended with event {event!r}")
    return json.loads(data)[0]


def single(text: str, topics: str = TOPICS, summary: bool = True) -> dict:
    started = time.time()
    answer = call("analyze", text, topics, summary)
    answer["secs"] = round(time.time() - started, 1)
    return answer


def check(name: str, ok: bool, info: object = "") -> None:
    results.append(bool(ok))
    print(("PASS  " if ok else "FAIL  ") + name + (f"   | {str(info)[:130]}" if info else ""))


def expect_error(name: str, fragment: str, text: str, topics: str = TOPICS) -> None:
    answer = single(text, topics)
    ok = not answer["ok"] and answer["result"] is None and fragment.lower() in answer["error"].lower()
    check(name, ok, f'{answer["secs"]}s  {answer["error"]}')


def sentiment(answer: dict) -> str:
    return answer["result"]["sentiment"]["label"]


def top_topic(answer: dict) -> str:
    return answer["result"]["topics"][0]["label"]


print(f"Target: {BASE}\n--- input validation ---")
expect_error("empty text", "enter some text", "")
expect_error("whitespace only", "enter some text", "   \n\t  ")
expect_error("digits only", "no words", "12345 678")
expect_error("punctuation only", "no words", "!!! ??? ...")
expect_error("too short", "too short", "ok")
expect_error("over 5,000 characters", "too long", "good product " * 420)
expect_error("only one topic", "at least 2", "Nice phone, works well.", "price")
expect_error("nine topics", "too many", "Nice phone, works well.", "a1, b2, c3, d4, e5, f6, g7, h8, i9")
expect_error("unsafe characters in a topic", "unsupported characters",
             "Nice phone, works well.", "price, <script>alert(1)</script>")  # fmt: skip
expect_error("topic longer than 40 characters", "too long", "Nice phone, works well.", "price, " + "x" * 45)

print("--- technique 1: sentiment analysis ---")
a = single("I absolutely love this phone, the camera is fantastic and it is so fast!")
check("clear positive review", sentiment(a) == "positive", a["result"]["sentiment"])
a = single("Worst purchase ever. It broke after one day and the seller ignored my messages.")
check("clear negative review", sentiment(a) == "negative", a["result"]["sentiment"])
a = single("The package arrived on Tuesday. It contains a charger and a cable.")
check("neutral statement", sentiment(a) == "neutral", a["result"]["sentiment"])
scores = a["result"]["sentiment"]["scores"]
check("three scores that sum to 1", len(scores) == 3 and abs(sum(scores.values()) - 1) < 1e-3, scores)
check("very short English is accepted", sentiment(single("Great phone!")) == "positive")
check("emoji are handled", sentiment(single("Amazing service 😍👍 will definitely order again!!!")) == "positive")
a = single("<script>alert('x')</script> Honestly a great product, I love it and recommend it.")
check("HTML in the text is treated as plain text", a["ok"] and sentiment(a) == "positive")

print("--- technique 2: zero-shot topic classification ---")
a = single("The parcel arrived ten days late and the courier never called.")
check("delivery complaint -> delivery, negative", (top_topic(a), sentiment(a)) == ("delivery", "negative"))
a = single("Way too expensive for what you get, I want a refund.")
check("price complaint -> price", top_topic(a) == "price", a["result"]["topics"][:2])
topics = [t["score"] for t in a["result"]["topics"]]
check("one score per topic, ranked, within [0, 1]",
      len(topics) == 5 and topics == sorted(topics, reverse=True) and all(0 <= s <= 1 for s in topics))  # fmt: skip
a = single("The lectures were clear but the exam was far too hard and unfair.",
           "teaching quality, assessment, facilities")  # fmt: skip
check("the visitor's own topics are used",
      top_topic(a) in ("teaching quality", "assessment") and len(a["result"]["topics"]) == 3)  # fmt: skip

print("--- technique 3: summarisation ---")
a = single(LONG)
summary = a["result"]["summary"]
check("long review gets a shorter summary", summary and 10 <= summary["summary_words"] < summary["original_words"],
      summary and summary["text"])  # fmt: skip
check("no stray space before punctuation", summary and " ." not in summary["text"] and " ," not in summary["text"])
check("same input gives the same result", single(LONG)["result"] == a["result"])
a = single("Way too expensive for what you get, I want a refund.")
check("short text: no summary, and a note says why",
      a["result"]["summary"] is None and any("No summary" in n for n in a["result"]["notes"]))  # fmt: skip
a = single(LONG, summary=False)
check("summary can be switched off", a["result"]["summary"] is None and a["result"]["notes"] == [])

print("--- unsupported languages ---")
expect_error("French", "French", "Ce produit est vraiment excellent, je le recommande à tout le monde.")
expect_error("German", "German", "Das Produkt ist wirklich sehr gut und die Lieferung war schnell.")
expect_error("Urdu", "Urdu", "یہ پروڈکٹ بہت اچھی ہے اور ڈیلیوری بھی وقت پر ہوئی۔")
expect_error("Spanish", "Spanish", "El producto llegó tarde y el servicio al cliente fue muy malo.")

print("--- batch ---")
b = call("analyze_batch", "", TOPICS)
check("empty batch rejected", not b["ok"] and "at least one review" in b["error"], b["error"])
b = call("analyze_batch", "\n".join(["Good product"] * 26), TOPICS)
check("26 reviews rejected (limit 25)", not b["ok"] and "Too many reviews" in b["error"], b["error"])
b = call("analyze_batch", "\n".join([
    "Great laptop, the screen is gorgeous and it is very fast.",
    "12345",
    "Delivery took three weeks and nobody answered my emails.",
    "Ce produit est vraiment excellent, je le recommande à tout le monde.",
    "Support solved my problem in five minutes, brilliant service!",
]), TOPICS)["result"]  # fmt: skip
items = b["items"]
labels = [item["report"]["sentiment"]["label"] if item["report"] else None for item in items]
check("mixed batch: good rows analysed", labels == ["positive", None, "negative", None, "positive"], labels)
check("mixed batch: bad rows explained, batch not stopped",
      "no words" in items[1]["error"] and "French" in items[3]["error"])  # fmt: skip
check("mixed batch: counts add up",
      (b["total"], b["succeeded"], b["failed"]) == (5, 3, 2)
      and sum(b["sentiment_counts"].values()) == b["succeeded"])  # fmt: skip

print("--- the page itself ---")
with urllib.request.urlopen(f"{BASE}/config", timeout=60) as response:
    config = json.load(response)
check("Gradio page is served", config.get("title") == "Feedback Insight", config.get("version"))

print(f"\n{sum(results)} of {len(results)} checks passed")
sys.exit(0 if all(results) else 1)
