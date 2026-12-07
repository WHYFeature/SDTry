"""OpenAI-compatible SSE framing and one replay attempt."""
import asyncio
from contextlib import aclosing
import json
from time import time, perf_counter

import httpx


class IncompleteStream(ValueError):
    pass


async def sse_data(response):
    buffer = bytearray()
    data = []
    async for chunk in response.aiter_bytes():
        buffer.extend(chunk)
        while (end := buffer.find(b"\n")) >= 0:
            line = bytes(buffer[:end]).decode("utf-8").removesuffix("\r")
            del buffer[:end + 1]
            if not line and data:
                yield "\n".join(data)
                data.clear()
            elif line.startswith("data:"):
                data.append(line[5:].removeprefix(" "))


def terminal_record(sent, ended_at):
    return {**sent, "ended_at": ended_at, "status": "interrupted", "error_class": "ProcessInterrupted",
            "first_token_at": None, "last_token_at": None, "output_tokens": None,
            "finish_reason": None, "token_count_source": None, "tpot_ms": None, "tpot_status": None,
            "token_ids": [], "output": "", "reasoning": ""}


async def receive(client, request, sent, timeout):
    # Anchor per-attempt monotonic arrivals to the wall clock for cross-process replay.
    actual_sent, origin = max(time(), sent["sent_at"]), perf_counter()

    def now():
        return actual_sent + perf_counter() - origin

    row = terminal_record({**sent, "sent_at": actual_sent}, actual_sent)
    response = None
    text, reasoning = [], []
    estimated_count, estimated_blocks = 0, False
    cancelled = False
    try:
        async with asyncio.timeout(timeout):
            response = await client.send(request, stream=True)
            response.raise_for_status()
            if response.headers.get("x-speculative-simulated") == "true" and not sent["simulated"]:
                raise ValueError("simulation response in real run")
            if response.headers.get("content-type", "").split(";", 1)[0].lower() != "text/event-stream":
                raise ValueError("expected text/event-stream response")
            async with aclosing(sse_data(response)) as events:
                async for payload in events:
                    if payload == "[DONE]":
                        break
                    event = json.loads(payload)
                    if "error" in event:
                        raise ValueError(str(event["error"]))
                    if event.get("usage") and "completion_tokens" in event["usage"]:
                        count = event["usage"]["completion_tokens"]
                        if type(count) is not int or count < 0:
                            raise ValueError("invalid completion_tokens")
                        row.update(output_tokens=count, token_count_source="usage")
                    for choice in event.get("choices", []):
                        delta = choice.get("delta", {})
                        content = delta.get("content") or ""
                        thought = delta.get("reasoning") or delta.get("reasoning_content") or ""
                        ids = choice.get("token_ids") or delta.get("token_ids") or []
                        if not isinstance(content, str) or not isinstance(thought, str):
                            raise ValueError("invalid delta text")
                        if not isinstance(ids, list) or not all(type(i) is int and i >= 0 for i in ids):
                            raise ValueError("invalid delta token_ids")
                        if content or thought or ids:
                            arrived = now()
                            if row["first_token_at"] is None:
                                row["first_token_at"] = arrived
                            row["last_token_at"] = arrived
                            row["token_ids"].extend(ids)
                            text.append(content)
                            reasoning.append(thought)
                            estimated_count += len(ids) if ids else 1
                            estimated_blocks |= not ids
                        if choice.get("finish_reason"):
                            row["finish_reason"] = choice["finish_reason"]
                else:
                    raise IncompleteStream("stream ended before [DONE]")
            if row["token_count_source"] is None:
                source = "stream_blocks" if estimated_blocks else "stream_token_ids"
                row.update(output_tokens=estimated_count, token_count_source=source)
            count = row["output_tokens"]
            if not isinstance(row["finish_reason"], str) or bool(count) != (row["first_token_at"] is not None):
                raise ValueError("finish reason or token count disagrees with stream")
            row.update(status="ok", error_class=None)
            if count > 1:
                row["tpot_ms"] = (row["last_token_at"] - row["first_token_at"]) * 1000 / (count - 1)
            if count == 1:
                row["tpot_status"] = "single"
    except asyncio.CancelledError as error:
        row.update(status="cancelled", error_class=type(error).__name__)
        cancelled = True
    except (TimeoutError, httpx.TimeoutException) as error:
        row.update(status="timeout", error_class=type(error).__name__)
    except (IncompleteStream, httpx.ReadError, httpx.RemoteProtocolError) as error:
        row.update(status="interrupted", error_class=type(error).__name__)
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as error:
        row.update(status="error", error_class=type(error).__name__)
    finally:
        row.update(ended_at=now(), output="".join(text), reasoning="".join(reasoning))
        if response is not None:
            try:
                await response.aclose()
            except asyncio.CancelledError as error:
                if row["status"] != "ok":
                    row.update(status="cancelled", error_class=type(error).__name__)
                cancelled = True
            except httpx.HTTPError:
                pass
    return row, cancelled
