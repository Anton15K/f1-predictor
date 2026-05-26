import asyncio

import httpx

from f1pred.live.client import F1DashSSEClient

SAMPLE_SSE = (
    b'event: initial\n'
    b'data: {"drivers": {"44": {"short_name": "HAM"}}, "timings": {}}\n\n'
    b'event: update\n'
    b'data: {"timings": {"44": {"position": 1, "laps": 1}}}\n\n'
)


def test_client_parses_events_from_mocked_stream():
    async def run():
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=SAMPLE_SSE)

        transport = httpx.MockTransport(handler)
        client = F1DashSSEClient(base_url="http://test", transport=transport)
        events = []
        async for evt in client.stream():
            events.append(evt)
            if len(events) >= 2:
                break
        await client.aclose()
        return events

    events = asyncio.get_event_loop().run_until_complete(run())
    assert events[0]["event"] == "initial"
    assert events[0]["data"]["drivers"]["44"]["short_name"] == "HAM"
    assert events[1]["event"] == "update"
    assert events[1]["data"]["timings"]["44"]["position"] == 1
