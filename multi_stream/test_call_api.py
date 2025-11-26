import asyncio
import aiohttp

URL = "http://localhost:8080/streams"

async def send_single_stream(session, idx, base_source, conf_thresh, skip_frames):
    payload = {
        "stream_id": f"stream_{idx}",
        "source": base_source,
        "conf_thresh": conf_thresh,
        "skip_frames": skip_frames,
    }

    async with session.post(URL, json=payload) as resp:
        data = await resp.json()
        print(idx, resp.status, data)
        return data


async def send_streams_parallel(
    count=16,
    base_source="./bus_terminal_still_frame_30.mp4",
    conf_thresh=0.25,
    skip_frames=0,
):
    async with aiohttp.ClientSession() as session:
        tasks = [
            send_single_stream(session, i, base_source, conf_thresh, skip_frames)
            for i in range(count)
        ]
        return await asyncio.gather(*tasks)


if __name__ == "__main__":
    asyncio.run(send_streams_parallel(count = 32))
