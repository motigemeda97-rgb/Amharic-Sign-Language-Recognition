
import asyncio
import json
import websockets


async def main():
    uri = "ws://localhost:8000/ws/test-room"

    async with websockets.connect(uri) as user1:
        print("Participant 1 joined")

        response1 = json.loads(await user1.recv())
        print("Participant 1:", response1)

        async with websockets.connect(uri) as user2:
            print("Participant 2 joined")

            response2 = json.loads(await user2.recv())
            print("Participant 2:", response2)

            notification = json.loads(await user1.recv())
            print("Participant 1 notification:", notification)

            await user1.send(json.dumps({
                "type": "offer",
                "message": "Hello from participant 1"
            }))

            forwarded = json.loads(await user2.recv())
            print("Participant 2 received:", forwarded)


asyncio.run(main())
