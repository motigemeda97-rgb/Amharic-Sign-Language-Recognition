
from fastapi import (
    FastAPI,
    WebSocket,
    WebSocketDisconnect,
    UploadFile,
    File,
    HTTPException,
)
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from backend.speech_service import transcribe_audio


app = FastAPI(title="Amharic Sign Language Communication Platform")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Store active WebSocket connections by room.
rooms = {}


@app.get("/")
async def home():
    return {
        "message": "Amharic Sign Language Communication Platform API",
        "status": "running",
    }


@app.get("/health")
async def health():
    return {"status": "healthy"}


# Receive audio and return recognized Amharic text.
@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...)):
    audio_bytes = await file.read()

    if not audio_bytes:
        raise HTTPException(
            status_code=400,
            detail="The uploaded audio file is empty.",
        )

    if len(audio_bytes) > 15 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Audio file is too large. Maximum size is 15 MB.",
        )

    try:
        transcription = await run_in_threadpool(
            transcribe_audio,
            audio_bytes,
        )

        return {
            "success": True,
            "text": transcription,
            "language": "Amharic",
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        print(f"Transcription error: {error}")

        raise HTTPException(
            status_code=500,
            detail="Speech recognition failed. Check the backend terminal.",
        ) from error

    finally:
        await file.close()


# Existing two-person WebSocket communication.
@app.websocket("/ws/{room_id}")
async def websocket_endpoint(websocket: WebSocket, room_id: str):
    await websocket.accept()

    if room_id not in rooms:
        rooms[room_id] = []

    # Allow a maximum of two participants per room.
    if len(rooms[room_id]) >= 2:
        await websocket.send_json({
            "type": "room_full",
            "message": "This room already has two participants.",
        })
        await websocket.close()
        return

    rooms[room_id].append(websocket)

    await websocket.send_json({
        "type": "joined",
        "message": "You joined the room.",
        "participants": len(rooms[room_id]),
    })

    # Notify the other participant.
    for participant in rooms[room_id]:
        if participant != websocket:
            await participant.send_json({
                "type": "peer_joined",
                "message": "Another participant joined.",
            })

    try:
        while True:
            data = await websocket.receive_json()

            # Forward WebRTC signaling and chat messages.
            for participant in rooms[room_id]:
                if participant != websocket:
                    await participant.send_json(data)

    except WebSocketDisconnect:
        if websocket in rooms.get(room_id, []):
            rooms[room_id].remove(websocket)

        # Notify remaining participants.
        for participant in rooms.get(room_id, []):
            await participant.send_json({
                "type": "peer_left",
                "message": "The other participant left.",
            })

        if room_id in rooms and not rooms[room_id]:
            del rooms[room_id]
