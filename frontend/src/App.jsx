
import { useEffect, useRef, useState } from "react";
import "./App.css";

function App() {
  const [message, setMessage] = useState("");
  const [messages, setMessages] = useState([]);
  const [backendStatus, setBackendStatus] = useState("checking");
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError] = useState("");
  const [roomId, setRoomId] = useState("demo-room");
  const [callStatus, setCallStatus] = useState("Not connected");
  const [listening, setListening] = useState(false);
  const [speechSupported, setSpeechSupported] = useState(false);

  const videoRef = useRef(null);
  const remoteVideoRef = useRef(null);
  const streamRef = useRef(null);
  const remoteStreamRef = useRef(null);
  const wsRef = useRef(null);
  const peerRef = useRef(null);
  const pendingCandidatesRef = useRef([]);
  const recognitionRef = useRef(null);

  useEffect(() => {
    const SpeechRecognition =
      window.SpeechRecognition || window.webkitSpeechRecognition;

    if (SpeechRecognition) {
      setSpeechSupported(true);

      const recognition = new SpeechRecognition();
      recognition.lang = "am-ET";
      recognition.continuous = true;
      recognition.interimResults = true;

      recognition.onstart = () => setListening(true);

      recognition.onresult = (event) => {
        let transcript = "";

        for (let i = 0; i < event.results.length; i++) {
          transcript += event.results[i][0].transcript;
        }

        setMessage(transcript.trim());
      };

      recognition.onerror = (event) => {
        console.error("Speech recognition error:", event.error);
        setCameraError("Speech recognition error: " + event.error);
        setListening(false);
      };

      recognition.onend = () => setListening(false);

      recognitionRef.current = recognition;
    }

    async function checkBackend() {
      try {
        const response = await fetch("http://localhost:8000/health");
        if (!response.ok) throw new Error("Backend unavailable");

        const data = await response.json();
        setBackendStatus(data.status === "healthy" ? "connected" : "error");
      } catch {
        setBackendStatus("error");
      }
    }

    checkBackend();

    return () => {
      recognitionRef.current?.stop();
      wsRef.current?.close();
      peerRef.current?.close();
      streamRef.current?.getTracks().forEach((track) => track.stop());
    };
  }, []);

  async function startCamera() {
    try {
      setCameraError("");

      const stream = await navigator.mediaDevices.getUserMedia({
        video: true,
        audio: true,
      });

      streamRef.current = stream;

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }

      setCameraActive(true);
    } catch (error) {
      setCameraError(
        error.name === "NotAllowedError"
          ? "Camera or microphone permission was denied."
          : "Could not access your camera or microphone."
      );
    }
  }

  function stopCamera() {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }

    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }

    setCameraActive(false);
  }

  function startListening() {
    if (!recognitionRef.current) {
      setCameraError("Speech recognition is not supported in this browser.");
      return;
    }

    try {
      setCameraError("");
      recognitionRef.current.start();
    } catch (error) {
      setCameraError("Could not start speech recognition. Try again.");
    }
  }

  function stopListening() {
    recognitionRef.current?.stop();
  }

  function sendSignal(data) {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify(data));
    }
  }

  async function flushPendingCandidates() {
    const peer = peerRef.current;

    if (!peer?.remoteDescription) return;

    const candidates = pendingCandidatesRef.current;
    pendingCandidatesRef.current = [];

    for (const candidate of candidates) {
      await peer.addIceCandidate(new RTCIceCandidate(candidate));
    }
  }

  function createPeerConnection() {
    const peer = new RTCPeerConnection({
      iceServers: [
        { urls: "stun:stun.l.google.com:19302" },
      ],
    });

    peerRef.current = peer;
    remoteStreamRef.current = new MediaStream();

    if (remoteVideoRef.current) {
      remoteVideoRef.current.srcObject = remoteStreamRef.current;
    }

    streamRef.current?.getTracks().forEach((track) => {
      peer.addTrack(track, streamRef.current);
    });

    peer.ontrack = (event) => {
      event.streams[0]?.getTracks().forEach((track) => {
        const alreadyAdded = remoteStreamRef.current
          .getTracks()
          .some((existing) => existing.id === track.id);

        if (!alreadyAdded) {
          remoteStreamRef.current.addTrack(track);
        }
      });

      setCallStatus("Video connected");
    };

    peer.onicecandidate = (event) => {
      if (event.candidate) {
        sendSignal({
          type: "candidate",
          candidate: event.candidate,
        });
      }
    };

    peer.onconnectionstatechange = () => {
      if (peer.connectionState === "connected") {
        setCallStatus("Video connected");
      } else if (
        peer.connectionState === "failed" ||
        peer.connectionState === "disconnected"
      ) {
        setCallStatus("Connection interrupted");
      } else if (peer.connectionState === "closed") {
        setCallStatus("Call ended");
      }
    };

    return peer;
  }

  async function handleSignal(data) {
    try {
      if (data.type === "chat") {
        setMessages((previous) => [
          ...previous,
          {
            id: Date.now() + Math.random(),
            text: data.message,
            sender: "Participant",
          },
        ]);
        return;
      }

      if (data.type === "peer_joined") {
        const peer = peerRef.current;
        if (!peer || peer.signalingState !== "stable") return;

        const offer = await peer.createOffer();
        await peer.setLocalDescription(offer);

        sendSignal({
          type: "offer",
          offer: peer.localDescription,
        });

        setCallStatus("Calling participant...");
      }

      if (data.type === "offer") {
        const peer = peerRef.current;
        if (!peer) return;

        await peer.setRemoteDescription(
          new RTCSessionDescription(data.offer)
        );

        await flushPendingCandidates();

        const answer = await peer.createAnswer();
        await peer.setLocalDescription(answer);

        sendSignal({
          type: "answer",
          answer: peer.localDescription,
        });

        setCallStatus("Answer sent. Connecting...");
      }

      if (data.type === "answer") {
        const peer = peerRef.current;
        if (!peer) return;

        await peer.setRemoteDescription(
          new RTCSessionDescription(data.answer)
        );

        await flushPendingCandidates();
        setCallStatus("Connecting...");
      }

      if (data.type === "candidate") {
        const peer = peerRef.current;
        if (!peer) return;

        if (peer.remoteDescription) {
          await peer.addIceCandidate(
            new RTCIceCandidate(data.candidate)
          );
        } else {
          pendingCandidatesRef.current.push(data.candidate);
        }
      }

      if (data.type === "peer_left") {
        setCallStatus("Other participant left");

        remoteStreamRef.current?.getTracks().forEach((track) => track.stop());
        remoteStreamRef.current = null;

        if (remoteVideoRef.current) {
          remoteVideoRef.current.srcObject = null;
        }

        peerRef.current?.close();
        peerRef.current = null;
      }

      if (data.type === "room_full") {
        setCallStatus("Room is full");
      }
    } catch (error) {
      console.error("Signaling error:", error);
      setCallStatus("Connection error");
    }
  }

  function joinRoom() {
    if (!streamRef.current) {
      setCameraError("Start your camera before joining a room.");
      return;
    }

    if (!roomId.trim()) {
      setCameraError("Enter a room name.");
      return;
    }

    if (wsRef.current) return;

    setCameraError("");
    setCallStatus("Connecting to room...");

    const peer = createPeerConnection();

    const socket = new WebSocket(
      `ws://localhost:8000/ws/${encodeURIComponent(roomId.trim())}`
    );

    wsRef.current = socket;

    socket.onopen = () => {
      setCallStatus("Joining room...");
    };

    socket.onmessage = async (event) => {
      const data = JSON.parse(event.data);

      if (data.type === "joined") {
        setCallStatus(
          `Joined room. Participants: ${data.participants}`
        );
      }

      await handleSignal(data);
    };

    socket.onerror = () => {
      setCallStatus("WebSocket connection error");
    };

    socket.onclose = () => {
      if (wsRef.current === socket) {
        wsRef.current = null;
      }
    };

    peer.onconnectionstatechange = () => {
      if (peer.connectionState === "connected") {
        setCallStatus("Video connected");
      } else if (peer.connectionState === "failed") {
        setCallStatus("Connection failed");
      } else if (peer.connectionState === "disconnected") {
        setCallStatus("Connection interrupted");
      }
    };
  }

  function leaveRoom() {
    wsRef.current?.close();
    wsRef.current = null;

    peerRef.current?.close();
    peerRef.current = null;

    remoteStreamRef.current?.getTracks().forEach((track) => track.stop());
    remoteStreamRef.current = null;
    pendingCandidatesRef.current = [];

    if (remoteVideoRef.current) {
      remoteVideoRef.current.srcObject = null;
    }

    setCallStatus("Not connected");
  }

  function sendMessage(event) {
    event.preventDefault();

    const text = message.trim();

    if (!text) return;

    if (wsRef.current?.readyState !== WebSocket.OPEN) {
      setCameraError("Join a room before sending messages.");
      return;
    }

    sendSignal({
      type: "chat",
      message: text,
    });

    setMessages((previous) => [
      ...previous,
      {
        id: Date.now() + Math.random(),
        text,
        sender: "You",
      },
    ]);

    setMessage("");
    setCameraError("");
  }

  return (
    <main className="app">
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">AS</div>
          <div>
            <h1>SignConnect</h1>
            <p>Communication without barriers</p>
          </div>
        </div>

        <span className="connection-status">
          <span className="status-dot"></span>
          {backendStatus === "checking"
            ? "Checking backend..."
            : backendStatus === "connected"
              ? "Backend connected"
              : "Backend disconnected"}
        </span>
      </header>

      <section className="welcome">
        <div>
          <span className="eyebrow">AMHARIC SIGN LANGUAGE</span>
          <h2>Everyone deserves to be understood.</h2>
          <p>
            A communication space connecting deaf and hearing
            people through video, text, and sign recognition.
          </p>
        </div>
      </section>

      <section className="workspace">
        <div className="video-section">
          <div className="section-heading">
            <div>
              <h3>Video communication</h3>
              <p>Your communication room</p>
            </div>
            <span className="live-label">
              {callStatus === "Video connected" ? "LIVE" : "NOT LIVE"}
            </span>
          </div>

          <div className="video-grid">
            <div className="video-card local-video">
              <div className="video-placeholder">
                <video
                  ref={videoRef}
                  autoPlay
                  playsInline
                  muted
                  className="camera-preview"
                />

                {!cameraActive && (
                  <>
                    <span className="camera-icon">📷</span>
                    <p>Your camera preview</p>
                    <small>Camera not started</small>
                  </>
                )}
              </div>
              <span className="video-label">You</span>
            </div>

            <div className="video-card remote-video">
              <div className="video-placeholder">
                <video
                  ref={remoteVideoRef}
                  autoPlay
                  playsInline
                  className="camera-preview"
                />
                {!remoteStreamRef.current && (
                  <>
                    <div className="avatar">?</div>
                    <p>Waiting for another person</p>
                    <small>Your participant will appear here</small>
                  </>
                )}
              </div>
              <span className="video-label">Other participant</span>
            </div>
          </div>

          <div className="call-controls">
            {!cameraActive ? (
              <button className="control-button" onClick={startCamera}>
                📹 Start Camera
              </button>
            ) : (
              <button className="control-button" onClick={stopCamera}>
                Stop Camera
              </button>
            )}

            <button
              className="control-button"
              onClick={joinRoom}
              disabled={!cameraActive || !!wsRef.current}
            >
              Join Room
            </button>

            <button
              className="end-button"
              onClick={leaveRoom}
              disabled={!wsRef.current}
            >
              Leave Room
            </button>
          </div>

          <div className="room-controls">
            <label htmlFor="room-name">Room name</label>
            <input
              id="room-name"
              value={roomId}
              onChange={(event) => setRoomId(event.target.value)}
              disabled={!!wsRef.current}
            />
            <p>Call status: {callStatus}</p>
          </div>

          {cameraError && <p role="alert">{cameraError}</p>}

          <div className="ai-panel">
            <div>
              <span className="ai-icon">✦</span>
              <div>
                <h3>AI Sign Recognition</h3>
                <p>Recognized signs will appear here.</p>
              </div>
            </div>
            <span className="coming-soon">AI integration next</span>
          </div>
        </div>

        <aside className="chat-section">
          <div className="chat-heading">
            <div>
              <h3>Messages</h3>
              <p>Text and voice-to-text communication</p>
            </div>
            <span>💬</span>
          </div>

          <div className="messages">
            {messages.length === 0 ? (
              <div className="empty-chat">
                <span>💬</span>
                <h4>Start a conversation</h4>
                <p>Your messages will appear here.</p>
              </div>
            ) : (
              messages.map((item) => (
                <div className="message-bubble" key={item.id}>
                  <small>{item.sender}</small>
                  <p>{item.text}</p>
                </div>
              ))
            )}
          </div>

          <div className="speech-controls">
            {!speechSupported ? (
              <p>Your browser does not support speech recognition.</p>
            ) : (
              <button
                type="button"
                className="control-button"
                onClick={listening ? stopListening : startListening}
              >
                {listening ? "⏹ Stop Listening" : "🎤 Start Listening"}
              </button>
            )}

            <p>
              {listening
                ? "Listening... Speak clearly."
                : "Speak to convert your voice into text."}
            </p>
          </div>

          <form className="message-form" onSubmit={sendMessage}>
            <input
              value={message}
              onChange={(event) => setMessage(event.target.value)}
              placeholder="Write or dictate a message..."
              aria-label="Write a message"
            />
            <button type="submit" disabled={!message.trim()}>
              Send
            </button>
          </form>
        </aside>
      </section>

      <footer>
        <p>
          SignConnect · Building a world where communication
          has no barriers.
        </p>
      </footer>
    </main>
  );
}

export default App;
