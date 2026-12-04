"""OmniLens RTC bridge: LiveKit room <-> Gemini Live (WebSocket).
App publishes mic (Opus) + camera track to a LiveKit room. This worker joins the
room, forwards audio (16k PCM) and 1fps JPEG frames to Gemini Live, and publishes
Gemini's reply audio (24k PCM) back as a track. Text/events go over the data channel.
No model key lives here: the Gemini Live URL comes from the OmniLens gateway /token
(forwarding the caller's own auth headers), or from GEMINI_WS_URL for tests."""
import asyncio, base64, io, json, os, time, uuid, logging
import aiohttp
from aiohttp import web
from livekit import rtc, api

log = logging.getLogger("rtc")
LK_URL = os.environ["LIVEKIT_URL"]
LK_KEY = os.environ["LIVEKIT_API_KEY"]
LK_SECRET = os.environ["LIVEKIT_API_SECRET"]
GATEWAY = os.environ.get("GATEWAY_URL", "").rstrip("/")
ADMIN_SECRET = os.environ.get("WORKER_SECRET", "")  # for /stats and tests
DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "models/gemini-live-2.5-flash-preview")
MAX_SESSION_SEC = int(os.environ.get("MAX_SESSION_SEC", "900"))
MAX_CONCURRENT = int(os.environ.get("MAX_CONCURRENT", "3"))
FPS = float(os.environ.get("VIDEO_FPS", "1"))
JPEG_W = int(os.environ.get("JPEG_WIDTH", "640"))
STATS = {"sessions": 0, "agent_seconds": 0.0, "active": 0}
ACTIVE = {}
BY_USER = {}

def caller_uid(req):
    """Firebase uid from the Bearer token. The gateway already validated it (we only get a ws url if it did), so we just read the claim."""
    try:
        t = req.headers.get("Authorization", "").split(" ", 1)[1]
        p = t.split(".")[1]; p += "=" * (-len(p) % 4)
        return json.loads(base64.urlsafe_b64decode(p)).get("user_id") or json.loads(base64.urlsafe_b64decode(p)).get("sub")
    except Exception:
        return None

class Session:
    def __init__(self, room_name, ws_url, setup, user_identity):
        self.room_name, self.ws_url, self.setup, self.uid = room_name, ws_url, setup, user_identity
        self.room = rtc.Room()
        self.ws = None
        self.src = rtc.AudioSource(24000, 1, queue_size_ms=2000)
        self.done = asyncio.Event()
        self.t0 = time.time()
        self.last_vid = 0.0
        self.tasks = []
        self.t_first_audio_in = None
        self.model_speaking = False
        self.tool_names = {}

    async def start(self):
        tok = (api.AccessToken(LK_KEY, LK_SECRET).with_identity("omni-agent").with_name("OmniLens")
               .with_grants(api.VideoGrants(room_join=True, room=self.room_name, can_publish=True, can_publish_data=True, can_subscribe=True))
               .with_ttl(__import__("datetime").timedelta(seconds=MAX_SESSION_SEC + 60)).to_jwt())
        self.room.on("track_subscribed", self._on_track)
        self.room.on("data_received", self._on_data)
        self.room.on("participant_disconnected", lambda p: self.done.set())
        self.room.on("disconnected", lambda *_: self.done.set())
        # Gemini first (prewarm) and LiveKit join in parallel
        async def gem():
            sess = aiohttp.ClientSession()
            self._http = sess
            self.ws = await sess.ws_connect(self.ws_url, max_msg_size=0, heartbeat=20)
            await self.ws.send_json(self.setup)
            while True:
                m = await self.ws.receive()
                if m.type in (aiohttp.WSMsgType.TEXT, aiohttp.WSMsgType.BINARY):
                    d = json.loads(m.data)
                    if "setupComplete" in d: return
                    if "error" in d: raise RuntimeError(str(d)[:200])
                else: raise RuntimeError("gemini ws closed before setup")
        await asyncio.gather(gem(), self.room.connect(LK_URL, tok))
        track = rtc.LocalAudioTrack.create_audio_track("omni-voice", self.src)
        await self.room.local_participant.publish_track(track, rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE))
        self.tasks.append(asyncio.create_task(self._gem_reader()))
        self.tasks.append(asyncio.create_task(self._limit()))
        await self._emit({"type": "ready"})
        log.info("session %s ready in %.2fs", self.room_name, time.time() - self.t0)

    async def _limit(self):
        await asyncio.sleep(MAX_SESSION_SEC); await self._emit({"type": "limit"}); self.done.set()

    async def _emit(self, obj, topic="omni"):
        try: await self.room.local_participant.publish_data(json.dumps(obj, ensure_ascii=False).encode(), reliable=True, topic=topic)
        except Exception as e: log.warning("emit fail %s", e)

    def _on_track(self, track, pub, part):
        if part.identity == "omni-agent": return
        if track.kind == rtc.TrackKind.KIND_AUDIO:
            self.tasks.append(asyncio.create_task(self._pump_audio(track)))
        elif track.kind == rtc.TrackKind.KIND_VIDEO:
            self.tasks.append(asyncio.create_task(self._pump_video(track)))

    def _on_data(self, pkt):
        # app -> worker control: {"type":"text","text":..} | {"type":"interrupt"} | {"type":"end"}
        try: d = json.loads(pkt.data.decode())
        except Exception: return
        if d.get("type") == "text":
            asyncio.create_task(self._gsend({"realtimeInput": {"text": d.get("text", "")}}))
        elif d.get("type") == "tool_result":
            cid = d.get("id", "")
            resp = d.get("result", {})
            if not isinstance(resp, dict): resp = {"output": resp}
            fr = {"id": cid, "name": self.tool_names.pop(cid, d.get("name", "")), "response": resp}
            asyncio.create_task(self._gsend({"toolResponse": {"functionResponses": [fr]}}))
        elif d.get("type") == "interrupt":
            self.src.clear_queue(); self.model_speaking = False
        elif d.get("type") == "end": self.done.set()

    async def _gsend(self, obj):
        if self.ws and not self.ws.closed: await self.ws.send_str(json.dumps(obj))

    async def _pump_audio(self, track):
        stream = rtc.AudioStream(track, sample_rate=16000, num_channels=1)
        async for ev in stream:
            b = base64.b64encode(bytes(ev.frame.data)).decode()
            await self._gsend({"realtimeInput": {"audio": {"data": b, "mimeType": "audio/pcm;rate=16000"}}})

    async def _pump_video(self, track):
        from PIL import Image
        stream = rtc.VideoStream(track, format=rtc.VideoBufferType.RGB24)
        async for ev in stream:
            now = time.time()
            if now - self.last_vid < 1.0 / FPS: continue   # continuous stream in, fixed rate out to the model
            self.last_vid = now
            f = ev.frame
            img = Image.frombytes("RGB", (f.width, f.height), bytes(f.data))
            if f.width > JPEG_W: img = img.resize((JPEG_W, int(f.height * JPEG_W / f.width)))
            buf = io.BytesIO(); img.save(buf, "JPEG", quality=70)
            await self._gsend({"realtimeInput": {"video": {"data": base64.b64encode(buf.getvalue()).decode(), "mimeType": "image/jpeg"}}})

    async def _gem_reader(self):
        async for m in self.ws:
            if m.type != aiohttp.WSMsgType.TEXT and m.type != aiohttp.WSMsgType.BINARY: break
            d = json.loads(m.data)
            tc = d.get("toolCall")
            if tc:
                for c in tc.get("functionCalls", []):
                    self.tool_names[c.get("id", "")] = c.get("name", "")
                    await self._emit({"type": "tool_call", "id": c.get("id", ""), "name": c.get("name", ""), "args": c.get("args", {})})
                continue
            tcc = d.get("toolCallCancellation")
            if tcc:
                await self._emit({"type": "tool_cancel", "ids": tcc.get("ids", [])}); continue
            sc = d.get("serverContent")
            if not sc: continue
            if sc.get("interrupted"):
                self.src.clear_queue(); self.model_speaking = False
                await self._emit({"type": "interrupted"}); continue
            for p in (sc.get("modelTurn") or {}).get("parts", []):
                inl = p.get("inlineData")
                if inl and inl.get("mimeType", "").startswith("audio/pcm"):
                    pcm = base64.b64decode(inl["data"])
                    if not self.model_speaking:
                        self.model_speaking = True
                        await self._emit({"type": "speaking", "t": time.time()})
                    n = len(pcm) // 2
                    fr = rtc.AudioFrame.create(24000, 1, n)
                    import numpy as _np; _np.frombuffer(fr.data, dtype=_np.int16)[:] = _np.frombuffer(pcm[: n * 2], dtype=_np.int16)
                    await self.src.capture_frame(fr)
            ot = sc.get("outputTranscription")
            if ot: await self._emit({"type": "text", "role": "assistant", "text": ot.get("text", "")})
            it = sc.get("inputTranscription")
            if it: await self._emit({"type": "text", "role": "user", "text": it.get("text", "")})
            if sc.get("turnComplete"):
                self.model_speaking = False; await self._emit({"type": "turn_complete"})
        self.done.set()

    async def run(self):
        await self.start()
        await self.done.wait()
        await self.close()

    async def close(self):
        for t in self.tasks: t.cancel()
        try: await self.room.disconnect()
        except Exception: pass
        try:
            if self.ws: await self.ws.close()
            await self._http.close()
        except Exception: pass
        STATS["agent_seconds"] += time.time() - self.t0
        STATS["active"] = max(0, STATS["active"] - 1)
        ACTIVE.pop(self.room_name, None)
        cu = getattr(self, "cu", None)
        if cu and BY_USER.get(cu) is self: BY_USER.pop(cu, None)

def build_setup(body, model):
    voice = body.get("voice", "Aoede")
    cfg = {"setup": {"model": model,
        "generationConfig": {"responseModalities": ["AUDIO"],
            "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}}},
        "systemInstruction": {"parts": [{"text": body.get("system_instruction", "You are a helpful vision assistant.")}]},
        "realtimeInputConfig": {"automaticActivityDetection": {"disabled": False}},
        **({"outputAudioTranscription": {}, "inputAudioTranscription": {}} if os.environ.get("TRANSCRIBE", "1") == "1" else {})}}
    tools = body.get("tools")
    if tools:
        if isinstance(tools, dict): tools = [tools]
        if tools and "name" in tools[0]: tools = [{"functionDeclarations": tools}]  # bare declarations
        cfg["setup"]["tools"] = tools
    return cfg

async def resolve_ws(req, body):
    if os.environ.get("GEMINI_WS_URL"):
        return os.environ["GEMINI_WS_URL"], body.get("model") or DEFAULT_MODEL
    fwd = {k: v for k, v in req.headers.items() if k.lower() in ("authorization", "x-app-key", "x-firebase-token", "content-type")}
    async with aiohttp.ClientSession() as s:
        async with s.post(GATEWAY + "/token", headers=fwd, json=body.get("token_request", {})) as r:
            if r.status != 200: raise web.HTTPUnauthorized(text=await r.text())
            j = await r.json()
    url = j.get("wsUrl")
    if not url or not j.get("token"): raise web.HTTPBadGateway(text="gateway gave no wsUrl/token")
    return url + j["token"], body.get("model") or DEFAULT_MODEL

async def session_handler(req):
    if STATS["active"] >= MAX_CONCURRENT: return web.json_response({"error": "busy"}, status=429)
    body = await req.json() if req.can_read_body else {}
    t0 = time.time()
    ws_url, model = await resolve_ws(req, body)
    room = "omni-" + uuid.uuid4().hex[:12]
    uid = "user-" + uuid.uuid4().hex[:8]
    s = Session(room, ws_url, build_setup(body, model), uid)
    cu = caller_uid(req)
    if cu:
        old = BY_USER.get(cu)
        if old and not old.done.is_set():
            old.done.set()  # one live session per user: a new one closes the old
        BY_USER[cu] = s
        s.cu = cu
    STATS["active"] += 1; STATS["sessions"] += 1; ACTIVE[room] = s
    async def runner():
        try: await s.run()
        except Exception as e:
            log.exception("session failed"); await s.close()
    asyncio.create_task(runner())
    user_tok = (api.AccessToken(LK_KEY, LK_SECRET).with_identity(uid).with_name("user")
        .with_grants(api.VideoGrants(room_join=True, room=room, can_publish=True, can_publish_data=True, can_subscribe=True))
        .with_ttl(__import__("datetime").timedelta(seconds=MAX_SESSION_SEC)).to_jwt())
    return web.json_response({"url": LK_URL, "token": user_tok, "room": room, "expiresInSec": MAX_SESSION_SEC,
                              "prep_ms": int((time.time() - t0) * 1000)})

async def health(_): return web.json_response({"ok": True, **STATS})

def app():
    a = web.Application(); a.add_routes([web.get("/health", health), web.post("/session", session_handler)]); return a

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    web.run_app(app(), port=int(os.environ.get("PORT", "8080")))
