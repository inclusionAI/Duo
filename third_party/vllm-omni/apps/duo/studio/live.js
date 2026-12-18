import { gatewayUrl, setup, status } from './service.js';
import { CallMedia, deviceError } from './media.js';

const FPS = 24;
const FRAMES = 17;
const RATE = 16000;
const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const samplesAt = (block) => Math.ceil((block * FRAMES * RATE) / FPS);
const socketURL = (path) => gatewayUrl(path).replace(/^http/, 'ws');

// Use the deployed gateway's matching decoder and microphone worklet.
async function loadDecoder() {
  if (!window.decodeVideoFrames) {
    await new Promise((resolve, reject) => {
      const script = document.createElement('script');
      script.src = gatewayUrl('video_decoding.js');
      script.onload = resolve;
      script.onerror = () => reject(Error('无法加载视频解码器'));
      document.head.append(script);
    });
  }
  return window.h264Supported().catch(() => false);
}

function encode(pcm) {
  const bytes = new Uint8Array(pcm.buffer);
  let data = '';
  for (let i = 0; i < bytes.length; i += 8192)
    data += String.fromCharCode(...bytes.subarray(i, i + 8192));
  return btoa(data);
}

// Binary wire format: little-endian JSON length, metadata, PCM16, then video frames.
function unpack(buffer) {
  const length = new DataView(buffer).getUint32(0, true);
  const header = new TextDecoder().decode(new Uint8Array(buffer, 4, length));
  const packet = JSON.parse(header);
  let offset = 4 + length;
  packet.pcm = new Int16Array(
    buffer.slice(offset, offset + packet.audio_byte_length),
  );
  offset += packet.audio_byte_length;
  for (const frame of packet.video.frames) {
    frame.encodedBytes = new Uint8Array(buffer, offset, frame.byte_length);
    offset += frame.byte_length;
  }
  return packet;
}

export class LiveCall {
  state = { mic: true, camera: true, recording: false, label: '准备连接' };
  roleCanvas = document.createElement('canvas');
  media = new CallMedia((message) => this.fail(Error(message)));
  samples = [];
  queue = [];
  frames = [];
  sent = 0;
  received = 0;
  credit = 0;
  playEnd = 0;
  chain = Promise.resolve();

  constructor(person, update, failure) {
    this.person = person;
    this.update = update;
    this.failure = failure;
    this.offline = () => this.fail(Error('网络已断开，请恢复网络后重新呼叫'));
  }

  label(message) {
    this.state.label = message;
    if (!this.closed) this.update();
  }

  fail(error) {
    if (!this.closed) this.failure(error.message || '通话连接已断开');
  }

  async connect() {
    try {
      if (!navigator.onLine) return this.offline();
      window.addEventListener('offline', this.offline);
      const health = await status();
      if (!health.ready || health.busy)
        throw Error(
          health.busy
            ? '模型正在通话或处理视频，请稍后再试'
            : '模型正在准备，请稍后再试',
        );
      if (this.closed) return;
      this.label('请允许摄像头和麦克风');
      await this.media.open(this.state);
      if (this.closed) return;
      this.applyDevices();
      const ctx = this.media.ctx;
      this.media.meters(this.onLevels);
      this.label('正在连接 Duo');
      const [persona, h264] = await Promise.all([
        setup(this.person),
        loadDecoder(),
        ctx.audioWorklet.addModule(gatewayUrl('capture.js')).catch(() => {
          throw Error('音频组件加载失败，请检查网络后重试');
        }),
      ]);
      if (this.closed) return;
      this.mic = new AudioWorkletNode(ctx, 'mic-capture');
      const silent = ctx.createGain();
      silent.gain.value = 0;
      this.media.input
        .connect(this.mic)
        .connect(silent)
        .connect(ctx.destination);
      this.mic.port.onmessage = ({ data }) => {
        if (!this.capturing) return;
        if (!this.state.mic) data.fill(0);
        this.samples.push(...data);
        if (this.samples.length > RATE * 3)
          this.fail(Error('音视频采集落后，请保持页面在前台并重新通话'));
      };
      // Capture locally while the role initializes. Only submit after session.created.
      this.capture().catch((err) => this.fail(err));
      const url = 'ws?setup=1&binary=1&credits=1' + (h264 ? '&video=h264' : '');
      const ws = (this.ws = new WebSocket(socketURL(url)));
      ws.binaryType = 'arraybuffer';
      ws.onopen = () => this.send(persona);
      ws.onmessage = (e) => {
        try {
          this.receive(
            typeof e.data === 'string' ? JSON.parse(e.data) : unpack(e.data),
          );
        } catch (err) {
          this.fail(err);
        }
      };
      ws.onerror = () => this.fail(Error('连接失败，请检查网络或稍后重试'));
      ws.onclose = () => this.fail(Error('模型连接已关闭'));
      this.watchdog = setInterval(() => {
        const delayMs = performance.now() - this.lastPacket;
        if (this.started && delayMs > 8000 && !this.state.stalled) {
          this.state.stalled = true;
          this.update();
        }
        if (delayMs > 45000) this.fail(Error('模型响应超时，请稍后重试'));
      }, 3000);
      this.lastPacket = performance.now();
    } catch (err) {
      this.fail(Error(deviceError(err)));
    }
  }

  applyDevices() {
    const { audio, video } = this.media.tracks;
    if (audio) audio.enabled = this.state.mic;
    if (video) video.enabled = this.state.camera;
    for (const block of this.queue) {
      if (!this.state.mic) block.speech = false;
      if (!this.state.camera) block.frames.fill(this.black);
    }
    if (!this.state.mic) this.samples.fill(0);
    if (!this.state.camera) this.pendingFrames?.fill(this.black);
  }

  send(packet) {
    if (this.ws?.readyState === WebSocket.OPEN)
      this.ws.send(JSON.stringify(packet));
  }

  receive(p) {
    if (p.type !== 'demo.progress') this.lastPacket = performance.now();
    if (Number.isSafeInteger(p.server_event_seq))
      this.send({
        type: 'session.event_ack',
        server_event_seq: p.server_event_seq,
      });
    if (this.closed) {
      if (p.type === 'response.output_audio.delta' && p.video) this.received++;
      return;
    }
    if (this.state.stalled && p.type !== 'demo.progress') {
      this.state.stalled = false;
      this.update();
    }
    switch (p.type) {
      case 'conversation.item.input_audio_transcription.completed':
        if (p.item_id && p.item_id === this.lastInputId) return;
        this.lastInputId = p.item_id;
        this.onCaption('self', p.transcript || '');
        break;
      case 'response.output_audio_transcript.delta': {
        // Duo sends the transcript immediately after its matching binary AV packet.
        const cue = this.lastCue;
        if (!cue || cue.response !== p.response_id || !p.delta) return;
        cue.text = p.delta;
        if (cue === this.playingCue) this.onCaption('role', cue.text);
        break;
      }
      case 'demo.recording':
        this.record = {
          id: p.id,
          personaId: this.person.id,
          name: this.person.name,
          image: this.person.image,
          intro: this.person.intro,
          date: Date.now(),
          duration: 0,
          pending: true,
        };
        this.onRecording(this.record);
        this.state.recording = true;
        this.update();
        if (p.input_credit_key) {
          const path =
            'input-credits/' + encodeURIComponent(p.input_credit_key);
          this.credits = new WebSocket(socketURL(path));
          this.credits.onmessage = (e) => {
            const { through } = JSON.parse(e.data);
            this.credit = Math.max(this.credit, Math.min(this.sent, through));
          };
        }
        break;
      case 'demo.recording_warning':
        this.state.recording = false;
        this.update();
        break;
      case 'demo.preparing':
        this.label('准备角色 · ' + p.elapsed_s + ' 秒');
        break;
      case 'session.created':
        this.label('正在生成首帧');
        this.paint();
        this.submit().catch((err) => this.fail(err));
        break;
      case 'response.output_audio.delta': {
        if (!p.video) return;
        this.received++;
        const cue = { response: p.response_id, text: '' };
        this.lastCue = cue;
        this.chain = this.chain
          .then(() => this.play(p, cue))
          .catch((err) => this.fail(err));
        break;
      }
      case 'error':
        this.fail(Error(p.error?.message || '服务返回错误'));
    }
  }

  // A commit pairs exactly 17 frames with the corresponding fractional 16 kHz interval.
  async capture() {
    const video = this.media.video;
    const scale = Math.min(1, 320 / video.videoWidth, 384 / video.videoHeight);
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(2, 2 * Math.round((video.videoWidth * scale) / 2));
    canvas.height = Math.max(
      2,
      2 * Math.round((video.videoHeight * scale) / 2),
    );
    const ctx = canvas.getContext('2d', { alpha: false });
    const jpeg = () => canvas.toDataURL('image/jpeg', 0.82).split(',')[1];
    this.black = jpeg();
    let next = performance.now();
    for (let block = 0; !this.closed; block++) {
      // Cap queued media at ~5.7s. The same limit applies during warmup and a slow call.
      if (this.queue.length >= 8) {
        this.capturing = false;
        this.state.paused = true;
        this.update();
        while (!this.closed && this.queue.length > 1) await delay(25);
        if (this.closed) return;
        this.samples.length = 0;
        this.state.paused = false;
        next = performance.now();
      }
      if (!this.capturing) {
        this.capturing = true;
        this.update();
      }
      const frames = (this.pendingFrames = []);
      for (let i = 0; i < FRAMES; i++) {
        await delay(Math.max(0, next - performance.now()));
        if (this.closed) return;
        next += 1000 / FPS;
        const ready = this.state.camera && video.readyState >= 2;
        if (ready) ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
        frames.push(ready ? jpeg() : this.black);
      }
      const count = samplesAt(block + 1) - samplesAt(block);
      while (!this.closed && this.samples.length < count) await delay(5);
      if (this.closed) return;
      const pcm = Float32Array.from(this.samples.splice(0, count));
      const speech =
        this.state.mic &&
        pcm.reduce((sum, x) => sum + x * x, 0) / count > 0.007 ** 2;
      this.queue.push({ frames, pcm, speech });
      // Let speech catch up by skipping stale silence.
      if (this.queue.length > 2) {
        const stale = this.queue.findIndex((b) => !b.speech);
        if (stale >= 0 && stale < this.queue.length - 1)
          this.queue.splice(stale, 1);
      }
    }
  }

  // Keep capturing speech while the gateway works through earlier blocks.
  async submit() {
    while (!this.closed) {
      if (!this.queue.length || !this.canSend()) {
        await delay(10);
        continue;
      }
      const { frames, pcm, speech } = this.queue.shift();
      if (!speech) pcm.fill(0);
      const append = {
        type: 'input_audio_buffer.append',
        format: 'pcm_f32le',
        sample_rate_hz: RATE,
      };
      for (let i = 0; i < FRAMES; i += 2)
        this.send({
          ...append,
          audio: '',
          is_speech: false,
          video_frames: frames.slice(i, i + 2),
        });
      const audio = encode(pcm);
      this.send(
        speech
          ? { ...append, audio, is_speech: true, video_frames: [] }
          : { type: 'demo.record_audio', audio },
      );
      this.sent++;
      this.send({ type: 'input_audio_buffer.commit', final: true });
    }
  }

  canSend() {
    return (
      this.sent - Math.max(this.received, this.credit) < 2 &&
      this.sent - this.received < 4 &&
      this.ws.bufferedAmount < 1024 * 1024
    );
  }

  async play(packet, cue) {
    if (this.closed) return;
    const {
      pcm,
      video,
      transport_audio_channels: channels = 2,
      transport_audio_rate: rate = 32000,
    } = packet;
    const ctx = this.media.ctx;
    const buffer = ctx.createBuffer(channels, pcm.length / channels, rate);
    for (let ch = 0; ch < channels; ch++) {
      const data = buffer.getChannelData(ch);
      for (let i = 0; i < data.length; i++)
        data[i] = pcm[i * channels + ch] / 32768;
    }
    const images = await window.decodeVideoFrames(this, video);
    if (this.closed) return images.forEach((img) => img.close?.());
    const time = Math.max(ctx.currentTime + 0.045, this.playEnd);
    this.playEnd = time + buffer.duration;
    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(this.media.speaker);
    source.start(time);
    images.forEach((img, i) =>
      this.frames.push({ time: time + i / FPS, img, cue }),
    );
    source.onended = () => {
      const ms = Math.floor(((video.chunk_index + 1) * FRAMES * 1000) / FPS);
      if (!this.closed)
        this.send({
          type: 'playback.ack',
          played_ms: ms,
          committed_ms: ms,
          response_id: packet.response_id,
        });
    };
  }

  paint() {
    let image;
    while (
      this.frames.length &&
      this.frames[0].time <= this.media.ctx.currentTime
    ) {
      image?.close?.();
      const frame = this.frames.shift();
      image = frame.img;
      if (frame.cue !== this.playingCue) {
        this.playingCue = frame.cue;
        if (frame.cue.text) this.onCaption('role', frame.cue.text);
      }
    }
    if (image) {
      const canvas = this.roleCanvas;
      const w = image.displayWidth || image.naturalWidth;
      const h = image.displayHeight || image.naturalHeight;
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      canvas.getContext('2d').drawImage(image, 0, 0);
      image.close?.();
      if (!this.started) {
        this.started = performance.now();
        this.label('通话中');
        this.media.chime();
        this.onConnected();
      }
    }
    this.raf = requestAnimationFrame(() => this.paint());
  }

  async closeSocket() {
    const ws = this.ws;
    if (!ws || ws.readyState !== WebSocket.OPEN) return ws?.close();
    // No new uploads after hang-up. Drain only blocks that were already committed.
    const deadline = performance.now() + 6000;
    while (
      this.received &&
      this.received < this.sent &&
      ws.readyState === WebSocket.OPEN &&
      performance.now() < deadline
    )
      await delay(25);
    if (ws.readyState !== WebSocket.OPEN) return;
    this.send({ type: 'session.close' });
    const timeout = setTimeout(() => ws.close(), 3000);
    ws.onclose = () => clearTimeout(timeout);
  }

  finish() {
    if (this.closed) return;
    this.closed = true;
    this.capturing = false;
    this.queue.length = 0;
    clearInterval(this.watchdog);
    cancelAnimationFrame(this.raf);
    window.removeEventListener('offline', this.offline);
    this.media.close();
    this.credits?.close();
    this.mic?.port.close();
    this.frames.forEach(({ img }) => img.close?.());
    if (this.decoder?.state === 'configured') this.decoder.close();
    this.decodePending?.forEach((p) => p.reject(Error('通话已结束')));
    this.decodePending?.clear();
    this.closeSocket();
    if (!this.record || !this.sent) return;
    this.record.duration = (this.received * FRAMES) / FPS;
    return this.record;
  }
}
