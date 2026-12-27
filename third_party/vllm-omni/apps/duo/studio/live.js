import { decideCall, gatewayUrl, setup, status } from './service.js';
import { CallMetrics, sliceTiming } from './metrics.js';
import { CallMedia, callSeed, deviceError } from './media.js';

const FPS = 24;
const FRAMES = 17;
const TOKEN_HISTORY = 96; // Keep more than a full column, including on tall screens.
const RATE = 16000;
const SILENT_QUEUE_LIMIT = 2;
export const captureSpec = Object.freeze({
  fps: FPS, framesPerBlock: FRAMES, pcmRate: RATE, silentQueueLimit: SILENT_QUEUE_LIMIT,
});
const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const samplesAt = (block) => Math.ceil((block * FRAMES * RATE) / FPS);
const socketURL = (path) => gatewayUrl(path).replace(/^http/, 'ws');

// Reuse the same WSOLA implementation and frame selection as Classic.
const scripts = new Map();
function loadScript(name, entry) {
  if (typeof window[entry] === 'function') return Promise.resolve();
  if (!scripts.has(name)) {
    const script = document.createElement('script');
    script.src = gatewayUrl(name);
    const loaded = new Promise((resolve, reject) => {
      script.onerror = () => {
        scripts.delete(name);
        script.remove();
        reject(Error('无法加载通话组件 ' + name));
      };
      script.onload = () =>
        typeof window[entry] === 'function' ? resolve() : script.onerror();
    });
    scripts.set(name, loaded);
    document.head.append(script);
  }
  return scripts.get(name);
}
async function loadCallScripts() {
  await Promise.all([
    loadScript('video_decoding.js', 'decodeVideoFrames'),
    loadScript('catchup.js', 'catchupAudio'),
    loadScript('input_catchup.js?v=mic2', 'micActivity'),
  ]);
  return window.h264Supported().catch(() => false);
}

const append = {
  type: 'input_audio_buffer.append',
  format: 'pcm_f32le',
  sample_rate_hz: RATE,
};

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
  metrics = new CallMetrics();
  state = { mic: true, camera: true, recording: false, label: '准备连接' };
  roleCanvas = document.createElement('canvas');
  media = new CallMedia((message) => this.fail(Error(message)));
  samples = [];
  queue = [];
  frames = [];
  sent = 0;
  received = 0;
  nextLatent = 0;
  credit = 0;
  playEnd = 0;
  // The gateway acknowledges one input item per submitted block. ASR may
  // complete while a later block is already in flight.
  inputCount = 0;
  inputItems = new Map();
  tokenRows = [];
  chain = Promise.resolve();

  constructor(person, update, failure, speakerMode = 'raw', asrPreset = 'default', seed) {
    this.person = person;
    this.update = update;
    this.failure = failure;
    this.requestedSpeakerMode = speakerMode;
    this.seed = callSeed(seed);
    this.activeSpeakerMode = 'raw';
    this.requestedAsrPreset = asrPreset || 'default';
    this.activeAsrPreset = 'default';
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
      let before = performance.now();
      let health = await status();
      if (health.busy && LiveCall.closing && !this.closed) {
        this.label('正在结束上一通通话');
        await LiveCall.closing;
        if (this.closed) return;
        before = performance.now();
        health = await status();
      }
      this.metrics.rtt = performance.now() - before;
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
      const ctx = this.media.inputCtx;
      this.media.meters(this.onLevels);
      this.label('正在连接 Duo');
      const [persona, h264] = await Promise.all([
        setup(this.person),
        loadCallScripts(),
        ctx.audioWorklet.addModule(gatewayUrl('capture.js')).catch(() => {
          throw Error('音频组件加载失败，请检查网络后重试');
        }),
      ]);
      if (this.closed) return;
      if (this.roleCanvas.parentElement?.dataset && persona?.orientation) {
        this.roleCanvas.parentElement.dataset.orientation = persona.orientation;
      }
      this.mic = new AudioWorkletNode(ctx, 'mic-capture');
      const silent = ctx.createGain();
      silent.gain.value = 0;
      this.media.input
        .connect(this.mic)
        .connect(silent)
        .connect(ctx.destination);
      const mode = health.speaker_gate ? this.requestedSpeakerMode : 'raw';
      this.activeSpeakerMode = mode;
      const asrPreset =
        Array.isArray(health.asr_presets) &&
        health.asr_presets.includes(this.requestedAsrPreset)
          ? this.requestedAsrPreset
          : 'default';
      this.activeAsrPreset = asrPreset;
      if (mode === 'enroll') {
        if (!this.state.mic) {
          this.state.mic = true;
          this.applyDevices();
        }
        const enrollment = await this.recordSpeakerEnrollment();
        if (this.closed) return;
        this.enrollment = enrollment;
        this.label('正在校验主讲人声音…');
      }
      this.mic.port.onmessage = ({ data }) => {
        if (!this.capturing) return;
        if (!this.state.mic) data.fill(0);
        this.samples.push(...data);
        if (this.samples.length > RATE * 3)
          this.fail(Error('音视频采集落后，请保持页面在前台并重新通话'));
      };
      const url =
        'ws?setup=1&binary=1&credits=1&latent=1' +
        (mode === 'raw' ? '' : '&speaker=' + encodeURIComponent(mode)) +
        (asrPreset && asrPreset !== 'default'
          ? '&asr_preset=' + encodeURIComponent(asrPreset)
          : '') +
        (h264 ? '&video=h264' : '');
      const ws = (this.ws = new WebSocket(socketURL(url)));
      ws.binaryType = 'arraybuffer';
      ws.onopen = () => {
        if (this.closed) return;
        if (this.enrollment) {
          ws.send(this.enrollment);
          this.metrics.up += this.enrollment.byteLength;
          this.enrollment.fill(0);
          delete this.enrollment;
        }
        this.send({
          ...persona,
          seed: this.seed,
          recording_name: this.person.name,
          recording_persona: this.person.id,
        });
      };
      ws.onmessage = (e) => {
        try {
          const arrival = performance.now();
          this.metrics.down +=
            typeof e.data === 'string'
              ? new TextEncoder().encode(e.data).length
              : e.data.byteLength;
          this.receive(
            typeof e.data === 'string' ? JSON.parse(e.data) : unpack(e.data),
            arrival,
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

  async recordSpeakerEnrollment() {
    const samples = new Float32Array(5 * RATE);
    let offset = 0;
    this.mic.port.onmessage = ({ data }) => {
      const part = data.subarray(0, samples.length - offset);
      samples.set(part, offset);
      offset += part.length;
    };
    const deadline = performance.now() + 12000;
    try {
      while (offset < samples.length) {
        if (this.closed) return null;
        if (performance.now() > deadline)
          throw Error('未收到足够的麦克风音频，请检查设备后重试');
        this.label(
          '请主讲人单独说话 · 录音剩余 ' +
            Math.ceil((samples.length - offset) / RATE) +
            ' 秒',
        );
        await delay(50);
      }
      return samples;
    } finally {
      this.mic.port.onmessage = null;
    }
  }

  applyDevices() {
    const { audio, video } = this.media.tracks;
    if (audio) audio.enabled = this.state.mic;
    if (video) video.enabled = this.state.camera;
    for (const block of this.queue) {
      if (!this.state.mic) {
        block.speech = false;
        block.samples.fill(0);
      }
      if (!this.state.camera) block.frames.fill(this.black);
    }
    if (!this.state.mic) {
      this.media.micTail = false;
      this.samples.fill(0);
    }
    if (!this.state.camera) this.pendingFrames?.fill(this.black);
  }

  send(packet) {
    if (this.ws?.readyState !== WebSocket.OPEN) return;
    const payload = JSON.stringify(packet);
    this.ws.send(payload);
    // Media and control messages use ASCII. Only setup can include user text.
    this.metrics.up += packet.type
      ? payload.length
      : new TextEncoder().encode(payload).length;
  }

  receive(p, arrival) {
    if (p.type !== 'demo.progress') this.lastPacket = performance.now();
    if (Number.isSafeInteger(p.server_event_seq))
      this.send({
        type: 'session.event_ack',
        server_event_seq: p.server_event_seq,
      });
    // Transport ACKs are per event. Credits, draining and input admission
    // continue to count complete 17-frame blocks, even after hang-up.
    if (p.type === 'response.output_audio.delta' && p.video) {
      const v = p.video;
      this.transport = {
        binary: p.pcm instanceof Int16Array,
        h264: v.codec === 'h264',
        latent: v.latent_index != null,
      };
      if (v.latent_index != null) {
        const part = v.latent_index;
        if (
          v.chunk_index !== this.received ||
          part !== this.nextLatent ||
          v.latent_count !== 5 ||
          v.chunk_complete !== (part === 4) ||
          v.frames.length !== (part === 0 ? 1 : 4)
        )
          throw Error('音视频分片不连续');
        this.nextLatent = (part + 1) % 5;
      }
      if (v.chunk_complete !== false) this.received++;
    }
    if (this.closed) return;
    if (this.state.stalled && p.type !== 'demo.progress') {
      this.state.stalled = false;
      this.update();
    }
    switch (p.type) {
      case 'cam.decision': {
        const statusText = p.locked
          ? '声纹已锁定'
          : p.expired
            ? '仅检测语音'
            : '声纹学习中';
        this.state.speakerNote =
          statusText + ' · ' + (p.allowed ? '通过' : '拦截');
        this.update();
        return;
      }
      case 'input_audio_buffer.committed': {
        if (p.event?.no_response || this.inputItems.has(p.item_id)) return;
        const index = this.inputCount++;
        if (p.item_id)
          this.inputItems.set(p.item_id, {
            index,
            text: p.event?.transcript || '',
          });
        if (this.inputItems.size > 20)
          this.inputItems.delete(this.inputItems.keys().next().value);
        break;
      }
      case 'conversation.item.input_audio_transcription.completed': {
        const input = this.inputItems.get(p.item_id);
        if (input && p.transcript) {
          input.text = p.transcript;
          if (this.tokenRows.some((row) => row.input === input))
            this.onTokens?.();
        }
        if (p.item_id && p.item_id === this.lastInputId) return;
        this.lastInputId = p.item_id;
        this.onCaption('self', p.transcript || '');
        break;
      }
      case 'response.output_audio_transcript.delta': {
        // Duo sends the transcript immediately after its matching binary AV packet.
        const cue = this.lastCue;
        if (!cue || cue.response !== p.response_id || !p.delta) return;
        cue.text = p.delta;
        if (cue === this.playingCue) {
          this.onCaption('role', cue.text);
          this.onTokens?.();
        }
        break;
      }
      case 'demo.recording':
        this.control = p.control;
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
        this.state.recording = true;
        if (this.activeSpeakerMode !== 'raw') {
          this.state.speakerNote =
            this.activeSpeakerMode === 'auto' ? '声纹学习中' : '声纹已注册';
        }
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
        this.capture().catch((err) => this.fail(err));
        this.submit().catch((err) => this.fail(err));
        break;
      case 'response.output_audio.delta': {
        if (!p.video) return;
        const index = p.video.chunk_index;
        if (!p.video.latent_index) {
          this.lastCue = {
            index,
            input: Array.from(this.inputItems.values()).find(
              (item) => item.index === index,
            ),
            action: p.video.action,
            response: p.response_id,
            text: '',
            sample: this.metrics.receive(p.video, arrival),
          };
        }
        const cue = this.lastCue;
        if (p.video.chunk_complete !== false)
          this.metrics.complete(cue.sample, p.video);
        this.chain = this.chain
          .then(() => this.play(p, cue))
          .catch((err) => this.fail(err));
        break;
      }
      case 'error':
        this.fail(Error(p.error?.message || '服务返回错误'));
    }
  }

  sendFrames(frames) {
    this.send({ ...append, audio: '', is_speech: false, video_frames: frames });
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
    const jpeg = () => canvas.toDataURL('image/jpeg', 0.76).split(',')[1];
    this.black = jpeg();
    let next = performance.now();
    for (let block = 0; !this.closed; block++) {
      // Do not build up a queue behind a cold first inference.
      if (block === 1) {
        this.capturing = false;
        this.label('等待首帧，已暂停收音');
        while (!this.closed && !this.started) await delay(10);
        if (this.closed) return;
        this.samples.length = 0;
        next = performance.now();
      }
      // Under sustained overload, resume automatically after draining the queue.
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
      // Decide when the first pair is ready, after submit() can drain the previous block.
      let uploaded = false;
      let capture;
      const frames = (this.pendingFrames = []);
      while (frames.length < FRAMES) {
        await delay(Math.max(0, next - performance.now()));
        if (this.closed) return;
        if (!frames.length) capture = performance.now();
        next += 1000 / FPS;
        const ready = this.state.camera && video.readyState >= 2;
        if (ready) ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
        frames.push(ready ? jpeg() : this.black);
        if (frames.length === 2 && this.canSend()) {
          // A one-frame remainder plus a fresh block never reaches the 19-frame
          // threshold. Fold it into this capture to re-enable early uploads.
          if (this.queue.length === 1 && this.queue[0].frames.length === 1) {
            const tail = this.queue.shift();
            frames.unshift(tail.frames[0]);
            this.samples.unshift(...tail.samples);
            capture = tail.capturedAt;
          }
          uploaded = !this.queue.length;
          if (uploaded) this.sendFrames(frames.slice(0, 2));
        } else if (uploaded && frames.length % 2 === 0) {
          this.sendFrames(frames.slice(-2));
        } else if (uploaded && frames.length === FRAMES) {
          this.sendFrames(frames.slice(-1));
        }
      }
      const count = samplesAt(block + 1) - samplesAt(block);
      while (!this.closed && this.samples.length < count) await delay(5);
      if (this.closed) return;
      const pcm = Float32Array.from(this.samples.splice(0, count));
      const speech = this.state.mic && this.media.detectSpeech(pcm);
      if (!speech) pcm.fill(0);
      this.queue.push({
        frames,
        samples: pcm,
        speech,
        uploaded,
        capturedAt: capture,
      });
      while (this.queue.length > SILENT_QUEUE_LIMIT) {
        const stale = this.queue.findIndex(
          (b, i) => i < this.queue.length - 1 && !b.speech && !b.uploaded,
        );
        if (stale < 0) break;
        this.queue.splice(stale, 1);
        this.metrics.dropped++;
      }
    }
  }

  async submit() {
    while (!this.closed) {
      const block =
        this.queue.length &&
        this.canSend() &&
        window.nextInputBlock(this.queue, true, this.media.inputCtx);
      if (!block) {
        await delay(8);
        continue;
      }
      const { frames, samples: pcm, speech, capturedAt: capture } = block;
      if (block.accelerated) this.metrics.inputCatchups++;
      if (!block.uploaded) {
        for (let i = 0; i < FRAMES; i += 2)
          this.sendFrames(frames.slice(i, i + 2));
      }
      const audio = encode(pcm);
      this.send(
        // CAM++ needs even zeroed blocks to advance its streaming state.
        speech || this.activeSpeakerMode !== 'raw'
          ? { ...append, audio, is_speech: true, video_frames: [] }
          : { type: 'demo.record_audio', audio },
      );
      this.metrics.commit(this.sent, {
        capture,
        // Count only source media time. Scheduling, speech detection and
        // catch-up processing after the logical end all count toward latency.
        ready: capture + (block.consumedFrames * 1000) / FPS,
        commit: performance.now(),
      });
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
    const first = !packet.video.latent_index;
    const {
      pcm,
      video,
      transport_audio_channels: channels = 2,
      transport_audio_rate: rate = 32000,
    } = packet;
    const ctx = this.media.ctx;
    let buffer = ctx.createBuffer(channels, pcm.length / channels, rate);
    for (let ch = 0; ch < channels; ch++) {
      const data = buffer.getChannelData(ch);
      for (let i = 0; i < data.length; i++)
        data[i] = pcm[i * channels + ch] / 32768;
    }
    const images = await window.decodeVideoFrames(this, video);
    if (this.closed) return images.forEach((img) => img.close?.());
    const backlog = this.playEnd - ctx.currentTime;
    // A burst of five parts belongs to one block. Don't count the early
    // parts as playback backlog when choosing the catch-up rate.
    if (first)
      cue.speed = backlog > 0.1 ? 1 + Math.min(0.12, (backlog - 0.08) * 0.25) : 1;
    const originalLength = buffer.length;
    buffer = window.catchupAudio(buffer, cue.speed, ctx);
    const rateScale = originalLength / buffer.length;
    if (first) cue.rate = rateScale;
    if (first && cue.sample) cue.sample.decoded = performance.now();
    // Continue a scheduled slice without adding a fresh 45 ms buffer.
    const time = first
      ? Math.max(ctx.currentTime + 0.045, this.playEnd)
      : Math.max(ctx.currentTime, this.playEnd);
    if (first) cue.wait = time - ctx.currentTime;
    this.playEnd = time + buffer.duration;
    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(this.media.speaker);
    source.start(time);
    // Frames in one packet share a measurement; all five packets share a cue.
    const slice = sliceTiming(video);
    images.forEach((img, i) =>
      this.frames.push({ time: time + i / (FPS * rateScale), img, cue, slice }),
    );
    source.onended = () => {
      const stop = video.frame_stop ?? (video.chunk_index + 1) * FRAMES;
      const ms = Math.floor((stop * 1000) / FPS);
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
    let image, slice;
    while (
      this.frames.length &&
      this.frames[0].time <= this.media.ctx.currentTime
    ) {
      image?.close?.();
      const frame = this.frames.shift();
      image = frame.img;
      slice = frame.slice;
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
        if (canvas.parentElement?.dataset) {
          canvas.parentElement.dataset.orientation = w > h ? 'landscape' : 'portrait';
        }
      }
      canvas.getContext('2d', { alpha: false }).drawImage(image, 0, 0);
      if (!this.playingCue.drawn && this.onTokens) {
        this.tokenRows.push(this.playingCue);
        if (this.tokenRows.length > TOKEN_HISTORY) this.tokenRows.shift();
        this.onTokens();
      }
      this.metrics.draw(this.playingCue, this, slice);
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

  async closeSocket(decision) {
    if (decision && this.record) {
      const submit = () => decideCall(this.record.id, this.control, decision);
      try {
        await submit().catch(submit);
      } catch {
        this.onDecisionError?.(decision);
      }
    }
    const ws = this.ws;
    if (!ws || ws.readyState !== WebSocket.OPEN) return ws?.close();
    // No new uploads after hang-up. Drain only blocks that were already committed.
    const deadline = performance.now() + 6000;
    while (
      decision === 'save' &&
      (this.received || this.nextLatent) &&
      this.received < this.sent &&
      ws.readyState === WebSocket.OPEN &&
      performance.now() < deadline
    )
      await delay(25);
    if (ws.readyState !== WebSocket.OPEN) return;
    this.send({ type: 'session.close' });
    await new Promise((resolve) => {
      const timeout = setTimeout(() => {
        ws.close();
        resolve();
      }, 3000);
      ws.onclose = () => {
        clearTimeout(timeout);
        resolve();
      };
    });
  }

  finish(decision) {
    if (this.closed) return;
    this.closed = true;
    this.capturing = false;
    this.queue.length = 0;
    clearInterval(this.watchdog);
    this.metrics.close();
    cancelAnimationFrame(this.raf);
    window.removeEventListener('offline', this.offline);
    this.media.close();
    this.credits?.close();
    this.mic?.port.close();
    this.frames.forEach(({ img }) => img.close?.());
    if (this.decoder?.state === 'configured') this.decoder.close();
    this.decodePending?.forEach((p) => p.reject(Error('通话已结束')));
    this.decodePending?.clear();
    const closing = this.closeSocket(decision);
    if (this.ws) {
      LiveCall.closing = closing;
      closing.finally(() => {
        if (LiveCall.closing === closing) {
          LiveCall.closing = null;
          this.onReleased?.();
        }
      });
    }
    if (decision !== 'save' || !this.record || !this.sent) return;
    this.record.duration = (this.received * FRAMES) / FPS;
    this.onRecording?.(this.record);
    return this.record;
  }
}
