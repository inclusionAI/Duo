// Local preview and calls share the same device settings and audio graph.
const defaults = {
  audio: { echoCancellation: true, noiseSuppression: true, channelCount: 1 },
  video: { facingMode: 'user', frameRate: { ideal: 24, max: 30 } },
};
const prefs = { mirror: true, volume: 1 };
try {
  Object.assign(prefs, JSON.parse(localStorage.getItem('duo.devices')));
} catch {
  // Private browsing can restrict access to persistent settings.
}
function remember(key, value) {
  prefs[key] = value;
  try {
    localStorage.setItem('duo.devices', JSON.stringify(prefs));
  } catch {
    // Keep the setting for this page.
  }
}

export function deviceError(err) {
  return (
    {
      TypeError: navigator.onLine
        ? '暂时无法连接服务，请稍后再试'
        : '网络已断开，请恢复网络后重新呼叫',
      TimeoutError: '连接超时，请稍后重试',
      NotAllowedError: '请在浏览器的网站设置中允许摄像头和麦克风，然后重试',
      NotFoundError: '未找到摄像头或麦克风，请检查设备连接',
      NotReadableError: '设备可能被占用，请关闭其他使用它的应用后重试',
      OverconstrainedError: '设备已不可用，请重新选择',
    }[err.name] || err.message
  );
}

function constraints(kind, exact) {
  if (!exact && !prefs[kind]) return defaults[kind];
  const { facingMode, ...options } = defaults[kind];
  return { ...options, deviceId: exact ? { exact } : { ideal: prefs[kind] } };
}

export class CallMedia {
  video = document.createElement('video');
  tracks = {};
  mirror = prefs.mirror;
  volume = prefs.volume;

  constructor(onDisconnect) {
    this.onDisconnect = onDisconnect;
    this.video.muted = this.video.autoplay = this.video.playsInline = true;
    this.video.classList.toggle('mirror', this.mirror);
  }

  async open(state) {
    if (!isSecureContext || !navigator.mediaDevices?.getUserMedia)
      throw Error('请使用 HTTPS 入口，并允许使用摄像头和麦克风');
    const ctx = (this.ctx = new AudioContext());
    await ctx.resume();
    if (this.closed) return;
    this.input = ctx.createAnalyser();
    this.output = ctx.createAnalyser();
    this.input.fftSize = this.output.fftSize = 512;
    this.speaker = ctx.createGain();
    this.speaker.gain.value = this.volume;
    this.speaker.connect(this.output).connect(ctx.destination);
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: constraints('audio'),
      video: constraints('video'),
    });
    if (this.closed) return stream.getTracks().forEach((t) => t.stop());
    for (const t of stream.getTracks()) {
      if (state) t.enabled = t.kind === 'video' ? state.camera : state.mic;
      this.attach(t);
    }
    await this.video.play();
  }

  attach(track) {
    const kind = track.kind;
    const old = this.tracks[kind];
    if (old) track.enabled = old.enabled;
    const stream = new MediaStream([track]);
    if (kind === 'video') {
      this.video.srcObject = stream;
    } else {
      const source = this.ctx.createMediaStreamSource(stream);
      this.source?.disconnect();
      this.source = source;
      source.connect(this.input);
    }
    this.tracks[kind] = track;
    track.onended = () =>
      this.onDisconnect(kind === 'audio' ? '麦克风已断开' : '摄像头已断开');
    old?.stop();
  }

  async select(kind, id) {
    const stream = await navigator.mediaDevices.getUserMedia({
      [kind]: constraints(kind, id),
    });
    const [track] = stream.getTracks();
    if (this.closed) return track.stop();
    this.attach(track);
    remember(kind, id);
  }

  setMirror(value) {
    this.video.classList.toggle('mirror', value);
    this.mirror = value;
    remember('mirror', value);
  }

  setVolume(value) {
    this.speaker.gain.setTargetAtTime(value, this.ctx.currentTime, 0.015);
    this.volume = value;
    remember('volume', value);
  }

  // Sample both meters at the same cadence, including buffered output at playback.
  meters(update) {
    const data = new Float32Array(512);
    const level = (analyser) => {
      analyser.getFloatTimeDomainData(data);
      let sum = 0;
      for (const x of data) sum += x * x;
      return Math.min(1, Math.sqrt(sum / data.length) * 8);
    };
    this.meterTimer = setInterval(
      () =>
        update(
          this.tracks.audio.enabled ? level(this.input) : 0,
          level(this.output),
        ),
      65,
    );
  }

  chime() {
    const ctx = this.ctx;
    const tone = ctx.createOscillator(),
      gain = ctx.createGain();
    const now = ctx.currentTime;
    tone.frequency.value = 660;
    tone.frequency.setValueAtTime(880, now + 0.09);
    gain.gain.setValueAtTime(0, now);
    gain.gain.linearRampToValueAtTime(0.035 * this.volume, now + 0.015);
    gain.gain.linearRampToValueAtTime(0, now + 0.23);
    tone.connect(gain).connect(ctx.destination);
    tone.start();
    tone.stop(now + 0.24);
  }

  close() {
    this.closed = true;
    clearInterval(this.meterTimer);
    Object.values(this.tracks).forEach((t) => t.stop());
    this.video.srcObject = null;
    this.ctx?.close().catch(() => {});
  }
}
