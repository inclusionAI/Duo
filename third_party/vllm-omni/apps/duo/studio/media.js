import { gatewayUrl } from './service.js';

const BUILTIN = {
  volume: 1,
  mirror: true,
  noiseSuppression: true,
  echoCancellation: true,
  autoGainControl: false,
  speakerMode: 'raw',
  asrPreset: 'rb1_w10_tail64',
  seed: 42,
  gateEnabled: true,
  gateDb: -40,
};
const SPEAKER_MODES = new Set(['enroll', 'auto', 'raw']);
export const ASR_PRESET_OPTIONS = Object.freeze([
  Object.freeze({
    id: 'default',
    label: '默认（窗口 4 · 即时提交）',
    hint: '当前工作树默认四窗口无回退（RP=1.05 · max=64 · 语种偏置）',
  }),
  Object.freeze({
    id: 'rb1_w4',
    label: '固定回退 1 token · 窗口 4',
    hint: '扣住末 1 个完整 BPE token · 4 块滑窗（~2.8s）· 静音/停顿吐出',
  }),
  Object.freeze({
    id: 'rb1_w10',
    label: '固定回退 1 token · 窗口 10',
    hint: '扣住末 1 个完整 BPE token · 10 块滑窗（~7.1s）· 静音/停顿吐出',
  }),
  Object.freeze({
    id: 'rb1_w15',
    label: '固定回退 1 token · 窗口 15',
    hint: '扣住末 1 个完整 BPE token · 15 块滑窗（~10.6s）· 静音/停顿吐出',
  }),
  Object.freeze({
    id: 'rb1_w20',
    label: '固定回退 1 token · 窗口 20',
    hint: '扣住末 1 个完整 BPE token · 20 块滑窗（~14.2s）· 静音/停顿吐出',
  }),
  Object.freeze({
    id: 'rb2_w4',
    label: '固定回退 2 token · 窗口 4',
    hint: '扣住末 2 个完整 BPE token · 4 块滑窗（~2.8s）· 静音/停顿吐出',
  }),
  Object.freeze({
    id: 'rb2_w10',
    label: '固定回退 2 token · 窗口 10',
    hint: '扣住末 2 个完整 BPE token · 10 块滑窗（~7.1s）· 静音/停顿吐出',
  }),
  Object.freeze({
    id: 'rb2_w15',
    label: '固定回退 2 token · 窗口 15',
    hint: '扣住末 2 个完整 BPE token · 15 块滑窗（~10.6s）· 静音/停顿吐出',
  }),
  Object.freeze({
    id: 'rb2_w20',
    label: '固定回退 2 token · 窗口 20',
    hint: '扣住末 2 个完整 BPE token · 20 块滑窗（~14.2s）· 静音/停顿吐出',
  }),
  Object.freeze({
    id: 'w10_rb0',
    label: '即时提交 · 窗口 10',
    hint: '不暂扣尾字 · 10 块滑窗（~7.1s）· 窗口 10 无回退对照',
  }),
  Object.freeze({
    id: 'rb1_w10_tail160',
    label: '动态回退 0~1 · 窗口 10（160ms 尾静音）',
    hint: '说话中扣末 1 token · 块尾静音 ≥160ms 当块提交且不清窗',
  }),
  Object.freeze({
    id: 'rb1_w10_tail96',
    label: '动态回退 0~1 · 窗口 10（96ms 尾静音）',
    hint: '说话中扣末 1 token · 块尾静音 ≥96ms 当块提交且不清窗',
  }),
  Object.freeze({
    id: 'rb1_w10_tail64',
    label: '动态回退 0~1 · 窗口 10（64ms 尾静音）',
    hint: '说话中扣末 1 token · 块尾静音 ≥64ms 当块提交且不清窗',
  }),
  Object.freeze({
    id: 'rb1_w10_tail32',
    label: '动态回退 0~1 · 窗口 10（32ms 尾静音）',
    hint: '说话中扣末 1 token · 块尾静音 ≥32ms 当块提交且不清窗',
  }),
  Object.freeze({
    id: 'rb1_w10_tail160_fastopen',
    label: '动态回退 0~1 · 窗口 10（160ms + 首句放行）',
    hint: '160ms 尾静音提交 · 首句尾静音 ≥256ms 且无待定尾字直接放行门控',
  }),
  Object.freeze({
    id: 'rb1_w10_tail_conf',
    label: '动态回退 0~1 · 窗口 10（尾静音 + 置信度）',
    hint: '尾静音 ≥192ms 直接提交 · 96~191ms 结合末 token 置信度/句末标点提交',
  }),
  Object.freeze({
    id: 'rb2_w10_tail160',
    label: '动态回退 0~2 · 窗口 10（160ms 尾静音）',
    hint: '说话中扣末 2 token · 块尾静音 ≥160ms 当块提交且不清窗',
  }),
]);
const ASR_PRESETS = new Set(ASR_PRESET_OPTIONS.map(({ id }) => id));
const AUDIO_PROCESSING_KEYS = [
  'noiseSuppression',
  'echoCancellation',
  'autoGainControl',
];
const videoDefaults = { facingMode: 'user', frameRate: { ideal: 24, max: 30 } };
let siteDefaults = BUILTIN;
let prefs = { ...BUILTIN };
// Share manual microphone choices between preview and calls on this page only.
let microphone = 'default';

// Only portable settings may cross the gateway boundary.
function settings(data) {
  const result = {};
  for (const [key, fallback] of Object.entries(BUILTIN)) {
    const value = data?.[key];
    if (typeof value !== typeof fallback) continue;
    if (key === 'speakerMode' && !SPEAKER_MODES.has(value)) continue;
    if (key === 'asrPreset' && !ASR_PRESETS.has(value)) continue;
    if (key === 'seed' && !validSeed(value)) continue;
    if (key === 'volume' && !(value >= 0 && value <= 1)) continue;
    if (key === 'gateDb' && !(value >= -80 && value <= 0)) continue;
    result[key] = value;
  }
  return result;
}

async function fetchDefaults() {
  try {
    const res = await fetch(gatewayUrl('audio-defaults'), {
      cache: 'no-store',
      signal: AbortSignal.timeout(6000),
    });
    if (res.ok) return { ...BUILTIN, ...settings(await res.json()) };
  } catch {
    // Offline or older gateways still support local preferences.
  }
  return BUILTIN;
}

export async function initDevices() {
  siteDefaults = await fetchDefaults();
  prefs = { ...siteDefaults };
  try {
    const stored = JSON.parse(localStorage.getItem('duo.devices'));
    if (!stored || typeof stored !== 'object' || Array.isArray(stored)) return;
    if (typeof stored.video === 'string') prefs.video = stored.video;
    if (typeof stored.gateEnabled !== 'boolean') {
      if (stored.gateDb === '') {
        stored.gateEnabled = false;
        stored.gateDb = BUILTIN.gateDb;
      } else if (Number.isFinite(stored.gateDb)) {
        stored.gateEnabled = true;
        stored.gateDb = Math.max(-80, Math.min(0, stored.gateDb));
      }
    }
    const personal = settings(stored);
    if (Object.keys(personal).length) {
      Object.assign(prefs, personal);
      persist();
    }
  } catch {
    // Ignore malformed or inaccessible storage.
  }
}

function persist() {
  try {
    localStorage.setItem('duo.devices', JSON.stringify(prefs));
  } catch {
    // Keep the setting for this page.
  }
}

export async function saveDefaults() {
  const data = settings(prefs);
  const res = await fetch(gatewayUrl('audio-defaults'), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
    signal: AbortSignal.timeout(6000),
  });
  if (res.status === 404) throw Error('当前服务暂不支持保存全局默认');
  if (!res.ok) throw Error('保存默认设置失败，请稍后重试');
  siteDefaults = data;
  persist();
}

export function getSpeakerMode() {
  return prefs.speakerMode;
}

export function setSpeakerMode(next) {
  if (SPEAKER_MODES.has(next)) remember('speakerMode', next);
  return prefs.speakerMode;
}

export function getAsrPreset() {
  return prefs.asrPreset;
}

export function setAsrPreset(next) {
  if (ASR_PRESETS.has(next)) remember('asrPreset', next);
  return prefs.asrPreset;
}

function validSeed(value) {
  return Number.isInteger(value) && value >= 0 && value <= 4294967295;
}

export function callSeed(value) {
  return validSeed(value) ? value : BUILTIN.seed;
}

export function getSeed() {
  return prefs.seed;
}

export function setSeed(next) {
  if (validSeed(next)) remember('seed', next);
  return prefs.seed;
}

function remember(key, value) {
  prefs[key] = value;
  persist();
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

function constraints(kind, exact, options = prefs) {
  const base =
    kind === 'audio'
      ? {
          channelCount: 1,
          echoCancellation: options.echoCancellation,
          noiseSuppression: options.noiseSuppression,
          autoGainControl: options.autoGainControl,
        }
      : videoDefaults;
  if (!exact && !prefs[kind]) return base;
  const { facingMode, ...constraintsForId } = base;
  return { ...constraintsForId, deviceId: exact ? { exact } : { ideal: prefs[kind] } };
}

async function openAudioTrack(id, options) {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: constraints('audio', id, options),
    });
    return stream.getTracks()[0];
  } catch (err) {
    if (
      !id ||
      err.name !== 'OverconstrainedError' ||
      (err.constraint && err.constraint !== 'deviceId')
    )
      throw err;
    return openAudioTrack(id === 'default' ? null : 'default', options);
  }
}

async function openStream(id = microphone) {
  try {
    return await navigator.mediaDevices.getUserMedia({
      audio: constraints('audio', id),
      video: constraints('video'),
    });
  } catch (err) {
    if (
      !id ||
      err.name !== 'OverconstrainedError' ||
      (err.constraint && err.constraint !== 'deviceId')
    ) throw err;
    // A missing mic falls back to 'default', then to browser choice without that alias.
    return openStream(id === 'default' ? null : 'default');
  }
}

export class CallMedia {
  video = document.createElement('video');
  tracks = {};

  constructor(onDisconnect) {
    this.onDisconnect = onDisconnect;
    this.video.muted = this.video.autoplay = this.video.playsInline = true;
    this.video.classList.toggle('mirror', this.mirror);
  }

  async open(state) {
    if (!isSecureContext || !navigator.mediaDevices?.getUserMedia)
      throw Error('请使用 HTTPS 入口，并允许使用摄像头和麦克风');
    const ctx = (this.ctx = new AudioContext());
    // A local preview needs only one context. Keep live capture off the playback clock.
    this.inputCtx = state ? new AudioContext() : ctx;
    await Promise.all(state ? [ctx.resume(), this.inputCtx.resume()] : [ctx.resume()]);
    if (this.closed) return;
    this.input = this.inputCtx.createAnalyser();
    this.output = ctx.createAnalyser();
    this.input.fftSize = this.output.fftSize = 512;
    this.speaker = ctx.createGain();
    this.speaker.gain.value = this.volume;
    this.speaker.connect(this.output).connect(ctx.destination);
    const stream = await openStream();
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
      const source = this.inputCtx.createMediaStreamSource(stream);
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
    if (kind === 'audio') microphone = id;
    else remember(kind, id);
  }

  get mirror() {
    return prefs.mirror;
  }

  get volume() {
    return prefs.volume;
  }

  get gateEnabled() {
    return prefs.gateEnabled;
  }

  setGateEnabled(enabled) {
    this.updatePreferences({ gateEnabled: enabled });
  }

  get gateDb() {
    return prefs.gateDb;
  }

  setGateDb(db) {
    this.updatePreferences({ gateDb: db });
  }

  get noiseSuppression() {
    return prefs.noiseSuppression;
  }

  get echoCancellation() {
    return prefs.echoCancellation;
  }

  get autoGainControl() {
    return prefs.autoGainControl;
  }

  async applySettings(changes) {
    const next = { ...prefs, ...changes };
    const reopen = AUDIO_PROCESSING_KEYS.some((key) => next[key] !== prefs[key]);
    if (reopen && this.tracks?.audio && !this.closed) {
      const id = this.tracks.audio.getSettings?.().deviceId || microphone;
      const track = await openAudioTrack(id, next);
      if (this.closed) return track.stop();
      this.attach(track);
    }
    this.updatePreferences(changes);
  }

  updatePreferences(changes) {
    Object.assign(prefs, changes);
    if ('volume' in changes)
      this.speaker?.gain.setTargetAtTime(this.volume, this.ctx.currentTime, 0.015);
    if ('mirror' in changes) this.video.classList.toggle('mirror', this.mirror);
    if ('gateEnabled' in changes || 'gateDb' in changes) this.micTail = false;
    persist();
  }

  async restoreDefaults() {
    siteDefaults = await fetchDefaults();
    await this.applySettings(siteDefaults);
  }

  async setAudioProcessing(key, value) {
    if (!AUDIO_PROCESSING_KEYS.includes(key))
      throw new RangeError(`Unknown audio processing option: ${key}`);
    await this.applySettings({ [key]: Boolean(value) });
  }

  setNoiseSuppression(value) {
    return this.setAudioProcessing('noiseSuppression', value);
  }

  setEchoCancellation(value) {
    return this.setAudioProcessing('echoCancellation', value);
  }

  setAutoGainControl(value) {
    return this.setAudioProcessing('autoGainControl', value);
  }

  detectSpeech(pcm) {
    return !this.gateEnabled || window.micActivity(pcm, this.gateDb, this);
  }

  setMirror(value) {
    this.updatePreferences({ mirror: value });
  }

  setVolume(value) {
    this.updatePreferences({ volume: value });
  }

  // Sample both meters at the same cadence, including buffered output at playback.
  meters(update) {
    const data = new Float32Array(512);
    const level = (analyser) => {
      analyser.getFloatTimeDomainData(data);
      let sum = 0;
      for (const x of data) sum += x * x;
      const rms = Math.sqrt(sum / data.length);
      if (analyser === this.input) this.inputDb = 20 * Math.log10(rms);
      return Math.min(1, rms * 8);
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
    if (this.inputCtx && this.inputCtx !== this.ctx)
      this.inputCtx.close().catch(() => {});
    this.ctx?.close().catch(() => {});
  }
}

// Inspect existing tracks or saved choices without requesting device access.
export async function deviceSnapshot(media) {
  const tracks = media?.tracks ?? {};
  const audio = tracks.audio?.getSettings?.();
  const values = settings(prefs);
  for (const key of AUDIO_PROCESSING_KEYS) {
    if (typeof audio?.[key] === 'boolean') values[key] = audio[key];
  }
  let devices = [];
  try {
    devices = await navigator.mediaDevices.enumerateDevices();
  } catch {
    // Device names may be unavailable before permission has been granted.
  }
  function name(kind, id) {
    if (tracks[kind]?.label) return tracks[kind].label;
    if (!id || id === 'default') return '系统默认';
    return devices.find((d) => d.kind === kind + 'input' && d.deviceId === id)?.label || '已选择（名称不可用）';
  }
  return {
    ...values,
    overrides: Object.keys(values).filter((key) => values[key] !== siteDefaults[key]),
    camera: name('video', prefs.video),
    microphone: name('audio', microphone),
  };
}
