import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

test('preview and calls share a microphone only until reload', async () => {
  const requests = [];
  const missing = new Set();
  const storage = new Map([
    ['duo.devices', JSON.stringify({ audio: 'old', video: 'camera', volume: 0.7 })],
  ]);
  const globals = {
    localStorage: {
      getItem: (key) => (storage.has(key) ? storage.get(key) : null),
      setItem: (key, data) => { storage.set(key, String(data)); },
    },
    isSecureContext: true,
    AudioContext: class {
      resume() {}
      createAnalyser() { return { connect() {} }; }
      createGain() { return { gain: {}, connect: (node) => node }; }
    },
    navigator: {
      mediaDevices: {
        async getUserMedia({ audio, video }) {
          const id = audio.deviceId?.exact;
          requests.push(id);
          if (video) assert.deepEqual(video.deviceId, { ideal: 'camera' });
          if (missing.has(id))
            throw Object.assign(new Error(), { name: 'OverconstrainedError', constraint: 'deviceId' });
          return { getTracks: () => [{ kind: 'audio' }] };
        },
      },
    },
  };
  for (const [key, value] of Object.entries(globals))
    Object.defineProperty(globalThis, key, { value, configurable: true, writable: true });

  async function load(page) {
    const { CallMedia, initDevices } = await import('../media.js?page=' + page);
    await initDevices();
    return () => Object.assign(Object.create(CallMedia.prototype), {
      attach() {}, video: { play() {} },
    });
  }
  const create = await load(1);
  const preview = create();
  await preview.open();
  await preview.select('audio', 'usb');
  preview.setGateDb(-35);
  assert.deepEqual(JSON.parse(storage.get('duo.devices')), {
    video: 'camera',
    volume: 0.7,
    mirror: true,
    noiseSuppression: true,
    echoCancellation: true,
    autoGainControl: false,
    gateDb: -35,
    gateEnabled: true,
    speakerMode: 'raw',
    asrPreset: 'rb1_w10_tail64',
    seed: 42,
  });
  const call = { camera: true, mic: true };
  await create().open(call);
  assert.deepEqual(requests.splice(0), ['default', 'usb', 'usb']);

  missing.add('usb');
  await create().open(call);
  assert.deepEqual(requests.splice(0), ['usb', 'default']);

  const reload = await load(2);
  missing.add('default');
  await reload().open(call);
  assert.deepEqual(requests, ['default', undefined]);
});

test('audio processing options use expected defaults, persist, and reapply live', async () => {
  const audioConstraints = [];
  const missing = new Set();
  let failNext = false;
  const storage = new Map();
  const globals = {
    localStorage: {
      getItem: (key) => (storage.has(key) ? storage.get(key) : null),
      setItem: (key, data) => { storage.set(key, String(data)); },
    },
    isSecureContext: true,
    AudioContext: class {
      resume() {}
      createAnalyser() { return { connect() {} }; }
      createGain() { return { gain: {}, connect: (node) => node }; }
    },
    navigator: {
      mediaDevices: {
        async getUserMedia({ audio }) {
          audioConstraints.push(audio);
          if (failNext) {
            failNext = false;
            throw Object.assign(new Error('busy'), { name: 'NotReadableError' });
          }
          const id = audio.deviceId?.exact;
          if (missing.has(id))
            throw Object.assign(new Error(), { name: 'OverconstrainedError', constraint: 'deviceId' });
          return {
            getTracks: () => [{
              kind: 'audio',
              getSettings: () => ({ deviceId: id || 'fallback-mic' }),
              stop() {},
            }],
          };
        },
      },
    },
  };
  for (const [key, value] of Object.entries(globals))
    Object.defineProperty(globalThis, key, { value, configurable: true, writable: true });

  async function load(page) {
    const { CallMedia, initDevices } = await import('../media.js?page=' + page);
    await initDevices();
    return () => {
      const instance = Object.assign(Object.create(CallMedia.prototype), {
        tracks: {},
        video: { play() {} },
        attach(track) {
          this.tracks[track.kind] = track;
        },
      });
      return instance;
    };
  }

  const stored = () => JSON.parse(storage.get('duo.devices'));
  const create = await load('audio-1');
  const media = create();
  assert.equal(media.noiseSuppression, true);
  assert.equal(media.echoCancellation, true);
  assert.equal(media.autoGainControl, false);
  assert.equal(media.gateDb, -40);
  assert.equal(media.gateEnabled, true);

  await media.open();
  assert.equal(audioConstraints.length, 1);
  assert.equal(audioConstraints[0].noiseSuppression, true);
  assert.equal(audioConstraints[0].echoCancellation, true);
  assert.equal(audioConstraints[0].autoGainControl, false);
  assert.equal(audioConstraints[0].channelCount, 1);

  await media.setNoiseSuppression(false);
  assert.equal(media.noiseSuppression, false);
  assert.equal(stored().noiseSuppression, false);
  assert.equal(audioConstraints.length, 2);
  assert.equal(audioConstraints[1].noiseSuppression, false);
  assert.equal(audioConstraints[1].echoCancellation, true);
  assert.equal(audioConstraints[1].autoGainControl, false);

  await media.setEchoCancellation(false);
  assert.equal(media.echoCancellation, false);
  assert.equal(stored().echoCancellation, false);
  assert.equal(audioConstraints.length, 3);
  assert.equal(audioConstraints[2].noiseSuppression, false);
  assert.equal(audioConstraints[2].echoCancellation, false);
  assert.equal(audioConstraints[2].autoGainControl, false);

  await media.setAutoGainControl(true);
  assert.equal(media.autoGainControl, true);
  assert.equal(stored().autoGainControl, true);
  assert.equal(audioConstraints.length, 4);
  assert.equal(audioConstraints[3].noiseSuppression, false);
  assert.equal(audioConstraints[3].echoCancellation, false);
  assert.equal(audioConstraints[3].autoGainControl, true);

  // Failed reopen rolls back preference and rethrows.
  failNext = true;
  await assert.rejects(() => media.setNoiseSuppression(true), { name: 'NotReadableError' });
  assert.equal(media.noiseSuppression, false);
  assert.equal(stored().noiseSuppression, false);

  failNext = true;
  await assert.rejects(() => media.setAutoGainControl(false), { name: 'NotReadableError' });
  assert.equal(media.autoGainControl, true);
  assert.equal(stored().autoGainControl, true);

  // OverconstrainedError on active deviceId falls back to default, then browser choice.
  await media.select('audio', 'usb-mic');
  audioConstraints.length = 0;
  missing.add('usb-mic');
  missing.add('default');
  await media.setEchoCancellation(true);
  assert.deepEqual(
    audioConstraints.map((c) => c.deviceId?.exact),
    ['usb-mic', 'default', undefined],
  );
  assert.equal(audioConstraints.at(-1).echoCancellation, true);
  assert.equal(audioConstraints.at(-1).noiseSuppression, false);
  assert.equal(audioConstraints.at(-1).autoGainControl, true);

  // Reload preserves saved settings.
  const reload = await load('audio-2');
  const reopened = reload();
  assert.equal(reopened.noiseSuppression, false);
  assert.equal(reopened.echoCancellation, true);
  assert.equal(reopened.autoGainControl, true);
});

const builtin = {
  volume: 1, mirror: true, noiseSuppression: true, echoCancellation: true,
  autoGainControl: false, speakerMode: 'raw', asrPreset: 'rb1_w10_tail64', seed: 42, gateEnabled: true, gateDb: -40,
};

async function page(t, cache, site) {
  let value = cache;
  const requests = [];
  const server = { site };
  const globals = {
    document: {
      baseURI: 'https://example.org/proxy/duo/',
      createElement: () => ({ classList: { toggle() {} } }),
    },
    localStorage: {
      getItem(key) {
        assert.equal(key, 'duo.devices');
        return value;
      },
      setItem(key, data) {
        assert.equal(key, 'duo.devices');
        value = data;
      },
    },
    async fetch(url, options) {
      requests.push({ url, ...options });
      if (server.site instanceof Error) throw server.site;
      if (!server.site) return new Response(null, { status: 404 });
      if (options.method === 'POST') server.site = JSON.parse(options.body);
      return Response.json(server.site);
    },
  };
  for (const [key, next] of Object.entries(globals)) {
    const prev = globalThis[key];
    globalThis[key] = next;
    t.after(() => { globalThis[key] = prev; });
  }
  const api = await import('../media.js?page=' + encodeURIComponent(t.name));
  await api.initDevices();
  const media = new api.CallMedia();
  const current = () => ({
    ...Object.fromEntries(Object.keys(builtin).map((key) => [key, media[key]])),
    speakerMode: api.getSpeakerMode(),
    asrPreset: api.getAsrPreset(),
    seed: api.getSeed(),
  });
  return { api, media, current, requests, server, stored: () => JSON.parse(value) };
}

test('legacy cache inherits the site seed and invalid seeds never replace a valid choice', async (t) => {
  const { api, stored, server, media } = await page(t, '{"mirror":false}', { seed: 23 });
  assert.equal(api.getSeed(), 23);
  for (const seed of [-1, 4294967296, 1.5, true, null, '42', NaN, Infinity]) {
    assert.equal(api.setSeed(seed), 23);
    assert.equal(stored().seed, 23);
  }
  server.site = { seed: -1 };
  await media.restoreDefaults();
  assert.equal(api.getSeed(), 42);
  localStorage.setItem('duo.devices', '{"seed":"77"}');
  server.site = { seed: 0 };
  await api.initDevices();
  assert.equal(api.getSeed(), 0);
});

test('new visitors use global defaults until personal edits, reload prefers personal settings', async (t) => {
  const site = { ...builtin, volume: 0.6, speakerMode: 'auto', asrPreset: 'rb1_w4', seed: 123456, gateEnabled: true };
  const { api, media, current, stored, server, requests } = await page(t, null, site);
  assert.deepEqual(current(), site);
  assert.equal(stored(), null);
  assert.equal(requests[0].url, 'https://example.org/proxy/duo/audio-defaults');
  assert.equal(requests[0].cache, 'no-store');
  api.setSpeakerMode('enroll');
  api.setAsrPreset('rb2_w20');
  api.setSeed(777);
  media.setMirror(false);
  media.setVolume(0.7);
  media.setGateEnabled(false);
  media.setGateDb(-31);
  await media.setNoiseSuppression(false);
  await media.setEchoCancellation(false);
  await media.setAutoGainControl(false);
  const personal = {
    volume: 0.7, speakerMode: 'enroll', asrPreset: 'rb2_w20', seed: 777, mirror: false, gateEnabled: false, gateDb: -31,
    noiseSuppression: false, echoCancellation: false, autoGainControl: false,
  };
  assert.deepEqual(stored(), personal);
  server.site = builtin;
  await api.initDevices();
  const next = new api.CallMedia();
  assert.equal(next.volume, 0.7);
  assert.equal(next.mirror, false);
  assert.deepEqual(current(), personal);
  assert.equal(requests.length, 2);
});

test('publish excludes hardware and restore applies newest defaults to the active preview once', async (t) => {
  const cache = JSON.stringify({ ...builtin, audio: 'old', video: 'camera', deviceId: 'local' });
  const { api, media, current, stored, server, requests } = await page(t, cache, builtin);
  api.setSpeakerMode('auto');
  api.setAsrPreset('rb1_w15');
  api.setSeed(0);
  await api.saveDefaults();
  assert.equal(requests.at(-1).method, 'POST');
  assert.deepEqual(server.site, { ...builtin, speakerMode: 'auto', asrPreset: 'rb1_w15', seed: 0 });
  assert.deepEqual(stored(), { ...server.site, video: 'camera' });
  server.site = {
    volume: 0.2, mirror: false, gateEnabled: true, gateDb: -48, speakerMode: 'enroll', asrPreset: 'rb2_w4', seed: 4294967295,
    noiseSuppression: false, echoCancellation: false, autoGainControl: false,
  };
  let gain, mirror, attached;
  media.ctx = { currentTime: 1 };
  media.speaker = { gain: { setTargetAtTime(v) { gain = v; } } };
  media.video.classList.toggle = (_, v) => { mirror = v; };
  media.tracks.audio = { getSettings: () => ({ deviceId: 'usb' }) };
  const track = {};
  const constraints = [];
  const prev = navigator.mediaDevices;
  navigator.mediaDevices = {
    async getUserMedia({ audio }) {
      constraints.push(audio);
      return { getTracks: () => [track] };
    },
  };
  t.after(() => { navigator.mediaDevices = prev; });
  media.attach = (next) => { attached = next; };
  await media.restoreDefaults();
  assert.equal(requests.length, 3);
  assert.deepEqual(current(), server.site);
  assert.deepEqual(stored(), { ...server.site, video: 'camera' });
  assert.equal(gain, 0.2);
  assert.equal(mirror, false);
  assert.equal(attached, track);
  assert.deepEqual(constraints, [{
    deviceId: { exact: 'usb' }, channelCount: 1, noiseSuppression: false,
    echoCancellation: false, autoGainControl: false,
  }]);
});

for (const [old, gateEnabled, gateDb] of [['', false, -40], [-36, true, -36], [-90, true, -80], [4, true, 0]]) {
  test('legacy gate migrates and preserves personal preferences: ' + JSON.stringify(old), async (t) => {
    const legacy = { audioDefaultsVersion: 2, mirror: false, noiseSuppression: false, gateDb: old, video: 'cam' };
    const { stored } = await page(t, JSON.stringify(legacy), { ...builtin, gateEnabled: true, gateDb: -10 });
    assert.deepEqual(stored(), {
      ...builtin, mirror: false, noiseSuppression: false, gateEnabled, gateDb, video: 'cam',
    });
  });
}

test('invalid cache ignored, offline and missing routes use builtins, old gateway rejects save', async (t) => {
  const site = { ...builtin, volume: 0.25 };
  const { api, current, media, server, stored } = await page(t, '{"volume":true,"speakerMode":"x","asrPreset":"bad"}', site);
  assert.deepEqual(current(), site);
  assert.equal(api.setAsrPreset('not_a_preset'), 'rb1_w10_tail64');
  assert.equal(api.getAsrPreset(), 'rb1_w10_tail64');
  for (const option of api.ASR_PRESET_OPTIONS) {
    assert.equal(api.setAsrPreset(option.id), option.id);
    assert.equal(api.getAsrPreset(), option.id);
  }
  assert.equal(api.ASR_PRESET_OPTIONS.length, 17);
  assert.deepEqual(
    api.ASR_PRESET_OPTIONS.map((o) => o.id),
    [
      'default', 'rb1_w4', 'rb1_w10', 'rb1_w15', 'rb1_w20',
      'rb2_w4', 'rb2_w10', 'rb2_w15', 'rb2_w20',
      'w10_rb0', 'rb1_w10_tail160', 'rb1_w10_tail96',
      'rb1_w10_tail64', 'rb1_w10_tail32',
      'rb1_w10_tail160_fastopen', 'rb1_w10_tail_conf', 'rb2_w10_tail160',
    ],
  );
  assert.equal(api.setAsrPreset('rb1_w10_tail64'), 'rb1_w10_tail64');
  assert.equal(stored().asrPreset, 'rb1_w10_tail64');
  assert.equal(api.setAsrPreset('rb1_w10_tail32'), 'rb1_w10_tail32');
  assert.equal(stored().asrPreset, 'rb1_w10_tail32');
  await api.initDevices();
  assert.equal(api.getAsrPreset(), 'rb1_w10_tail32');
  assert.equal(api.setAsrPreset('default'), 'default');
  server.site = null;
  await assert.rejects(api.saveDefaults(), /当前服务暂不支持保存全局默认/);
  await media.restoreDefaults();
  assert.deepEqual(current(), builtin);
  media.setVolume(0.5);
  server.site = new Error('offline');
  await media.restoreDefaults();
  assert.deepEqual(stored(), builtin);
});

test('gate off bypasses detection, enabled gate requires two hits and protects tails', async () => {
  const { CallMedia } = await import('../media.js?page=detect-speech');
  const media = Object.create(CallMedia.prototype);
  const zero = new Float32Array(11333);
  globalThis.window = vm.createContext({});
  vm.runInContext(readFileSync(new URL('../../web/input_catchup.js', import.meta.url), 'utf8'), window);
  assert.equal(media.detectSpeech(zero), false);
  media.setGateEnabled(false);
  assert.equal(media.detectSpeech(zero), true);
  media.setGateEnabled(true);
  assert.equal(media.detectSpeech(zero), false);
  const short = new Float32Array(11334).fill(0.011, -320);
  assert.equal(media.detectSpeech(short), false);
  short.fill(0.011, -480);
  assert.equal(media.detectSpeech(short), true);
  const tail = new Float32Array(11333).fill(0.006, 0, 800);
  assert.equal(media.detectSpeech(tail), true);
  assert.equal(media.detectSpeech(tail), false);
  media.setGateEnabled(false);
  assert.equal(media.detectSpeech(zero), true);
});
