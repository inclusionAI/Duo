import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';
import { LiveCall } from '../live.js';
import { CallMedia } from '../media.js';
import { CallMetrics } from '../metrics.js';

// Use the actual gateway scripts with a deterministic Web Audio clock.
const gateway = vm.createContext({});
for (const path of ['catchup.js', 'input_catchup.js']) {
  vm.runInContext(readFileSync(new URL('../../web/' + path, import.meta.url), 'utf8'), gateway);
}
globalThis.window = gateway;
function audioClock() {
  return {
    currentTime: 0,
    createBuffer(channels, length, sampleRate) {
      const data = Array.from({ length: channels }, () => new Float32Array(length));
      return {
        length, sampleRate, numberOfChannels: channels,
        duration: length / sampleRate,
        getChannelData: (i) => data[i],
      };
    },
    createBufferSource() {
      return (this.last = { connect() {}, start() {} });
    },
  };
}
function block(index, uploaded = false) {
  return {
    samples: new Float32Array(11334).fill(0.01),
    frames: Array.from({ length: 17 }, (_, i) => 17 * index + i),
    capturedAt: (17000 * index) / 24, speech: true, uploaded,
  };
}

test('pre-uploaded frames are committed once and later inputs catch up', async () => {
  const packets = [];
  const call = Object.assign(Object.create(LiveCall.prototype), {
    media: { inputCtx: audioClock() }, metrics: new CallMetrics(),
    sent: 0, queue: [block(0, true), block(1), block(2)],
    canSend: () => true,
    send(packet) {
      packets.push(packet);
      if (packet.type === 'input_audio_buffer.commit' && this.sent === 2)
        this.closed = true;
    },
  });
  await call.submit();
  assert.equal(packets[1].type, 'input_audio_buffer.commit');
  assert.equal(call.metrics.inputCatchups, 1);
  assert.equal(call.metrics.pending.get(0).ready, 17000 / 24);
  // The second commit consumes 17 frames from batch 1 and two from batch 2.
  assert.equal(call.metrics.pending.get(1).ready, 36000 / 24);
  const frames = packets.flatMap((p) => Array.from(p.video_frames || []));
  assert.equal(frames.length, 17);
  assert.equal(frames[0], 17);
  assert.equal(frames.at(-1), 35);
  assert.equal(call.queue[0].frames[0], 36);
  assert.equal(call.queue[0].frames.length, 15);
  assert.ok(Math.abs(call.queue[0].capturedAt - 36000 / 24) < 0.001);
  assert.equal(gateway.nextInputBlock(call.queue, true, call.media.inputCtx), null);
});

test('playout shortens both tracks but acknowledges original media time', async () => {
  const ctx = audioClock();
  gateway.decodeVideoFrames = async () => Array(17).fill({});
  const ack = [];
  const call = Object.assign(Object.create(LiveCall.prototype), {
    media: { ctx }, frames: [], playEnd: 0, send: (p) => ack.push(p),
  });
  for (const [index, backlog, expected] of [[0, 0.1, 1], [1, 0.28, 1.05], [2, 1, 1.12]]) {
    call.playEnd = backlog;
    const cue = {};
    await call.play({
      pcm: new Int16Array(22667 * 2), video: { chunk_index: index },
    }, cue);
    assert.ok(Math.abs(cue.rate - expected) < 0.0001);
    assert.equal(call.frames.at(-1).time, backlog + 16 / (24 * cue.rate));
    assert.equal(call.playEnd, backlog + ctx.last.buffer.duration);
    ctx.last.onended();
    assert.equal(ack.at(-1).played_ms, Math.floor(((index + 1) * 17000) / 24));
  }
});

test('LiveCall defaults to raw speaker mode and gate enabled at -40 dBFS', () => {
  const prevDoc = globalThis.document;
  try {
    globalThis.document = { createElement: () => ({ classList: { toggle() {} } }) };
    const call = new LiveCall({}, () => {}, () => {});
    assert.equal(call.requestedSpeakerMode, 'raw');
    assert.equal(call.activeSpeakerMode, 'raw');
    assert.equal(call.requestedAsrPreset, 'default');
    assert.equal(call.activeAsrPreset, 'default');
    assert.equal(call.seed, 42);
    assert.equal(call.media.gateDb, -40);
    assert.equal(call.media.gateEnabled, true);
  } finally {
    globalThis.document = prevDoc;
  }
});

test('capture, backlog dropping and audio submission for raw and CAM++', async (t) => {
  const saved = globalThis.document;
  t.after(() => { globalThis.document = saved; });
  globalThis.document = {
    createElement: () => ({
      getContext: () => ({ drawImage() {} }),
      toDataURL: () => 'data:image/jpeg;base64,AA==',
    }),
  };
  t.mock.method(globalThis, 'setTimeout', (fn) => queueMicrotask(fn));
  const media = Object.create(CallMedia.prototype);
  media.setGateEnabled(false);
  media.video = { videoWidth: 320, videoHeight: 240, readyState: 4 };

  for (const mode of ['raw', 'auto', 'enroll']) {
    for (const [enabled, mic, amplitude, speech] of [
      [false, true, 0.00001, true], [false, false, 0.1, false],
      [true, true, 0.001, false], [true, true, 0.1, true],
    ]) {
      media.setGateEnabled(enabled);
      const packets = [];
      const call = Object.assign(Object.create(LiveCall.prototype), {
        activeSpeakerMode: mode, media, queue: [], metrics: new CallMetrics(), sent: 0,
        state: { camera: true, mic }, samples: Array(11334).fill(amplitude),
        label() { this.closed = true; },
        update() {}, canSend: () => true,
        send(packet) {
          if (packet.audio) packets.push(packet);
          if (packet.type === 'input_audio_buffer.commit') this.closed = true;
        },
      });
      await call.capture();
      const captured = call.queue[0];
      assert.equal(captured.speech, speech);
      assert.ok(captured.samples.every((v) => v === (speech ? Math.fround(amplitude) : 0)));
      call.closed = false;
      await call.submit();
      assert.equal(packets.length, 1);
      const append = speech || mode !== 'raw';
      assert.equal(packets[0].type, append ? 'input_audio_buffer.append' : 'demo.record_audio');
      if (append) assert.equal(packets[0].is_speech, true);
      assert.equal(Buffer.from(packets[0].audio, 'base64').every((x) => x === 0), !speech);

      // Capture another block with queued video. Only the oldest unsent silence can drop.
      const uploaded = { ...block(0, true), speech: false };
      const previous = { ...block(1), speech };
      call.queue = [uploaded, previous];
      call.closed = false;
      call.samples = Array(11334).fill(amplitude);
      await call.capture();
      assert.equal(call.metrics.dropped, speech ? 0 : 1);
      assert.equal(call.queue[0], uploaded);
      assert.equal(call.queue.includes(previous), speech);
      assert.equal(call.queue.at(-1).speech, speech);
    }
  }
  media.setGateEnabled(false);
});

test('each displayed block produces one timing report, including the first', () => {
  const metrics = new CallMetrics();
  const reports = [];
  const call = {
    queue: [], sent: 3, received: 1, playEnd: 0.75,
    media: { ctx: audioClock() }, send: (p) => reports.push(p),
  };
  metrics.commit(0, { capture: 1, ready: 2, commit: 4 });
  const sample = metrics.receive({ chunk_index: 0 }, 5);
  const cue = { sample, index: 0, rate: 1, wait: 0.045 };
  metrics.draw(cue, call);
  metrics.draw(cue, call);
  assert.equal(reports.length, 1);
  assert.equal(reports[0].type, 'demo.client_stats');
  assert.equal(reports[0].input_inflight_blocks, 2);
  assert.equal(reports[0].playback_buffer_ms, 750);
  assert.equal(reports[0].scheduled_play_wait_ms, 45);
  assert.equal(metrics.history.length, 0);
});

test('latency starts at the logical end of the input and includes post-processing', (t) => {
  let now = 0;
  t.mock.method(performance, 'now', () => now);
  const metrics = new CallMetrics();
  const reports = [];
  const call = {
    queue: [], sent: 2, received: 2, playEnd: 0,
    media: { ctx: audioClock() }, send: (p) => reports.push(p),
  };
  function display(index, capture, ready, wait = 40) {
    metrics.commit(index, { capture, ready, commit: ready + wait + 4 });
    const sample = metrics.receive({ chunk_index: index }, ready + 820);
    sample.decoded = ready + 840;
    now = ready + 892;
    metrics.draw({ sample, index, rate: 1, wait: 0.052 }, call);
  }
  display(0, 1000, 1708);
  assert.equal(metrics.first, 2600);
  assert.equal(metrics.latest.latency, 892);
  assert.equal(reports[0].display_latency_ms, 892);
  assert.equal(reports[0].capture_duration_ms, 708);
  assert.equal(reports[0].ready_to_submit_ms, 44);
  assert.equal(reports[0].capture_to_submit_ms, 752);
  display(1, 2600, 3392);
  const stages = ({ latency, post, transport, decode, wait }) =>
    [latency, post, transport, decode, wait];
  assert.deepEqual(stages(metrics.history[0]), [892, 44, 776, 20, 52]);
  assert.equal(reports[1].display_latency_ms, 892);
  display(2, 4500, 5208, -20);
  assert.deepEqual(stages(metrics.latest), [892, 0, 820, 20, 52]);
});

test('split the full round trip only for matching, valid gateway timestamps', () => {
  const metrics = new CallMetrics();
  const timings = {
    gateway_commit_received_ns: 712300000000,
    gateway_send_ready_ns: 712880000000,
  };
  for (let i = 0; i < 5; i++) metrics.commit(i, { commit: 100 + i });
  const sample = metrics.receive({ chunk_index: 1, timings }, 951);
  assert.equal(sample.gatewayMs, 580);
  assert.equal(sample.networkMs, 270);
  for (const [chunk_index, data] of [
    [0, undefined],
    [2, { gateway_commit_received_ns: 123 }],
    [3, { ...timings, gateway_send_ready_ns: 0 }],
    [4, { ...timings, gateway_send_ready_ns: 713300000000 }],
  ]) {
    const fallback = metrics.receive({ chunk_index, timings: data }, 950);
    assert.equal(fallback.gatewayMs, undefined);
    assert.equal(fallback.networkMs, undefined);
  }
});

test('a single leftover frame is sent with its audio and early upload resumes', async (t) => {
  const saved = globalThis.document;
  t.after(() => { globalThis.document = saved; });
  let frame = 0;
  globalThis.document = {
    createElement: () => ({
      getContext: () => ({ drawImage() {} }),
      toDataURL: () => 'data:image/jpeg;base64,' + frame++,
    }),
  };
  t.mock.method(globalThis, 'setTimeout', (fn) => queueMicrotask(fn));
  const pairs = [];
  const call = Object.assign(Object.create(LiveCall.prototype), {
    media: {
      video: { videoWidth: 320, videoHeight: 240, readyState: 4 },
      detectSpeech: () => true,
    },
    queue: [{
      frames: ['tail'], samples: new Float32Array(667).fill(1), capturedAt: 12,
    }],
    state: { camera: true, mic: true },
    samples: Array(10667).fill(0),
    label() { this.closed = true; },
    update() {},
    canSend: () => true,
    sendFrames(pair) { pairs.push(pair); },
  });
  await call.capture();
  assert.deepEqual(pairs.map((p) => p.length), [2, 2, 2, 2, 2, 2, 2, 2, 1]);
  assert.deepEqual(pairs.flat(), ['tail', ...Array.from({ length: 16 }, (_, i) => String(i + 1))]);
  assert.equal(call.queue.length, 1);
  const [pending] = call.queue;
  assert.equal(pending.capturedAt, 12);
  assert.equal(pending.uploaded, true);
  assert.equal(pending.samples.length, 11334);
  assert.equal(pending.samples[666], 1);
  assert.equal(pending.samples[667], 0);
});

function latentPacket(part) {
  const bounds = [0, 1, 5, 9, 13, 17];
  const start = bounds[part], stop = bounds[part + 1];
  const sample = (f) => Math.ceil(f * 32000 / 24);
  return {
    type: 'response.output_audio.delta',
    response_id: 'r',
    server_event_seq: part + 1,
    pcm: new Int16Array((sample(stop) - sample(start)) * 2),
    video: {
      chunk_index: 0, latent_index: part, latent_count: 5,
      chunk_complete: part === 4, frame_start: start, frame_stop: stop,
      frames: Array.from({ length: stop - start }, (_, i) => ({ pts: start + i })),
    },
  };
}

test('Studio schedules L0 before L1 and admits one new input per five slices', async () => {
  gateway.decodeVideoFrames = async (_, v) => v.frames;
  const ctx = audioClock(), sent = [];
  const call = Object.assign(Object.create(LiveCall.prototype), {
    metrics: new CallMetrics(), received: 0, sent: 2, credit: 0, nextLatent: 0,
    chain: Promise.resolve(), frames: [], media: { ctx }, inputItems: new Map(),
    ws: { bufferedAmount: 0 }, playEnd: 0, state: {}, send: p => sent.push(p),
    fail(err) { throw err; },
  });
  call.metrics.commit(0, {});
  let cue;
  for (let part = 0; part < 5; part++) {
    const p = latentPacket(part);
    call.receive(p, 10 + part);
    await call.chain;
    if (!part) {
      cue = call.lastCue;
      call.receive({ type: 'response.output_audio_transcript.delta', response_id: 'r', delta: '你好' });
    }
    assert.equal(call.frames.length, p.video.frame_stop);
    assert.equal(call.received, part === 4 ? 1 : 0);
    assert.equal(call.canSend(), part === 4);
    assert.equal(call.lastCue, cue);
    ctx.last.onended();
    assert.equal(sent.at(-1).played_ms, Math.floor(p.video.frame_stop * 1000 / 24));
  }
  assert.equal(sent.filter(p => p.type === 'session.event_ack').length, 5);
  assert.ok(call.frames.every(f => f.cue.text === '你好'));
  assert.equal(cue.sample.arrival, 10);
  assert.equal(call.frames[1].slice, call.frames[4].slice);
  assert.notEqual(call.frames[0].slice, call.frames[1].slice);
  assert.ok(Math.abs(call.playEnd - 0.045 - 22667 / 32000) < 1e-8);
});

test('closing drains all latent slices and legacy blocks still count once', () => {
  const call = Object.assign(Object.create(LiveCall.prototype), {
    closed: true, received: 0, nextLatent: 0, send() {},
  });
  assert.throws(() => call.receive(latentPacket(1)), /分片不连续/);
  for (let part = 0; part < 5; part++) call.receive(latentPacket(part));
  assert.equal(call.received, 1);
  call.receive({ type: 'response.output_audio.delta', video: { chunk_index: 1 } });
  assert.equal(call.received, 2);
});

test('chunk latency follows first paint, codec and transcode follow each displayed slice', async (t) => {
  let clock = 0;
  t.mock.method(performance, 'now', () => clock);
  gateway.decodeVideoFrames = async (_, v) => v.frames;
  const ctx = audioClock(), sent = [];
  const metrics = new CallMetrics();
  const call = Object.assign(Object.create(LiveCall.prototype), {
    metrics, received: 0, sent: 2, credit: 0, nextLatent: 0, queue: [],
    chain: Promise.resolve(), frames: [], media: { ctx }, inputItems: new Map(),
    playEnd: 0, state: {}, send: p => sent.push(p),
    fail(err) { throw err; },
  });
  for (let index = 0; index < 2; index++) {
    const start = index * 1000;
    metrics.commit(index, { capture: start, ready: start + 500, commit: start + 510 });
    for (let i = 0; i < 5; i++) {
      const packet = latentPacket(i);
      packet.video.chunk_index = index;
      packet.video.timings = {
        gateway_commit_received_ns: 1e9,
        gateway_send_ready_ns: 1.25e9 + i * 40e6,
        gateway_encode_ms: 5 + i,
        codec: {
          codec_started_ns: 1e9,
          codec_slice_started_ns: 1e9 + i * 40e6,
          codec_finished_ns: 1e9 + i * 40e6 + 30e6,
          codec_encoded_finished_ns: 1e9 + i * 40e6 + (32 + i + index) * 1e6,
        },
      };
      clock = start + 820 + i * 45;
      call.receive(packet, clock - 10);
      await call.chain;
      if (i === 0) {
        clock += 45;
        const { cue, slice } = call.frames.shift();
        metrics.draw(cue, call, slice);
        const { post, network, server, decode, wait, latency } = metrics.latest;
        assert.deepEqual([post, network, server, decode, wait], [10, 50, 250, 10, 45]);
        assert.equal(latency, post + network + server + decode + wait);
        assert.equal(metrics.latest.codecFirst, 30);
        assert.equal(metrics.latest.codecWhole, undefined);
      }
    }
    assert.equal(metrics.latest.codecWhole, 196 + index);
    // Arrival of the remaining packets cannot move the current-frame reading.
    assert.equal(metrics.latestSlice.codecSlice, 32 + index);
    for (const { cue, slice } of call.frames.splice(0))
      metrics.draw(cue, call, slice);
    assert.equal(metrics.history.length, index);
    assert.equal(metrics.sliceHistory.length, index * 5);
  }
  assert.equal(metrics.history[0].codecWhole, 197);
  assert.deepEqual(metrics.sliceHistory.map(s => s.codecSlice), [33, 34, 35, 36, 37]);
  assert.deepEqual(metrics.sliceHistory.map(s => s.encode), [5, 6, 7, 8, 9]);
  assert.equal(sent.filter(p => p.type === 'demo.client_stats').length, 2);
});

test('a legacy packet exposes the total without inventing per-slice or network timings', () => {
  const metrics = new CallMetrics();
  const video = {
    chunk_index: 0,
    timings: { codec: { codec_started_ns: 1e9, codec_encoded_finished_ns: 1.25e9 } },
  };
  metrics.commit(0, { capture: 0, ready: 708, commit: 720 });
  const sample = metrics.receive(video, 1100);
  metrics.complete(sample, video);
  assert.equal(sample.row.codecWhole, 250);
  assert.equal(sample.row.codecFirst, undefined);
  assert.equal(sample.networkMs, undefined);
  assert.equal(sample.gatewayMs, undefined);
});

test('restoring CAM++ mode affects the next call and preserves the current call and mute state', async (t) => {
  const { getAsrPreset, getSpeakerMode, setAsrPreset, setSpeakerMode } = await import('../media.js');
  const globals = {
    document: { baseURI: 'https://example.org/', createElement: () => ({ classList: { toggle() {} } }) },
    MediaStream: class {},
    fetch: async () => Response.json({ speakerMode: 'enroll', asrPreset: 'rb2_w15', echoCancellation: false }),
  };
  for (const [key, value] of Object.entries(globals)) {
    const prev = globalThis[key];
    globalThis[key] = value;
    t.after(() => { globalThis[key] = prev; });
  }
  const oldDevices = navigator.mediaDevices;
  const track = { kind: 'audio', enabled: true };
  navigator.mediaDevices = { getUserMedia: async () => ({ getTracks: () => [track] }) };
  t.after(() => { navigator.mediaDevices = oldDevices; });
  const call = new LiveCall({}, () => {}, () => {}, setSpeakerMode('auto'), setAsrPreset('rb1_w10'));
  call.activeSpeakerMode = 'auto';
  call.activeAsrPreset = 'rb1_w10';
  call.state.mic = false;
  call.media.tracks.audio = { enabled: false, stop() {} };
  call.media.inputCtx = { createMediaStreamSource: () => ({ connect() {} }) };
  await call.media.restoreDefaults();
  assert.equal(call.activeSpeakerMode, 'auto');
  assert.equal(call.requestedSpeakerMode, 'auto');
  assert.equal(call.activeAsrPreset, 'rb1_w10');
  assert.equal(call.requestedAsrPreset, 'rb1_w10');
  assert.equal(call.media.tracks.audio, track);
  assert.equal(track.enabled, false);
  assert.equal(getSpeakerMode(), 'enroll');
  assert.equal(getAsrPreset(), 'rb2_w15');
});

test('LiveCall.connect passes asr_preset query param only for non-default supported presets', async (t) => {
  const urls = [];
  let healthResponse = {
    ready: true,
    busy: false,
    speaker_gate: false,
    asr_presets: ['default', 'rb1_w4', 'rb1_w10', 'rb2_w20', 'rb1_w10_tail160', 'rb1_w10_tail64', 'rb1_w10_tail32'],
  };
  const globals = {
    document: {
      baseURI: 'https://example.org/studio/',
      createElement: () => ({ classList: { toggle() {} } }),
    },
    window: {
      addEventListener() {},
      removeEventListener() {},
      decodeVideoFrames() {},
      catchupAudio() {},
      micActivity() {},
      h264Supported: async () => false,
    },
    fetch: async () => Response.json(healthResponse),
    AudioWorkletNode: class {
      port = {};
      connect(node) { return node; }
    },
    WebSocket: class {
      static OPEN = 1;
      constructor(url) {
        urls.push(url);
        this.url = url;
        this.readyState = 1;
      }
      close() {}
      send() {}
    },
  };
  for (const [key, value] of Object.entries(globals)) {
    const prev = globalThis[key];
    globalThis[key] = value;
    t.after(() => { globalThis[key] = prev; });
  }
  const prevOnLine = Object.getOwnPropertyDescriptor(navigator, 'onLine');
  Object.defineProperty(navigator, 'onLine', { value: true, configurable: true });
  t.after(() => {
    if (prevOnLine) Object.defineProperty(navigator, 'onLine', prevOnLine);
  });

  async function runCase(requestedAsrPreset, health) {
    healthResponse = health;
    const call = new LiveCall({ setup: { preset: 'p1' }, name: '角色', id: 'p1' }, () => {}, (msg) => {
      throw Error('unexpected failure: ' + msg);
    }, 'raw', requestedAsrPreset);
    call.media = {
      tracks: {},
      inputCtx: {
        audioWorklet: { addModule: async () => {} },
        createGain: () => ({ gain: {}, connect: (n) => n }),
        destination: {},
      },
      input: { connect: (n) => n },
      open: async () => {},
      meters() {},
      close() {},
    };
    await call.connect();
    clearInterval(call.watchdog);
    return call;
  }

  const c1 = await runCase('default', healthResponse);
  assert.equal(c1.activeAsrPreset, 'default');
  assert.equal(urls.at(-1), 'wss://example.org/studio/ws?setup=1&binary=1&credits=1&latent=1');

  const c2 = await runCase('rb1_w10', healthResponse);
  assert.equal(c2.activeAsrPreset, 'rb1_w10');
  assert.equal(urls.at(-1), 'wss://example.org/studio/ws?setup=1&binary=1&credits=1&latent=1&asr_preset=rb1_w10');

  const c2b = await runCase('rb1_w10_tail160', healthResponse);
  assert.equal(c2b.activeAsrPreset, 'rb1_w10_tail160');
  assert.equal(urls.at(-1), 'wss://example.org/studio/ws?setup=1&binary=1&credits=1&latent=1&asr_preset=rb1_w10_tail160');

  const c2c = await runCase('rb1_w10_tail64', healthResponse);
  assert.equal(c2c.activeAsrPreset, 'rb1_w10_tail64');
  assert.equal(urls.at(-1), 'wss://example.org/studio/ws?setup=1&binary=1&credits=1&latent=1&asr_preset=rb1_w10_tail64');

  const c2d = await runCase('rb1_w10_tail32', healthResponse);
  assert.equal(c2d.activeAsrPreset, 'rb1_w10_tail32');
  assert.equal(urls.at(-1), 'wss://example.org/studio/ws?setup=1&binary=1&credits=1&latent=1&asr_preset=rb1_w10_tail32');

  const c3 = await runCase('rb1_w15', healthResponse);
  assert.equal(c3.activeAsrPreset, 'default');
  assert.equal(urls.at(-1), 'wss://example.org/studio/ws?setup=1&binary=1&credits=1&latent=1');

  const c4 = await runCase('rb1_w10', { ready: true, busy: false, speaker_gate: false });
  assert.equal(c4.activeAsrPreset, 'default');
  assert.equal(urls.at(-1), 'wss://example.org/studio/ws?setup=1&binary=1&credits=1&latent=1');
});

test('setup sends the starting seed even after preference changes and restore', async (t) => {
  const { getSeed, setSeed } = await import('../media.js');
  const previous = getSeed();
  t.after(() => setSeed(previous));
  const packets = [];
  const urls = [];
  const globals = {
    document: { baseURI: 'https://example.org/', createElement: () => ({ classList: { toggle() {} } }) },
    window: {
      addEventListener() {}, decodeVideoFrames() {}, catchupAudio() {}, micActivity() {},
      h264Supported: async () => false,
    },
    fetch: async (url) => Response.json(
      url.endsWith('/status') ? { ready: true, asr_presets: ['default', 'rb1_w10'] } : { seed: 123456 },
    ),
    WebSocket: class {
      static OPEN = 1;
      readyState = 1;
      constructor(url) { urls.push(url); }
      send(data) { packets.push(JSON.parse(data)); }
    },
    AudioWorkletNode: class { port = {}; },
  };
  for (const [key, value] of Object.entries(globals)) {
    const prev = globalThis[key];
    globalThis[key] = value;
    t.after(() => { globalThis[key] = prev; });
  }
  Object.defineProperty(navigator, 'onLine', { value: true, configurable: true });
  t.after(() => delete navigator.onLine);
  const person = { setup: { preset: 'test', seed: 9 }, name: 'Test', id: 'id' };
  const create = (seed, asrPreset = 'default') => new LiveCall(person, () => {}, assert.fail, 'raw', asrPreset, seed);
  assert.equal(create().seed, 42);
  assert.equal(create(-1).seed, 42);
  assert.equal(create(0).seed, 0);
  const call = create(setSeed(777), 'rb1_w10');
  const node = { gain: {}, connect() { return this; } };
  call.applyDevices = () => {};
  Object.assign(call.media, {
    open() {}, meters() {}, input: node,
    inputCtx: { audioWorklet: { async addModule() {} }, createGain: () => node },
  });
  setSeed(0);
  await call.connect();
  t.after(() => clearInterval(call.watchdog));
  assert.equal(call.activeAsrPreset, 'rb1_w10');
  assert.equal(urls.at(-1), 'wss://example.org/ws?setup=1&binary=1&credits=1&latent=1&asr_preset=rb1_w10');
  call.ws.onopen();
  assert.deepEqual(packets, [{ preset: 'test', seed: 777, recording_name: 'Test', recording_persona: 'id' }]);
  await call.media.restoreDefaults();
  assert.equal(getSeed(), 123456);
  assert.equal(call.seed, 777);
});
