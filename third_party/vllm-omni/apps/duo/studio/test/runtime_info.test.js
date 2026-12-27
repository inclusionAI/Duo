import assert from 'node:assert/strict';
import test from 'node:test';
import { getSeed, setSeed } from '../media.js';
import { frontendSnapshot, loadRuntime, rows, shortPath } from '../runtime_info.js';

const backend = {
  service: { commit: '123456789', dirty_tracked: false, speaker_gate: true },
  intent: { temperature: 0, extra: { intent_min_speak_tokens: 3, blind: false } },
  realization: { adapter_modules: ['hidden'], adapter_module_count: 1, extra: { hidden: true } },
  codec: { width: 576, height: 768 },
  asr: { extra: { repetition_detection: { window: 5 } } },
  raw: { deploy: 'hidden' },
};

function gateway(t, fetch) {
  globalThis.document = { baseURI: 'https://example.test/prefix/' };
  t.after(() => delete globalThis.document);
  t.mock.method(globalThis, 'fetch', fetch);
}

test('weight display keeps the experiment and checkpoint with the original title', () => {
  const path = '/a/qwenvl-1020/checkpoints/step_000800';
  assert.equal(shortPath(path), 'qwenvl-1020 / step_000800');
  assert.equal(shortPath('/a/@dmd/@checkpoints/@step-005000/adapter.safetensors'), 'dmd / step-005000');
  assert.equal(shortPath('/a/Models/Qwen3-ASR-1.7B'), 'Models / Qwen3-ASR-1.7B');
  assert.equal(rows('intent', { adapter_path: path })[0].title, path);
  const c2 = '/experiments/c2/adapters-384.pt';
  const intent = rows('intent', { c2_adapter_path: c2, c2_clock_off: true, max_pixels: 262144 });
  assert.ok(intent.some((r) => r.title === c2 && r.value === 'c2 / adapters-384.pt'));
  assert.ok(intent.some((r) => r.label === 'C2 关闭时间坐标' && r.value === '开'));
  assert.ok(intent.some((r) => r.label === '协议像素上限' && r.value === '262144'));
});

test('fresh merged JSON only contains public groups and renders extension values', async (t) => {
  const requests = [];
  gateway(t, async (url, options) => {
    requests.push([url, options.cache]);
    return Response.json(backend);
  });
  const { data, message } = await loadRuntime({ overrides: [], speakerGateAvailable: false });
  assert.equal(message, '');
  assert.deepEqual(requests, [['https://example.test/prefix/runtime-info', 'no-store']]);
  assert.equal(data.frontend.speakerGateAvailable, true);
  const json = JSON.stringify(data);
  assert.doesNotMatch(json, /adapter_module|deploy|hidden/);
  assert.deepEqual(JSON.parse(json), data);
  const service = rows('service', data.service);
  assert.equal(service[0].title, '123456789');
  assert.equal(service[0].value, '1234567');
  assert.ok(!service.some((r) => r.label === '工作树有改动'));
  const intent = rows('intent', data.intent);
  assert.ok(intent.some((r) => r.label === '采样温度' && r.value === '0'));
  assert.deepEqual(intent.slice(-2), [
    { label: 'intent_min_speak_tokens', value: '3' },
    { label: 'blind', value: '关' },
  ]);
  assert.equal(rows('asr', data.asr).at(-1).value, '{"window":5}');
  assert.ok(rows('codec', data.codec).some((r) => r.value === '576 × 768'));
});

test('404 and connection failures leave local data available', async (t) => {
  let count = 0;
  gateway(t, async () => {
    if (count++) throw Error('offline');
    return new Response(null, { status: 404 });
  });
  const frontend = await frontendSnapshot({ captionsEnabled: true });
  assert.equal(frontend.call, undefined);
  assert.equal(frontend.pcmRate, 16000);
  for (const expected of [/旧版网关/, /刷新重试/]) {
    const { message, data } = await loadRuntime(frontend);
    assert.match(message, expected);
    assert.deepEqual(data, { frontend });
  }
});

test('call snapshot uses actual tracks and received transport without control keys', async (t) => {
  const previous = getSeed();
  t.after(() => setSeed(previous));
  setSeed(123456);
  const session = {
    media: { tracks: { audio: { label: 'USB', getSettings: () => ({ echoCancellation: false }) } } },
    person: { name: '角色' }, seed: 777, activeSpeakerMode: 'raw', requestedSpeakerMode: 'enroll',
    activeAsrPreset: 'rb1_w15', requestedAsrPreset: 'rb2_w20',
    metrics: { rtt: 0 }, record: { id: 'abc' }, control: 'never-copy',
    transport: { binary: true, h264: false, latent: true },
  };
  const local = await frontendSnapshot({ session, layout: '双人分屏', captionsEnabled: true });
  assert.equal(local.microphone, 'USB');
  assert.deepEqual(local.overrides, ['echoCancellation', 'seed']);
  assert.equal(local.seed, 123456);
  assert.equal(local.call.seed, 777);
  const display = rows('frontend', local);
  assert.ok(display.some((r) => r.label === '生成种子（Seed）' && r.value === '123456' && r.override));
  assert.ok(display.some((r) => r.label === '本次通话种子' && r.value === '777'));
  assert.equal(local.call.activeSpeakerMode, 'raw');
  assert.equal(local.call.activeAsrPreset, 'rb1_w15');
  assert.equal(local.call.binary, true);
  assert.equal(local.call.rtt, 0);
  assert.equal(local.call.recordingId, 'abc');
  assert.doesNotMatch(JSON.stringify(local), /never-copy|enroll|rb2_w20/);
  assert.ok(display.some((r) => r.label === 'ASR 策略' && r.value === '动态回退 0~1 · 窗口 10（64ms 尾静音）'));
  assert.ok(display.some((r) => r.label === '实际 ASR 策略' && r.value === '固定回退 1 token · 窗口 15'));
  const tailDisplay = rows('frontend', {
    ...local,
    asrPreset: 'rb1_w10_tail64',
    call: { ...local.call, activeAsrPreset: 'rb1_w10_tail32' },
  });
  assert.ok(tailDisplay.some((r) => r.label === 'ASR 策略' && r.value === '动态回退 0~1 · 窗口 10（64ms 尾静音）'));
  assert.ok(tailDisplay.some((r) => r.label === '实际 ASR 策略' && r.value === '动态回退 0~1 · 窗口 10（32ms 尾静音）'));
});

test('round trip time displays one decimal place without changing the snapshot', () => {
  const data = { overrides: [], call: { rtt: 2.5999984741210938 } };
  const latency = () => rows('frontend', data).find((row) => row.label === '往返延迟').value;
  assert.equal(latency(), '2.6 ms');
  assert.equal(data.call.rtt, 2.5999984741210938);
  data.call.rtt = Infinity;
  assert.equal(latency(), '—');
});
