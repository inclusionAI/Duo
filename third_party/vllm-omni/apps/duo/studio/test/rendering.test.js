import assert from 'node:assert/strict';
import test from 'node:test';
import {
  backdropSize,
  blurAndTint,
  coverRect,
  createBackdrop,
} from '../backdrop.js';
import { LiveCall } from '../live.js';

test('backdropSize preserves aspect ratio within buffer bounds', () => {
  assert.deepEqual(backdropSize(1920, 1080), { width: 256, height: 144 });
  assert.deepEqual(backdropSize(390, 844), { width: 118, height: 256 });
  assert.deepEqual(backdropSize(4000, 100), { width: 256, height: 48 });
});

test('coverRect crops centered portrait or landscape cleanly', () => {
  assert.deepEqual(coverRect(600, 800, 256, 144), {
    sx: 0,
    sy: 231.25,
    sw: 600,
    sh: 337.5,
  });
  assert.deepEqual(coverRect(1600, 900, 100, 200), {
    sx: 575,
    sy: 0,
    sw: 450,
    sh: 900,
  });
});

test('blurAndTint clamps edges without dark border bleed and applies scrim', () => {
  const w = 32;
  const h = 32;
  const uniform = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < uniform.length; i += 4) {
    uniform[i] = 200;
    uniform[i + 1] = 160;
    uniform[i + 2] = 120;
    uniform[i + 3] = 255;
  }
  blurAndTint(uniform, w, h, 4);

  // Corner and center on the same top row must match (no dark edge bleed).
  const topLeftR = uniform[0];
  const topMidR = uniform[(w >> 1) * 4];
  assert.ok(Math.abs(topLeftR - topMidR) <= 2);

  // Bottom scrim is darker than top scrim, and output is fully opaque.
  const bottomMidR = uniform[((h - 1) * w + (w >> 1)) * 4];
  assert.ok(bottomMidR < topMidR);
  assert.equal(uniform[3], 255);
  assert.equal(uniform[uniform.length - 1], 255);

  // High-frequency impulse is spread smoothly across neighbors.
  const impulse = new Uint8ClampedArray(w * h * 4);
  const center = ((h >> 1) * w + (w >> 1)) * 4;
  impulse[center] = 255;
  impulse[center + 1] = 255;
  impulse[center + 2] = 255;
  impulse[center + 3] = 255;
  blurAndTint(impulse, w, h, 3);
  assert.ok(impulse[center] < 120);
});

test('createBackdrop uses opaque canvas, guards fast-switch races, and falls back', async (t) => {
  const prevDoc = globalThis.document;
  const prevWin = globalThis.window;
  const prevImage = globalThis.Image;
  const prevRaf = globalThis.requestAnimationFrame;
  const prevCancel = globalThis.cancelAnimationFrame;
  const prevMatch = globalThis.matchMedia;
  const prevRO = globalThis.ResizeObserver;
  t.after(() => {
    globalThis.document = prevDoc;
    globalThis.window = prevWin;
    globalThis.Image = prevImage;
    globalThis.requestAnimationFrame = prevRaf;
    globalThis.cancelAnimationFrame = prevCancel;
    globalThis.matchMedia = prevMatch;
    globalThis.ResizeObserver = prevRO;
  });

  const contextOptions = [];
  const draws = [];
  let rafCount = 0;

  function makeCanvas() {
    const self = {
      width: 0,
      height: 0,
      lastDraw: null,
      getContext(kind, opts) {
        assert.equal(kind, '2d');
        contextOptions.push(opts);
        return {
          globalAlpha: 1,
          fillStyle: '',
          fillRect() {},
          drawImage(src) {
            self.lastDraw = src;
            draws.push({ target: self, src });
          },
          getImageData: (_x, _y, w, h) => ({
            data: new Uint8ClampedArray(w * h * 4).fill(180),
          }),
          putImageData() {},
        };
      },
    };
    return self;
  }

  const pendingLoads = new Map();
  globalThis.Image = class MockImage {
    naturalWidth = 400;
    naturalHeight = 600;
    set src(url) {
      this._src = url;
      pendingLoads.set(url, this);
    }
    get src() {
      return this._src;
    }
  };
  globalThis.window = { innerWidth: 1280, innerHeight: 720 };
  globalThis.matchMedia = () => ({ matches: true });
  globalThis.ResizeObserver = undefined;
  globalThis.requestAnimationFrame = () => ++rafCount;
  globalThis.cancelAnimationFrame = () => {};
  globalThis.document = { createElement: () => makeCanvas() };

  const container = {
    clientWidth: 1280,
    clientHeight: 720,
    children: [],
    replaceChildren(...nodes) {
      this.children = nodes;
    },
  };

  const backdrop = createBackdrop(container);
  assert.equal(container.children.length, 1);
  assert.equal(contextOptions[0]?.alpha, false);

  // Start slow load A, then immediately switch to B (primary fails -> fallback succeeds).
  const loadA = backdrop.setImage({ primary: 'a.webp', fallback: 'a.jpg' });
  const loadB = backdrop.setImage({ primary: 'b.webp', fallback: 'b.jpg' });
  pendingLoads.get('b.webp').onerror();
  await Promise.resolve();
  pendingLoads.get('b.jpg').onload();
  await loadB;
  const afterB = container.children[0].lastDraw;
  assert.ok(afterB);

  // Stale load A completes later and must NOT overwrite B.
  pendingLoads.get('a.webp').onload();
  await loadA;
  assert.equal(container.children[0].lastDraw, afterB);
  assert.equal(rafCount, 0);

  backdrop.destroy();
});

test('showLevels updates only mounted meters and never touches document.body', async (t) => {
  const prevDoc = globalThis.document;
  t.after(() => {
    globalThis.document = prevDoc;
  });

  function makeMeter(inRole) {
    const writes = [];
    return {
      dataset: {},
      writes,
      closest: (sel) => (sel === '#role' && inRole ? {} : null),
      style: {
        setProperty(name, value) {
          writes.push([name, value]);
        },
      },
    };
  }

  const bodyWrites = [];
  let meters = [makeMeter(true), makeMeter(false)];
  globalThis.document = {
    body: {
      style: {
        setProperty(name, value) {
          bodyWrites.push([name, value]);
        },
      },
    },
    querySelector: () => null,
    querySelectorAll: (sel) => (sel === '.meter' ? meters : []),
  };

  const { showLevels } = await import('../ui.js?test=levels');
  showLevels(0.4, 0.75);
  assert.equal(bodyWrites.length, 0);
  assert.deepEqual(meters[0].writes, [['--level', '0.75']]);
  assert.deepEqual(meters[1].writes, [['--level', '0.4']]);

  // Identical quantized levels perform zero style writes.
  showLevels(0.401, 0.751);
  assert.equal(meters[0].writes.length, 1);
  assert.equal(meters[1].writes.length, 1);

  // Newly mounted modal meter picks up the current mic level automatically.
  const modalMeter = makeMeter(false);
  meters = [...meters, modalMeter];
  showLevels(0.4, 0.75);
  assert.deepEqual(modalMeter.writes, [['--level', '0.4']]);
});

test('LiveCall paint uses opaque 2D canvas context', (t) => {
  const prevRaf = globalThis.requestAnimationFrame;
  t.after(() => {
    globalThis.requestAnimationFrame = prevRaf;
  });
  globalThis.requestAnimationFrame = () => 1;

  const ctxCalls = [];
  const call = Object.assign(Object.create(LiveCall.prototype), {
    media: { ctx: { currentTime: 1 }, chime() {} },
    roleCanvas: {
      width: 0,
      height: 0,
      getContext(kind, opts) {
        ctxCalls.push([kind, opts]);
        return { drawImage() {} };
      },
    },
    frames: [
      {
        time: 0.5,
        img: { displayWidth: 320, displayHeight: 426, close() {} },
        cue: { text: '' },
        slice: null,
      },
    ],
    metrics: { draw() {} },
    onCaption() {},
    onConnected() {},
    label() {},
  });

  call.paint();
  assert.deepEqual(ctxCalls, [['2d', { alpha: false }]]);
});

test('devicesDialog renders 17 ASR presets, persists selection, and disables during an active call', async (t) => {
  const prevDoc = globalThis.document;
  const prevWin = globalThis.window;
  const prevStorage = globalThis.localStorage;
  const prevDevices = navigator.mediaDevices;
  t.after(() => {
    globalThis.document = prevDoc;
    globalThis.window = prevWin;
    globalThis.localStorage = prevStorage;
    navigator.mediaDevices = prevDevices;
  });

  const storage = new Map();
  globalThis.localStorage = {
    getItem: (k) => (storage.has(k) ? storage.get(k) : null),
    setItem: (k, v) => { storage.set(k, String(v)); },
  };
  globalThis.window = {
    addEventListener() {},
    removeEventListener() {},
  };
  navigator.mediaDevices = {
    enumerateDevices: async () => [],
    addEventListener() {},
    removeEventListener() {},
  };

  function makeElement(extra = {}) {
    return {
      isConnected: true,
      hidden: false,
      disabled: false,
      checked: false,
      value: '',
      textContent: '',
      classList: { toggle() {}, add() {}, remove() {} },
      querySelector: () => makeElement(),
      querySelectorAll: () => [],
      ...extra,
    };
  }

  let renderedHtml = '';
  let elements = {};
  const panel = {
    isConnected: true,
    inert: false,
    querySelector(sel) {
      if (sel === 'fieldset') return elements.controls;
      if (sel === '.processing') return elements.processing;
      return elements[sel] ?? makeElement();
    },
  };
  const modal = {
    open: false,
    showModal() { this.open = true; },
    close() { this.open = false; this._onClose?.(); },
    append() {},
    addEventListener(event, fn) { if (event === 'close') this._onClose = fn; },
    querySelector(sel) { return sel === '.devices' ? panel : null; },
    querySelectorAll: () => [],
    set innerHTML(html) { renderedHtml = html; },
    get innerHTML() { return renderedHtml; },
  };
  globalThis.document = {
    body: { append() {} },
    createElement: () => makeElement(),
    querySelector: (sel) => (sel === '#modal' ? modal : makeElement()),
    querySelectorAll: () => [],
  };

  const { ASR_PRESET_OPTIONS, getAsrPreset, setAsrPreset } = await import('../media.js');
  const { devicesDialog } = await import('../ui.js?test=ui-asr');

  function resetElements() {
    const slider = makeElement({ value: '100', valueAsNumber: 100 });
    const mirror = makeElement({ checked: true });
    const output = makeElement();
    const controls = makeElement({
      querySelector(sel) {
        if (sel === '[type=range]') return slider;
        if (sel === '[name=mirror]') return mirror;
        if (sel === 'output') return output;
        return makeElement();
      },
      querySelectorAll: () => [],
    });
    const gateOutput = makeElement();
    elements = {
      controls,
      processing: makeElement({ querySelectorAll: () => [] }),
      '#studioAsrPreset': makeElement({ value: 'default' }),
      '#studioAsrHint': makeElement(),
      '#studioSpeakerMode': null,
      '#studioSpeakerHint': null,
      '[name=gateEnabled]': makeElement(),
      '#gateControls': makeElement({ querySelector: () => gateOutput }),
      '#gateHint': makeElement(),
      '[name=gateDb]': makeElement({ valueAsNumber: -40 }),
      '#inputLevel': makeElement(),
      video: makeElement({ srcObject: null }),
      p: makeElement(),
      '[name=saveDefaults]': makeElement(),
      '[name=restoreDefaults]': makeElement(),
    };
  }

  // Idle (no active call): select defaults to rb1_w10_tail64, is enabled, and changing it updates state & hint.
  assert.equal(getAsrPreset(), 'rb1_w10_tail64');
  resetElements();
  await devicesDialog(null, false);
  const optionMatches = [...renderedHtml.matchAll(/<option value="([^"]+)">([^<]+)<\/option>/g)];
  assert.equal(ASR_PRESET_OPTIONS.length, 17);
  assert.equal(optionMatches.length, 17);
  assert.deepEqual(
    optionMatches.map((m) => [m[1], m[2]]),
    ASR_PRESET_OPTIONS.map((o) => [o.id, o.label]),
  );
  assert.match(renderedHtml, /<select id="studioAsrPreset" >/);
  assert.equal(elements['#studioAsrPreset'].value, 'rb1_w10_tail64');
  assert.equal(
    elements['#studioAsrHint'].textContent,
    ASR_PRESET_OPTIONS.find((o) => o.id === 'rb1_w10_tail64').hint,
  );

  for (const id of ['rb1_w10_tail160', 'rb1_w10_tail64', 'rb1_w10_tail32']) {
    elements['#studioAsrPreset'].value = id;
    elements['#studioAsrPreset'].onchange();
    assert.equal(getAsrPreset(), id);
    assert.equal(JSON.parse(storage.get('duo.devices')).asrPreset, id);
    assert.equal(
      elements['#studioAsrHint'].textContent,
      ASR_PRESET_OPTIONS.find((o) => o.id === id).hint,
    );
  }

  elements['#studioAsrPreset'].value = 'default';
  elements['#studioAsrPreset'].onchange();
  assert.equal(getAsrPreset(), 'default');
  assert.equal(elements['#studioAsrHint'].textContent, ASR_PRESET_OPTIONS[0].hint);
  modal.close();

  // Active call: select is disabled and hint notes next-call effect.
  resetElements();
  const fakeCall = {
    state: { mic: true },
    media: {
      video: { srcObject: {} },
      tracks: {},
      mirror: true,
      volume: 1,
      gateEnabled: false,
      gateDb: -40,
      inputDb: -50,
    },
  };
  await devicesDialog(fakeCall, true);
  assert.match(renderedHtml, /<select id="studioAsrPreset" disabled>/);
  assert.equal(elements['#studioAsrPreset'].value, 'default');
  assert.equal(
    elements['#studioAsrHint'].textContent,
    ASR_PRESET_OPTIONS[0].hint + '（配置更改将在下次通话生效）',
  );
  modal.close();
  setAsrPreset('rb1_w10');
});
