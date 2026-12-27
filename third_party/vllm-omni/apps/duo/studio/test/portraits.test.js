import assert from 'node:assert/strict';
import test from 'node:test';
import { setImmediate } from 'node:timers/promises';
import { createPortraitLoader } from '../portraits.js';

function setup(t) {
  const requests = [];
  const idle = [];
  globalThis.innerHeight = 800;
  globalThis.innerWidth = 1200;
  globalThis.window = { requestIdleCallback: (run) => idle.push(run) };
  globalThis.Image = class {
    set src(url) {
      this.url = url;
      requests.push(this);
    }
    decode() {
      return Promise.resolve();
    }
  };
  t.after(() => {
    delete globalThis.innerHeight;
    delete globalThis.innerWidth;
    delete globalThis.window;
    delete globalThis.Image;
  });
  return { loader: createPortraitLoader(), requests, idle };
}

function target(portrait, thumbnail, top = 0) {
  return {
    dataset: { portrait, thumbnail },
    isConnected: true,
    closest: () => null,
    hasAttribute(name) {
      return name === 'data-small' && 'small' in this.dataset;
    },
    getBoundingClientRect: () => ({ top, bottom: top + 200, left: 0, right: 100 }),
  };
}

test('preview stays visible until decode and a late preview cannot replace an original', async (t) => {
  const { loader, requests } = setup(t);
  const img = target('full', 'small');
  const other = target('full', 'late');
  loader.show(img, other);
  assert.deepEqual(requests.map((i) => i.url), ['small', 'late', 'full']);
  const decode = Promise.withResolvers();
  requests[2].decode = () => decode.promise;
  requests[0].onload();
  requests[2].onload();
  await setImmediate();
  assert.equal(img.src, 'small');
  decode.resolve();
  await setImmediate();
  requests[1].onload();
  await setImmediate();
  assert.equal(img.src, 'full');
  assert.equal(other.src, 'full');
});

test('only the first upgrade animates, rebuilt cards skip previews and the rail stays small', async (t) => {
  const { loader, requests } = setup(t);
  globalThis.matchMedia = () => ({ matches: false });
  t.after(() => delete globalThis.matchMedia);
  const card = () => ({
    ...target('full', 'small'),
    clientWidth: 300,
    clientHeight: 400,
    get naturalWidth() {
      return this.src ? 96 : 0;
    },
    animate: t.mock.fn(),
  });
  const first = card();
  loader.show(first);
  const [small, full] = requests;
  small.onload();
  await setImmediate();
  assert.equal(first.src, 'small');
  Object.assign(full, { naturalWidth: 576, naturalHeight: 768 });
  full.onload();
  await setImmediate();
  assert.equal(first.src, 'full');
  assert.equal(first.animate.mock.callCount(), 1);

  const rebuilt = card();
  const waiting = card();
  loader.preview(rebuilt);
  assert.equal(rebuilt.src, 'full');
  loader.show(rebuilt, waiting);
  assert.equal(waiting.src, 'full');
  const rail = card();
  rail.dataset.small = '';
  loader.show(rail);
  await setImmediate();
  for (const img of [rebuilt, waiting]) {
    assert.equal(img.src, 'full');
    assert.deepEqual(img.dataset, {});
    assert.equal(img.animate.mock.callCount(), 0);
  }
  assert.equal(rail.src, 'small');
  assert.equal(requests.length, 2);
});

test('visible originals take priority, release slots and ignore stale targets', async (t) => {
  const { loader, requests } = setup(t);
  const nearby = target('nearby', null, 900);
  const changed = target('old');
  const removed = target('removed');
  const last = target('last');
  loader.show(nearby, changed, removed, target('error'), last);
  assert.deepEqual(requests.map((i) => i.url), ['old', 'removed', 'error']);
  changed.dataset.portrait = 'new';
  removed.isConnected = false;
  requests[2].onerror();
  await setImmediate();
  assert.equal(requests[3].url, 'last');
  requests[0].onload();
  requests[1].onload();
  await setImmediate();
  assert.equal(changed.src, undefined);
  assert.equal(removed.src, undefined);
  requests[3].decode = () => Promise.reject(Error('decode failed'));
  requests[3].onload();
  await setImmediate();
  assert.equal(last.src, 'last');
  const retry = target('last', 'preview');
  loader.preview(retry);
  assert.equal(requests.at(-1).url, 'preview');
  assert.equal(retry.src, undefined);
  loader.destroy();
  requests[4].onload();
  await setImmediate();
  assert.equal(nearby.src, undefined);
});

test('rail only loads the original on missing or broken previews', async (t) => {
  const { loader, requests } = setup(t);
  const good = target('one', 'ok');
  const bad = target('two', 'bad');
  good.dataset.small = bad.dataset.small = '';
  loader.show(good, bad, target('custom'));
  requests[0].onload();
  requests[1].onerror();
  await setImmediate();
  assert.deepEqual(requests.map((i) => i.url), ['ok', 'bad', 'custom', 'two']);
  requests[3].onload();
  await setImmediate();
  assert.equal(good.src, 'ok');
  assert.equal(bad.src, 'two');
});

test('idle preload skips requested previews, limits concurrency and pauses during calls', async (t) => {
  const { loader, idle, requests } = setup(t);
  loader.preview(target('full', 'a'));
  loader.preload([null, ...'abcdefg'].map((thumbnail) => ({ thumbnail })));
  assert.equal(requests.length, 1);
  idle.shift()();
  assert.equal(requests.length, 5);
  assert.ok(requests.slice(1).every((i) => i.fetchPriority === 'low'));
  requests[1].onerror();
  await setImmediate();
  loader.pause(true);
  idle.shift()();
  for (const image of requests.slice(2)) image.onload();
  await setImmediate();
  assert.equal(requests.length, 5);
  assert.equal(idle.length, 0);
  loader.pause(false);
  idle.shift()();
  assert.deepEqual(requests.map((i) => i.url), [...'abcdefg']);
});
