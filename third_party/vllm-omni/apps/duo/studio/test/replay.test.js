import assert from 'node:assert/strict';
import test from 'node:test';
import { unzipSync } from 'fflate';
import {
  clipUrl,
  downloadPackage,
  prepareReplay,
  trackNames,
} from '../service.js';

function withBrowserMocks(fetchImpl, fn) {
  const prevDocument = globalThis.document;
  const prevFetch = globalThis.fetch;
  const prevCreateObjectURL = URL.createObjectURL;
  const prevRevokeObjectURL = URL.revokeObjectURL;
  const prevSetTimeout = globalThis.setTimeout;

  const downloads = [];
  globalThis.setTimeout = (cb, ms, ...args) => {
    const timer = prevSetTimeout(cb, ms, ...args);
    timer.unref?.();
    return timer;
  };
  Object.defineProperty(globalThis, 'document', {
    value: {
      baseURI: 'https://studio.local/duo/',
      createElement(tag) {
        assert.equal(tag, 'a');
        const el = {
          href: '',
          download: '',
          click() {
            downloads.push({ href: el.href, download: el.download });
          },
        };
        return el;
      },
    },
    configurable: true,
  });
  Object.defineProperty(globalThis, 'fetch', {
    value: fetchImpl,
    configurable: true,
  });

  const blobs = new Map();
  let seq = 0;
  URL.createObjectURL = (blob) => {
    const id = 'blob:mock-' + ++seq;
    blobs.set(id, blob);
    return id;
  };
  URL.revokeObjectURL = () => {};

  return Promise.resolve()
    .then(() => fn({ downloads, blobs }))
    .finally(() => {
      Object.defineProperty(globalThis, 'document', {
        value: prevDocument,
        configurable: true,
      });
      Object.defineProperty(globalThis, 'fetch', {
        value: prevFetch,
        configurable: true,
      });
      URL.createObjectURL = prevCreateObjectURL;
      URL.revokeObjectURL = prevRevokeObjectURL;
      globalThis.setTimeout = prevSetTimeout;
    });
}

test('prepareReplay probes 4 tracks and handles pip.mp4 404 for legacy recordings', async () => {
  assert.deepEqual(trackNames, [
    '双人同框合拍',
    '角色纯净原画',
    '我的输入原片',
    '输出小窗',
  ]);

  const sizesByPath = {
    '/duo/recordings/new-rec/comparison.mp4': 1200000,
    '/duo/recordings/new-rec/output.mp4': 800000,
    '/duo/recordings/new-rec/input.mp4': 600000,
    '/duo/recordings/new-rec/pip.mp4': 950000,
    '/duo/recordings/old-rec/comparison.mp4': 1100000,
    '/duo/recordings/old-rec/output.mp4': 750000,
    '/duo/recordings/old-rec/input.mp4': 550000,
  };

  await withBrowserMocks(
    async (url) => {
      const { pathname } = new URL(url);
      if (pathname === '/duo/recordings/new-rec' || pathname === '/duo/recordings/old-rec') {
        return new Response(
          JSON.stringify({ status: 'done', output_frames: 240, partial: false }),
          { status: 200, headers: { 'Content-Type': 'application/json' } },
        );
      }
      const total = sizesByPath[pathname];
      if (!total) return new Response('Not found', { status: 404 });
      return new Response(new Uint8Array([0]), {
        status: 206,
        headers: { 'Content-Range': `bytes 0-0/${total}` },
      });
    },
    async () => {
      assert.equal(clipUrl('new-rec', 3), 'https://studio.local/duo/recordings/new-rec/pip.mp4');

      const fresh = await prepareReplay('new-rec');
      assert.deepEqual(fresh.sizes, [1200000, 800000, 600000, 950000]);
      assert.equal(fresh.duration, 10);

      const legacy = await prepareReplay('old-rec');
      assert.deepEqual(legacy.sizes, [1100000, 750000, 550000, 0]);
    },
  );
});

test('downloadPackage includes pip.mp4 when present and skips it for legacy recordings', async () => {
  await withBrowserMocks(
    async (url) => {
      const { pathname } = new URL(url);
      return new Response(new TextEncoder().encode('data:' + pathname), {
        status: 200,
      });
    },
    async ({ downloads, blobs }) => {
      await downloadPackage({
        id: 'new-rec-1234',
        name: '新录像',
        sizes: [100, 80, 60, 90],
      });
      await downloadPackage({
        id: 'old-rec-1234',
        name: '老录像',
        sizes: [100, 80, 60, 0],
      });

      assert.equal(downloads.length, 2);

      const newZip = unzipSync(
        new Uint8Array(await blobs.get(downloads[0].href).arrayBuffer()),
      );
      assert.deepEqual(Object.keys(newZip), [
        '双人同框合拍.mp4',
        '角色纯净原画.mp4',
        '我的输入原片.mp4',
        '输出小窗.mp4',
      ]);

      const oldZip = unzipSync(
        new Uint8Array(await blobs.get(downloads[1].href).arrayBuffer()),
      );
      assert.deepEqual(Object.keys(oldZip), [
        '双人同框合拍.mp4',
        '角色纯净原画.mp4',
        '我的输入原片.mp4',
      ]);
    },
  );
});
