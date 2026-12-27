import assert from 'node:assert/strict';
import test from 'node:test';

globalThis.document = {
  baseURI: 'https://studio.local/proxy/',
  querySelector: () => null,
};
const { syncGallery } = await import('../ui.js');
const button = () => ({ disabled: false, lastChild: { textContent: '同步' } });
const custom = { id: 'local' };
const people = [custom, { id: 'preset:B', setup: {} }];
const version = 'v1-' + 'a'.repeat(64) + '.webp';

function gateway(t, ...responses) {
  const requests = [];
  t.mock.method(globalThis, 'fetch', async (url, opts) => {
    assert.equal(opts.cache, 'no-store');
    assert.ok(url.startsWith(document.baseURI));
    requests.push([opts.method || 'GET', url.slice(document.baseURI.length)]);
    const response = responses.shift();
    if (response instanceof Error) throw response;
    return response instanceof Response ? response : Response.json(response);
  });
  return requests;
}

test('sync locks the button, reloads both indexes and keeps selection by id', async (t) => {
  const summary = { added: 2, updated: 1, removed: 1, total_tracked: 3 };
  const requests = gateway(
    t,
    { status: 'ok', summary },
    { A: { orientation: 'landscape' }, C: {}, B: { orientation: 'portrait' } },
    { B: version },
  );
  const btn = button();
  const pending = syncGallery(btn, people, 1);
  assert.equal(btn.disabled, true);
  assert.equal(btn.lastChild.textContent, '同步中');
  assert.equal(await syncGallery(btn, people, 1), undefined);
  const result = await pending;
  assert.deepEqual(requests, [
    ['POST', 'sync-personas'],
    ['GET', 'presets'],
    ['GET', 'portrait-thumbs/index.json'],
  ]);
  assert.deepEqual(btn, button());
  assert.equal(result.message, '同步完成：新增 2，更新 1，删除 1');
  assert.equal(result.selected, 2);
  assert.equal(result.people[0].setup.orientation, 'landscape');
  assert.equal(result.people[1].setup.orientation, 'portrait');
  assert.equal(result.people[2].setup.orientation, 'portrait');
  assert.equal(result.people[2].thumbnail, './portrait-thumbs/' + version);
  assert.ok(result.people[2].image.endsWith('?v=' + version));
  assert.equal(result.people[3], custom);
});

test('unchanged sync still refreshes and preserves a local selection', async (t) => {
  const summary = { added: 0, updated: 0, removed: 0, total_tracked: 1 };
  gateway(t, { status: 'ok', summary }, { B: {} }, {});
  const result = await syncGallery(button(), people, 0);
  assert.equal(result.people[result.selected], custom);
  assert.equal(result.message, '已是最新（共 1 个角色）');
});

test('deleted selection falls back to a valid index', async (t) => {
  gateway(t, { status: 'ok', summary: { added: 0, updated: 0, removed: 1 } }, { A: {} }, {});
  const result = await syncGallery(button(), [{ id: 'preset:A', setup: {} }, people[1]], 1);
  assert.equal(result.selected, 0);
});

for (const [name, response, message] of [
  ['lock', new Response('', { status: 409 }), '正在同步中，请稍后再试'],
  ['busy', { status: 'busy' }, '正在同步中，请稍后再试'],
  ['legacy', new Response('Not Found', { status: 404 }), '当前网关不支持同步角色库'],
  ['missing config', Response.json({ message: '未配置角色库目录' }, { status: 503 }), '未配置角色库目录'],
  ['failure', new Response('', { status: 500 }), '角色库同步失败'],
  ['offline', Error('offline'), '无法连接角色库'],
  ['refresh', { status: 'ok', summary: {} }, '角色列表刷新失败'],
]) {
  test('sync restores the button and leaves roles intact on ' + name, async (t) => {
    const requests = gateway(t, response, new Response('', { status: 500 }), {});
    const btn = button();
    const before = structuredClone(people);
    await assert.rejects(syncGallery(btn, people, 1), new RegExp(message));
    assert.deepEqual(people, before);
    assert.deepEqual(btn, button());
    assert.equal(requests.length, name === 'refresh' ? 3 : 1);
  });
}
