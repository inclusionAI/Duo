import { zipSync } from 'fflate';

export const gatewayUrl = (path) => new URL(path, document.baseURI).href;

async function request(path, options) {
  const res = await fetch(gatewayUrl(path), { cache: 'no-store', ...options });
  if (res.status === 404 && path.startsWith('recordings/'))
    throw Error('找不到录像，请检查服务端是否仍保留该文件');
  if (!res.ok) throw Error('Duo 网关暂不可用，请稍后重试');
  return res;
}

async function getJSON(path) {
  const res = await request(path, { signal: AbortSignal.timeout(6000) });
  return res.json();
}

export const status = () => getJSON('status');

export async function syncPresets() {
  const res = await fetch(gatewayUrl('sync-personas'), {
    method: 'POST',
    cache: 'no-store',
    signal: AbortSignal.timeout(120000),
  }).catch(() => {
    throw Error('无法连接角色库，请稍后重试');
  });
  const result = await res.json().catch(() => null);
  if (res.status === 409 || result?.status === 'busy')
    throw Error('正在同步中，请稍后再试');
  if (res.status === 404) throw Error('当前网关不支持同步角色库，请升级网关');
  if (!res.ok || result?.status !== 'ok' || !result.summary)
    throw Error(result?.message || '角色库同步失败，请稍后重试');

  const presets = await loadPresets().catch(() => {
    throw Error('同步已完成，角色列表刷新失败，请重试');
  });
  const { added, updated, removed, total_tracked } = result.summary;
  const message = added || updated || removed
    ? `同步完成：新增 ${added}，更新 ${updated}，删除 ${removed}`
    : `已是最新（共 ${total_tracked} 个角色）`;
  return { presets, message };
}

let defaultPreset;
export async function loadPresets() {
  const [presets, thumbnails] = await Promise.all([
    getJSON('presets'),
    getJSON('portrait-thumbs/index.json').catch(() => ({})),
  ]);
  const entries = Object.entries(presets);
  if (!entries.length) throw Error('Duo 网关没有可用的角色预设');
  defaultPreset = entries[0][0];
  return entries.map(([key, fields]) => {
    const {
      label,
      orientation,
      appearance,
      environment,
      voice,
      initial_pose,
      system_prompt,
      prompt_input = system_prompt,
    } = fields;
    const filename = thumbnails?.[key];
    const version = /^v1-[0-9a-f]{64}\.webp$/.test(filename) ? filename : null;
    return {
      id: 'preset:' + key,
      thumbnail: version ? './portrait-thumbs/' + version : null,
      name: label || key,
      intro: environment || '',
      prompt:
        [appearance, environment, voice, initial_pose].filter(Boolean).join('\n') ||
        system_prompt ||
        '',
      image: `./portraits/${encodeURIComponent(key)}.jpg${version ? '?v=' + version : ''}`,
      setup: {
        preset: key,
        orientation: orientation === 'landscape' ? 'landscape' : 'portrait',
        image: '',
        ...(prompt_input
          ? { prompt_mode: 'system', system_prompt: prompt_input }
          : {
              prompt_mode: 'fields',
              appearance,
              environment,
              voice,
              initial_pose,
            }),
      },
    };
  });
}

let db;
function openDatabase() {
  return (db ??= new Promise((resolve, reject) => {
    const req = indexedDB.open('duo-studio', 1);
    req.onupgradeneeded = () =>
      ['personas', 'calls'].forEach((k) =>
        req.result.createObjectStore(k, { keyPath: 'id' }),
      );
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  }));
}
async function query(store, operation, write = false) {
  const tx = (await openDatabase()).transaction(
    store,
    write ? 'readwrite' : 'readonly',
  );
  const req = operation(tx.objectStore(store));
  return new Promise((resolve, reject) => {
    tx.oncomplete = () => resolve(req.result);
    tx.onabort = tx.onerror = () => reject(tx.error || req.error);
  });
}
export const library = {
  personas: () => query('personas', (s) => s.getAll()),
  calls: () =>
    query('calls', (s) => s.getAll()).then((rows) =>
      rows.sort((a, b) => b.date - a.date),
    ),
  deletePersona: (id) => query('personas', (s) => s.delete(id), true),
  defaultId(id) {
    const key = 'duo.studio.default';
    try {
      if (id === null) localStorage.removeItem(key);
      else if (id) localStorage.setItem(key, id);
      return localStorage.getItem(key);
    } catch {
      if (id !== undefined) throw Error('浏览器不允许保存偏好');
    }
  },
  savePersona: (p) => query('personas', (s) => s.put(p), true),
  saveCall: (c) => query('calls', (s) => s.put(c), true),
  deleteCall: (id) => query('calls', (s) => s.delete(id), true),
};
export async function listCalls(people) {
  const [rows, local] = await Promise.all([
    getJSON('recordings'),
    library.calls().catch(() => []),
  ]);
  const cached = new Map(local.map((c) => [c.id, c]));
  return rows.map((row) => {
    const prev = cached.get(row.id);
    const personaId = row.persona_id || prev?.personaId;
    const p = people.find((item) => item.id === personaId);
    return {
      id: row.id,
      personaId,
      date: row.created_at * 1000,
      name:
        row.name ||
        prev?.name ||
        new Date(row.created_at * 1000).toLocaleString('zh-CN'),
      image: p?.image || prev?.image || '',
      thumbnail: p?.thumbnail || null,
      intro: p?.intro || prev?.intro || '',
      duration: (row.output_frames || row.input_frames || 0) / 24,
      pending: !['done', 'failed'].includes(row.status),
      failed: row.status === 'failed',
    };
  });
}

export async function removeCall(id) {
  await request(recordingPath(id), { method: 'DELETE' });
  await library.deleteCall(id).catch(() => {});
}

export async function decideCall(id, control, decision) {
  const res = await request(recordingPath(id) + '/decision', {
    method: 'PUT',
    keepalive: true,
    signal: AbortSignal.timeout(2500),
    headers: {
      'Content-Type': 'application/json',
      'X-Recording-Control': control,
    },
    body: JSON.stringify({ decision }),
  });
  const confirmation = await res.json();
  if (confirmation.id !== id || confirmation.decision !== decision)
    throw Error('未收到挂断确认');
}

export const trackNames = ['双人同框合拍', '角色纯净原画', '我的输入原片', '输出小窗'];
const filenames = ['comparison', 'output', 'input', 'pip'];

export function portraitData(img, format) {
  const photo = document.createElement('canvas');
  const scale = Math.min(1, 1536 / Math.max(img.width, img.height));
  photo.width = Math.max(1, Math.round(img.width * scale));
  photo.height = Math.max(1, Math.round(img.height * scale));
  photo.getContext('2d').drawImage(img, 0, 0, photo.width, photo.height);
  return photo.toDataURL(format, 0.9);
}

export async function setup(person) {
  // Let the gateway reuse its prepared reference for a built-in portrait.
  if (person.setup) return person.setup;

  const img = new Image();
  img.src = person.image;
  await img.decode();
  const image = portraitData(img, 'image/jpeg').split(',')[1];
  if (image.length > 4 * 1024 * 1024)
    throw Error('参考图过大，请换一张较小的照片');
  const width = img.naturalWidth || img.width;
  const height = img.naturalHeight || img.height;
  return {
    // A valid preset key is required even when the image and fields override it.
    preset: defaultPreset,
    orientation: width > height ? 'landscape' : 'portrait',
    prompt_mode: 'fields',
    image,
    appearance: `你叫${person.name}，外貌和服装与参考图一致。${person.intro}`,
    voice: person.vibe?.trim() || undefined,
    environment: '保留参考图中的场景、光线与构图，背景稳定。',
    initial_pose: '从参考图中的姿势开始，面向镜头，自然地倾听和回应。',
  };
}

const recordingPath = (id) => 'recordings/' + encodeURIComponent(id);
const clipPath = (id, i) => recordingPath(id) + '/' + filenames[i] + '.mp4';
export const clipUrl = (id, i) => gatewayUrl(clipPath(id, i));

export async function waitForRecording(id, signal) {
  for (let poll = 0; poll < 180; poll++) {
    const info = await (await request(recordingPath(id), { signal })).json();
    if (info.error || info.status === 'failed' || info.status === 'done')
      return info;
    await new Promise((resolve) => setTimeout(resolve, 1500));
  }
  throw Error('录像仍在处理，请稍后重新打开回放');
}

export async function prepareReplay(id, signal) {
  const info = await waitForRecording(id, signal);
  if (info.status === 'failed' || info.error) throw Error('录像保存失败');
  const sizes = await Promise.all(
    filenames.map(async (_, i) => {
      // The Studio proxy returns Content-Length: 0 for HEAD, even for valid MP4s.
      const res = await fetch(gatewayUrl(clipPath(id, i)), {
        headers: { Range: 'bytes=0-0' },
        signal,
        cache: 'no-store',
      });
      res.body?.cancel().catch(() => {});
      if (res.status === 404 || res.status === 416) return 0;
      if (!res.ok) throw Error('无法读取录像');
      const bytes =
        res.status === 206
          ? res.headers.get('content-range')?.split('/')[1]
          : res.headers.get('content-length');
      if (!Number(bytes)) throw Error('无法确认录像大小，请重新加载');
      return Number(bytes);
    }),
  );
  return {
    sizes,
    duration: (info.output_frames || info.input_frames || 0) / 24,
    partial: info.partial,
  };
}

export async function getClip(id, i) {
  const res = await request(clipPath(id, i));
  return res.blob();
}

export async function downloadPackage(call) {
  const entries = await Promise.all(
    trackNames.map(async (name, i) => {
      if (!call.sizes[i]) return null;
      const blob = await getClip(call.id, i);
      return [name + '.mp4', new Uint8Array(await blob.arrayBuffer())];
    }),
  );
  const zip = new Blob(
    [zipSync(Object.fromEntries(entries.filter(Boolean)), { level: 0 })],
    {
      type: 'application/zip',
    },
  );
  const url = URL.createObjectURL(zip);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'Duo-' + call.name + '-' + call.id.slice(0, 8) + '.zip';
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}
