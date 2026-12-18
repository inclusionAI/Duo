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

let defaultPreset;
export async function loadPresets() {
  const entries = Object.entries(await getJSON('presets'));
  if (!entries.length) throw Error('Duo 网关没有可用的角色预设');
  defaultPreset = entries[0][0];
  return entries.map(([key, fields]) => {
    const { label, appearance, environment, initial_pose, system_prompt } =
      fields;
    return {
      id: 'preset:' + key,
      name: label || key,
      intro: environment || '',
      image: './portraits/' + encodeURIComponent(key) + '.jpg',
      setup: {
        preset: key,
        orientation: 'portrait',
        image: '',
        ...(system_prompt
          ? { prompt_mode: 'system', system_prompt }
          : { prompt_mode: 'fields', appearance, environment, initial_pose }),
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
export const trackNames = ['双人同框合拍', '角色纯净原画', '我的输入原片'];
const filenames = ['comparison', 'output', 'input'];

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
  return {
    // A valid preset key is required even when the image and fields override it.
    preset: defaultPreset,
    orientation: 'portrait',
    prompt_mode: 'fields',
    image,
    appearance: `你叫${person.name}，外貌和服装与参考图一致。与用户面对面交谈，风格为${person.vibe}。${person.intro}`,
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
  if (!info.output_blocks || !info.input_blocks)
    throw Error('通话太短，没有完整的回放');
  const sizes = await Promise.all(
    filenames.map(async (_, i) => {
      const res = await request(clipPath(id, i), {
        method: 'HEAD',
        signal,
      });
      return Number(res.headers.get('content-length'));
    }),
  );
  return {
    sizes,
    duration: info.output_frames / 24,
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
      const blob = await getClip(call.id, i);
      return [name + '.mp4', new Uint8Array(await blob.arrayBuffer())];
    }),
  );
  const zip = new Blob([zipSync(Object.fromEntries(entries), { level: 0 })], {
    type: 'application/zip',
  });
  const url = URL.createObjectURL(zip);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'Duo-' + call.name + '-' + call.id.slice(0, 8) + '.zip';
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}
