// Pre-render the focus-view ambient backdrop on a small offscreen canvas so the
// page displays a single opaque texture with zero live CSS blur filters.

const MAX_BUFFER_SIDE = 256;
const MIN_BUFFER_SIDE = 48;
const MAX_CACHE = 12;
const CROSSFADE_MS = 360;
const RESIZE_DEBOUNCE_MS = 150;
const FALLBACK_FILL = '#181512';

// Matches the original linear-gradient(#151311a0, #171511ba) scrim.
const TOP_R = 21;
const TOP_G = 19;
const TOP_B = 17;
const TOP_A = 0xa0 / 255;
const BOT_R = 23;
const BOT_G = 21;
const BOT_B = 17;
const BOT_A = 0xba / 255;

// 4x4 Bayer matrix normalized to [-0.5, 0.5) to prevent dark-tone banding.
const BAYER_4X4 = new Float32Array([
  0, 8, 2, 10,
  12, 4, 14, 6,
  3, 11, 1, 9,
  15, 7, 13, 5,
].map((v) => v / 16 - 0.5));

export function backdropSize(viewWidth, viewHeight, maxSide = MAX_BUFFER_SIDE) {
  const vw = Math.max(1, Number(viewWidth) || 1280);
  const vh = Math.max(1, Number(viewHeight) || 720);
  const scale = maxSide / Math.max(vw, vh);
  return {
    width: Math.max(MIN_BUFFER_SIDE, Math.round(vw * scale)),
    height: Math.max(MIN_BUFFER_SIDE, Math.round(vh * scale)),
  };
}

// Centered object-fit: cover source crop matching CSS background-size: cover.
export function coverRect(srcWidth, srcHeight, dstWidth, dstHeight) {
  const sw = Math.max(1, srcWidth);
  const sh = Math.max(1, srcHeight);
  const srcRatio = sw / sh;
  const dstRatio = Math.max(1, dstWidth) / Math.max(1, dstHeight);
  if (srcRatio > dstRatio) {
    const cropW = sh * dstRatio;
    return { sx: (sw - cropW) / 2, sy: 0, sw: cropW, sh };
  }
  const cropH = sw / dstRatio;
  return { sx: 0, sy: (sh - cropH) / 2, sw, sh: cropH };
}

function boxBlurHorizontal(src, dst, width, height, radius) {
  const inv = 1 / (2 * radius + 1);
  const lastX = width - 1;
  for (let y = 0; y < height; y++) {
    const row = y * width;
    const first = row * 4;
    let r = src[first] * (radius + 1);
    let g = src[first + 1] * (radius + 1);
    let b = src[first + 2] * (radius + 1);
    for (let i = 1; i <= radius; i++) {
      const idx = (row + (i < lastX ? i : lastX)) * 4;
      r += src[idx];
      g += src[idx + 1];
      b += src[idx + 2];
    }
    for (let x = 0; x < width; x++) {
      const out = (row + x) * 4;
      dst[out] = r * inv;
      dst[out + 1] = g * inv;
      dst[out + 2] = b * inv;
      const addX = x + radius + 1;
      const subX = x - radius;
      const addIdx = (row + (addX < lastX ? addX : lastX)) * 4;
      const subIdx = (row + (subX > 0 ? subX : 0)) * 4;
      r += src[addIdx] - src[subIdx];
      g += src[addIdx + 1] - src[subIdx + 1];
      b += src[addIdx + 2] - src[subIdx + 2];
    }
  }
}

function boxBlurVertical(src, dst, width, height, radius) {
  const inv = 1 / (2 * radius + 1);
  const lastY = height - 1;
  for (let x = 0; x < width; x++) {
    const first = x * 4;
    let r = src[first] * (radius + 1);
    let g = src[first + 1] * (radius + 1);
    let b = src[first + 2] * (radius + 1);
    for (let i = 1; i <= radius; i++) {
      const idx = ((i < lastY ? i : lastY) * width + x) * 4;
      r += src[idx];
      g += src[idx + 1];
      b += src[idx + 2];
    }
    for (let y = 0; y < height; y++) {
      const out = (y * width + x) * 4;
      dst[out] = r * inv;
      dst[out + 1] = g * inv;
      dst[out + 2] = b * inv;
      const addY = y + radius + 1;
      const subY = y - radius;
      const addIdx = ((addY < lastY ? addY : lastY) * width + x) * 4;
      const subIdx = ((subY > 0 ? subY : 0) * width + x) * 4;
      r += src[addIdx] - src[subIdx];
      g += src[addIdx + 1] - src[subIdx + 1];
      b += src[addIdx + 2] - src[subIdx + 2];
    }
  }
}

// 3-pass separable box blur (edge-clamped) + vertical dark scrim with ordered dither.
export function blurAndTint(pixels, width, height, radius) {
  const r = Math.max(1, Math.min(Math.floor(radius), Math.max(width, height) - 1));
  const len = width * height * 4;
  const bufA = new Float32Array(len);
  const bufB = new Float32Array(len);
  for (let i = 0; i < len; i += 4) {
    bufA[i] = pixels[i];
    bufA[i + 1] = pixels[i + 1];
    bufA[i + 2] = pixels[i + 2];
  }
  for (let pass = 0; pass < 3; pass++) {
    boxBlurHorizontal(bufA, bufB, width, height, r);
    boxBlurVertical(bufB, bufA, width, height, r);
  }
  const denom = Math.max(1, height - 1);
  for (let y = 0; y < height; y++) {
    const t = y / denom;
    const alpha = TOP_A + (BOT_A - TOP_A) * t;
    const invAlpha = 1 - alpha;
    const sr = (TOP_R + (BOT_R - TOP_R) * t) * alpha;
    const sg = (TOP_G + (BOT_G - TOP_G) * t) * alpha;
    const sb = (TOP_B + (BOT_B - TOP_B) * t) * alpha;
    const bayerRow = (y & 3) * 4;
    for (let x = 0; x < width; x++) {
      const idx = (y * width + x) * 4;
      const dither = BAYER_4X4[bayerRow + (x & 3)];
      pixels[idx] = Math.round(bufA[idx] * invAlpha + sr + dither);
      pixels[idx + 1] = Math.round(bufA[idx + 1] * invAlpha + sg + dither);
      pixels[idx + 2] = Math.round(bufA[idx + 2] * invAlpha + sb + dither);
      pixels[idx + 3] = 255;
    }
  }
  return pixels;
}

function loadImage(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = 'async';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Failed to load backdrop image'));
    img.src = url;
  });
}

function bake(image, width, height) {
  const offscreen = document.createElement('canvas');
  offscreen.width = width;
  offscreen.height = height;
  const ctx = offscreen.getContext('2d', {
    alpha: false,
    willReadFrequently: true,
  });
  ctx.fillStyle = FALLBACK_FILL;
  ctx.fillRect(0, 0, width, height);
  const srcW = image.naturalWidth || image.width;
  const srcH = image.naturalHeight || image.height;
  const { sx, sy, sw, sh } = coverRect(srcW, srcH, width, height);
  ctx.drawImage(image, sx, sy, sw, sh, 0, 0, width, height);
  const frame = ctx.getImageData(0, 0, width, height);
  const radius = Math.max(4, Math.round(Math.max(width, height) * 0.036));
  blurAndTint(frame.data, width, height, radius);
  ctx.putImageData(frame, 0, 0);
  return offscreen;
}

export function createBackdrop(container) {
  const canvas = document.createElement('canvas');
  container.replaceChildren(canvas);
  const ctx = canvas.getContext('2d', { alpha: false });
  const cache = new Map();

  let dims = backdropSize(
    container.clientWidth || window.innerWidth,
    container.clientHeight || window.innerHeight,
  );
  canvas.width = dims.width;
  canvas.height = dims.height;
  ctx.fillStyle = FALLBACK_FILL;
  ctx.fillRect(0, 0, dims.width, dims.height);

  let destroyed = false;
  let seq = 0;
  let raf = 0;
  let resizeTimer = 0;
  let painted = false;
  let currentKey = '';
  let currentSpec = null;
  let currentBaked = null;

  function stopFade() {
    if (!raf) return;
    cancelAnimationFrame(raf);
    raf = 0;
  }

  function remember(key, value) {
    if (cache.has(key)) cache.delete(key);
    cache.set(key, value);
    if (cache.size > MAX_CACHE) cache.delete(cache.keys().next().value);
  }

  function drawImmediate(baked) {
    stopFade();
    if (canvas.width !== dims.width || canvas.height !== dims.height) {
      canvas.width = dims.width;
      canvas.height = dims.height;
    }
    ctx.globalAlpha = 1;
    ctx.drawImage(baked, 0, 0, canvas.width, canvas.height);
    currentBaked = baked;
    painted = true;
  }

  function present(baked, animate) {
    const reduced =
      typeof matchMedia === 'function' &&
      matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (!animate || !painted || reduced) {
      drawImmediate(baked);
      return;
    }
    stopFade();
    const from = document.createElement('canvas');
    from.width = canvas.width;
    from.height = canvas.height;
    from.getContext('2d', { alpha: false }).drawImage(canvas, 0, 0);
    if (canvas.width !== dims.width || canvas.height !== dims.height) {
      canvas.width = dims.width;
      canvas.height = dims.height;
    }
    const start = performance.now();
    const step = (now) => {
      if (destroyed) return;
      const t = Math.max(0, Math.min(1, (now - start) / CROSSFADE_MS));
      const eased = 1 - (1 - t) ** 3;
      ctx.globalAlpha = 1;
      ctx.drawImage(from, 0, 0, canvas.width, canvas.height);
      ctx.globalAlpha = eased;
      ctx.drawImage(baked, 0, 0, canvas.width, canvas.height);
      if (t < 1) {
        raf = requestAnimationFrame(step);
      } else {
        ctx.globalAlpha = 1;
        raf = 0;
        currentBaked = baked;
        painted = true;
      }
    };
    raf = requestAnimationFrame(step);
  }

  async function resolveImage({ primary, fallback, readyImage }) {
    if (readyImage?.complete && readyImage.naturalWidth > 0) return readyImage;
    try {
      return await loadImage(primary);
    } catch (err) {
      if (fallback && fallback !== primary) return loadImage(fallback);
      throw err;
    }
  }

  async function setImage(spec, animate = true) {
    if (destroyed || !spec?.primary) return;
    const cacheKey = `${spec.primary}|${dims.width}x${dims.height}`;
    currentSpec = { primary: spec.primary, fallback: spec.fallback };
    if (cacheKey === currentKey && currentBaked) return;
    const token = ++seq;
    const cached = cache.get(cacheKey);
    if (cached) {
      remember(cacheKey, cached);
      currentKey = cacheKey;
      present(cached, animate);
      return;
    }
    try {
      const image = await resolveImage(spec);
      if (destroyed || token !== seq) return;
      const baked = bake(image, dims.width, dims.height);
      remember(cacheKey, baked);
      currentKey = cacheKey;
      present(baked, animate);
    } catch {
      // Keep the current dark backdrop if the portrait fails to load.
    }
  }

  let observer = null;
  if (typeof ResizeObserver === 'function') {
    observer = new ResizeObserver(() => {
      if (destroyed) return;
      const next = backdropSize(
        container.clientWidth || window.innerWidth,
        container.clientHeight || window.innerHeight,
      );
      if (
        Math.abs(next.width - dims.width) <= 2 &&
        Math.abs(next.height - dims.height) <= 2
      )
        return;
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => {
        if (destroyed) return;
        dims = next;
        cache.clear();
        currentKey = '';
        if (currentSpec) setImage(currentSpec, false);
      }, RESIZE_DEBOUNCE_MS);
    });
    observer.observe(container);
  }

  return {
    setImage,
    destroy() {
      destroyed = true;
      seq++;
      stopFade();
      clearTimeout(resizeTimer);
      observer?.disconnect();
      cache.clear();
      currentBaked = null;
      currentSpec = null;
    },
  };
}
