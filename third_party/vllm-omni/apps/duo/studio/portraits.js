// Keep the small, immutable previews for this page. Full-size images are
// shared only while loading, then left to the browser's image cache.
function load(url, priority) {
  return new Promise((resolve) => {
    const image = new Image();
    image.fetchPriority = priority;
    image.onload = () => resolve(image);
    image.onerror = () => resolve(null);
    image.src = url;
  });
}

// The gateway crops the center square. In a tall card, cover crops that
// square a second time. Start at the same crop and ease out to the full frame.
function reveal(img, original) {
  if (!img.naturalWidth || matchMedia('(prefers-reduced-motion: reduce)').matches)
    return;
  const scale = Math.min(
    original.naturalHeight / original.naturalWidth,
    img.clientHeight / img.clientWidth,
  );
  if (scale > 1) {
    img.animate([{ transform: `scale(${scale})` }, { transform: 'scale(1)' }], {
      duration: 180,
      easing: 'ease-out',
    });
  }
}

export function createPortraitLoader() {
  const previews = new Map();
  const loaded = new Set();
  const pending = new Set();
  const active = new Map();
  let destroyed = false;

  function thumbnail(url, priority) {
    if (!previews.has(url)) previews.set(url, load(url, priority));
    return previews.get(url);
  }

  function current(img, url) {
    return !destroyed && img.isConnected && img.dataset.portrait === url;
  }

  // Also used while the carousel is moving, before requesting originals.
  function preview(img) {
    const { thumbnail: src, portrait: url } = img.dataset;
    if (destroyed || !url) return;
    if (!img.hasAttribute('data-small') && loaded.has(url)) {
      img.src = url;
      delete img.dataset.portrait;
      delete img.dataset.thumbnail;
      return;
    }
    if (!src) return;
    delete img.dataset.thumbnail;
    thumbnail(src, 'auto').then((image) => {
      if (!current(img, url)) return;
      if (image) img.src = src;
      if (img.hasAttribute('data-small')) {
        if (image) delete img.dataset.portrait;
        else {
          delete img.dataset.small;
          show(img);
        }
      }
    });
  }

  async function upgrade(url, targets) {
    try {
      const image = await load(url, 'auto');
      if (!image) return;
      try {
        await image.decode();
        if (!destroyed) loaded.add(url);
      } catch {
        // Still let the target try the original, but don't skip future previews.
      }
      for (const img of targets) {
        if (!current(img, url)) continue;
        reveal(img, image);
        img.src = url;
        delete img.dataset.portrait;
      }
    } finally {
      active.delete(url);
      drain();
    }
  }

  function drain() {
    if (destroyed || active.size >= 3 || !pending.size) return;
    const visible = [];
    const nearby = [];
    for (const img of pending) {
      if (!img.isConnected || !img.dataset.portrait) {
        pending.delete(img);
        continue;
      }
      const box = (img.closest('.tile, .portrait') || img).getBoundingClientRect();
      if (box.top < innerHeight && box.bottom > 0 && box.left < innerWidth && box.right > 0)
        visible.push(img);
      else nearby.push(img);
    }
    for (const img of visible.concat(nearby)) {
      const url = img.dataset.portrait;
      if (!active.has(url)) {
        if (active.size >= 3) continue;
        const targets = new Set();
        active.set(url, targets);
        upgrade(url, targets);
      }
      active.get(url).add(img);
      pending.delete(img);
    }
  }

  function show(...images) {
    for (const img of images) {
      preview(img);
      const url = img.dataset.portrait;
      if (!url || destroyed || img.hasAttribute('data-small')) continue;
      if (active.has(url)) active.get(url).add(img);
      else pending.add(img);
    }
    drain();
  }

  let remaining = [];
  let idle = false;
  let loading = 0;
  let paused = false;
  function schedule() {
    if (paused || destroyed || idle || loading >= 4 || !remaining.length) return;
    idle = true;
    const run = () => {
      idle = false;
      if (paused || destroyed) return;
      while (loading < 4 && remaining.length) {
        const url = remaining.pop();
        if (previews.has(url)) continue;
        loading++;
        thumbnail(url, 'low').finally(() => {
          loading--;
          schedule();
        });
      }
    };
    if (window.requestIdleCallback) window.requestIdleCallback(run);
    else setTimeout(run, 100);
  }

  return {
    show,
    preview,
    forget(img) {
      pending.delete(img);
      active.get(img.dataset.portrait)?.delete(img);
    },
    preload(people) {
      remaining = people.map((p) => p.thumbnail).filter(Boolean).reverse();
      schedule();
    },
    pause(value) {
      paused = value;
      if (!paused) schedule();
    },
    destroy() {
      destroyed = true;
      pending.clear();
      previews.clear();
      loaded.clear();
    },
  };
}

export const portraits = createPortraitLoader();
