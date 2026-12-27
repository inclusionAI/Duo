// Positions are in cards, not pixels. Only the renderer wraps indices, so a
// gesture can cross the first/last boundary without breaking its velocity.
export function bindCarousel(deck, initial, count, enabled, render) {
  const reduce = matchMedia('(prefers-reduced-motion: reduce)');
  let position = initial;
  let target = initial;
  let frame = 0;
  let lastTime = 0;
  let wheelTimer = 0;
  let drag = null;

  function schedule() {
    if (frame) return;
    lastTime = performance.now();
    frame = requestAnimationFrame(tick);
  }

  function tick(now) {
    const dt = Math.max(1, Math.min(50, now - lastTime));
    lastTime = now;
    const remaining = target - position;
    if (drag || reduce.matches || Math.abs(remaining) < 0.003) {
      position = target;
    } else {
      // Follow the trackpad closely, then ease into the nearest slot.
      const timeConstant = wheelTimer ? 32 : 58;
      const step = remaining * (1 - Math.exp(-dt / timeConstant));
      // Limit visual speed, never the distance accumulated by the gesture.
      const limit = dt * 0.045;
      position += Math.max(-limit, Math.min(limit, step));
    }
    // A slow frame shouldn't look like a pause while a long fling is pending.
    render(position, !wheelTimer && Math.abs(target - position) < 0.25);
    frame = position === target ? 0 : requestAnimationFrame(tick);
  }

  function stop() {
    cancelAnimationFrame(frame);
    clearTimeout(wheelTimer);
    frame = wheelTimer = 0;
    drag = null;
    deck.classList.remove('dragging');
    position = target = Math.round(position);
  }

  function moveTo(index) {
    stop();
    const delta = ((index - position) % count + count) % count;
    target += delta > count / 2 ? delta - count : delta;
    // A distant thumbnail is a direct selection, not a fling.
    if (Math.abs(target - position) > 2) {
      position = target;
      render(position);
      return;
    }
    schedule();
  }

  const spacing = () => parseFloat(getComputedStyle(deck).columnGap);

  function onWheel(event) {
    if (event.ctrlKey) return;
    const dx = event.deltaX || (event.shiftKey ? event.deltaY : 0);
    if (!dx || (!event.shiftKey && Math.abs(dx) <= Math.abs(event.deltaY)))
      return;
    if (event.cancelable) event.preventDefault();
    if (!enabled() || drag) return;
    const unit =
      event.deltaMode === 2 ? deck.clientWidth : event.deltaMode === 1 ? 16 : 1;
    // Trackpads send their own inertia. Accumulate every delta and round only
    // when events stop, never once per event or once per gesture.
    if (dx * (target - position) < 0) target = position;
    target += (dx * unit) / Math.min(180, spacing() * 0.7);
    clearTimeout(wheelTimer);
    wheelTimer = setTimeout(() => {
      wheelTimer = 0;
      target = Math.round(target);
      schedule();
    }, 100);
    schedule();
  }
  deck.addEventListener('wheel', onWheel, { passive: false });

  // Some browsers also handle horizontal touch movement as history navigation.
  deck.addEventListener(
    'touchmove',
    (event) => {
      if (drag?.moving && event.touches.length === 1 && event.cancelable)
        event.preventDefault();
    },
    { passive: false },
  );

  deck.onpointerdown = (event) => {
    if (
      !enabled() ||
      !event.isPrimary ||
      event.button !== 0 ||
      event.target.closest('.arrow, .manage')
    )
      return;
    cancelAnimationFrame(frame);
    clearTimeout(wheelTimer);
    frame = wheelTimer = 0;
    target = position;
    drag = {
      id: event.pointerId,
      x: event.clientX,
      y: event.clientY,
      origin: position,
      step: spacing(),
      time: event.timeStamp,
      velocity: 0,
    };
    event.target.setPointerCapture(event.pointerId);
  };
  deck.onpointermove = (event) => {
    if (event.pointerId !== drag?.id) return;
    const dx = drag.x - event.clientX;
    if (!drag.moving) {
      const dy = drag.y - event.clientY;
      if (Math.max(Math.abs(dx), Math.abs(dy)) < 7) return;
      deck.setPointerCapture(event.pointerId);
      if (Math.abs(dx) <= Math.abs(dy)) {
        finish(event);
        return;
      }
      drag.moving = true;
      deck.classList.add('dragging');
    }
    const next = drag.origin + dx / drag.step;
    const dt = Math.max(4, event.timeStamp - drag.time);
    const speed = (next - target) / dt;
    drag.velocity = dt > 80 ? speed : 0.55 * drag.velocity + 0.45 * speed;
    drag.time = event.timeStamp;
    target = next;
    schedule();
  };

  function finish(event) {
    if (event.pointerId !== drag?.id) return;
    const { moving, origin, time, velocity, step } = drag;
    drag = null;
    deck.classList.remove('dragging');
    const distance = target - origin;
    if (
      moving &&
      event.type === 'pointerup' &&
      enabled() &&
      Math.abs(distance) >= Math.min(0.18, 48 / step)
    ) {
      // A quick flick coasts. Holding still before release stops the fling.
      const coast = event.timeStamp - time < 80 ? velocity * 175 : 0;
      target = Math.round(target + Math.max(-8, Math.min(8, coast)));
      if (target === Math.round(origin) && Math.abs(distance) < 0.5)
        target += Math.sign(distance);
    } else {
      target = Math.round(origin);
    }
    schedule();
  }
  deck.onpointerup = deck.onpointercancel = finish;
  deck.onlostpointercapture = (event) => {
    if (event.target === deck) finish(event);
  };

  return { moveTo, stop };
}
