function connectComparison(frame) {
  const slider = frame.querySelector("input");
  function update() {
    const split = Number(slider.value);
    frame.dataset.edge = split < 21 ? "start" : split > 79 ? "end" : "middle";
    frame.style.setProperty("--split", split + "%");
    const left = frame.querySelector(".label").textContent.toLowerCase();
    const right = frame.querySelector(".label.right").textContent.toLowerCase();
    slider.setAttribute("aria-valuetext", split + "% " + left + ", " + (100 - split) + "% " + right);
  }

  let gesture;
  function move(event) {
    const { left, width } = gesture.bounds;
    slider.value = Math.round(100 * (event.clientX - left) / width);
    slider.dispatchEvent(new Event("input"));
  }

  slider.addEventListener("input", update);
  frame.addEventListener("pointerdown", event => {
    if (!event.isPrimary) {
      gesture = undefined;
      return;
    }
    if (event.button !== 0 || event.target.closest("button") || frame.dataset.phase === "playing") return;
    const touch = event.pointerType === "touch";
    gesture = {
      id: event.pointerId,
      x: event.clientX,
      y: event.clientY,
      bounds: frame.getBoundingClientRect(),
      dragging: !touch
    };
    frame.setPointerCapture(event.pointerId);
    if (!touch) {
      event.preventDefault();
      slider.focus({ preventScroll: true });
      move(event);
    }
  });
  frame.addEventListener("pointermove", event => {
    if (gesture?.id !== event.pointerId) return;
    if (!gesture.dragging) {
      const dx = Math.abs(event.clientX - gesture.x);
      const dy = Math.abs(event.clientY - gesture.y);
      if (Math.max(dx, dy) < 8) return;
      if (dy >= dx) {
        gesture = undefined;
        return;
      }
      gesture.dragging = true;
    }
    move(event);
  });
  frame.addEventListener("pointerup", event => {
    if (gesture?.id !== event.pointerId) return;
    move(event);
    gesture = undefined;
  });
  frame.addEventListener("lostpointercapture", event => {
    if (gesture?.id === event.pointerId) gesture = undefined;
  });
  update();
}

document.querySelectorAll(".compare").forEach(connectComparison);

function choose(button) {
  for (const sibling of button.parentElement.children) {
    sibling.setAttribute("aria-pressed", String(sibling === button));
  }
}

const theme = document.querySelector(".theme");
theme.hidden = false;
function updateThemeLabel() {
  const light = document.documentElement.classList.contains("light");
  const label = light ? "Switch to dark mode" : "Switch to light mode";
  theme.title = label;
  theme.setAttribute("aria-label", label);
}
updateThemeLabel();
theme.addEventListener("click", () => {
  document.documentElement.classList.toggle("light");
  updateThemeLabel();
});

function setupTour() {
  const list = document.querySelector(".tool-list");
  const picker = document.querySelector(".tour select");
  const scenes = document.querySelector(".scenes");
  const frame = document.querySelector(".detail");
  const slider = frame.querySelector("input");
  const tip = document.querySelector(".tip");
  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
  const beforeLabel = frame.querySelector(".label");
  const afterLabel = frame.querySelector(".label.right");
  const controls = document.createElement("div");
  controls.className = "demo-controls";
  const playback = document.createElement("button");
  const skip = document.createElement("button");
  skip.textContent = "Compare";
  skip.title = "Skip to comparison";
  controls.append(playback, skip);
  frame.append(controls);

  let request = 0;
  let current;
  let video;
  let animation;
  let paused = false;
  let elapsed = 0;
  let inView = false;
  let initial = true;

  function setSplit(value) {
    slider.value = Math.round(value);
    slider.dispatchEvent(new Event("input"));
  }

  function stop() {
    cancelAnimationFrame(animation);
    if (video) {
      const old = video;
      video = undefined;
      old.pause();
      old.remove();
    }
    paused = false;
    playback.classList.remove("pausing");
    frame.dataset.phase = "compare";
    playback.textContent = "Replay";
    skip.hidden = true;
  }

  function compare() {
    stop();
    setSplit(current.split ?? 50);
  }

  function revealMask() {
    const start = performance.now() - elapsed;
    function step(now) {
      elapsed = now - start;
      const progress = Math.max(0, Math.min(1, (elapsed - 250) / 1050));
      setSplit(50 * (1 + Math.cos(Math.PI * progress)));
      if (elapsed < 1900) animation = requestAnimationFrame(step);
      else compare();
    }
    animation = requestAnimationFrame(step);
  }

  function playVideo(clip) {
    clip.play().catch(() => {
      if (clip === video && !paused) compare();
    });
  }

  function play() {
    initial = false;
    stop();
    if (!current || document.hidden) return;
    frame.dataset.phase = "playing";
    playback.classList.add("pausing");
    playback.textContent = "Pause";
    skip.hidden = false;
    setSplit(100);
    if (!current.video) {
      elapsed = 0;
      revealMask();
      return;
    }

    const clip = document.createElement("video");
    video = clip;
    clip.muted = true;
    clip.playsInline = true;
    clip.setAttribute("aria-hidden", "true");
    clip.addEventListener("playing", () => clip.classList.add("visible"));
    clip.addEventListener("error", () => {
      if (clip === video) compare();
    });
    clip.addEventListener("ended", () => {
      if (clip !== video) return;
      compare();
    });
    frame.insertBefore(clip, controls);
    clip.src = current.video;
    playVideo(clip);
  }

  function pause() {
    paused = true;
    playback.classList.remove("pausing");
    playback.textContent = "Resume";
    if (video) video.pause();
    else cancelAnimationFrame(animation);
  }

  playback.addEventListener("click", () => {
    if (frame.dataset.phase !== "playing") {
      play();
    } else if (!paused) {
      pause();
    } else {
      paused = false;
      playback.classList.add("pausing");
      playback.textContent = "Pause";
      if (video) playVideo(video);
      else revealMask();
    }
  });
  skip.addEventListener("click", compare);
  slider.addEventListener("keydown", () => {
    initial = false;
    if (frame.dataset.phase === "playing") compare();
  });
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) return;
    if (frame.dataset.phase === "playing") pause();
  });
  reducedMotion.addEventListener("change", () => {
    if (reducedMotion.matches && current) compare();
  });

  function startInitial() {
    if (initial && current && inView && !reducedMotion.matches && !document.hidden) play();
  }

  const observer = new IntersectionObserver(([entry]) => {
    inView = entry.intersectionRatio >= 0.4;
    if (inView) startInitial();
    else if (!entry.isIntersecting && frame.dataset.phase === "playing") pause();
  }, { threshold: [0, 0.4] });
  observer.observe(frame);
  document.addEventListener("visibilitychange", startInitial);

  async function showScene(scene, button, first = false) {
    const active = ++request;
    initial = first;
    stop();
    current = undefined;
    controls.hidden = true;
    if (button) choose(button);
    frame.setAttribute("aria-busy", "true");
    const images = [new Image(), new Image()];
    images[0].src = scene.after;
    const mask = picker.value === "Studio Select";
    const before = scene.beforeLabel || (mask ? "Original" : "Before");
    const after = scene.afterLabel || (mask ? "Mask" : "After");
    images[0].alt = scene.label + " · " + after;
    images[1].src = scene.before;
    images[1].alt = scene.label + " · " + before;
    images[1].className = "before";
    try {
      await Promise.all(images.map(image => image.decode()));
      if (request !== active) return;
      frame.querySelectorAll("img").forEach((image, index) => image.replaceWith(images[index]));
      beforeLabel.textContent = before;
      afterLabel.textContent = after;
      slider.setAttribute("aria-label", before + " detail visible");
      tip.textContent = scene.tip;
      current = scene;
      controls.hidden = false;
      setSplit(scene.split ?? 50);
      if (first) startInitial();
      else if (!reducedMotion.matches) play();
    } catch {
      if (request === active) tip.textContent = "This example could not load. Choose another to continue.";
    } finally {
      if (request === active) frame.removeAttribute("aria-busy");
    }
  }

  function showTool(tool, button, first = false) {
    choose(button);
    picker.value = tool.name;
    scenes.replaceChildren();
    scenes.hidden = false;
    if (tool.scenes.length === 1) {
      const caption = document.createElement("strong");
      caption.textContent = tool.scenes[0].label;
      scenes.append(caption);
      showScene(tool.scenes[0], null, first);
      return;
    }
    for (const scene of tool.scenes) {
      const option = document.createElement("button");
      option.textContent = scene.label;
      option.addEventListener("click", () => showScene(scene, option));
      scenes.append(option);
    }
    showScene(tool.scenes[0], scenes.firstElementChild, first);
  }

  for (const tool of examples) {
    const button = document.createElement("button");
    const icon = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    icon.setAttribute("viewBox", "0 0 24 24");
    icon.setAttribute("aria-hidden", "true");
    icon.innerHTML = tool.icon;
    button.append(icon, tool.name);
    button.addEventListener("click", () => showTool(tool, button));
    list.append(button);
    picker.add(new Option(tool.name, tool.name));
  }
  picker.hidden = false;
  picker.addEventListener("change", () => list.children[picker.selectedIndex].click());
  showTool(examples[0], list.firstElementChild, true);
  list.hidden = false;
}

function setupWorkspace() {
  const views = document.querySelector(".views");
  const stage = document.querySelector(".workspace-previews");
  const screenshots = Array.from(stage.querySelectorAll(".screenshot"));
  const preview = document.querySelector("dialog");
  let requested = 0;
  let zoomRequest = 0;

  if (preview.showModal) {
    for (const image of screenshots) {
      const zoom = document.createElement("button");
      zoom.className = "zoom";
      zoom.setAttribute("aria-label", "Enlarge " + image.alt);
      image.replaceWith(zoom);
      zoom.append(image);
      zoom.addEventListener("click", async () => {
        const request = ++zoomRequest;
        const enlarged = new Image();
        enlarged.src = image.src;
        enlarged.alt = image.alt;
        try {
          await enlarged.decode();
        } catch {
          return;
        }
        if (request !== zoomRequest) return;
        preview.querySelector("img").replaceWith(enlarged);
        preview.showModal();
      });
    }
    preview.addEventListener("click", () => preview.close());
  }

  function show(index) {
    choose(views.children[index]);
    stage.dataset.view = index;
    Array.from(stage.children).forEach((layer, i) => {
      layer.inert = i !== index;
    });
  }

  // Keep the current preview visible until the next image is ready to paint.
  show(0);
  const ready = screenshots.map(image => image.decode().then(() => true, () => false));
  for (const [index, button] of Array.from(views.children).entries()) {
    button.addEventListener("click", async () => {
      const request = ++requested;
      ++zoomRequest;
      if (await ready[index] && request === requested) show(index);
    });
  }
  views.hidden = false;
}

function setupNavigation() {
  const button = document.querySelector(".menu-toggle");
  const links = document.querySelector("#section-links");
  const compact = matchMedia("(max-width: 46rem)");
  const close = () => button.setAttribute("aria-expanded", "false");
  button.hidden = false;
  button.addEventListener("click", () => {
    button.setAttribute("aria-expanded", String(button.getAttribute("aria-expanded") !== "true"));
  });
  compact.addEventListener("change", close);
  document.addEventListener("click", event => {
    if (!button.contains(event.target)) close();
  });
  document.addEventListener("focusin", event => {
    if (!button.contains(event.target) && !links.contains(event.target)) close();
  });
  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && button.getAttribute("aria-expanded") === "true") {
      close();
      button.focus();
    }
  });
}

setupNavigation();
setupWorkspace();
setupTour();
