{
  const frame = document.querySelector(".hero .portrait");
  const slider = frame.querySelector("input");
  const trace = frame.querySelector(".subject-trace");
  const control = frame.querySelector(".intro-control");
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");

  function finish() {
    document.documentElement.classList.remove("intro-pending");
    frame.classList.remove("intro-running");
    trace.setAttribute("hidden", "");
    control.hidden = reduced.matches;
  }

  function play() {
    if (reduced.matches) return;
    slider.value = slider.defaultValue;
    slider.dispatchEvent(new Event("input"));
    document.documentElement.classList.remove("intro-pending");
    trace.removeAttribute("hidden");
    control.hidden = true;
    frame.classList.add("intro-running");
  }

  control.addEventListener("click", play);
  frame.addEventListener("animationend", event => {
    if (event.animationName === "hero-cleanup") finish();
  });
  reduced.addEventListener("change", finish);

  let interacted = false;
  for (const event of ["focus", "pointerdown", "input"]) {
    slider.addEventListener(event, () => {
      if (event === "input" && !frame.classList.contains("intro-running")) return;
      interacted = true;
      finish();
    });
  }

  Promise.all([...frame.querySelectorAll("img")].map(image => image.decode())).then(() => {
    if (interacted || reduced.matches) return finish();
    const observer = new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting) return;
      observer.disconnect();
      if (!interacted) play();
    });
    observer.observe(frame);
  }).catch(finish);
}
