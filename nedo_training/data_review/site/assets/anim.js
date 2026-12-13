// Playback of the videos: play while visible, one speed for all episode videos.
(function () {
  const videos = Array.from(document.querySelectorAll("video"));
  const buttons = Array.from(document.querySelectorAll("[data-rate]"));
  let rate = 1;
  const speed = (v) => (v.dataset.kind === "episode" ? rate : 1);
  const apply = (v) => { v.defaultPlaybackRate = speed(v); v.playbackRate = speed(v); };
  buttons.forEach((button) => button.addEventListener("click", () => {
    rate = Number(button.dataset.rate);
    buttons.forEach((other) => other.classList.toggle("on", other === button));
    videos.forEach(apply);
  }));
  videos.forEach((v) => v.addEventListener("loadedmetadata", () => apply(v)));
  const still = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (still || !("IntersectionObserver" in window)) return;
  const observer = new IntersectionObserver((entries) => entries.forEach((entry) => {
    const v = entry.target;
    if (entry.isIntersecting) { apply(v); v.play().catch(() => {}); } else v.pause();
  }), { threshold: 0.2 });
  videos.forEach((v) => observer.observe(v));
})();
