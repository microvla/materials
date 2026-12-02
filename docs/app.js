const modules = [
  ['flow-demo', './flow/flow.js?v=35a1cf412e', 'mountFlow'],
  ['multimodal-demo', './navigation/navigation.js?v=8f373955f9', 'mountMultimodal'],
  ['zero-scores', './navigation/scores.js?v=90f92820cd', 'mountScores'],
  ['zero-demo', './navigation/navigation.js?v=8f373955f9', 'mountZeroShot'],
  ['bench-demo', './benchmarks/benchmarks.js?v=6745d69183', 'mountBenchmarks'],
  ['treatment-demo', './treatment/treatment.js?v=cef6e7937c', 'mountTreatment'],
  ['atlas-demo', './navigation/navigation.js?v=8f373955f9', 'mountAtlas']
];
for (const [id, path, name] of modules) {
  const target = document.getElementById(id);
  import(path).then(module => module[name](target)).catch(error => {
    console.error(error);
    target.innerHTML = '<p class="demo-error">This experiment could not be loaded. <button type="button">Reload page</button></p>';
    target.querySelector('button').onclick = () => location.reload();
  });
}
const links = [...document.querySelectorAll('.scroll-links a')];
const chapters = links.map(a => document.querySelector(a.hash));
let scheduled = false;
function markChapter() {
  scheduled = false;
  const firstBelow = chapters.findIndex(chapter => chapter.getBoundingClientRect().top > 100);
  const active = firstBelow < 0 ? chapters.length - 1 : Math.max(0, firstBelow - 1);
  links.forEach((link, i) => {
    link.classList.toggle('active', i === active);
    if (i === active) link.setAttribute('aria-current', 'location');
    else link.removeAttribute('aria-current');
  });
}
window.addEventListener('scroll', () => {
  if (!scheduled) { scheduled = true; requestAnimationFrame(markChapter); }
}, {passive:true});
markChapter();
const film = document.getElementById('hero-film');
const control = document.getElementById('film-control');
const motion = matchMedia('(prefers-reduced-motion: reduce)');
let requested = !motion.matches;
let visible = false;
function refreshFilm() {
  if (requested && visible && !document.hidden) film.play().catch(() => {});
  else film.pause();
}
function updateButton() {
  control.classList.toggle('playing', !film.paused);
  control.setAttribute('aria-label', (film.paused ? 'Play' : 'Pause') + ' camera recording');
}
control.onclick = () => {requested = film.paused; refreshFilm();};
film.addEventListener('play', updateButton);
film.addEventListener('pause', updateButton);
new IntersectionObserver(([entry]) => {visible=entry.isIntersecting; refreshFilm();}).observe(film);
document.addEventListener('visibilitychange', refreshFilm);
motion.addEventListener('change', () => {requested = !motion.matches; refreshFilm();});
