// fig. 3: publications as a meadow (data poetry). Built from the list below.
(function () {
  var fig = document.querySelector(".meadow");
  if (!fig) return;
  var svg = fig.querySelector("svg");
  var note = fig.querySelector(".meadow-note");
  var NS = "http://www.w3.org/2000/svg";
  var W = 720, GROUND = 168, Y0 = 2017.4, Y1 = 2026.9;
  var idle = note.textContent;

  // kind: jour | conf | pre; h: stem height; dx: nudge within a year
  var pubs = [
    { y: 2021, kind: "conf", first: true,  h: 58,  t: "Impact of patch extraction variables on histopathology classification", v: "CSCI 2021" },
    { y: 2022, kind: "jour", first: false, h: 86,  dx: -11, t: "Loss-based patch label denoising for whole-slide images", v: "Scientific Reports 2022" },
    { y: 2022, kind: "jour", first: false, h: 70,  dx: 11,  t: "AI quality control for gastrointestinal biopsy interpretation", v: "PLOS ONE 2022" },
    { y: 2024, kind: "jour", first: false, h: 98,  t: "Predicted-loss active learning for cancer pathology", v: "BMC Medical Imaging 2024" },
    { y: 2025, kind: "jour", first: false, h: 108, dx: -18, t: "Commonality across tissue slices with graph convolutions", v: "BMC Medical Imaging 2025" },
    { y: 2025, kind: "conf", first: false, h: 124, dx: 0,   t: "MicroMIL: graph-based multiple instance learning", v: "MICCAI 2025" },
    { y: 2025, kind: "pre",  first: true,  h: 90,  dx: 18,  t: "Spatial context for positive pair sampling in histopathology", v: "arXiv 2025, under review" },
    { y: 2026, kind: "jour", first: true,  h: 140, t: "Fractal-based artificial class activation maps for augmentation", v: "Scientific Reports 2026" }
  ];
  var roots = [
    { a: 2018.17, b: 2020.1, depth: 184, label: "M.S." },
    { a: 2020.17, b: 2025.1, depth: 199, label: "Ph.D." },
    { a: 2025.75, b: 2026.9, depth: 214, label: "postdoc" }
  ];

  function X(year) { return 40 + (year - Y0) / (Y1 - Y0) * (W - 80); }
  function el(name, attrs, parent) {
    var n = document.createElementNS(NS, name);
    for (var k in attrs) n.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(n);
    return n;
  }
  function rand(seed) { var s = Math.sin(seed * 9301 + 49297) * 233280; return s - Math.floor(s); }

  // ground and years
  el("line", { x1: 20, x2: W - 20, y1: GROUND, y2: GROUND, class: "ground" }, svg);
  for (var yr = 2018; yr <= 2026; yr++) {
    var tx = el("text", { x: X(yr), y: 238, class: "yr" }, svg);
    tx.textContent = "\u2019" + String(yr).slice(2);
    el("line", { x1: X(yr), x2: X(yr), y1: GROUND - 2, y2: GROUND + 2, class: "tick" }, svg);
  }

  // roots: wandering lines through the years of training
  roots.forEach(function (r, i) {
    var x0 = X(r.a), x1 = X(r.b), d = "M" + x0 + " " + r.depth, step = 18, up = 1, prev = x0;
    while (prev < x1 - 2) {
      var xe = Math.min(prev + step, x1);
      d += " Q" + ((prev + xe) / 2) + " " + (r.depth + up * 4) + " " + xe + " " + r.depth;
      up = -up; prev = xe;
    }
    el("path", { d: d, class: "root", pathLength: 1, style: "--d:" + (0.2 + i * 0.5) + "s" }, svg);
    var lab = el("text", { x: x0, y: r.depth - 5, class: "root-label" }, svg);
    lab.textContent = r.label;
  });

  // plants
  pubs.forEach(function (p, i) {
    var x = X(p.y) + (p.dx || 0), h = p.h, delay = 0.6 + i * 0.28;
    var plant = el("g", { class: "plant", transform: "translate(" + x + " " + GROUND + ")", tabindex: 0,
      "aria-label": p.v + ": " + p.t }, svg);
    var sway = el("g", { class: "sway", style: "--sw:" + (5 + rand(i) * 3).toFixed(2) + "s;--sd:-" + (rand(i + 7) * 6).toFixed(2) + "s" }, plant);
    var c = (rand(i + 3) - 0.5) * 16;
    el("path", { class: "stem", pathLength: 1, style: "--d:" + delay + "s",
      d: "M0 0 C" + c + " " + (-h * 0.35) + " " + (-c) + " " + (-h * 0.7) + " 0 " + (-h) }, sway);

    // a leaf or two along the stem
    [0.32, 0.58].slice(0, h > 80 ? 2 : 1).forEach(function (f, j) {
      var side = (i + j) % 2 ? 1 : -1;
      var at = el("g", { transform: "translate(0 " + (-h * f) + ") scale(" + side + " 1)" }, sway);
      el("path", { class: "leaf grow", d: "M0 0 Q7 -9 15 -5 Q8 1 0 0Z",
        style: "--d2:" + (delay + 0.5 + j * 0.2) + "s" }, at);
    });

    var top = el("g", { transform: "translate(0 " + (-h) + ")" }, sway);
    var bloom = el("g", { class: "grow", style: "--d2:" + (delay + 1.1) + "s" }, top);
    if (p.kind === "pre") {
      el("path", { class: "bud", d: "M0 3 C-8 -3 -7 -14 0 -21 C7 -14 8 -3 0 3Z" }, bloom);
      el("path", { class: "sepal", d: "M0 3 L-5 -3 M0 3 L5 -3" }, bloom);
      el("circle", { class: "heart" + (p.first ? " first" : ""), cx: 0, cy: -6, r: 2.8 }, bloom);
    } else {
      var n = p.kind === "jour" ? 6 : 5, r = p.kind === "jour" ? 13 : 12;
      var head = el("g", { class: "head", style: "--spin:" + (30 + rand(i + 11) * 30).toFixed(1) + "s" }, bloom);
      for (var k = 0; k < n; k++) {
        el("ellipse", { class: "petal " + p.kind, cx: 0, cy: -r * 0.62, rx: r * 0.36, ry: r * 0.62,
          transform: "rotate(" + (k * 360 / n) + ")" }, head);
      }
      el("circle", { class: "heart" + (p.first ? " first" : ""), r: r * 0.3 }, bloom);
      for (var q = 0; q < 2; q++) {
        el("circle", { class: "pollen", r: 1.3,
          style: "--pd:" + (delay + 2 + q * 3.1 + rand(i + q) * 2).toFixed(2) + "s;--dx:" + ((rand(i * 5 + q) - 0.5) * 40).toFixed(1) + "px" }, top);
      }
    }

    function on() { plant.classList.add("is-on"); note.textContent = p.v + " — " + p.t; }
    function off() { plant.classList.remove("is-on"); note.textContent = idle; }
    plant.addEventListener("mouseenter", on);
    plant.addEventListener("mouseleave", off);
    plant.addEventListener("focus", on);
    plant.addEventListener("blur", off);
  });

  function grow() { fig.classList.add("is-grown"); }
  function inView() { var b = fig.getBoundingClientRect(); return b.top < innerHeight * 0.85 && b.bottom > 0; }
  if (matchMedia("(prefers-reduced-motion: reduce)").matches || !("IntersectionObserver" in window)) {
    grow();
  } else if (inView()) {
    setTimeout(grow, 80);
  } else {
    var io = new IntersectionObserver(function (es) {
      if (es.some(function (e) { return e.isIntersecting; })) { grow(); io.disconnect(); }
    }, { threshold: 0.35 });
    io.observe(fig);
  }
})();
