// Theme toggle, reading progress, contents highlighting, BibTeX copy. No dependencies.
(function () {
  "use strict";
  var root = document.documentElement;

  // theme: explicit choice wins, otherwise follow the system
  var btn = document.querySelector(".theme");
  function current() {
    var t = root.getAttribute("data-theme");
    if (t) return t;
    return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }
  if (btn) {
    btn.addEventListener("click", function () {
      var next = current() === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      try { localStorage.setItem("theme", next); } catch (e) {}
    });
  }

  // reading progress
  var bar = document.querySelector(".progress span");
  var ticking = false;
  function progress() {
    var h = document.documentElement.scrollHeight - window.innerHeight;
    bar.style.transform = "scaleX(" + (h > 0 ? Math.min(1, window.scrollY / h) : 0) + ")";
    ticking = false;
  }
  if (bar) {
    window.addEventListener("scroll", function () {
      if (!ticking) { window.requestAnimationFrame(progress); ticking = true; }
    }, { passive: true });
    progress();
  }

  // stagger index for the hash-chain strip
  document.querySelectorAll(".ledger-strip li").forEach(function (li, i) { li.style.setProperty("--i", i); });

  // contents: highlight the section being read
  var links = Array.prototype.slice.call(document.querySelectorAll(".toc a"));
  var byId = {};
  links.forEach(function (a) { byId[decodeURIComponent(a.getAttribute("href").slice(1))] = a; });
  var targets = Object.keys(byId).map(function (id) { return document.getElementById(id); }).filter(Boolean);
  if ("IntersectionObserver" in window && targets.length) {
    var visible = new Map();
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) { visible.set(e.target.id, e.isIntersecting ? e.boundingClientRect.top : null); });
      var best = null, bestTop = Infinity;
      targets.forEach(function (t) {
        var top = visible.get(t.id);
        if (top !== null && top !== undefined && top < bestTop) { best = t.id; bestTop = top; }
      });
      if (!best) return;
      links.forEach(function (a) { a.classList.remove("active"); });
      document.querySelectorAll(".toc li.open").forEach(function (li) { li.classList.remove("open"); });
      var a = byId[best];
      a.classList.add("active");
      var li = a.closest(".toc > nav > ol > li");
      if (li) li.classList.add("open");
      var parent = a.parentElement.closest("li") && a.parentElement.parentElement.closest("li");
      if (parent) { parent.classList.add("open"); }
    }, { rootMargin: "-15% 0px -70% 0px" });
    targets.forEach(function (t) { io.observe(t); });
  }

  // copy BibTeX
  document.querySelectorAll(".copy").forEach(function (b) {
    b.addEventListener("click", function () {
      var el = document.getElementById(b.getAttribute("data-target"));
      var text = el ? el.innerText : "";
      var done = function () { b.textContent = "Copied"; setTimeout(function () { b.textContent = "Copy"; }, 1600); };
      if (navigator.clipboard) navigator.clipboard.writeText(text).then(done, function () {});
      else {
        var r = document.createRange(); r.selectNodeContents(el);
        var s = window.getSelection(); s.removeAllRanges(); s.addRange(r);
        try { document.execCommand("copy"); done(); } catch (e) {}
      }
    });
  });
})();
