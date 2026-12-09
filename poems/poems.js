/* pjbm reference renderer.

   Renders a pjbm book (book.json, format "pjbm-book" version 1) as a
   contents page and one page per poem, on a static site. Copy it into
   your site and change it freely: pjbm never touches it. See pjbm's
   docs/format.md for the data it reads.

   Configure it with attributes on <main id="book">:
     data-src   where book.json is, relative to this page (default "book/book.json")
     data-home  a link back to the rest of the site (omit for none)

   Pages:  #      contents
           #3     poem 3
*/

(function () {
  "use strict";

  var root = document.getElementById("book");
  var src = root.getAttribute("data-src") || "book/book.json";
  var base = src.replace(/[^/]*$/, "");          // PDFs sit next to book.json
  var home = root.getAttribute("data-home");
  var book = null;

  var MONTHS = ["January", "February", "March", "April", "May", "June", "July",
                "August", "September", "October", "November", "December"];

  function esc(s) {
    return String(s).replace(/[&<>"]/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c];
    });
  }

  function longDate(iso) {
    var p = iso.split("-");
    return (+p[2]) + " " + MONTHS[+p[1] - 1] + " " + p[0];
  }

  function top() {
    return home ? '<p class="top"><a href="' + esc(home) + '">Home</a></p>' : "";
  }

  // Text fields (title, lines, dedication, epigraph) are HTML that pjbm has
  // already escaped; they use only <em>, <strong> and <span class="sc">.
  function contents() {
    document.title = book.title;
    var h = [top(), "<h1>" + esc(book.title) + "</h1>"];
    if (book.author) h.push('<p class="author">' + esc(book.author) + "</p>");
    if (!book.poems.length) {
      h.push('<p class="muted">Nothing here yet.</p>');
    } else {
      h.push('<ol class="contents">');
      book.poems.forEach(function (p) {
        h.push('<li><span class="num">' + esc(p.number) + '</span><a href="#' + p.n + '">' +
               p.title + "</a>" + (p.draft ? '<span class="draft">draft</span>' : "") + "</li>");
      });
      h.push("</ol>");
      if (book.pdf) {
        h.push('<p class="small muted"><a href="' + esc(base + book.pdf) + '">The whole book as a PDF</a></p>');
      }
    }
    return h.join("\n");
  }

  function poem(p) {
    document.title = p.number + ". " + p.title_text + " · " + book.title;
    var i = book.poems.indexOf(p);
    var prev = book.poems[i - 1], next = book.poems[i + 1];
    var h = ['<p class="top"><a href="#">' + esc(book.title) + "</a></p>"];
    if (p.draft) h.push('<p class="banner">Draft (preview only)</p>');
    h.push("<article>", '<h1><span class="num">' + esc(p.number) + "</span>" + p.title + "</h1>");
    if (p.dedication) h.push('<p class="dedication">' + p.dedication + "</p>");
    if (p.epigraph) {
      h.push('<blockquote class="epigraph">' + p.epigraph.text +
             (p.epigraph.source ? '<span class="source">' + p.epigraph.source + "</span>" : "") +
             "</blockquote>");
    }
    h.push('<div class="verse">');
    p.stanzas.forEach(function (st) {
      h.push('<div class="stanza">' + st.map(function (line) {
        return '<div class="line">' + line + "</div>";
      }).join("") + "</div>");
    });
    h.push("</div>");
    if (p.date) h.push('<p class="date"><time datetime="' + p.date + '">' + longDate(p.date) + "</time></p>");
    h.push("</article>");
    function link(q, label) {
      return q ? '<a href="#' + q.n + '">' + label + "</a>" : '<span class="off">' + label + "</span>";
    }
    h.push('<nav class="pager">' +
           link(prev, "← " + (prev ? esc(prev.number) : "")) +
           '<a href="#">Contents</a>' +
           (p.pdf ? '<a href="' + esc(base + p.pdf) + '">PDF</a>' : "") +
           link(next, (next ? esc(next.number) : "") + " →") + "</nav>");
    return h.join("\n");
  }

  function current() {
    var n = parseInt(location.hash.replace(/^#\/?/, ""), 10);
    return book.poems.filter(function (p) { return p.n === n; })[0] || null;
  }

  function render() {
    var p = current();
    root.innerHTML = p ? poem(p) : contents();
    window.scrollTo(0, 0);
  }

  // ← and → (or h and l) turn the page.
  document.addEventListener("keydown", function (e) {
    if (!book || e.metaKey || e.ctrlKey || e.altKey) return;
    var p = current(), i = p ? book.poems.indexOf(p) : -1, q = null;
    if (e.key === "ArrowLeft" || e.key === "h") q = i > 0 ? book.poems[i - 1] : null;
    if (e.key === "ArrowRight" || e.key === "l") q = book.poems[i + 1] || null;
    if (q) location.hash = "#" + q.n;
  });

  fetch(src, { cache: "no-cache" })
    .then(function (r) { if (!r.ok) throw new Error(r.status); return r.json(); })
    .then(function (data) {
      if (data.format !== "pjbm-book") throw new Error("not a pjbm book");
      if (data.version > 1) console.warn("pjbm book format " + data.version + "; this page reads version 1");
      book = data;
      window.addEventListener("hashchange", render);
      render();
    })
    .catch(function (err) {
      root.innerHTML = top() + '<p class="muted">The poems couldn’t be loaded (' + esc(err.message) + ").</p>";
    });
})();
