(function () {
  'use strict';
  var MODEL = 'model/u2netp.onnx';
  var SIZE = 320;
  var MAX_OUT = 1400;

  var $ = function (id) { return document.getElementById(id); };
  var fileInput = $('file'), bgFile = $('bgFile');
  var pickBtn = $('pick'), stage = $('stage'), out = $('out'), statusEl = $('status');
  var bar = $('bar'), barFill = bar.querySelector('i');
  var tools = $('tools'), actions = $('actions'), chips = $('chips');
  var saveBtn = $('save'), shareBtn = $('share'), holdBtn = $('hold');
  var panelBg = $('panelBg'), panelBrush = $('panelBrush');
  var tBg = $('tBg'), tRot = $('tRot'), tBrush = $('tBrush'), tReset = $('tReset');
  var bErase = $('bErase'), bRestore = $('bRestore'), brushSize = $('brushSize');

  var session = null, loading = null;
  var src = null;        // photo canvas (rotation baked in), output size
  var mask = null;       // alpha mask, same size
  var fg = null;         // masked photo
  var bg = { type: 'transparent', color: null, img: null };
  var brush = { mode: 'erase', size: 4 };
  var resultName = 'sama-niqab.png';
  var busy = false;
  var strokeQueue = [];
  var strokeRaf = 0;

  function say(t) { statusEl.textContent = t || ''; }
  function buzz(ms) { try { if (navigator.vibrate) navigator.vibrate(ms || 8); } catch (e) {} }
  function progress(p) {
    if (p == null) { bar.classList.remove('on'); return; }
    bar.classList.add('on');
    barFill.style.width = Math.round(p * 100) + '%';
  }
  function canvas(w, h) {
    var c = document.createElement('canvas');
    c.width = w; c.height = h;
    return c;
  }

  function ensureOrt() {
    if (loading) return loading;
    loading = (function () {
      ort.env.wasm.wasmPaths = new URL('ort/', document.baseURI).href;
      ort.env.wasm.numThreads = 1;
      try { ort.env.wasm.simd = true; } catch (e) {}
      progress(0.05);
      say('بنجهز الأداة… أول مرة بتنزل مرة واحدة بس');
      return ort.InferenceSession.create(MODEL, {
        executionProviders: ['wasm'], graphOptimizationLevel: 'all'
      }).then(function (s) { session = s; progress(0.25); return s; });
    })();
    loading.catch(function () { loading = null; });
    return loading;
  }

  function loadImage(file) {
    return new Promise(function (resolve, reject) {
      var url = URL.createObjectURL(file);
      var img = new Image();
      img.onload = function () { URL.revokeObjectURL(url); resolve(img); };
      img.onerror = function () { URL.revokeObjectURL(url); reject(new Error('img')); };
      img.src = url;
    });
  }

  function toTensor(base) {
    var small = canvas(SIZE, SIZE);
    var ctx = small.getContext('2d', { willReadFrequently: true });
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(base, 0, 0, SIZE, SIZE);
    var px = ctx.getImageData(0, 0, SIZE, SIZE).data;
    var f = new Float32Array(3 * SIZE * SIZE);
    var mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225];
    var area = SIZE * SIZE;
    for (var i = 0; i < area; i++) {
      f[i] = (px[i * 4] / 255 - mean[0]) / std[0];
      f[area + i] = (px[i * 4 + 1] / 255 - mean[1]) / std[1];
      f[2 * area + i] = (px[i * 4 + 2] / 255 - mean[2]) / std[2];
    }
    return new ort.Tensor('float32', f, [1, 3, SIZE, SIZE]);
  }

  function maskFromTensor(t) {
    var dims = t.dims;
    var h = dims[dims.length - 2], w = dims[dims.length - 1];
    var data = t.data, n = w * h;
    var mn = Infinity, mx = -Infinity, i, v;
    for (i = 0; i < n; i++) { v = data[i]; if (v < mn) mn = v; if (v > mx) mx = v; }
    var rng = (mx - mn) || 1;
    var c = canvas(w, h);
    var ctx = c.getContext('2d');
    var id = ctx.createImageData(w, h);
    for (i = 0; i < n; i++) {
      var a = (data[i] - mn) / rng;
      a = a < 0 ? 0 : (a > 1 ? 1 : a);
      a = Math.min(1, Math.max(0, (a - 0.06) / 0.9));
      id.data[i * 4] = 255; id.data[i * 4 + 1] = 255; id.data[i * 4 + 2] = 255;
      id.data[i * 4 + 3] = Math.round(a * 255);
    }
    ctx.putImageData(id, 0, 0);
    return c;
  }

  function rebuildFg() {
    var w = src.width, h = src.height;
    if (!fg || fg.width !== w || fg.height !== h) fg = canvas(w, h);
    var ctx = fg.getContext('2d');
    ctx.globalCompositeOperation = 'source-over';
    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(src, 0, 0);
    ctx.globalCompositeOperation = 'destination-in';
    ctx.drawImage(mask, 0, 0, w, h);
    ctx.globalCompositeOperation = 'source-over';
  }

  function drawCover(ctx, img, w, h) {
    var s = Math.max(w / img.width, h / img.height);
    var dw = img.width * s, dh = img.height * s;
    ctx.drawImage(img, (w - dw) / 2, (h - dh) / 2, dw, dh);
  }

  function render() {
    if (!src) return;
    var w = src.width, h = src.height;
    if (out.width !== w || out.height !== h) { out.width = w; out.height = h; }
    var ctx = out.getContext('2d');
    ctx.clearRect(0, 0, w, h);
    if (bg.type === 'color') { ctx.fillStyle = bg.color; ctx.fillRect(0, 0, w, h); }
    else if (bg.type === 'image' && bg.img) { drawCover(ctx, bg.img, w, h); }
    ctx.drawImage(fg, 0, 0);
  }

  function renderOriginal(on) {
    var ctx = out.getContext('2d');
    ctx.clearRect(0, 0, out.width, out.height);
    if (on) { ctx.drawImage(src, 0, 0); } else { render(); }
  }

  function rotate90() {
    var w = src.width, h = src.height;
    var ns = canvas(h, w), nm = canvas(h, w);
    var cs = ns.getContext('2d'), cm = nm.getContext('2d');
    cs.save(); cs.translate(h / 2, w / 2); cs.rotate(Math.PI / 2); cs.drawImage(src, -w / 2, -h / 2); cs.restore();
    cm.save(); cm.translate(h / 2, w / 2); cm.rotate(Math.PI / 2); cm.drawImage(mask, -w / 2, -h / 2); cm.restore();
    src = ns; mask = nm;
    rebuildFg(); render();
  }

  /* ---- brush ---- */
  function brushRadius() { return Math.max(4, mask.width * (brush.size / 100)); }

  function paintAt(x, y) {
    var r = brushRadius();
    var g = mask.getContext('2d');
    var grad = g.createRadialGradient(x, y, 0, x, y, r);
    grad.addColorStop(0, 'rgba(255,255,255,1)');
    grad.addColorStop(0.62, 'rgba(255,255,255,1)');
    grad.addColorStop(1, 'rgba(255,255,255,0)');
    g.save();
    g.globalCompositeOperation = brush.mode === 'erase' ? 'destination-out' : 'source-over';
    g.fillStyle = grad;
    g.beginPath(); g.arc(x, y, r, 0, Math.PI * 2); g.fill();
    g.restore();
  }

  function paintStroke(x0, y0, x1, y1) {
    var r = brushRadius();
    var dx = x1 - x0, dy = y1 - y0;
    var dist = Math.sqrt(dx * dx + dy * dy);
    var steps = Math.max(1, Math.ceil(dist / (r * 0.4)));
    for (var i = 1; i <= steps; i++) paintAt(x0 + dx * i / steps, y0 + dy * i / steps);
  }

  function flushStroke() {
    strokeRaf = 0;
    if (!strokeQueue.length) return;
    var pts = strokeQueue; strokeQueue = [];
    for (var i = 0; i < pts.length; i++) {
      var p = pts[i];
      if (p.first) paintAt(p.x, p.y);
      else paintStroke(p.px, p.py, p.x, p.y);
    }
    rebuildFg(); render();
  }

  function queuePoint(x, y, first) {
    var last = strokeQueue.length ? strokeQueue[strokeQueue.length - 1] : null;
    strokeQueue.push({ x: x, y: y, px: last ? last.x : x, py: last ? last.y : y, first: first });
    if (!strokeRaf) strokeRaf = requestAnimationFrame(flushStroke);
  }

  function toCanvasCoords(ev) {
    var r = out.getBoundingClientRect();
    var sx = out.width / r.width, sy = out.height / r.height;
    return { x: (ev.clientX - r.left) * sx, y: (ev.clientY - r.top) * sy };
  }

  var drawing = false, lastPt = null;
  function onDown(ev) {
    if (!mask || !brushOn()) return;
    drawing = true;
    var p = toCanvasCoords(ev);
    lastPt = p;
    queuePoint(p.x, p.y, true);
    ev.preventDefault();
  }
  function onMove(ev) {
    if (!drawing) return;
    var p = toCanvasCoords(ev);
    queuePoint(p.x, p.y, false);
    lastPt = p;
    ev.preventDefault();
  }
  function onUp() { drawing = false; lastPt = null; }
  function brushOn() { return !panelBrush.classList.contains('hidden'); }

  out.addEventListener('pointerdown', onDown);
  out.addEventListener('pointermove', onMove);
  window.addEventListener('pointerup', onUp);
  window.addEventListener('pointercancel', onUp);

  /* ---- flow ---- */
  async function run(file) {
    if (busy) return;
    busy = true;
    try {
      pickBtn.disabled = true;
      pickBtn.textContent = 'بنجهز الصورة…';
      buzz(8);
      actions.classList.add('hidden');
      tools.classList.add('hidden');
      panelBg.classList.add('hidden');
      panelBrush.classList.add('hidden');
      tBg.classList.remove('on'); tBrush.classList.remove('on');
      saveBtn.disabled = true;
      say('بنقرا الصورة…');
      progress(0.02);

      var img = await loadImage(file);
      var w = img.naturalWidth || img.width, h = img.naturalHeight || img.height;
      if (Math.max(w, h) > MAX_OUT) {
        var k = MAX_OUT / Math.max(w, h);
        w = Math.round(w * k); h = Math.round(h * k);
      }
      src = canvas(w, h);
      var sctx = src.getContext('2d');
      sctx.fillStyle = '#ffffff';
      sctx.fillRect(0, 0, w, h);
      sctx.imageSmoothingQuality = 'high';
      sctx.drawImage(img, 0, 0, w, h);

      var sess = await ensureOrt();
      say('بنقص الخلفية… سيب الشاشة مفتوحة');
      progress(0.4);
      var feeds = {};
      feeds[sess.inputNames[0]] = toTensor(src);
      var t0 = Date.now();
      var res = await sess.run(feeds);
      var outName = sess.outputNames.indexOf('d1') >= 0 ? 'd1' : sess.outputNames[0];
      var smallMask = maskFromTensor(res[outName]);
      progress(0.85);

      mask = canvas(w, h);
      var mctx = mask.getContext('2d');
      mctx.imageSmoothingQuality = 'high';
      mctx.drawImage(smallMask, 0, 0, w, h);
      rebuildFg();
      bg = { type: 'transparent', color: null, img: null };
      render();

      stage.classList.add('on');
      progress(null);
      say('تم في ' + ((Date.now() - t0) / 1000).toFixed(1) + ' ثانية — تقدر تعدّل دلوقتي');
      tools.classList.remove('hidden');
      actions.classList.remove('hidden');
      pickBtn.classList.add('hidden');
      chips.classList.add('hidden');
      pickBtn.textContent = 'اختار صورة';
      saveBtn.disabled = false;
      shareBtn.disabled = false;
      updateShare();
      buzz(12);
    } catch (err) {
      progress(null);
      pickBtn.disabled = false;
      pickBtn.textContent = 'اختار صورة';
      var msg = err && err.message ? String(err.message) : '';
      if (/fetch|network|wasm|Failed to load|magic/i.test(msg)) {
        say('الأداة مش عرفت تنزّل. اتأكد إن فيه نت وجرب تاني.');
      } else {
        say('حصلت مشكلة، جرب صورة تانية أو حاول تاني.');
      }
    } finally {
      busy = false;
    }
  }

  function updateShare() {
    if (navigator.canShare && window.File) {
      try {
        var f = new File([new Blob(['x'], { type: 'image/png' })], 'x.png', { type: 'image/png' });
        if (navigator.canShare({ files: [f] })) { shareBtn.classList.remove('hidden'); return; }
      } catch (e) {}
    }
    shareBtn.classList.add('hidden');
  }

  function blob() {
    return new Promise(function (r) { out.toBlob(r, 'image/png'); });
  }

  pickBtn.addEventListener('click', function () { buzz(6); fileInput.click(); });
  fileInput.addEventListener('change', function () {
    var f = fileInput.files && fileInput.files[0];
    if (f) run(f);
    fileInput.value = '';
  });

  tRot.addEventListener('click', function () {
    if (!src) return;
    buzz(6); rotate90();
  });

  tBrush.addEventListener('click', function () {
    buzz(6);
    var open = panelBrush.classList.contains('hidden');
    panelBrush.classList.toggle('hidden', !open);
    panelBg.classList.add('hidden');
    tBrush.classList.toggle('on', open);
    tBg.classList.remove('on');
    say(open ? 'ارسم على الصورة: مسح يشيل جزء، رجّع بيرجّعه' : '');
  });

  tBg.addEventListener('click', function () {
    buzz(6);
    var open = panelBg.classList.contains('hidden');
    panelBg.classList.toggle('hidden', !open);
    panelBrush.classList.add('hidden');
    tBg.classList.toggle('on', open);
    tBrush.classList.remove('on');
  });

  bErase.addEventListener('click', function () {
    brush.mode = 'erase';
    bErase.classList.add('on'); bRestore.classList.remove('on');
    buzz(5);
  });
  bRestore.addEventListener('click', function () {
    brush.mode = 'restore';
    bRestore.classList.add('on'); bErase.classList.remove('on');
    buzz(5);
  });
  brushSize.addEventListener('input', function () { brush.size = Number(brushSize.value) || 4; });

  Array.prototype.forEach.call(document.querySelectorAll('.sw[data-bg]'), function (sw) {
    sw.addEventListener('click', function () {
      if (!src) return;
      buzz(5);
      Array.prototype.forEach.call(document.querySelectorAll('.sw'), function (o) { o.classList.remove('sel'); });
      sw.classList.add('sel');
      var v = sw.getAttribute('data-bg');
      if (v === 'transparent') bg = { type: 'transparent', color: null, img: null };
      else bg = { type: 'color', color: v, img: null };
      render();
    });
  });

  $('bgPick').addEventListener('click', function () { bgFile.click(); });
  bgFile.addEventListener('change', function () {
    var f = bgFile.files && bgFile.files[0];
    bgFile.value = '';
    if (!f) return;
    loadImage(f).then(function (img) {
      bg = { type: 'image', color: null, img: img };
      Array.prototype.forEach.call(document.querySelectorAll('.sw'), function (o) { o.classList.remove('sel'); });
      $('bgPick').classList.add('sel');
      render();
    }).catch(function () { say('مش عارف أقرا الصورة دي.'); });
  });

  saveBtn.addEventListener('click', function () {
    if (!src) return;
    buzz(10);
    resultName = 'sama-niqab-' + Date.now() + '.png';
    blob().then(function (b) {
      var url = URL.createObjectURL(b);
      var a = document.createElement('a');
      a.href = url; a.download = resultName;
      document.body.appendChild(a); a.click(); a.remove();
      setTimeout(function () { URL.revokeObjectURL(url); }, 4000);
      say('اتنزلت: ' + resultName);
    });
  });

  shareBtn.addEventListener('click', async function () {
    try {
      var b = await blob();
      var f = new File([b], resultName, { type: 'image/png' });
      await navigator.share({ files: [f] });
    } catch (e) {}
  });

  tReset.addEventListener('click', function () {
    buzz(6);
    fileInput.click();
  });

  holdBtn.addEventListener('pointerdown', function (e) { e.preventDefault(); if (src) renderOriginal(true); });
  holdBtn.addEventListener('pointerup', function () { if (src) renderOriginal(false); });
  holdBtn.addEventListener('pointerleave', function () { if (src) renderOriginal(false); });

  if ('serviceWorker' in navigator) {
    window.addEventListener('load', function () {
      navigator.serviceWorker.register('sw.js').catch(function () {});
    });
  }
})();
