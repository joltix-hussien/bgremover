(function () {
  'use strict';
  var MODEL = 'model/u2netp.onnx';
  var SIZE = 320;
  var MAX_OUT = 1800;

  var fileInput = document.getElementById('file');
  var pickBtn = document.getElementById('pick');
  var stage = document.getElementById('stage');
  var out = document.getElementById('out');
  var statusEl = document.getElementById('status');
  var bar = document.getElementById('bar');
  var barFill = bar.querySelector('i');
  var actions = document.getElementById('actions');
  var again = document.getElementById('again');
  var saveBtn = document.getElementById('save');
  var shareBtn = document.getElementById('share');
  var resetBtn = document.getElementById('reset');
  var holdBtn = document.getElementById('hold');

  var session = null;
  var loading = null;
  var bitmap = null;
  var resultBlob = null;
  var resultName = 'cutout.png';
  var lastCanvas = null;

  function say(t) { statusEl.textContent = t || ''; }
  function buzz(ms) { try { if (navigator.vibrate) navigator.vibrate(ms || 8); } catch (e) {} }
  function pickLabel(t) { pickBtn.textContent = t; }
  function progress(p) {
    if (p == null) { bar.classList.remove('on'); return; }
    bar.classList.add('on');
    barFill.style.width = Math.round(p * 100) + '%';
  }

  function ensureOrt() {
    if (loading) return loading;
    loading = (async function () {
      ort.env.wasm.wasmPaths = new URL('ort/', document.baseURI).href;
      ort.env.wasm.numThreads = 1;
      try { ort.env.wasm.simd = true; } catch (e) {}
      progress(0.05);
      say('بنجهز الأداة… أول مرة بتنزل مرة واحدة بس');
      var s = await ort.InferenceSession.create(MODEL, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all'
      });
      progress(0.25);
      session = s;
      return s;
    })();
    loading.catch(function () { loading = null; });
    return loading;
  }

  function loadBitmap(file) {
    return new Promise(function (resolve, reject) {
      var url = URL.createObjectURL(file);
      var img = new Image();
      img.onload = function () { URL.revokeObjectURL(url); resolve(img); };
      img.onerror = function () { URL.revokeObjectURL(url); reject(new Error('img')); };
      img.src = url;
    });
  }

  function drawBase(img, w, h) {
    var c = document.createElement('canvas');
    c.width = w; c.height = h;
    var ctx = c.getContext('2d');
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, w, h);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(img, 0, 0, w, h);
    return c;
  }

  function toTensor(base) {
    var small = document.createElement('canvas');
    small.width = SIZE; small.height = SIZE;
    var ctx = small.getContext('2d', { willReadFrequently: true });
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(base, 0, 0, SIZE, SIZE);
    var px = ctx.getImageData(0, 0, SIZE, SIZE).data;
    var f = new Float32Array(3 * SIZE * SIZE);
    var mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225];
    var area = SIZE * SIZE;
    for (var i = 0; i < area; i++) {
      var r = px[i * 4] / 255, g = px[i * 4 + 1] / 255, b = px[i * 4 + 2] / 255;
      f[i] = (r - mean[0]) / std[0];
      f[area + i] = (g - mean[1]) / std[1];
      f[2 * area + i] = (b - mean[2]) / std[2];
    }
    return new ort.Tensor('float32', f, [1, 3, SIZE, SIZE]);
  }

  function maskCanvas(tensor) {
    var dims = tensor.dims;
    var h = dims[dims.length - 2], w = dims[dims.length - 1];
    var data = tensor.data;
    var n = w * h;
    var mn = Infinity, mx = -Infinity, i, v;
    for (i = 0; i < n; i++) { v = data[i]; if (v < mn) mn = v; if (v > mx) mx = v; }
    var rng = (mx - mn) || 1;
    var c = document.createElement('canvas');
    c.width = w; c.height = h;
    var ctx = c.getContext('2d');
    var id = ctx.createImageData(w, h);
    for (i = 0; i < n; i++) {
      var a = (data[i] - mn) / rng;
      a = a < 0 ? 0 : (a > 1 ? 1 : a);
      // slight contrast so soft model edges stay readable
      a = Math.min(1, Math.max(0, (a - 0.06) / 0.9));
      id.data[i * 4] = 255; id.data[i * 4 + 1] = 255; id.data[i * 4 + 2] = 255;
      id.data[i * 4 + 3] = Math.round(a * 255);
    }
    ctx.putImageData(id, 0, 0);
    return c;
  }

  function compose(base, mask) {
    var w = base.width, h = base.height;
    var scale = Math.min(1, MAX_OUT / Math.max(w, h));
    if (scale < 1) {
      var s = document.createElement('canvas');
      s.width = Math.round(w * scale); s.height = Math.round(h * scale);
      var sctx = s.getContext('2d');
      sctx.imageSmoothingQuality = 'high';
      sctx.drawImage(base, 0, 0, s.width, s.height);
      base = s;
    }
    var c = document.createElement('canvas');
    c.width = base.width; c.height = base.height;
    var ctx = c.getContext('2d');
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(base, 0, 0);
    // soften the upscaled mask a touch, then punch it into the photo
    ctx.globalCompositeOperation = 'destination-in';
    ctx.drawImage(mask, 0, 0, c.width, c.height);
    ctx.globalCompositeOperation = 'source-over';
    return c;
  }

  function paint(canvas) {
    out.width = canvas.width;
    out.height = canvas.height;
    var ctx = out.getContext('2d');
    ctx.clearRect(0, 0, out.width, out.height);
    ctx.drawImage(canvas, 0, 0);
  }

  async function run(file) {
    try {
      pickBtn.disabled = true;
      pickLabel('بنجهز الصورة…');
      buzz(8);
      actions.classList.add('hidden');
      again.classList.add('hidden');
      saveBtn.disabled = true;
      shareBtn.disabled = true;
      say('بنقرا الصورة…');
      progress(0.02);
      var img = await loadBitmap(file);
      var w = img.naturalWidth || img.width, h = img.naturalHeight || img.height;
      var cap = 2200;
      if (Math.max(w, h) > cap) {
        var k = cap / Math.max(w, h);
        w = Math.round(w * k); h = Math.round(h * k);
      }
      var base = drawBase(img, w, h);
      bitmap = base;

      var sess = await ensureOrt();
      say('بنقص الخلفية… سيب الشاشة مفتوحة');
      progress(0.4);
      var inputName = sess.inputNames[0];
      var feeds = {};
      feeds[inputName] = toTensor(base);
      var t0 = Date.now();
      await new Promise(function (r) { setTimeout(r, 30); });
      var res = await sess.run(feeds);
      var outName = sess.outputNames.indexOf('d1') >= 0 ? 'd1' : sess.outputNames[0];
      var mask = maskCanvas(res[outName]);
      progress(0.85);
      var done = compose(base, mask);
      paint(done);

      resultName = 'cutout-' + Date.now() + '.png';
      resultBlob = await new Promise(function (r) { done.toBlob(r, 'image/png'); });
      stage.classList.add('on');
      progress(null);
      say('تم في ' + ((Date.now() - t0) / 1000).toFixed(1) + ' ثانية');
      actions.classList.remove('hidden');
      again.classList.remove('hidden');
      pickBtn.classList.add('hidden');
      document.getElementById('chips').classList.add('hidden');
      pickLabel('اختار صورة');
      saveBtn.disabled = false;
      shareBtn.disabled = false;
      buzz(12);
      if (navigator.canShare && window.File) {
        try {
          var f = new File([resultBlob], resultName, { type: 'image/png' });
          if (navigator.canShare({ files: [f] })) shareBtn.classList.remove('hidden');
          else shareBtn.classList.add('hidden');
        } catch (e) { shareBtn.classList.add('hidden'); }
      } else {
        shareBtn.classList.add('hidden');
      }
    } catch (err) {
      progress(null);
      pickBtn.disabled = false;
      pickLabel('اختار صورة');
      var msg = err && err.message ? String(err.message) : '';
      if (/fetch|network|wasm|Failed to load|magic/i.test(msg)) {
        say('الأداة مش عرفت تنزّل. اتأكد إن فيه نت وجرب تاني.');
      } else {
        say('حصلت مشكلة، جرب صورة تانية أو حاول تاني.');
      }
      pickBtn.disabled = false;
    }
  }

  pickBtn.addEventListener('click', function () { buzz(6); fileInput.click(); });
  fileInput.addEventListener('change', function () {
    var f = fileInput.files && fileInput.files[0];
    if (f) run(f);
    fileInput.value = '';
  });

  saveBtn.addEventListener('click', function () {
    if (!resultBlob) return;
    var url = URL.createObjectURL(resultBlob);
    var a = document.createElement('a');
    a.href = url; a.download = resultName;
    buzz(10);
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(function () { URL.revokeObjectURL(url); }, 4000);
  });

  shareBtn.addEventListener('click', async function () {
    if (!resultBlob) return;
    try {
      var f = new File([resultBlob], resultName, { type: 'image/png' });
      await navigator.share({ files: [f] });
    } catch (e) {}
  });

  resetBtn.addEventListener('click', function () {
    pickBtn.disabled = false;
    pickBtn.classList.remove('hidden');
    document.getElementById('chips').classList.remove('hidden');
    stage.classList.remove('on');
    actions.classList.add('hidden');
    again.classList.add('hidden');
    say('');
    progress(null);
    fileInput.click();
  });

  function showOriginal(on) {
    if (!bitmap) return;
    if (on) paint(bitmap); else if (lastCanvas) paint(lastCanvas);
  }
  holdBtn.addEventListener('pointerdown', function (e) { e.preventDefault(); showOriginal(true); });
  holdBtn.addEventListener('pointerup', function () { showOriginal(false); });
  holdBtn.addEventListener('pointerleave', function () { showOriginal(false); });

  // remember the last painted canvas so press-to-compare can restore it
  var rawPaint = paint;
  paint = function (c) {
    rawPaint(c);
    lastCanvas = c;
  };

  if ('serviceWorker' in navigator) {
    window.addEventListener('load', function () {
      navigator.serviceWorker.register('sw.js').catch(function () {});
    });
  }
})();
