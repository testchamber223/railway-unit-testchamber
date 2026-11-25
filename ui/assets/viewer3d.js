/* Railway HVAC virtual test facility -- 3D air view.
 *
 * Shows one coach run packaged by ui/scene3d.py, drawn with three.js (r149, MIT).
 * Nothing here adds physics. Every coloured or moving thing is one of the
 * models' own numbers:
 *   colours of slices, sensors, passengers  cell values, trilinear between cell
 *                                           centres -- port of core/cellfield.py
 *   mean air movement                       staggered (MAC) interpolation of the
 *                                           model's face flows -- core/flowfield.py
 *   air particles                           jets + Langevin mixing + sinks + doors
 *                                           -- port of core/tracers.py
 *   door exchange                           Brown & Solvason -- core/transient.py
 *   age of air                              core/ventilation.py
 * Decorative only (said so in the "What you see" panel): the outside of the body
 * shell, bogies, track, platform, the passengers' shapes and walking.
 *
 * window.__viewer exposes the same functions for tests/test_viewer3d_browser.py.
 */
(function () {
  'use strict';
  var app = document.getElementById('app');

  function fail(msg) {
    var d = document.createElement('div');
    d.className = 'err';
    d.textContent = msg;
    app.appendChild(d);
    window.__viewer = { ready: false, error: msg };
  }

  var P;
  try {
    P = JSON.parse(document.getElementById('payload').textContent);
  } catch (e) { fail('No data for the 3D view (' + e.message + ').'); return; }
  if (typeof THREE === 'undefined') { fail('The 3D library (three.js) did not load.'); return; }
  try { start(P); } catch (e) {
    console.error(e);
    fail('The 3D view could not start: ' + e.message);
  }

  function start(P) {
    // ======================================================================
    // A. the data
    // ======================================================================
    var meta = P.meta, geo = P.geo, grid = P.grid, flow = P.flow, FR = P.frames;
    var NX = grid.nx, DX = grid.dx, X0 = grid.x0, W = grid.W, H = grid.H, CW = W / 3;
    if (NX < 2) throw new Error('the cell grid needs at least two sections');
    var ZE = grid.zEdges, XC = grid.xc, YC = grid.yc, ZC = grid.zc;
    var L = geo.L, HL = L / 2, RHO = flow.rho, TL = flow.TL;
    var S2MIN = flow.sigma2Min || 1e-5, UPMAX = flow.upMax || 6;
    var NC = NX * 9;
    var f64 = function (a) { return Float64Array.from(a || []); };
    var FXA = f64(flow.Fx), FYA = f64(flow.Fy), FZA = f64(flow.Fz), DA = f64(flow.D);
    var MASS = f64(flow.mass), SINK = f64(flow.sink), SRC = f64(flow.source), RETA = f64(flow.ret);
    var NF = FR.t.length;
    var TRANSIENT = meta.mode === 'transient' && NF > 1;
    var T_FR = FR.T.map(f64), C_FR = FR.C.map(f64);
    var AGE = P.age ? f64(P.age.tau) : null;
    var T_END = FR.t[NF - 1];
    var UNITS = meta.units;
    var XI1 = X0 + NX * DX;
    var DOORS = geo.doors;
    var STOPS = P.stops || [];
    var IW = geo.iW, IH = geo.iH;

    var clamp = function (v, a, b) { return v < a ? a : (v > b ? b : v); };
    var lerp = function (a, b, f) { return a + (b - a) * f; };
    function esc(s) {
      return String(s == null ? '' : s).replace(/[&<>"']/g, function (c) {
        return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
      });
    }
    function fmt(v, d) { return (v == null || !isFinite(v)) ? '-' : Number(v).toFixed(d); }
    function fmtInt(v) { return Math.round(v).toLocaleString('en-US'); }
    function mmss(t) {
      t = Math.max(0, Math.round(t));
      var m = Math.floor(t / 60), s = t % 60;
      return m + ':' + (s < 10 ? '0' : '') + s;
    }

    // ======================================================================
    // B. reading the model (ports of core/cellfield.py and core/flowfield.py)
    // ======================================================================
    var _i0 = 0, _j0 = 0, _k0 = 0, _fx = 0, _fy = 0, _fz = 0;
    var YA = [-YC[0], -YC[1], -YC[2]];          // centres of u = -y, ascending

    // cellfield._axis on x, y (descending) and z: lower centre index + fraction
    function locate(x, y, z) {
      var v = clamp(x, XC[0], XC[NX - 1]);
      var i1 = Math.floor((v - XC[0]) / DX) + 1;
      i1 = i1 < 1 ? 1 : (i1 > NX - 1 ? NX - 1 : i1);
      _i0 = i1 - 1;
      _fx = (v - XC[_i0]) / (XC[i1] - XC[_i0]);
      var u = clamp(-y, YA[0], YA[2]);
      if (u >= YA[1]) { _j0 = 1; _fy = (u - YA[1]) / (YA[2] - YA[1]); }
      else { _j0 = 0; _fy = (u - YA[0]) / (YA[1] - YA[0]); }
      var w = clamp(z, ZC[0], ZC[2]);
      if (w >= ZC[1]) { _k0 = 1; _fz = (w - ZC[1]) / (ZC[2] - ZC[1]); }
      else { _k0 = 0; _fz = (w - ZC[0]) / (ZC[1] - ZC[0]); }
    }
    // cellfield.sample: value of a flat (nx, 3, 3[, S]) array at the located point
    function trilin(A, S, o) {
      var gx = 1 - _fx, gy = 1 - _fy, gz = 1 - _fz;
      var b = ((_i0 * 3 + _j0) * 3 + _k0) * S + o, sk = S, sj = 3 * S, si = 9 * S;
      return gx * (gy * (gz * A[b] + _fz * A[b + sk]) + _fy * (gz * A[b + sj] + _fz * A[b + sj + sk]))
        + _fx * (gy * (gz * A[b + si] + _fz * A[b + si + sk])
                 + _fy * (gz * A[b + si + sj] + _fz * A[b + si + sj + sk]));
    }
    function sample(A, x, y, z) { locate(x, y, z); return trilin(A, 1, 0); }

    var _ci = 0, _cj = 0, _ck = 0;
    function cellOf(x, y, z) {                    // FlowField.cell_of
      var i = Math.floor((x - X0) / DX);
      i = i < 0 ? 0 : (i > NX - 1 ? NX - 1 : i);
      var j = Math.floor((W / 2 - y) / CW);
      j = j < 0 ? 0 : (j > 2 ? 2 : j);
      var k = z >= ZE[2] ? 2 : (z >= ZE[1] ? 1 : 0);
      _ci = i; _cj = j; _ck = k;
      return (i * 3 + j) * 3 + k;
    }
    function velocity(x, y, z, out) {             // FlowField.velocity (MAC)
      cellOf(x, y, z);
      var i = _ci, j = _cj, k = _ck, h = ZE[k + 1] - ZE[k];
      var fx = clamp((x - (X0 + i * DX)) / DX, 0, 1);
      var fy = clamp((W / 2 - y) / CW - j, 0, 1);
      var fz = clamp((z - ZE[k]) / h, 0, 1);
      var ax = (i * 3 + j) * 3 + k, ay = (i * 4 + j) * 3 + k, az = (i * 3 + j) * 4 + k;
      out[0] = ((1 - fx) * FXA[ax] + fx * FXA[ax + 9]) / (RHO * CW * h);
      out[1] = -((1 - fy) * FYA[ay] + fy * FYA[ay + 3]) / (RHO * DX * h);
      out[2] = ((1 - fz) * FZA[az] + fz * FZA[az + 1]) / (RHO * DX * CW);
      return out;
    }
    function diffAxis(x, y, z, a) { locate(x, y, z); return trilin(DA, 3, a); }

    function massBalance() {                      // FlowField.cell_net_outflow vs source - sink
      var worst = 0, sup = 0;
      for (var i = 0; i < NX; i++) for (var j = 0; j < 3; j++) for (var k = 0; k < 3; k++) {
        var c = (i * 3 + j) * 3 + k;
        var out = (FXA[c + 9] - FXA[c])
          + (FYA[(i * 4 + j + 1) * 3 + k] - FYA[(i * 4 + j) * 3 + k])
          + (FZA[(i * 3 + j) * 4 + k + 1] - FZA[(i * 3 + j) * 4 + k]);
        worst = Math.max(worst, Math.abs(out - (SRC[c] - SINK[c])));
        sup += SRC[c];
      }
      return { worst: worst, supply: sup };
    }
    var MB = massBalance();

    // ======================================================================
    // C. time: frames, doors, units (core/transient.py results)
    // ======================================================================
    function doorOpenAt(t, d) {
      for (var n = 0; n < STOPS.length; n++) {
        var s = STOPS[n];
        if (t >= s.t && t < s.t + s.dwell && (s.side === 'both' || s.side === DOORS[d].side)) return true;
      }
      return false;
    }
    function leafOpen(t, d) {                     // drawing only: leaves slide in 2.5 s
      for (var n = 0; n < STOPS.length; n++) {
        var s = STOPS[n];
        if (s.side !== 'both' && s.side !== DOORS[d].side) continue;
        if (t >= s.t && t <= s.t + s.dwell) {
          return clamp(Math.min((t - s.t) / 2.5, (s.t + s.dwell - t) / 2.5), 0, 1);
        }
      }
      return 0;
    }
    function frameAt(t) {
      if (NF < 2 || t <= FR.t[0]) return [0, 0];
      if (t >= T_END) return [NF - 2, 1];
      var lo = 0, hi = NF - 1;
      while (hi - lo > 1) { var m = (lo + hi) >> 1; if (FR.t[m] <= t) lo = m; else hi = m; }
      return [lo, (t - FR.t[lo]) / (FR.t[lo + 1] - FR.t[lo])];
    }
    var Tcur = new Float64Array(NC), Ccur = new Float64Array(NC);
    var cur = { t: -1, i0: 0, a: 0, occ: 0, tim: 0, occMean: 0, coil: 0, doorHeat: 0,
                load: [], supplyT: [], doorQ: [], open: [], leaf: [] };
    var fieldDirty = true;

    function doorQ(d, i0, i1) {
      var q = Math.max(FR.doorQ[i0][d] || 0, FR.doorQ[i1][d] || 0);
      if (q > 0) return q;
      // first/last instant of an opening (frame recorded just before/after):
      // Brown & Solvason with the cabin temperature at the door cells, as core.transient
      var cells = flow.doorCells[d] || [], Tin = 0, ws = 0;
      for (var n = 0; n < cells.length; n++) { Tin += cells[n][1] * Tcur[cells[n][0]]; ws += cells[n][1]; }
      Tin = ws > 0 ? Tin / ws : cur.occMean;
      var dr = DOORS[d], dT = meta.T_out - Tin;
      return (meta.doorCd / 3) * dr.width
        * Math.sqrt(9.81 * Math.pow(dr.height, 3) * Math.abs(dT) / (0.5 * (meta.T_out + Tin) + 273.15));
    }
    function setTime(t) {
      t = clamp(t, 0, T_END);
      var fa = frameAt(t), i0 = fa[0], a = fa[1], i1 = Math.min(i0 + 1, NF - 1), n;
      var TA = T_FR[i0], TB = T_FR[i1], CA = C_FR[i0], CB = C_FR[i1];
      for (n = 0; n < NC; n++) { Tcur[n] = TA[n] + (TB[n] - TA[n]) * a; Ccur[n] = CA[n] + (CB[n] - CA[n]) * a; }
      cur.t = t; cur.i0 = i0; cur.a = a;
      cur.occ = lerp(FR.occ[i0], FR.occ[i1], a);
      cur.tim = lerp(FR.tim[i0], FR.tim[i1], a);
      cur.occMean = lerp(FR.occMean[i0], FR.occMean[i1], a);
      cur.coil = lerp(FR.coil[i0], FR.coil[i1], a);
      cur.doorHeat = lerp(FR.doorHeat[i0], FR.doorHeat[i1], a);
      cur.load = UNITS.map(function (_, u) { return lerp(FR.load[i0][u], FR.load[i1][u], a); });
      cur.supplyT = UNITS.map(function (_, u) { return lerp(FR.supplyT[i0][u], FR.supplyT[i1][u], a); });
      cur.open = DOORS.map(function (_, d) { return TRANSIENT && doorOpenAt(t, d); });
      cur.leaf = DOORS.map(function (_, d) { return TRANSIENT ? leafOpen(t, d) : 0; });
      cur.doorQ = DOORS.map(function (_, d) { return cur.open[d] ? doorQ(d, i0, i1) : 0; });
      fieldDirty = true;
    }
    setTime(0);

    // display-only train motion between stops (not a model input)
    var VMAX = 11;
    function trainSpeed(t) {
      if (!TRANSIENT || !STOPS.length) return 0;
      var lastEnd = -1e9, nextStart = 1e9;
      for (var n = 0; n < STOPS.length; n++) {
        var s = STOPS[n];
        if (t >= s.t && t < s.t + s.dwell) return 0;
        if (s.t + s.dwell <= t) lastEnd = Math.max(lastEnd, s.t + s.dwell);
        if (s.t > t) nextStart = Math.min(nextStart, s.t);
      }
      return VMAX * clamp(Math.min((t - lastEnd) / 25, (nextStart - t) / 25), 0, 1);
    }
    var S_DT = 0.5, S_N = TRANSIENT ? Math.ceil(T_END / S_DT) + 2 : 2;
    var sTab = new Float64Array(S_N);
    for (var sn = 1; sn < S_N; sn++) {
      sTab[sn] = sTab[sn - 1] + 0.5 * (trainSpeed((sn - 1) * S_DT) + trainSpeed(sn * S_DT)) * S_DT;
    }
    function travel(t) {
      var f = clamp(t / S_DT, 0, S_N - 1), n = Math.min(Math.floor(f), S_N - 2);
      return sTab[n] + (sTab[n + 1] - sTab[n]) * (f - n);
    }

    // ======================================================================
    // D. colours (sRGB stops interpolated in sRGB, converted to linear)
    // ======================================================================
    var AGE_STOPS = ['#ffffcc', '#c7e9b4', '#7fcdbb', '#41b6c4', '#2c7fb8', '#253494'];
    var ORIGIN_COL = ['#4cc9f0', '#c77dff', '#80ed99', '#ffd166'];
    var DOOR_COL = '#ff7b54', CABIN_COL = '#a3b1c6';
    var GROUP_COL = { C: '#f8fafc', V: '#c4b5fd', D: '#f472b6', S: '#2dd4bf', U: '#fbbf24',
                      SUP: '#60a5fa', OUT: '#94a3b8' };
    function srgbToLin(c) { return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4); }
    function parseHex(h) {
      var n = parseInt(h.slice(1), 16);
      return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
    }
    function linHex(h) { var c = parseHex(h); return [srgbToLin(c[0]), srgbToLin(c[1]), srgbToLin(c[2])]; }
    function makeLut(stops) {
      var s = stops.map(parseHex), lut = new Float32Array(256 * 3);
      for (var n = 0; n < 256; n++) {
        var f = n / 255 * (s.length - 1), i = Math.min(Math.floor(f), s.length - 2), a = f - i;
        for (var c = 0; c < 3; c++) lut[n * 3 + c] = srgbToLin(s[i][c] + (s[i + 1][c] - s[i][c]) * a);
      }
      return lut;
    }
    function lutTexture(lut) {
      var d = new Float32Array(256 * 4);
      for (var n = 0; n < 256; n++) {
        d[n * 4] = lut[n * 3]; d[n * 4 + 1] = lut[n * 3 + 1]; d[n * 4 + 2] = lut[n * 3 + 2]; d[n * 4 + 3] = 1;
      }
      var t = new THREE.DataTexture(d, 256, 1, THREE.RGBAFormat, THREE.FloatType);
      t.minFilter = t.magFilter = THREE.NearestFilter;
      t.needsUpdate = true;
      return t;
    }
    var LUT = { T: makeLut(P.colormaps.T), C: makeLut(P.colormaps.C), age: makeLut(AGE_STOPS) };
    var LUTTEX = { T: lutTexture(LUT.T), C: lutTexture(LUT.C), age: lutTexture(LUT.age) };
    var STOPS_HEX = { T: P.colormaps.T, C: P.colormaps.C, age: AGE_STOPS };
    function lutColour(name, v, lo, hi, out, o) {
      var s = clamp((v - lo) / (hi - lo || 1), 0, 1), n = Math.round(s * 255) * 3, lut = LUT[name];
      out[o] = lut[n]; out[o + 1] = lut[n + 1]; out[o + 2] = lut[n + 2];
    }

    var FIELD_INFO = {
      T: { label: 'Air temperature', unit: '°C', d: 1 },
      C: { label: 'CO₂', unit: 'ppm', d: 0 },
      age: { label: 'Age of supply air (doors closed)', unit: 's', d: 0 }
    };
    function fieldScale(name) {
      if (name === 'age') {
        var mx = 0;
        if (AGE) for (var n = 0; n < NC; n++) mx = Math.max(mx, AGE[n]);
        return state.scaleMode === 'fixed' && P.age ? [0, 3 * P.age.tauN] : [0, Math.max(1, mx * 1.1)];
      }
      var sc = P.scale[name];
      if (state.scaleMode === 'fixed') return sc.fixed.slice();
      var lo = sc.run[0], hi = sc.run[1];
      if (name === 'T' && meta.setpoint != null) {
        var h = Math.max(meta.setpoint - lo, hi - meta.setpoint, 1);
        return [meta.setpoint - h, meta.setpoint + h];      // white = setpoint
      }
      return [lo, hi];
    }
    function fieldArray(name) { return name === 'T' ? Tcur : (name === 'C' ? Ccur : AGE); }

    // ======================================================================
    // E. state
    // ======================================================================
    var state = {
      playing: TRANSIENT, speed: 10, slowDoors: true, airSpeed: 1,
      field: 'T', scaleMode: 'run', iso: true, cells: false,
      hSlice: true, hZ: 1.1, lSlice: false, lY: 0, tSlice: false,
      tX: X0 + NX * DX / 2, sliceOpacity: 0.92,
      particles: true, trails: true, pcolor: 'T', nTarget: flow.nTarget,
      passengers: true, paxStyle: 'ghost', paxColour: 'normal', sensors: true, arrows: true, gridLines: false,
      labels: true, shell: true, view: '3d', near: 'all', panelOpen: true
    };
    if (!AGE) state.field = 'T';

    // ======================================================================
    // F. renderer, scene, camera, lights
    // ======================================================================
    THREE.ColorManagement.legacyMode = false;
    var renderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true,
                                           powerPreference: 'high-performance' });
    } catch (e) { throw new Error('WebGL is not available in this browser'); }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.outputEncoding = THREE.sRGBEncoding;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.0;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.setClearColor(0x000000, 0);
    app.appendChild(renderer.domElement);
    var canvas = renderer.domElement;

    var scene = new THREE.Scene();
    scene.fog = new THREE.Fog(0x07090c, 70, 170);
    var camera = new THREE.PerspectiveCamera(38, 1, 0.03, 700);

    // model (x, y, z) -> three (x - L/2, z, -y)
    function V(x, y, z) { return new THREE.Vector3(x - HL, z, -y); }
    function setV(v, x, y, z) { return v.set(x - HL, z, -y); }

    scene.add(new THREE.HemisphereLight(0xdde8ff, 0x14171c, 0.85));
    var sunSide = meta.sunny === 'right' ? -1 : 1;
    var sun = new THREE.DirectionalLight(0xfff1dc, meta.solar > 0 ? 1.55 : 0.85);
    sun.position.copy(V(HL - 7, sunSide * 13, 24));
    sun.target.position.copy(V(HL, 0, 0));
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    var sc = sun.shadow.camera;
    sc.left = -HL - 6; sc.right = HL + 6; sc.top = HL + 6; sc.bottom = -HL - 6; sc.near = 1; sc.far = 90;
    sun.shadow.bias = -0.0004;
    scene.add(sun, sun.target);
    var cabinLight = new THREE.AmbientLight(0xfff6e8, 0);     // switched on in the inside view
    scene.add(cabinLight);
    var fill = new THREE.DirectionalLight(0xbcd2ff, 0.35);
    fill.position.copy(V(HL + 10, -sunSide * 12, 8));
    scene.add(fill);

    // ======================================================================
    // G. surroundings (decorative): ground, track, bogies, platforms
    // ======================================================================
    var RAIL_Z = -1.13;
    var deco = new THREE.Group();
    scene.add(deco);
    var ground = new THREE.Mesh(new THREE.PlaneGeometry(500, 500),
                                new THREE.MeshStandardMaterial({ color: 0x050608, roughness: 1 }));
    ground.rotation.x = -Math.PI / 2;
    ground.position.y = RAIL_Z - 0.52;
    ground.receiveShadow = true;
    ground.userData.stage = true;
    deco.add(ground);
    var ballast = new THREE.Mesh(new THREE.BoxGeometry(500, 0.3, 3.4),
                                 new THREE.MeshStandardMaterial({ color: 0x121418, roughness: 1 }));
    ballast.position.y = RAIL_Z - 0.40;
    ballast.receiveShadow = true;
    ballast.userData.stage = true;
    deco.add(ballast);
    var railMat = new THREE.MeshStandardMaterial({ color: 0x9aa3ad, metalness: 0.85, roughness: 0.32 });
    [-1, 1].forEach(function (s) {
      var r = new THREE.Mesh(new THREE.BoxGeometry(500, 0.15, 0.07), railMat);
      r.position.set(0, RAIL_Z - 0.075, s * (1.435 / 2 + 0.035));
      r.receiveShadow = true;
      r.userData.stage = true;
      deco.add(r);
    });
    var SLEEP_SP = 0.6, SLEEP_N = 300, SLEEP_SPAN = SLEEP_SP * SLEEP_N;
    var sleepers = new THREE.InstancedMesh(new THREE.BoxGeometry(0.24, 0.16, 2.6),
                                           new THREE.MeshStandardMaterial({ color: 0x2a2724, roughness: 0.95 }),
                                           SLEEP_N);
    sleepers.receiveShadow = true;
    sleepers.userData.stage = true;
    deco.add(sleepers);
    var _m4 = new THREE.Matrix4(), _q = new THREE.Quaternion(), _s3 = new THREE.Vector3(1, 1, 1);
    var _p3 = new THREE.Vector3(), _e = new THREE.Euler();
    function placeSleepers(s) {
      for (var n = 0; n < SLEEP_N; n++) {
        var x = (((n * SLEEP_SP - s) % SLEEP_SPAN) + SLEEP_SPAN) % SLEEP_SPAN - SLEEP_SPAN / 2;
        _m4.makeTranslation(x, RAIL_Z - 0.23, 0);
        sleepers.setMatrixAt(n, _m4);
      }
      sleepers.instanceMatrix.needsUpdate = true;
    }
    placeSleepers(0);

    var bogieMat = new THREE.MeshStandardMaterial({ color: 0x272c33, metalness: 0.5, roughness: 0.6 });
    var wheelMat = new THREE.MeshStandardMaterial({ color: 0x5b6169, metalness: 0.8, roughness: 0.35 });
    var wheels = [];
    [-1, 1].forEach(function (s) {
      var xb = HL + s * 0.365 * L;
      var frame = new THREE.Mesh(new THREE.BoxGeometry(2.9, 0.32, 2.1), bogieMat);
      frame.position.copy(V(xb, 0, RAIL_Z + 0.62));
      frame.castShadow = true;
      deco.add(frame);
      [-1.25, 1.25].forEach(function (dxw) {
        [-1, 1].forEach(function (sy) {
          var wh = new THREE.Mesh(new THREE.CylinderGeometry(0.46, 0.46, 0.12, 28), wheelMat);
          wh.rotation.x = Math.PI / 2;
          wh.position.copy(V(xb + dxw, sy * 0.75, RAIL_Z + 0.46));
          wh.castShadow = true;
          deco.add(wh);
          wheels.push(wh);
        });
      });
    });
    // underframe equipment boxes
    [[-0.12, 3.2, 0.55], [0.05, 2.4, 0.5], [0.2, 2.8, 0.45]].forEach(function (b) {
      var bx = new THREE.Mesh(new THREE.BoxGeometry(b[1], b[2], 1.7), bogieMat);
      bx.position.copy(V(HL + b[0] * L, 0, -0.30 - b[2] / 2));
      bx.castShadow = true;
      deco.add(bx);
    });

    // station platforms: one per stop and side, fixed to the track
    var platforms = [], stageOff = false;
    var platMat = new THREE.MeshStandardMaterial({ color: 0x1b1f25, roughness: 0.85 });
    var edgeMat = new THREE.MeshBasicMaterial({ color: 0xf2c94c });
    var colMat = new THREE.MeshStandardMaterial({ color: 0x4a525e, metalness: 0.5, roughness: 0.45 });
    STOPS.forEach(function (s, k) {
      var sides = s.side === 'both' ? ['left', 'right'] : [s.side];
      var g = new THREE.Group();
      sides.forEach(function (side) {
        var sy = side === 'left' ? 1 : -1, yEdge = geo.Wext / 2 + 0.1;
        var slab = new THREE.Mesh(new THREE.BoxGeometry(70, 1.0, 3.2), platMat);
        slab.position.set(0, -0.06 - 0.5, -sy * (yEdge + 1.6));
        slab.receiveShadow = true;
        g.add(slab);
        var line = new THREE.Mesh(new THREE.PlaneGeometry(70, 0.1), edgeMat);
        line.rotation.x = -Math.PI / 2;
        line.position.set(0, -0.059, -sy * (yEdge + 0.35));
        g.add(line);
        for (var c = -30; c <= 30; c += 10) {
          var col = new THREE.Mesh(new THREE.CylinderGeometry(0.12, 0.12, 3.2, 12), colMat);
          col.position.set(c, 1.54, -sy * (yEdge + 2.7));
          col.castShadow = true;
          g.add(col);
        }
      });
      g.userData = { s: travel(s.t), k: k, stage: true };
      g.visible = false;
      deco.add(g);
      platforms.push(g);
    });

    // ======================================================================
    // H. the coach: body shell, windows, doors, floor, ceiling, lining
    // ======================================================================
    var coach = new THREE.Group();
    scene.add(coach);
    var Z_BOT = -0.30, Z_CANT = IH + 0.18, Z_TOP = Math.max(geo.Hext - 0.30, Z_CANT + 0.12);
    var HW = geo.Wext / 2;
    function bodyProfile() {
      var pts = [], ch = 0.12, n = 28;
      pts.push([-HW + ch, Z_BOT], [HW - ch, Z_BOT], [HW, Z_BOT + ch], [HW, Z_CANT]);
      for (var i = 1; i < n; i++) {
        var yy = HW - 2 * HW * i / n, u = Math.abs(yy) / HW;
        pts.push([yy, Z_CANT + (Z_TOP - Z_CANT) * Math.sqrt(Math.max(0, 1 - Math.pow(u, 2.6)))]);
      }
      pts.push([-HW, Z_CANT], [-HW, Z_BOT + ch]);
      return pts;
    }
    var prof = bodyProfile();
    var shape = new THREE.Shape(prof.map(function (p) { return new THREE.Vector2(p[0], p[1]); }));
    var shellGeo = new THREE.ExtrudeGeometry(shape, { depth: L - 0.04, bevelEnabled: false, steps: 1 });
    shellGeo.rotateY(Math.PI / 2);
    shellGeo.translate(-HL + 0.02, 0, 0);
    var shellMat = new THREE.MeshStandardMaterial({ color: 0xe9eef5, metalness: 0.35, roughness: 0.35,
                                                    transparent: true, opacity: 0.14, side: THREE.DoubleSide,
                                                    depthWrite: false });
    var shellBase = 0.14;
    shellMat.onBeforeCompile = function (sh) {      // x-ray look: faces seen edge-on stay visible
      sh.fragmentShader = sh.fragmentShader.replace('#include <output_fragment>',
        'float fres = 1.0 - abs(dot(normalize(vViewPosition), normal));\n'
        + 'diffuseColor.a = clamp(diffuseColor.a * (0.3 + 2.6 * pow(fres, 2.2)), 0.0, 1.0);\n'
        + '#include <output_fragment>');
    };
    var shell = new THREE.Mesh(shellGeo, shellMat);
    shell.renderOrder = 6;
    coach.add(shell);
    var shellEdges = new THREE.LineSegments(new THREE.EdgesGeometry(shellGeo, 24),
      new THREE.LineBasicMaterial({ color: 0xd6e4f5, transparent: true, opacity: 0.5, depthWrite: false }));
    shellEdges.renderOrder = 7;
    coach.add(shellEdges);

    function roundedRect(w, h, r) {
      var s = new THREE.Shape(), x = -w / 2, y = -h / 2;
      r = Math.min(r, w / 2, h / 2);
      s.moveTo(x + r, y); s.lineTo(x + w - r, y); s.quadraticCurveTo(x + w, y, x + w, y + r);
      s.lineTo(x + w, y + h - r); s.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
      s.lineTo(x + r, y + h); s.quadraticCurveTo(x, y + h, x, y + h - r);
      s.lineTo(x, y + r); s.quadraticCurveTo(x, y, x + r, y);
      return s;
    }
    var glassMat = new THREE.MeshStandardMaterial({ color: 0x29435f, metalness: 0.6, roughness: 0.08,
                                                    transparent: true, opacity: 0.26, side: THREE.DoubleSide,
                                                    depthWrite: false });
    var frameMat = new THREE.LineBasicMaterial({ color: 0xbfd6ee, transparent: true, opacity: 0.75 });
    geo.windows.forEach(function (w) {
      var sy = w.side === 'left' ? 1 : -1;
      var sh = roundedRect(w.x1 - w.x0, w.z1 - w.z0, 0.09);
      var m = new THREE.Mesh(new THREE.ShapeGeometry(sh, 6), glassMat);
      m.position.copy(V((w.x0 + w.x1) / 2, sy * (HW + 0.004), (w.z0 + w.z1) / 2));
      m.rotation.y = sy > 0 ? Math.PI : 0;
      m.renderOrder = 5;
      coach.add(m);
      var ln = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(sh.getPoints(6)), frameMat);
      ln.position.copy(m.position); ln.rotation.copy(m.rotation);
      coach.add(ln);
    });

    // doors: frame + two sliding leaves each (leaf motion is for the eye; the model
    // treats the door as fully open for the whole dwell)
    var leafMat = new THREE.MeshStandardMaterial({ color: 0xc9d3df, metalness: 0.5, roughness: 0.3,
                                                   transparent: true, opacity: 0.55, side: THREE.DoubleSide,
                                                   depthWrite: false });
    var doorObjs = DOORS.map(function (d, n) {
      var sy = d.side === 'left' ? 1 : -1;
      var g = new THREE.Group();
      var pts = [V(d.x - d.width / 2, sy * (HW + 0.008), 0), V(d.x - d.width / 2, sy * (HW + 0.008), d.height),
                 V(d.x + d.width / 2, sy * (HW + 0.008), d.height), V(d.x + d.width / 2, sy * (HW + 0.008), 0)];
      var frm = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(pts),
                                   new THREE.LineBasicMaterial({ color: 0xf2a65a }));
      g.add(frm);
      var leaves = [-1, 1].map(function () {
        var lf = new THREE.Mesh(new THREE.PlaneGeometry(d.width / 2, d.height), leafMat);
        lf.renderOrder = 5;
        g.add(lf);
        return lf;
      });
      coach.add(g);
      return { g: g, frame: frm, leaves: leaves, sy: sy, d: d, n: n };
    });
    function placeDoors() {
      doorObjs.forEach(function (o, n) {
        var f = cur.leaf[n] || 0, d = o.d;
        o.leaves.forEach(function (lf, m) {
          var s = m === 0 ? -1 : 1;
          lf.position.copy(V(d.x + s * (d.width / 4 + f * d.width / 2), o.sy * (HW + 0.03), d.height / 2));
          lf.rotation.y = o.sy > 0 ? Math.PI : 0;
        });
        o.frame.material.color.set(cur.open[n] ? 0xff5a4e : 0xf2a65a);
      });
    }

    // floor (opaque), vestibule areas, ceiling, inside lining with window/door holes
    var floor = new THREE.Mesh(new THREE.PlaneGeometry(NX * DX, IW),
                               new THREE.MeshStandardMaterial({ color: 0x3b4453, roughness: 0.95 }));
    floor.rotation.x = -Math.PI / 2;
    floor.position.copy(V(X0 + NX * DX / 2, 0, -0.002));
    floor.receiveShadow = true;
    coach.add(floor);
    if (geo.vestibule > 0.05) {
      [X0 + geo.vestibule / 2, XI1 - geo.vestibule / 2].forEach(function (xv) {
        var v = new THREE.Mesh(new THREE.PlaneGeometry(geo.vestibule, IW),
                               new THREE.MeshStandardMaterial({ color: 0x4a5160, roughness: 0.95 }));
        v.rotation.x = -Math.PI / 2;
        v.position.copy(V(xv, 0, 0.0));
        v.receiveShadow = true;
        coach.add(v);
      });
    }
    var ceilMat = new THREE.MeshStandardMaterial({ color: 0xe6ebf2, roughness: 0.8, transparent: true,
                                                   opacity: 0.08, side: THREE.DoubleSide, depthWrite: false });
    var ceiling = new THREE.Mesh(new THREE.PlaneGeometry(NX * DX, IW), ceilMat);
    ceiling.rotation.x = Math.PI / 2;
    ceiling.position.copy(V(X0 + NX * DX / 2, 0, IH + 0.002));
    ceiling.renderOrder = 4;
    coach.add(ceiling);
    var liningMat = new THREE.MeshStandardMaterial({ color: 0xdfe5ec, roughness: 0.85, side: THREE.DoubleSide,
                                                     transparent: true, opacity: 0 });
    var lining = new THREE.Group();
    ['left', 'right'].forEach(function (side) {
      var sy = side === 'left' ? 1 : -1;
      var s = new THREE.Shape();
      s.moveTo(X0, 0); s.lineTo(XI1, 0); s.lineTo(XI1, IH); s.lineTo(X0, IH); s.lineTo(X0, 0);
      geo.windows.filter(function (w) { return w.side === side; }).forEach(function (w) {
        var hp = new THREE.Path();
        hp.moveTo(w.x0, w.z0); hp.lineTo(w.x0, w.z1); hp.lineTo(w.x1, w.z1); hp.lineTo(w.x1, w.z0);
        hp.lineTo(w.x0, w.z0);
        s.holes.push(hp);
      });
      DOORS.filter(function (d) { return d.side === side; }).forEach(function (d) {
        var hp = new THREE.Path(), a = Math.max(d.x - d.width / 2, X0 + 0.01), b = Math.min(d.x + d.width / 2, XI1 - 0.01);
        hp.moveTo(a, 0.01); hp.lineTo(a, Math.min(d.height, IH - 0.01)); hp.lineTo(b, Math.min(d.height, IH - 0.01));
        hp.lineTo(b, 0.01); hp.lineTo(a, 0.01);
        s.holes.push(hp);
      });
      var gm = new THREE.ShapeGeometry(s);
      // shape (x, z) -> three (x - L/2, z, -y_wall)
      gm.translate(-HL, 0, 0);
      var mesh = new THREE.Mesh(gm, liningMat);
      mesh.position.z = -sy * IW / 2;
      lining.add(mesh);
    });
    [X0, XI1].forEach(function (xe) {
      var e = new THREE.Mesh(new THREE.PlaneGeometry(IW, IH), liningMat);
      e.rotation.y = Math.PI / 2;
      e.position.copy(V(xe, 0, IH / 2));
      lining.add(e);
    });
    lining.visible = false;
    coach.add(lining);

    // model grid on the floor (the cells the model resolves)
    var gl = [];
    for (var gi = 0; gi <= NX; gi++) { gl.push(V(X0 + gi * DX, -IW / 2, 0.004), V(X0 + gi * DX, IW / 2, 0.004)); }
    [IW / 2, IW / 6, -IW / 6, -IW / 2].forEach(function (yy) { gl.push(V(X0, yy, 0.004), V(XI1, yy, 0.004)); });
    var gridLines = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(gl),
      new THREE.LineBasicMaterial({ color: 0x9fb4d0, transparent: true, opacity: 0.35 }));
    gridLines.visible = false;
    coach.add(gridLines);

    // ======================================================================
    // I. HVAC: roof units, outlets, return grilles (core/coach_geometry.py)
    // ======================================================================
    var unitMat = new THREE.MeshStandardMaterial({ color: 0xaab5c2, metalness: 0.65, roughness: 0.33,
                                                   transparent: true, opacity: 1 });
    var fanMat = new THREE.MeshStandardMaterial({ color: 0x1d232b, metalness: 0.3, roughness: 0.6,
                                                  transparent: true, opacity: 1 });
    var units3 = geo.units.map(function (u) {
      var g = new THREE.Group();
      var box = new THREE.Mesh(new THREE.BoxGeometry(u.length, 0.42, u.width), unitMat);
      box.position.copy(V(u.x, 0, Z_TOP + 0.21 - 0.12));
      box.castShadow = true;
      g.add(box);
      var fans = [-1, 1].map(function (s) {
        var fg = new THREE.Group();
        fg.position.copy(V(u.x + s * u.length / 4, 0, Z_TOP + 0.42 - 0.12 + 0.006));
        var disc = new THREE.Mesh(new THREE.CylinderGeometry(0.3, 0.3, 0.012, 32), fanMat);
        fg.add(disc);
        var blades = new THREE.Group();
        for (var b = 0; b < 5; b++) {
          var bl = new THREE.Mesh(new THREE.BoxGeometry(0.26, 0.01, 0.07), unitMat);
          bl.position.x = 0.13;
          var arm = new THREE.Group();
          arm.rotation.y = b * 2 * Math.PI / 5;
          arm.add(bl);
          blades.add(arm);
        }
        blades.position.y = 0.012;
        fg.add(blades);
        g.add(fg);
        return blades;
      });
      coach.add(g);
      return { g: g, box: box, fans: fans, u: u };
    });

    var slotMat = new THREE.MeshBasicMaterial({ color: 0x67e8f9 });
    var hv = new THREE.Group();
    coach.add(hv);
    function dotTexture() {
      var c = document.createElement('canvas');
      c.width = c.height = 32;
      var x = c.getContext('2d');
      x.fillStyle = 'rgba(103,232,249,0.10)'; x.fillRect(0, 0, 32, 32);
      x.fillStyle = 'rgba(103,232,249,0.9)';
      x.beginPath(); x.arc(16, 16, 4.5, 0, Math.PI * 2); x.fill();
      var t = new THREE.CanvasTexture(c);
      t.wrapS = t.wrapT = THREE.RepeatWrapping;
      t.encoding = THREE.sRGBEncoding;
      return t;
    }
    var dots = null;
    geo.outlets.forEach(function (o) {
      var len = o.x1 - o.x0;
      if (o.kind === 'perforated') {
        if (!dots) dots = dotTexture();
        var tex = dots.clone(); tex.needsUpdate = true;
        tex.repeat.set(len / 0.09, 0.7 * IW / 0.09);
        var p = new THREE.Mesh(new THREE.PlaneGeometry(len, 0.7 * IW),
                               new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthWrite: false,
                                                             side: THREE.DoubleSide }));
        p.rotation.x = Math.PI / 2;
        p.position.copy(V((o.x0 + o.x1) / 2, o.y, Math.min(o.z, IH) - 0.004));
        hv.add(p);
      } else if (o.kind === 'nozzle') {
        var n = new THREE.Mesh(new THREE.ConeGeometry(0.05, 0.12, 16), slotMat);
        n.rotation.x = Math.PI;
        n.position.copy(V((o.x0 + o.x1) / 2, o.y, o.z));
        hv.add(n);
      } else {
        var b = new THREE.Mesh(new THREE.BoxGeometry(Math.max(len - 0.04, 0.05), 0.02, 0.045), slotMat);
        b.position.copy(V((o.x0 + o.x1) / 2, o.y, o.z));
        hv.add(b);
      }
    });
    function grilleTexture() {
      var c = document.createElement('canvas');
      c.width = c.height = 64;
      var x = c.getContext('2d');
      x.fillStyle = '#20262e'; x.fillRect(0, 0, 64, 64);
      x.strokeStyle = '#f59e0b'; x.lineWidth = 3;
      for (var i = 6; i < 64; i += 8) { x.beginPath(); x.moveTo(4, i); x.lineTo(60, i); x.stroke(); }
      x.strokeRect(2, 2, 60, 60);
      var t = new THREE.CanvasTexture(c);
      t.encoding = THREE.sRGBEncoding;
      return t;
    }
    var grTex = grilleTexture();
    var RET_BY_CELL = {};
    flow.returns.forEach(function (r) {
      var a = Math.sqrt(r.area || 0.25);
      var m = new THREE.Mesh(new THREE.PlaneGeometry(a, a),
                             new THREE.MeshBasicMaterial({ map: grTex, side: THREE.DoubleSide }));
      m.rotation.x = Math.PI / 2;
      m.position.copy(V(r.x, r.y, Math.min(r.z, IH) - 0.003));
      hv.add(m);
      var c = r.cell, idx = (c[0] * 3 + c[1]) * 3 + c[2];
      RET_BY_CELL[idx] = r;
    });

    // ======================================================================
    // J. seats and passengers (positions from the coach layout; shapes decorative)
    // ======================================================================
    var SEATS = geo.seats, SPOTS = geo.standing, NSEAT = SEATS.length, NSLOT = NSEAT + SPOTS.length;
    var seatGroup = new THREE.Group();
    coach.add(seatGroup);
    var seatCol = geo.category === 'intercity' ? 0x35577f : 0x4d6886;
    var seatMat = new THREE.MeshStandardMaterial({ color: seatCol, roughness: 0.85 });
    var pans = new THREE.InstancedMesh(new THREE.BoxGeometry(0.46, 0.08, 0.46), seatMat, Math.max(NSEAT, 1));
    var backs = new THREE.InstancedMesh(new THREE.BoxGeometry(0.08, 0.64, 0.46), seatMat, Math.max(NSEAT, 1));
    pans.castShadow = backs.castShadow = true;
    pans.receiveShadow = backs.receiveShadow = true;
    var _mA = new THREE.Matrix4(), _mB = new THREE.Matrix4();
    function seatFrame(x, y, fx, fy) {          // base matrix: at the seat, local +X = facing
      _q.setFromAxisAngle(new THREE.Vector3(0, 1, 0), Math.atan2(fy, fx));
      _mA.compose(V(x, y, 0), _q, _s3);
      return _mA;
    }
    SEATS.forEach(function (s, n) {
      var base = seatFrame(s[0], s[1], s[2], s[3]).clone();
      pans.setMatrixAt(n, base.clone().multiply(_mB.makeTranslation(0, 0.46, 0)));
      var tilt = new THREE.Matrix4().makeRotationZ(0.1);
      backs.setMatrixAt(n, base.clone().multiply(_mB.makeTranslation(-0.25, 0.80, 0)).multiply(tilt));
    });
    if (!NSEAT) { pans.count = 0; backs.count = 0; }
    seatGroup.add(pans, backs);

    var PAL = ['#7d8fa8', '#8f7d9e', '#6f9a8d', '#a08f74', '#7c94b8', '#9a7f7f', '#7f9a7a', '#a58c9a'];
    var paxMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.75 });
    var headMat = new THREE.MeshStandardMaterial({ color: 0xd8c4a8, roughness: 0.7 });
    var limbMat = new THREE.MeshStandardMaterial({ color: 0x3d4757, roughness: 0.8 });
    function setPaxStyle(st) {                  // 'solid' or 'ghost' (see the air through them)
      [paxMat, headMat, limbMat].forEach(function (m) {
        m.transparent = st === 'ghost';
        m.opacity = st === 'ghost' ? 0.4 : 1;
        m.depthWrite = st !== 'ghost';
        m.needsUpdate = true;
      });
      [torsos, heads, limbs, legs].forEach(function (m) { m.castShadow = st !== 'ghost'; });
    }
    var NPAXMAX = Math.max(NSLOT, 1);
    var torsos = new THREE.InstancedMesh(new THREE.CapsuleGeometry(0.16, 0.34, 6, 14), paxMat, NPAXMAX);
    var heads = new THREE.InstancedMesh(new THREE.SphereGeometry(0.105, 18, 14), headMat, NPAXMAX);
    var limbs = new THREE.InstancedMesh(new THREE.CapsuleGeometry(0.068, 0.36, 4, 10), limbMat, NPAXMAX * 4);
    var legs = new THREE.InstancedMesh(new THREE.CapsuleGeometry(0.07, 0.68, 4, 10), limbMat, NPAXMAX * 2);
    [torsos, heads, limbs, legs].forEach(function (m) {
      m.castShadow = true;
      m.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      coach.add(m);
    });
    var ZERO = new THREE.Matrix4().makeScale(0, 0, 0);
    var _c = new THREE.Color();
    for (var pi = 0; pi < NPAXMAX; pi++) {
      _c.set(PAL[pi % PAL.length]);
      torsos.setColorAt(pi, _c);
    }
    // boarding order: seats in a fixed random order, then standing spots (nearest doors first)
    var rnd0 = mulberry32(99);
    var seatOrder = SEATS.map(function (_, n) { return n; });
    for (var so = seatOrder.length - 1; so > 0; so--) {
      var sw = Math.floor(rnd0() * (so + 1)), tmp = seatOrder[so];
      seatOrder[so] = seatOrder[sw]; seatOrder[sw] = tmp;
    }
    var spotHeading = SPOTS.map(function () { return rnd0() * Math.PI * 2; });
    var pax = [];
    for (var sl = 0; sl < NSLOT; sl++) {
      var seat = sl < NSEAT ? SEATS[seatOrder[sl]] : null, spot = seat ? null : SPOTS[sl - NSEAT];
      pax.push({ seat: seat, x: seat ? seat[0] : spot[0], y: seat ? seat[1] : spot[1],
                 head: seat ? Math.atan2(seat[3], seat[2]) : spotHeading[sl - NSEAT],
                 shown: false, walk: null, felt: null });
    }

    function nearestOpenDoor(x) {
      var best = -1, bd = 1e9;
      for (var d = 0; d < DOORS.length; d++) {
        if (!cur.open[d]) continue;
        var dd = Math.abs(DOORS[d].x - x);
        if (dd < bd) { bd = dd; best = d; }
      }
      return best;
    }
    function walkPath(p, d, inward) {
      var dr = DOORS[d], sy = dr.side === 'left' ? 1 : -1, pts = [];
      pts.push([dr.x, sy * (IW / 2 + 0.6)], [dr.x, sy * (IW / 2 - 0.35)]);
      if (p.seat) pts.push([dr.x, 0], [p.x, 0]);
      pts.push([p.x, p.y]);
      if (!inward) pts.reverse();
      var len = 0;
      for (var n = 1; n < pts.length; n++) len += Math.hypot(pts[n][0] - pts[n - 1][0], pts[n][1] - pts[n - 1][1]);
      return { pts: pts, len: len, s: 0, inward: inward };
    }
    function walkPoint(w) {
      var s = w.s, pts = w.pts;
      for (var n = 1; n < pts.length; n++) {
        var seg = Math.hypot(pts[n][0] - pts[n - 1][0], pts[n][1] - pts[n - 1][1]);
        if (s <= seg || n === pts.length - 1) {
          var f = seg > 0 ? clamp(s / seg, 0, 1) : 1;
          return [lerp(pts[n - 1][0], pts[n][0], f), lerp(pts[n - 1][1], pts[n][1], f),
                  Math.atan2(pts[n][1] - pts[n - 1][1], pts[n][0] - pts[n - 1][0])];
        }
        s -= seg;
      }
      var e = pts[pts.length - 1];
      return [e[0], e[1], 0];
    }
    var paxTarget = 0;
    function updatePassengers(dtT, jumped) {
      var n = clamp(Math.round(cur.occ * geo.design), 0, NSLOT);
      paxTarget = Math.round(cur.occ * geo.design);
      for (var k = 0; k < NSLOT; k++) {
        var p = pax[k], want = k < n;
        if (want && !p.shown) {
          var d = jumped ? -1 : nearestOpenDoor(p.x);
          p.walk = d >= 0 ? walkPath(p, d, true) : null;
          p.shown = true;
        } else if (!want && p.shown && !(p.walk && !p.walk.inward)) {
          var d2 = jumped ? -1 : nearestOpenDoor(p.x);
          if (d2 >= 0) p.walk = walkPath(p, d2, false);
          else { p.shown = false; p.walk = null; }
        }
        if (p.walk) {
          if (jumped) { if (!p.walk.inward) p.shown = false; p.walk = null; }
          else {
            p.walk.s += 1.1 * Math.max(dtT, 0);
            if (p.walk.s >= p.walk.len) {
              if (!p.walk.inward) p.shown = false;
              p.walk = null;
            }
          }
        }
        if (want && p.walk && !p.walk.inward) { p.walk = null; p.shown = true; }   // re-boarded
      }
      drawPassengers();
    }
    var _loc = new THREE.Matrix4(), _rot = new THREE.Matrix4(), _base = new THREE.Matrix4();
    var YAXIS = new THREE.Vector3(0, 1, 0);
    function put(mesh, idx, base, lx, ly, lz, rz) {
      _loc.makeTranslation(lx, ly, lz);
      if (rz) _loc.multiply(_rot.makeRotationZ(rz));
      mesh.setMatrixAt(idx, _mB.multiplyMatrices(base, _loc));
    }
    function drawPassengers() {
      var vis = state.passengers;
      for (var k = 0; k < NPAXMAX; k++) {
        var p = pax[k];
        if (!p || !p.shown || !vis) {
          torsos.setMatrixAt(k, ZERO); heads.setMatrixAt(k, ZERO);
          for (var a = 0; a < 4; a++) limbs.setMatrixAt(k * 4 + a, ZERO);
          legs.setMatrixAt(k * 2, ZERO); legs.setMatrixAt(k * 2 + 1, ZERO);
          continue;
        }
        var x = p.x, y = p.y, h = p.head, mode = p.seat ? 'seat' : 'stand', swing = 0;
        if (p.walk) {
          var wp = walkPoint(p.walk);
          x = wp[0]; y = wp[1]; h = wp[2]; mode = 'walk'; swing = Math.sin(p.walk.s * 5.2) * 0.38;
        }
        _q.setFromAxisAngle(YAXIS, h);
        _base.compose(setV(_p3, x, y, 0), _q, _s3);
        if (mode === 'seat') {
          put(torsos, k, _base, -0.06, 0.83, 0, 0.06);
          put(heads, k, _base, -0.09, 1.27, 0, 0);
          put(limbs, k * 4, _base, 0.19, 0.56, 0.1, -Math.PI / 2);
          put(limbs, k * 4 + 1, _base, 0.19, 0.56, -0.1, -Math.PI / 2);
          put(limbs, k * 4 + 2, _base, 0.44, 0.31, 0.1, 0.08);
          put(limbs, k * 4 + 3, _base, 0.44, 0.31, -0.1, 0.08);
          legs.setMatrixAt(k * 2, ZERO); legs.setMatrixAt(k * 2 + 1, ZERO);
        } else {
          put(torsos, k, _base, 0, 1.15, 0, 0);
          put(heads, k, _base, 0, 1.605, 0, 0);
          for (var b = 0; b < 2; b++) {
            var ang = (b === 0 ? 1 : -1) * swing;
            _loc.makeTranslation(0, 0.82, b === 0 ? 0.1 : -0.1);
            _loc.multiply(_rot.makeRotationZ(ang));
            _loc.multiply(_mA.makeTranslation(0, -0.41, 0));
            legs.setMatrixAt(k * 2 + b, _mB.multiplyMatrices(_base, _loc));
          }
          for (var a2 = 0; a2 < 4; a2++) limbs.setMatrixAt(k * 4 + a2, ZERO);
        }
      }
      [torsos, heads, limbs, legs].forEach(function (m) { m.instanceMatrix.needsUpdate = true; });
    }
    var _cc = [0, 0, 0];
    function colourPassengers() {
      for (var k = 0; k < NPAXMAX; k++) {
        var p = pax[k];
        if (!p) continue;
        if (state.paxColour === 'felt') {
          var hs = p.seat ? [0.1, 0.6, 1.1] : [0.1, 1.1, 1.7];      // ISO 7726 heights
          var tf = (sample(Tcur, p.x, p.y, hs[0]) + sample(Tcur, p.x, p.y, hs[1])
                    + sample(Tcur, p.x, p.y, hs[2])) / 3;
          p.felt = tf;
          var sc = fieldScale('T');
          lutColour('T', tf, sc[0], sc[1], _cc, 0);
          _c.setRGB(_cc[0], _cc[1], _cc[2]);
        } else {
          _c.set(PAL[k % PAL.length]);
        }
        torsos.setColorAt(k, _c);
      }
      if (torsos.instanceColor) torsos.instanceColor.needsUpdate = true;
    }
    colourPassengers();

    // ======================================================================
    // K. sensors (core/probes.py: UIC 553-1 / ISO 7726 positions)
    // ======================================================================
    var SENS = P.sensors || [];
    var sensMesh = new THREE.InstancedMesh(new THREE.SphereGeometry(0.045, 16, 12),
      new THREE.MeshStandardMaterial({ color: 0xffffff, emissive: 0x222222, roughness: 0.4 }), Math.max(SENS.length, 1));
    SENS.forEach(function (s, n) {
      _m4.makeTranslation(s.x - HL, s.z, -s.y);
      sensMesh.setMatrixAt(n, _m4);
      _c.set(GROUP_COL[s.group] || '#ffffff');
      sensMesh.setColorAt(n, _c);
    });
    if (!SENS.length) sensMesh.count = 0;
    coach.add(sensMesh);
    function sensorLabel(s) {
      if (s.group === 'C') return s.name.slice(0, -1);
      if (s.group === 'U') return 'U' + (/\d$/.test(s.name) ? s.name.slice(-1) : '');
      return s.name.split('-')[0];
    }
    function sensorReading(s) {
      if (!TRANSIENT) return s.series[0];
      var i1 = Math.min(cur.i0 + 1, s.series.length - 1);
      return lerp(s.series[cur.i0], s.series[i1], cur.a);
    }

    // ======================================================================
    // L. field slices (colour per pixel = core/cellfield.py rule, in the shader)
    // ======================================================================
    var fieldData = new Float32Array(NX * 9 * 4);
    var fieldTex = new THREE.DataTexture(fieldData, NX, 9, THREE.RGBAFormat, THREE.FloatType);
    fieldTex.minFilter = fieldTex.magFilter = THREE.NearestFilter;
    fieldTex.needsUpdate = true;
    function uploadField() {
      var A = fieldArray(state.field) || Tcur;
      for (var i = 0; i < NX; i++) for (var j = 0; j < 3; j++) for (var k = 0; k < 3; k++) {
        fieldData[((j * 3 + k) * NX + i) * 4] = A[(i * 3 + j) * 3 + k];
      }
      fieldTex.needsUpdate = true;
    }
    var sliceUniforms = {
      field: { value: fieldTex }, cmap: { value: LUTTEX.T },
      NX: { value: NX }, X0: { value: X0 }, DX: { value: DX }, W: { value: W }, HL: { value: HL },
      ZC: { value: new THREE.Vector3(ZC[0], ZC[1], ZC[2]) },
      ZE: { value: new THREE.Vector3(ZE[1], ZE[2], ZE[3]) },
      vmin: { value: 18 }, vmax: { value: 30 }, opacity: { value: state.sliceOpacity },
      cellMode: { value: 0 }, isoOn: { value: 1 }, isoStep: { value: 0.5 }, gridOn: { value: 0 }
    };
    var SLICE_VS = [
      '#include <clipping_planes_pars_vertex>',
      'uniform float HL;',
      'varying vec3 vM;',
      'void main() {',
      '  vec4 wp = modelMatrix * vec4(position, 1.0);',
      '  vM = vec3(wp.x + HL, -wp.z, wp.y);',
      '  vec4 mvPosition = viewMatrix * wp;',
      '  gl_Position = projectionMatrix * mvPosition;',
      '  #include <clipping_planes_vertex>',
      '}'].join('\n');
    var SLICE_FS = [
      '#include <clipping_planes_pars_fragment>',
      'uniform sampler2D field; uniform sampler2D cmap;',
      'uniform float NX, X0, DX, W, vmin, vmax, opacity, cellMode, isoOn, isoStep, gridOn;',
      'uniform vec3 ZC; uniform vec3 ZE;',
      'varying vec3 vM;',
      'float fetchv(float i, float r) { return texture2D(field, vec2((i + 0.5) / NX, (r + 0.5) / 9.0)).r; }',
      'float cellValue(vec3 p) {',
      '  float i = clamp(floor((p.x - X0) / DX), 0.0, NX - 1.0);',
      '  float j = clamp(floor((0.5 * W - p.y) / (W / 3.0)), 0.0, 2.0);',
      '  float k = p.z >= ZE.y ? 2.0 : (p.z >= ZE.x ? 1.0 : 0.0);',
      '  return fetchv(i, j * 3.0 + k);',
      '}',
      'float interpValue(vec3 p) {',
      '  float c0 = X0 + 0.5 * DX;',
      '  float vx = clamp(p.x, c0, c0 + (NX - 1.0) * DX);',
      '  float i1 = clamp(floor((vx - c0) / DX) + 1.0, 1.0, NX - 1.0);',
      '  float i0 = i1 - 1.0;',
      '  float fx = (vx - (c0 + i0 * DX)) / DX;',
      '  float w3 = W / 3.0;',
      '  float u = clamp(-p.y, -w3, w3);',
      '  float j0 = u >= 0.0 ? 1.0 : 0.0;',
      '  float fy = (u - (j0 - 1.0) * w3) / w3;',
      '  float vz = clamp(p.z, ZC.x, ZC.z);',
      '  float k0 = vz >= ZC.y ? 1.0 : 0.0;',
      '  float fz = k0 < 0.5 ? (vz - ZC.x) / (ZC.y - ZC.x) : (vz - ZC.y) / (ZC.z - ZC.y);',
      '  float v = 0.0;',
      '  for (int a = 0; a < 2; a++) { for (int b = 0; b < 2; b++) { for (int c = 0; c < 2; c++) {',
      '    float wa = a == 0 ? 1.0 - fx : fx; float wb = b == 0 ? 1.0 - fy : fy; float wc = c == 0 ? 1.0 - fz : fz;',
      '    v += wa * wb * wc * fetchv(i0 + float(a), (j0 + float(b)) * 3.0 + k0 + float(c));',
      '  } } }',
      '  return v;',
      '}',
      'void main() {',
      '  #include <clipping_planes_fragment>',
      '  float v = cellMode > 0.5 ? cellValue(vM) : interpValue(vM);',
      '  float s = clamp((v - vmin) / (vmax - vmin), 0.0, 1.0);',
      '  vec3 col = texture2D(cmap, vec2((floor(s * 255.0 + 0.5) + 0.5) / 256.0, 0.5)).rgb;',
      '  if (isoOn > 0.5) {',
      '    float q = v / isoStep; float fw = max(fwidth(q), 1e-4);',
      '    float d = abs(fract(q + 0.5) - 0.5);',
      '    col = mix(col, col * 0.35, 0.8 * (1.0 - smoothstep(0.0, 1.1 * fw, d)));',
      '  }',
      '  if (gridOn > 0.5) {',
      '    float gx = abs(fract((vM.x - X0) / DX + 0.5) - 0.5) * DX;',
      '    float gy = abs(fract((0.5 * W - vM.y) / (W / 3.0) + 0.5) - 0.5) * W / 3.0;',
      '    float gz = min(abs(vM.z - ZE.x), abs(vM.z - ZE.y));',
      '    float g = min(min(gx, gy), gz);',
      '    col = mix(col, vec3(0.05, 0.07, 0.1), 0.6 * (1.0 - smoothstep(0.004, 0.012, g)));',
      '  }',
      '  gl_FragColor = linearToOutputTexel(vec4(col, opacity));',
      '}'].join('\n');
    function sliceMaterial() {
      return new THREE.ShaderMaterial({
        uniforms: sliceUniforms, vertexShader: SLICE_VS, fragmentShader: SLICE_FS,
        side: THREE.DoubleSide, transparent: true, depthWrite: true, clipping: true,
        extensions: { derivatives: true }
      });
    }
    var hSlice = new THREE.Mesh(new THREE.PlaneGeometry(NX * DX, IW), sliceMaterial());
    hSlice.rotation.x = -Math.PI / 2;
    var lSlice = new THREE.Mesh(new THREE.PlaneGeometry(NX * DX, IH), sliceMaterial());
    var tSlice = new THREE.Mesh(new THREE.PlaneGeometry(IW, IH), sliceMaterial());
    tSlice.rotation.y = Math.PI / 2;
    [hSlice, lSlice, tSlice].forEach(function (m) { m.renderOrder = 2; coach.add(m); });
    function placeSlices() {
      hSlice.position.copy(V(X0 + NX * DX / 2, 0, state.hZ));
      lSlice.position.copy(V(X0 + NX * DX / 2, state.lY, IH / 2));
      tSlice.position.copy(V(state.tX, 0, IH / 2));
      hSlice.visible = state.hSlice;
      lSlice.visible = state.lSlice;
      tSlice.visible = state.tSlice;
    }
    function refreshSliceUniforms() {
      var sc = fieldScale(state.field);
      sliceUniforms.vmin.value = sc[0];
      sliceUniforms.vmax.value = sc[1];
      sliceUniforms.cmap.value = LUTTEX[state.field];
      sliceUniforms.cellMode.value = state.cells ? 1 : 0;
      sliceUniforms.gridOn.value = state.cells ? 1 : 0;
      sliceUniforms.isoOn.value = state.iso ? 1 : 0;
      var span = sc[1] - sc[0];
      sliceUniforms.isoStep.value = state.field === 'T' ? (span > 10 ? 1 : 0.5)
        : (state.field === 'C' ? (span > 1000 ? 200 : 50) : (span > 120 ? 20 : 5));
      sliceUniforms.opacity.value = state.sliceOpacity;
      [hSlice, lSlice, tSlice].forEach(function (m) { m.material.depthWrite = state.sliceOpacity > 0.97; });
    }

    // ======================================================================
    // M. air particles (port of core/tracers.py)
    // ======================================================================
    var FREE = 0, JET = 1, DOORJET = 2, EXRET = 3, EXDOOR = 4, EXOUT = 5, FADE = 6, DEAD = 7;
    var rand = mulberry32(12345), gSpare = null;
    function gauss() {
      if (gSpare !== null) { var s = gSpare; gSpare = null; return s; }
      var u = 0;
      while (u <= 1e-12) u = rand();
      var v = rand(), r = Math.sqrt(-2 * Math.log(u));
      gSpare = r * Math.sin(2 * Math.PI * v);
      return r * Math.cos(2 * Math.PI * v);
    }
    var JETS = flow.jets.map(function (j) {
      var tot = 0, cum = [];
      j.cols.forEach(function (c) { tot += c[1]; cum.push(tot); });
      return { kind: j.kind, unit: Math.max(0, UNITS.indexOf(j.unit)), x0: j.x0, x1: j.x1, y: j.y, z: j.z,
               m: j.m, cols: j.cols.map(function (c) { return c[0]; }), cum: cum.map(function (c) { return c / tot; }),
               v: flow.jetSpeed[j.kind] || 1.0 };
    });
    var reachTot = flow.reach[0] + flow.reach[1] + flow.reach[2];
    var REACH_CUM = [flow.reach[0] / reachTot, (flow.reach[0] + flow.reach[1]) / reachTot, 1];
    var DOORCELLS = (flow.doorCells || []).map(function (cells) {
      var tot = 0, cum = [];
      cells.forEach(function (c) { tot += c[1]; cum.push(tot); });
      return { cells: cells.map(function (c) { return c[0]; }), w: cells.map(function (c) { return c[1]; }),
               cum: cum.map(function (c) { return c / tot; }) };
    });
    function pick(cum) {
      var r = rand();
      for (var n = 0; n < cum.length; n++) if (r < cum[n]) return n;
      return cum.length - 1;
    }

    var CAP = Math.ceil(Math.max(state.nTarget, 8000) * 2.2) + 4000;
    var TK = 9;                                  // trail points kept (+ the current position)
    var TRAIL_DT = 0.2;                          // s of air motion between trail points
    var tp = new Float64Array(CAP * 3), tu = new Float64Array(CAP * 3), tt = new Float64Array(CAP * 3);
    var tmode = new Uint8Array(CAP), tv = new Float32Array(CAP), ttag = new Float32Array(CAP);
    var tage = new Float32Array(CAP), torig = new Int16Array(CAP), tlife = new Float32Array(CAP);
    var trail = new Float32Array(CAP * TK * 3);
    var NP = 0, DM = 1, jetAcc = new Float64Array(JETS.length), doorAcc = new Float64Array(DOORS.length);
    var trailHead = 0, trailClock = 0;
    var doorRate = new Float64Array(NC), doorRateKey = '';

    function trailReset(p) {
      var x = tp[p * 3] - HL, y = tp[p * 3 + 2], z = -tp[p * 3 + 1], b = p * TK * 3;
      for (var s = 0; s < TK; s++) { trail[b + s * 3] = x; trail[b + s * 3 + 1] = y; trail[b + s * 3 + 2] = z; }
    }
    function addParticle(x, y, z, mode, origin, tag, age) {
      if (NP >= CAP) return -1;
      var p = NP++;
      tp[p * 3] = x; tp[p * 3 + 1] = y; tp[p * 3 + 2] = z;
      tu[p * 3] = tu[p * 3 + 1] = tu[p * 3 + 2] = 0;
      tmode[p] = mode; torig[p] = origin; ttag[p] = tag; tage[p] = age; tlife[p] = 0; tv[p] = 0;
      trailReset(p);
      return p;
    }
    function copyParticle(a, b) {             // b <- a
      for (var c = 0; c < 3; c++) {
        tp[b * 3 + c] = tp[a * 3 + c]; tu[b * 3 + c] = tu[a * 3 + c]; tt[b * 3 + c] = tt[a * 3 + c];
      }
      tmode[b] = tmode[a]; tv[b] = tv[a]; ttag[b] = ttag[a]; tage[b] = tage[a]; torig[b] = torig[a];
      tlife[b] = tlife[a];
      trail.copyWithin(b * TK * 3, a * TK * 3, (a + 1) * TK * 3);
    }
    function sigmaAt(x, y, z, a) { return Math.sqrt(Math.max(diffAxis(x, y, z, a) / TL, S2MIN)); }

    function initParticles(n) {
      NP = 0;
      DM = flow.totalMass / n;
      jetAcc.fill(0); doorAcc.fill(0);
      var cum = new Float64Array(NC), tot = 0;
      for (var c = 0; c < NC; c++) { tot += MASS[c]; cum[c] = tot; }
      for (var q = 0; q < n; q++) {
        var r = rand() * tot, lo = 0, hi = NC - 1;
        while (lo < hi) { var mid = (lo + hi) >> 1; if (cum[mid] < r) lo = mid + 1; else hi = mid; }
        var i = Math.floor(lo / 9), j = Math.floor(lo / 3) % 3, k = lo % 3;
        var x = X0 + (i + rand()) * DX, y = W / 2 - (j + rand()) * CW, z = ZE[k] + rand() * (ZE[k + 1] - ZE[k]);
        var p = addParticle(x, y, z, FREE, -1, sample(Tcur, x, y, z), AGE ? AGE[lo] : 0);
        for (var a = 0; a < 3; a++) tu[p * 3 + a] = sigmaAt(x, y, z, a) * gauss();
      }
    }

    function spawnJets(dt) {
      for (var n = 0; n < JETS.length; n++) {
        var jt = JETS[n];
        jetAcc[n] += jt.m * dt / DM;
        var k = Math.floor(jetAcc[n]);
        jetAcc[n] -= k;
        for (var q = 0; q < k; q++) {
          var x = jt.x0 + rand() * (jt.x1 - jt.x0);
          var y0 = jt.kind === 'perforated' ? (rand() - 0.5) * 0.7 * W : jt.y;
          var col = jt.cols[pick(jt.cum)];
          var layer = [2, 1, 0][pick(REACH_CUM)];
          var zt = ZE[layer] + rand() * (Math.min(ZE[layer + 1], jt.z) - ZE[layer]);
          var yt = W / 2 - (col + rand()) * CW;
          var p = addParticle(x, y0, jt.z, JET, jt.unit, cur.supplyT[jt.unit], 0);
          if (p < 0) return;
          tt[p * 3] = x; tt[p * 3 + 1] = yt; tt[p * 3 + 2] = zt; tv[p] = jt.v;
        }
      }
    }
    function updateDoorRates() {
      var key = cur.doorQ.join(',');
      if (key === doorRateKey) return;
      doorRateKey = key;
      doorRate.fill(0);
      for (var d = 0; d < DOORCELLS.length; d++) {
        var Q = cur.doorQ[d];
        if (!(Q > 0)) continue;
        var dc = DOORCELLS[d];
        for (var n = 0; n < dc.cells.length; n++) doorRate[dc.cells[n]] += RHO * Q * dc.w[n];
      }
    }
    function doorUpper() { return meta.T_out >= cur.occMean; }
    function spawnDoors(dt) {
      for (var d = 0; d < DOORCELLS.length; d++) {
        var Q = cur.doorQ[d];
        if (!(Q > 0)) continue;
        doorAcc[d] += RHO * Q * dt / DM;
        var k = Math.floor(doorAcc[d]);
        doorAcc[d] -= k;
        var dr = DOORS[d], up = doorUpper(), zlo = up ? dr.height / 2 : 0;
        for (var q = 0; q < k; q++) {
          var c = DOORCELLS[d].cells[pick(DOORCELLS[d].cum)];
          var i = Math.floor(c / 9), j = Math.floor(c / 3) % 3, kk = c % 3;
          var x = dr.x + (rand() - 0.5) * dr.width, y = dr.side === 'left' ? W / 2 : -W / 2;
          var z = zlo + rand() * dr.height / 2;
          var p = addParticle(x, y, z, DOORJET, 1000 + d, meta.T_out, 0);
          if (p < 0) return;
          tt[p * 3] = X0 + (i + rand()) * DX;
          tt[p * 3 + 1] = W / 2 - (j + rand()) * CW;
          tt[p * 3 + 2] = ZE[kk] + rand() * (ZE[kk + 1] - ZE[kk]);
          tv[p] = Q / (dr.width * dr.height / 2);
        }
      }
    }
    function startExit(p, c) {
      // a parcel the model removes: by a door, a return grille, or leakage (chosen by rates)
      var r = rand() * (SINK[c] + doorRate[c]);
      if (r < doorRate[c]) {
        var best = -1, bw = -1;
        for (var d = 0; d < DOORCELLS.length; d++) {
          if (!(cur.doorQ[d] > 0)) continue;
          var ix = DOORCELLS[d].cells.indexOf(c);
          if (ix >= 0 && DOORCELLS[d].w[ix] > bw) { bw = DOORCELLS[d].w[ix]; best = d; }
        }
        if (best >= 0) {
          var dr = DOORS[best], up = doorUpper();
          tmode[p] = EXDOOR;
          tt[p * 3] = dr.x + (rand() - 0.5) * dr.width * 0.9;
          tt[p * 3 + 1] = dr.side === 'left' ? W / 2 : -W / 2;
          tt[p * 3 + 2] = (up ? 0 : dr.height / 2) + rand() * dr.height / 2;
          tv[p] = Math.max(0.35, cur.doorQ[best] / (dr.width * dr.height / 2));
          tlife[p] = best;
          return;
        }
      } else if (r < doorRate[c] + RETA[c] && RET_BY_CELL[c]) {
        var g = RET_BY_CELL[c], a = Math.sqrt(g.area || 0.25) * 0.8;
        tmode[p] = EXRET;
        tt[p * 3] = g.x + (rand() - 0.5) * a; tt[p * 3 + 1] = g.y + (rand() - 0.5) * a; tt[p * 3 + 2] = IH;
        tv[p] = 1.3;
        return;
      }
      tmode[p] = FADE;
      tlife[p] = 0;
    }
    function flyTo(p, dt) {                      // straight flight; true on arrival
      var dx = tt[p * 3] - tp[p * 3], dy = tt[p * 3 + 1] - tp[p * 3 + 1], dz = tt[p * 3 + 2] - tp[p * 3 + 2];
      var dist = Math.sqrt(dx * dx + dy * dy + dz * dz), stp = tv[p] * dt;
      if (dist <= stp) { tp[p * 3] += dx; tp[p * 3 + 1] += dy; tp[p * 3 + 2] += dz; return true; }
      var f = stp / Math.max(dist, 1e-12);
      tp[p * 3] += dx * f; tp[p * 3 + 1] += dy * f; tp[p * 3 + 2] += dz * f;
      return false;
    }
    var LO = [X0, -W / 2, 0], HI = [XI1, W / 2, H], _v = [0, 0, 0], _s2 = [0, 0, 0], _ds = [0, 0, 0];
    function stepFree(p, dt) {
      var x = tp[p * 3], y = tp[p * 3 + 1], z = tp[p * 3 + 2], a, hh = 0.05;
      locate(x, y, z);
      for (a = 0; a < 3; a++) _s2[a] = Math.max(trilin(DA, 3, a) / TL, S2MIN);
      _ds[0] = (diffAxis(x + hh, y, z, 0) - diffAxis(x - hh, y, z, 0)) / (2 * hh * TL);
      _ds[1] = (diffAxis(x, y + hh, z, 1) - diffAxis(x, y - hh, z, 1)) / (2 * hh * TL);
      _ds[2] = (diffAxis(x, y, z + hh, 2) - diffAxis(x, y, z - hh, 2)) / (2 * hh * TL);
      velocity(x, y, z, _v);
      var sq = Math.sqrt(dt / TL);
      for (a = 0; a < 3; a++) {
        var u = tu[p * 3 + a], s2 = _s2[a];
        u = u + (-u / TL + 0.5 * (1 + u * u / s2) * _ds[a]) * dt + Math.sqrt(2 * s2) * sq * gauss();
        var cap = UPMAX * Math.sqrt(s2);
        if (!(u === u)) u = 0;
        u = u < -cap ? -cap : (u > cap ? cap : u);
        var np = tp[p * 3 + a] + (_v[a] + u) * dt;
        if (np < LO[a]) { np = 2 * LO[a] - np; u = -u; }
        else if (np > HI[a]) { np = 2 * HI[a] - np; u = -u; }
        tp[p * 3 + a] = np < LO[a] ? LO[a] : (np > HI[a] ? HI[a] : np);
        tu[p * 3 + a] = u;
      }
    }
    function tracerStep(dt) {
      spawnJets(dt);
      updateDoorRates();
      spawnDoors(dt);
      var n0 = NP;
      for (var p = 0; p < n0; p++) {
        var m = tmode[p];
        tage[p] += dt;
        if (m === FREE) {
          stepFree(p, dt);
          var c = cellOf(tp[p * 3], tp[p * 3 + 1], tp[p * 3 + 2]);
          var lam = (SINK[c] + doorRate[c]) / MASS[c];
          if (rand() < 1 - Math.exp(-lam * dt)) startExit(p, c);
        } else if (m === JET || m === DOORJET) {
          if (flyTo(p, dt)) {
            tmode[p] = FREE;
            var x = tp[p * 3], y = tp[p * 3 + 1], z = tp[p * 3 + 2];
            for (var a = 0; a < 3; a++) tu[p * 3 + a] = sigmaAt(x, y, z, a) * gauss();
          }
        } else if (m === EXRET) {
          if (flyTo(p, dt)) tmode[p] = DEAD;
        } else if (m === EXDOOR) {
          if (flyTo(p, dt)) {
            var d = tlife[p] | 0, sy = DOORS[d] && DOORS[d].side === 'left' ? 1 : -1;
            tmode[p] = EXOUT;
            tt[p * 3 + 1] = tp[p * 3 + 1] + sy * 0.9;
            tt[p * 3] = tp[p * 3] + (rand() - 0.5) * 0.4;
            tt[p * 3 + 2] = Math.max(0, tp[p * 3 + 2] + (doorUpper() ? -0.25 : 0.25));
            tlife[p] = 0;
          }
        } else if (m === EXOUT) {
          tlife[p] += dt;
          if (flyTo(p, dt) || tlife[p] > 2.5) tmode[p] = DEAD;
        } else if (m === FADE) {
          tlife[p] += dt;
          if (tlife[p] > 0.7) tmode[p] = DEAD;
        }
      }
      // remove the dead (swap with the last)
      for (var q = 0; q < NP; q++) {
        while (q < NP && tmode[q] === DEAD) {
          NP--;
          if (q < NP) copyParticle(NP, q);
        }
      }
    }
    function relaxTags(dt) {                     // display: a parcel's temperature mixes in 3 s
      var f = 1 - Math.exp(-dt / 3);
      for (var p = 0; p < NP; p++) {
        if (tmode[p] !== FREE) continue;
        ttag[p] += (sample(Tcur, tp[p * 3], tp[p * 3 + 1], tp[p * 3 + 2]) - ttag[p]) * f;
      }
    }
    function counts() {                          // free particles per cell, as Tracers.counts
      var out = new Float64Array(NC);
      for (var p = 0; p < NP; p++) if (tmode[p] === FREE) out[cellOf(tp[p * 3], tp[p * 3 + 1], tp[p * 3 + 2])] += 1;
      return out;
    }

    // drawing: points + trails, colours from a small texture indexed by particle
    var TEXW = 256, TEXH = Math.ceil(CAP / TEXW);
    var pcol = new Float32Array(TEXW * TEXH * 4);
    var pcolTex = new THREE.DataTexture(pcol, TEXW, TEXH, THREE.RGBAFormat, THREE.FloatType);
    pcolTex.minFilter = pcolTex.magFilter = THREE.NearestFilter;
    var ptPos = new Float32Array(CAP * 3), ptId = new Float32Array(CAP);
    for (var pid = 0; pid < CAP; pid++) ptId[pid] = pid;
    var ptGeo = new THREE.BufferGeometry();
    ptGeo.setAttribute('position', new THREE.BufferAttribute(ptPos, 3).setUsage(THREE.DynamicDrawUsage));
    ptGeo.setAttribute('aPid', new THREE.BufferAttribute(ptId, 1));
    ptGeo.boundingSphere = new THREE.Sphere(new THREE.Vector3(), L);
    var ptUniforms = { colTex: { value: pcolTex }, texSize: { value: new THREE.Vector2(TEXW, TEXH) },
                       size: { value: 0.042 }, scale: { value: 500 } };
    var PT_VS = [
      'uniform sampler2D colTex; uniform vec2 texSize; uniform float size; uniform float scale;',
      'attribute float aPid; varying vec4 vCol;',
      'void main() {',
      '  vec2 uv = vec2((mod(aPid, texSize.x) + 0.5) / texSize.x, (floor(aPid / texSize.x) + 0.5) / texSize.y);',
      '  vCol = texture2D(colTex, uv);',
      '  vec4 mv = modelViewMatrix * vec4(position, 1.0);',
      '  float jet = step(1.5, vCol.a); vCol.a -= 2.0 * jet;',
      '  gl_PointSize = vCol.a < 0.01 ? 0.0 : clamp((1.0 + 0.45 * jet) * size * scale / -mv.z, 1.6, 11.0 + 5.0 * jet);',
      '  gl_Position = projectionMatrix * mv;',
      '}'].join('\n');
    var PT_FS = [
      'varying vec4 vCol;',
      'void main() {',
      '  vec2 c = gl_PointCoord - 0.5; float r = dot(c, c) * 4.0;',
      '  if (r > 1.0 || vCol.a < 0.01) discard;',
      '  float a = vCol.a * (1.0 - smoothstep(0.82, 1.0, r));',
      '  float rim = smoothstep(0.38, 0.62, r);',
      '  gl_FragColor = linearToOutputTexel(vec4(mix(vCol.rgb, vCol.rgb * 0.25, rim * 0.6), a));',
      '}'].join('\n');
    var points = new THREE.Points(ptGeo, new THREE.ShaderMaterial({
      uniforms: ptUniforms, vertexShader: PT_VS, fragmentShader: PT_FS, transparent: true, depthWrite: false }));
    points.renderOrder = 3;
    points.frustumCulled = false;
    coach.add(points);

    var NSEG = TK;                               // segments per particle (TK stored + current)
    var trPos = new Float32Array(CAP * NSEG * 2 * 3), trId = new Float32Array(CAP * NSEG * 2);
    var trT = new Float32Array(CAP * NSEG * 2);
    for (var tq = 0; tq < CAP; tq++) {
      for (var ts = 0; ts < NSEG; ts++) {
        var vb = (tq * NSEG + ts) * 2;
        trId[vb] = trId[vb + 1] = tq;
        trT[vb] = ts / NSEG; trT[vb + 1] = (ts + 1) / NSEG;
      }
    }
    var trGeo = new THREE.BufferGeometry();
    trGeo.setAttribute('position', new THREE.BufferAttribute(trPos, 3).setUsage(THREE.DynamicDrawUsage));
    trGeo.setAttribute('aPid', new THREE.BufferAttribute(trId, 1));
    trGeo.setAttribute('aT', new THREE.BufferAttribute(trT, 1));
    trGeo.boundingSphere = new THREE.Sphere(new THREE.Vector3(), L);
    var TR_VS = [
      'uniform sampler2D colTex; uniform vec2 texSize;',
      'attribute float aPid; attribute float aT; varying vec4 vCol;',
      'void main() {',
      '  vec2 uv = vec2((mod(aPid, texSize.x) + 0.5) / texSize.x, (floor(aPid / texSize.x) + 0.5) / texSize.y);',
      '  vec4 c = texture2D(colTex, uv);',
      '  float a = c.a > 1.5 ? c.a - 2.0 : c.a;',
      '  vCol = vec4(c.rgb, a * aT * 0.7);',
      '  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);',
      '}'].join('\n');
    var TR_FS = [
      'varying vec4 vCol;',
      'void main() { if (vCol.a < 0.005) discard; gl_FragColor = linearToOutputTexel(vCol); }'].join('\n');
    var trails = new THREE.LineSegments(trGeo, new THREE.ShaderMaterial({
      uniforms: ptUniforms, vertexShader: TR_VS, fragmentShader: TR_FS, transparent: true, depthWrite: false }));
    trails.renderOrder = 3;
    trails.frustumCulled = false;
    coach.add(trails);

    var ORIGIN_LIN = ORIGIN_COL.map(linHex), DOOR_LIN = linHex(DOOR_COL), CABIN_LIN = linHex(CABIN_COL);
    function tickTrails(dtAir) {
      trailClock += dtAir;
      if (trailClock < TRAIL_DT) return;
      trailClock = 0;
      trailHead = (trailHead + 1) % TK;
      for (var p = 0; p < NP; p++) {
        var b = (p * TK + trailHead) * 3;
        trail[b] = tp[p * 3] - HL; trail[b + 1] = tp[p * 3 + 2]; trail[b + 2] = -tp[p * 3 + 1];
      }
    }
    function drawParticles() {
      var tsc = fieldScale('T'), asc = fieldScale('age'), show = state.particles;
      var nearX = state.near === 'x', nearY = state.near === 'y';
      for (var p = 0; p < NP; p++) {
        var x = tp[p * 3], y = tp[p * 3 + 1], z = tp[p * 3 + 2], m = tmode[p], o = p * 4;
        ptPos[p * 3] = x - HL; ptPos[p * 3 + 1] = z; ptPos[p * 3 + 2] = -y;
        var alpha = 0.92;
        if (m === FADE) alpha = 0.92 * (1 - tlife[p] / 0.7);
        else if (m === EXOUT) alpha = 0.92 * Math.max(0, 1 - tlife[p] / 2.5);
        if (nearX && Math.abs(x - state.tX) > 0.45) alpha = 0;
        if (nearY && Math.abs(y - state.lY) > 0.3) alpha = 0;
        if (!show) alpha = 0;
        if (state.pcolor === 'T') lutColour('T', ttag[p], tsc[0], tsc[1], pcol, o);
        else if (state.pcolor === 'age') lutColour('age', tage[p], asc[0], asc[1], pcol, o);
        else {
          var c = torig[p] >= 1000 ? DOOR_LIN : (torig[p] < 0 ? CABIN_LIN : ORIGIN_LIN[torig[p] % ORIGIN_LIN.length]);
          pcol[o] = c[0]; pcol[o + 1] = c[1]; pcol[o + 2] = c[2];
        }
        pcol[o + 3] = alpha > 0 && (m === JET || m === DOORJET) ? alpha + 2 : alpha;
      }
      pcolTex.needsUpdate = true;
      ptGeo.attributes.position.needsUpdate = true;
      ptGeo.setDrawRange(0, NP);
      trails.visible = show && state.trails;
      if (trails.visible) {
        for (var q = 0; q < NP; q++) {
          var base = q * NSEG * 2 * 3, tb = q * TK * 3;
          for (var s = 0; s < TK; s++) {
            var a1 = (trailHead + 1 + s) % TK, a2 = (trailHead + 2 + s) % TK;
            var v0 = base + s * 6;
            trPos[v0] = trail[tb + a1 * 3]; trPos[v0 + 1] = trail[tb + a1 * 3 + 1]; trPos[v0 + 2] = trail[tb + a1 * 3 + 2];
            if (s < TK - 1) {
              trPos[v0 + 3] = trail[tb + a2 * 3]; trPos[v0 + 4] = trail[tb + a2 * 3 + 1]; trPos[v0 + 5] = trail[tb + a2 * 3 + 2];
            } else {
              trPos[v0 + 3] = ptPos[q * 3]; trPos[v0 + 4] = ptPos[q * 3 + 1]; trPos[v0 + 5] = ptPos[q * 3 + 2];
            }
          }
        }
        trGeo.attributes.position.needsUpdate = true;
        trGeo.setDrawRange(0, NP * NSEG * 2);
      }
    }

    // door exchange arrows (Brown & Solvason: in one half of the opening, out the other)
    var arrows = DOORS.map(function () {
      var a = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(), 1, 0xff6b4a, 0.22, 0.16);
      var b = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(), 1, 0x4aa8ff, 0.22, 0.16);
      a.visible = b.visible = false;
      coach.add(a, b);
      return [a, b];
    });
    var _dir = new THREE.Vector3();
    function placeArrows() {
      var up = doorUpper(), tsc = fieldScale('T');
      DOORS.forEach(function (d, n) {
        var Q = cur.doorQ[n], on = state.arrows && Q > 0;
        arrows[n][0].visible = arrows[n][1].visible = on;
        if (!on) return;
        var sy = d.side === 'left' ? 1 : -1, len = 0.35 + 1.6 * Q;
        var zin = up ? 0.75 * d.height : 0.25 * d.height, zout = up ? 0.25 * d.height : 0.75 * d.height;
        _dir.set(0, 0, sy);                       // inward: toward -sy*(-z) ... model -y*sy
        arrows[n][0].position.copy(V(d.x, sy * (HW + len * 0.85), zin));
        arrows[n][0].setDirection(_dir.set(0, 0, sy).normalize());
        arrows[n][0].setLength(len, 0.22, 0.16);
        arrows[n][1].position.copy(V(d.x, sy * (IW / 2 - 0.2), zout));
        arrows[n][1].setDirection(_dir.set(0, 0, -sy).normalize());
        arrows[n][1].setLength(len, 0.22, 0.16);
        lutColour('T', meta.T_out, tsc[0], tsc[1], _cc, 0);
        arrows[n][0].setColor(_c.setRGB(_cc[0], _cc[1], _cc[2]));
        lutColour('T', cur.occMean, tsc[0], tsc[1], _cc, 0);
        arrows[n][1].setColor(_c.setRGB(_cc[0], _cc[1], _cc[2]));
      });
    }

    // ======================================================================
    // N. camera control (orbit, and look-around inside)
    // ======================================================================
    var ctl = { target: V(HL, 0, IH / 2), r: L, theta: 0.6, phi: 1.05, fps: false,
                yaw: 0, pitch: 0, eye: new THREE.Vector3(), anim: null };
    function applyCamera() {
      if (ctl.fps) {
        camera.position.copy(ctl.eye);
        var dir = new THREE.Vector3(Math.cos(ctl.pitch) * Math.cos(ctl.yaw), Math.sin(ctl.pitch),
                                    -Math.cos(ctl.pitch) * Math.sin(ctl.yaw));
        camera.lookAt(_p3.copy(ctl.eye).add(dir));
      } else {
        var sp = Math.sin(ctl.phi);
        camera.position.set(ctl.target.x + ctl.r * sp * Math.sin(ctl.theta), ctl.target.y + ctl.r * Math.cos(ctl.phi),
                            ctl.target.z + ctl.r * sp * Math.cos(ctl.theta));
        camera.lookAt(ctl.target);
      }
    }
    var drag = null;
    canvas.addEventListener('contextmenu', function (e) { e.preventDefault(); });
    canvas.addEventListener('pointerdown', function (e) {
      canvas.setPointerCapture(e.pointerId);
      drag = { x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey || e.ctrlKey, id: e.pointerId };
      ctl.anim = null;
    });
    canvas.addEventListener('pointerup', function () { drag = null; });
    canvas.addEventListener('pointercancel', function () { drag = null; });
    canvas.addEventListener('pointermove', function (e) {
      if (!drag) { hover(e); return; }
      var dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      drag.x = e.clientX; drag.y = e.clientY;
      if (ctl.fps) {
        ctl.yaw -= dx * 0.004;
        ctl.pitch = clamp(ctl.pitch - dy * 0.004, -1.3, 1.3);
      } else if (drag.pan) {
        var k = ctl.r * 0.0016;
        var right = new THREE.Vector3().setFromMatrixColumn(camera.matrix, 0);
        var upv = new THREE.Vector3().setFromMatrixColumn(camera.matrix, 1);
        ctl.target.addScaledVector(right, -dx * k).addScaledVector(upv, dy * k);
      } else {
        ctl.theta -= dx * 0.006;
        ctl.phi = clamp(ctl.phi - dy * 0.005, 0.02, Math.PI - 0.05);
      }
      applyCamera();
    });
    canvas.addEventListener('wheel', function (e) {
      e.preventDefault();
      ctl.anim = null;
      if (ctl.fps) {
        var dir = new THREE.Vector3();
        camera.getWorldDirection(dir);
        ctl.eye.addScaledVector(dir, -e.deltaY * 0.004);
        ctl.eye.x = clamp(ctl.eye.x, X0 - HL + 0.2, XI1 - HL - 0.2);
        ctl.eye.y = clamp(ctl.eye.y, 0.3, IH - 0.15);
        ctl.eye.z = clamp(ctl.eye.z, -IW / 2 + 0.15, IW / 2 - 0.15);
      } else {
        ctl.r = clamp(ctl.r * Math.exp(e.deltaY * 0.0012), 0.8, 220);
      }
      applyCamera();
    }, { passive: false });
    var touches = {};
    canvas.addEventListener('touchstart', function (e) {
      for (var n = 0; n < e.touches.length; n++) touches[e.touches[n].identifier] = [e.touches[n].clientX, e.touches[n].clientY];
    }, { passive: true });
    canvas.addEventListener('touchmove', function (e) {
      if (e.touches.length === 2 && !ctl.fps) {
        var a = e.touches[0], b = e.touches[1], pa = touches[a.identifier], pb = touches[b.identifier];
        if (pa && pb) {
          var d0 = Math.hypot(pa[0] - pb[0], pa[1] - pb[1]), d1 = Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY);
          if (d0 > 0 && d1 > 0) ctl.r = clamp(ctl.r * d0 / d1, 0.8, 220);
          applyCamera();
        }
      }
      for (var n = 0; n < e.touches.length; n++) touches[e.touches[n].identifier] = [e.touches[n].clientX, e.touches[n].clientY];
    }, { passive: true });
    canvas.addEventListener('dblclick', function (e) {
      if (ctl.fps) return;
      var hit = pickScene(e, [floor, hSlice, lSlice, tSlice]);
      if (hit) flyTo3(hit.point.clone(), Math.max(3, ctl.r * 0.5), ctl.theta, ctl.phi, 0.7);
    });
    var ray = new THREE.Raycaster(), _ndc = new THREE.Vector2();
    function pickScene(e, objs) {
      var r = canvas.getBoundingClientRect();
      _ndc.set((e.clientX - r.left) / r.width * 2 - 1, -(e.clientY - r.top) / r.height * 2 + 1);
      ray.setFromCamera(_ndc, camera);
      var hits = ray.intersectObjects(objs.filter(function (o) { return o.visible; }), false);
      return hits.length ? hits[0] : null;
    }
    function ease(f) { return f < 0.5 ? 4 * f * f * f : 1 - Math.pow(-2 * f + 2, 3) / 2; }
    function flyTo3(target, r, theta, phi, dur) {
      ctl.fps = false;
      var d = theta - ctl.theta;
      d = Math.atan2(Math.sin(d), Math.cos(d));
      ctl.anim = { t: 0, dur: dur || 0.9, from: { target: ctl.target.clone(), r: ctl.r, theta: ctl.theta, phi: ctl.phi },
                   to: { target: target, r: r, theta: ctl.theta + d, phi: phi } };
    }
    function stepCamera(dt) {
      if (!ctl.anim) return;
      var A = ctl.anim;
      A.t += dt;
      var f = ease(clamp(A.t / A.dur, 0, 1));
      ctl.target.lerpVectors(A.from.target, A.to.target, f);
      ctl.r = lerp(A.from.r, A.to.r, f);
      ctl.theta = lerp(A.from.theta, A.to.theta, f);
      ctl.phi = lerp(A.from.phi, A.to.phi, f);
      if (A.t >= A.dur) ctl.anim = null;
      applyCamera();
    }
    function fitDistance(w, h) {                 // distance that fits w x h into the free area
      var r = app.getBoundingClientRect(), free = Math.max(r.width - panelOffset(), 200) / Math.max(r.height, 200);
      var vf = camera.fov * Math.PI / 180, hf = 2 * Math.atan(Math.tan(vf / 2) * free);
      return Math.max(w / 2 / Math.tan(hf / 2), h / 2 / Math.tan(vf / 2));
    }

    var clipPlane = new THREE.Plane(new THREE.Vector3(-1, 0, 0), 0);
    function setView(name, instant) {
      if (state.view === 'inside' && name !== 'inside' && state.hZPrev != null) {
        state.hZ = state.hZPrev; state.hZPrev = null;
      }
      if (state.autoT && name !== 'section') { state.tSlice = false; state.autoT = false; }
      if (state.autoL && name !== 'side') { state.lSlice = false; state.autoL = false; }
      if (state.near !== 'all' && name !== 'section' && name !== 'side') state.near = 'all';
      state.view = name;
      renderer.clippingPlanes = [];
      ctl.fps = false;
      var shellOp = 0.14, ceilOp = 0.08, unitOp = 1, lin = false;
      if (name === '3d') {
        flyTo3(V(HL, 0, IH * 0.3), fitDistance(L * 0.9, L * 0.36) * 1.22, 0.56, 1.13);
      } else if (name === 'top') {
        shellOp = 0.05; ceilOp = 0; unitOp = 0.18;
        flyTo3(V(HL, 0, 0.5), fitDistance(L * 1.06, geo.Wext * 2.2), 0.0001, 0.0005);
      } else if (name === 'side') {
        if (!state.lSlice) { state.lSlice = true; state.autoL = true; }
        state.near = 'y';
        flyTo3(V(HL, 0, IH * 0.5), fitDistance(L * 1.06, 5.5), 0.0, Math.PI / 2 - 0.02);
      } else if (name === 'section') {
        if (!state.tSlice) { state.tSlice = true; state.autoT = true; }
        state.near = 'x';
        renderer.clippingPlanes = [clipPlane];
        clipPlane.constant = state.tX - HL + 0.004;
        flyTo3(V(state.tX, 0, IH * 0.5), fitDistance(geo.Wext * 1.5, 4.2), Math.PI / 2, Math.PI / 2 - 0.12);
      } else if (name === 'door') {
        var di = cur.open.indexOf(true);
        if (di < 0) {
          var nxt = STOPS.filter(function (s) { return s.t + s.dwell > cur.t; })[0];
          di = nxt ? DOORS.findIndex(function (d) { return nxt.side === 'both' || d.side === nxt.side; }) : 0;
        }
        var d = DOORS[Math.max(di, 0)] || { x: HL, side: 'left' }, sy = d.side === 'left' ? 1 : -1;
        flyTo3(V(d.x, sy * IW / 2, 1.0), 6.5, sy > 0 ? Math.PI - 0.75 : 0.75, 1.25);
      } else if (name === 'inside') {
        shellOp = 0; ceilOp = 0.92; lin = true;
        ctl.anim = null;
        ctl.fps = true;
        ctl.eye.copy(V(X0 + 0.25, -IW * 0.18, 1.75));
        if (state.view !== 'inside' || state.hZPrev == null) state.hZPrev = state.hZ;
        state.hZ = 0.1;
        ctl.yaw = 0.06; ctl.pitch = -0.2;
        applyCamera();
      }
      shellMat.opacity = shellOp; shellBase = shellOp;
      shellEdges.visible = state.shell && name !== 'inside';
      shell.visible = state.shell && shellOp > 0;
      ceilMat.opacity = ceilOp;
      ceilMat.emissive.set(lin ? 0x8d949e : 0x000000);
      cabinLight.intensity = lin ? 0.85 : 0;
      ceiling.visible = ceilOp > 0;
      lining.visible = lin;
      liningMat.opacity = lin ? 1 : 0;
      unitMat.opacity = fanMat.opacity = unitOp;
      camera.near = name === 'inside' ? 0.45 : 0.03;
      camera.updateProjectionMatrix();
      setPaxStyle(state.paxStyle);
      unitMat.depthWrite = unitOp > 0.99;
      if (instant && ctl.anim) { ctl.anim.t = ctl.anim.dur; stepCamera(0); }
      placeSlices();
      syncUI();
    }

    // ======================================================================
    // O. user interface (HTML over the canvas)
    // ======================================================================
    function el(tag, cls, html, parent) {
      var e = document.createElement(tag);
      if (cls) e.className = cls;
      if (html != null) e.innerHTML = html;
      if (parent) parent.appendChild(e);
      return e;
    }
    var labelsLayer = el('div', 'labels', null, app);
    var hud = el('div', 'hud-tl glass', null, app);
    var views = el('div', 'views glass', null, app);
    var panel = el('div', 'panel glass', null, app);
    var cbar = el('div', 'colorbar glass', null, app);
    var tip = el('div', 'tooltip glass', null, app);
    var info = el('div', 'info glass', null, app);

    var VIEWS = [['3d', '3D'], ['top', 'Top'], ['side', 'Side'], ['section', 'Section'],
                 ['door', 'Door'], ['inside', 'Inside']];
    var viewBtns = {};
    VIEWS.forEach(function (v) {
      var b = el('button', null, v[1], views);
      b.title = { '3d': 'Whole coach', top: 'From above (roof hidden)', side: 'From the side',
                  section: 'Cross-section: the coach cut at the slider position',
                  door: 'Close to the first door', inside: 'Eye level inside (drag to look around, wheel to move)' }[v[0]];
      b.onclick = function () { setView(v[0]); };
      viewBtns[v[0]] = b;
    });
    var infoBtn = el('button', null, 'ⓘ What you see', views);
    infoBtn.onclick = function () { info.style.display = info.style.display === 'block' ? 'none' : 'block'; };
    var shotBtn = el('button', null, 'Image', views);
    shotBtn.title = 'Save the 3D picture as PNG';
    shotBtn.onclick = function () {
      renderer.render(scene, camera);
      var a = document.createElement('a');
      a.href = canvas.toDataURL('image/png');
      a.download = (geo.type || 'coach') + '_3d.png';
      document.body.appendChild(a); a.click(); a.remove();
    };
    var panelBtn = el('button', null, '☰', views);
    panelBtn.title = 'Show / hide the settings panel';
    panelBtn.onclick = function () {
      state.panelOpen = !state.panelOpen;
      panel.style.display = cbar.style.display = state.panelOpen ? '' : 'none';
      resize();
    };

    // ---- settings panel
    function seg(parent, opts, get, set) {
      var d = el('div', 'seg', null, parent), btns = {};
      opts.forEach(function (o) {
        var b = el('button', null, o[1], d);
        if (o[2]) b.title = o[2];
        b.onclick = function () { set(o[0]); syncUI(); };
        btns[o[0]] = b;
      });
      return function () { Object.keys(btns).forEach(function (k) { btns[k].classList.toggle('on', get() === k); }); };
    }
    function check(parent, label, get, set, title) {
      var l = el('label', null, null, parent), c = el('input', null, null, l);
      c.type = 'checkbox';
      el('span', null, label, l);
      if (title) l.title = title;
      c.onchange = function () { set(c.checked); syncUI(); };
      return function () { c.checked = !!get(); };
    }
    function range(parent, min, max, step, get, set, fmtv) {
      var w = el('div', 'sub', null, parent), r = el('input', null, null, w), lab = el('span', null, '', w);
      r.type = 'range'; r.min = min; r.max = max; r.step = step;
      r.oninput = function () { set(parseFloat(r.value)); lab.textContent = fmtv(parseFloat(r.value)); placeSlices(); };
      return function () { r.value = get(); lab.textContent = fmtv(get()); };
    }
    var syncers = [];
    el('h4', null, 'Colour shows', panel);
    syncers.push(seg(panel, [['T', 'Temperature'], ['C', 'CO₂']].concat(AGE ? [['age', 'Air age', 'Local mean age of supply air (Sandberg 1981, ISO 16000-8), doors closed']] : []),
      function () { return state.field; }, function (v) { state.field = v; uploadField(); refreshSliceUniforms(); }));
    syncers.push(seg(panel, [['run', 'This run'], ['fixed', 'Fixed scale']],
      function () { return state.scaleMode; }, function (v) { state.scaleMode = v; refreshSliceUniforms(); colourPassengers(); }));
    syncers.push(check(panel, 'Contour lines', function () { return state.iso; },
                       function (v) { state.iso = v; refreshSliceUniforms(); }));
    syncers.push(check(panel, 'Model cells (no interpolation)', function () { return state.cells; },
                       function (v) { state.cells = v; refreshSliceUniforms(); },
                       'Show the cell values themselves: one value per cell, about 1 m x 1/3 width x one layer'));
    el('h4', null, 'Slices', panel);
    syncers.push(check(panel, 'Horizontal', function () { return state.hSlice; }, function (v) { state.hSlice = v; placeSlices(); }));
    syncers.push(range(panel, 0.05, IH - 0.05, 0.05, function () { return state.hZ; }, function (v) { state.hZ = v; },
                       function (v) { return 'height ' + v.toFixed(2) + ' m'; }));
    var hb = el('div', 'seg', null, panel);
    [[0.1, 'ankle 0.1'], [0.6, '0.6'], [1.1, 'head 1.1'], [1.7, '1.7']].forEach(function (h) {
      var b = el('button', null, h[1], hb);
      b.title = 'ISO 7726 / UIC 553-1 measuring height ' + h[0] + ' m';
      b.onclick = function () { state.hZ = h[0]; state.hSlice = true; placeSlices(); syncUI(); };
    });
    syncers.push(check(panel, 'Along the coach', function () { return state.lSlice; }, function (v) { state.lSlice = v; placeSlices(); }));
    syncers.push(range(panel, -IW / 2 + 0.02, IW / 2 - 0.02, 0.01, function () { return state.lY; }, function (v) { state.lY = v; },
                       function (v) { return Math.abs(v) < 0.005 ? 'aisle centre' : (v > 0 ? 'left ' : 'right ') + Math.abs(v).toFixed(2) + ' m'; }));
    syncers.push(check(panel, 'Across the coach', function () { return state.tSlice; }, function (v) { state.tSlice = v; placeSlices(); }));
    syncers.push(range(panel, X0 + 0.05, XI1 - 0.05, 0.05, function () { return state.tX; },
                       function (v) { state.tX = v; if (state.view === 'section') clipPlane.constant = v - HL + 0.004; },
                       function (v) { return 'x = ' + v.toFixed(2) + ' m'; }));
    syncers.push(range(panel, 0.3, 1, 0.01, function () { return state.sliceOpacity; },
                       function (v) { state.sliceOpacity = v; refreshSliceUniforms(); },
                       function (v) { return 'opacity ' + Math.round(v * 100) + ' %'; }));
    el('h4', null, 'Air particles', panel);
    syncers.push(check(panel, 'Show', function () { return state.particles; }, function (v) { state.particles = v; }));
    syncers.push(check(panel, 'Trails (last 2 s)', function () { return state.trails; }, function (v) { state.trails = v; }));
    syncers.push(seg(panel, [['T', 'Temp.', 'Temperature each parcel carries'], ['origin', 'Origin', 'Which unit or door it came from'],
                             ['age', 'Age', 'Seconds since it entered the cabin']],
      function () { return state.pcolor; }, function (v) { state.pcolor = v; }));
    syncers.push(seg(panel, [[2000, '2k'], [5000, '5k'], [8000, '8k']].map(function (o) { return [String(o[0]), o[1]]; }),
      function () { return String(state.nTarget); }, function (v) { state.nTarget = parseInt(v, 10); initParticles(state.nTarget); }));
    syncers.push(seg(panel, [['0.5', '½×'], ['1', '1×', 'Real time'], ['2', '2×'], ['4', '4×']],
      function () { return String(state.airSpeed); }, function (v) { state.airSpeed = parseFloat(v); }));
    syncers.push(seg(panel, [['all', 'All'], ['x', 'Near cross-sec.', 'Only parcels within 0.45 m of the cross-section'],
                             ['y', 'Near long sec.', 'Only parcels within 0.3 m of the long section']],
      function () { return state.near; }, function (v) { state.near = v; }));
    el('h4', null, 'Show', panel);
    syncers.push(check(panel, 'Passengers', function () { return state.passengers; }, function (v) { state.passengers = v; drawPassengers(); }));
    syncers.push(seg(panel, [['ghost', 'See-through'], ['solid', 'Solid']],
      function () { return state.paxStyle; }, function (v) { state.paxStyle = v; setPaxStyle(v); }));
    syncers.push(check(panel, '… coloured by the air they feel', function () { return state.paxColour === 'felt'; },
                       function (v) { state.paxColour = v ? 'felt' : 'normal'; colourPassengers(); },
                       'Mean air temperature at ankle, waist and head height (ISO 7726 heights)'));
    syncers.push(check(panel, 'Sensors (UIC 553-1)', function () { return state.sensors; }, function (v) { state.sensors = v; sensMesh.visible = v; }));
    syncers.push(check(panel, 'Door exchange arrows', function () { return state.arrows; }, function (v) { state.arrows = v; }));
    syncers.push(check(panel, 'Model grid on the floor', function () { return state.gridLines; }, function (v) { state.gridLines = v; gridLines.visible = v; }));
    syncers.push(check(panel, 'Labels', function () { return state.labels; }, function (v) { state.labels = v; }));
    syncers.push(check(panel, 'Body shell', function () { return state.shell; },
                       function (v) { state.shell = v; shell.visible = v && shellBase > 0; shellEdges.visible = v && state.view !== 'inside'; }));
    el('h4', null, 'Checks (live)', panel);
    var checksBox = el('div', 'hint', '', panel);

    function syncUI() {
      syncers.forEach(function (f) { f(); });
      Object.keys(viewBtns).forEach(function (k) { viewBtns[k].classList.toggle('on', state.view === k); });
      updateColorbar();
    }

    // ---- colour bar
    function updateColorbar() {
      var f = state.field, sc = fieldScale(f), fi = FIELD_INFO[f], stops = STOPS_HEX[f];
      var grad = 'linear-gradient(90deg,' + stops.map(function (c, n) { return c + ' ' + (n / (stops.length - 1) * 100).toFixed(1) + '%'; }).join(',') + ')';
      var ticks = [0, 0.25, 0.5, 0.75, 1].map(function (q) { return '<span>' + fmt(sc[0] + (sc[1] - sc[0]) * q, fi.d) + '</span>'; }).join('');
      var note = f === 'T' && meta.setpoint != null && state.scaleMode === 'run' ? ' · white = setpoint ' + fmt(meta.setpoint, 1) + ' °C' : '';
      cbar.innerHTML = '<div class="name">' + fi.label + ' [' + fi.unit + ']' + note + '</div><div class="bar" style="background:' + grad + '"></div><div class="ticks">' + ticks + '</div>';
    }

    // ---- timeline
    var tl = null, chart = null, playBtn = null, tRange = null, tLab = null, speedSel = null;
    if (TRANSIENT) {
      tl = el('div', 'timeline glass', null, app);
      var ctrl = el('div', 'ctrl', null, tl);
      playBtn = el('button', null, '❚❚', ctrl);
      playBtn.title = 'Play / pause';
      playBtn.onclick = function () {
        if (!state.playing && cur.t >= T_END - 0.01) setTime(0);
        state.playing = !state.playing;
        playBtn.innerHTML = state.playing ? '❚❚' : '▶';
      };
      tRange = el('input', null, null, ctrl);
      tRange.type = 'range'; tRange.min = 0; tRange.max = T_END; tRange.step = 0.5; tRange.value = 0;
      tRange.oninput = function () { seek(parseFloat(tRange.value)); };
      tLab = el('span', null, '', ctrl);
      tLab.style.cssText = 'min-width:92px;text-align:right;font-variant-numeric:tabular-nums';
      speedSel = el('select', null, null, ctrl);
      [[1, '1× real time'], [5, '5×'], [10, '10×'], [30, '30×'], [60, '60×']].forEach(function (o) {
        var op = el('option', null, o[1], speedSel); op.value = o[0];
      });
      speedSel.value = state.speed;
      speedSel.onchange = function () { state.speed = parseFloat(speedSel.value); };
      var sd = el('label', null, null, ctrl), sdc = el('input', null, null, sd);
      sdc.type = 'checkbox'; sdc.checked = state.slowDoors;
      el('span', null, 'real time at doors', sd);
      sd.style.cssText = 'display:flex;gap:4px;align-items:center;font-size:12px;white-space:nowrap';
      sd.title = 'Slow down to real time while doors are open, to watch the exchange';
      sdc.onchange = function () { state.slowDoors = sdc.checked; };
      chart = el('canvas', null, null, tl);
      var lg = el('div', 'legend', null, tl);
      lg.innerHTML = '<span><i style="background:#f2a65a"></i>T<sub>im</sub> UIC 553-1 (mean of the 1.1 m points)</span>'
        + (meta.setpoint != null ? '<span><i style="background:#e5ecf6"></i>setpoint</span>' : '')
        + '<span><i style="background:rgba(239,98,72,.55);height:8px"></i>doors open</span>'
        + '<span><i style="background:rgba(148,170,205,.45);height:8px"></i>passengers</span>';
      var scrub = false;
      chart.addEventListener('pointerdown', function (e) { scrub = true; chart.setPointerCapture(e.pointerId); seekChart(e); });
      chart.addEventListener('pointermove', function (e) { if (scrub) seekChart(e); });
      chart.addEventListener('pointerup', function () { scrub = false; });
    } else {
      el('div', 'steady-badge glass', '<b>Steady state</b> · doors closed · outside ' + fmt(meta.T_out, 1)
        + ' °C · the air particles move in real time', app);
    }
    var lastSeekJump = false;
    function seek(t) { lastSeekJump = Math.abs(t - cur.t) > 2; setTime(t); afterTimeChange(lastSeekJump); }
    function seekChart(e) {
      var r = chart.getBoundingClientRect();
      seek(clamp((e.clientX - r.left) / r.width, 0, 1) * T_END);
    }
    var chartCache = null;
    function drawChart() {
      if (!chart) return;
      var dpr = Math.min(window.devicePixelRatio || 1, 2), w = chart.clientWidth, h = chart.clientHeight;
      if (!w || !h) return;
      if (chart.width !== Math.round(w * dpr) || chart.height !== Math.round(h * dpr)) {
        chart.width = Math.round(w * dpr); chart.height = Math.round(h * dpr); chartCache = null;
      }
      var x = chart.getContext('2d', { willReadFrequently: true });
      x.setTransform(dpr, 0, 0, dpr, 0, 0);
      if (!chartCache) {
        x.clearRect(0, 0, w, h);
        var tx = function (t) { return t / T_END * w; };
        STOPS.forEach(function (s) {
          x.fillStyle = 'rgba(239,98,72,0.35)';
          x.fillRect(tx(s.t), 0, Math.max(2, tx(s.dwell)), h);
        });
        var omax = Math.max.apply(null, FR.occ.concat([0.01]));
        x.beginPath(); x.moveTo(0, h);
        FR.t.forEach(function (t, n) { x.lineTo(tx(t), h - FR.occ[n] / omax * h * 0.45); });
        x.lineTo(w, h); x.closePath(); x.fillStyle = 'rgba(148,170,205,0.22)'; x.fill();
        var vals = FR.tim.concat(meta.setpoint != null ? [meta.setpoint] : []);
        var lo = Math.min.apply(null, vals) - 0.3, hi = Math.max.apply(null, vals) + 0.3;
        var ty = function (v) { return h - 6 - (v - lo) / (hi - lo) * (h - 14); };
        if (meta.setpoint != null) {
          x.setLineDash([4, 4]); x.strokeStyle = 'rgba(229,236,246,0.7)'; x.lineWidth = 1;
          x.beginPath(); x.moveTo(0, ty(meta.setpoint)); x.lineTo(w, ty(meta.setpoint)); x.stroke(); x.setLineDash([]);
        }
        x.strokeStyle = '#f2a65a'; x.lineWidth = 1.8; x.beginPath();
        FR.t.forEach(function (t, n) { if (n) x.lineTo(tx(t), ty(FR.tim[n])); else x.moveTo(tx(t), ty(FR.tim[n])); });
        x.stroke();
        x.fillStyle = '#a9b8cf'; x.font = '10px sans-serif';
        x.fillText(fmt(hi, 1) + ' °C', 3, 10); x.fillText(fmt(lo, 1) + ' °C', 3, h - 3);
        chartCache = x.getImageData(0, 0, chart.width, chart.height);
      } else {
        x.putImageData(chartCache, 0, 0);
      }
      x.setTransform(dpr, 0, 0, dpr, 0, 0);
      var cx = cur.t / T_END * w;
      x.strokeStyle = '#ffffff'; x.lineWidth = 1.5;
      x.beginPath(); x.moveTo(cx, 0); x.lineTo(cx, h); x.stroke();
    }

    // ---- info panel ("What you see")
    var ageTxt = P.age ? ('&tau;<sub>n</sub> = ' + fmt(P.age.tauN, 1) + ' s (cabin air mass / supply flow); mean age in the occupied layer '
      + fmt(P.age.meanOccupied, 1) + ' s; air change effectiveness ' + fmt(P.age.ace, 2) + ' (1 = perfect mixing)') : '';
    info.innerHTML = '<h3>What you see — and where each part comes from</h3><ul>'
      + '<li><b>Coach, doors, windows, seats, roof units, outlets, return grilles</b>: the coach geometry (' + esc(geo.name)
      + ', core/coach_geometry.py). <span class="src">Type template, typical values — to be replaced by the EOG drawing.</span></li>'
      + '<li><b>Colours of the slices</b>: the zonal model’s cell values (one per cell: about ' + fmt(DX, 2) + ' m × one third of the width × one of three layers), read between cell centres with the same rule as the sensors (core/cellfield.py). <i>Model cells</i> shows the raw cells.</li>'
      + '<li><b>Air particles</b>: each stands for ' + fmt(flow.totalMass / state.nTarget * 1000, 0) + ' g of air. They move with the model’s own cell-to-cell flows (staggered interpolation, mass balance exact) and its turbulent mixing (Langevin model, Thomson 1987; T<sub>L</sub> = 1 s assumed); they enter at each outlet in proportion to its share of the supply, leave by the return grilles and leakage at the model’s rates, and swap through open doors at the Brown &amp; Solvason rate (core/tracers.py). Jet paths are drawn straight; a parcel’s temperature mixes to its surroundings in 3 s (display).</li>'
      + (AGE ? '<li><b>Air age</b>: local mean age of supply air, M&tau; = m<sub>air</sub> (Sandberg 1981; ISO 16000-8): ' + ageTxt + ' (ASHRAE 129).</li>' : '')
      + '<li><b>Sensors</b>: UIC 553-1 / ISO 7726 positions (core/probes.py) — hover for the reading and the evidence.</li>'
      + '<li><b>Passengers</b>: how many = occupancy × design load at each moment (scenario). Where they sit or stand, and the walking, are for the eye; the model spreads their heat over the occupied cells.</li>'
      + '<li><b>Time</b>: the timeline runs the simulated stops; the air particles always move at their true speed (1 s of air motion per second on screen at 1×).</li>'
      + '<li><b>Decorative only</b>: the outside of the body shell, bogies, track, platforms, the moving track, the door leaves sliding, passenger shapes.</li>'
      + '<li><b>Not shown, because the model does not resolve it</b>: local air speeds and draught near outlets and jets — that needs CFD (step F, Ansys).</li>'
      + '</ul><p class="src">Click anywhere on this panel to close it.</p>';
    info.onclick = function () { info.style.display = 'none'; };

    // ---- labels in 3D
    var labels = [];
    function addLabel(cls, pos, html) {
      var d = el('div', 'lbl ' + cls, html, labelsLayer);
      var o = { el: d, pos: pos, on: true };
      labels.push(o);
      return o;
    }
    var unitLabels = geo.units.map(function (u) { return addLabel('unit', V(u.x, 0, Z_TOP + 0.55), u.name); });
    var doorLabels = DOORS.map(function (d, n) {
      var sy = d.side === 'left' ? 1 : -1;
      return addLabel('door', V(d.x, sy * (HW + 0.05), d.height + 0.25), 'Door ' + (n + 1) + ' ' + d.side);
    });
    var sensLabels = [];
    var seen = {};
    SENS.forEach(function (s) {
      var lab = sensorLabel(s);
      if (seen[lab]) return;
      seen[lab] = true;
      sensLabels.push(addLabel('sensor', V(s.x, s.y, s.z + 0.12), lab));
    });
    var platLabels = platforms.map(function (pg, k) { return addLabel('', new THREE.Vector3(), 'Station ' + (k + 1)); });
    var _pr = new THREE.Vector3();
    function updateLabels() {
      var r = app.getBoundingClientRect(), w = r.width, h = r.height;
      labels.forEach(function (o) {
        var vis = state.labels && o.on;
        if (vis) {
          _pr.copy(o.pos).project(camera);
          vis = _pr.z < 1 && _pr.z > -1 && Math.abs(_pr.x) < 1.05 && Math.abs(_pr.y) < 1.05;
          if (vis && state.view === 'section' && o.pos.x > state.tX - HL + 0.01) vis = false;
          if (vis) {
            o.el.style.left = ((_pr.x + 1) / 2 * w) + 'px';
            o.el.style.top = ((1 - _pr.y) / 2 * h) + 'px';
          }
        }
        o.el.style.display = vis ? 'block' : 'none';
      });
    }

    // ---- hover tooltips on sensors
    function hover(e) {
      if (!state.sensors || !SENS.length) { tip.style.display = 'none'; return; }
      var hit = pickScene(e, [sensMesh]);
      if (!hit || hit.instanceId == null) { tip.style.display = 'none'; canvas.style.cursor = ''; return; }
      var s = SENS[hit.instanceId], r = app.getBoundingClientRect();
      tip.innerHTML = '<b>' + esc(s.name) + '</b> · ' + fmt(sensorReading(s), 2) + ' °C<br>' + esc(s.purpose)
        + '<br><span style="color:#9fb3cc">x ' + fmt(s.x, 2) + ' m, y ' + fmt(s.y, 2) + ' m, ' + fmt(s.z, 2) + ' m above the floor'
        + '<br>Evidence: ' + esc(s.evidence) + (s.note ? '<br>' + esc(s.note) : '') + '</span>';
      tip.style.display = 'block';
      tip.style.left = Math.min(e.clientX - r.left + 14, r.width - 310) + 'px';
      tip.style.top = Math.min(e.clientY - r.top + 14, r.height - 120) + 'px';
      canvas.style.cursor = 'help';
    }
    canvas.addEventListener('pointerleave', function () { tip.style.display = 'none'; });

    // ---- HUD text
    function updateHUD() {
      var open = [];
      DOORS.forEach(function (d, n) { if (cur.open[n]) open.push(n + 1); });
      var Qtot = cur.doorQ.reduce(function (a, b) { return a + b; }, 0);
      var chips = [];
      if (TRANSIENT) {
        chips.push(open.length ? '<span class="chip warn">Doors open: ' + open.join(', ') + ' · ' + fmt(Qtot, 2)
          + ' m³/s each way · ' + fmt(cur.doorHeat, 1) + ' kW</span>' : '<span class="chip ok">Doors closed</span>');
      }
      chips.push('<span class="chip">Passengers ' + fmtInt(Math.max(0, paxTarget)) + ' (' + fmt(cur.occ * 100, 0) + ' % of '
        + fmtInt(geo.design) + ')</span>');
      chips.push('<span class="chip">Outside ' + fmt(meta.T_out, 1) + ' °C</span>');
      chips.push('<span class="chip">T<sub>im</sub> ' + fmt(cur.tim, 2) + ' °C' + (meta.setpoint != null ? ' (set ' + fmt(meta.setpoint, 1) + ')' : '') + '</span>');
      chips.push('<span class="chip">Coil ' + fmt(cur.coil, 1) + ' kW</span>');
      hud.innerHTML = '<div class="t1">' + esc(meta.title) + '</div><div class="t2">' + esc(meta.scenario) + ' · '
        + fmt(L, 1) + ' m · ' + UNITS.length + ' roof unit' + (UNITS.length > 1 ? 's' : '') + ' · '
        + esc(String(geo.duct).replace(/_/g, ' ')) + '</div>'
        + (TRANSIENT ? '<div class="clock">' + mmss(cur.t) + '<span style="font-size:13px;color:#8fa3c0"> / ' + mmss(T_END) + '</span></div>' : '')
        + '<div class="row">' + chips.join('') + '</div>';
      units3.forEach(function (o, n) {
        var ld = cur.load[n] || 0, st = cur.supplyT[n];
        var rc = flow.returns.filter(function (r) { return r.unit === o.u.name; })[0];
        var tr = rc ? Tcur[(rc.cell[0] * 3 + rc.cell[1]) * 3 + rc.cell[2]] : cur.occMean;
        var mode = ld < 0.005 ? 'compressor off' : (st > tr + 0.5 ? 'heating ' : 'cooling ') + fmt(ld * 100, 0) + ' %';
        unitLabels[n].el.innerHTML = esc(o.u.name) + ' · ' + mode + ' · supply ' + fmt(st, 1) + ' °C';
      });
      doorLabels.forEach(function (o, n) {
        o.on = TRANSIENT && cur.open[n];
        o.el.innerHTML = 'Door ' + (n + 1) + (cur.open[n] ? ' · OPEN · ' + fmt(cur.doorQ[n], 2) + ' m³/s each way' : '');
        o.el.style.opacity = cur.open[n] ? '1' : '0.7';
      });
      if (tRange) { tRange.value = cur.t; tLab.textContent = mmss(cur.t) + ' / ' + mmss(T_END); }
      // live checks
      var cnt = counts(), lay = [0, 0, 0], exp = [0, 0, 0], tot = 0, mtot = 0, ageSum = 0, nFree = 0;
      for (var c = 0; c < NC; c++) { tot += cnt[c]; mtot += MASS[c]; }
      for (c = 0; c < NC; c++) { lay[c % 3] += cnt[c]; exp[c % 3] += MASS[c] / mtot * tot; }
      for (var p = 0; p < NP; p++) if (tmode[p] === FREE) { ageSum += tage[p]; nFree++; }
      var dens = lay.map(function (v, k) { return fmt(v / Math.max(exp[k], 1), 2); });
      checksBox.innerHTML = 'Flow field mass balance: worst cell ' + fmt(MB.worst / Math.max(MB.supply, 1e-9) * 100, 4)
        + ' % of the supply (data rounding) ✓'
        + '<br>Particles: ' + fmtInt(NP) + ' (target ' + fmtInt(state.nTarget) + '), each ' + fmt(DM * 1000, 0) + ' g of air'
        + '<br>Evenly spread (count / air mass) — floor ' + dens[0] + ' · occupied ' + dens[1] + ' · upper ' + dens[2]
        + (P.age ? '<br>Mean age: particles ' + fmt(ageSum / Math.max(nFree, 1), 1) + ' s · model ' + fmt(P.age.meanCabin, 1)
          + ' s (doors closed) · &tau;<sub>n</sub> ' + fmt(P.age.tauN, 1) + ' s' : '')
        + (meta.warnings && meta.warnings.length ? '<br><span style="color:#ffb4a6">' + meta.warnings.map(esc).join('<br>') + '</span>' : '');
    }

    // ======================================================================
    // P. main loop
    // ======================================================================
    function afterTimeChange(jumped) {
      updateDoorRates();
      placeDoors();
      updatePassengers(0, jumped);
    }
    function panelOffset() { return state.panelOpen && app.clientWidth > 700 ? 250 : 0; }
    function resize() {
      var r = app.getBoundingClientRect(), w = Math.max(r.width, 320), h = Math.max(r.height, 320);
      renderer.setSize(w, h, false);
      canvas.style.width = w + 'px'; canvas.style.height = h + 'px';
      var off = panelOffset();                    // centre the picture in the free area
      camera.aspect = (w + off) / h;
      if (off) camera.setViewOffset(w + off, h, off, 0, w, h); else camera.clearViewOffset();
      camera.updateProjectionMatrix();
      ptUniforms.scale.value = h * renderer.getPixelRatio() / (2 * Math.tan(camera.fov * Math.PI / 360));
      chartCache = null;
    }
    if (window.ResizeObserver) new ResizeObserver(resize).observe(app);
    window.addEventListener('resize', resize);

    var last = performance.now(), hudClock = 1, colourClock = 0, frameN = 0;
    function anyDoorSoon(t) {
      for (var n = 0; n < STOPS.length; n++) {
        var s = STOPS[n];
        if (t >= s.t - 1.5 && t < s.t + s.dwell) return true;
      }
      return false;
    }
    // draw only while the view is on screen: scrolled away, the page stays light
    var onScreen = true;
    if ('IntersectionObserver' in window) {
      new IntersectionObserver(function (es) { onScreen = es[es.length - 1].isIntersecting; })
        .observe(app);
    }
    function loop(now) {
      if (!onScreen) { last = now; requestAnimationFrame(loop); return; }
      var dtReal = Math.min(0.1, Math.max(0, (now - last) / 1000));
      last = now;
      frameN++;
      var dtT = 0;
      if (TRANSIENT && state.playing) {
        var sp = state.speed;
        if (state.slowDoors && anyDoorSoon(cur.t)) sp = Math.min(sp, 1);
        dtT = dtReal * sp;
        var t1 = cur.t + dtT;
        if (t1 >= T_END) { t1 = T_END; state.playing = false; if (playBtn) playBtn.innerHTML = '▶'; }
        setTime(t1);
        updateDoorRates();
        placeDoors();
      }
      updatePassengers(dtT, false);
      // air particles: real time x air speed, sub-steps of at most 0.05 s
      var dtAir = dtReal * state.airSpeed;
      if (!document.hidden && dtAir > 0) {
        var nSub = Math.max(1, Math.ceil(dtAir / 0.05)), h = dtAir / nSub;
        for (var q = 0; q < nSub; q++) tracerStep(h);
        relaxTags(dtAir);
        tickTrails(dtAir);
      }
      if (fieldDirty) { uploadField(); fieldDirty = false; }
      drawParticles();
      placeArrows();
      // decorative motion: track and platforms, fans
      var s = travel(cur.t);
      placeSleepers(s);
      if (!stageOff) platforms.forEach(function (pg, k) {
        var X = pg.userData.s - s;
        pg.position.x = X;
        pg.visible = Math.abs(X) < 190;
        platLabels[k].pos.set(X, 2.3, -(STOPS[k].side === 'right' ? -1 : 1) * (HW + 1.8));
        platLabels[k].on = pg.visible && Math.abs(X) < 40;
      });
      var v = trainSpeed(cur.t);
      wheels.forEach(function (wh) { wh.rotation.y -= v * dtReal / 0.46; });
      units3.forEach(function (o, n) {
        o.fans.forEach(function (b) { b.rotation.y += dtReal * (2 + 30 * (cur.load[n] || 0)); });
      });
      colourClock += dtReal;
      if (state.paxColour === 'felt' && colourClock > 0.3) { colourClock = 0; colourPassengers(); }
      stepCamera(dtReal);
      renderer.render(scene, camera);
      updateLabels();
      hudClock += dtReal;
      if (hudClock > 0.25) { hudClock = 0; updateHUD(); drawChart(); }
      requestAnimationFrame(loop);
    }

    // ======================================================================
    // Q. start
    // ======================================================================
    resize();
    uploadField();
    refreshSliceUniforms();
    placeSlices();
    placeDoors();
    initParticles(state.nTarget);
    updatePassengers(0, true);
    setView('3d', true);
    syncUI();
    updateHUD();
    requestAnimationFrame(loop);

    // test hooks (tests/test_viewer3d_browser.py)
    window.__viewer = {
      ready: true,
      sampleField: function (name, x, y, z, frame) {
        var A = name === 'age' ? AGE : (frame == null ? fieldArray(name) : (name === 'T' ? T_FR[frame] : C_FR[frame]));
        return sample(A, x, y, z);
      },
      velocityAt: function (x, y, z) { return velocity(x, y, z, [0, 0, 0]); },
      diffusivityAt: function (x, y, z) { return [0, 1, 2].map(function (a) { return diffAxis(x, y, z, a); }); },
      cellOf: function (x, y, z) { return cellOf(x, y, z); },
      massBalance: function () { return MB; },
      setTime: function (t) { seek(t); return cur.t; },
      doorQ: function () { return cur.doorQ.slice(); },
      setView: function (n) { setView(n, true); },
      pause: function () { state.playing = false; },
      particleCount: function () { return NP; },
      counts: function () { return Array.from(counts()); },
      stepParticles: function (n, dt) { for (var q = 0; q < n; q++) tracerStep(dt); return NP; },
      timeFrameWork: function (n) {               // ms per frame of the CPU work (particles + drawing data)
        var t0 = performance.now();
        for (var q = 0; q < n; q++) { tracerStep(1 / 60); relaxTags(1 / 60); tickTrails(1 / 60); drawParticles(); }
        return (performance.now() - t0) / n;
      },
      meanAge: function () {
        var s = 0, c = 0;
        for (var p = 0; p < NP; p++) if (tmode[p] === FREE) { s += tage[p]; c++; }
        return s / Math.max(c, 1);
      },
      sensorReading: function (k) { return sensorReading(SENS[k]); },
      stage: function (on) {                      // track, ground and platforms (decorative) on/off
        stageOff = !on;
        deco.traverse(function (o) { if (o.userData && o.userData.stage) o.visible = !!on; });
      },
      state: state
    };
  }

  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      var t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
})();
