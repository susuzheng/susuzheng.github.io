/* ==========================================================================
   STATIC Interactive Systems Demo — Round 3 (Swiss Editorial / Distill Plate)
   Faithful toy simulation of:
     "Vectorizing the Trie: Efficient Constrained Decoding for LLM-based
      Generative Retrieval on Accelerators" (Su et al., KDD '26, arXiv:2602.22647)
     Reference implementation: https://github.com/youtube/static-constraint-decoding

   All public benchmark numbers are sourced verbatim from arXiv:2602.22647v3
   (Table 1, Google TPU v6e, 20M constrained fresh video catalog).
   The 8-item, V=6, L=3 Semantic ID catalog below is an illustrative example.
   ========================================================================== */

(function () {
  'use strict';

  var VOCAB_SIZE = 6;   // Tokens 0..5
  var SEQ_LEN = 3;      // Semantic ID length L = 3 (codewords c0, c1, c2)
  var DENSE_LAYERS = 2; // d_dense = 2 (repo default dense_lookup_layers = 2)
  var PLAY_INTERVAL_MS = 1850;

  // Sorted illustrative catalog of N = 8 valid 3-token Semantic IDs
  // out of 6^3 = 216 possible sequences.
  var FRESH_SIDS = [
    [0, 2, 1],
    [0, 2, 4],
    [2, 0, 5],
    [2, 3, 0],
    [2, 3, 2],
    [2, 5, 4],
    [4, 1, 2],
    [4, 4, 3],
  ];

  // Illustrative synthetic logits per trie state (normalized via log_softmax).
  // Deliberately peaks on an invalid token at every state so visitors see
  // unconstrained argmax pruned to -inf while valid continuations survive.
  var RAW_LOGITS_BY_STATE = {
    0:  [0.55, 1.95, 1.45, 0.30, 1.15, -0.25], // root: invalid peak tok 1; valid {0,2,4}
    1:  [-0.20, 0.30, 1.10, 0.45, 0.80, 1.85], // s1 (0): invalid peak tok 5; valid {2}
    3:  [1.05, 0.15, 0.40, 1.50, 1.95, 0.72],  // s3 (2): invalid peak tok 4; valid {0,3,5}
    5:  [0.25, 0.92, 1.80, 0.10, 1.40, -0.30], // s5 (4): invalid peak tok 2; valid {1,4}
    7:  [1.75, 0.90, 0.10, -0.15, 1.38, 0.40], // s7 (0,2): invalid peak tok 0; valid {1,4}
    8:  [0.20, 0.35, 1.72, 0.65, -0.10, 1.18], // s8 (2,0): invalid peak tok 2; valid {5}
    9:  [1.38, 0.30, 0.92, -0.20, 0.55, 1.92], // s9 (2,3): invalid peak tok 5; valid {0,2}
    10: [0.35, 1.78, 0.15, 0.50, 1.12, -0.25], // s10 (2,5): invalid peak tok 1; valid {4}
    11: [0.10, 0.45, 1.16, 1.82, -0.15, 0.25], // s11 (4,1): invalid peak tok 3; valid {2}
    12: [0.15, 1.88, 0.42, 1.14, -0.10, 0.60], // s12 (4,4): invalid peak tok 1; valid {3}
  };

  // Illustrative synthetic heap addresses for the Pointer Trie baseline view.
  var HEAP_ADDR = {
    0: '0x1040',
    1: '0x3C80',
    3: '0x7218',
    5: '0x9A60',
    7: '0x2B50',
    8: '0xE410',
    9: '0x5F08',
    10: '0xB1D0',
    11: '0x48E8',
    12: '0xC920',
  };

  // Faithful JS port of build_static_index() from youtube/static-constraint-decoding
  // (static_decoding/csr_utils.py).
  function buildStaticIndex(freshSids, vocabSize, denseLookupLayers) {
    var N = freshSids.length;
    var L = freshSids[0].length;
    var i, d, s, r;

    // 1. Level-0 start_mask: (V,) boolean mask
    var startMask = new Array(vocabSize);
    for (i = 0; i < vocabSize; i++) startMask[i] = false;
    for (i = 0; i < N; i++) startMask[freshSids[i][0]] = true;

    // 2. Vectorized trie node identification (is_new matrix on sorted SIDs)
    var isNew = [];
    for (i = 0; i < N; i++) {
      var row = new Array(L);
      if (i === 0) {
        for (d = 0; d < L; d++) row[d] = true;
      } else {
        var firstDiff = L;
        for (d = 0; d < L; d++) {
          if (freshSids[i][d] !== freshSids[i - 1][d]) {
            firstDiff = d;
            break;
          }
        }
        for (d = 0; d < L; d++) row[d] = firstDiff <= d;
      }
      isNew.push(row);
    }

    // 3. State ID assignment (Level-0 tokens map to token + 1; IDs 1..V)
    var stateIds = [];
    for (i = 0; i < N; i++) {
      var sRow = new Array(L - 1);
      sRow[0] = freshSids[i][0] + 1;
      for (d = 1; d < L - 1; d++) sRow[d] = 0;
      stateIds.push(sRow);
    }

    var depthIdRanges = [];
    var currentOffset = vocabSize + 1;
    var statePrefix = { 0: [] };
    for (i = 0; i < N; i++) {
      statePrefix[stateIds[i][0]] = [freshSids[i][0]];
    }

    for (d = 1; d < L - 1; d++) {
      var startId = currentOffset;
      var runningId = 0;
      for (i = 0; i < N; i++) {
        if (isNew[i][d]) {
          runningId = currentOffset++;
          statePrefix[runningId] = freshSids[i].slice(0, d + 1);
        }
        stateIds[i][d] = runningId;
      }
      depthIdRanges.push([startId, currentOffset]);
    }
    var numStates = currentOffset;

    // 4. Edge collection: (parent_id, token_id) -> child_id (0 = terminal leaf)
    var parents = [];
    var tokens = [];
    var children = [];
    var edgeDepths = [];
    var edgeParents = [];
    for (d = 1; d < L; d++) {
      for (i = 0; i < N; i++) {
        if (isNew[i][d]) {
          var pId = stateIds[i][d - 1];
          var tok = freshSids[i][d];
          var cId = d < L - 1 ? stateIds[i][d] : 0;
          parents.push(pId);
          tokens.push(tok);
          children.push(cId);
          edgeDepths.push(d);
          edgeParents.push(pId);
        }
      }
    }

    // 5. Dense specialization (V x V table for d_dense = 2)
    var denseMask = [];
    var denseStates = [];
    for (r = 0; r < vocabSize; r++) {
      var mRow = new Array(vocabSize);
      var dRow = new Array(vocabSize);
      for (i = 0; i < vocabSize; i++) {
        mRow[i] = false;
        dRow[i] = 0;
      }
      denseMask.push(mRow);
      denseStates.push(dRow);
    }
    if (denseLookupLayers === 2) {
      for (i = 0; i < N; i++) {
        var c0 = freshSids[i][0];
        var c1 = freshSids[i][1];
        denseMask[c0][c1] = true;
        denseStates[c0][c1] = stateIds[i][1];
      }
    }

    // 6. CSR indptr construction
    var counts = new Array(numStates);
    for (s = 0; s < numStates; s++) counts[s] = 0;
    for (i = 0; i < parents.length; i++) counts[parents[i]]++;

    var indptr = new Array(numStates + 1);
    indptr[0] = 0;
    for (s = 0; s < numStates; s++) {
      indptr[s + 1] = indptr[s] + counts[s];
    }

    // 7. Layer max branching factors (static compilation metadata)
    var rootBranch = 0;
    for (i = 0; i < vocabSize; i++) if (startMask[i]) rootBranch++;
    var l0Max = 0;
    for (s = 1; s <= vocabSize; s++) {
      if (counts[s] > l0Max) l0Max = counts[s];
    }
    var layerMaxBranches = [rootBranch, l0Max];
    for (i = 0; i < depthIdRanges.length; i++) {
      var lo = depthIdRanges[i][0];
      var hi = depthIdRanges[i][1];
      var dMax = 0;
      for (s = lo; s < hi; s++) if (counts[s] > dMax) dMax = counts[s];
      layerMaxBranches.push(dMax);
    }

    // 8. Final packing + OOB sentinel row of size V ([token = V, next = 0])
    var numRealEdges = tokens.length;
    var packedCsr = [];
    for (i = 0; i < numRealEdges; i++) {
      packedCsr.push({
        idx: i,
        token: tokens[i],
        nextState: children[i],
        parent: edgeParents[i],
        depth: edgeDepths[i],
        isPad: false,
      });
    }
    for (i = 0; i < vocabSize; i++) {
      packedCsr.push({
        idx: numRealEdges + i,
        token: vocabSize,
        nextState: 0,
        parent: null,
        depth: null,
        isPad: true,
      });
    }
    indptr.push(indptr[indptr.length - 1] + vocabSize);

    var prefixToState = { '': 0 };
    Object.keys(statePrefix).forEach(function (k) {
      var id = Number(k);
      prefixToState[statePrefix[id].join(',')] = id;
    });

    return {
      vocabSize: vocabSize,
      seqLen: L,
      denseLayers: denseLookupLayers,
      numStates: numStates,
      numRealEdges: numRealEdges,
      startMask: startMask,
      denseMask: denseMask,
      denseStates: denseStates,
      indptr: indptr,
      packedCsr: packedCsr,
      layerMaxBranches: layerMaxBranches,
      statePrefix: statePrefix,
      prefixToState: prefixToState,
      counts: counts,
    };
  }

  var IDX = buildStaticIndex(FRESH_SIDS, VOCAB_SIZE, DENSE_LAYERS);

  function logSoftmax(logits) {
    var maxL = -Infinity;
    var i;
    for (i = 0; i < logits.length; i++) {
      if (logits[i] > maxL) maxL = logits[i];
    }
    var sumExp = 0;
    for (i = 0; i < logits.length; i++) sumExp += Math.exp(logits[i] - maxL);
    var logZ = maxL + Math.log(sumExp);
    var out = new Array(logits.length);
    for (i = 0; i < logits.length; i++) out[i] = logits[i] - logZ;
    return out;
  }

  var LOG_PROBS = {};
  Object.keys(RAW_LOGITS_BY_STATE).forEach(function (k) {
    LOG_PROBS[k] = logSoftmax(RAW_LOGITS_BY_STATE[k]);
  });

  function stateIdOf(prefix) {
    if (prefix.length === 0 || prefix.length === 3) return 0;
    return IDX.prefixToState[prefix.join(',')];
  }

  function validChildren(prefix) {
    if (prefix.length === 0) {
      var res = [];
      for (var t = 0; t < VOCAB_SIZE; t++) {
        if (IDX.startMask[t]) res.push({ token: t, nextState: t + 1, csrIdx: null });
      }
      return res;
    }
    if (prefix.length >= SEQ_LEN) return [];
    var s = stateIdOf(prefix);
    var start = IDX.indptr[s];
    var end = IDX.indptr[s + 1];
    var out = [];
    for (var i = start; i < end; i++) {
      out.push({
        token: IDX.packedCsr[i].token,
        nextState: IDX.packedCsr[i].nextState,
        csrIdx: i,
      });
    }
    return out;
  }

  // Exact JS port of generate_and_apply_logprobs_mask (VNTK burst read).
  function vntkRead(stateId, limit) {
    var start = IDX.indptr[stateId];
    var end = IDX.indptr[stateId + 1];
    var actualLen = end - start;
    var slots = [];
    for (var off = 0; off < limit; off++) {
      var csrIdx = start + off;
      var entry = IDX.packedCsr[csrIdx];
      var tok = entry ? entry.token : VOCAB_SIZE;
      var nextState = entry ? entry.nextState : 0;
      var safeTok = Math.min(tok, VOCAB_SIZE - 1);
      slots.push({
        offset: off,
        csrIdx: csrIdx,
        token: tok,
        safeToken: safeTok,
        nextState: nextState,
        isPad: entry ? entry.isPad : true,
        valid: off < actualLen,
      });
    }
    return {
      stateId: stateId,
      start: start,
      end: end,
      actualLen: actualLen,
      limit: limit,
      slots: slots,
    };
  }

  function topValidTokens(stateId, validSet) {
    var lp = LOG_PROBS[stateId];
    return validSet.slice().sort(function (a, b) {
      return lp[b.token] - lp[a.token];
    });
  }

  function samePrefix(a, b) {
    if (a.length !== b.length) return false;
    for (var i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
    return true;
  }

  function formatPrefix(p) {
    return p.length === 0 ? 'root' : '(' + p.join(', ') + ')';
  }

  function cumScore(seq) {
    var total = 0;
    var s = 0;
    for (var t = 0; t < seq.length; t++) {
      var lp = LOG_PROBS[s];
      if (!lp) break;
      total += lp[seq[t]];
      if (t === 0) s = seq[0] + 1;
      else if (t === 1) s = IDX.denseStates[seq[0]][seq[1]];
    }
    return total;
  }

  // Pair companion beams of differing branch degrees to highlight branchless masking
  var PARTNER_L0 = { 0: [2], 2: [4], 4: [2] };
  var PARTNER_L1 = {
    '0,2': [2, 0],
    '2,0': [2, 3],
    '2,3': [4, 4],
    '2,5': [0, 2],
    '4,1': [2, 3],
    '4,4': [2, 3],
  };

  function pickPartnerLeaf(sid) {
    var key = sid.slice(0, 2).join(',');
    var otherL1 = PARTNER_L1[key] || [4, 4];
    var best = topValidTokens(stateIdOf(otherL1), validChildren(otherL1))[0];
    return otherL1.concat([best.token]);
  }

  function findEdgeIdx(parentState, token) {
    var lo = IDX.indptr[parentState];
    var hi = IDX.indptr[parentState + 1];
    for (var i = lo; i < hi; i++) {
      if (IDX.packedCsr[i].token === token) return i;
    }
    return -1;
  }

  // ---------- Precomputed SVG Prefix Trie Geometry ----------
  var COL_X = { root: 32, l0: 130, l1: 248, leaf: 356 };
  var LEAF_Y = [54, 86, 126, 158, 190, 222, 260, 298];

  var SVG_L1_NODES = [
    { state: 7, prefix: [0, 2], y: 70 },
    { state: 8, prefix: [2, 0], y: 126 },
    { state: 9, prefix: [2, 3], y: 174 },
    { state: 10, prefix: [2, 5], y: 222 },
    { state: 11, prefix: [4, 1], y: 260 },
    { state: 12, prefix: [4, 4], y: 298 },
  ];

  var SVG_L0_NODES = [
    { state: 1, prefix: [0], y: 70 },
    { state: 3, prefix: [2], y: 174 },
    { state: 5, prefix: [4], y: 279 },
  ];

  var SVG_L0_Y = { 0: 70, 2: 174, 4: 279 };
  var SVG_L1_Y = {
    '0,2': 70,
    '2,0': 126,
    '2,3': 174,
    '2,5': 222,
    '4,1': 260,
    '4,4': 298,
  };

  function bezierPath(x1, y1, x2, y2) {
    var mx = (x1 + x2) / 2;
    return 'M' + x1 + ' ' + y1 + ' C' + mx + ' ' + y1 + ' ' + mx + ' ' + y2 + ' ' + x2 + ' ' + y2;
  }

  // ---------- Mount ----------
  function mount(rootEl) {
    // Opens on the core sparse CSR step (t = 2, VNTK burst-read) with B = 2:
    // B0 = (2, 3) [s9, len 2] and B1 = (4, 4) [s12, len 1 -> OOB pad slot 14].
    var state = {
      mode: 'static',
      beamCount: 2,
      step: 2,
      beams: [[2, 3], [4, 4]],
      showDenseTable: false,
      playing: false,
      timerId: null,
    };

    rootEl.innerHTML = '';
    var host = document.createElement('div');
    host.className = 'sd-root';
    host.setAttribute('role', 'region');
    host.setAttribute('aria-label', 'Interactive STATIC constrained decoding figure');

    var plate = document.createElement('div');
    plate.className = 'sd-plate';

    var barEl = document.createElement('div');
    barEl.className = 'sd-bar';
    var subbarEl = document.createElement('div');
    subbarEl.className = 'sd-subbar';
    var catalogEl = document.createElement('div');
    catalogEl.className = 'sd-catalog';
    var narrEl = document.createElement('p');
    narrEl.className = 'sd-narration';
    narrEl.setAttribute('aria-live', 'polite');
    narrEl.setAttribute('aria-atomic', 'true');
    var stageEl = document.createElement('div');
    stageEl.className = 'sd-stage';
    var maskEl = document.createElement('div');
    maskEl.className = 'sd-mask-band';
    var captionEl = document.createElement('div');
    captionEl.className = 'sd-caption';

    plate.appendChild(barEl);
    plate.appendChild(subbarEl);
    plate.appendChild(catalogEl);
    plate.appendChild(narrEl);
    plate.appendChild(stageEl);
    plate.appendChild(maskEl);
    plate.appendChild(captionEl);
    host.appendChild(plate);
    rootEl.appendChild(host);

    // Quiet single-line editorial figure caption (verified KDD '26 numbers, zero stars/citations)
    captionEl.innerHTML =
      '<p class="sd-caption-text">' +
        'Illustrative catalog: 8 Semantic IDs (<em>V</em>&thinsp;=&thinsp;6, <em>L</em>&thinsp;=&thinsp;3; synthetic <code>log_softmax</code> scores). ' +
        'On Google TPU v6e with 20M fresh items: <strong>+0.033 ms/step</strong> (0.25% inference), ' +
        '<strong>948&times;</strong> faster than CPU trie (+31.3 ms), <strong>47&ndash;1033&times;</strong> over binary-search PPV, ' +
        '<em>O</em>(1) I/O &mdash; Su et al., KDD &rsquo;26.' +
      '</p>' +
      '<div class="sd-caption-links">' +
        '<a class="sd-link" href="https://arxiv.org/abs/2602.22647" target="_blank" rel="noopener noreferrer">arXiv:2602.22647</a>' +
        '<span aria-hidden="true">&middot;</span>' +
        '<a class="sd-link" href="https://github.com/youtube/static-constraint-decoding" target="_blank" rel="noopener noreferrer">Code</a>' +
      '</div>';

    function stopPlay() {
      if (state.timerId !== null) {
        window.clearInterval(state.timerId);
        state.timerId = null;
      }
      state.playing = false;
    }

    function activeBeams() {
      return state.beamCount === 1 ? [state.beams[0]] : [state.beams[0], state.beams[1]];
    }

    function advanceOneStep() {
      if (state.step === 0) {
        var rootKids = topValidTokens(0, validChildren([]));
        state.beams = [[rootKids[0].token], [rootKids[1].token]];
        state.step = 1;
      } else if (state.step === 1) {
        var next0 = state.beams[0].concat([
          topValidTokens(stateIdOf(state.beams[0]), validChildren(state.beams[0]))[0].token,
        ]);
        var next1 = state.beams[1].concat([
          topValidTokens(stateIdOf(state.beams[1]), validChildren(state.beams[1]))[0].token,
        ]);
        if (samePrefix(next0, next1)) next1 = PARTNER_L1[next0.join(',')] || [4, 4];
        state.beams = [next0, next1];
        state.step = 2;
      } else if (state.step === 2) {
        var l0 = state.beams[0].concat([
          topValidTokens(stateIdOf(state.beams[0]), validChildren(state.beams[0]))[0].token,
        ]);
        var l1 = state.beams[1].concat([
          topValidTokens(stateIdOf(state.beams[1]), validChildren(state.beams[1]))[0].token,
        ]);
        if (samePrefix(l0, l1)) l1 = pickPartnerLeaf(l0);
        state.beams = [l0, l1];
        state.step = 3;
      } else {
        state.beams = [[], []];
        state.step = 0;
      }
    }

    function jumpToStep(target) {
      stopPlay();
      if (target === state.step) return;
      if (target === 0) {
        state.beams = [[], []];
        state.step = 0;
      } else if (target < state.step) {
        var p0 = state.beams[0].slice(0, target);
        var p1 = state.beams[1].slice(0, target);
        if (samePrefix(p0, p1)) {
          if (target === 1) p1 = PARTNER_L0[p0[0]] || [4];
          if (target === 2) p1 = PARTNER_L1[p0.join(',')] || [4, 4];
        }
        state.beams = [p0, p1];
        state.step = target;
      } else {
        while (state.step < target) advanceOneStep();
      }
      render();
    }

    function selectToken(beamIdx, tok) {
      stopPlay();
      if (state.step === 0) {
        if (!IDX.startMask[tok]) return;
        state.beams = [[tok], (PARTNER_L0[tok] || [2]).slice()];
        state.step = 1;
      } else if (state.step === 1) {
        var base = state.beams[beamIdx];
        if (!validChildren(base).some(function (k) { return k.token === tok; })) return;
        var chosen = base.concat([tok]);
        var otherIdx = 1 - beamIdx;
        var otherBase = state.beams[otherIdx];
        var otherKids = topValidTokens(stateIdOf(otherBase), validChildren(otherBase));
        var otherChosen = otherBase.concat([otherKids[0].token]);
        if (samePrefix(chosen, otherChosen)) otherChosen = PARTNER_L1[chosen.join(',')] || [4, 4];
        state.beams[beamIdx] = chosen;
        state.beams[otherIdx] = otherChosen;
        state.step = 2;
      } else if (state.step === 2) {
        var bPref = state.beams[beamIdx];
        if (!validChildren(bPref).some(function (k) { return k.token === tok; })) return;
        var doneA = bPref.concat([tok]);
        var oIdx = 1 - beamIdx;
        var oPref = state.beams[oIdx];
        var oKids = topValidTokens(stateIdOf(oPref), validChildren(oPref));
        var doneB = oPref.concat([oKids[0].token]);
        if (samePrefix(doneA, doneB)) doneB = pickPartnerLeaf(doneA);
        state.beams[beamIdx] = doneA;
        state.beams[oIdx] = doneB;
        state.step = 3;
      }
      render();
    }

    function focusPrefix(prefix) {
      stopPlay();
      if (prefix.length === 0) {
        state.step = 0;
        state.beams = [[], []];
      } else if (prefix.length === 1) {
        state.step = 1;
        state.beams = [prefix.slice(), (PARTNER_L0[prefix[0]] || [4]).slice()];
      } else if (prefix.length === 2) {
        state.step = 2;
        state.beams = [prefix.slice(), (PARTNER_L1[prefix.join(',')] || [4, 4]).slice()];
      } else {
        state.step = 3;
        state.beams = [prefix.slice(), pickPartnerLeaf(prefix)];
      }
      render();
    }

    function togglePlay() {
      if (state.playing) {
        stopPlay();
        render();
        return;
      }
      state.playing = true;
      if (state.step === 3) {
        state.step = 0;
        state.beams = [[], []];
      }
      render();
      state.timerId = window.setInterval(function () {
        if (!document.body.contains(rootEl)) { stopPlay(); return; }
        if (document.hidden) return;
        advanceOneStep();
        render(true);
      }, PLAY_INTERVAL_MS);
    }

    function getFocusKey() {
      var ae = document.activeElement;
      return (ae && host.contains(ae)) ? ae.getAttribute('data-sd-key') : null;
    }

    function restoreFocus(key) {
      if (!key) return;
      var target = host.querySelector('[data-sd-key="' + key + '"]');
      if (target && typeof target.focus === 'function') target.focus({ preventScroll: true });
    }

    function isReachable(sid, prefix) {
      for (var i = 0; i < prefix.length; i++) if (sid[i] !== prefix[i]) return false;
      return true;
    }

    // ---------- Rendering ----------
    function renderBar() {
      var isStatic = state.mode === 'static';
      barEl.innerHTML =
        '<div class="sd-tabs" role="group" aria-label="Decoding mode">' +
          '<button type="button" class="sd-tab" data-sd-act="mode" data-sd-val="static" ' +
            'data-sd-key="mode-static" aria-pressed="' + (isStatic ? 'true' : 'false') + '">Vectorized CSR (STATIC)</button>' +
          '<button type="button" class="sd-tab sd-tab--baseline" data-sd-act="mode" data-sd-val="trie" ' +
            'data-sd-key="mode-trie" aria-pressed="' + (!isStatic ? 'true' : 'false') + '">Pointer Trie (Baseline)</button>' +
        '</div>' +
        '<div class="sd-bar-right">' +
          '<div class="sd-beam-toggle" role="group" aria-label="Beam count">' +
            '<span class="sd-beam-lbl">Beams</span>' +
            '<button type="button" class="sd-seg-opt" data-sd-act="beams" data-sd-val="1" ' +
              'data-sd-key="beams-1" aria-pressed="' + (state.beamCount === 1 ? 'true' : 'false') + '">B=1</button>' +
            '<button type="button" class="sd-seg-opt" data-sd-act="beams" data-sd-val="2" ' +
              'data-sd-key="beams-2" aria-pressed="' + (state.beamCount === 2 ? 'true' : 'false') + '">B=2</button>' +
          '</div>' +
          '<span class="sd-sep" aria-hidden="true"></span>' +
          '<div class="sd-transport">' +
            '<button type="button" class="sd-action sd-action--primary" data-sd-act="step" data-sd-key="btn-step">' +
              (state.step === 3 ? 'Restart' : 'Step &rarr;') +
            '</button>' +
            '<button type="button" class="sd-action ' + (state.playing ? 'sd-action--active' : 'sd-action--ghost') + '" ' +
              'data-sd-act="play" data-sd-key="btn-play" aria-pressed="' + (state.playing ? 'true' : 'false') + '">' +
              (state.playing ? 'Pause' : 'Play') +
            '</button>' +
            '<button type="button" class="sd-action sd-action--ghost" data-sd-act="reset" data-sd-key="btn-reset">Reset</button>' +
          '</div>' +
        '</div>';
    }

    function renderSubbar() {
      var steps = [
        { s: 0, label: 't=0 · start_mask' },
        { s: 1, label: 't=1 · dense / CSR' },
        { s: 2, label: 't=2 · VNTK burst' },
        { s: 3, label: 'Output' },
      ];
      var sHtml = steps.map(function (it) {
        return (
          '<button type="button" class="sd-step-tab" data-sd-act="step-jump" data-sd-val="' + it.s + '" ' +
            'data-sd-key="step-' + it.s + '" aria-pressed="' + (state.step === it.s ? 'true' : 'false') + '">' +
            it.label +
          '</button>'
        );
      }).join('');

      var beams = activeBeams();
      var bHtml =
        '<span class="sd-beam-tag sd-beam-tag--b0">' +
          '<span class="sd-dot sd-dot--b0" aria-hidden="true"></span>' +
          'B0 ' + formatPrefix(beams[0]) + (state.step === 1 || state.step === 2 ? ' · s' + stateIdOf(beams[0]) : '') +
        '</span>';
      if (beams.length > 1) {
        bHtml +=
          '<span class="sd-beam-tag sd-beam-tag--b1">' +
            '<span class="sd-dot sd-dot--b1" aria-hidden="true"></span>' +
            'B1 ' + formatPrefix(beams[1]) + (state.step === 1 || state.step === 2 ? ' · s' + stateIdOf(beams[1]) : '') +
          '</span>';
      }

      subbarEl.innerHTML =
        '<div class="sd-steps" role="group" aria-label="Decoding step">' + sHtml + '</div>' +
        '<div class="sd-legend-inline">' + bHtml + '</div>';
    }

    function renderCatalog() {
      var beams = activeBeams();
      var chips = FRESH_SIDS.map(function (sid, idx) {
        var r0 = isReachable(sid, beams[0]);
        var r1 = beams.length > 1 ? isReachable(sid, beams[1]) : false;
        var cls = 'sd-sid';
        if (state.step === 3) {
          if (samePrefix(sid, beams[0])) cls += ' sd-sid--emit-b0';
          else if (beams.length > 1 && samePrefix(sid, beams[1])) cls += ' sd-sid--emit-b1';
          else cls += ' sd-sid--pruned';
        } else if (state.step > 0) {
          if (r0 && r1) cls += ' sd-sid--both';
          else if (r0) cls += ' sd-sid--b0';
          else if (r1) cls += ' sd-sid--b1';
          else cls += ' sd-sid--pruned';
        }
        return (
          '<button type="button" class="' + cls + '" data-sd-act="sid" data-sd-val="' + idx + '" ' +
            'data-sd-key="sid-' + idx + '" title="Inspect Semantic ID (' + sid.join(', ') + ')">' +
            '(' + sid.join(',') + ')' +
          '</button>'
        );
      }).join('');

      catalogEl.innerHTML =
        '<span class="sd-catalog-lbl">Catalog</span>' +
        '<div class="sd-catalog-list">' + chips + '</div>';
    }

    function renderNarration() {
      var beams = activeBeams();
      var isStatic = state.mode === 'static';
      var text = '';
      if (state.step === 0) {
        text = isStatic
          ? '<strong>Step 1 of 3 (c<sub>0</sub>):</strong> Read <code>start_mask</code> (1D boolean vector of length 6). Tokens <code>{0, 2, 4}</code> remain valid; <code>{1, 3, 5}</code> are masked to <code>&minus;&infin;</code>.'
          : '<strong>Step 1 of 3 (c<sub>0</sub>):</strong> Walk root child keys on host CPU to allow <code>{0, 2, 4}</code>, incurring an accelerator&harr;host synchronization barrier.';
      } else if (state.step === 1) {
        var k1 = IDX.layerMaxBranches[1];
        text = isStatic
          ? '<strong>Step 2 of 3 (c<sub>1</sub>):</strong> Dense fast-path reads <code>dense_mask[c<sub>0</sub>]</code> in <em>O</em>(1) (<code>d_dense = 2</code>). The equivalent <code>packed_csr</code> slice reads fixed width <code>K<sub>1</sub> = ' + k1 + '</code> per state.'
          : '<strong>Step 2 of 3 (c<sub>1</sub>):</strong> Chase scattered heap pointers across non-contiguous nodes with variable child-dictionary sizes.';
      } else if (state.step === 2) {
        var k2 = IDX.layerMaxBranches[2];
        var s0 = stateIdOf(beams[0]);
        var len0 = IDX.indptr[s0 + 1] - IDX.indptr[s0];
        if (isStatic) {
          if (beams.length > 1) {
            var s1 = stateIdOf(beams[1]);
            var len1 = IDX.indptr[s1 + 1] - IDX.indptr[s1];
            var padNote = (s0 === 12 || s1 === 12)
              ? ' Slot <code>[14]</code> lands in the safe padding row and is masked to <code>&minus;&infin;</code>.'
              : (len0 < k2 || len1 < k2) ? ' Speculative trailing slot is masked to <code>&minus;&infin;</code>.' : '';
            text = '<strong>Step 3 of 3 (c<sub>2</sub> &middot; VNTK):</strong> Burst-read <code>K<sub>2</sub> = ' + k2 + '</code> contiguous rows from <code>packed_csr</code> for <code>s' + s0 + '</code> (len ' + len0 + ') and <code>s' + s1 + '</code> (len ' + len1 + ').' + padNote;
          } else {
            text = '<strong>Step 3 of 3 (c<sub>2</sub> &middot; VNTK):</strong> Burst-read <code>K<sub>2</sub> = ' + k2 + '</code> contiguous rows from <code>packed_csr</code> for <code>s' + s0 + '</code> (len ' + len0 + ')' +
              (len0 < k2 ? '; trailing slot is masked to <code>&minus;&infin;</code>.' : '.');
          }
        } else {
          if (beams.length > 1) {
            var sB = stateIdOf(beams[1]);
            var lB = IDX.indptr[sB + 1] - IDX.indptr[sB];
            text = '<strong>Step 3 of 3 (c<sub>2</sub> &middot; Baseline):</strong> Variable-length CPU loop: <code>B0</code> visits ' + len0 + ' child' + (len0 === 1 ? '' : 'ren') + ', <code>B1</code> visits ' + lB + (len0 !== lB ? ' (branch divergence leaves the shorter lane idle).' : '.');
          } else {
            text = '<strong>Step 3 of 3 (c<sub>2</sub> &middot; Baseline):</strong> Dereference heap node <code>' + HEAP_ADDR[s0] + '</code> on host CPU, traversing ' + len0 + ' child key' + (len0 === 1 ? '' : 's') + ' before transferring the mask back to device.';
          }
        }
      } else {
        text = '<strong>Decoded output (terminal s0):</strong> ' +
          (beams.length === 2
            ? '<code>(' + beams[0].join(', ') + ')</code> and <code>(' + beams[1].join(', ') + ')</code>'
            : '<code>(' + beams[0].join(', ') + ')</code>') +
          ' &mdash; guaranteed valid inside the constrained catalog.';
      }
      narrEl.innerHTML = text;
    }

    function renderTrieSvg() {
      var beams = activeBeams();
      var b0 = beams[0];
      var b1 = beams.length > 1 ? beams[1] : null;
      var isTrieMode = state.mode === 'trie';
      var parts = [];

      var guides = [
        { x: COL_X.root, lbl: 'ROOT' },
        { x: COL_X.l0, lbl: 'c0 (L0)' },
        { x: COL_X.l1, lbl: 'c1 (L1)' },
        { x: COL_X.leaf + 22, lbl: 'c2 (SID)' },
      ];
      guides.forEach(function (g) {
        parts.push('<line class="sd-svg-guide" x1="' + g.x + '" y1="26" x2="' + g.x + '" y2="314"/>');
        parts.push('<text class="sd-svg-col" x="' + g.x + '" y="16" text-anchor="middle">' + g.lbl + '</text>');
      });

      // Faint pruned-root stub cue for {1, 3, 5}
      parts.push('<path class="sd-edge--pruned-root" d="M48 164 L74 146"/>');
      parts.push('<path class="sd-edge--pruned-root" d="M48 184 L74 202"/>');
      parts.push('<text x="62" y="140" font-family="var(--sd-mono)" font-size="7" fill="var(--sd-faint)" aria-hidden="true">1,3,5 &times;</text>');

      // Edges: Root -> L0
      SVG_L0_NODES.forEach(function (n) {
        var c0 = n.prefix[0];
        var dPath = bezierPath(COL_X.root + 15, 174, COL_X.l0 - 27, n.y);
        var b0Hit = state.step >= 1 && b0[0] === c0;
        var b1Hit = b1 && state.step >= 1 && b1[0] === c0;
        var cls = 'sd-edge';
        if (state.step === 0) cls += isTrieMode ? ' sd-edge--ptr-b0' : ' sd-edge--cand-b0';
        else if (b0Hit) cls += ' sd-edge--path-b0';
        else if (b1Hit) cls += ' sd-edge--path-b1';
        else cls += ' sd-edge--muted';
        parts.push('<path class="' + cls + '" d="' + dPath + '"/>');
        if (b0Hit && b1Hit) parts.push('<path class="sd-edge sd-edge--path-b1" d="' + dPath + '"/>');
      });

      // Edges: L0 -> L1
      SVG_L1_NODES.forEach(function (n) {
        var c0 = n.prefix[0];
        var c1 = n.prefix[1];
        var dPath = bezierPath(COL_X.l0 + 27, SVG_L0_Y[c0], COL_X.l1 - 27, n.y);
        var b0Path = state.step >= 2 && b0[0] === c0 && b0[1] === c1;
        var b1Path = b1 && state.step >= 2 && b1[0] === c0 && b1[1] === c1;
        var b0Cand = state.step === 1 && b0[0] === c0;
        var b1Cand = b1 && state.step === 1 && b1[0] === c0;
        var cls = 'sd-edge';
        if (b0Path) cls += ' sd-edge--path-b0';
        else if (b1Path) cls += ' sd-edge--path-b1';
        else if (b0Cand) cls += ' sd-edge--cand-b0';
        else if (b1Cand) cls += ' sd-edge--cand-b1';
        else if (state.step !== 0) cls += ' sd-edge--muted';
        parts.push('<path class="' + cls + '" d="' + dPath + '"/>');
      });

      // Edges: L1 -> Leaf
      FRESH_SIDS.forEach(function (sid, idx) {
        var py = SVG_L1_Y[sid[0] + ',' + sid[1]];
        var dPath = bezierPath(COL_X.l1 + 27, py, COL_X.leaf - 13, LEAF_Y[idx]);
        var b0Path = state.step === 3 && samePrefix(sid, b0);
        var b1Path = b1 && state.step === 3 && samePrefix(sid, b1);
        var b0Cand = state.step === 2 && b0[0] === sid[0] && b0[1] === sid[1];
        var b1Cand = b1 && state.step === 2 && b1[0] === sid[0] && b1[1] === sid[1];
        var cls = 'sd-edge';
        if (b0Path) cls += ' sd-edge--path-b0';
        else if (b1Path) cls += ' sd-edge--path-b1';
        else if (b0Cand) cls += ' sd-edge--cand-b0';
        else if (b1Cand) cls += ' sd-edge--cand-b1';
        else if (state.step !== 0) cls += ' sd-edge--muted';
        parts.push('<path class="' + cls + '" d="' + dPath + '"/>');
      });

      // Root node
      var rootActive = state.step === 0;
      parts.push(
        '<g class="sd-node-g" role="button" tabindex="0" data-sd-act="node" data-sd-val="" ' +
          'data-sd-key="node-root" aria-label="Root node, jump to step 0 (start_mask)">' +
          '<rect class="sd-node-box ' + (rootActive ? 'sd-node-box--active-b0' : 'sd-node-box--path-b0') + '" ' +
            'x="' + (COL_X.root - 15) + '" y="159" width="30" height="30" rx="15"/>' +
          '<text class="sd-node-tok ' + (rootActive ? 'sd-node-inv-b0' : '') + '" ' +
            'x="' + COL_X.root + '" y="178" text-anchor="middle">R</text>' +
          (isTrieMode ? '<text class="sd-node-addr" x="' + COL_X.root + '" y="199" text-anchor="middle">' + HEAP_ADDR[0] + '</text>' : '') +
        '</g>'
      );

      // L0 nodes (s1, s3, s5)
      SVG_L0_NODES.forEach(function (n) {
        var c0 = n.prefix[0];
        var active0 = state.step === 1 && b0[0] === c0;
        var active1 = b1 && state.step === 1 && b1[0] === c0;
        var path0 = state.step >= 2 && b0[0] === c0;
        var path1 = b1 && state.step >= 2 && b1[0] === c0;
        var boxCls = 'sd-node-box';
        var tokCls = 'sd-node-tok';
        var sidCls = 'sd-node-sid';
        if (active0) { boxCls += ' sd-node-box--active-b0'; tokCls += ' sd-node-inv-b0'; sidCls += ' sd-node-inv-b0'; }
        else if (active1) { boxCls += ' sd-node-box--active-b1'; tokCls += ' sd-node-inv-b1'; sidCls += ' sd-node-inv-b1'; }
        else if (path0) boxCls += ' sd-node-box--path-b0';
        else if (path1) boxCls += ' sd-node-box--path-b1';
        else if (state.step === 0) boxCls += ' sd-node-box--cand-b0';
        else { boxCls += ' sd-node-box--muted'; tokCls += ' sd-node-tok--muted'; }

        parts.push(
          '<g class="sd-node-g" role="button" tabindex="0" data-sd-act="node" data-sd-val="' + c0 + '" ' +
            'data-sd-key="node-' + c0 + '" aria-label="Prefix (' + c0 + '), state s' + n.state + ', degree ' + IDX.counts[n.state] + '">' +
            '<rect class="' + boxCls + '" x="' + (COL_X.l0 - 27) + '" y="' + (n.y - 11.5) + '" width="54" height="23" rx="3"/>' +
            '<text class="' + tokCls + '" x="' + (COL_X.l0 - 10) + '" y="' + (n.y + 3.8) + '" text-anchor="middle">' + c0 + '</text>' +
            '<text class="' + sidCls + '" x="' + (COL_X.l0 + 11) + '" y="' + (n.y + 3.2) + '" text-anchor="middle">s' + n.state + '</text>' +
            (isTrieMode ? '<text class="sd-node-addr" x="' + COL_X.l0 + '" y="' + (n.y + 20) + '" text-anchor="middle">' + HEAP_ADDR[n.state] + '</text>' : '') +
          '</g>'
        );
      });

      // L1 nodes (s7..s12)
      SVG_L1_NODES.forEach(function (n) {
        var key = n.prefix.join(',');
        var active0 = state.step === 2 && samePrefix(b0, n.prefix);
        var active1 = b1 && state.step === 2 && samePrefix(b1, n.prefix);
        var path0 = state.step === 3 && b0[0] === n.prefix[0] && b0[1] === n.prefix[1];
        var path1 = b1 && state.step === 3 && b1[0] === n.prefix[0] && b1[1] === n.prefix[1];
        var cand0 = state.step === 1 && b0[0] === n.prefix[0];
        var cand1 = b1 && state.step === 1 && b1[0] === n.prefix[0];
        var boxCls = 'sd-node-box';
        var tokCls = 'sd-node-tok';
        var sidCls = 'sd-node-sid';
        if (active0) { boxCls += ' sd-node-box--active-b0'; tokCls += ' sd-node-inv-b0'; sidCls += ' sd-node-inv-b0'; }
        else if (active1) { boxCls += ' sd-node-box--active-b1'; tokCls += ' sd-node-inv-b1'; sidCls += ' sd-node-inv-b1'; }
        else if (path0) boxCls += ' sd-node-box--path-b0';
        else if (path1) boxCls += ' sd-node-box--path-b1';
        else if (cand0) boxCls += ' sd-node-box--cand-b0';
        else if (cand1) boxCls += ' sd-node-box--cand-b1';
        else if (state.step !== 0) { boxCls += ' sd-node-box--muted'; tokCls += ' sd-node-tok--muted'; }

        parts.push(
          '<g class="sd-node-g" role="button" tabindex="0" data-sd-act="node" data-sd-val="' + key + '" ' +
            'data-sd-key="node-' + key.replace(',', '-') + '" aria-label="Prefix (' + n.prefix.join(', ') + '), state s' + n.state + ', degree ' + IDX.counts[n.state] + '">' +
            '<rect class="' + boxCls + '" x="' + (COL_X.l1 - 27) + '" y="' + (n.y - 11.5) + '" width="54" height="23" rx="3"/>' +
            '<text class="' + tokCls + '" x="' + (COL_X.l1 - 11) + '" y="' + (n.y + 3.8) + '" text-anchor="middle">' + n.prefix[1] + '</text>' +
            '<text class="' + sidCls + '" x="' + (COL_X.l1 + 11) + '" y="' + (n.y + 3.2) + '" text-anchor="middle">s' + n.state + '</text>' +
            (isTrieMode ? '<text class="sd-node-addr" x="' + COL_X.l1 + '" y="' + (n.y + 19.2) + '" text-anchor="middle">' + HEAP_ADDR[n.state] + '</text>' : '') +
          '</g>'
        );
      });

      // Leaf nodes
      FRESH_SIDS.forEach(function (sid, idx) {
        var y = LEAF_Y[idx];
        var emit0 = state.step === 3 && samePrefix(b0, sid);
        var emit1 = b1 && state.step === 3 && samePrefix(b1, sid);
        var cand0 = state.step === 2 && b0[0] === sid[0] && b0[1] === sid[1];
        var cand1 = b1 && state.step === 2 && b1[0] === sid[0] && b1[1] === sid[1];
        var boxCls = 'sd-node-box';
        var tokCls = 'sd-node-tok';
        var codeCls = 'sd-node-leaf';
        if (emit0) { boxCls += ' sd-node-box--active-b0'; tokCls += ' sd-node-inv-b0'; codeCls += ' sd-node-leaf--b0'; }
        else if (emit1) { boxCls += ' sd-node-box--active-b1'; tokCls += ' sd-node-inv-b1'; codeCls += ' sd-node-leaf--b1'; }
        else if (cand0) { boxCls += ' sd-node-box--cand-b0'; codeCls += ' sd-node-leaf--b0'; }
        else if (cand1) { boxCls += ' sd-node-box--cand-b1'; codeCls += ' sd-node-leaf--b1'; }
        else if (state.step !== 0) { boxCls += ' sd-node-box--muted'; tokCls += ' sd-node-tok--muted'; }

        parts.push(
          '<g class="sd-node-g" role="button" tabindex="0" data-sd-act="node" data-sd-val="' + sid.join(',') + '" ' +
            'data-sd-key="leaf-' + idx + '" aria-label="Semantic ID (' + sid.join(', ') + '), terminal state s0">' +
            '<rect class="' + boxCls + '" x="' + (COL_X.leaf - 13) + '" y="' + (y - 9.5) + '" width="26" height="19" rx="2.5"/>' +
            '<text class="' + tokCls + '" x="' + COL_X.leaf + '" y="' + (y + 3.4) + '" text-anchor="middle">' + sid[2] + '</text>' +
            '<text class="' + codeCls + '" x="' + (COL_X.leaf + 20) + '" y="' + (y + 3.3) + '">(' + sid.join(',') + ')</text>' +
          '</g>'
        );
      });

      return '<svg class="sd-svg" viewBox="0 0 434 328" role="group" aria-label="Prefix trie of 8 valid 3-token Semantic IDs">' +
        parts.join('') + '</svg>';
    }

    function renderNextTokenChips() {
      var beams = activeBeams();
      if (state.step === 3) {
        return (
          '<div class="sd-picker">' +
            '<div class="sd-picker-row--done">' +
              '<span class="sd-picker-lbl">Terminal state s0</span>' +
              '<button type="button" class="sd-text-btn" data-sd-act="step-jump" data-sd-val="2" data-sd-key="chip-back-2">&larr; Inspect CSR at t=2</button>' +
              '<button type="button" class="sd-text-btn" data-sd-act="reset" data-sd-key="chip-reset">Decode again</button>' +
            '</div>' +
          '</div>'
        );
      }
      if (state.step === 0) {
        var rBtns = [];
        for (var t = 0; t < VOCAB_SIZE; t++) {
          var ok = IDX.startMask[t];
          rBtns.push(
            '<button type="button" class="sd-tok ' + (ok ? '' : 'sd-tok--off') + '" ' +
              (ok ? 'data-sd-act="tok" data-sd-beam="0" data-sd-val="' + t + '" data-sd-key="chip-0-' + t + '"' : 'disabled') + '>' +
              t + (ok ? '<span class="sd-tok-sub">&rarr;s' + (t + 1) + '</span>' : '<span class="sd-tok-sub">&minus;&infin;</span>') +
            '</button>'
          );
        }
        return (
          '<div class="sd-picker">' +
            '<div class="sd-picker-row">' +
              '<span class="sd-picker-lbl sd-picker-lbl--b0">Pick c<sub>0</sub></span>' +
              rBtns.join('') +
            '</div>' +
          '</div>'
        );
      }

      var rows = beams.map(function (pref, bIdx) {
        var kidMap = {};
        validChildren(pref).forEach(function (k) { kidMap[k.token] = k.nextState; });
        var btns = [];
        for (var tok = 0; tok < VOCAB_SIZE; tok++) {
          var has = Object.prototype.hasOwnProperty.call(kidMap, tok);
          var cls = 'sd-tok' + (bIdx === 1 && has ? ' sd-tok--b1' : '') + (has ? '' : ' sd-tok--off');
          btns.push(
            '<button type="button" class="' + cls + '" ' +
              (has ? 'data-sd-act="tok" data-sd-beam="' + bIdx + '" data-sd-val="' + tok + '" data-sd-key="chip-' + bIdx + '-' + tok + '"' : 'disabled') + '>' +
              tok + (has ? '<span class="sd-tok-sub">&rarr;s' + kidMap[tok] + '</span>' : '<span class="sd-tok-sub">&minus;&infin;</span>') +
            '</button>'
          );
        }
        return (
          '<div class="sd-picker-row">' +
            '<span class="sd-picker-lbl sd-picker-lbl--b' + bIdx + '">B' + bIdx + ' &middot; s' + stateIdOf(pref) + '</span>' +
            btns.join('') +
          '</div>'
        );
      }).join('');

      return '<div class="sd-picker">' + rows + '</div>';
    }

    function renderDenseTableHtml(beams) {
      var head = '<tr><th>c<sub>0</sub>\\c<sub>1</sub></th>';
      for (var c = 0; c < VOCAB_SIZE; c++) head += '<th>' + c + '</th>';
      head += '</tr>';
      var body = '';
      for (var r = 0; r < VOCAB_SIZE; r++) {
        body += '<tr><th>' + r + '</th>';
        for (var col = 0; col < VOCAB_SIZE; col++) {
          var ok = IDX.denseMask[r][col];
          var st = IDX.denseStates[r][col];
          var cls = ok ? 'sd-dense-hit' : 'sd-dense-miss';
          if (state.step === 1 && ok) {
            if (beams[0][0] === r) cls = 'sd-dense-hit--b0';
            else if (beams.length > 1 && beams[1][0] === r) cls = 'sd-dense-hit--b1';
          }
          body += '<td class="' + cls + '">' + (ok ? 's' + st : '&middot;') + '</td>';
        }
        body += '</tr>';
      }
      return '<table class="sd-dense-table" aria-label="6 by 6 dense_states lookup table"><thead>' +
        head + '</thead><tbody>' + body + '</tbody></table>';
    }

    function renderStaticIndex() {
      var beams = activeBeams();
      var s0 = (state.step === 1 || state.step === 2) ? stateIdOf(beams[0]) : null;
      var s1 = (beams.length > 1 && (state.step === 1 || state.step === 2)) ? stateIdOf(beams[1]) : null;
      var kActive = state.step === 1 ? IDX.layerMaxBranches[1] : (state.step === 2 ? IDX.layerMaxBranches[2] : null);

      var read0 = s0 !== null ? vntkRead(s0, kActive) : null;
      var read1 = s1 !== null ? vntkRead(s1, kActive) : null;

      // 1. start_mask
      var startCells = '';
      for (var t = 0; t < VOCAB_SIZE; t++) {
        var valid = IDX.startMask[t];
        var b0Pick = state.step >= 1 && beams[0][0] === t;
        var b1Pick = beams.length > 1 && state.step >= 1 && beams[1][0] === t;
        if (valid) {
          var cls = 'sd-start-btn';
          if (state.step === 0) cls += ' sd-start--active';
          else if (b0Pick) cls += ' sd-start--b0';
          else if (b1Pick) cls += ' sd-start--b1';
          startCells +=
            '<button type="button" class="' + cls + '" data-sd-act="node" data-sd-val="' + t + '" ' +
              'data-sd-key="sm-' + t + '" title="start_mask[' + t + '] = True (&rarr; s' + (t + 1) + ')">' +
              '<span class="sd-c-idx">t=' + t + '</span>' +
              '<span class="sd-c-val">1</span>' +
            '</button>';
        } else {
          startCells +=
            '<div class="sd-start-cell sd-start--zero" title="start_mask[' + t + '] = False">' +
              '<span class="sd-c-idx">t=' + t + '</span>' +
              '<span class="sd-c-val">0</span>' +
            '</div>';
        }
      }

      // 2. dense_mask / dense_states
      var denseLine = '';
      if (state.step === 1) {
        denseLine = beams.map(function (b, bi) {
          var rowVals = IDX.denseStates[b[0]].map(function (st, tok) {
            return IDX.denseMask[b[0]][tok] ? tok + '&rarr;s' + st : '&middot;';
          }).join(', ');
          return 'B' + bi + ' dense_states[' + b[0] + '] = [' + rowVals + ']';
        }).join('<br/>');
      } else {
        denseLine = '<code>d_dense = 2</code> lookup tables (6&times;6) accelerate <code>c<sub>1</sub></code> in <em>O</em>(1).';
      }

      // 3. csr_indptr
      var validMap = { 1: [0], 3: [2], 5: [4], 7: [0, 2], 8: [2, 0], 9: [2, 3], 10: [2, 5], 11: [4, 1], 12: [4, 4] };
      var ipCells = '';
      for (var i = 0; i < IDX.indptr.length; i++) {
        var val = IDX.indptr[i];
        var isPad = i === IDX.indptr.length - 1;
        var isEmpty = i === 0 || i === 2 || i === 4 || i === 6;
        var isB0S = s0 === i, isB0E = s0 !== null && s0 + 1 === i;
        var isB1S = s1 === i, isB1E = s1 !== null && s1 + 1 === i;
        var mod = [];
        if (isPad) mod.push('sd-ip--pad');
        else if (isEmpty) mod.push('sd-ip--empty');
        if (isB0S) mod.push('sd-ip--b0-start');
        else if (isB1S) mod.push('sd-ip--b1-start');
        else if (isB0E) mod.push('sd-ip--b0-end');
        else if (isB1E) mod.push('sd-ip--b1-end');
        if ((isB0S || isB0E) && (isB1S || isB1E)) mod.push('sd-ip--shared');

        var lbl = isPad ? 'pad' : 's' + i;
        var pref = validMap[i];
        if (pref) {
          ipCells +=
            '<button type="button" class="sd-ip-btn ' + mod.join(' ') + '" data-sd-act="node" ' +
              'data-sd-val="' + pref.join(',') + '" data-sd-key="ip-' + i + '" ' +
              'title="State s' + i + ' ' + formatPrefix(pref) + ': indptr[' + i + ']=' + val + ', len=' + (IDX.indptr[i + 1] - val) + '">' +
              '<span class="sd-c-idx">' + lbl + '</span>' +
              '<span class="sd-c-val">' + val + '</span>' +
            '</button>';
        } else {
          ipCells +=
            '<div class="sd-ip-cell ' + mod.join(' ') + '" title="indptr[' + i + '] = ' + val + '">' +
              '<span class="sd-c-idx">' + lbl + '</span>' +
              '<span class="sd-c-val">' + val + '</span>' +
            '</div>';
        }
      }

      // Slice line above packed_csr
      var sliceHtml = '';
      if (read0) sliceHtml += '<span class="sd-slice-b0">B0 s' + s0 + ': [' + read0.start + '..' + read0.end + ') len=' + read0.actualLen + '/K=' + kActive + '</span>';
      if (read1) sliceHtml += '<span class="sd-slice-b1">B1 s' + s1 + ': [' + read1.start + '..' + read1.end + ') len=' + read1.actualLen + '/K=' + kActive + '</span>';
      if (state.step === 0) sliceHtml = '<span>At root &mdash; decoding uses start_mask</span>';
      else if (state.step === 3) {
        sliceHtml = beams.map(function (b, bi) {
          var e1 = findEdgeIdx(b[0] + 1, b[1]);
          var e2 = findEdgeIdx(IDX.denseStates[b[0]][b[1]], b[2]);
          return '<span class="sd-slice-b' + bi + '">B' + bi + ' edges: [' + e1 + '] &rarr; [' + e2 + ']</span>';
        }).join('');
      }

      // Slot highlight map
      var b0Map = {}, b1Map = {};
      if (read0) read0.slots.forEach(function (sl) { b0Map[sl.csrIdx] = sl.valid ? 'valid' : 'mask'; });
      if (read1) read1.slots.forEach(function (sl) { b1Map[sl.csrIdx] = sl.valid ? 'valid' : 'mask'; });
      if (state.step === 2) {
        var h0 = findEdgeIdx(beams[0][0] + 1, beams[0][1]);
        if (h0 >= 0 && !b0Map[h0]) b0Map[h0] = 'hist';
        if (beams.length > 1) {
          var h1 = findEdgeIdx(beams[1][0] + 1, beams[1][1]);
          if (h1 >= 0 && !b1Map[h1]) b1Map[h1] = 'hist';
        }
      } else if (state.step === 3) {
        var e0a = findEdgeIdx(beams[0][0] + 1, beams[0][1]);
        var e0b = findEdgeIdx(IDX.denseStates[beams[0][0]][beams[0][1]], beams[0][2]);
        if (e0a >= 0) b0Map[e0a] = 'hist';
        if (e0b >= 0) b0Map[e0b] = 'valid';
        if (beams.length > 1) {
          var e1a = findEdgeIdx(beams[1][0] + 1, beams[1][1]);
          var e1b = findEdgeIdx(IDX.denseStates[beams[1][0]][beams[1][1]], beams[1][2]);
          if (e1a >= 0) b1Map[e1a] = 'hist';
          if (e1b >= 0) b1Map[e1b] = 'valid';
        }
      }

      function slotHtml(entry) {
        var idx = entry.idx;
        var st0 = b0Map[idx] || null;
        var st1 = b1Map[idx] || null;
        var cls = ['sd-csr-cell'];
        if (entry.isPad) cls.push('sd-csr--pad');
        if (st0 === 'valid') cls.push('sd-csr--b0-valid');
        else if (st1 === 'valid') cls.push('sd-csr--b1-valid');
        else if (st0 === 'mask') cls.push('sd-csr--b0-mask');
        else if (st1 === 'mask') cls.push('sd-csr--b1-mask');
        else if (st0 === 'hist') cls.push('sd-csr--b0-hist');
        else if (st1 === 'hist') cls.push('sd-csr--b1-hist');
        if (st0 && st1) cls.push('sd-csr--dual');

        var tags = '';
        if (st0 === 'valid') tags += '<span class="sd-csr-tag sd-csr-tag--b0">B0</span>';
        else if (st0 === 'mask') tags += '<span class="sd-csr-tag sd-csr-tag--mask">&minus;&infin;</span>';
        else if (st0 === 'hist') tags += '<span class="sd-csr-tag sd-csr-tag--b0">&check;</span>';
        if (st1 === 'valid') tags += '<span class="sd-csr-tag sd-csr-tag--b1">B1</span>';
        else if (st1 === 'mask') tags += '<span class="sd-csr-tag sd-csr-tag--mask">&minus;&infin;</span>';
        else if (st1 === 'hist') tags += '<span class="sd-csr-tag sd-csr-tag--b1">&check;</span>';

        return (
          '<div class="' + cls.join(' ') + '" title="packed_csr[' + idx + '] = [' + entry.token + ', ' + entry.nextState + ']' + (entry.isPad ? ' (OOB pad)' : ' (parent s' + entry.parent + ')') + '">' +
            '<div class="sd-csr-top"><span>' + idx + '</span><span>' + tags + '</span></div>' +
            '<div class="sd-csr-pair">' + (entry.isPad ? 't=6, s0' : entry.token + ' &rarr; s' + entry.nextState) + '</div>' +
            '<div class="sd-csr-from">' + (entry.isPad ? 'pad' : 's' + entry.parent) + '</div>' +
          '</div>'
        );
      }

      var l0Cells = IDX.packedCsr.slice(0, 6).map(slotHtml).join('');
      var l1Cells = IDX.packedCsr.slice(6, 15).map(slotHtml).join('') +
        '<div class="sd-csr-cell sd-csr--pad" title="Remaining 5 OOB sentinel pad rows [15..19] = [6, 0]">' +
          '<div class="sd-csr-top"><span>15..19</span></div>' +
          '<div class="sd-csr-pair">+5 pad</div>' +
          '<div class="sd-csr-from">[6, 0]</div>' +
        '</div>';

      return (
        '<div class="sd-pane-head">' +
          '<h3 class="sd-pane-title">Flattened index</h3>' +
          '<span class="sd-pane-meta">layer_max_branches = (' + IDX.layerMaxBranches.join(', ') + ')</span>' +
        '</div>' +

        '<div class="sd-block">' +
          '<div class="sd-block-head">' +
            '<span class="sd-block-name">start_mask</span>' +
            '<span class="sd-block-meta">(6,) bool</span>' +
          '</div>' +
          '<div class="sd-strip">' + startCells + '</div>' +
        '</div>' +

        '<div class="sd-block">' +
          '<div class="sd-block-head">' +
            '<span class="sd-block-name">dense_mask / dense_states</span>' +
            '<button type="button" class="sd-text-btn" data-sd-act="toggle-dense" data-sd-key="dense-toggle" ' +
              'aria-expanded="' + (state.showDenseTable ? 'true' : 'false') + '">' +
              (state.showDenseTable ? 'Hide 6&times;6' : 'Show 6&times;6') +
            '</button>' +
          '</div>' +
          '<div class="sd-dense-note ' + (state.step === 1 ? 'sd-dense-note--active' : '') + '">' + denseLine + '</div>' +
          (state.showDenseTable ? renderDenseTableHtml(beams) : '') +
        '</div>' +

        '<div class="sd-block">' +
          '<div class="sd-block-head">' +
            '<span class="sd-block-name">csr_indptr</span>' +
            '<span class="sd-block-meta">(15,) int32 &middot; click state</span>' +
          '</div>' +
          '<div class="sd-ip-grid">' + ipCells + '</div>' +
        '</div>' +

        '<div class="sd-block">' +
          '<div class="sd-block-head">' +
            '<span class="sd-block-name">packed_csr</span>' +
            '<span class="sd-block-meta">(20, 2) [token, next_state]</span>' +
          '</div>' +
          '<div class="sd-slice-line">' + sliceHtml + '</div>' +
          '<div class="sd-csr-subhead"><span>L0 &rarr; L1 [0..5]</span><span>K<sub>1</sub> = 3</span></div>' +
          '<div class="sd-csr-grid sd-csr-grid--l0">' + l0Cells + '</div>' +
          '<div class="sd-csr-subhead"><span>L1 &rarr; leaf [6..13] + OOB pad [14..19]</span><span>K<sub>2</sub> = 2</span></div>' +
          '<div class="sd-csr-grid sd-csr-grid--l1">' + l1Cells + '</div>' +
          '<div class="sd-csr-legend">' +
            '<span class="sd-leg"><span class="sd-swatch sd-swatch--b0"></span>B0 valid</span>' +
            (state.beamCount === 2 ? '<span class="sd-leg"><span class="sd-swatch sd-swatch--b1"></span>B1 valid</span>' : '') +
            '<span class="sd-leg"><span class="sd-swatch sd-swatch--mask"></span>Masked slot (&minus;&infin;)</span>' +
          '</div>' +
        '</div>'
      );
    }

    function renderPointerTrie() {
      var beams = activeBeams();
      var activeStates = [];
      if (state.step === 0) activeStates.push({ b: 0, s: 0 });
      else if (state.step === 1 || state.step === 2) {
        beams.forEach(function (pref, bi) { activeStates.push({ b: bi, s: stateIdOf(pref) }); });
      }

      var nodeOrder = [0, 1, 3, 5, 7, 8, 9, 10, 11, 12];
      var heapHtml = nodeOrder.map(function (st) {
        var kids = validChildren(IDX.statePrefix[st] || []);
        var on0 = activeStates.some(function (a) { return a.b === 0 && a.s === st; });
        var on1 = activeStates.some(function (a) { return a.b === 1 && a.s === st; });
        var cls = 'sd-heap-cell' + (on0 ? ' sd-heap-cell--b0' : on1 ? ' sd-heap-cell--b1' : '');
        var dict = kids.map(function (k) {
          return k.token + ':' + (k.nextState === 0 ? 'leaf' : 's' + k.nextState);
        }).join(', ');
        return (
          '<div class="' + cls + '">' +
            '<div class="sd-heap-top"><span>' + HEAP_ADDR[st] + '</span><span>' + (st === 0 ? 'root' : 's' + st) + '</span></div>' +
            '<div class="sd-heap-dict">{' + dict + '}</div>' +
          '</div>'
        );
      }).join('') +
        '<div class="sd-heap-filler">10 non-contiguous heap dicts &middot; breaks HBM coalescing</div>';

      var laneHtml = '';
      if (state.step === 1 || state.step === 2) {
        var maxDeg = 0;
        var lens = beams.map(function (pref) {
          var s = stateIdOf(pref);
          var l = IDX.indptr[s + 1] - IDX.indptr[s];
          if (l > maxDeg) maxDeg = l;
          return l;
        });
        var cols = Math.max(maxDeg, 2);
        var rows = beams.map(function (pref, bi) {
          var kids = validChildren(pref);
          var cells = '';
          for (var c = 0; c < cols; c++) {
            cells += c < kids.length
              ? '<div class="sd-lane-item sd-lane-item--b' + bi + '">chk t=' + kids[c].token + '</div>'
              : '<div class="sd-lane-item sd-lane-item--idle">idle</div>';
          }
          return (
            '<div class="sd-lane-row">' +
              '<span class="sd-lane-tag">B' + bi + ' (s' + stateIdOf(pref) + ')</span>' +
              '<div class="sd-lane-slots" style="grid-template-columns:repeat(' + cols + ',minmax(0,1fr))">' + cells + '</div>' +
            '</div>'
          );
        }).join('');
        laneHtml =
          '<div class="sd-block">' +
            '<div class="sd-block-head">' +
              '<span class="sd-block-name">Loop divergence</span>' +
              '<span class="sd-block-meta">lengths: ' + lens.join(' vs ') + '</span>' +
            '</div>' +
            '<div class="sd-lanes">' + rows + '</div>' +
          '</div>';
      }

      return (
        '<div class="sd-pane-head">' +
          '<h3 class="sd-pane-title">Pointer trie memory</h3>' +
          '<span class="sd-pane-meta">non-contiguous heap nodes</span>' +
        '</div>' +
        '<p class="sd-ptr-note">' +
          '<strong>Baseline bottleneck:</strong> variable-length node dicts prevent static XLA/JIT shapes, break HBM burst coalescing via pointer-chasing, and force host&harr;accelerator synchronization every step.' +
        '</p>' +
        '<div class="sd-block">' +
          '<div class="sd-block-head">' +
            '<span class="sd-block-name">Allocated nodes</span>' +
            '<span class="sd-block-meta">illustrative addresses</span>' +
          '</div>' +
          '<div class="sd-heap-grid">' + heapHtml + '</div>' +
        '</div>' +
        laneHtml +
        '<div class="sd-block">' +
          '<div class="sd-block-head">' +
            '<span class="sd-block-name">Step latency (TPU v6e, 20M items)</span>' +
            '<span class="sd-block-meta">Table 1, arXiv:2602.22647v3</span>' +
          '</div>' +
          '<table class="sd-booktabs">' +
            '<thead><tr><th>Method</th><th>Overhead</th><th>% Inf.</th></tr></thead>' +
            '<tbody>' +
              '<tr class="sd-bt-static"><td>STATIC (Ours)</td><td>+0.033 ms</td><td>0.25%</td></tr>' +
              '<tr><td>PPV Approx.</td><td>+1.56 ms</td><td>11.9%</td></tr>' +
              '<tr><td>Hash Bitmap</td><td>+12.3 ms</td><td>94.0%</td></tr>' +
              '<tr class="sd-bt-trie"><td>CPU Trie</td><td>+31.3 ms</td><td>239%</td></tr>' +
              '<tr><td>PPV Exact</td><td>+34.1 ms</td><td>260%</td></tr>' +
            '</tbody>' +
          '</table>' +
        '</div>'
      );
    }

    function renderStage() {
      stageEl.innerHTML =
        '<div class="sd-pane sd-pane--trie">' +
          '<div class="sd-pane-head">' +
            '<h3 class="sd-pane-title">Prefix trie</h3>' +
            '<span class="sd-pane-meta">depth L = 3 &middot; click node</span>' +
          '</div>' +
          '<div class="sd-svg-frame">' + renderTrieSvg() + '</div>' +
          '<div class="sd-svg-note">' +
            '<span>node: token &middot; state ID (s#)</span>' +
            '<span>pruned at root: {1, 3, 5}</span>' +
          '</div>' +
          renderNextTokenChips() +
        '</div>' +
        '<div class="sd-pane sd-pane--index">' +
          (state.mode === 'static' ? renderStaticIndex() : renderPointerTrie()) +
        '</div>';
    }

    function renderMask() {
      var beams = activeBeams();
      var isStatic = state.mode === 'static';
      var title = isStatic ? 'Logit mask &amp; kernel trace' : 'Sequential host mask';
      var meta = isStatic
        ? 'zero host-device sync &middot; branchless where(mask, lp, &minus;&infin;)'
        : 'CPU sync per step &middot; variable-length loop';

      if (state.step === 3) {
        var doneCols = beams.map(function (seq, bi) {
          var sc = cumScore(seq);
          var e1 = findEdgeIdx(seq[0] + 1, seq[1]);
          var s1 = IDX.denseStates[seq[0]][seq[1]];
          var e2 = findEdgeIdx(s1, seq[2]);
          return (
            '<div class="sd-beam-col">' +
              '<div class="sd-beam-head">' +
                '<span class="sd-beam-name--b' + bi + '">Beam ' + bi + '</span>' +
                '<span class="sd-beam-meta">terminal s0 &middot; valid SID</span>' +
              '</div>' +
              '<div class="sd-done-row">' +
                '<span class="sd-done-sid sd-done-sid--b' + bi + '">(' + seq.join(', ') + ')</span>' +
                '<span class="sd-done-meta">&Sigma; log p = ' + sc.toFixed(2) + '</span>' +
              '</div>' +
              '<p class="sd-trace"><strong>Path:</strong> root &rarr; c<sub>0</sub>=' + seq[0] + ' (s' + (seq[0] + 1) + ') &rarr; c<sub>1</sub>=' + seq[1] + ' (csr[' + e1 + '], s' + s1 + ') &rarr; c<sub>2</sub>=' + seq[2] + ' (csr[' + e2 + '], s0)</p>' +
            '</div>'
          );
        }).join('');

        maskEl.innerHTML =
          '<div class="sd-pane-head">' +
            '<h3 class="sd-pane-title">' + title + '</h3>' +
            '<span class="sd-pane-meta">decoded output</span>' +
          '</div>' +
          '<div class="sd-beams ' + (beams.length === 2 ? 'sd-beams--two' : '') + '">' + doneCols + '</div>';
        return;
      }

      var list = state.step === 0 ? [beams[0]] : beams;
      var colsHtml = list.map(function (pref, bi) {
        var stId = state.step === 0 ? 0 : stateIdOf(pref);
        var lp = LOG_PROBS[stId];
        var probs = lp.map(function (v) { return Math.exp(v); });
        var maxP = Math.max.apply(null, probs);
        var rawArgmax = 0;
        for (var i = 1; i < VOCAB_SIZE; i++) if (lp[i] > lp[rawArgmax]) rawArgmax = i;

        var validMap = {};
        validChildren(pref).forEach(function (k) { validMap[k.token] = k; });
        var bestTok = -1, bestLp = -Infinity;
        for (var j = 0; j < VOCAB_SIZE; j++) {
          if (validMap[j] && lp[j] > bestLp) { bestLp = lp[j]; bestTok = j; }
        }

        var cells = '';
        for (var tok = 0; tok < VOCAB_SIZE; tok++) {
          var ok = Boolean(validMap[tok]);
          var isPeak = !ok && tok === rawArgmax;
          var isTop = ok && tok === bestTok;
          var pct = Math.max(8, Math.round((probs[tok] / maxP) * 100));
          var cls = 'sd-mask-cell';
          if (ok) {
            cls += bi === 1 ? ' sd-mask-cell--b1' : ' sd-mask-cell--b0';
            if (isTop) cls += bi === 1 ? ' sd-mask-cell--b1-top' : ' sd-mask-cell--b0-top';
          } else {
            cls += ' sd-mask-cell--block';
            if (isPeak) cls += ' sd-mask-cell--peak';
          }
          var barCls = ok
            ? (bi === 1 ? 'sd-m-bar--b1' : 'sd-m-bar--b0')
            : (isPeak ? 'sd-m-bar--peak' : 'sd-m-bar--off');
          var flag = isPeak
            ? '<span class="sd-m-flag sd-m-flag--peak">pruned max</span>'
            : isTop ? '<span class="sd-m-flag">top valid</span>'
            : ok ? '<span class="sd-m-flag">valid</span>'
            : '<span class="sd-m-flag">masked</span>';

          cells +=
            '<button type="button" class="' + cls + '" ' +
              (ok
                ? 'data-sd-act="tok" data-sd-beam="' + bi + '" data-sd-val="' + tok + '" data-sd-key="mask-' + bi + '-' + tok + '" title="Pick valid token ' + tok + ' (log p = ' + lp[tok].toFixed(2) + ')"'
                : 'disabled title="Token ' + tok + ' masked to -inf (raw log p = ' + lp[tok].toFixed(2) + ')"') + '>' +
              '<span class="sd-m-tok">t=' + tok + '</span>' +
              '<span class="sd-m-track" aria-hidden="true"><span class="sd-m-bar ' + barCls + '" style="width:' + pct + '%"></span></span>' +
              '<span class="sd-m-raw">raw ' + lp[tok].toFixed(2) + '</span>' +
              (ok
                ? '<span class="sd-m-out sd-m-out--b' + bi + '">' + lp[tok].toFixed(2) + '</span>'
                : '<span class="sd-m-out sd-m-out--inf">&minus;&infin;</span>') +
              flag +
            '</button>';
        }

        var trace = '';
        if (state.step === 0) {
          var smStr = IDX.startMask.map(function (v) { return v ? 'T' : 'F'; }).join(',');
          trace = isStatic
            ? '<strong>start_mask:</strong> [' + smStr + '] &rarr; where(start_mask, lp, &minus;&infin;), next s = tok + 1'
            : '<strong>CPU walk:</strong> root.children = {0, 2, 4} &rarr; host mask writeback';
        } else if (state.step === 1) {
          var r1 = vntkRead(stId, IDX.layerMaxBranches[1]);
          trace = isStatic
            ? '<strong>dense_mask[' + pref[0] + ']</strong> O(1) &nbsp;|&nbsp; CSR eq: gather [' + r1.slots.map(function (x) { return x.csrIdx; }).join(',') + '] valid [' + r1.slots.map(function (x) { return x.valid ? 'T' : 'F'; }).join(',') + ']'
            : '<strong>CPU walk (' + HEAP_ADDR[stId] + '):</strong> loop ' + r1.actualLen + ' child key' + (r1.actualLen === 1 ? '' : 's') + ' on host';
        } else {
          var r2 = vntkRead(stId, IDX.layerMaxBranches[2]);
          var hasPad = r2.slots.some(function (x) { return x.isPad; });
          trace = isStatic
            ? '<strong>VNTK(s' + stId + ', K<sub>2</sub>=2):</strong> start=' + r2.start + ', len=' + r2.actualLen + ' &rarr; gather [' + r2.slots.map(function (x) { return x.csrIdx; }).join(',') + '] tok [' + r2.slots.map(function (x) { return x.isPad ? x.token + '(pad)' : x.token; }).join(',') + ']' + (hasPad ? ' clip [' + r2.slots.map(function (x) { return x.safeToken; }).join(',') + ']' : '') + ' valid [' + r2.slots.map(function (x) { return x.valid ? 'T' : 'F'; }).join(',') + ']'
            : '<strong>CPU walk (' + HEAP_ADDR[stId] + '):</strong> deref &amp; iterate ' + r2.actualLen + ' of max ' + IDX.layerMaxBranches[2] + ' children';
        }

        var bTitle = state.step === 0
          ? (state.beamCount === 2 ? 'Root distribution (top-2 beams)' : 'Beam 0 (root)')
          : 'Beam ' + bi + ' &middot; ' + formatPrefix(pref);
        var bMeta = state.step === 0
          ? '3/6 valid'
          : 's' + stId + ' &middot; ' + Object.keys(validMap).length + '/6 valid';

        return (
          '<div class="sd-beam-col">' +
            '<div class="sd-beam-head">' +
              '<span class="sd-beam-name--b' + bi + '">' + bTitle + '</span>' +
              '<span class="sd-beam-meta">' + bMeta + '</span>' +
            '</div>' +
            '<div class="sd-mask-strip">' + cells + '</div>' +
            '<p class="sd-trace">' + trace + '</p>' +
          '</div>'
        );
      }).join('');

      maskEl.innerHTML =
        '<div class="sd-pane-head">' +
          '<h3 class="sd-pane-title">' + title + '</h3>' +
          '<span class="sd-pane-meta">' + meta + '</span>' +
        '</div>' +
        '<div class="sd-beams ' + (list.length === 2 ? 'sd-beams--two' : '') + '">' + colsHtml + '</div>';
    }

    function render(isAuto) {
      var fk = isAuto ? null : getFocusKey();
      renderBar();
      renderSubbar();
      renderCatalog();
      renderNarration();
      renderStage();
      renderMask();
      if (fk) restoreFocus(fk);
    }

    // ---------- Delegated Events ----------
    function handleAction(target) {
      var act = target.getAttribute('data-sd-act');
      var val = target.getAttribute('data-sd-val');
      if (!act) return;
      if (act === 'mode') {
        if (val === 'static' || val === 'trie') { state.mode = val; render(); }
      } else if (act === 'beams') {
        var nextB = val === '1' ? 1 : 2;
        if (nextB !== state.beamCount) {
          state.beamCount = nextB;
          if (nextB === 2 && state.step > 0 && samePrefix(state.beams[0], state.beams[1])) {
            if (state.step === 1) state.beams[1] = PARTNER_L0[state.beams[0][0]] || [4];
            else if (state.step === 2) state.beams[1] = PARTNER_L1[state.beams[0].join(',')] || [4, 4];
            else state.beams[1] = pickPartnerLeaf(state.beams[0]);
          }
          render();
        }
      } else if (act === 'step-jump') {
        jumpToStep(Number(val));
      } else if (act === 'step') {
        stopPlay(); advanceOneStep(); render();
      } else if (act === 'play') {
        togglePlay();
      } else if (act === 'reset') {
        stopPlay(); state.step = 0; state.beams = [[], []]; render();
      } else if (act === 'toggle-dense') {
        state.showDenseTable = !state.showDenseTable; render();
      } else if (act === 'sid') {
        var sid = FRESH_SIDS[Number(val)];
        if (sid) {
          if (state.step === 3 && samePrefix(state.beams[0], sid)) focusPrefix(sid.slice(0, 2));
          else focusPrefix(sid);
        }
      } else if (act === 'node') {
        focusPrefix(val === '' ? [] : val.split(',').map(Number));
      } else if (act === 'tok') {
        selectToken(Number(target.getAttribute('data-sd-beam') || 0), Number(val));
      }
    }

    host.addEventListener('click', function (ev) {
      var target = ev.target && ev.target.closest ? ev.target.closest('[data-sd-act]') : null;
      if (!target || target.hasAttribute('disabled')) return;
      handleAction(target);
    });

    host.addEventListener('keydown', function (ev) {
      if (ev.key !== 'Enter' && ev.key !== ' ') return;
      var target = ev.target && ev.target.closest ? ev.target.closest('[data-sd-act]') : null;
      if (!target || target.tagName === 'BUTTON' || target.tagName === 'A') return;
      ev.preventDefault();
      handleAction(target);
    });

    render(true);
  }

  // ==========================================================================
  // Hero Kinetic Morph — Living `Prefix Trie <-> Vectorized CSR` (#hero-morph-root)
  // Real 3-level tree (23 nodes: 1 root + 3 L0 + 7 L1 + 12 L2 leaves, 19 edges
  // + 2 padding sentinel cells = 21 flat CSR slots). Every tree node and edge
  // smoothly interpolates on damped spring physics between branching trie layout
  // (t = 0) and flat contiguous CSR accelerator lanes (t = 1).
  // ==========================================================================
  function mountHeroMorph(rootEl) {
    // 23-node topology (real branching tree with uneven degrees 1, 2, 3)
    var L0_COUNTS = [2, 3, 2];                // sum = 7 L1 nodes
    var L1_COUNTS = [2, 1, 1, 3, 2, 2, 1];    // sum = 12 L2 leaves
    var TOTAL_CSR_SLOTS = 21;                 // 7 (L0->L1) + 12 (L1->L2) + 2 OOB pad
    var ACTIVE_L0 = 2;                        // middle L0 branch (deg 3)
    var ACTIVE_L1 = 7;                        // middle L1 state (deg 3 -> leaves 15,16,17)
    var ACTIVE_LEAVES = { 15: true, 16: true, 17: true };

    var nodes = []; // id, depth, parent, active, deg, slotIdx, jitterX
    nodes.push({ id: 0, depth: 0, parent: -1, active: true, deg: 3, csrSlot: -1, jx: 0 });
    var l0Jitter = [-0.014, 0.012, -0.008];
    var i, k, p;
    for (i = 0; i < 3; i++) {
      nodes.push({
        id: 1 + i,
        depth: 1,
        parent: 0,
        active: (1 + i) === ACTIVE_L0,
        deg: L0_COUNTS[i],
        csrSlot: -1,
        jx: l0Jitter[i],
      });
    }
    var l1Jitter = [-0.022, 0.024, -0.016, 0.008, 0.030, -0.014, 0.018];
    var l1Id = 4;
    var edgeL0L1 = []; // CSR slots [0..6]
    for (i = 0; i < 3; i++) {
      p = 1 + i;
      for (k = 0; k < L0_COUNTS[i]; k++) {
        var idxL1 = l1Id - 4;
        var slot = edgeL0L1.length;
        nodes.push({
          id: l1Id,
          depth: 2,
          parent: p,
          active: l1Id === ACTIVE_L1,
          deg: L1_COUNTS[idxL1],
          csrSlot: slot,
          jx: l1Jitter[idxL1],
        });
        edgeL0L1.push({ parent: p, child: l1Id, slot: slot, active: l1Id === ACTIVE_L1 });
        l1Id++;
      }
    }
    var leafJitter = [-0.014, 0.016, -0.004, -0.020, 0.012, -0.006, 0.022, -0.012, 0.018, -0.016, 0.008, -0.004];
    var l2Id = 11;
    var edgeL1L2 = []; // CSR slots [7..18]
    for (i = 0; i < 7; i++) {
      p = 4 + i;
      for (k = 0; k < L1_COUNTS[i]; k++) {
        var slot2 = 7 + edgeL1L2.length;
        var isAct = p === ACTIVE_L1;
        nodes.push({
          id: l2Id,
          depth: 3,
          parent: p,
          active: isAct,
          deg: 0,
          csrSlot: slot2,
          jx: leafJitter[l2Id - 11],
        });
        edgeL1L2.push({ parent: p, child: l2Id, slot: slot2, active: isAct });
        l2Id++;
      }
    }

    // Trie normalized vertical y coordinates in [0.16, 0.87] with clean subtree cluster gaps
    var leafYNorm = [];
    var rowCursor = 0;
    var weights = [
      // cluster 0 (L0=1): leaves [0,1] (under 4), [2] (under 5)
      0, 0.85, 1.9,
      // cluster 1 (L0=2): [3] (under 6), [4,5,6] (under 7), [7,8] (under 8)
      3.25, 4.35, 5.18, 6.01, 7.1, 7.95,
      // cluster 2 (L0=3): [9,10] (under 9), [11] (under 10)
      9.3, 10.15, 11.2,
    ];
    for (i = 0; i < 12; i++) {
      leafYNorm.push(0.17 + (weights[i] / 11.2) * 0.69);
    }
    void rowCursor;
    for (i = 0; i < 12; i++) nodes[11 + i].ty = leafYNorm[i];
    // Bottom-up centroids for L1, L0, root
    var cStart = 11;
    for (i = 0; i < 7; i++) {
      var cnt = L1_COUNTS[i], sum = 0;
      for (k = 0; k < cnt; k++) sum += nodes[cStart + k].ty;
      nodes[4 + i].ty = sum / cnt;
      cStart += cnt;
    }
    cStart = 4;
    for (i = 0; i < 3; i++) {
      var cnt0 = L0_COUNTS[i], sum0 = 0;
      for (k = 0; k < cnt0; k++) sum0 += nodes[cStart + k].ty;
      nodes[1 + i].ty = sum0 / cnt0;
      cStart += cnt0;
    }
    nodes[0].ty = (nodes[1].ty + nodes[2].ty + nodes[3].ty) / 3;

    // Assign per-node stagger lag & gentle flight-arc offset for organic choreography
    var depthBaseX = [0.028, 0.295, 0.615, 0.942];
    for (i = 0; i < nodes.length; i++) {
      var nd = nodes[i];
      nd.tx = depthBaseX[nd.depth] + nd.jx * (nd.depth === 3 ? 0.65 : 1);
      if (nd.depth === 0) { nd.lag = 0.0; nd.arc = -10; }
      else if (nd.depth === 1) { nd.lag = 0.04 + (nd.id - 1) * 0.025; nd.arc = (nd.id % 2 ? -14 : 12); }
      else if (nd.depth === 2) { nd.lag = 0.08 + ((nd.id - 4) / 6) * 0.09; nd.arc = (nd.id % 2 ? -18 : 16); }
      else { nd.lag = 0.12 + ((nd.id - 11) / 11) * 0.14; nd.arc = ((nd.id - 11) % 2 ? 15 : -14); }
    }

    // Build DOM cleanly inside #hero-morph-root
    rootEl.innerHTML = '';
    var fig = document.createElement('figure');
    fig.className = 'sd-hm';
    fig.setAttribute('aria-label', 'Interactive animation comparing Prefix Trie traversal and Vectorized CSR matrix layout');

    var stage = document.createElement('div');
    stage.className = 'sd-hm-stage';
    var canvas = document.createElement('canvas');
    canvas.className = 'sd-hm-canvas';
    canvas.setAttribute('aria-hidden', 'true');
    stage.appendChild(canvas);

    var bar = document.createElement('figcaption');
    bar.className = 'sd-hm-bar';
    bar.innerHTML =
      '<div class="sd-hm-controls" role="group" aria-label="Toggle trie or vectorized CSR layout">' +
        '<button type="button" class="sd-hm-btn" data-sd-hm="0" data-sd-key="hm-trie" aria-pressed="false">Prefix Trie</button>' +
        '<span class="sd-hm-track" aria-hidden="true"><span class="sd-hm-fill"></span><span class="sd-hm-thumb"></span></span>' +
        '<button type="button" class="sd-hm-btn" data-sd-hm="1" data-sd-key="hm-csr" aria-pressed="true">Vectorized CSR</button>' +
        '<span class="sd-hm-hint">hover or click</span>' +
      '</div>' +
      '<a class="sd-hm-link" href="#systems-lab">Interactive lab &darr;</a>';

    var srLive = document.createElement('span');
    srLive.className = 'sd-hm-sr';
    srLive.setAttribute('aria-live', 'polite');

    fig.appendChild(stage);
    fig.appendChild(bar);
    fig.appendChild(srLive);
    rootEl.appendChild(fig);

    var btnTrie = bar.querySelector('[data-sd-hm="0"]');
    var btnCsr = bar.querySelector('[data-sd-hm="1"]');
    var trackFill = bar.querySelector('.sd-hm-fill');
    var trackThumb = bar.querySelector('.sd-hm-thumb');
    var ctx = canvas.getContext('2d');
    if (!ctx) return;

    var prefersReduced = Boolean(
      window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches
    );

    // Theme-aware color cache refreshed on data-theme mutations
    var probeCtx = null;
    function toRGBA(cssColor, fallbackRgb) {
      if (!cssColor) return fallbackRgb;
      var s = cssColor.trim();
      var m = s.match(/^rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)/);
      if (m) return [Number(m[1]), Number(m[2]), Number(m[3])];
      var hx = s.match(/^#([0-9a-f]{3}|[0-9a-f]{6})$/i);
      if (hx) {
        var c = hx[1];
        if (c.length === 3) c = c[0]+c[0]+c[1]+c[1]+c[2]+c[2];
        return [parseInt(c.slice(0,2),16), parseInt(c.slice(2,4),16), parseInt(c.slice(4,6),16)];
      }
      if (!probeCtx) {
        var pc = document.createElement('canvas');
        pc.width = pc.height = 1;
        probeCtx = pc.getContext('2d');
      }
      if (probeCtx) {
        probeCtx.clearRect(0, 0, 1, 1);
        probeCtx.fillStyle = s;
        probeCtx.fillRect(0, 0, 1, 1);
        var d = probeCtx.getImageData(0, 0, 1, 1).data;
        if (d[3] > 0) return [d[0], d[1], d[2]];
      }
      return fallbackRgb;
    }

    function rgba(rgb, a) {
      return 'rgba(' + rgb[0] + ',' + rgb[1] + ',' + rgb[2] + ',' + Math.max(0, Math.min(1, a)).toFixed(3) + ')';
    }

    var palette = {
      isDark: false,
      bg: [250, 250, 248],
      ink: [20, 20, 19],
      muted: [77, 77, 73],
      accent: [20, 99, 84],
      accentText: [13, 79, 67],
      mono: "'JetBrains Mono', ui-monospace, monospace",
    };

    function readPalette() {
      var cs = window.getComputedStyle(document.documentElement);
      var dark = document.documentElement.getAttribute('data-theme') === 'dark';
      palette.isDark = dark;
      palette.bg = toRGBA(cs.getPropertyValue('--bg'), dark ? [14, 16, 17] : [250, 250, 248]);
      palette.ink = toRGBA(cs.getPropertyValue('--text'), dark ? [236, 236, 233] : [20, 20, 19]);
      palette.muted = toRGBA(cs.getPropertyValue('--text-muted'), dark ? [162, 166, 169] : [77, 77, 73]);
      palette.accent = toRGBA(cs.getPropertyValue('--accent'), dark ? [86, 199, 174] : [20, 99, 84]);
      palette.accentText = toRGBA(cs.getPropertyValue('--accent-text'), dark ? [112, 219, 195] : [13, 79, 67]);
      var mf = cs.getPropertyValue('--font-mono').trim();
      if (mf) palette.mono = mf;
    }

    function clamp01(v) { return v < 0 ? 0 : v > 1 ? 1 : v; }
    function smoothstep(e0, e1, x) {
      var u = clamp01((x - e0) / (e1 - e0));
      return u * u * (3 - 2 * u);
    }
    function easeInOutCubic(u) {
      return u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
    }
    function lerp(a, b, u) { return a + (b - a) * u; }

    // Canvas sizing (HiDPI retina)
    var cssW = 900, cssH = 196, dpr = 1;
    function resize() {
      var rect = stage.getBoundingClientRect();
      cssW = Math.max(240, rect.width || stage.clientWidth || 900);
      cssH = Math.max(120, rect.height || stage.clientHeight || 196);
      dpr = Math.min(window.devicePixelRatio || 1, 2.5);
      canvas.width = Math.round(cssW * dpr);
      canvas.height = Math.round(cssH * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    // Spring animation state
    var t = prefersReduced ? 1 : 0;
    var vel = 0;
    var targetT = prefersReduced ? 1 : 0;
    var lockedEnd = 1;
    var introPhase = prefersReduced ? 'done' : 'hold'; // 'hold' | 'morph' | 'done'
    var introStart = 0;
    var sweepAt = -1;     // timestamp when parallel teal sweep fires upon landing at t=1
    var hopPhase = 0;     // subtle serial hop pulse on initial trie hold / trie state
    var suppressHoverUntilDist = false;
    var clickOriginX = 0;
    var hovering = false;
    var rafId = null;
    var lastTs = 0;

    function syncControlsUI(val) {
      var pct = clamp01(val) * 100;
      trackFill.style.width = pct.toFixed(1) + '%';
      trackThumb.style.left = pct.toFixed(1) + '%';
      var isCsr = val >= 0.5;
      btnTrie.setAttribute('aria-pressed', isCsr ? 'false' : 'true');
      btnCsr.setAttribute('aria-pressed', isCsr ? 'true' : 'false');
    }

    // Draw one crisp frame at morph parameter `t` in [0, 1]
    function draw(nowTs) {
      var W = cssW, H = cssH;
      var compact = W < 520;
      ctx.clearRect(0, 0, W, H);

      var padX = compact ? 12 : 10;
      var uw = W - 2 * padX;

      // Subtle architectural lane layout for CSR (t = 1)
      var ipCount = 11; // slots 0..10 (1 root + 3 L0 + 7 L1)
      var ipMaxW = Math.min(uw * (compact ? 0.94 : 0.72), compact ? uw : 640);
      var ipX0 = (W - ipMaxW) * 0.5;
      var ipSlotW = ipMaxW / ipCount;
      var ipY = H * 0.30;
      var ipH = compact ? 18 : 22;

      var csrX0 = padX;
      var csrSlotW = uw / TOTAL_CSR_SLOTS;
      var csrY = H * 0.70;
      var csrH = compact ? 22 : 27;

      var trieAlpha = 1 - smoothstep(0.08, 0.52, t);
      var csrAlpha = smoothstep(0.45, 0.94, t);
      var laneAlpha = smoothstep(0.32, 0.92, t);

      // Compute interpolated position for each of the 23 nodes
      var pos = new Array(nodes.length);
      var k;
      for (k = 0; k < nodes.length; k++) {
        var nd = nodes[k];
        var sx = padX + nd.tx * uw;
        var sy = nd.ty * H;
        var ex, ey;
        if (nd.id <= 10) {
          ex = ipX0 + (nd.id + 0.5) * ipSlotW;
          ey = ipY;
        } else {
          ex = csrX0 + (nd.csrSlot + 0.5) * csrSlotW;
          ey = csrY;
        }
        var u = smoothstep(nd.lag, Math.min(1, 0.76 + nd.lag * 0.9), t);
        var eU = easeInOutCubic(u);
        var arcOffset = Math.sin(Math.PI * u) * nd.arc * (compact ? 0.55 : 1);
        pos[k] = {
          x: lerp(sx, ex, eU),
          y: lerp(sy, ey, eU) + arcOffset,
          sx: sx, sy: sy, ex: ex, ey: ey, u: eU,
        };
      }

      // ---- 1. Vertical whisper guide lines (Trie mode, fade out as t -> 1) ----
      if (trieAlpha > 0.01) {
        ctx.save();
        ctx.strokeStyle = rgba(palette.ink, (palette.isDark ? 0.07 : 0.065) * trieAlpha);
        ctx.lineWidth = 1;
        ctx.setLineDash([2, 4]);
        for (k = 0; k < 4; k++) {
          var gx = Math.round(padX + depthBaseX[k] * uw) + 0.5;
          ctx.beginPath();
          ctx.moveTo(gx, 22);
          ctx.lineTo(gx, H - 10);
          ctx.stroke();
        }
        ctx.setLineDash([]);
        ctx.font = '500 ' + (compact ? '8.5' : '9.5') + 'px ' + palette.mono;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'top';
        ctx.fillStyle = rgba(palette.muted, 0.72 * trieAlpha);
        var colLabels = compact ? ['root', 'L0', 'L1', 'L2'] : ['root', 'c0 · L0', 'c1 · L1', 'c2 · leaves'];
        for (k = 0; k < 4; k++) {
          ctx.textAlign = k === 0 ? 'left' : k === 3 ? 'right' : 'center';
          var lx = k === 0 ? padX : k === 3 ? W - padX : padX + depthBaseX[k] * uw;
          ctx.fillText(colLabels[k], lx, 7);
        }
        ctx.restore();
      }

      // ---- 2. Flat CSR memory lane frames (fade in cleanly as t -> 1) ----
      var sweepProgress = -1;
      if (sweepAt > 0 && nowTs >= sweepAt) {
        var dtS = (nowTs - sweepAt) / 680;
        if (dtS <= 1) sweepProgress = dtS;
      }

      if (laneAlpha > 0.01) {
        ctx.save();
        var ruleA = (palette.isDark ? 0.28 : 0.22) * laneAlpha;
        var softWashA = (palette.isDark ? 0.20 : 0.13) * laneAlpha;

        // Top lane: csr_indptr (11 slots: root + 3 L0 + 7 L1)
        var ipTop = ipY - ipH * 0.5;
        ctx.strokeStyle = rgba(palette.ink, ruleA);
        ctx.lineWidth = 1;
        // Highlight active indptr[7] cell (start of slice) and subtle end tick at indptr[8]
        ctx.fillStyle = rgba(palette.accent, softWashA);
        ctx.fillRect(ipX0 + ACTIVE_L1 * ipSlotW, ipTop, ipSlotW, ipH);
        ctx.fillStyle = rgba(palette.accent, (palette.isDark ? 0.07 : 0.045) * laneAlpha);
        ctx.fillRect(ipX0 + (ACTIVE_L1 + 1) * ipSlotW, ipTop, ipSlotW, ipH);
        // Active top bar rule over start/end indptr cells
        ctx.fillStyle = rgba(palette.accent, 0.92 * laneAlpha);
        ctx.fillRect(ipX0 + ACTIVE_L1 * ipSlotW, ipTop, ipSlotW, 2);

        // Outer border + internal vertical hairlines
        ctx.strokeRect(ipX0, ipTop, ipMaxW, ipH);
        for (k = 1; k < ipCount; k++) {
          var vx = ipX0 + k * ipSlotW;
          ctx.beginPath();
          ctx.moveTo(vx, ipTop);
          ctx.lineTo(vx, ipTop + ipH);
          ctx.stroke();
        }
        // Subtle cluster tick between L0 (0..3) and L1 (4..10)
        ctx.strokeStyle = rgba(palette.ink, (palette.isDark ? 0.36 : 0.28) * laneAlpha);
        ctx.beginPath();
        ctx.moveTo(ipX0 + 4 * ipSlotW, ipTop - 3);
        ctx.lineTo(ipX0 + 4 * ipSlotW, ipTop + ipH + 3);
        ctx.stroke();

        // Bottom lane: packed_csr (7 L0->L1 + 12 L1->L2 + 2 OOB pad = 21 slots)
        var csrTop = csrY - csrH * 0.5;
        var csrW = uw;

        // Subtle wash on the 3 parallel active leaf slots [11, 12, 13]
        var actStartX = csrX0 + 11 * csrSlotW;
        var actW = 3 * csrSlotW;
        var pulseBoost = 0;
        if (sweepProgress >= 0) {
          pulseBoost = Math.sin(Math.PI * sweepProgress) * 0.14;
        }
        ctx.fillStyle = rgba(palette.accent, (palette.isDark ? 0.18 : 0.12) * laneAlpha + pulseBoost);
        ctx.fillRect(actStartX, csrTop, actW, csrH);
        // Subtle secondary tint on historical L0->L1 edge slot [3] (L0=2 -> L1=7)
        ctx.fillStyle = rgba(palette.accent, (palette.isDark ? 0.08 : 0.055) * laneAlpha);
        ctx.fillRect(csrX0 + 3 * csrSlotW, csrTop, csrSlotW, csrH);

        // Top & bottom crisp bar accent on active burst slice [11..13]
        ctx.fillStyle = rgba(palette.accent, 0.95 * laneAlpha);
        ctx.fillRect(actStartX, csrTop, actW, 2);
        ctx.fillRect(actStartX, csrTop + csrH - 1.5, actW, 1.5);

        // Parallel vectorized ribbon fan connecting indptr[7] -> packed_csr[11..13]
        var ribA = (palette.isDark ? 0.095 : 0.065) * csrAlpha + pulseBoost * 0.35;
        var rTopL = ipX0 + ACTIVE_L1 * ipSlotW;
        var rTopR = ipX0 + (ACTIVE_L1 + 1) * ipSlotW;
        var midY = (ipTop + ipH + csrTop) * 0.5;
        ctx.fillStyle = rgba(palette.accent, ribA);
        ctx.beginPath();
        ctx.moveTo(rTopL, ipTop + ipH);
        ctx.bezierCurveTo(rTopL, midY, actStartX, midY, actStartX, csrTop);
        ctx.lineTo(actStartX + actW, csrTop);
        ctx.bezierCurveTo(actStartX + actW, midY, rTopR, midY, rTopR, ipTop + ipH);
        ctx.closePath();
        ctx.fill();

        // Diagonal subtle hatch inside OOB padding slots [19..20]
        var padXStart = csrX0 + 19 * csrSlotW;
        var padW = 2 * csrSlotW;
        ctx.save();
        ctx.beginPath();
        ctx.rect(padXStart, csrTop, padW, csrH);
        ctx.clip();
        ctx.strokeStyle = rgba(palette.ink, (palette.isDark ? 0.14 : 0.11) * laneAlpha);
        ctx.lineWidth = 1;
        for (var hx = -csrH; hx < padW + csrH; hx += 6) {
          ctx.beginPath();
          ctx.moveTo(padXStart + hx, csrTop + csrH);
          ctx.lineTo(padXStart + hx + csrH, csrTop);
          ctx.stroke();
        }
        ctx.restore();

        // Grid frame & vertical slot dividers
        ctx.strokeStyle = rgba(palette.ink, ruleA);
        ctx.lineWidth = 1;
        ctx.strokeRect(csrX0, csrTop, csrW, csrH);
        for (k = 1; k < TOTAL_CSR_SLOTS; k++) {
          var sx2 = csrX0 + k * csrSlotW;
          ctx.beginPath();
          ctx.moveTo(sx2, csrTop);
          ctx.lineTo(sx2, csrTop + csrH);
          ctx.stroke();
        }
        // Subtle partition ticks separating depth 1 [0..6], depth 2 [7..18], and pad [19..20]
        ctx.strokeStyle = rgba(palette.ink, (palette.isDark ? 0.36 : 0.28) * laneAlpha);
        [7, 19].forEach(function (divIdx) {
          var dx = csrX0 + divIdx * csrSlotW;
          ctx.beginPath();
          ctx.moveTo(dx, csrTop - 3);
          ctx.lineTo(dx, csrTop + csrH + 3);
          ctx.stroke();
        });

        // Subtle synchronized dot markers inside L0->L1 slots [0..6]
        for (k = 0; k < 7; k++) {
          var cx0 = csrX0 + (k + 0.5) * csrSlotW;
          var isHist = k === 3;
          ctx.beginPath();
          ctx.arc(cx0, csrY, isHist ? 2.8 : 2.1, 0, Math.PI * 2);
          ctx.fillStyle = isHist
            ? rgba(palette.accent, 0.85 * csrAlpha)
            : rgba(palette.ink, (palette.isDark ? 0.30 : 0.24) * csrAlpha);
          ctx.fill();
        }

        // Sweep hairline highlight across the 3 contiguous cells in parallel
        if (sweepProgress >= 0 && csrAlpha > 0.3) {
          var swX = actStartX + actW * easeInOutCubic(sweepProgress);
          ctx.strokeStyle = rgba(palette.accent, (1 - sweepProgress) * 0.7);
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.moveTo(swX, csrTop - 2);
          ctx.lineTo(swX, csrTop + csrH + 2);
          ctx.stroke();
        }

        // Crisp whisper labels directly tied to lanes (vanish cleanly as t -> 0)
        if (csrAlpha > 0.04) {
          ctx.font = '500 ' + (compact ? '8.5' : '9.5') + 'px ' + palette.mono;
          ctx.textBaseline = 'bottom';
          ctx.textAlign = 'left';
          ctx.fillStyle = rgba(palette.muted, 0.85 * csrAlpha);
          ctx.fillText('csr_indptr', ipX0, ipTop - 6);
          ctx.textAlign = 'right';
          ctx.fillStyle = rgba(palette.muted, 0.72 * csrAlpha);
          if (!compact) ctx.fillText('11 state pointers', ipX0 + ipMaxW, ipTop - 6);

          ctx.textBaseline = 'top';
          ctx.textAlign = 'left';
          ctx.fillStyle = rgba(palette.muted, 0.85 * csrAlpha);
          ctx.fillText('packed_csr', csrX0, csrTop + csrH + 7);
          if (!compact) {
            ctx.textAlign = 'right';
            ctx.fillStyle = rgba(palette.muted, 0.65 * csrAlpha);
            ctx.fillText('pad', csrX0 + csrW, csrTop + csrH + 7);
          }

          // Active bracket under burst-read slice [11..13]
          var brY = csrTop + csrH + 6;
          ctx.strokeStyle = rgba(palette.accentText, 0.85 * csrAlpha);
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(actStartX + 1, brY - 2);
          ctx.lineTo(actStartX + 1, brY + 3);
          ctx.lineTo(actStartX + actW - 1, brY + 3);
          ctx.lineTo(actStartX + actW - 1, brY - 2);
          ctx.stroke();
          ctx.textAlign = 'center';
          ctx.textBaseline = 'top';
          ctx.fillStyle = rgba(palette.accentText, 0.95 * csrAlpha);
          ctx.fillText(compact ? 'K=3' : 'burst gather · K=3', actStartX + actW * 0.5, brY + 6);
        }
        ctx.restore();
      }

      // ---- 3. Topologically conserved edges (curved trie -> vertical CSR arcs) ----
      var ipBottom = ipY + ipH * 0.5;
      var csrTopEdge = csrY - csrH * 0.5;
      var edgeMidFactor = smoothstep(0.05, 0.95, t);

      // Helper to morph horizontal cubic bezier (trie) -> vertical S-curve (CSR arc)
      // Edges stay pinned cleanly to each node center during flight, then dock onto the cell rails
      function drawMorphedEdge(pIdx, endX, endY, childDock, isActive, alphaBase, widthBase) {
        var pp = pos[pIdx];
        var dockP = smoothstep(0.68, 1.0, pp.u);
        var x1 = pp.x;
        var y1 = lerp(pp.y, ipBottom, dockP);
        var x2 = endX;
        var y2 = endY;
        var bend = smoothstep(0.15, 0.92, (pp.u + childDock) * 0.5);
        var hMx = (x1 + x2) * 0.5;
        var vMy = (y1 + y2) * 0.5;
        var c1x = lerp(hMx, x1, bend);
        var c1y = lerp(y1, vMy, bend);
        var c2x = lerp(hMx, x2, bend);
        var c2y = lerp(y2, vMy, bend);
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.bezierCurveTo(c1x, c1y, c2x, c2y, x2, y2);
        ctx.strokeStyle = isActive
          ? rgba(palette.accent, alphaBase)
          : rgba(palette.ink, alphaBase);
        ctx.lineWidth = widthBase;
        ctx.stroke();
      }

      // Root -> L0 (horizontal tree links; gently fade as indptr lane snaps)
      var rootEdgeFade = 1 - smoothstep(0.25, 0.85, t);
      if (rootEdgeFade > 0.01) {
        for (k = 1; k <= 3; k++) {
          var p0 = pos[0], pk = pos[k];
          var rMx = (p0.x + pk.x) * 0.5;
          var actR = k === ACTIVE_L0;
          ctx.beginPath();
          ctx.moveTo(p0.x, p0.y);
          ctx.bezierCurveTo(rMx, p0.y, rMx, pk.y, pk.x, pk.y);
          ctx.strokeStyle = actR
            ? rgba(palette.accent, 0.92 * rootEdgeFade)
            : rgba(palette.ink, (palette.isDark ? 0.30 : 0.25) * rootEdgeFade);
          ctx.lineWidth = actR ? 1.7 : 1.0;
          ctx.stroke();
        }
      }

      // L0 -> L1 edges (7 edges: glide smoothly from child L1 node to packed_csr[0..6])
      for (k = 0; k < edgeL0L1.length; k++) {
        var e1 = edgeL0L1[k];
        var childPos = pos[e1.child];
        var slotEndX = csrX0 + (e1.slot + 0.5) * csrSlotW;
        var e1Dock = smoothstep(0.32, 0.96, t);
        var ex1 = lerp(childPos.x, slotEndX, e1Dock);
        var ey1 = lerp(childPos.y, csrTopEdge, e1Dock);
        var isAct1 = e1.active;
        var a1 = isAct1
          ? lerp(0.92, 0.62, edgeMidFactor)
          : lerp(palette.isDark ? 0.29 : 0.24, palette.isDark ? 0.20 : 0.15, edgeMidFactor);
        drawMorphedEdge(e1.parent, ex1, ey1, e1Dock, isAct1, a1, isAct1 ? lerp(1.7, 1.2, edgeMidFactor) : 0.95);
      }

      // L1 -> L2 edges (12 edges: pinned to flying leaf dot, docking onto packed_csr[7..18] rail)
      for (k = 0; k < edgeL1L2.length; k++) {
        var e2 = edgeL1L2[k];
        var lp = pos[e2.child];
        var dockC = smoothstep(0.68, 1.0, lp.u);
        var ey2 = lerp(lp.y, csrTopEdge, dockC);
        var isAct2 = e2.active;
        var a2 = isAct2
          ? 0.95
          : lerp(palette.isDark ? 0.28 : 0.23, palette.isDark ? 0.19 : 0.14, edgeMidFactor);
        drawMorphedEdge(e2.parent, lp.x, ey2, lp.u, isAct2, a2, isAct2 ? 1.6 : 0.95);
      }

      // Subtle serial pointer-chasing hopper pulse when resting on Trie (t < 0.15)
      if (trieAlpha > 0.65 && introPhase === 'hold' && !prefersReduced) {
        var seg = (hopPhase * 3) % 3;
        var segIdx = Math.floor(seg);
        var segU = seg - segIdx;
        var pair = segIdx === 0 ? [0, ACTIVE_L0] : segIdx === 1 ? [ACTIVE_L0, ACTIVE_L1] : [ACTIVE_L1, 16];
        var pa = pos[pair[0]], pb = pos[pair[1]];
        var mxP = (pa.x + pb.x) * 0.5;
        var inv = 1 - segU;
        var hx = inv*inv*inv*pa.x + 3*inv*inv*segU*mxP + 3*inv*segU*segU*mxP + segU*segU*segU*pb.x;
        var hy = inv*inv*inv*pa.y + 3*inv*inv*segU*pa.y + 3*inv*segU*segU*pb.y + segU*segU*segU*pb.y;
        ctx.beginPath();
        ctx.arc(hx, hy, 3.2, 0, Math.PI * 2);
        ctx.fillStyle = rgba(palette.accent, 0.95 * trieAlpha);
        ctx.fill();
      }

      // ---- 4. Nodes (all 23 crisp geometric discs) ----
      for (k = 0; k < nodes.length; k++) {
        var n = nodes[k];
        var np = pos[k];
        var isActive = n.active;
        var isMainLeaf = Boolean(ACTIVE_LEAVES[n.id]);
        var rad = n.depth === 0 ? 4.4 : n.depth === 1 ? 3.8 : n.depth === 2 ? 3.5 : 3.0;
        if (compact) rad *= 0.85;
        if (n.id === ACTIVE_L1) rad *= 1.15;
        if (isMainLeaf) rad = lerp(rad, compact ? 3.1 : 3.6, csrAlpha);

        ctx.beginPath();
        ctx.arc(np.x, np.y, rad, 0, Math.PI * 2);
        if (n.id === ACTIVE_L1 || isMainLeaf) {
          ctx.fillStyle = rgba(palette.accent, 0.96);
          ctx.fill();
        } else if (isActive) {
          ctx.fillStyle = rgba(palette.bg, 1);
          ctx.fill();
          ctx.lineWidth = 1.6;
          ctx.strokeStyle = rgba(palette.accent, lerp(0.95, 0.65, csrAlpha));
          ctx.stroke();
        } else {
          ctx.fillStyle = rgba(palette.bg, 1);
          ctx.fill();
          ctx.lineWidth = 1.15;
          ctx.strokeStyle = rgba(palette.ink, palette.isDark ? 0.48 : 0.44);
          ctx.stroke();
        }
      }
    }

    function stepFrame(ts) {
      if (!document.body.contains(rootEl)) { rafId = null; return; }
      if (!lastTs) lastTs = ts;
      var dt = Math.min(0.05, Math.max(0.001, (ts - lastTs) / 1000));
      lastTs = ts;

      if (introPhase === 'hold') {
        if (!introStart) introStart = ts;
        hopPhase = (ts - introStart) / 700;
        if (ts - introStart > 680) {
          introPhase = 'morph';
          targetT = 1;
          lockedEnd = 1;
        }
      } else if (introPhase === 'morph') {
        if (Math.abs(t - 1) < 0.002 && Math.abs(vel) < 0.002) {
          introPhase = 'done';
        }
      }

      // Critically damped spring toward targetT
      var stiffness = hovering ? 68 : 26;
      var damping = hovering ? 15.5 : 9.8;
      var prevT = t;
      var force = (targetT - t) * stiffness;
      vel = (vel + force * dt) * Math.exp(-damping * dt);
      t = clamp01(t + vel * dt);

      if (prevT < 0.92 && t >= 0.92 && targetT === 1 && sweepAt < 0) {
        sweepAt = ts;
      }
      if (targetT < 0.5) sweepAt = -1;

      syncControlsUI(t);
      draw(ts);

      var sweepActive = sweepAt > 0 && (ts - sweepAt) < 720;
      var settled = introPhase === 'done' && !sweepActive &&
        Math.abs(targetT - t) < 0.0008 && Math.abs(vel) < 0.0008;

      if (settled) {
        t = targetT;
        vel = 0;
        syncControlsUI(t);
        draw(ts);
        rafId = null;
        lastTs = 0;
      } else {
        rafId = window.requestAnimationFrame(stepFrame);
      }
    }

    function kick() {
      if (prefersReduced) {
        t = targetT;
        syncControlsUI(t);
        draw(window.performance ? window.performance.now() : 0);
        return;
      }
      if (rafId === null) {
        lastTs = 0;
        rafId = window.requestAnimationFrame(stepFrame);
      }
    }

    var introTimer = null;
    function clearIntroTimer() {
      if (introTimer !== null) { window.clearTimeout(introTimer); introTimer = null; }
    }

    function snapTo(val, announce) {
      clearIntroTimer();
      introPhase = 'done';
      hovering = false;
      lockedEnd = val;
      targetT = val;
      if (val === 1) sweepAt = -1;
      if (announce) {
        srLive.textContent = val === 1
          ? 'Showing vectorized CSR matrix layout.'
          : 'Showing branching prefix trie layout.';
      }
      kick();
    }

    // Pointer hover scrub & click toggle
    stage.addEventListener('pointermove', function (ev) {
      if (ev.pointerType === 'mouse') {
        if (suppressHoverUntilDist) {
          if (Math.abs(ev.clientX - clickOriginX) < 22) return;
          suppressHoverUntilDist = false;
        }
        var rect = stage.getBoundingClientRect();
        var nx = clamp01(((ev.clientX - rect.left) / Math.max(1, rect.width) - 0.12) / 0.76);
        clearIntroTimer();
        introPhase = 'done';
        hovering = true;
        targetT = nx;
        kick();
      } else if (ev.buttons === 1 || ev.pointerType === 'touch') {
        var r2 = stage.getBoundingClientRect();
        clearIntroTimer();
        introPhase = 'done';
        hovering = true;
        targetT = clamp01(((ev.clientX - r2.left) / Math.max(1, r2.width) - 0.1) / 0.8);
        kick();
      }
    });

    stage.addEventListener('pointerleave', function () {
      if (!hovering) return;
      hovering = false;
      suppressHoverUntilDist = false;
      lockedEnd = targetT >= 0.5 ? 1 : 0;
      targetT = lockedEnd;
      if (lockedEnd === 1) sweepAt = -1;
      kick();
    });

    stage.addEventListener('click', function (ev) {
      suppressHoverUntilDist = true;
      clickOriginX = ev.clientX;
      snapTo(t >= 0.5 ? 0 : 1, true);
    });

    btnTrie.addEventListener('click', function () { snapTo(0, true); });
    btnCsr.addEventListener('click', function () { snapTo(1, true); });

    // Instant re-tint on `data-theme` switches
    if (typeof MutationObserver === 'function') {
      var mo = new MutationObserver(function () {
        readPalette();
        if (rafId === null) draw(window.performance ? window.performance.now() : 0);
      });
      mo.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme', 'class'] });
    }

    if (typeof ResizeObserver === 'function') {
      var ro = new ResizeObserver(function () {
        resize();
        draw(window.performance ? window.performance.now() : 0);
      });
      ro.observe(stage);
    } else {
      window.addEventListener('resize', function () {
        resize();
        draw(window.performance ? window.performance.now() : 0);
      });
    }

    readPalette();
    resize();
    syncControlsUI(t);
    draw(0);
    if (!prefersReduced) {
      kick();
      introTimer = window.setTimeout(function () {
        if (introPhase === 'hold') {
          introPhase = 'morph';
          targetT = 1;
          lockedEnd = 1;
          kick();
        }
      }, 680);
    }
  }

  function init() {
    var heroMorph = document.getElementById('hero-morph-root');
    if (heroMorph) mountHeroMorph(heroMorph);
    var root = document.getElementById('static-demo-root');
    if (root) mount(root);
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
