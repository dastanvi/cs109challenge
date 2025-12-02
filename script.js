/*
  The Bayesian Magic Trick — script.js

  Plain JavaScript implementation of:
  - Probability distribution over numbers 1..100 (uniform prior)
  - Yes/No questions of the form "Is your number ≤ k?"
  - Bayesian updating (simplified: 1/0 likelihood and renormalize)
  - Question selection by maximizing expected information gain (entropy reduction)
  - Game flow, confidence threshold, and a simple canvas bar chart visualization

  The code is commented for clarity and education.
*/

(() => {
  // -----------------------------
  // Configuration
  // -----------------------------
  const N_MIN = 1;
  const N_MAX = 100;
  const NUM_COUNT = N_MAX - N_MIN + 1; // 100
  const CONF_THRESHOLD = 0.95; // stop when confidence exceeds this value

  // Colors (match CSS theme loosely)
  const COLOR_BAR = '#2563eb';
  const COLOR_BAR_FADE = 'rgba(37, 99, 235, 0.25)';
  const COLOR_AXIS = '#e5e7eb';
  const IG_EPSILON = 0.35; // bits tolerance to prefer interesting questions (encourage variety)
  const DIVERSITY_TOL = 0.50; // after a threshold, allow up to this IG drop to force an interesting question

  // -----------------------------
  // State
  // -----------------------------
  /**
   * probabilities[i] corresponds to number (i + N_MIN)
   */
  let probabilities = new Array(NUM_COUNT).fill(1 / NUM_COUNT);
  // Current question object, e.g., { kind: 'threshold', k: 37 } or { kind: 'divisible', d: 2 }
  let currentQuestion = null;
  let finished = false;
  let thresholdStreak = 0; // count consecutive threshold questions to ensure variety
  let questionCount = 0; // total number of questions asked in the current round

  // DOM elements (assigned on DOMContentLoaded)
  let elQuestionText, elBtnYes, elBtnNo, elBtnReset;
  let elBestGuess, elConfidence, elEntropy, elFinalMessage;
  let canvas, ctx;

  // -----------------------------
  // Utilities: entropy, argmax, normalization
  // -----------------------------
  function entropy(dist) {
    // Shannon entropy in bits: H = -Σ p log2 p
    let H = 0;
    for (let i = 0; i < dist.length; i++) {
      const p = dist[i];
      if (p > 0) H -= p * Math.log2(p);
    }
    return H;
  }

  // (Removed sparkline and history rendering)
  

  function sum(arr) {
    let s = 0;
    for (let i = 0; i < arr.length; i++) s += arr[i];
    return s;
  }

  function normalizeInPlace(arr) {
    const s = sum(arr);
    if (s === 0) return 0; // caller handles edge case
    for (let i = 0; i < arr.length; i++) arr[i] /= s;
    return s;
  }

  function argmax(arr) {
    let bestIdx = 0;
    for (let i = 1; i < arr.length; i++) {
      if (arr[i] > arr[bestIdx]) bestIdx = i;
    }
    return bestIdx;
  }

  // -----------------------------
  // Question mechanics
  // -----------------------------
  function questionCondition(x, q) {
    // Returns true if the answer would be "Yes" for value x under question q
    switch (q.kind) {
      case 'threshold':
        return x <= q.k;
      case 'divisible':
        return x % q.d === 0;
      case 'parity':
        return q.even ? (x % 2 === 0) : (x % 2 !== 0);
      case 'remainder':
        return x % q.m === q.r;
      case 'range':
        return x >= q.a && x <= q.b;
      default:
        return false;
    }
  }

  function posteriorGivenQuestionAndAnswer(dist, q, answerYes) {
    const post = new Array(dist.length);
    for (let i = 0; i < dist.length; i++) {
      const x = N_MIN + i; // the actual number
      const like = answerYes ? (questionCondition(x, q) ? 1 : 0) : (questionCondition(x, q) ? 0 : 1);
      post[i] = dist[i] * like;
    }
    const Z = normalizeInPlace(post);
    // If Z === 0, this means the answer contradicted current support entirely.
    // In a classroom setting, we will just return the original distribution to avoid NaNs.
    // (You could alternatively spread a tiny epsilon or show an error message.)
    return Z === 0 ? dist.slice() : post;
  }

  // -----------------------------
  // Information gain for generalized questions
  // -----------------------------
  function infoGainForQuestion(dist, q) {
    // Compute P(yes)
    let P_yes = 0;
    for (let i = 0; i < dist.length; i++) {
      const x = N_MIN + i;
      if (questionCondition(x, q)) P_yes += dist[i];
    }
    const P_no = 1 - P_yes;

    if (P_yes <= 0 || P_no <= 0) return { ig: -Infinity };

    const H_prior = entropy(dist);

    const postYes = new Array(dist.length);
    for (let i = 0; i < dist.length; i++) postYes[i] = dist[i] * (questionCondition(N_MIN + i, q) ? 1 : 0);
    normalizeInPlace(postYes);
    const H_yes = entropy(postYes);

    const postNo = new Array(dist.length);
    for (let i = 0; i < dist.length; i++) postNo[i] = dist[i] * (questionCondition(N_MIN + i, q) ? 0 : 1);
    normalizeInPlace(postNo);
    const H_no = entropy(postNo);

    const expected_H = P_yes * H_yes + P_no * H_no;
    const ig = H_prior - expected_H;
    return { ig };
  }

  function generateCandidateQuestions() {
    const qs = [];
    // Remainder questions ONLY: x % m === r for chosen moduli and all remainders
    const moduli = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    for (const m of moduli) {
      for (let r = 0; r < m; r++) {
        qs.push({ kind: 'remainder', m, r });
      }
    }
    return qs;
  }

  function selectBestQuestion(dist, preferInterestingFirst = false) {
    const candidates = generateCandidateQuestions();
    let bestOverall = null;
    let bestOverallIG = -Infinity;
    let bestInteresting = null;
    let bestInterestingIG = -Infinity;
    let interestingPool = [];

    for (const q of candidates) {
      const { ig } = infoGainForQuestion(dist, q);
      if (ig > bestOverallIG) {
        bestOverallIG = ig;
        bestOverall = q;
      }
      const isInteresting = q.kind !== 'threshold';
      if (isInteresting && ig > bestInterestingIG) {
        bestInterestingIG = ig;
        bestInteresting = q;
      }
      // We'll populate a pool of interesting questions near the top to randomize later
      // (We fill the pool after we know bestInterestingIG; see below)
    }

    // Build interestingPool now that bestInterestingIG is known
    if (bestInteresting) {
      for (const q of candidates) {
        if (q.kind === 'threshold') continue;
        const { ig } = infoGainForQuestion(dist, q);
        if (ig >= bestInterestingIG - 0.05) {
          interestingPool.push({ q, ig });
        }
      }
    }

    // Helper: pick random from pool
    const pickRandomInteresting = () => {
      if (!interestingPool.length) return bestInteresting;
      const idx = Math.floor(Math.random() * interestingPool.length);
      return interestingPool[idx].q;
    };

    // First question: force interesting if available
    if (preferInterestingFirst && bestInteresting) {
      return pickRandomInteresting();
    }

    // Diversity rules:
    // A) Alternate preference: if the last pick was a threshold, prefer an interesting one next (if available)
    if (thresholdStreak >= 1 && bestInteresting) {
      return pickRandomInteresting();
    }

    // B) If overall best is threshold but an interesting is close, prefer interesting (with tolerance that depends on streak)
    if (bestOverall && bestOverall.kind === 'threshold' && bestInteresting) {
      const tol = thresholdStreak >= 1 ? DIVERSITY_TOL : IG_EPSILON;
      if (bestInterestingIG >= bestOverallIG - tol) {
        return pickRandomInteresting();
      }
    }

    // 3) Otherwise use the best overall.
    return bestOverall;
  }

  function questionToText(q) {
    if (!q) return 'Loading question…';
    switch (q.kind) {
      case 'threshold':
        return `Is your number ≤ ${q.k}?`;
      case 'divisible':
        return `Is your number a multiple of ${q.d}?`;
      case 'parity':
        return `Is your number even?`;
      case 'remainder':
        return `Genie asks: does your number leave remainder ${q.r} when divided by ${q.m}?`;
      case 'range':
        return `Is your number between ${q.a} and ${q.b}?`;
      default:
        return 'Is your number in this set?';
    }
  }

  // -----------------------------
  // Visualization (Canvas bar chart)
  // -----------------------------
  function resizeCanvasForDPR() {
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.max(1, Math.floor(rect.width * dpr));
    canvas.height = Math.max(1, Math.floor(rect.height * dpr));
    if (ctx) ctx.setTransform(dpr, 0, 0, dpr, 0, 0); // scale drawing to CSS pixels
  }

  function drawDistribution(dist) {
    if (!canvas || !ctx) return;
    // Ensure canvas matches element size for crisp drawing
    resizeCanvasForDPR();

    const rect = canvas.getBoundingClientRect();
    const W = rect.width;
    const H = rect.height;

    // Background
    ctx.clearRect(0, 0, W, H);

    // Optional baseline
    ctx.strokeStyle = COLOR_AXIS;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, H - 0.5);
    ctx.lineTo(W, H - 0.5);
    ctx.stroke();

    // Determine scale (relative to max to make bars visible)
    let pMax = 0;
    for (let i = 0; i < dist.length; i++) if (dist[i] > pMax) pMax = dist[i];
    const scale = pMax > 0 ? (H * 0.9) / pMax : 0; // leave 10% top padding

    const gap = 0; // no gap between bars for clarity with 100 bars
    const barWidth = W / NUM_COUNT;

    // Draw bars
    ctx.fillStyle = COLOR_BAR_FADE;
    ctx.strokeStyle = COLOR_BAR;
    for (let i = 0; i < dist.length; i++) {
      const p = dist[i];
      const x = i * barWidth + gap / 2;
      const h = p * scale;
      const y = H - h;
      // filled bar
      ctx.fillRect(x, y, Math.max(1, barWidth - gap), h);
      // outline for subtle emphasis
      ctx.strokeRect(x + 0.5, y + 0.5, Math.max(1, barWidth - gap) - 1, h - 1);
    }
  }

  // -----------------------------
  // UI and Game Flow
  // -----------------------------
  function updateStatsAndUI() {
    const idx = argmax(probabilities);
    const bestNumber = N_MIN + idx;
    const conf = probabilities[idx];
    const H = entropy(probabilities);

    // Stats
    elBestGuess.textContent = String(bestNumber);
    elConfidence.textContent = `${(conf * 100).toFixed(1)}%`;
    elEntropy.textContent = H.toFixed(3);

    // Question
    if (!finished) {
      currentQuestion = selectBestQuestion(probabilities, questionCount === 0);
      if (currentQuestion == null) {
        // Degenerate distribution (likely already peaked)
        finalize(bestNumber, conf);
      } else {
        elQuestionText.textContent = questionToText(currentQuestion);
        // Update streak tracker based on the selected question kind
        if (currentQuestion.kind === 'threshold') thresholdStreak += 1; else thresholdStreak = 0;
        questionCount += 1;
      }
    }

    // Chart
    drawDistribution(probabilities);
  }

  function finalize(bestNumber, conf) {
    finished = true;
    const pct = (conf * 100).toFixed(1);
    elFinalMessage.textContent = `Behold! The genie is ${pct}% sure your number is ${bestNumber}. ✨`;
    elFinalMessage.hidden = false;
    elBtnReset.hidden = false;
    elBtnYes.disabled = true;
    elBtnNo.disabled = true;
    elQuestionText.textContent = 'Done!';
  }

  function checkFinish() {
    const idx = argmax(probabilities);
    const bestNumber = N_MIN + idx;
    const conf = probabilities[idx];
    if (conf >= CONF_THRESHOLD) {
      finalize(bestNumber, conf);
      return true;
    }
    return false;
  }

  function handleAnswer(answerYes) {
    if (finished || currentQuestion == null) return;

    // Update posterior based on the answer
    probabilities = posteriorGivenQuestionAndAnswer(probabilities, currentQuestion, answerYes);

    // Check if we are confident enough
    if (checkFinish()) return;

    // Otherwise continue with next question
    updateStatsAndUI();
  }

  function resetAll() {
    probabilities = new Array(NUM_COUNT).fill(1 / NUM_COUNT);
    currentQuestion = null;
    finished = false;
    thresholdStreak = 0;
    questionCount = 0;

    elFinalMessage.hidden = true;
    elBtnReset.hidden = true;
    elBtnYes.disabled = false;
    elBtnNo.disabled = false;

    updateStatsAndUI();
  }

  // -----------------------------
  // Init
  // -----------------------------
  function initDOM() {
    elQuestionText = document.getElementById('questionText');
    elBtnYes = document.getElementById('btnYes');
    elBtnNo = document.getElementById('btnNo');
    elBtnReset = document.getElementById('btnReset');
    elBestGuess = document.getElementById('bestGuess');
    elConfidence = document.getElementById('confidence');
    elEntropy = document.getElementById('entropy');
    elFinalMessage = document.getElementById('finalMessage');

    canvas = document.getElementById('distCanvas');
    ctx = canvas.getContext('2d');

    // Events
    elBtnYes.addEventListener('click', () => handleAnswer(true));
    elBtnNo.addEventListener('click', () => handleAnswer(false));
    elBtnReset.addEventListener('click', resetAll);

    window.addEventListener('resize', () => drawDistribution(probabilities));
  }

  function init() {
    initDOM();
    // Start game
    updateStatsAndUI();
  }

  document.addEventListener('DOMContentLoaded', init);
})();
