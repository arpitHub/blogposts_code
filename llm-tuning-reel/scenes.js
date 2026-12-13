// LLM tuning reel — scenes. Times are in TRIMMED voiceover seconds (before speed-up).
const SPEED = 1.2;
const TAIL = 1.4;
const ORANGE = '#ff8a3d', MINT = '#5dffb0', BLUE = '#6aa8ff', PINK = '#ff6fb5', GOLD = '#ffd25e';

const SENTENCES = [
  [0.00, 3.96, "Every AI chatbot you've used started out kind of useless."],
  [4.24, 5.34, "Here's how it gets tuned."],
  [5.59, 7.08, "Step one: pre-training."],
  [7.36, 12.36, "The model reads a huge chunk of the internet and plays one game, over and over."],
  [12.55, 13.42, "Guess the next word."],
  [13.70, 18.31, "Do that trillions of times, and it picks up grammar, facts, even some reasoning."],
  [18.54, 22.31, "But ask it a question, and it might just answer with more questions."],
  [22.53, 24.72, "It's autocomplete, not an assistant."],
  [24.97, 26.62, "Step two: fine-tuning."],
  [26.86, 29.16, "People write thousands of example chats."],
  [29.41, 31.55, "A question, then a great answer."],
  [31.83, 35.64, "The model studies them and learns the job: you ask, it helps."],
  [35.91, 37.42, "Step three: feedback."],
  [37.68, 39.27, "The model writes two answers."],
  [39.50, 40.80, "A human picks the better one."],
  [41.05, 44.47, "Repeat that a lot, and it learns what people actually prefer."],
  [44.70, 47.04, "Clearer. Safer. More honest."],
  [47.31, 49.41, "That's called RLHF:"],
  [49.65, 52.03, "reinforcement learning from human feedback."],
  [52.29, 52.83, "Bonus:"],
  [53.11, 59.50, "companies can teach a model their own stuff, like support tickets, by training a tiny add-on instead of the whole brain."],
  [59.70, 61.26, "That trick is called LoRA."],
  [61.52, 61.83, "So:"],
  [62.09, 66.02, "read the internet. Study good examples. Get coached by humans."],
  [66.30, 68.04, "Smart comes from reading."],
  [68.23, 69.99, "Helpful comes from coaching."],
];
const END_RAW = 69.99 + TAIL;

// ---------- model glyph: a small neural net ----------
const NET_LAYERS = [3, 5, 5, 3];
function netNodes(cx, cy, s) {
  const out = [];
  NET_LAYERS.forEach((n, li) => {
    const x = cx + (li - (NET_LAYERS.length - 1) / 2) * 120 * s;
    for (let i = 0; i < n; i++) out.push({ x, y: cy + (i - (n - 1) / 2) * 90 * s, li, i });
  });
  return out;
}
function drawNet(cx, cy, s, T, o = {}) {
  const { color = BLUE, glow = 1, grey = false, pulses = 1, alpha = 1 } = o;
  const nodes = netNodes(cx, cy, s);
  ctx.save(); ctx.globalAlpha *= alpha;
  if (glow > 0) {
    const g = ctx.createRadialGradient(cx, cy, 20 * s, cx, cy, 380 * s);
    const c = grey ? '150,150,170' : color === BLUE ? '106,168,255' : color === MINT ? '93,255,176' : '255,138,61';
    g.addColorStop(0, `rgba(${c},${0.35 * glow})`); g.addColorStop(1, `rgba(${c},0)`);
    ctx.fillStyle = g; ctx.fillRect(cx - 400 * s, cy - 400 * s, 800 * s, 800 * s);
  }
  // edges
  const edges = [];
  ctx.lineWidth = 3 * s; ctx.strokeStyle = grey ? 'rgba(170,170,190,.25)' : 'rgba(160,200,255,.28)';
  ctx.beginPath();
  for (const a of nodes) for (const b of nodes) if (b.li === a.li + 1) { ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); edges.push([a, b]); }
  ctx.stroke();
  // pulses
  if (pulses > 0 && !grey) {
    for (let k = 0; k < 14 * pulses; k++) {
      const e = edges[Math.floor(hash(k * 13.1) * edges.length)];
      const p = (T * (0.9 + hash(k) * 0.8) + hash(k * 7)) % 1;
      ctx.fillStyle = '#fff';
      ctx.beginPath(); ctx.arc(lerp(e[0].x, e[1].x, p), lerp(e[0].y, e[1].y, p), 6 * s, 0, 7); ctx.fill();
    }
  }
  // nodes
  for (const n of nodes) {
    const act = grey ? 0.3 : 0.55 + 0.45 * Math.sin(T * 3 + n.li * 1.3 + n.i * 2.1);
    ctx.fillStyle = grey ? '#6b6f80' : color;
    ctx.globalAlpha = alpha * (0.5 + 0.5 * act);
    ctx.beginPath(); ctx.arc(n.x, n.y, 22 * s, 0, 7); ctx.fill();
    ctx.globalAlpha = alpha;
    ctx.strokeStyle = 'rgba(255,255,255,.7)'; ctx.lineWidth = 3 * s; ctx.stroke();
  }
  ctx.restore();
}

// ---------- chat bubbles ----------
function wrap(str, maxW, size, weight = 600) {
  ctx.font = `${weight} ${size}px ${FONT}`;
  const words = str.split(' '), lines = []; let cur = '';
  for (const w of words) { const t = cur ? cur + ' ' + w : w; if (ctx.measureText(t).width > maxW && cur) { lines.push(cur); cur = w; } else cur = t; }
  if (cur) lines.push(cur); return lines;
}
// reveal: 0..1 fraction of characters typed. Returns bubble height.
function bubble(y, str, who, lt, at, opts = {}) {
  const k = (lt - at) / 0.25; if (k <= 0) return 0;
  const { size = 46, typeSpeed = 40, maxW = 680, bg, fg = '#fff' } = opts;
  const chars = who === 'bot' ? Math.floor((lt - at) * typeSpeed) : str.length;
  const full = wrap(str, maxW, size);
  const shown = str.slice(0, chars);
  const lines = wrap(shown || ' ', maxW, size);
  ctx.font = `600 ${size}px ${FONT}`;
  const w = Math.max(...full.map(l => ctx.measureText(l).width)) + 64;
  const h = full.length * size * 1.3 + 44;
  const x = who === 'user' ? W - 70 - w : 170;
  ctx.save(); ctx.globalAlpha *= clamp(k * 2);
  const s = lerp(0.85, 1, backOut(k));
  ctx.translate(x + w / 2, y + h / 2); ctx.scale(s, s); ctx.translate(-(x + w / 2), -(y + h / 2));
  ctx.fillStyle = bg || (who === 'user' ? ORANGE : '#2a2f45');
  rrect(ctx, x, y, w, h, 34); ctx.fill();
  ctx.fillStyle = who === 'user' ? '#1a0d02' : fg; ctx.textAlign = 'left'; ctx.textBaseline = 'top';
  lines.forEach((l, i) => ctx.fillText(l, x + 32, y + 22 + i * size * 1.3));
  if (who === 'bot') drawNet(110, y + 50, 0.16, lt, { glow: 0, pulses: 0 });
  ctx.restore();
  return h;
}

function topShade(h = 470) {
  const g = ctx.createLinearGradient(0, 0, 0, h); g.addColorStop(0, 'rgba(0,0,0,.7)'); g.addColorStop(1, 'rgba(0,0,0,0)');
  ctx.fillStyle = g; ctx.fillRect(0, 0, W, h);
}
function stepTag(n, label, lt, color) {
  pill(`STEP ${n}`, W / 2, 175, 40, lt, 0.0, color, '#111');
  title(label, 285, 104, lt, 0.12, { color: '#fff' });
}
function stamp(str, y, lt, at, size = 76, color = '#d11f2f') {
  if (lt < at) return;
  const k = (lt - at) / 0.25;
  text(str, W / 2, y, size, { color: '#fff', pop: lerp(1.8, 1, easeOut(k)), alpha: clamp(k * 2), rot: -0.07, stroke: [color, 22] });
}
function checkMark(x, y, s, color = MINT) {
  ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 16 * s; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
  ctx.beginPath(); ctx.moveTo(x - 30 * s, y); ctx.lineTo(x - 8 * s, y + 24 * s); ctx.lineTo(x + 34 * s, y - 26 * s); ctx.stroke(); ctx.restore();
}
function docTile(x, y, s, label, hue, a = 1) {
  ctx.save(); ctx.globalAlpha *= a; ctx.translate(x, y); ctx.scale(s, s);
  ctx.fillStyle = '#e9ecf5'; rrect(ctx, -70, -88, 140, 176, 14); ctx.fill();
  ctx.fillStyle = hue; rrect(ctx, -70, -88, 140, 36, [14, 14, 0, 0]); ctx.fill();
  ctx.fillStyle = '#b5bccd'; for (let i = 0; i < 5; i++) ctx.fillRect(-50, -30 + i * 22, i === 4 ? 60 : 100, 9);
  ctx.fillStyle = '#111'; ctx.font = `800 22px ${FONT}`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText(label, 0, -70);
  ctx.restore();
}

// ---------- scenes ----------
const SCENES = [
  { s: 0.00, e: 5.59, draw: sceneHook },
  { s: 5.59, e: 13.70, draw: scenePretrain },
  { s: 13.70, e: 24.97, draw: sceneBase },
  { s: 24.97, e: 35.91, draw: sceneSFT },
  { s: 35.91, e: 47.31, draw: sceneFeedback },
  { s: 47.31, e: 52.29, draw: sceneRLHF },
  { s: 52.29, e: 61.52, draw: sceneLoRA },
  { s: 61.52, e: 66.30, draw: sceneRecap },
  { s: 66.30, e: END_RAW, draw: sceneCloser },
];

function sceneHook(lt, T) {
  background('#121a3a', '#04060f');
  const wob = lt < 4.2 ? Math.sin(lt * 9) * 6 : 0;
  drawNet(W / 2 + wob, 900, 1.25, T, { color: lt < 4.2 ? '#8a8fa8' : BLUE, glow: 1 });
  if (lt < 4.2) {
    // confused output marks
    for (let i = 0; i < 5; i++) {
      const a = (lt * 0.8 + i / 5) * Math.PI * 2;
      text('?', W / 2 + Math.cos(a) * 380, 900 + Math.sin(a) * 300, 90, { color: PINK, alpha: clamp(lt * 2) });
    }
    title('EVERY AI CHATBOT', 220, 84, lt, 0.05);
    title('started out kind of useless', 320, 58, lt, 1.6, { color: PINK, weight: 700 });
  } else {
    title('HOW AI GETS TUNED', 260, 92, lt, 4.2, { color: GOLD });
    pill('1 · Pre-training', W / 2, 1300, 50, lt, 4.4, BLUE);
    pill('2 · Fine-tuning', W / 2, 1420, 50, lt, 4.6, MINT);
    pill('3 · Feedback', W / 2, 1540, 50, lt, 4.8, ORANGE);
  }
}

const SOURCES = [['wiki', '#6aa8ff'], ['news', '#ff6fb5'], ['books', '#ffd25e'], ['forums', '#5dffb0'], ['code', '#b88aff'], ['blogs', '#ff8a3d']];
function scenePretrain(lt, T) {
  background('#0d1430', '#03050d');
  const ny = lt < 6.9 ? 1000 : lerp(1000, 760, ease((lt - 6.9) / 0.5));
  const ns = lt < 6.9 ? 1.1 : lerp(1.1, 0.75, ease((lt - 6.9) / 0.5));
  // documents flying in from all sides
  if (lt > 1.6 && lt < 7.6) {
    for (let i = 0; i < 36; i++) {
      const t0 = 1.6 + hash(i * 3.3) * 5, p = (lt - t0) / 1.1; if (p < 0 || p > 1) continue;
      const a = hash(i * 9.1) * Math.PI * 2, R = 900;
      const e = ease(p);
      const [lab, hue] = SOURCES[i % SOURCES.length];
      docTile(lerp(W / 2 + Math.cos(a) * R, W / 2, e), lerp(ny + Math.sin(a) * R, ny, e), lerp(0.9, 0.15, e), lab, hue, 1 - p * 0.3);
    }
    title('reads a huge chunk of the internet', 1560, 46, lt, 1.8, { weight: 700 });
  }
  drawNet(W / 2, ny, ns, T, { color: BLUE, glow: 1, pulses: 1.5 });
  topShade(380); stepTag(1, 'PRE-TRAINING', lt, BLUE);
  // guess the next word
  if (lt > 6.9) {
    const k = easeOut((lt - 6.9) / 0.4);
    ctx.save(); ctx.globalAlpha = k;
    ctx.fillStyle = 'rgba(20,26,56,.95)'; rrect(ctx, 80, 1090, 920, 470, 36); ctx.fill();
    ctx.font = `700 60px ${FONT}`; ctx.textAlign = 'left'; ctx.textBaseline = 'middle'; ctx.fillStyle = '#fff';
    const pre = 'The cat sat on the ';
    ctx.fillText(pre, 130, 1170);
    const bx = 130 + ctx.measureText(pre).width;
    const done = lt > 8.0;
    ctx.fillStyle = done ? GOLD : 'rgba(255,255,255,.5)';
    if (done) ctx.fillText('mat', bx, 1170); else ctx.fillRect(bx, 1195, 150, 6);
    const opts = [['mat', 62], ['floor', 21], ['sofa', 9], ['moon', 1]];
    opts.forEach(([w_, pct], i) => {
      const y = 1270 + i * 70, g = easeOut((lt - 7.1 - i * 0.08) / 0.6);
      ctx.fillStyle = '#c9d2ee'; ctx.font = `600 42px ${FONT}`; ctx.fillText(w_, 130, y);
      ctx.fillStyle = i === 0 ? GOLD : BLUE; rrect(ctx, 290, y - 20, Math.max(4, 560 * pct / 62 * g), 40, 12); ctx.fill();
      ctx.fillStyle = '#fff'; ctx.font = `700 38px ${FONT}`; ctx.fillText(Math.round(pct * g) + '%', 290 + 560 * pct / 62 * g + 16, y);
    });
    ctx.restore();
    title('GUESS THE NEXT WORD', 1030, 60, lt, 6.95, { color: GOLD });
  }
}

function sceneBase(lt, T) {
  background('#1b1030', '#06030d');
  const chat = lt > 4.84;
  if (!chat) {
    drawNet(W / 2, 1020, 1.1, T, { color: BLUE, glow: 1.3, pulses: 3 });
    const n = Math.floor(lerp(0, 3, easeOut(lt / 1.0)));
    title('× TRILLIONS', 260, 120, lt, 0.0, { color: GOLD });
    title(`of guesses`, 370, 52, lt, 0.3, { weight: 700 });
    [['grammar', 1.7, BLUE], ['facts', 2.5, MINT], ['reasoning', 3.3, PINK]].forEach(([w_, at, c], i) => {
      pill(`✓ ${w_}`, [260, 820, 540][i], [640, 640, 1430][i], 50, lt, at, c);
    });
  } else {
    const l2 = lt - 4.84;
    title('BUT ASK IT A QUESTION...', 230, 70, l2, 0.0);
    bubble(480, 'How do I bake bread?', 'user', l2, 0.5);
    bubble(680, 'How do I bake cake? How do I bake cookies? How do I bake a pie? How do I...', 'bot', l2, 1.4, { typeSpeed: 32 });
    stamp('AUTOCOMPLETE', 1260, lt, 8.83, 96);
    stamp('≠ ASSISTANT', 1390, lt, 9.3, 96);
  }
}

function sceneSFT(lt, T) {
  background('#08201a', '#020806');
  stepTag(2, 'FINE-TUNING', lt, MINT);
  if (lt < 4.44) {
    drawNet(W / 2, 760, 0.9, T, { color: MINT, glow: 1, pulses: 1.5 });
    if (lt > 1.89) {
      for (let i = 0; i < 18; i++) {
        const t0 = 1.89 + i * 0.13, p = (lt - t0) / 0.9; if (p < 0 || p > 1) continue;
        const e = ease(p), x0 = 160 + hash(i * 5) * 760;
        ctx.save(); ctx.globalAlpha = 1 - p * 0.5;
        const x = lerp(x0, W / 2, e), y = lerp(1700, 760, e), s = lerp(1, 0.2, e);
        ctx.translate(x, y); ctx.scale(s, s); ctx.rotate((hash(i) - 0.5) * 0.4);
        ctx.fillStyle = '#eef2ff'; rrect(ctx, -200, -110, 400, 220, 22); ctx.fill();
        ctx.fillStyle = ORANGE; rrect(ctx, -170, -80, 230, 46, 23); ctx.fill();
        ctx.fillStyle = '#2a2f45'; rrect(ctx, -110, 5, 280, 70, 23); ctx.fill();
        ctx.restore();
      }
      const n = Math.floor(lerp(0, 10000, easeOut((lt - 1.9) / 2.2)));
      title(`${n.toLocaleString()} example chats`, 1300, 64, lt, 1.95, { color: MINT });
    }
  } else if (lt < 6.86) {
    const l2 = lt - 4.44;
    title('EXAMPLE #4,812', 470, 52, l2, 0.0, { color: MINT, weight: 700 });
    ctx.save(); const k = backOut(l2 / 0.4); ctx.globalAlpha = clamp(l2 * 3);
    ctx.translate(W / 2, 950); ctx.scale(lerp(0.7, 1, k), lerp(0.7, 1, k)); ctx.translate(-W / 2, -950);
    ctx.fillStyle = '#141a2c'; rrect(ctx, 90, 580, 900, 760, 40); ctx.fill();
    ctx.strokeStyle = MINT; ctx.lineWidth = 5; ctx.stroke();
    ctx.restore();
    bubble(640, 'How do I bake bread?', 'user', l2, 0.1);
    bubble(850, 'Mix flour, water, yeast and salt. Knead, let it rise for an hour, then bake at 230°C.', 'bot', l2, 0.8, { typeSpeed: 200, maxW: 640 });
    text('GREAT ANSWER', W / 2, 1260, 44, { color: MINT, weight: 800, alpha: clamp((l2 - 1.0) * 3) });
  } else {
    const l2 = lt - 6.86;
    title('It learns the job', 470, 60, l2, 0.0, { color: '#fff' });
    bubble(640, 'How do I fix a flat bike tire?', 'user', l2, 0.3);
    bubble(840, 'Pop the tire off, find the hole, patch it, pump it back up. Done!', 'bot', l2, 1.0, { typeSpeed: 45 });
    if (lt > 8.2) checkMark(W / 2, 1320, 2.2);
    pill('you ask → it helps', W / 2, 1490, 56, lt, 8.3, MINT);
  }
}

const PAIRS = [
  ['Bread? Just buy some.', 'Sure! Here\'s an easy 4-step recipe...', 1],
  ['idk, google it', 'Great question. The short answer is...', 1],
  ['Here\'s a clear summary in 3 bullets.', 'Well, it depends, and also, um...', 0],
  ['That\'s unsafe — here\'s a safer way.', 'Sure, mix those chemicals!', 0],
  ['Honestly, I\'m not sure. Here\'s why...', 'Definitely 100% true (made up).', 0],
];
function answerCard(x, y, w, h, label, str, state) { // state: 0 neutral, 1 picked, -1 rejected
  ctx.save();
  ctx.globalAlpha *= state < 0 ? 0.38 : 1;
  ctx.fillStyle = '#1c2236'; rrect(ctx, x, y, w, h, 30); ctx.fill();
  ctx.lineWidth = state > 0 ? 10 : 4; ctx.strokeStyle = state > 0 ? MINT : 'rgba(255,255,255,.2)'; ctx.stroke();
  text(label, x + w / 2, y + 60, 54, { color: state > 0 ? MINT : '#fff' });
  const lines = wrap(str, w - 60, 40);
  ctx.fillStyle = '#e8ebf2'; ctx.font = `600 40px ${FONT}`; ctx.textAlign = 'center'; ctx.textBaseline = 'top';
  lines.forEach((l, i) => ctx.fillText(l, x + w / 2, y + 130 + i * 52));
  ctx.restore();
  if (state > 0) checkMark(x + w / 2, y + h - 70, 1.6);
}
function sceneFeedback(lt, T) {
  background('#26130a', '#0a0402');
  stepTag(3, 'FEEDBACK', lt, ORANGE);
  if (lt < 1.77) { drawNet(W / 2, 950, 1.0, T, { color: ORANGE, glow: 1 }); return; }
  // pair index: first pair stays until 5.14, then cycle fast
  let idx = 0, local = lt - 1.77;
  if (lt > 5.14) { const c = (lt - 5.14) / 0.7; idx = 1 + Math.floor(c) % (PAIRS.length - 1); local = (c % 1) * 0.7 + 1.9; }
  const [a, b, win] = PAIRS[idx];
  const picked = lt > 5.14 ? local > 2.15 : lt > 3.59 + 0.5;
  const sA = picked ? (win === 0 ? 1 : -1) : 0, sB = picked ? (win === 1 ? 1 : -1) : 0;
  const k = easeOut(local / 0.4);
  answerCard(lerp(-500, 60, k), 470, 460, 620, 'A', a, sA);
  answerCard(lerp(1500, 560, k), 470, 460, 620, 'B', b, sB);
  // human cursor
  if (lt > 3.59 && lt < 5.14) {
    const p = ease((lt - 3.59) / 0.5);
    const cx = lerp(W / 2, 790, p), cy = lerp(1500, 940, p);
    ctx.save(); ctx.translate(cx, cy); ctx.fillStyle = '#fff'; ctx.strokeStyle = '#000'; ctx.lineWidth = 4;
    ctx.beginPath(); ctx.moveTo(0, 0); ctx.lineTo(0, 70); ctx.lineTo(18, 54); ctx.lineTo(32, 84); ctx.lineTo(44, 78); ctx.lineTo(30, 50); ctx.lineTo(54, 50); ctx.closePath(); ctx.fill(); ctx.stroke(); ctx.restore();
    text('a human picks', W / 2, 1200, 50, { weight: 700, alpha: clamp((lt - 3.6) * 3) });
  }
  if (lt > 5.14) {
    const n = Math.floor(lerp(1, 100000, easeOut((lt - 5.14) / 3)));
    text(`× ${n.toLocaleString()}`, W / 2, 1180, 72, { color: GOLD });
  }
  pill('Clearer', 230, 1360, 52, lt, 8.79, BLUE);
  pill('Safer', 540, 1360, 52, lt, 9.51, MINT);
  pill('More honest', 840, 1360, 52, lt, 10.33, PINK);
}

function sceneRLHF(lt, T) {
  background('#1a0f2e', '#06030c');
  const rows = [['R', 'einforcement'], ['L', 'earning'], ['H', 'uman'], ['F', 'eedback']];
  const pre = ['', '', 'from ', ''];
  title("THAT'S CALLED", 230, 56, lt, 0.0, { weight: 700, color: '#c9cbe0' });
  rows.forEach(([L, rest], i) => {
    const y = 520 + i * 230;
    const k = (lt - 0.35 - i * 0.35) / 0.3;
    if (k <= 0) return;
    const ex = easeOut((lt - 2.34 - i * 0.45) / 0.4);
    const big = 200;
    const x = lerp(W / 2, 140, ex);
    text(L, x, y, big, { color: ORANGE, pop: lerp(0.5, 1, backOut(k)), alpha: clamp(k * 2), align: ex > 0 ? 'left' : 'center' });
    if (ex > 0) {
      ctx.font = `900 ${big}px ${FONT}`; const lw = ctx.measureText(L).width;
      text(rest, 140 + lw + 6, y + 30, 64, { align: 'left', alpha: ex, weight: 700 });
      if (pre[i]) text(pre[i], 140 - 10, y + 30, 40, { align: 'right', alpha: ex, weight: 600, color: '#9aa3c0' });
    }
  });
}

function sceneLoRA(lt, T) {
  background('#0b1626', '#02050a');
  title('BONUS', 200, 62, lt, 0.0, { color: GOLD });
  if (lt < 7.41) title('Teach it YOUR stuff', 300, 74, lt, 0.82);
  else { title('LoRA', 330, 150, lt, 7.41, { color: PINK }); }
  // big frozen model
  drawNet(430, 950, 1.35, T, { grey: true, glow: 0.6 });
  // lock badge
  ctx.save(); ctx.globalAlpha = clamp((lt - 4.5) * 2);
  ctx.fillStyle = '#c9ced8'; ctx.lineWidth = 12; ctx.strokeStyle = '#c9ced8';
  ctx.beginPath(); ctx.arc(430, 590, 30, Math.PI, 0); ctx.stroke(); rrect(ctx, 390, 590, 80, 64, 12); ctx.fill();
  ctx.restore();
  text('whole brain: untouched', 430, 1340, 40, { weight: 700, color: '#a6acc2', alpha: clamp((lt - 4.5) * 2) });
  // tickets flying into tiny add-on
  const ax = 900, ay = 950;
  if (lt > 2.0) for (let i = 0; i < 10; i++) {
    const t0 = 2.0 + i * 0.22, p = (lt - t0) / 0.8; if (p < 0 || p > 1) continue;
    const e = ease(p);
    docTile(lerp(900 + (hash(i) - 0.5) * 200, ax, e), lerp(1750, ay, e), lerp(0.8, 0.15, e), 'TICKET', PINK, 1 - p * 0.4);
  }
  const snap = easeOut((lt - 3.0) / 0.5);
  if (snap > 0) {
    ctx.save(); ctx.strokeStyle = PINK; ctx.lineWidth = 6; ctx.setLineDash([16, 12]);
    ctx.beginPath(); ctx.moveTo(620, 950); ctx.lineTo(lerp(620, 820, snap), 950); ctx.stroke(); ctx.restore();
    drawNet(ax, ay, 0.45 * backOut((lt - 3.0) / 0.5), T, { color: PINK, glow: 1.2, pulses: 2 });
    text('tiny add-on', ax, 1150, 44, { color: PINK, alpha: snap });
  }
  if (lt > 7.41) text('(Low-Rank Adaptation)', W / 2, 1480, 42, { weight: 600, color: '#c9cbe0', alpha: clamp((lt - 7.6) * 2) });
}

function sceneRecap(lt, T) {
  background('#101530', '#03050d');
  title('SO...', 230, 90, lt, 0.0, { color: GOLD });
  const rows = [[0.57, 'Read the internet', 'pre-training', BLUE], [1.54, 'Study good examples', 'fine-tuning', MINT], [3.07, 'Get coached by humans', 'RLHF', ORANGE]];
  rows.forEach(([at, main, sub, c], i) => {
    const y = 560 + i * 300, k = easeOut((lt - at) / 0.4);
    if (k <= 0) return;
    ctx.save(); ctx.globalAlpha = k; ctx.translate(lerp(-120, 0, k), 0);
    ctx.fillStyle = c; ctx.beginPath(); ctx.arc(170, y, 70, 0, 7); ctx.fill();
    text(String(i + 1), 170, y + 4, 80, { color: '#111' });
    text(main, 280, y - 22, 60, { align: 'left' });
    text(sub, 280, y + 46, 40, { align: 'left', color: c, weight: 700 });
    ctx.restore();
  });
}

function sceneCloser(lt, T) {
  background('#121a3a', '#04060f');
  drawNet(W / 2, 1000, 1.3, T, { color: BLUE, glow: 1.3, pulses: 2, alpha: 0.35 });
  const k1 = (lt - 0.0) / 0.35, k2 = (lt - 1.93) / 0.35;
  text('SMART', W / 2, 640, 170, { color: BLUE, pop: lerp(1.5, 1, backOut(k1)), alpha: clamp(k1 * 2), stroke: ['#000', 18] });
  text('comes from reading', W / 2, 790, 60, { weight: 700, alpha: clamp((lt - 0.4) * 3) });
  if (lt > 1.93) {
    text('HELPFUL', W / 2, 1110, 170, { color: ORANGE, pop: lerp(1.5, 1, backOut(k2)), alpha: clamp(k2 * 2), stroke: ['#000', 18] });
    text('comes from coaching', W / 2, 1260, 60, { weight: 700, alpha: clamp((lt - 2.3) * 3) });
  }
  const fo = clamp((lt - (END_RAW - 66.30 - 0.45)) / 0.45);
  if (fo > 0) { ctx.fillStyle = `rgba(0,0,0,${fo})`; ctx.fillRect(0, 0, W, H); }
}
