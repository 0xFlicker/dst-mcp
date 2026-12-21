// All marks are drawn in a 1920 x 1080 coordinate system.
export const ink = '#151319', paper = '#fff4dc', gold = '#ffd064', red = '#ff725f', jade = '#78e4c0';
export const tones = { red, gold, jade };
export const clamp = t => Math.max(0, Math.min(1, t));
export const ease = t => 1 - (1 - clamp(t)) ** 3;

export function layer(g, x, y, alpha, fn, scale = 1, angle = 0) {
  if (alpha <= 0) return;
  g.save();
  g.globalAlpha *= clamp(alpha);
  g.translate(x, y);
  g.scale(scale, scale);
  g.rotate(angle);
  fn();
  g.restore();
}

export function path(g, points, fill, stroke, width = 1) {
  g.beginPath();
  for (let i = 0; i < points.length; i += 2) {
    if (i === 0) g.moveTo(points[0], points[1]);
    else g.lineTo(points[i], points[i + 1]);
  }
  if (fill) { g.fillStyle = fill; g.fill(); }
  if (stroke) { g.lineWidth = width; g.strokeStyle = stroke; g.stroke(); }
}

export function dot(g, x, y, r, fill, stroke, width = 2) {
  g.beginPath();
  g.arc(x, y, r, 0, Math.PI * 2);
  if (fill) { g.fillStyle = fill; g.fill(); }
  if (stroke) { g.strokeStyle = stroke; g.lineWidth = width; g.stroke(); }
}

export function label(g, text, x, y, size, color, align = 'left', font = 'Impact', outline = 0) {
  g.font = size + 'px "' + font + '", "Arial"';
  g.textAlign = align;
  g.textBaseline = 'alphabetic';
  g.lineJoin = 'round';
  if (outline) { g.lineWidth = outline; g.strokeStyle = ink; g.strokeText(text, x, y); }
  g.fillStyle = color;
  g.fillText(text, x, y);
}

// Tapered, uneven ends keep the silhouettes legible over both day and night footage.
export function swash(g, x, y, w, h, color = ink) {
  layer(g, x, y, 1, () => {
    g.scale(w / 400, h / 100);
    path(g, [-3,4, 147,3, 398,0, 375,8, 400,8, 385,21, 395,23, 381,37,
      389,39, 377,62, 399,61, 371,73, 391,77, 368,89, 392,93, 174,96, 77,98,
      89,95, 0,100, 12,92, 1,90, 19,76, 0,75, 9,60, 6,53, 15,36, 0,38, 10,18, 1,14, 15,11], color);
    path(g, [180,0, 370,-3, 320,2, 170,4],color);
    path(g, [45,101, 327,95, 142,102],color);
    path(g, [347,80, 407,73, 393,78],color);
  });
}

export function shade(g, from, to, opacity = .8) {
  const grad = g.createLinearGradient(0, from, 0, to);
  grad.addColorStop(0, 'rgba(10,8,15,' + opacity + ')');
  grad.addColorStop(1, 'rgba(10,8,15,0)');
  g.fillStyle = grad;
  g.fillRect(0, Math.min(from, to), 1920, Math.abs(from - to));
}

export function heart(g, x, y, scale, color) {
  layer(g, x, y, 1, () => {
    g.beginPath();
    g.moveTo(0, 22);
    g.bezierCurveTo(-6,14,-27,1,-23,-12);
    g.bezierCurveTo(-20,-25,-6,-22,0,-13);
    g.bezierCurveTo(13,-31,30,-15,21,-1);
    g.quadraticCurveTo(16,8,0,22);
    g.fillStyle = color; g.fill();
    path(g, [-17,-8,-15,-14,-9,-16,-12,-12], paper);
  }, scale);
}

export function steak(g, x, y, scale, active) {
  layer(g, x, y, 1, () => {
    g.beginPath();
    g.moveTo(-26,-7);
    g.bezierCurveTo(-29,-27,2,-31,13,-11);
    g.bezierCurveTo(21,-1,36,0,29,15);
    g.bezierCurveTo(22,28,13,11,-7,18);
    g.bezierCurveTo(-25,24,-34,11,-26,-7);
    g.fillStyle = active ? '#dd5240' : '#383039'; g.fill();
    g.strokeStyle = active ? '#ffdfa1' : '#9d8f86'; g.lineWidth = 3.5; g.stroke();
    dot(g, -7,-4,8, active ? paper : '#766669');
    dot(g, -7,-4,3.8, active ? '#bd4c34' : '#383039');
    path(g,[7,3, 16,2, 24,8, 16,5], active ? '#ffd38f' : '#938381');
  },scale,-.44);
}

export function horn(g, x, y, scale, color) {
  layer(g,x,y,1,() => {
    path(g,[-13,-7,-22,-12,-29,-25,-28,-8,-21,0,-12,2,12,2,22,0,28,-9,29,-25,21,-12,10,-6],paper,ink,3);
    path(g,[-14,-10,-7,-14,0,-13,5,-17,15,-10,19,1,14,14,6,20,0,17,-7,21,-17,10,-19,1,-14,-10],color,ink,3);
    dot(g,-7,1,2.2,ink); dot(g,7,1,2.2,ink);
    path(g,[-7,8,0,6,8,8,6,13,0,14,-7,12],ink);
  },scale);
}

export function spider(g, x, y, scale, color) {
  layer(g,x,y,1,() => {
    g.lineJoin = 'round';
    for (const s of [-1,1]) for (let k=-1;k<=1;k++)
      path(g,[s*6, k*7, s*(20-Math.abs(k)*4),k*14-5, s*(29-Math.abs(k)*3), k*15+6],null,color,3.5);
    dot(g,0,-2,14,color,ink,2);
    dot(g,0,10,9,color,ink);
    for (const s of [-1,1]) dot(g,s*5,-2,2.5,ink);
  },scale);
}
