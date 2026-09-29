/** Where a wire turns when its target starts a new row further down. */
const wraps = (sx: number, sy: number, tx: number, ty: number) => tx < sx && ty - sy > 150;
const ROW = 150;
/** High enough to clear a skip connection in the row below. */
const turn = (ty: number) => ty - 130;

/** How far left of the network a shortcut runs when it passes whole rows. */
export const LANE = 36;

/** A line through these points with rounded corners. */
function through(points: Array<[number, number]>, r = 10) {
  let d = `M${points[0][0]} ${points[0][1]}`;
  for (let i = 1; i < points.length - 1; i++) {
    const [[px, py], [x, y], [nx, ny]] = [points[i - 1], points[i], points[i + 1]];
    const into = Math.min(r, Math.hypot(x - px, y - py) / 2);
    const from = Math.min(r, Math.hypot(nx - x, ny - y) / 2);
    d += ` L${x - Math.sign(x - px) * into} ${y - Math.sign(y - py) * into} Q${x} ${y} ${x + Math.sign(nx - x) * from} ${y + Math.sign(ny - y) * from}`;
  }
  const end = points[points.length - 1];
  return `${d} L${end[0]} ${end[1]}`;
}

/** Shortcuts arch over the layers they skip; row ends run back to the start of the next row. */
export function edgePath(sx: number, sy: number, tx: number, ty: number, skip: boolean) {
  if (skip && ty - sy > ROW) {
    const [x, y] = [sx + 10, ty - 118];
    // One row down: straight through the gap. Further: down the left side, clear of the rows between.
    const middle: Array<[number, number]> = ty - sy < 400 ? [[x, y]] : [[x, sy + 126], [-LANE, sy + 126], [-LANE, y]];
    return through([[sx, sy], [x, sy], ...middle, [tx - 14, y], [tx - 14, ty], [tx, ty]]);
  }
  if (skip) {
    const lift = 132;
    return `M${sx} ${sy} C${sx + 30} ${sy - lift} ${tx - 30} ${ty - lift} ${tx} ${ty}`;
  }
  if (wraps(sx, sy, tx, ty)) {
    const y = turn(ty);
    const r = 12;
    return `M${sx} ${sy} h8 q${r} 0 ${r} ${r} V${y - r} q0 ${r} ${-r} ${r} H${tx - 8} q${-r} 0 ${-r} ${r} V${ty - r} q0 ${r} ${r} ${r} H${tx}`;
  }
  const bend = Math.max(12, Math.abs(tx - sx) / 2);
  return `M${sx} ${sy} C${sx + bend} ${sy} ${tx - bend} ${ty} ${tx} ${ty}`;
}

export function edgeMiddle(sx: number, sy: number, tx: number, ty: number, skip: boolean) {
  if (skip && ty - sy > ROW) return ty - sy < 400 ? { x: (sx + tx) / 2, y: ty - 118 } : { x: -LANE, y: (sy + ty) / 2 };
  if (wraps(sx, sy, tx, ty)) return { x: (sx + tx) / 2, y: turn(ty) };
  return { x: (sx + tx) / 2, y: (sy + ty) / 2 - (skip ? 99 : 0) };
}
