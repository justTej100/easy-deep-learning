/** Where a wire turns when its target starts a new row further down. */
const wraps = (sx: number, sy: number, tx: number, ty: number) => tx < sx && ty - sy > 150;
/** High enough to clear a skip connection in the row below. */
const turn = (ty: number) => ty - 130;

/** Shortcuts arch over the layers they skip; row ends run back to the start of the next row. */
export function edgePath(sx: number, sy: number, tx: number, ty: number, skip: boolean) {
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
  if (!skip && wraps(sx, sy, tx, ty)) return { x: (sx + tx) / 2, y: turn(ty) };
  return { x: (sx + tx) / 2, y: (sy + ty) / 2 - (skip ? 99 : 0) };
}
