import type { ReactNode } from "react";
import { LAYERS } from "@/core/layers";
import type { LayerType, Params, Tensor } from "@/core/types";

/**
 * Draws a layer as the data it produces: stacked sheets for feature maps,
 * a column of neurons for vectors, a grid of steps for sequences.
 * Regular glyphs are 132×128 centered on (66, 64); slim ones 76×56 on (38, 28).
 */

export type GlyphProps = {
  type: LayerType;
  params: Params;
  ins: Tensor[];
  out: Tensor | null;
  classNames: string[];
};

const CX = 66;
const CY = 64;
const range = (n: number) => Array.from({ length: n }, (_, i) => i);

/** Bigger images draw bigger, on a log scale so 4×4 and 224×224 both fit. */
const side = (pixels: number) => Math.max(14, Math.min(84, 5 + 16.5 * Math.log2(pixels)));

function Sheets({ shape, children }: { shape: number[]; children?: (box: { x: number; y: number; w: number; h: number }) => ReactNode }) {
  const [channels, height, width] = shape;
  const count = Math.min(7, 1 + Math.round(Math.log2(channels)));
  const step = 5;
  const [w, h] = [side(width), side(height)];
  const x = CX - (w + (count - 1) * step) / 2;
  const y = CY - (h - (count - 1) * step) / 2;
  return (
    <g>
      {range(count).map((i) => {
        const back = count - 1 - i;
        return <rect key={i} className="g-sheet" x={x + back * step} y={y - back * step} width={w} height={h} rx={2} />;
      })}
      {children?.({ x, y, w, h })}
    </g>
  );
}

const rowsFor = (n: number, max: number) => Math.min(max, n);

function Neurons({ count, x = CX, fan = 0 }: { count: number; x?: number; fan?: number }) {
  const shown = rowsFor(count, 7);
  const gap = 15;
  const top = CY - ((shown - 1) * gap) / 2;
  const inputs = rowsFor(fan, 6);
  const inTop = CY - ((inputs - 1) * gap) / 2;
  const more = count > shown;
  return (
    <g>
      {range(inputs).map((i) =>
        range(shown).map((j) => <line key={`${i}-${j}`} className="g-wire" x1={x - 44} y1={inTop + i * gap} x2={x} y2={top + j * gap} />),
      )}
      {range(inputs).map((i) => (
        <circle key={i} className="g-dot" cx={x - 44} cy={inTop + i * gap} r={2} />
      ))}
      {range(shown).map((j) =>
        more && j === shown - 2 ? (
          <g key={j}>
            {[-3.5, 0, 3.5].map((d) => (
              <circle key={d} className="g-dot" cx={x} cy={top + j * gap + d} r={1.1} />
            ))}
          </g>
        ) : (
          <circle key={j} className="g-neuron" cx={x} cy={top + j * gap} r={5.5} />
        ),
      )}
    </g>
  );
}

/** Steps run left to right, features top to bottom. */
function gridBox(shape: number[]) {
  const cols = rowsFor(shape[0], 10);
  const rows = Math.max(1, Math.min(6, Math.round(Math.log2(shape[1])) + 1));
  const cell = 9;
  return { cols, rows, cell, x: CX - (cols * cell) / 2, y: CY - (rows * cell) / 2 };
}

function Grid({ shape, children }: { shape: number[]; children?: (b: ReturnType<typeof gridBox>) => ReactNode }) {
  const b = gridBox(shape);
  return (
    <g>
      {range(b.cols).map((i) => (
        <rect key={i} className="g-sheet" x={b.x + i * b.cell + 0.75} y={b.y} width={b.cell - 1.5} height={b.rows * b.cell} rx={1.5} />
      ))}
      {range(b.rows - 1).map((j) => (
        <line key={j} className="g-gap" x1={b.x} x2={b.x + b.cols * b.cell} y1={b.y + (j + 1) * b.cell} y2={b.y + (j + 1) * b.cell} />
      ))}
      {children?.(b)}
    </g>
  );
}

function Arcs({ box, causal }: { box: ReturnType<typeof gridBox>; causal?: boolean }) {
  const at = (i: number) => box.x + (i + 0.5) * box.cell;
  const lastCol = box.cols - 1;
  const mid = Math.floor(lastCol / 2);
  const from = causal ? lastCol : mid;
  return (
    <g>
      {range(box.cols)
        .filter((i) => i !== from && (i % 2 === from % 2 || i === lastCol || i === 0))
        .map((i) => {
          const lift = 7 + Math.abs(i - from) * 3.6;
          return <path key={i} className="g-line" d={`M${at(from)} ${box.y - 2} Q${(at(from) + at(i)) / 2} ${box.y - 2 - lift * 1.6} ${at(i)} ${box.y - 2}`} />;
        })}
      <circle className="g-solid" cx={at(from)} cy={box.y - 2} r={2.4} />
    </g>
  );
}

function Labels({ names }: { names: string[] }) {
  const shown = names.length > 7 ? names.slice(0, 6) : names;
  const gap = 15;
  const total = shown.length + (names.length > shown.length ? 1 : 0);
  const top = CY - ((total - 1) * gap) / 2;
  return (
    <g>
      {shown.map((name, i) => (
        <g key={i}>
          <circle className="g-neuron" cx={34} cy={top + i * gap} r={5} />
          <text className="g-text" x={45} y={top + i * gap + 3.5}>
            {name.length > 13 ? `${name.slice(0, 12)}…` : name}
          </text>
        </g>
      ))}
      {total > shown.length && (
        <text className="g-text g-faint" x={45} y={top + shown.length * gap + 3.5}>
          +{names.length - shown.length} more
        </text>
      )}
    </g>
  );
}

function Shape({ out }: { out: Tensor }) {
  if (out.tokens) {
    return (
      <g>
        {[34, 22, 40, 28, 18, 36].map((w, i) => (
          <rect key={i} className="g-sheet" x={CX - 21} y={CY - 42 + i * 14.5} width={w} height={9} rx={2.5} />
        ))}
      </g>
    );
  }
  if (out.shape.length === 3) return <Sheets shape={out.shape} />;
  if (out.shape.length === 2) return <Grid shape={out.shape} />;
  return <Neurons count={out.shape[0]} />;
}

const CURVES: Partial<Record<LayerType, string>> = {
  ReLU: "M24 32 H38 L50 18",
  LeakyReLU: "M24 35 L38 31 L50 18",
  GELU: "M24 31 C32 31 34 36 39 31 L50 17",
  SiLU: "M24 30 C31 31 34 37 40 31 L50 17",
  SiTU: "M24 30 C30 31 34 36 39 28 C43 20 46 18 52 18",
  Sigmoid: "M24 37 C36 37 40 19 52 19",
  Tanh: "M24 38 C37 38 39 18 52 18",
};

function Slim({ type, params }: GlyphProps) {
  const curve = CURVES[type];
  let mark: ReactNode = null;
  if (curve) {
    mark = (
      <>
        <path className="g-axis" d="M23 32 H53 M38 15 V41" />
        <path className="g-line g-thick" d={curve} />
      </>
    );
  } else if (type === "Softmax") {
    mark = [6, 10, 20, 8].map((h, i) => <rect key={i} className="g-solid" x={26.5 + i * 6.2} y={38 - h} width={4.2} height={h} rx={1.2} />);
  } else if (type === "Dropout") {
    const off = Number(params.p) > 0.45 ? [0, 2, 4, 5, 7] : [1, 5, 6];
    mark = range(9).map((i) => <circle key={i} className={off.includes(i) ? "g-hollow" : "g-solid"} cx={29 + (i % 3) * 9} cy={19 + Math.floor(i / 3) * 9} r={2.7} />);
  } else if (type === "BatchNorm" || type === "LayerNorm" || type === "RMSNorm") {
    mark = (
      <>
        <path className="g-axis" d="M23 37 H53" />
        <path className="g-line g-thick" d="M24 36 C32 36 33 17 38 17 C43 17 44 36 52 36" />
      </>
    );
  } else if (type === "Flatten") {
    mark = (
      <>
        {range(9).map((i) => (
          <rect key={i} className="g-solid" x={24 + (i % 3) * 5} y={21 + Math.floor(i / 3) * 5} width={3.8} height={3.8} rx={0.8} />
        ))}
        <path className="g-line" d="M41 28 H46 M44 26 L46 28 L44 30" />
        {range(6).map((i) => (
          <rect key={i} className="g-solid" x={49} y={14 + i * 4.8} width={3.6} height={3.6} rx={0.8} />
        ))}
      </>
    );
  } else if (type === "PositionalEncoding") {
    mark = <path className="g-line g-thick" d="M24 28 C27 16 30 16 33 28 S39 40 42 28 S48 16 52 28" />;
  } else if (type === "LocalNorm") {
    mark = [7, 11, 20, 11, 7].map((h, i) => <rect key={i} className={i === 2 ? "g-solid" : "g-hollow"} x={25 + i * 5.4} y={28 - h / 2} width={3.8} height={h} rx={1} />);
  } else if (type === "Noise") {
    mark = range(25).filter((i) => (i * 7 + 3) % 5 !== 1).map((i) => <circle key={i} className="g-solid" cx={27 + (i % 5) * 5.5 + ((i * 13) % 3) - 1} cy={17 + Math.floor(i / 5) * 5.5 + ((i * 5) % 3) - 1} r={0.7 + ((i * 11) % 4) * 0.4} />);
  } else if (type === "LearnedPosition") {
    mark = [12, 6, 16, 9, 14].map((h, i) => <rect key={i} className="g-solid" x={25 + i * 5.4} y={36 - h} width={3.8} height={h} rx={1} />);
  } else if (type === "AttentionResidual") {
    // Earlier results, each used by a different amount.
    mark = [22, 10, 16].map((w, i) => (
      <g key={i}>
        <rect className="g-hollow" x={26} y={17 + i * 8.5} width={24} height={5} rx={1.5} />
        <rect className="g-solid" x={26} y={17 + i * 8.5} width={w} height={5} rx={1.5} />
      </g>
    ));
  } else if (type === "Add") {
    mark = <path className="g-line g-thick" d="M38 18 V38 M28 28 H48" />;
  } else if (type === "Concat") {
    mark = (
      <>
        <rect className="g-solid" x={28} y={17} width={9} height={22} rx={2} />
        <rect className="g-hollow" x={39.5} y={17} width={9} height={22} rx={2} />
      </>
    );
  }
  return (
    <g>
      {type === "Add" || type === "Concat" ? <circle className="g-tile" cx={38} cy={28} r={22} /> : <rect className="g-tile" x={16} y={6} width={44} height={44} rx={9} />}
      {mark}
    </g>
  );
}

/** What happens inside a block, drawn on its front sheet. */
function BlockMark({ type, params, x, y, w, h }: { type: LayerType; params: Params; x: number; y: number; w: number; h: number }) {
  const at = (u: number, v: number) => `${x + w * u} ${y + h * v}`;
  const box = (u: number, v: number, bw: number, bh: number, name = "g-window") => <rect key={`${u}-${v}`} className={name} x={x + w * u} y={y + h * v} width={w * bw} height={h * bh} rx={1.5} />;
  switch (type) {
    case "ResidualBlock": {
      const parts = params.style === "bottleneck" ? [[0.22, 0.14], [0.42, 0.26], [0.64, 0.14]] : [[0.24, 0.22], [0.54, 0.22]];
      return (
        <g>
          <path className="g-line" d={`M${at(0.08, 0.66)} H${x + w * 0.92} M${at(0.12, 0.66)} C${at(0.12, 0.12)} ${at(0.88, 0.12)} ${at(0.88, 0.66)}`} />
          {parts.map(([u, s]) => box(u, 0.66 - s / 2, s, s))}
        </g>
      );
    }
    case "InvertedResidual":
      return <path className="g-window" d={`M${at(0.12, 0.42)} L${at(0.34, 0.14)} H${x + w * 0.66} L${at(0.88, 0.42)} V${y + h * 0.58} L${at(0.66, 0.86)} H${x + w * 0.34} L${at(0.12, 0.58)} Z`} />;
    case "DenseBlock": {
      const dots = [0.14, 0.38, 0.62, 0.86];
      return (
        <g>
          {dots.flatMap((a, i) => dots.slice(i + 1).map((b, j) => <path key={`${i}${j}`} className="g-line" d={`M${at(a, 0.68)} Q${at((a + b) / 2, 0.68 - (j + 1) * 0.36)} ${at(b, 0.68)}`} />))}
          {dots.map((a) => <circle key={a} className="g-solid" cx={x + w * a} cy={y + h * 0.68} r={Math.max(1.6, w * 0.045)} />)}
        </g>
      );
    }
    case "ConvNeXtBlock":
      return <g>{box(0.12, 0.12, 0.62, 0.62)}{box(0.8, 0.8, 0.09, 0.09, "g-solid")}</g>;
    case "SqueezeExcite":
      return <g>{[0.5, 0.2, 0.68, 0.36, 0.1].map((level, i) => <g key={i}><path className="g-line" d={`M${at(0.16 + i * 0.17, 0.15)} V${y + h * 0.85}`} /><circle className="g-solid" cx={x + w * (0.16 + i * 0.17)} cy={y + h * (0.82 - level)} r={Math.max(1.6, w * 0.05)} /></g>)}</g>;
    case "CBAM":
      return <g>{[0.6, 0.25, 0.75].map((level, i) => <g key={i}><path className="g-line" d={`M${at(0.12 + i * 0.13, 0.15)} V${y + h * 0.85}`} /><circle className="g-solid" cx={x + w * (0.12 + i * 0.13)} cy={y + h * (0.85 - level * 0.7)} r={Math.max(1.4, w * 0.04)} /></g>)}{[0.4, 0.26, 0.12].map((s) => <circle key={s} className={s < 0.2 ? "g-solid" : "g-line"} cx={x + w * 0.7} cy={y + h * 0.5} r={w * s * 0.55} />)}</g>;
    case "GhostUnit":
      return <g>{box(0.12, 0.16, 0.34, 0.68)}{[0, 1, 2].map((i) => <rect key={i} className="g-line" opacity={0.95 - i * 0.28} x={x + w * (0.5 + i * 0.14)} y={y + h * 0.16} width={w * 0.1} height={h * 0.68} rx={1.5} />)}</g>;
    case "RepVGGBlock":
      return <g>{box(0.1, 0.36, 0.28, 0.28)}{box(0.46, 0.44, 0.12, 0.12)}<path className="g-line" d={`M${at(0.76, 0.2)} V${y + h * 0.8} M${at(0.24, 0.64)} V${y + h * 0.8} H${x + w * 0.76} M${at(0.52, 0.56)} V${y + h * 0.8} M${at(0.24, 0.36)} V${y + h * 0.2} H${x + w * 0.76} M${at(0.52, 0.44)} V${y + h * 0.2}`} /></g>;
    case "FocalBlock":
      return <g>{[0.78, 0.5, 0.24].map((s) => <circle key={s} className={s < 0.3 ? "g-solid" : "g-line"} cx={x + w / 2} cy={y + h / 2} r={(w * s) / 2} />)}</g>;
    case "NAFBlock":
      return <g>{box(0.14, 0.2, 0.46, 0.46)}{box(0.4, 0.38, 0.46, 0.46)}</g>;
    case "StarBlock":
      return <path className="g-window" d={`M${range(10).map((i) => at(0.5 + Math.round(1000 * Math.sin((i * Math.PI) / 5) * (i % 2 ? 0.17 : 0.4)) / 1000, 0.52 - Math.round(1000 * Math.cos((i * Math.PI) / 5) * (i % 2 ? 0.17 : 0.4)) / 1000)).join(" L")} Z`} />;
    case "PixelShuffle":
      return <g>{range(16).map((i) => <rect key={i} className="g-solid" opacity={[1, 0.65, 0.4, 0.2][(i % 2) + 2 * (Math.floor(i / 4) % 2)]} x={x + w * (0.12 + (i % 4) * 0.195)} y={y + h * (0.12 + Math.floor(i / 4) * 0.195)} width={w * 0.165} height={h * 0.165} rx={1} />)}</g>;
    case "FireModule":
      return <g>{[0.18, 0.42, 0.66].map((v) => box(0.1, v, 0.1, 0.1))}<path className="g-line" d={`M${at(0.26, 0.47)} L${at(0.48, 0.3)} M${at(0.26, 0.47)} L${at(0.48, 0.72)}`} />{box(0.54, 0.2, 0.16, 0.16)}{box(0.5, 0.5, 0.38, 0.38)}</g>;
    case "XceptionBlock":
      return <g>{[0.12, 0.4, 0.68].map((u) => <g key={u}>{box(u, 0.4, 0.2, 0.2)}{box(u + 0.06, 0.7, 0.08, 0.08, "g-solid")}</g>)}<path className="g-line" d={`M${at(0.1, 0.5)} C${at(0.1, 0.06)} ${at(0.9, 0.06)} ${at(0.9, 0.5)}`} /></g>;
    case "ShuffleUnit":
      return <g>{[0.2, 0.4, 0.6, 0.8].map((v, i) => <path key={v} className="g-line" d={`M${at(0.12, v)} C${at(0.5, v)} ${at(0.5, [0.2, 0.6, 0.4, 0.8][i])} ${at(0.88, [0.2, 0.6, 0.4, 0.8][i])}`} />)}{box(0.06, 0.12, 0.08, 0.36, "g-solid")}{box(0.06, 0.52, 0.08, 0.36, "g-line")}</g>;
    case "ConvMixerBlock":
      return <g>{box(0.12, 0.12, 0.5, 0.5)}{[0.2, 0.4, 0.6, 0.8].map((v) => <circle key={v} className="g-solid" cx={x + w * 0.8} cy={y + h * v} r={Math.max(1.4, w * 0.04)} />)}</g>;
    case "AttentionCSP":
      return <g>{[[0.2, 0.25], [0.75, 0.2], [0.82, 0.6], [0.25, 0.78], [0.6, 0.85]].map(([u, v]) => <g key={u}><path className="g-line" d={`M${at(0.5, 0.5)} L${at(u, v)}`} />{box(u - 0.06, v - 0.06, 0.12, 0.12)}</g>)}{box(0.42, 0.42, 0.16, 0.16, "g-solid")}</g>;
    case "PoolFormerBlock":
      return <g>{range(9).map((i) => box(0.2 + (i % 3) * 0.2, 0.2 + Math.floor(i / 3) * 0.2, 0.17, 0.17, i === 4 ? "g-solid" : "g-line"))}</g>;
    case "Inception":
      return <g>{box(0.12, 0.14, 0.12, 0.12)}{box(0.36, 0.1, 0.24, 0.24)}{box(0.12, 0.44, 0.42, 0.42)}{box(0.66, 0.5, 0.22, 0.22, "g-line")}</g>;
    case "SwinBlock": {
      if (params.grid) return <g>{range(16).map((i) => box(0.08 + (i % 4) * 0.23, 0.08 + Math.floor(i / 4) * 0.23, 0.15, 0.15, i % 2 === 0 && Math.floor(i / 4) % 2 === 0 ? "g-solid" : "g-line"))}</g>;
      const lines = params.shift ? [0.17, 0.5, 0.83] : [0.34, 0.67];
      return (
        <g>
          <path className="g-line" d={lines.map((u) => `M${at(u, 0)} V${y + h} M${at(0, u)} H${x + w}`).join(" ")} />
          {box(lines[0], lines[0], 0.33, 0.33)}
        </g>
      );
    }
    case "Res2NetBlock":
      // Pieces side by side, each handing its result to the next.
      return <g>{range(4).map((i) => box(0.1 + i * 0.21, 0.62 - i * 0.16, 0.16, 0.22, i === 3 ? "g-solid" : "g-window"))}<path className="g-line" d={range(3).map((i) => `M${at(0.18 + i * 0.21, 0.62 - i * 0.16)} V${y + h * (0.55 - i * 0.16)} H${x + w * (0.31 + i * 0.21)}`).join(" ")} /></g>;
    case "SelectiveKernel":
      return <g>{box(0.12, 0.38, 0.22, 0.22, "g-solid")}{box(0.44, 0.26, 0.44, 0.44, "g-line")}<path className="g-line" d={`M${at(0.23, 0.68)} V${y + h * 0.86} H${x + w * 0.66} V${y + h * 0.78}`} /></g>;
    case "ECABlock":
      return <g>{range(5).map((i) => <circle key={i} className={i > 0 && i < 4 ? "g-solid" : "g-line"} cx={x + w * (0.14 + i * 0.18)} cy={y + h * 0.7} r={w * 0.055} />)}<path className="g-line" d={[1, 2, 3].map((i) => `M${at(0.14 + i * 0.18, 0.62)} L${at(0.5, 0.3)}`).join(" ")} /><circle className="g-solid" cx={x + w * 0.5} cy={y + h * 0.25} r={w * 0.07} /></g>;
    case "CoordBlock":
      return <g>{box(0.08, 0.52, 0.84, 0.13)}{box(0.56, 0.08, 0.13, 0.84)}{box(0.56, 0.52, 0.13, 0.13, "g-solid")}</g>;
    case "RepLKBlock":
      return <g>{box(0.08, 0.08, 0.84, 0.84)}{params.small ? box(0.38, 0.38, 0.24, 0.24, "g-solid") : null}</g>;
    case "LargeKernelAttention":
      return <g>{range(9).map((i) => <rect key={i} className={i === 4 ? "g-solid" : "g-window"} x={x + w * (0.12 + (i % 3) * 0.31)} y={y + h * (0.12 + Math.floor(i / 3) * 0.31)} width={w * 0.14} height={h * 0.14} rx={1} />)}</g>;
    case "InceptionNeXtBlock":
      return <g>{box(0.08, 0.7, 0.84, 0.13)}{box(0.68, 0.1, 0.13, 0.5)}{box(0.2, 0.2, 0.28, 0.28, "g-solid")}</g>;
    case "UniversalBottleneck":
      // Narrow, wide, narrow, with the two optional filters.
      return <g><path className="g-line" d={`M${at(0.08, 0.36)} L${at(0.36, 0.14)} H${x + w * 0.64} L${at(0.92, 0.36)} V${y + h * 0.64} L${at(0.64, 0.86)} H${x + w * 0.36} L${at(0.08, 0.64)} Z`} />{Number(params.start) ? box(0.13, 0.42, 0.16, 0.16, "g-solid") : null}{Number(params.middle) ? box(0.42, 0.42, 0.16, 0.16, "g-solid") : null}</g>;
    case "NonLocal":
      return <g>{[[0.14, 0.18], [0.84, 0.14], [0.5, 0.36], [0.16, 0.84], [0.86, 0.8]].map(([u, v]) => <g key={`${u}`}><path className="g-line" d={`M${at(0.5, 0.56)} L${at(u, v)}`} /><circle className="g-solid" cx={x + w * u} cy={y + h * v} r={w * 0.045} /></g>)}<circle className="g-solid" cx={x + w * 0.5} cy={y + h * 0.56} r={w * 0.08} /></g>;
    case "SegFormerStage":
      return <g>{box(0.08, 0.3, 0.12, 0.12, "g-solid")}{range(4).map((i) => box(0.52 + (i % 2) * 0.2, 0.3 + Math.floor(i / 2) * 0.2, 0.17, 0.17))}{range(4).map((i) => <path key={i} className="g-line" d={`M${at(0.2, 0.36)} L${at(0.52 + (i % 2) * 0.2, 0.38 + Math.floor(i / 2) * 0.2)}`} />)}</g>;
    case "MobileViTBlock":
      return <g>{range(4).map((i) => box(0.12 + (i % 2) * 0.42, 0.12 + Math.floor(i / 2) * 0.42, 0.34, 0.34, "g-line"))}{range(4).map((i) => box(0.12 + (i % 2) * 0.42, 0.12 + Math.floor(i / 2) * 0.42, 0.15, 0.15, "g-solid"))}<path className="g-line" d={`M${at(0.27, 0.2)} H${x + w * 0.54} M${at(0.2, 0.27)} V${y + h * 0.54} M${at(0.27, 0.27)} L${at(0.54, 0.54)}`} /></g>;
    case "AttentionGate":
      return <g><path className="g-line" d={`M${at(0.08, 0.5)} H${x + w * 0.4} M${at(0.6, 0.5)} H${x + w * 0.92} M${at(0.5, 0.95)} V${y + h * 0.72}`} />{box(0.4, 0.12, 0.2, 0.26, "g-solid")}{box(0.4, 0.62, 0.2, 0.26, "g-solid")}</g>;
    case "Codebook":
      return <g>{range(16).map((i) => <rect key={i} className="g-solid" opacity={[1, 0.25, 0.6, 0.25, 0.6, 1, 0.25, 0.6, 0.25, 0.25, 1, 1, 0.6, 0.25, 0.6, 1][i]} x={x + w * (0.12 + (i % 4) * 0.195)} y={y + h * (0.12 + Math.floor(i / 4) * 0.195)} width={w * 0.165} height={h * 0.165} rx={1} />)}</g>;
    case "ResidualGroup":
      return <g>{[0.12, 0.42, 0.72].map((u) => <g key={u}>{box(u, 0.56, 0.16, 0.16, "g-solid")}<path className="g-line" d={`M${at(u - 0.05, 0.64)} C${at(u, 0.36)} ${at(u + 0.16, 0.36)} ${at(u + 0.21, 0.64)}`} /></g>)}<path className="g-line" d={`M${at(0.06, 0.64)} C${at(0.06, 0.02)} ${at(0.94, 0.02)} ${at(0.94, 0.64)}`} /></g>;
    case "RestormerBlock":
      return <g>{[0.14, 0.34, 0.54, 0.74].map((u, i) => box(u, 0.14, 0.13, 0.72, i % 2 ? "g-line" : "g-solid"))}<path className="g-line" d={`M${at(0.2, 0.1)} C${at(0.3, -0.04)} ${at(0.5, -0.04)} ${at(0.6, 0.1)}`} /></g>;
    case "NormFreeStage":
      // A filter whose weights are balanced around their middle.
      return <g>{range(3).map((i) => box(0.16 + i * 0.25, 0.18, 0.18, 0.64, i === 1 ? "g-solid" : "g-window"))}<path className="g-line" d={`M${at(0.06, 0.5)} H${x + w * 0.94}`} /></g>;
    case "HighResolution":
      // Full, half and quarter size next to each other, all connected.
      return <g><path className="g-line" d={`M${at(0.3, 0.3)} L${at(0.62, 0.62)} M${at(0.3, 0.3)} H${x + w * 0.9} M${at(0.34, 0.84)} L${at(0.62, 0.3)}`} />{box(0.08, 0.1, 0.4, 0.4, "g-solid")}{box(0.56, 0.52, 0.24, 0.24)}{box(0.2, 0.74, 0.14, 0.14)}</g>;
    case "UniRepLKBlock":
      return <g>{box(0.08, 0.08, 0.84, 0.84)}{params.kernel === "3" ? null : range(9).map((i) => <rect key={i} className={i === 4 ? "g-solid" : "g-window"} x={x + w * (0.2 + (i % 3) * 0.245)} y={y + h * (0.2 + Math.floor(i / 3) * 0.245)} width={w * 0.11} height={h * 0.11} rx={1} />)}</g>;
    case "SeparableUnit":
      // Filter each map alone, then mix them.
      return <g>{box(0.1, 0.3, 0.38, 0.38)}<path className="g-line" d={`M${at(0.54, 0.49)} H${x + w * 0.72}`} />{box(0.76, 0.42, 0.14, 0.14, "g-solid")}</g>;
    case "MobileOneBlock":
      // Many copies of one filter, joined at the bottom.
      return <g>{range(4).map((i) => box(0.09 + i * 0.22, 0.2, 0.16, 0.24, "g-line"))}<path className="g-line" d={range(4).map((i) => `M${at(0.17 + i * 0.22, 0.44)} L${at(0.5, 0.68)}`).join(" ")} />{box(0.42, 0.66, 0.16, 0.2, "g-solid")}</g>;
    case "PartialConvBlock":
      // One channel in four is filtered.
      return <g>{range(4).map((i) => box(0.1 + i * 0.21, 0.14, 0.16, 0.72, i ? "g-line" : "g-solid"))}</g>;
    case "RepViTBlock":
      return <g>{box(0.1, 0.12, 0.36, 0.36)}{box(0.23, 0.25, 0.1, 0.1, "g-solid")}<path className="g-line" d={`M${at(0.54, 0.7)} L${at(0.62, 0.54)} H${x + w * 0.82} L${at(0.9, 0.7)} L${at(0.82, 0.86)} H${x + w * 0.62} Z`} /></g>;
    case "AtrousPyramid":
      return <g>{[0.44, 0.24, 0.04].flatMap((a) => [a, 0.44, 0.88 - a].flatMap((u) => [a, 0.44, 0.88 - a].map((v) => [u, v]))).filter(([u, v], i, all) => all.findIndex(([a, b]) => a === u && b === v) === i).map(([u, v]) => box(u, v, 0.12, 0.12, u === 0.44 && v === 0.44 ? "g-solid" : "g-window"))}</g>;
    case "NestedUBlock":
      return <g><path className="g-line" d={`M${at(0.1, 0.12)} V${y + h * 0.88} H${x + w * 0.9} V${y + h * 0.12}`} /><path className="g-line" d={`M${at(0.34, 0.3)} V${y + h * 0.64} H${x + w * 0.66} V${y + h * 0.3}`} />{box(0.44, 0.58, 0.12, 0.12, "g-solid")}</g>;
    case "StripAttention":
      return <g>{box(0.05, 0.45, 0.9, 0.1)}{box(0.45, 0.05, 0.1, 0.9)}{box(0.2, 0.28, 0.6, 0.08)}{box(0.28, 0.2, 0.08, 0.6)}{box(0.43, 0.43, 0.14, 0.14, "g-solid")}</g>;
    case "CrossStageBlock":
      return <g>{box(0.34, 0.16, 0.32, 0.28, "g-solid")}<path className="g-line" d={`M${at(0.06, 0.5)} H${x + w * 0.16} V${y + h * 0.3} H${x + w * 0.34} M${at(0.66, 0.3)} H${x + w * 0.84} V${y + h * 0.5} H${x + w * 0.94} M${at(0.16, 0.5)} V${y + h * 0.78} H${x + w * 0.84} V${y + h * 0.5}`} /></g>;
    case "DecoupledHead":
      return <g><path className="g-line" d={`M${at(0.06, 0.5)} H${x + w * 0.24} M${at(0.5, 0.22)} H${x + w * 0.24} V${y + h * 0.78} H${x + w * 0.5}`} /><circle className="g-solid" cx={x + w * 0.68} cy={y + h * 0.24} r={w * 0.13} />{box(0.52, 0.62, 0.34, 0.28, "g-line")}</g>;
    case "ELANBlock":
      return <g>{range(3).map((i) => <g key={i}>{box(0.1 + i * 0.3, 0.16, 0.2, 0.22, "g-solid")}<path className="g-line" d={`M${at(0.2 + i * 0.3, 0.38)} V${y + h * 0.72}`} /></g>)}<path className="g-line" d={`M${at(0.3, 0.27)} H${x + w * 0.4} M${at(0.6, 0.27)} H${x + w * 0.7}`} />{box(0.1, 0.72, 0.8, 0.14)}</g>;
    case "TwoWayDown":
      return <g>{box(0.08, 0.14, 0.34, 0.72, "g-line")}<path className="g-line" d={`M${at(0.42, 0.3)} H${x + w * 0.64} M${at(0.42, 0.7)} H${x + w * 0.64}`} />{box(0.64, 0.18, 0.22, 0.24, "g-solid")}{box(0.64, 0.58, 0.22, 0.24)}</g>;
    case "GELANBlock":
      return <g>{range(2).map((i) => <g key={i}>{box(0.3 + i * 0.34, 0.12, 0.22, 0.14, "g-solid")}{box(0.3 + i * 0.34, 0.32, 0.22, 0.14, "g-line")}<path className="g-line" d={`M${at(0.41 + i * 0.34, 0.46)} V${y + h * 0.72} M${at(0.18 + i * 0.34, 0.28)} H${x + w * (0.3 + i * 0.34)}`} /></g>)}<path className="g-line" d={`M${at(0.14, 0.28)} V${y + h * 0.72}`} />{box(0.08, 0.72, 0.8, 0.14)}</g>;
    case "InvertedCSP":
      return <g>{range(4).map((i) => box(0.1 + i * 0.21, 0.12, 0.16, 0.3, i % 2 ? "g-window" : "g-solid"))}<path className="g-line" d={range(4).map((i) => `M${at(0.18 + i * 0.21, 0.42)} L${at(0.5, 0.7)}`).join(" ")} />{box(params.wide ? 0.32 : 0.42, 0.7, params.wide ? 0.36 : 0.16, 0.16, "g-solid")}</g>;
    case "SeparateDown":
      return <g>{range(3).map((i) => <g key={i}>{box(0.1, 0.1 + i * 0.29, 0.24, 0.22, "g-line")}<path className="g-line" d={`M${at(0.34, 0.21 + i * 0.29)} H${x + w * 0.68}`} />{box(0.68, 0.15 + i * 0.29, 0.13, 0.12, "g-solid")}</g>)}</g>;
    case "FiniteScalar":
      // A slope that is rounded to a few steps.
      return <g><path className="g-wire" fill="none" d={`M${at(0.1, 0.9)} L${at(0.9, 0.1)}`} /><path className="g-line g-thick" fill="none" d={`M${at(0.1, 0.8)} H${x + w * 0.3} V${y + h * 0.6} H${x + w * 0.5} V${y + h * 0.4} H${x + w * 0.7} V${y + h * 0.2} H${x + w * 0.9}`} /></g>;
    case "DiffusionBlock":
      return <g>{range(16).map((i) => <rect key={i} className="g-solid" opacity={i % 4 === 0 ? [0.9, 0.2, 0.7, 0.3][i / 4] : i % 4 === 1 ? [0.3, 0.8, 0.35, 0.7][(i - 1) / 4] : 0.55} x={x + w * (0.12 + (i % 4) * 0.195)} y={y + h * (0.12 + Math.floor(i / 4) * 0.195)} width={w * 0.165} height={h * 0.165} rx={1} />)}</g>;
    case "PVTStage":
      // A pyramid of maps, each smaller than the one below.
      return <g>{[0.84, 0.6, 0.36].map((size, i) => box(0.5 - size / 2, 0.68 - i * 0.26, size, 0.19, i === 2 ? "g-solid" : "g-line"))}</g>;
    case "CvTStage":
      // Three small filters feed one look.
      return <g>{[0.14, 0.42, 0.7].map((u) => <g key={u}>{box(u, 0.62, 0.17, 0.17, "g-window")}<path className="g-line" d={`M${at(u + 0.085, 0.6)} L${at(0.5, 0.3)}`} /></g>)}{box(0.41, 0.14, 0.18, 0.18, "g-solid")}</g>;
    case "CSWinStage":
      return <g>{box(0.4, 0.06, 0.2, 0.88)}{box(0.06, 0.4, 0.88, 0.2)}{box(0.4, 0.4, 0.2, 0.2, "g-solid")}</g>;
    case "DaViTStage":
      // Windows on the left, whole channels on the right.
      return <g>{range(4).map((i) => box(0.08 + (i % 2) * 0.19, 0.3 + Math.floor(i / 2) * 0.21, 0.16, 0.18, i === 0 ? "g-solid" : "g-line"))}{[0.56, 0.7, 0.84].map((u, i) => box(u, 0.16, 0.09, 0.68, i === 1 ? "g-solid" : "g-line"))}</g>;
    case "BoTBlock":
      // A wide start and end, with every spot linked in between.
      return <g>{box(0.1, 0.06, 0.8, 0.13)}{box(0.1, 0.81, 0.8, 0.13)}<path className="g-line" d={[0.28, 0.5, 0.72].flatMap((u) => [0.28, 0.5, 0.72].map((v) => `M${at(u, 0.34)} L${at(v, 0.66)}`)).join(" ")} />{[0.28, 0.5, 0.72].flatMap((u) => [0.34, 0.66].map((v) => <circle key={`${u}-${v}`} className="g-solid" cx={x + w * u} cy={y + h * v} r={w * 0.045} />))}</g>;
    case "MultiScaleLinearBlock":
      // Two sizes, read from one small table.
      return <g>{box(0.08, 0.1, 0.16, 0.16, "g-solid")}{box(0.06, 0.5, 0.4, 0.4)}{box(0.68, 0.38, 0.24, 0.24, "g-solid")}<path className="g-line" d={`M${at(0.28, 0.18)} L${at(0.66, 0.44)} M${at(0.48, 0.7)} L${at(0.66, 0.56)}`} /></g>;
    case "UniFormerBlock":
      return params.look === "near" ? (
        <g>{box(0.22, 0.22, 0.56, 0.56)}{box(0.42, 0.42, 0.16, 0.16, "g-solid")}</g>
      ) : (
        <g><path className="g-line" d={[[0.12, 0.12], [0.88, 0.12], [0.12, 0.88], [0.88, 0.88]].map(([u, v]) => `M${at(0.5, 0.5)} L${at(u, v)}`).join(" ")} />{box(0.42, 0.42, 0.16, 0.16, "g-solid")}</g>
      );
    case "InvolutionLayer":
    case "RedNetBlock":
      // A different filter at every spot.
      return <g>{range(4).map((i) => <g key={i}>{box(0.1 + (i % 2) * 0.44, 0.1 + Math.floor(i / 2) * 0.44, 0.36, 0.36, "g-line")}{box(0.14 + (i % 2) * 0.44 + [0, 0.14, 0.07, 0][i], 0.14 + Math.floor(i / 2) * 0.44 + [0.14, 0, 0.07, 0][i], 0.14, 0.14, "g-solid")}</g>)}</g>;
    case "SplitAttentionBlock":
      return <g>{box(0.14, 0.16, 0.28, 0.28, "g-solid")}{box(0.58, 0.16, 0.28, 0.28)}<path className="g-line" d={`M${at(0.28, 0.5)} L${at(0.5, 0.78)} L${at(0.72, 0.5)}`} /><circle className="g-solid" cx={x + w * 0.5} cy={y + h * 0.82} r={w * 0.06} /></g>;
    case "OmniBlock":
      return <g>{box(0.3, 0.3, 0.4, 0.4)}{[[0.5, 0.14], [0.86, 0.5], [0.5, 0.86], [0.14, 0.5]].map(([u, v]) => <circle key={`${u}${v}`} className="g-solid" cx={x + w * u} cy={y + h * v} r={w * 0.06} />)}</g>;
    case "DeformableBlock":
      return <g>{[[0.12, 0.3], [0.36, 0.12], [0.72, 0.2], [0.2, 0.52], [0.86, 0.46], [0.14, 0.84], [0.46, 0.76], [0.82, 0.78]].map(([u, v]) => <g key={`${u}`}><path className="g-line" d={`M${at(0.5, 0.48)} L${at(u, v)}`} /><circle className="g-solid" cx={x + w * u} cy={y + h * v} r={w * 0.045} /></g>)}{box(0.44, 0.42, 0.12, 0.12, "g-solid")}</g>;
    case "GlobalFilterBlock":
      // Waves with a strength each.
      return <g>{range(3).map((i) => <path key={i} className={i === 1 ? "g-line g-thick" : "g-line"} fill="none" d={`M${range(25).map((k) => at(0.08 + (k / 24) * 0.84, 0.22 + i * 0.28 - Math.sin((k / 24) * 2 * Math.PI * (i + 1)) * [0.09, 0.13, 0.05][i])).join(" L")}`} />)}</g>;
    case "SpatialShiftBlock":
      return <g>{box(0.41, 0.41, 0.18, 0.18, "g-solid")}<path className="g-line" fill="none" d={[[1, 0], [-1, 0], [0, 1], [0, -1]].map(([u, v]) => `M${at(0.5 + u * 0.14, 0.5 + v * 0.14)} L${at(0.5 + u * 0.4, 0.5 + v * 0.4)} M${at(0.5 + u * 0.3 + v * 0.08, 0.5 + v * 0.3 + u * 0.08)} L${at(0.5 + u * 0.4, 0.5 + v * 0.4)} L${at(0.5 + u * 0.3 - v * 0.08, 0.5 + v * 0.3 - u * 0.08)}`).join(" ")} /></g>;
    case "RecursiveGateBlock":
      // Each round is larger than the one before.
      return <g>{range(Math.min(4, Number(params.order))).map((i) => <g key={i}>{box(0.08 + i * 0.05, 0.92 - (i + 1) * 0.2, 0.2 + i * 0.18, 0.13, i % 2 ? "g-window" : "g-solid")}</g>)}</g>;
    case "ImpalaStage":
      // A large picture, halved, then two touch-ups.
      return <g>{box(0.08, 0.08, 0.6, 0.6, "g-line")}{box(0.42, 0.42, 0.3, 0.3, "g-solid")}<path className="g-line" d={`M${at(0.72, 0.52)} H${x + w * 0.9} V${y + h * 0.9} H${x + w * 0.52} V${y + h * 0.72}`} /></g>;
    case "FourierOperator":
      // A slow wave and a faster one, kept, and a very fast one, dropped.
      return (
        <g>
          {[1, 2, 5].map((waves, i) => <path key={waves} className={i < 2 ? "g-line g-thick" : "g-wire"} fill="none" d={`M${range(41).map((k) => at(0.08 + (k / 40) * 0.84, 0.22 + i * 0.29 - Math.sin((k / 40) * waves * 2 * Math.PI) * 0.09)).join(" L")}`} />)}
        </g>
      );
    case "SliceAttention":
      // Spots of three kinds, each kind scattered over the map.
      return <g>{range(25).map((i) => box(0.06 + (i % 5) * 0.18, 0.06 + Math.floor(i / 5) * 0.18, 0.14, 0.14, ["g-solid", "g-line", "g-window"][[0, 0, 1, 1, 2, 0, 1, 1, 2, 2, 1, 1, 2, 0, 0, 1, 2, 2, 0, 1, 2, 2, 0, 1, 1][i]]))}</g>;
    case "VisionGraphBlock":
      // One spot, linked to those that look like it.
      return (
        <g>
          <path className="g-line" d={[[0.12, 0.14], [0.86, 0.24], [0.2, 0.84], [0.8, 0.8]].map(([u, v]) => `M${at(0.46, 0.5)} L${at(u, v)}`).join(" ")} />
          {[[0.12, 0.14], [0.86, 0.24], [0.2, 0.84], [0.8, 0.8]].map(([u, v]) => box(u - 0.07, v - 0.07, 0.14, 0.14))}
          {box(0.37, 0.41, 0.18, 0.18, "g-solid")}
        </g>
      );
    case "HieraBlock":
      // A window, and the smaller set of questions that read it.
      return Number(params.window) > 0
        ? <g><path className="g-line" d={`M${at(0.5, 0)} V${y + h} M${at(0, 0.5)} H${x + w}`} />{box(0.06, 0.06, 0.38, 0.38)}{params.shrink ? box(0.18, 0.18, 0.14, 0.14, "g-solid") : range(4).map((i) => <g key={i}>{box(0.1 + (i % 2) * 0.17, 0.1 + Math.floor(i / 2) * 0.17, 0.13, 0.13, "g-solid")}</g>)}</g>
        : <g>{box(0.06, 0.06, 0.88, 0.88)}{box(0.36, 0.36, 0.28, 0.28, "g-solid")}</g>;
    case "TiledPosition":
      return <g>{range(4).map((i) => <g key={i}>{box(0.06 + (i % 2) * 0.46, 0.06 + Math.floor(i / 2) * 0.46, 0.42, 0.42, "g-line")}{box(0.1 + (i % 2) * 0.46, 0.1 + Math.floor(i / 2) * 0.46, 0.12, 0.12, "g-solid")}</g>)}</g>;
    case "SpaceToChannelDown":
      return <g>{range(4).map((i) => box(0.08 + (i % 2) * 0.44, 0.08 + Math.floor(i / 2) * 0.44, 0.4, 0.4, i === 0 ? "g-solid" : "g-line"))}<path className="g-line g-thick" d={`M${at(0.88, 0.88)} L${at(0.4, 0.4)}`} /></g>;
    case "ChannelToSpaceUp":
      return <g>{box(0.08, 0.08, 0.3, 0.3, "g-solid")}{box(0.08, 0.08, 0.84, 0.84, "g-line")}<path className="g-line g-thick" d={`M${at(0.38, 0.38)} L${at(0.86, 0.86)}`} /></g>;
    case "MapEncoder":
      return <g>{range(9).map((i) => <circle key={i} className={i === 4 ? "g-solid" : "g-hollow"} cx={x + w * (0.2 + (i % 3) * 0.3)} cy={y + h * (0.2 + Math.floor(i / 3) * 0.3)} r={w * (i === 4 ? 0.08 : 0.045)} />)}<path className="g-line" d={`M${at(0.2, 0.2)} L${at(0.8, 0.8)} M${at(0.8, 0.2)} L${at(0.2, 0.8)}`} /></g>;
    case "RepCSPBlock":
      return <g>{box(0.1, 0.18, 0.36, 0.36)}{box(0.24, 0.68, 0.1, 0.1, "g-solid")}<path className="g-line" d={`M${at(0.5, 0.36)} L${at(0.66, 0.5)} L${at(0.5, 0.73)}`} />{box(0.68, 0.38, 0.24, 0.24, "g-solid")}</g>;
    case "CSPNeXtBlock":
      return <g>{box(0.08, 0.14, 0.6, 0.6)}{box(0.3, 0.36, 0.16, 0.16, "g-solid")}<path className="g-line" d={`M${at(0.84, 0.12)} V${y + h * 0.88}`} /></g>;
    case "HypergraphBlock":
      return (
        <g>
          <ellipse className="g-line" cx={x + w * 0.38} cy={y + h * 0.36} rx={w * 0.31} ry={h * 0.25} />
          <ellipse className="g-line" cx={x + w * 0.6} cy={y + h * 0.62} rx={w * 0.31} ry={h * 0.27} />
          {[[0.2, 0.34], [0.36, 0.22], [0.5, 0.48], [0.76, 0.56], [0.6, 0.78]].map(([u, v]) => <circle key={`${u}`} className="g-solid" cx={x + w * u} cy={y + h * v} r={w * 0.045} />)}
        </g>
      );
    case "AreaAttention": {
      const strips = Math.min(6, Math.max(1, Number(params.areas)));
      return (
        <g>
          {range(strips).map((i) => box(0.06, 0.06 + (i * 0.88) / strips, 0.88, 0.88 / strips - 0.05, i === Math.floor(strips / 2) ? "g-solid" : "g-line"))}
        </g>
      );
    }
    default: // PatchMerge
      return <g>{[[0.12, 0.12], [0.5, 0.12], [0.12, 0.5], [0.5, 0.5]].map(([u, v]) => box(u + 0.04, v + 0.04, 0.3, 0.3))}<path className="g-line" d={`M${at(0.14, 0.14)} L${at(0.5, 0.5)} L${at(0.86, 0.14)} M${at(0.14, 0.86)} L${at(0.5, 0.5)} L${at(0.86, 0.86)}`} /></g>;
  }
}

/** A picture split into cells, with the boxes a detector would draw. */
function Boxes({ shape }: { shape: number[] }) {
  const cells = Math.min(8, Math.max(2, shape[1]));
  const size = 84;
  const [x, y] = [CX - size / 2, CY - size / 2];
  return (
    <g>
      <rect className="g-sheet" x={x} y={y} width={size} height={size} rx={3} />
      {range(cells - 1).map((i) => (
        <path key={i} className="g-gap" d={`M${x + ((i + 1) * size) / cells} ${y} v${size} M${x} ${y + ((i + 1) * size) / cells} h${size}`} />
      ))}
      <rect className="g-window" x={x + 9} y={y + 13} width={34} height={28} rx={2} />
      <rect className="g-window" x={x + 47} y={y + 45} width={26} height={30} rx={2} />
    </g>
  );
}

/** The fixed-size memory as a square board; how it fades is what sets the four rules apart. */
function Board({ type }: { type: LayerType }) {
  const cells = 6;
  const size = 11;
  const x = CX - (cells * size) / 2;
  const y = CY - (cells * size) / 2;
  const strength = (row: number, col: number) => {
    const fact = ((row * 7 + col * 5) % 9) / 9;
    if (type === "LinearAttention") return 0.55 + 0.4 * fact; // everything piles up
    if (type === "DeltaNet") return row === 2 ? 1 : 0.15 + 0.5 * fact; // one line is rewritten
    if (type === "GatedDeltaNet") return row === 2 ? 1 : 0.12 + 0.22 * fact; // the rest fades together
    return row === 2 ? 1 : (0.15 + 0.6 * fact) * [1, 0.25, 0.8, 0.1, 0.55, 0.3][col]; // each column fades on its own
  };
  return (
    <g>
      <rect className="g-sheet" x={x - 4} y={y - 4} width={cells * size + 8} height={cells * size + 8} rx={4} />
      {range(cells * cells).map((i) => {
        const [row, col] = [Math.floor(i / cells), i % cells];
        return <rect key={i} className="g-solid" x={x + col * size + 1} y={y + row * size + 1} width={size - 2} height={size - 2} rx={1.5} opacity={strength(row, col)} />;
      })}
      {type !== "LinearAttention" && <path className="g-line g-thick" d={`M${x - 24} ${y + 2.5 * size} H${x - 9} m-5 -4 l5 4 l-5 4`} />}
    </g>
  );
}

function Regular({ type, params, ins, out, classNames }: GlyphProps) {
  if (!out) {
    return (
      <g>
        <rect className="g-broken" x={CX - 34} y={CY - 34} width={68} height={68} rx={8} />
        <text className="g-text g-faint" x={CX} y={CY + 7} textAnchor="middle" fontSize={20}>
          ?
        </text>
      </g>
    );
  }
  const input = ins[0];
  switch (type) {
    case "Conv2d":
      return (
        <Sheets shape={out.shape}>
          {({ x, y, w, h }) => {
            const k = Math.max(6, Math.min(w * 0.7, (w / out.shape[2]) * Number(params.kernel) * 1.6));
            return <rect className="g-window" x={x + w * 0.16} y={y + h * 0.18} width={k} height={k} rx={1} />;
          }}
        </Sheets>
      );
    case "ConvBlock":
    case "DepthwiseConv":
      return (
        <Sheets shape={out.shape}>
          {({ x, y, w, h }) =>
            type === "ConvBlock" ? (
              range(3).map((i) => <rect key={i} className="g-window" x={x + w * (0.14 + i * 0.26)} y={y + h * 0.36} width={w * 0.18} height={h * 0.28} rx={1.5} />)
            ) : (
              <>
                <rect className="g-window" x={x + w * 0.16} y={y + h * 0.16} width={w * 0.34} height={h * 0.34} rx={1} />
                <rect className="g-window" x={x + w * 0.66} y={y + h * 0.66} width={w * 0.14} height={h * 0.14} rx={1} />
              </>
            )
          }
        </Sheets>
      );
    case "CSPBlock":
      return (
        <Sheets shape={out.shape}>
          {({ x, y, w, h }) => (
            <g>
              <path className="g-line" d={`M${x + w * 0.14} ${y + h * 0.72} H${x + w * 0.86} M${x + w * 0.2} ${y + h * 0.72} C${x + w * 0.2} ${y + h * 0.2} ${x + w * 0.8} ${y + h * 0.2} ${x + w * 0.8} ${y + h * 0.72}`} />
              <rect className="g-window" x={x + w * 0.38} y={y + h * 0.58} width={w * 0.24} height={h * 0.28} rx={1.5} />
            </g>
          )}
        </Sheets>
      );
    case "ResidualBlock":
    case "InvertedResidual":
    case "DenseBlock":
    case "ConvNeXtBlock":
    case "SqueezeExcite":
    case "CBAM":
    case "GhostUnit":
    case "RepVGGBlock":
    case "FocalBlock":
    case "NAFBlock":
    case "StarBlock":
    case "PixelShuffle":
    case "Inception":
    case "FireModule":
    case "XceptionBlock":
    case "ShuffleUnit":
    case "ConvMixerBlock":
    case "PoolFormerBlock":
    case "AttentionCSP":
    case "Res2NetBlock":
    case "SelectiveKernel":
    case "ECABlock":
    case "CoordBlock":
    case "RepLKBlock":
    case "LargeKernelAttention":
    case "InceptionNeXtBlock":
    case "UniversalBottleneck":
    case "NonLocal":
    case "SegFormerStage":
    case "MobileViTBlock":
    case "AttentionGate":
    case "Codebook":
    case "ResidualGroup":
    case "RestormerBlock":
    case "NormFreeStage":
    case "HighResolution":
    case "UniRepLKBlock":
    case "SeparableUnit":
    case "MobileOneBlock":
    case "PartialConvBlock":
    case "RepViTBlock":
    case "AtrousPyramid":
    case "NestedUBlock":
    case "StripAttention":
    case "CrossStageBlock":
    case "DecoupledHead":
    case "ELANBlock":
    case "TwoWayDown":
    case "GELANBlock":
    case "InvertedCSP":
    case "SeparateDown":
    case "FiniteScalar":
    case "DiffusionBlock":
    case "PVTStage":
    case "CvTStage":
    case "CSWinStage":
    case "DaViTStage":
    case "BoTBlock":
    case "MultiScaleLinearBlock":
    case "UniFormerBlock":
    case "InvolutionLayer":
    case "RedNetBlock":
    case "SplitAttentionBlock":
    case "OmniBlock":
    case "DeformableBlock":
    case "GlobalFilterBlock":
    case "SpatialShiftBlock":
    case "RecursiveGateBlock":
    case "ImpalaStage":
    case "FourierOperator":
    case "SliceAttention":
    case "VisionGraphBlock":
    case "HieraBlock":
    case "TiledPosition":
    case "SpaceToChannelDown":
    case "ChannelToSpaceUp":
    case "MapEncoder":
    case "RepCSPBlock":
    case "CSPNeXtBlock":
    case "HypergraphBlock":
    case "AreaAttention":
    case "SwinBlock":
    case "PatchMerge":
      return <Sheets shape={out.shape}>{(box) => <BlockMark type={type} params={params} {...box} />}</Sheets>;
    case "Highway":
      // Straight through on the outside, one gated exit.
      return (
        <g>
          {[-30, 30].map((d) => <path key={d} className="g-line" d={`M${CX - 46} ${CY + d} H${CX + 46} m-5 -4 l5 4 l-5 4`} />)}
          <path className="g-line g-thick" d={`M${CX - 40} ${CY + 26} C${CX - 22} ${CY + 26} ${CX - 28} ${CY} ${CX - 14} ${CY} M${CX + 14} ${CY} C${CX + 28} ${CY} ${CX + 22} ${CY - 26} ${CX + 40} ${CY - 26}`} />
          <rect className="g-solid" x={CX - 13} y={CY - 11} width={26} height={22} rx={5} />
        </g>
      );
    case "KAN": {
      // A small curve on every connection.
      const [left, right] = [[-26, 26], [-34, 0, 34]];
      return (
        <g>
          {left.flatMap((a, i) =>
            right.map((b, j) => {
              const [mx, my] = [CX - 2 + (i ? 12 : -12), CY + (a + b) / 2 + (b - a) * (i ? 0.12 : -0.12)];
              return (
                <g key={`${i}-${j}`}>
                  <path className="g-wire" fill="none" d={`M${CX - 44} ${CY + a} L${CX + 40} ${CY + b}`} />
                  <path className="g-line g-thick" d={`M${mx - 7} ${my + 3} q${3 + j} ${i ? -13 : 9} 7 ${-3 + j} t7 ${j - 3}`} />
                </g>
              );
            }),
          )}
          {left.map((a) => <circle key={a} className="g-dot" cx={CX - 46} cy={CY + a} r={4} />)}
          {right.map((b) => <circle key={b} className="g-neuron" cx={CX + 44} cy={CY + b} r={5.5} />)}
        </g>
      );
    }
    case "FourierMix":
      // One wave taken apart into three.
      return (
        <g>
          {[[-30, 1, 13], [-4, 2, 10], [20, 4, 7]].map(([y, waves, tall]) => (
            <path key={y} className="g-line g-thick" d={`M${CX - 44} ${CY + y} ${range(waves * 2).map((i) => `q${22 / waves} ${(i % 2 ? 1 : -1) * tall * 1.7} ${44 / waves} 0`).join(" ")}`} />
          ))}
          <path className="g-axis" d={`M${CX - 46} ${CY + 38} H${CX + 46}`} />
        </g>
      );
    case "GatedMLP":
      return (
        <g>
          <g transform="translate(0 -20) scale(1 .72) translate(0 18)"><Grid shape={[out.shape[0], 4]} /></g>
          <path className="g-line g-thick" d={`M${CX} ${CY + 14} V${CY + 2} m-4 5 l4 -5 l4 5`} />
          {range(6).map((i) => <rect key={i} className="g-solid" x={CX - 41 + i * 14} y={CY + 40 - [16, 7, 20, 11, 5, 14][i]} width={11} height={[16, 7, 20, 11, 5, 14][i]} rx={1.5} />)}
        </g>
      );
    case "TemporalBlock":
    case "ShortConv":
    case "WaveNetBlock": {
      if (type === "ShortConv") {
        return (
          <g>
            {range(8).map((i) => <rect key={i} className={i > 4 ? "g-solid" : "g-hollow"} x={CX - 46 + i * 12} y={CY - 4} width={9} height={32} rx={1.5} />)}
            <path className="g-line g-thick" d={`M${CX + 13} ${CY - 10} v-8 h34 v8 M${CX + 30} ${CY - 18} v-10 m-4 4 l4 -4 l4 4`} />
          </g>
        );
      }
      const gap = Math.min(4, Number(params.dilation));
      const at = (i: number) => CX - 44 + i * 11;
      return (
        <g>
          {range(9).map((i) => <circle key={i} className={i === 8 || i === 8 - gap ? "g-solid" : "g-hollow"} cx={at(i)} cy={CY + 24} r={4} />)}
          {range(9).map((i) => <circle key={i} className={i === 8 ? "g-solid" : "g-hollow"} cx={at(i)} cy={CY - 24} r={4} />)}
          {range(9 - gap).map((i) => <path key={i} className={i === 8 - gap ? "g-line g-thick" : "g-wire"} fill="none" d={`M${at(i)} ${CY + 19} L${at(i + gap)} ${CY - 19} M${at(i + gap)} ${CY + 19} V${CY - 19}`} />)}
        </g>
      );
    }
    case "StateSpace":
      // Waves that fade as they run on.
      return (
        <g>
          {[[-26, 1.5, 13], [2, 3, 11], [28, 5, 9]].map(([y, waves, tall]) => (
            <path key={y} className="g-line g-thick" d={`M${range(45).map((i) => `${CX - 44 + i * 2} ${(CY + y - Math.cos((i / 44) * waves * 2 * Math.PI) * tall * Math.exp(-i / 18)).toFixed(1)}`).join(" L")}`} />
          ))}
        </g>
      );
    case "RotaryLatentAttention":
      // Short bars are the stored summaries; the solid ones get read.
      return (
        <g>
          {range(8).map((i) => {
            const read = !Number(params.pick) || [1, 4, 6, 7].includes(i);
            return (
              <g key={i}>
                <rect className={read ? "g-solid" : "g-hollow"} x={CX - 50 + i * 12.5} y={CY + 6} width={9} height={18} rx={2} />
                <rect className="g-hollow" x={CX - 50 + i * 12.5} y={CY + 27} width={9} height={7} rx={2} />
                {read && i < 7 && <path className="g-line" d={`M${CX + 42} ${CY + 2} Q${CX - 2 + i * 6} ${CY - 46 + i * 6} ${CX - 45.5 + i * 12.5} ${CY + 2}`} />}
              </g>
            );
          })}
        </g>
      );
    case "NativeSparseAttention":
      // Summaries on top, the blocks below: chosen ones and the latest are filled.
      return (
        <g>
          {range(4).map((b) => <rect key={b} className="g-sheet" x={CX - 52 + b * 27} y={CY - 26} width={23} height={9} rx={3} />)}
          {range(4).map((b) => <path key={b} className="g-line" d={`M${CX - 40.5 + b * 27} ${CY - 15} V${CY - 3}`} />)}
          {range(12).map((i) => <rect key={i} className={[3, 4, 5, 9, 10, 11].includes(i) ? "g-solid" : "g-hollow"} x={CX - 52 + Math.floor(i / 3) * 27 + (i % 3) * 8} y={CY} width={6.5} height={30} rx={1.5} />)}
        </g>
      );
    case "DeepNormStack":
      // The skip connection is the thick line.
      return (
        <g>
          {range(3).map((i) => <rect key={i} className="g-sheet" x={CX - 34} y={CY - 32 + i * 24} width={42} height={16} rx={4} />)}
          {range(3).map((i) => <path key={i} className="g-line g-thick" d={`M${CX - 13} ${CY - 38 + i * 24} H${CX + 24} a6 6 0 0 1 6 6 v${10} a6 6 0 0 1 -6 6 H${CX - 13}`} />)}
        </g>
      );
    case "TalkingHeads":
      // Heads that pass notes to each other.
      return (
        <g>
          {range(3).map((i) => <circle key={i} className={i === 1 ? "g-solid" : "g-hollow"} cx={CX - 34 + i * 34} cy={CY - 14} r={9} />)}
          {range(2).map((i) => <path key={i} className="g-line g-thick" d={`M${CX - 24 + i * 34} ${CY - 14} h14`} />)}
          {range(7).map((i) => <rect key={i} className="g-hollow" x={CX - 46 + i * 13.4} y={CY + 18} width={10.5} height={12} rx={2} />)}
          {range(3).map((i) => <path key={i} className="g-line" d={`M${CX - 34 + i * 34} ${CY - 4} L${CX - 34 + i * 34} ${CY + 16}`} />)}
        </g>
      );
    case "ClassAttention":
      // One vector asks all the tiles.
      return (
        <g>
          {range(9).map((i) => <rect key={i} className="g-hollow" x={CX - 48 + (i % 3) * 15} y={CY - 21 + Math.floor(i / 3) * 15} width={12} height={12} rx={2} />)}
          {range(3).map((i) => <path key={i} className="g-line" d={`M${CX + 26} ${CY} L${CX - 4} ${CY - 15 + i * 15}`} />)}
          <rect className="g-solid" x={CX + 27} y={CY - 24} width={13} height={48} rx={3} />
        </g>
      );
    case "LatentReader":
      // Three vectors read a long row.
      return (
        <g>
          {range(13).map((i) => <rect key={i} className="g-hollow" x={CX - 49 + i * 7.6} y={CY + 18} width={5.6} height={14} rx={1.5} />)}
          {range(3).map((i) => <rect key={i} className="g-solid" x={CX - 27 + i * 21} y={CY - 30} width={12} height={18} rx={2.5} />)}
          {range(9).map((i) => <path key={i} className="g-line" d={`M${CX - 21 + Math.floor(i / 3) * 21} ${CY - 11} L${CX - 46 + i * 11.4} ${CY + 16}`} />)}
        </g>
      );
    case "AlibiAttention":
      // Points off for distance, with a steep and a flat slope.
      return (
        <g>
          {range(8).map((i) => <rect key={i} className="g-solid" x={CX - 46 + i * 12} y={CY + 32 - (12 + i * 6)} width={9} height={12 + i * 6} rx={1.5} opacity={0.3 + 0.09 * i} />)}
          <path className="g-axis" d={`M${CX - 48} ${CY + 36} H${CX + 50}`} />
          <path className="g-line g-thick" d={`M${CX - 46} ${CY + 8} L${CX + 46} ${CY - 34}`} />
        </g>
      );
    case "SparseAttention":
      // Which earlier step (across) each step (down) may read.
      return (
        <g>
          {range(8).flatMap((i) =>
            range(8).map((j) => {
              const gap = Math.max(1, Math.min(3, Number(params.gap)));
              const on = j <= i && (params.pattern === "window" ? i - j < 3 * gap && (i - j) % gap === 0 : params.pattern === "strides" ? i - j < 3 || (i - j) % 3 === 0 : Math.floor(i / 3) === Math.floor(j / 3) || j % 3 === 2);
              return <rect key={`${i}-${j}`} className={on ? "g-solid" : "g-hollow"} x={CX - 44 + j * 11} y={CY - 44 + i * 11} width={9} height={9} rx={1.5} />;
            }),
          )}
        </g>
      );
    case "PerformerAttention":
      // Random directions to measure in.
      return (
        <g>
          <circle className="g-hollow" cx={CX} cy={CY} r={40} />
          {[0.3, 1.1, 1.7, 2.6, 3.5, 4.1, 5.2, 5.8].map((a, i) => <path key={a} className="g-line" d={`M${CX} ${CY} L${(CX + Math.cos(a) * (22 + ((i * 7) % 18))).toFixed(1)} ${(CY + Math.sin(a) * (22 + ((i * 7) % 18))).toFixed(1)}`} />)}
          <circle className="g-dot" cx={CX} cy={CY} r={4} />
        </g>
      );
    case "LinformerAttention":
      // Many steps squeezed into a few.
      return (
        <g>
          <path className="g-wire" fill="none" d={range(9).flatMap((i) => range(3).map((j) => `M${CX - 44 + i * 11} ${CY - 18} L${CX - 22 + j * 22} ${CY + 14}`)).join("")} />
          {range(9).map((i) => <rect key={i} className="g-hollow" x={CX - 48 + i * 11} y={CY - 38} width={8} height={20} rx={1.5} />)}
          {range(3).map((j) => <rect key={j} className="g-solid" x={CX - 29 + j * 22} y={CY + 14} width={14} height={22} rx={2} />)}
        </g>
      );
    case "PrimerAttention":
      // Three neighboring steps make one question.
      return (
        <g>
          <path className="g-wire" fill="none" d={range(3).map((i) => `M${CX + 5 + i * 16} ${CY + 10} L${CX + 37} ${CY - 18}`).join("")} />
          {range(6).map((i) => <rect key={i} className={i > 2 ? "g-solid" : "g-hollow"} x={CX - 49 + i * 16} y={CY + 10} width={12} height={26} rx={2} />)}
          <circle className="g-dot" cx={CX + 37} cy={CY - 22} r={6} />
          <path className="g-line" fill="none" d={`M${CX + 30} ${CY - 26} C${CX + 10} ${CY - 44} ${CX - 30} ${CY - 34} ${CX - 42} ${CY + 4}`} />
        </g>
      );
    case "SquaredFeedForward":
      // Flat for what is negative, then a parabola.
      return (
        <g>
          <path className="g-axis" d={`M${CX - 46} ${CY + 28} H${CX + 46} M${CX - 6} ${CY - 40} V${CY + 38}`} />
          <path className="g-line g-thick" fill="none" d={`M${CX - 44} ${CY + 28} H${CX - 6} ${range(12).map((i) => `L${(CX - 6 + (i + 1) * 3.6).toFixed(1)} ${(CY + 28 - ((i + 1) / 12) ** 2 * 62).toFixed(1)}`).join(" ")}`} />
        </g>
      );
    case "SphereAttention":
    case "SphereFeedForward":
      // A short move along the surface of a globe.
      return (
        <g>
          <circle className="g-hollow" cx={CX} cy={CY} r={40} />
          <path className="g-wire" fill="none" d={`M${CX - 40} ${CY} a40 13 0 0 0 80 0 M${CX} ${CY - 40} a13 40 0 0 0 0 80`} />
          <path className="g-line g-thick" fill="none" d={`M${CX - 28.3} ${CY - 28.3} A40 40 0 0 1 ${CX + (type === "SphereAttention" ? 28.3 : 0)} ${CY - (type === "SphereAttention" ? 28.3 : 40)}`} />
          <circle className="g-dot" cx={CX - 28.3} cy={CY - 28.3} r={4} />
          <circle className="g-dot" cx={CX + (type === "SphereAttention" ? 28.3 : 0)} cy={CY - (type === "SphereAttention" ? 28.3 : 40)} r={5} />
        </g>
      );
    case "SharedEncoder":
      // One layer, and the way back to its start.
      return (
        <g>
          <rect className="g-solid" x={CX - 32} y={CY - 10} width={64} height={20} rx={4} />
          <path className="g-line g-thick" fill="none" d={`M${CX + 32} ${CY} h8 a6 6 0 0 0 6 -6 v-18 a6 6 0 0 0 -6 -6 h-80 a6 6 0 0 0 -6 6 v18 a6 6 0 0 0 6 6 h6 m-5 -4 l5 4 l-5 4`} />
          {range(Math.min(8, Number(params.rounds))).map((i) => <circle key={i} className="g-dot" cx={CX - 35 + i * 10} cy={CY + 28} r={3} />)}
        </g>
      );
    case "AttentionFree":
      // Every step sets its own volume.
      return (
        <g>
          {[14, 34, 20, 46, 12, 28, 40].map((tall, i) => (
            <g key={i}>
              <path className="g-axis" d={`M${CX - 42 + i * 14} ${CY - 36} V${CY + 36}`} />
              <rect className="g-solid" x={CX - 47 + i * 14} y={CY + 26 - tall} width={10} height={8} rx={2} />
            </g>
          ))}
        </g>
      );
    case "MinimalRNN":
      // One loop with a single gate on it.
      return (
        <g>
          <path className="g-line g-thick" fill="none" d={`M${CX - 10} ${CY - 24} a26 26 0 1 0 22 0 m-9 -5 l9 5 l-5 9`} />
          <circle className="g-solid" cx={CX + 1} cy={CY + 26} r={8} />
          <path className="g-wire" fill="none" d={`M${CX - 50} ${CY} H${CX - 25} M${CX + 27} ${CY} H${CX + 50}`} />
        </g>
      );
    case "LinearRecurrent":
      // A number that turns while it fades.
      return (
        <g>
          <circle className="g-axis" fill="none" cx={CX} cy={CY} r={42} />
          <path className="g-line g-thick" fill="none" d={`M${range(80).map((i) => `${(CX + Math.cos(i / 5) * 40 * Math.exp(-i / 34)).toFixed(1)} ${(CY - Math.sin(i / 5) * 40 * Math.exp(-i / 34)).toFixed(1)}`).join(" L")}`} />
          <circle className="g-solid" cx={CX + 40} cy={CY} r={4.5} />
        </g>
      );
    case "QuasiRNN":
      return (
        <g>
          {range(6).map((i) => <rect key={i} className="g-hollow" x={CX - 46 + i * 16} y={CY + 16} width={11} height={22} rx={2} />)}
          {range(6).map((i) => <path key={i} className="g-wire" fill="none" d={`M${CX - 40 + i * 16} ${CY + 14} V${CY - 12}${i ? ` M${CX - 56 + i * 16} ${CY + 14} L${CX - 42 + i * 16} ${CY - 12}` : ""}`} />)}
          <path className="g-line g-thick" d={`M${CX - 40} ${CY - 20} H${CX + 40}`} />
          {range(6).map((i) => <circle key={i} className="g-solid" cx={CX - 40 + i * 16} cy={CY - 20} r={5} />)}
        </g>
      );
    case "RWKV4Block":
      // Older steps count less.
      return (
        <g>
          {range(8).map((i) => <rect key={i} className={i === 7 ? "g-solid" : "g-hollow"} x={CX - 46 + i * 12} y={CY + 34 - 62 * 0.76 ** (7 - i)} width={9} height={62 * 0.76 ** (7 - i)} rx={1.5} />)}
          <path className="g-axis" d={`M${CX - 50} ${CY + 38} H${CX + 52}`} />
        </g>
      );
    case "HungryHippo":
      // A short memory above a long one.
      return (
        <g>
          {range(4).map((i) => <rect key={i} className="g-solid" x={CX - 24 + i * 12} y={CY - 42} width={9} height={24} rx={1.5} />)}
          <path className="g-line g-thick" d={`M${CX - 5} ${CY - 10} l10 10 m0 -10 l-10 10`} />
          <path className="g-line g-thick" fill="none" d={`M${range(47).map((i) => `${CX - 46 + i * 2} ${(CY + 26 - Math.cos((i / 46) * 8 * Math.PI) * 16 * Math.exp(-i / 22)).toFixed(1)}`).join(" L")}`} />
        </g>
      );
    case "AttentionPooling":
      return (
        <g>
          {[3, 5, 13, 4, 9, 3].map((tall, i) => (
            <g key={i}>
              <rect className={tall > 8 ? "g-solid" : "g-hollow"} x={CX - 46 + i * 16} y={CY - 24 - tall} width={11} height={tall + 14} rx={2} />
              <path className={tall > 8 ? "g-line g-thick" : "g-wire"} fill="none" d={`M${CX - 40 + i * 16} ${CY - 8} L${CX} ${CY + 24}`} />
            </g>
          ))}
          <circle className="g-neuron" cx={CX} cy={CY + 32} r={8} />
        </g>
      );
    case "ProductMemory":
      // Row and column together point at one entry of the table.
      return (
        <g>
          {range(36).map((i) => <rect key={i} className={i === 15 ? "g-solid" : "g-hollow"} opacity={i === 15 ? 1 : 0.5} x={CX - 28 + (i % 6) * 12} y={CY - 28 + Math.floor(i / 6) * 12} width={9} height={9} rx={1.5} />)}
          {range(6).map((i) => <circle key={i} className={i === 2 ? "g-dot" : "g-wire"} fill="none" cx={CX - 40} cy={CY - 23.5 + i * 12} r={3} />)}
          {range(6).map((i) => <circle key={i} className={i === 3 ? "g-dot" : "g-wire"} fill="none" cx={CX - 23.5 + i * 12} cy={CY - 40} r={3} />)}
        </g>
      );
    case "Maxout":
      // The upper edge of a few straight lines.
      return (
        <g>
          <path className="g-wire" fill="none" d={`M${CX - 44} ${CY - 30} L${CX + 14} ${CY + 40} M${CX - 44} ${CY + 14} L${CX + 44} ${CY + 14} M${CX - 10} ${CY + 40} L${CX + 44} ${CY - 34}`} />
          <path className="g-line g-thick" fill="none" d={`M${CX - 44} ${CY - 30} L${CX - 7.5} ${CY + 14} H${CX + 9} L${CX + 44} ${CY - 34}`} />
        </g>
      );
    case "SineDense":
      return (
        <g>
          <path className="g-axis" d={`M${CX - 48} ${CY} H${CX + 48}`} />
          <path className="g-line g-thick" fill="none" d={`M${range(49).map((i) => `${CX - 48 + i * 2} ${(CY - Math.sin((i / 48) * 6 * Math.PI) * 26).toFixed(1)}`).join(" L")}`} />
        </g>
      );
    case "CapsuleRouting":
      // Many small arrows, two long ones that agree.
      return (
        <g>
          {range(5).map((i) => <path key={i} className="g-wire" fill="none" d={`M${CX - 30} ${CY - 40 + i * 20} L${CX + 14} ${CY + (i < 3 ? -20 : 22)}`} />)}
          {range(5).map((i) => <rect key={i} className="g-hollow" x={CX - 50} y={CY - 45 + i * 20} width={20} height={10} rx={5} />)}
          <rect className="g-solid" x={CX + 14} y={CY - 27} width={36} height={14} rx={7} />
          <rect className="g-hollow" x={CX + 14} y={CY + 15} width={36} height={14} rx={7} />
        </g>
      );
    case "GaussianSample":
      // A bell curve and the point that was drawn from it.
      return (
        <g>
          <path className="g-axis" d={`M${CX - 48} ${CY + 26} H${CX + 48}`} />
          <path className="g-line g-thick" fill="none" d={`M${range(49).map((i) => `${CX - 48 + i * 2} ${(CY + 26 - 56 * Math.exp(-(((i - 24) / 9) ** 2))).toFixed(1)}`).join(" L")}`} />
          <circle className="g-dot" cx={CX + 14} cy={CY + 26} r={5} />
        </g>
      );
    case "MaskedEncoder":
      // Most of the tiles are missing.
      return <g>{range(16).map((i) => <rect key={i} className={[1, 6, 8, 15].includes(i) ? "g-solid" : "g-hollow"} opacity={[1, 6, 8, 15].includes(i) ? 1 : 0.4} x={CX - 38 + (i % 4) * 20} y={CY - 38 + Math.floor(i / 4) * 20} width={16} height={16} rx={2} />)}</g>;
    case "LongSkipTransformer":
      return (
        <g>
          {range(5).map((i) => <rect key={i} className="g-solid" x={CX - 50 + i * 22} y={CY - 4} width={12} height={36} rx={3} />)}
          <path className="g-line g-thick" fill="none" d={`M${CX - 44} ${CY - 8} C${CX - 44} ${CY - 52} ${CX + 44} ${CY - 52} ${CX + 44} ${CY - 8} M${CX - 22} ${CY - 8} C${CX - 22} ${CY - 30} ${CX + 22} ${CY - 30} ${CX + 22} ${CY - 8}`} />
        </g>
      );
    case "ConvTokenizer":
      // Overlapping squares become a row of steps.
      return (
        <g>
          {range(4).map((i) => <rect key={i} className="g-window" x={12 + (i % 2) * 13} y={CY - 19 + Math.floor(i / 2) * 13} width={24} height={24} rx={2} />)}
          <path className="g-line" d={`M56 ${CY} H70 m-4 -4 l4 4 l-4 4`} />
          {range(5).map((i) => <rect key={i} className="g-sheet" x={77 + i * 9} y={CY - 24} width={7} height={48} rx={1.5} />)}
        </g>
      );
    case "SequencePool":
      // Bars of different height flow into one.
      return (
        <g>
          {[8, 22, 12, 30, 10].map((tall, i) => (
            <g key={i}>
              <rect className={tall > 20 ? "g-solid" : "g-hollow"} x={CX - 44 + i * 19} y={CY - 4 - tall} width={12} height={tall} rx={2} />
              <path className="g-wire" fill="none" d={`M${CX - 38 + i * 19} ${CY} L${CX} ${CY + 22}`} />
            </g>
          ))}
          <rect className="g-solid" x={CX - 22} y={CY + 24} width={44} height={10} rx={2} />
        </g>
      );
    case "ResMLPBlock":
      // One column across the steps, one row across the features.
      return (
        <Grid shape={out.shape}>
          {(b) => (
            <g>
              <rect className="g-solid" x={b.x + b.cell + 0.75} y={b.y} width={b.cell - 1.5} height={b.rows * b.cell} rx={1.5} />
              <rect className="g-line g-thick" x={b.x - 2} y={b.y + (b.rows - 1) * b.cell} width={b.cols * b.cell + 4} height={b.cell} rx={1.5} />
            </g>
          )}
        </Grid>
      );
    case "ConformerBlock":
    case "EBranchformerBlock":
    case "WhisperEncoder": {
      // A sound wave below, and who looks at whom above it.
      const tall = [8, 20, 34, 16, 26, 40, 22, 12, 6];
      const arcs = type === "WhisperEncoder" ? [[0, 8], [1, 6], [2, 8]] : [[0, 8], [1, 5]];
      const near = type === "WhisperEncoder" ? 9 : 4;
      return (
        <g>
          {tall.map((t, i) => <rect key={i} className={i >= near && i < near + 3 ? "g-solid" : "g-hollow"} x={CX - 48 + i * 11} y={CY + 20 - t / 2} width={7} height={t} rx={2} />)}
          {arcs.map(([a, b]) => <path key={`${a}-${b}`} className="g-line" d={`M${CX - 44 + a * 11} ${CY - 6} Q${CX - 44 + ((a + b) * 11) / 2} ${CY - 14 - (b - a) * 7} ${CX - 44 + b * 11} ${CY - 6}`} />)}
          {type !== "WhisperEncoder" && <path className="g-line g-thick" d={`M${CX - 5} ${CY + 44} v5 h31 v-5`} />}
          {type === "EBranchformerBlock" && <path className="g-line g-thick" d={`M${CX - 5} ${CY - 4} v-5 h31 v5`} />}
        </g>
      );
    }
    case "SpeakerBlock":
      // Groups in a chain, each one helped by the one before.
      return (
        <g>
          {range(4).map((i) => <rect key={i} className={i ? "g-solid" : "g-hollow"} x={CX - 42 + i * 8} y={CY - 38 + i * 21} width={34 + i * 9} height={13} rx={3} />)}
          {range(3).map((i) => <path key={i} className="g-line" d={`M${CX - 30 + i * 8} ${CY - 25 + i * 21} v8 m-3 -3 l3 3 l3 -3`} />)}
        </g>
      );
    case "StatisticsPooling":
      // The average, and the band the values move in.
      return (
        <g>
          <path className="g-line" strokeDasharray="4 4" d={`M${CX - 46} ${CY - 24} H${CX + 46} M${CX - 46} ${CY + 24} H${CX + 46}`} />
          <path className="g-line g-thick" d={`M${CX - 46} ${CY} H${CX + 46}`} />
          {[-12, 18, -22, 8, 22, -16, 4].map((y, i) => <circle key={i} className={i % 3 === 2 ? "g-solid" : "g-hollow"} cx={CX - 40 + i * 13.3} cy={CY + y} r={4} />)}
        </g>
      );
    case "HeadwiseLSTM":
      // One small table per head, each with its own loop.
      return (
        <g>
          {range(3).map((t) => (
            <g key={t}>
              {range(9).map((i) => <rect key={i} className="g-solid" opacity={0.2 + (((i * 5 + t * 4) % 9) / 9) * 0.75} x={CX - 48 + t * 34 + (i % 3) * 9.4} y={CY - 10 + Math.floor(i / 3) * 9.4} width={8} height={8} rx={1.5} />)}
              <path className="g-line g-thick" fill="none" d={`M${CX - 44 + t * 34} ${CY - 14} v-12 h19 v12 m-4 -4 l4 4 l4 -4`} />
            </g>
          ))}
        </g>
      );
    case "AttentiveSRU":
      // A running state below, looking back above.
      return (
        <g>
          {range(4).map((i) => <circle key={i} className={i === 3 ? "g-solid" : "g-hollow"} cx={CX - 42 + i * 28} cy={CY + 16} r={8} />)}
          {range(3).map((i) => <path key={i} className="g-line g-thick" fill="none" d={`M${CX - 33 + i * 28} ${CY + 16} h9`} />)}
          {range(3).map((i) => <path key={i} className="g-line" fill="none" d={`M${CX + 42} ${CY + 5} C ${CX + 30} ${CY - 40 + i * 12}, ${CX - 30 + i * 28} ${CY - 40 + i * 12}, ${CX - 42 + i * 28} ${CY + 5}`} />)}
        </g>
      );
    case "OscillatorBank":
      // Springs that swing at their own pace and calm down.
      return (
        <g>
          {range(3).map((k) => (
            <path key={k} className="g-line g-thick" fill="none" d={`M${range(60).map((i) => `${(CX - 45 + i * 1.5).toFixed(1)} ${(CY - 26 + k * 26 - Math.sin((i * (k + 1)) / 5) * 11 * Math.exp(-i / 32)).toFixed(1)}`).join(" L")}`} />
          ))}
        </g>
      );
    case "ClosedFormRNN":
      // Two proposals, and a curve that moves from one to the other.
      return (
        <g>
          <path className="g-axis" d={`M${CX - 46} ${CY - 24} h92 M${CX - 46} ${CY + 24} h92`} />
          <path className="g-line g-thick" fill="none" d={`M${range(47).map((i) => `${CX - 46 + i * 2} ${(CY + 24 - 48 / (1 + Math.exp((23 - i) / 4))).toFixed(1)}`).join(" L")}`} />
          <circle className="g-solid" cx={CX} cy={CY} r={4.5} />
        </g>
      );
    case "DisentangledEncoder":
      // Every step in two parts, what it is and where it stands, and both are compared.
      return (
        <g>
          <path className="g-wire" fill="none" d={`M${CX - 24} ${CY - 18} H${CX + 24} M${CX - 24} ${CY - 18} L${CX + 24} ${CY + 18} M${CX - 24} ${CY + 18} L${CX + 24} ${CY - 18}`} />
          {[-1, 1].map((side) => (
            <g key={side}>
              <rect className="g-solid" x={CX + side * 36 - 12} y={CY - 29} width={24} height={22} rx={3} />
              <circle className="g-hollow" cx={CX + side * 36} cy={CY + 18} r={11} />
            </g>
          ))}
        </g>
      );
    case "FunnelBlock":
      // Rows that get shorter on the way down.
      return (
        <g>
          {[8, 4, 2].map((count, row) => range(count).map((i) => <rect key={`${row}-${i}`} className={row === 2 ? "g-solid" : "g-hollow"} x={CX - count * 6 + i * 12 + 1} y={CY - 36 + row * 27} width={10} height={18} rx={1.5} />))}
        </g>
      );
    case "NystromAttention":
      // Of the big table, only a few rows and columns are worked out.
      return (
        <g>
          <rect className="g-hollow" x={CX - 36} y={CY - 36} width={72} height={72} rx={3} />
          {[-24, 0, 24].map((at) => (
            <g key={at}>
              <rect className="g-tile" x={CX + at - 3} y={CY - 36} width={6} height={72} />
              <rect className="g-tile" x={CX - 36} y={CY + at - 3} width={72} height={6} />
            </g>
          ))}
          {[-24, 0, 24].flatMap((a) => [-24, 0, 24].map((b) => <rect key={`${a}-${b}`} className="g-solid" x={CX + a - 3} y={CY + b - 3} width={6} height={6} />))}
        </g>
      );
    case "ModernBertLayer":
      // The middle step reads to both sides, as far as it is allowed to.
      return (
        <g>
          {range(9).map((i) => <rect key={i} className={i === 4 ? "g-solid" : !Number(params.reach) || Math.abs(i - 4) <= Math.min(3, Number(params.reach)) ? "g-tile" : "g-hollow"} x={CX - 53 + i * 12} y={CY + 4} width={9} height={26} rx={1.5} />)}
          {(Number(params.reach) ? [1, 2, 3].filter((far) => far <= Number(params.reach)) : [1, 2, 3, 4]).map((far) => <path key={far} className="g-wire" fill="none" d={`M${CX - far * 12} ${CY + 2} Q${CX - far * 6} ${CY - 10 - far * 8} ${CX} ${CY + 2} Q${CX + far * 6} ${CY - 10 - far * 8} ${CX + far * 12} ${CY + 2}`} />)}
        </g>
      );
    case "PalmBlock":
      // Two lanes side by side: looking back on the left, a wide dense part on the right.
      return (
        <g>
          <path className="g-line" fill="none" d={`M${CX} ${CY - 42} V${CY - 34} M${CX - 25} ${CY - 24} V${CY - 34} H${CX + 25} V${CY - 24} M${CX - 25} ${CY + 24} V${CY + 34} H${CX + 25} V${CY + 24} M${CX} ${CY + 34} V${CY + 42}`} />
          <rect className="g-hollow" x={CX - 45} y={CY - 24} width={40} height={48} rx={5} />
          <rect className="g-solid" x={CX + 5} y={CY - 24} width={40} height={48} rx={5} />
          <path className="g-wire" fill="none" d={`M${CX - 13} ${CY + 10} q-8 -26 -24 0 M${CX - 13} ${CY + 10} q-4 -14 -12 0`} />
          {range(3).map((i) => <circle key={i} className="g-dot" cx={CX - 37 + i * 12} cy={CY + 12} r={2.5} />)}
        </g>
      );
    case "CappedAttention":
      // Scores rise, then level off below a limit.
      return (
        <g>
          <path className="g-axis" d={`M${CX - 46} ${CY} H${CX + 46} M${CX} ${CY - 40} V${CY + 40}`} />
          <path className="g-wire" fill="none" strokeDasharray="4 4" d={`M${CX - 46} ${CY - 30} H${CX + 46} M${CX - 46} ${CY + 30} H${CX + 46}`} />
          <path className="g-line g-thick" fill="none" d={range(24).map((i) => `${i ? "L" : "M"}${(CX - 46 + i * 4).toFixed(1)} ${(CY - 28 * Math.tanh((i * 4 - 46) / 18)).toFixed(1)}`).join(" ")} />
        </g>
      );
    case "SwitchExperts": {
      // A railway switch: one track of several is connected.
      const shown = Math.min(5, Number(params.experts));
      const at = (i: number) => CY - ((shown - 1) * 18) / 2 + i * 18;
      return (
        <g>
          {range(shown).map((i) => <rect key={i} className={i === 1 ? "g-solid" : "g-hollow"} x={CX + 6} y={at(i) - 6} width={38} height={12} rx={3} />)}
          <path className="g-line g-thick" fill="none" d={`M${CX - 46} ${CY} H${CX - 30} L${CX + 6} ${at(1)}`} />
          <circle className="g-dot" cx={CX - 30} cy={CY} r={5} />
        </g>
      );
    }
    case "DepthRouter":
      // Most steps pass by the block, a few go through it.
      return (
        <g>
          <rect className="g-hollow" x={CX - 46} y={CY - 14} width={92} height={28} rx={5} />
          {range(6).map((i) => {
            const x = CX - 37.5 + i * 15;
            const on = i === 1 || i === 4;
            return (
              <g key={i}>
                <path className={on ? "g-line g-thick" : "g-wire"} d={on ? `M${x} ${CY - 34} V${CY + 34}` : `M${x} ${CY - 34} V${CY - 20} M${x} ${CY + 20} V${CY + 34}`} />
                <circle className={on ? "g-dot" : "g-neuron"} cx={x} cy={CY - 38} r={4} />
              </g>
            );
          })}
        </g>
      );
    case "ChunkedAttention":
      // Three pieces. Looking back stops where the own piece begins.
      return (
        <g>
          {range(12).map((i) => <rect key={i} className={i > 7 ? "g-solid" : "g-hollow"} x={CX - 52 + i * 8 + Math.floor(i / 4) * 5} y={CY} width={6} height={28} rx={1.5} />)}
          {range(3).map((i) => <path key={i} className="g-line" d={`M${CX + 49} ${CY - 4} Q${CX + 34 + i * 5} ${CY - 32 + i * 8} ${CX + 25 + i * 8} ${CY - 4}`} />)}
          {range(2).map((i) => <path key={i} className="g-line g-thick" d={`M${CX - 18.5 + i * 37} ${CY - 10} V${CY + 34}`} />)}
        </g>
      );
    case "SharedKeyAttention":
      // Many questions, one history.
      return (
        <g>
          {range(5).map((i) => <circle key={i} className="g-hollow" cx={CX - 44 + i * 22} cy={CY - 26} r={6} />)}
          {range(5).map((i) => <path key={i} className="g-line" d={`M${CX - 44 + i * 22} ${CY - 18} L${CX - 8 + i * 4} ${CY + 8}`} />)}
          <rect className="g-solid" x={CX - 40} y={CY + 11} width={80} height={16} rx={3} />
        </g>
      );
    case "SigmoidExperts":
      // Each expert has its own dial; the winner and the shared one are filled.
      return (
        <g>
          {range(5).map((i) => <rect key={i} className={i === 1 ? "g-solid" : "g-hollow"} x={CX - 52 + i * 17} y={CY + 6} width={13} height={24} rx={3} />)}
          {[12, 26, 8, 16, 5].map((tall, i) => <path key={i} className="g-line g-thick" d={`M${CX - 45.5 + i * 17} ${CY} V${CY - tall}`} />)}
          <rect className="g-solid" x={CX + 38} y={CY - 26} width={13} height={56} rx={3} />
        </g>
      );
    case "PerLayerInput":
      // Every layer has a small table next to it.
      return (
        <g>
          {range(3).map((i) => <rect key={i} className="g-sheet" x={CX - 12} y={CY - 32 + i * 24} width={58} height={16} rx={4} />)}
          {range(3).map((i) => <path key={i} className="g-line g-thick" d={`M${CX - 29} ${CY - 24 + i * 24} H${CX - 15}`} />)}
          {range(6).map((i) => <rect key={i} className={i % 2 ? "g-hollow" : "g-solid"} x={CX - 48} y={CY - 32 + i * 8 + Math.floor(i / 2) * 8} width={18} height={7} rx={1.5} />)}
        </g>
      );
    case "TransformerXLBlock":
      // Two segments side by side; the last step looks back into both.
      return (
        <g>
          {range(8).map((i) => <rect key={i} className={i > 3 ? "g-solid" : "g-hollow"} x={CX - 47 + i * 12 + (i > 3 ? 2 : -2)} y={CY + 14} width={9} height={18} rx={2} />)}
          {[0, 2, 4, 6].map((i) => <path key={i} className="g-line" fill="none" d={`M${CX + 43} ${CY + 10} Q${CX - 2 + i * 6} ${CY - 40 + i * 5} ${CX - 42 + i * 12} ${CY + 10}`} />)}
        </g>
      );
    case "InfiniAttention":
      // A small table of notes, and the segment being read.
      return (
        <g>
          {range(9).map((i) => <rect key={i} className="g-solid" x={CX - 46 + (i % 3) * 12} y={CY - 18 + Math.floor(i / 3) * 12} width={10} height={10} rx={1.5} />)}
          <path className="g-line g-thick" fill="none" d={`M${CX - 8} ${CY} H${CX + 6}`} />
          {range(4).map((i) => <rect key={i} className="g-hollow" x={CX + 9 + i * 10} y={CY - 18} width={8} height={34} rx={2} />)}
        </g>
      );
    case "TestTimeLinear":
      // A line that is corrected again and again until it fits the points.
      return (
        <g>
          <path className="g-axis" d={`M${CX - 44} ${CY + 34} H${CX + 44}`} />
          <path className="g-wire" fill="none" d={`M${CX - 40} ${CY + 6} L${CX + 40} ${CY + 2} M${CX - 40} ${CY + 16} L${CX + 40} ${CY - 12}`} />
          <path className="g-line g-thick" fill="none" d={`M${CX - 40} ${CY + 26} L${CX + 40} ${CY - 28}`} />
          {[[-32, 15], [-14, 13], [4, -6], [18, -8], [32, -28]].map(([x, y]) => <circle key={x} className="g-dot" cx={CX + x} cy={CY + y} r={3.5} />)}
        </g>
      );
    case "MemoryHops":
      // One reader goes back to the same list three times.
      return (
        <g>
          {range(6).map((i) => <rect key={i} className={i === 1 || i === 3 || i === 4 ? "g-solid" : "g-hollow"} x={CX - 44} y={CY - 36 + i * 12} width={26} height={9} rx={2} />)}
          {[[1, 0], [4, 1], [3, 2]].map(([row, hop]) => <path key={hop} className="g-line" fill="none" d={`M${CX - 16} ${CY - 31.5 + row * 12} L${CX + 26} ${CY - 26 + hop * 26}`} />)}
          <path className="g-wire" fill="none" d={`M${CX + 32} ${CY - 26} V${CY + 26}`} />
          {range(3).map((i) => <circle key={i} className="g-neuron" cx={CX + 32} cy={CY - 26 + i * 26} r={6} />)}
        </g>
      );
    case "S5Block":
      // Every channel writes into one shared, turning state.
      return (
        <g>
          {range(4).map((i) => <path key={i} className="g-wire" d={`M${CX - 48} ${CY - 30 + i * 20} L${CX - 20} ${CY} M${CX + 20} ${CY} L${CX + 48} ${CY - 30 + i * 20}`} />)}
          {range(4).map((i) => <circle key={i} className="g-hollow" cx={CX - 48} cy={CY - 30 + i * 20} r={4.5} />)}
          {range(4).map((i) => <circle key={i} className="g-hollow" cx={CX + 48} cy={CY - 30 + i * 20} r={4.5} />)}
          <circle className="g-neuron" cx={CX} cy={CY} r={21} />
          <path className="g-line g-thick" fill="none" d={`M${range(40).map((i) => `${(CX + Math.cos(i / 4) * 16 * Math.exp(-i / 20)).toFixed(1)} ${(CY - Math.sin(i / 4) * 16 * Math.exp(-i / 20)).toFixed(1)}`).join(" L")}`} />
        </g>
      );
    case "MegaBlock":
      // A smooth average over jumpy steps, and one look back.
      return (
        <g>
          {[14, 30, 9, 26, 12, 34, 18].map((tall, i) => <rect key={i} className={i === 6 ? "g-solid" : "g-hollow"} x={CX - 47 + i * 14} y={CY + 36 - tall} width={9} height={tall} rx={1.5} />)}
          <path className="g-line g-thick" fill="none" d={`M${CX - 44} ${CY + 8} C${CX - 20} ${CY - 6} ${CX + 10} ${CY + 6} ${CX + 44} ${CY - 6}`} />
          <path className="g-wire" fill="none" d={`M${CX + 41} ${CY - 12} C${CX + 30} ${CY - 46} ${CX - 20} ${CY - 46} ${CX - 28} ${CY - 8}`} />
        </g>
      );
    case "FlooredMemory":
      // Tanks that never drain below their floor.
      return (
        <g>
          {[8, 24, 42].map((floor, i) => (
            <g key={i}>
              <rect className="g-hollow" x={CX - 46 + i * 33} y={CY - 32} width={26} height={66} rx={3} />
              <rect className="g-solid" x={CX - 46 + i * 33} y={CY + 34 - floor} width={26} height={floor} rx={3} />
              <path className="g-line g-thick" d={`M${CX - 50 + i * 33} ${CY + 34 - floor} h34`} />
            </g>
          ))}
        </g>
      );
    case "FinchBlock":
      // A table whose columns fade at different speeds.
      return (
        <g>
          {range(4).flatMap((row) => range(5).map((col) => <rect key={`${row}-${col}`} className={(row + 1) * [1, 3, 1, 2, 4][col] < 5 ? "g-solid" : "g-hollow"} x={CX - 40 + col * 16} y={CY + 22 - row * 16} width={13} height={13} rx={2} />))}
          <path className="g-line g-thick" fill="none" d={`M${CX - 44} ${CY + 42} H${CX + 42} m-6 -5 l6 5 l-6 5`} />
        </g>
      );
    case "FeatureCross":
      // Every input meets every input.
      return (
        <g>
          {range(4).map((i) => <circle key={i} className="g-neuron" cx={CX - 40} cy={CY - 18 + i * 18} r={6} />)}
          {range(4).map((i) => <circle key={i} className="g-neuron" cx={CX - 16 + i * 18} cy={CY - 40} r={6} />)}
          {range(16).map((i) => <path key={i} className="g-line" fill="none" opacity={i % 5 === 0 ? 1 : 0.45} d={`M${CX - 20 + (i % 4) * 18} ${CY - 22 + Math.floor(i / 4) * 18} l8 8 m0 -8 l-8 8`} />)}
        </g>
      );
    case "FeatureTokens":
      // One number becomes one row. The last row belongs to the answer.
      return (
        <g>
          {range(4).map((i) => <circle key={i} className="g-dot" cx={CX - 42} cy={CY - 34 + i * 17} r={4} />)}
          {range(4).map((i) => <path key={i} className="g-wire" fill="none" d={`M${CX - 34} ${CY - 34 + i * 17} H${CX - 18}`} />)}
          {range(20).map((i) => <rect key={i} className={i < 16 ? "g-solid" : "g-hollow"} opacity={i < 16 ? 0.4 + ((i * 7) % 5) * 0.15 : 1} x={CX - 14 + (i % 4) * 15} y={CY - 40 + Math.floor(i / 4) * 17} width={12} height={12} rx={2} />)}
        </g>
      );
    case "FeatureTransformer":
      // Columns of a table, looking at each other.
      return (
        <g>
          {range(4).map((i) => <rect key={i} className={i === 3 ? "g-solid" : "g-hollow"} x={CX - 45 + i * 25} y={CY - 8} width={15} height={48} rx={3} />)}
          {range(3).map((i) => <path key={i} className="g-line" fill="none" d={`M${CX - 37.5 + i * 25} ${CY - 10} Q${CX + i * 12.5} ${CY - 56 + i * 14} ${CX + 37.5} ${CY - 10}`} />)}
        </g>
      );
    case "SharedEnsemble":
      // Many outlines around one shared table.
      return (
        <g>
          {range(4).map((i) => <rect key={i} className="g-hollow" opacity={0.4 + i * 0.2} x={CX - 18 - i * 8} y={CY - 42 + i * 8} width={60} height={60} rx={5} />)}
          {range(9).map((i) => <circle key={i} className="g-dot" cx={CX - 28 + (i % 3) * 16} cy={CY - 4 + Math.floor(i / 3) * 16} r={4} />)}
        </g>
      );
    case "WaveFeatures":
      // One number, read off from waves of different speeds.
      return (
        <g>
          {range(3).map((k) => <path key={k} className="g-line" fill="none" d={`M${range(45).map((i) => `${CX - 44 + i * 2} ${(CY - 26 + k * 26 - Math.cos((i / 44) * (k + 1) * 2 * Math.PI) * 9).toFixed(1)}`).join(" L")}`} />)}
          <path className="g-wire" d={`M${CX + 12} ${CY - 44} V${CY + 44}`} />
          {range(3).map((k) => <circle key={k} className="g-dot" cx={CX + 12} cy={Number((CY - 26 + k * 26 - Math.cos((28 / 44) * (k + 1) * 2 * Math.PI) * 9).toFixed(1))} r={4} />)}
        </g>
      );
    case "ScaledDense":
      // From a straight line to a full bend, with a dial in between.
      return (
        <g>
          <path className="g-axis" d={`M${CX - 44} ${CY + 14} H${CX + 44}`} />
          {[0, 0.5, 1].map((a) => <path key={a} className={a === 1 ? "g-line g-thick" : "g-wire"} fill="none" d={`M${CX - 44} ${CY + 44 - a * 16} Q${CX - 14} ${CY + 24 + a * 2} ${CX} ${CY + 14} L${CX + 44} ${CY - 34}`} />)}
          <circle className="g-neuron" cx={CX} cy={CY + 14} r={6} />
        </g>
      );
    case "PatchSeries":
      // Overlapping pieces of one signal.
      return (
        <g>
          {range(4).map((i) => <rect key={i} className={i % 2 ? "g-hollow" : "g-sheet"} x={CX - 46 + i * 20} y={CY - 26 + (i % 2) * 6} width={32} height={46} rx={4} />)}
          <path className="g-line g-thick" d={`M${CX - 44} ${CY} q11 -26 22 0 t22 0 t22 0 t22 0`} />
        </g>
      );
    case "SignalAttention":
      // Whole signals as rows, compared with each other.
      return (
        <g>
          {[-28, 0, 28].map((d, i) => (
            <g key={d}>
              <rect className={i === 1 ? "g-sheet" : "g-hollow"} x={CX - 46} y={CY + d - 10} width={66} height={20} rx={4} />
              <path className="g-line g-thick" d={`M${CX - 41} ${CY + d} q7 ${[-14, 10, -8][i]} 14 0 t14 0 t14 0 t14 0`} />
            </g>
          ))}
          <path className="g-line" d={`M${CX + 24} ${CY - 28} Q${CX + 42} ${CY - 14} ${CX + 24} ${CY - 2} M${CX + 24} ${CY + 2} Q${CX + 42} ${CY + 14} ${CX + 24} ${CY + 28} M${CX + 24} ${CY - 30} Q${CX + 64} ${CY} ${CX + 24} ${CY + 30}`} />
        </g>
      );
    case "SeriesMixer":
      // One pass along time, one pass across the features.
      return (
        <g>
          {range(4).flatMap((i) => range(4).map((j) => <rect key={`${i}-${j}`} className={j === 1 || i === 2 ? "g-solid" : "g-hollow"} x={CX - 34 + i * 16} y={CY - 26 + j * 16} width={13} height={13} rx={2} />))}
          <path className="g-line g-thick" d={`M${CX - 34} ${CY - 34} H${CX + 28} m-5 -4 l5 4 l-5 4 M${CX + 38} ${CY - 26} V${CY + 34} m-4 -5 l4 5 l4 -5`} />
        </g>
      );
    case "ResidualForecast":
      // What is left shrinks from block to block; every block adds to the forecast below.
      return (
        <g>
          {range(4).map((i) => (
            <g key={i}>
              <rect className="g-solid" x={CX - 44 + i * 24} y={CY - 32 + i * 10} width={16} height={40 - i * 10} rx={2} />
              <path className="g-line" d={`M${CX - 36 + i * 24} ${CY + 12} V${CY + 26}`} />
            </g>
          ))}
          <path className="g-line g-thick" d={`M${CX - 44} ${CY + 30} H${CX + 46} m-5 -4 l5 4 l-5 4`} />
        </g>
      );
    case "SplitLinear":
      // A slow trend above, the quick rest below.
      return (
        <g>
          <path className="g-line g-thick" d={`M${CX - 46} ${CY - 8} C${CX - 16} ${CY - 14} ${CX + 6} ${CY - 34} ${CX + 46} ${CY - 34}`} />
          <path className="g-axis" d={`M${CX - 46} ${CY + 4} H${CX + 46}`} />
          <path className="g-line" d={`M${CX - 46} ${CY + 24} ${range(8).map((i) => `l5.75 ${i % 2 ? 10 : -10} l5.75 ${i % 2 ? -10 : 10}`).join(" ")}`} />
        </g>
      );
    case "DuelingHead":
      // One overall level, and a bar above or below it for every answer.
      return (
        <g>
          <rect className="g-sheet" x={CX - 48} y={CY - 6} width={16} height={42} rx={2} />
          <path className="g-line g-thick" d={`M${CX - 48} ${CY - 6} H${CX + 48}`} />
          {[-22, 12, -9, 18, -30].map((v, i) => <rect key={i} className={i === 4 ? "g-solid" : "g-hollow"} x={CX - 22 + i * 14} y={CY - 6 + Math.min(0, v)} width={10} height={Math.abs(v)} rx={1.5} />)}
        </g>
      );
    case "SoftSlotExperts":
      // All places flow into every slot.
      return (
        <g>
          {range(4).flatMap((i) => range(3).map((j) => <path key={`${i}-${j}`} className="g-line" d={`M${CX - 34} ${CY - 33 + i * 22} L${CX + 18} ${CY - 26 + j * 26}`} />))}
          {range(4).map((i) => <circle key={i} className="g-dot" cx={CX - 38} cy={CY - 33 + i * 22} r={4} />)}
          {range(3).map((j) => <rect key={j} className={j === 1 ? "g-solid" : "g-hollow"} x={CX + 18} y={CY - 35 + j * 26} width={26} height={18} rx={3} />)}
        </g>
      );
    case "RunningNorm":
      // Readings of any size end up around the same line.
      return (
        <g>
          <path className="g-axis" d={`M${CX - 48} ${CY} H${CX + 48}`} />
          <path className="g-line g-thick" fill="none" d={`M${CX - 46} ${CY + 34} L${CX - 34} ${CY - 36} L${CX - 22} ${CY + 24} L${CX - 10} ${CY - 20} L${CX + 2} ${CY + 12} L${CX + 14} ${CY - 11} L${CX + 26} ${CY + 10} L${CX + 38} ${CY - 10} L${CX + 46} ${CY}`} />
        </g>
      );
    case "SimbaBlock":
      // A straight way through, with a wider detour.
      return (
        <g>
          <path className="g-line g-thick" d={`M${CX} ${CY - 44} V${CY + 44}`} />
          <path className="g-line" fill="none" d={`M${CX} ${CY - 34} H${CX + 30} V${CY + 34} H${CX}`} />
          <rect className="g-solid" x={CX + 12} y={CY - 7} width={36} height={14} rx={3} />
          <circle className="g-dot" cx={CX} cy={CY + 34} r={5} />
        </g>
      );
    case "UnitSphereStart":
      // Points at any distance move onto the circle.
      return (
        <g>
          <circle className="g-line" fill="none" cx={CX} cy={CY} r={28} />
          {[[-0.8, -0.6, 46], [0.9, -0.44, 12], [0.6, 0.8, 44], [-0.71, 0.71, 10]].map(([u, v, r]) => <g key={r}><path className="g-line" d={`M${CX + u * r} ${CY + v * r} L${CX + u * 28} ${CY + v * 28}`} /><circle className="g-dot" cx={CX + u * 28} cy={CY + v * 28} r={4.5} /></g>)}
        </g>
      );
    case "SimbaV2Block":
      // An arrow of fixed length turns toward a new direction.
      return (
        <g>
          <circle className="g-line" fill="none" cx={CX} cy={CY} r={36} />
          <path className="g-wire" d={`M${CX} ${CY} L${CX + 34} ${CY + 12}`} />
          <path className="g-line" d={`M${CX} ${CY} L${CX} ${CY - 36}`} />
          <path className="g-line g-thick" d={`M${CX} ${CY} L${CX + 22} ${CY - 28.5}`} />
          <circle className="g-dot" cx={CX + 22} cy={CY - 28.5} r={5} />
        </g>
      );
    case "GatedTransformerXL":
      // The straight stream, with a valve where new things come in.
      return (
        <g>
          <path className="g-line g-thick" d={`M${CX + 26} ${CY - 46} V${CY + 46}`} />
          {[-22, 22].map((y) => (
            <g key={y}>
              <rect className="g-sheet" x={CX - 46} y={CY + y - 9} width={40} height={18} rx={4} />
              <path className="g-line" d={`M${CX - 6} ${CY + y} H${CX + 17}`} />
              <circle className={params.gate ? "g-solid" : "g-hollow"} cx={CX + 26} cy={CY + y} r={8} />
            </g>
          ))}
        </g>
      );
    case "TrajectoryTransformer":
      // Goal, situation, move, over and over.
      return (
        <g>
          {range(3).map((i) => (
            <g key={i}>
              <circle className="g-hollow" cx={CX - 44 + i * 36} cy={CY + 20} r={5} />
              <rect className="g-solid" x={CX - 37 + i * 36} y={CY + 14} width={11} height={12} rx={2} />
              <path className="g-line g-thick" d={`M${CX - 23 + i * 36} ${CY + 26} l5 -12 l5 12`} />
              <path className="g-line" d={`M${CX - 31.5 + i * 36} ${CY + 9} V${CY - 18} m-4 5 l4 -5 l4 5`} />
            </g>
          ))}
        </g>
      );
    case "LatentDense":
      // Bars in groups; with SimNorm every group has the same total.
      return (
        <g>
          {[10, 26, 6, 18, 14, 10, 30, 6, 6].map((tall, i) => <rect key={i} className={params.ending === "simnorm" ? "g-solid" : "g-hollow"} x={CX - 48 + i * 9 + Math.floor(i / 3) * 9} y={CY + 18 - tall} width={7} height={tall} rx={1.5} />)}
          {range(3).map((i) => <path key={i} className="g-line" d={`M${CX - 48 + i * 36} ${CY + 24} h25`} />)}
        </g>
      );
    case "ImaginedSteps":
      // Each circle is a guess built on the one before.
      return (
        <g>
          {range(4).map((i) => <circle key={i} className={i ? "g-hollow" : "g-solid"} opacity={1 - i * 0.2} cx={CX - 42 + i * 28} cy={CY + 8} r={8} />)}
          {range(3).map((i) => <path key={i} className="g-line g-thick" opacity={1 - i * 0.2} d={`M${CX - 40 + i * 28} ${CY - 4} q12 -22 24 -2 m-6 -1 l6 1 l1 -6`} />)}
        </g>
      );
    case "TokenLearner":
      // Many places above, a few vectors below.
      return (
        <g>
          {range(18).map((i) => <rect key={i} className={[4, 8, 15].includes(i) ? "g-solid" : "g-hollow"} x={CX - 34 + (i % 6) * 11.6} y={CY - 38 + Math.floor(i / 6) * 11.6} width={9.5} height={9.5} rx={1.5} />)}
          {range(3).map((i) => <rect key={i} className="g-solid" x={CX - 26 + i * 21} y={CY + 18} width={10} height={20} rx={2} />)}
          {range(3).map((i) => <path key={i} className="g-line" d={`M${CX - 21 + i * 21} ${CY - 1} V${CY + 15}`} />)}
        </g>
      );
    case "FilmConv1d":
      // Steps in a row, with a slider above each channel.
      return (
        <g>
          {range(8).map((i) => <rect key={i} className={i > 1 && i < 5 ? "g-solid" : "g-hollow"} x={CX - 43 + i * 11} y={CY + 10} width={8} height={26} rx={2} />)}
          {range(4).map((i) => <path key={i} className="g-line" d={`M${CX - 30 + i * 20} ${CY - 36} V${CY}`} />)}
          {range(4).map((i) => <circle key={i} className="g-solid" cx={CX - 30 + i * 20} cy={CY - [28, 12, 20, 6][i]} r={4} />)}
        </g>
      );
    case "UpConv1d":
      // Four steps become eight.
      return (
        <g>
          {range(4).map((i) => <rect key={i} className="g-hollow" x={CX - 24 + i * 12} y={CY - 34} width={9} height={22} rx={2} />)}
          {range(8).map((i) => <rect key={i} className="g-solid" x={CX - 47 + i * 12} y={CY + 12} width={9} height={22} rx={2} />)}
          {range(4).map((i) => <path key={i} className="g-line" d={`M${CX - 19.5 + i * 12} ${CY - 10} L${CX - 42.5 + i * 24} ${CY + 10} M${CX - 19.5 + i * 12} ${CY - 10} L${CX - 30.5 + i * 24} ${CY + 10}`} />)}
        </g>
      );
    case "ActionQueries":
      // A row of questions that becomes a path.
      return (
        <g>
          {range(6).map((i) => <rect key={i} className="g-hollow" x={CX - 40 + i * 14} y={CY + 20} width={10} height={14} rx={2} />)}
          <path className="g-line" d={`M${[4, -10, -20, -24, -20, -30].map((v, i) => `${CX - 35 + i * 14} ${CY + v}`).join(" L")}`} />
          {[4, -10, -20, -24, -20, -30].map((v, i) => <circle key={i} className="g-solid" cx={CX - 35 + i * 14} cy={CY + v} r={3.5} />)}
        </g>
      );
    case "ProbePool":
      // One question looks at every patch, at some more than at others.
      return (
        <g>
          {range(5).map((i) => (
            <g key={i}>
              <path className={i === 1 || i === 2 ? "g-line g-thick" : "g-line"} d={`M${CX - 40 + i * 20} ${CY - 18} L${CX} ${CY + 18}`} />
              <rect className={i === 1 || i === 2 ? "g-solid" : "g-hollow"} x={CX - 47 + i * 20} y={CY - 32} width={14} height={14} rx={2} />
            </g>
          ))}
          <circle className="g-solid" cx={CX} cy={CY + 24} r={8} />
        </g>
      );
    case "QueryPool":
      // Many patches on the left, a few summaries on the right.
      return (
        <g>
          {range(9).map((i) => <rect key={i} className="g-hollow" x={CX - 46 + (i % 3) * 14} y={CY - 20 + Math.floor(i / 3) * 14} width={11} height={11} rx={2} />)}
          {range(3).map((q) => <path key={q} className="g-line g-thick" d={`M${CX - 2} ${CY} L${CX + 24} ${CY - 22 + q * 22}`} />)}
          {range(3).map((q) => <circle key={q} className="g-solid" cx={CX + 32} cy={CY - 22 + q * 22} r={7} />)}
        </g>
      );
    case "QueryFormer":
      // Three queries talk to each other and collect from many patches.
      return (
        <g>
          {range(18).map((i) => <path key={i} className="g-line" opacity={Math.floor((i % 6) / 2) === Math.floor(i / 6) ? 1 : 0.25} d={`M${CX - 45 + (i % 6) * 18} ${CY - 20} L${CX - 30 + Math.floor(i / 6) * 30} ${CY + 14}`} />)}
          {range(6).map((i) => <rect key={i} className="g-hollow" x={CX - 51 + i * 18} y={CY - 32} width={12} height={12} rx={2} />)}
          <path className="g-line g-thick" d={`M${CX - 30} ${CY + 22} h60`} />
          {range(3).map((q) => <circle key={q} className="g-solid" cx={CX - 30 + q * 30} cy={CY + 22} r={8} />)}
        </g>
      );
    case "ClosestMatch":
      // Every patch on the left picks one word on the right.
      return (
        <g>
          {[1, 0, 3, 1].map((pick, i) => <path key={i} className="g-line g-thick" d={`M${CX - 24} ${CY - 27 + i * 18} L${CX + 14} ${CY - 27 + pick * 18}`} />)}
          {range(4).map((i) => <rect key={i} className="g-hollow" x={CX - 38} y={CY - 34 + i * 18} width={14} height={14} rx={2} />)}
          {range(4).map((i) => <rect key={i} className={i === 2 ? "g-hollow" : "g-solid"} x={CX + 16} y={CY - 32 + i * 18} width={26} height={10} rx={3} />)}
        </g>
      );
    case "PicturePoints":
      // The outline of a 2, as loose points.
      return <g>{[[-22, -24], [-12, -34], [2, -37], [16, -32], [22, -20], [18, -7], [8, 4], [-4, 15], [-16, 26], [-24, 36], [-9, 36], [6, 36], [22, 36]].map(([x, y]) => <circle key={`${x}-${y}`} className="g-solid" cx={CX + x} cy={CY + y} r={4} />)}</g>;
    case "InducedSetAttention":
      // Points on both sides, three go-betweens in the middle.
      return (
        <g>
          {range(15).map((i) => <path key={i} className="g-wire" d={`M${CX - 42} ${CY - 36 + Math.floor(i / 3) * 18} L${CX} ${CY - 22 + (i % 3) * 22} L${CX + 42} ${CY - 36 + Math.floor(i / 3) * 18}`} fill="none" />)}
          {range(10).map((i) => <circle key={i} className="g-hollow" cx={CX + (i < 5 ? -42 : 42)} cy={CY - 36 + (i % 5) * 18} r={5} />)}
          {range(3).map((i) => <rect key={i} className="g-solid" x={CX - 7} y={CY - 29 + i * 22} width={14} height={14} rx={2.5} />)}
        </g>
      );
    case "AttentionSetPool":
      // One question reads a cloud of points.
      return (
        <g>
          {[[-44, -26], [-30, 6], [-46, 30], [-18, -34], [-14, 28]].map(([x, y]) => (
            <g key={y}>
              <path className="g-line" d={`M${CX + x} ${CY + y} L${CX + 30} ${CY}`} />
              <circle className="g-hollow" cx={CX + x} cy={CY + y} r={5} />
            </g>
          ))}
          <rect className="g-solid" x={CX + 24} y={CY - 18} width={14} height={36} rx={3} />
        </g>
      );
    case "SelfTaughtTransformer":
      // Two cutouts of one picture should lead to the same answer.
      return (
        <g>
          <rect className="g-sheet" x={CX - 46} y={CY - 30} width={34} height={34} rx={3} />
          <rect className="g-hollow" x={CX - 38} y={CY + 14} width={18} height={18} rx={3} />
          <path className="g-line" d={`M${CX - 10} ${CY - 13} L${CX + 20} ${CY - 2} M${CX - 18} ${CY + 23} L${CX + 20} ${CY + 6}`} />
          <circle className="g-solid" cx={CX + 32} cy={CY + 2} r={10} />
        </g>
      );
    case "EvaTransformer":
      // Tiles with a hidden one to fill in, and a dial that turns.
      return (
        <g>
          {range(9).map((i) => <rect key={i} className={i === 4 ? "g-solid" : "g-sheet"} x={CX - 46 + (i % 3) * 16} y={CY - 23 + Math.floor(i / 3) * 16} width={13} height={13} rx={2} />)}
          <circle className="g-hollow" cx={CX + 29} cy={CY} r={16} />
          <path className="g-line g-thick" d={`M${CX + 29} ${CY} L${CX + 39} ${CY - 9}`} />
        </g>
      );
    case "ParallelStream":
      // One way in, two parts side by side, one way out.
      return (
        <g>
          <path className="g-line g-thick" d={`M${CX - 48} ${CY} H${CX - 36} M${CX + 36} ${CY} H${CX + 48} m-5 -4 l5 4 l-5 4`} />
          <rect className="g-sheet" x={CX - 36} y={CY - 26} width={10} height={52} rx={2} />
          <rect className="g-sheet" x={CX + 26} y={CY - 26} width={10} height={52} rx={2} />
          <rect className="g-solid" x={CX - 18} y={CY - 24} width={36} height={20} rx={4} />
          <rect className="g-hollow" x={CX - 18} y={CY + 4} width={36} height={20} rx={4} />
        </g>
      );
    case "SanaBlock":
      // All tiles write to one small table and read from it.
      return (
        <g>
          {range(4).map((i) => (
            <g key={i}>
              <rect className="g-sheet" x={CX - 46} y={CY - 31 + i * 16} width={13} height={13} rx={2} />
              <rect className="g-sheet" x={CX + 33} y={CY - 31 + i * 16} width={13} height={13} rx={2} />
              <path className="g-line" d={`M${CX - 32} ${CY - 24.5 + i * 16} L${CX - 11} ${CY} M${CX + 11} ${CY} L${CX + 32} ${CY - 24.5 + i * 16}`} />
            </g>
          ))}
          <rect className="g-solid" x={CX - 11} y={CY - 11} width={22} height={22} rx={3} />
        </g>
      );
    case "TiTokEncoder":
    case "TiTokDecoder": {
      // A grid of tiles on one side, a short list of codes on the other.
      const packs = type === "TiTokEncoder";
      const [tiles, codes] = packs ? [CX - 48, CX + 34] : [CX + 2, CX - 46];
      return (
        <g>
          {range(9).map((i) => <rect key={i} className={packs ? "g-sheet" : "g-hollow"} x={tiles + (i % 3) * 16} y={CY - 23 + Math.floor(i / 3) * 16} width={13} height={13} rx={2} />)}
          <path className="g-line g-thick" d={`M${packs ? CX + 6 : CX - 26} ${CY} h20 m-5 -4 l5 4 l-5 4`} />
          {range(4).map((i) => <rect key={i} className="g-solid" x={codes} y={CY - 23 + i * 12} width={12} height={9} rx={2} />)}
        </g>
      );
    }
    case "GatedTunnel":
      return <g><path className="g-line g-thick" d={`M${CX - 44} ${CY - 14} H${CX + 44} M${CX - 44} ${CY + 24} H${CX - 12} M${CX + 12} ${CY + 24} C${CX + 28} ${CY + 24} ${CX + 24} ${CY - 14} ${CX + 36} ${CY - 14}`} /><circle className="g-solid" cx={CX} cy={CY + 24} r={11} /></g>;
    case "SpaceTimeTransformer":
      // Three frames. One is read whole, and one spot is followed back in time.
      return (
        <g>
          {range(3).flatMap((f) => range(9).map((i) => <rect key={`${f}-${i}`} className={f === 2 || i === 4 ? "g-solid" : "g-hollow"} x={CX - 51 + f * 36 + (i % 3) * 10} y={CY - 15 + Math.floor(i / 3) * 10} width={8} height={8} rx={1.5} />))}
          <path className="g-line g-thick" d={`M${CX + 35} ${CY - 24} C${CX + 20} ${CY - 42} ${CX - 20} ${CY - 42} ${CX - 37} ${CY - 24}`} />
        </g>
      );
    case "FramePredictor":
      // Which tile (across) each tile (down) may see: whole frames, never a later one.
      return (
        <g>
          {range(9).flatMap((i) => range(9).map((j) => <rect key={`${i}-${j}`} className={Math.floor(j / 3) <= Math.floor(i / 3) ? "g-solid" : "g-hollow"} x={CX - 47 + j * 10 + Math.floor(j / 3) * 3} y={CY - 47 + i * 10 + Math.floor(i / 3) * 3} width={8} height={8} rx={1.5} />))}
        </g>
      );
    case "VideoRotary":
      // A stack of frames with its three directions.
      return (
        <g>
          {range(3).map((i) => <rect key={i} className="g-sheet" x={CX - 18 + (2 - i) * 11} y={CY - 26 - (2 - i) * 9} width={40} height={40} rx={2} />)}
          <rect className="g-solid" x={CX - 4} y={CY - 12} width={12} height={12} rx={2} />
          <path className="g-line g-thick" d={`M${CX - 18} ${CY + 24} h40 M${CX - 28} ${CY - 26} v40 M${CX + 29} ${CY + 18} l22 -18`} />
        </g>
      );
    case "TwoExperts":
      // A big and a small network, joined in every layer.
      return (
        <g>
          {range(3).map((i) => <rect key={i} className="g-hollow" x={CX - 46} y={CY - 32 + i * 23} width={46} height={16} rx={3} />)}
          {range(3).map((i) => <path key={i} className="g-line g-thick" d={`M${CX + 2} ${CY - 24 + i * 23} h20`} />)}
          {range(3).map((i) => <rect key={i} className="g-solid" x={CX + 25} y={CY - 32 + i * 23} width={17} height={16} rx={3} />)}
        </g>
      );
    case "LookThenPlan":
      // The plan looks at the tiles, then along itself.
      return (
        <g>
          {range(9).map((i) => <rect key={i} className="g-hollow" x={CX - 48 + (i % 3) * 14} y={CY - 20 + Math.floor(i / 3) * 14} width={11} height={11} rx={2} />)}
          {range(4).map((i) => <path key={i} className="g-line" d={`M${CX - 5} ${CY} L${CX + 20} ${CY - 25 + i * 17}`} />)}
          {range(4).map((i) => <rect key={i} className="g-solid" x={CX + 22} y={CY - 31 + i * 17} width={18} height={11} rx={2.5} />)}
          <path className="g-line g-thick" d={`M${CX + 46} ${CY - 26} v52`} />
        </g>
      );
    case "MixtureOfBlocks":
      // Four blocks of the past; the question opens two of them and its own.
      return (
        <g>
          {range(4).map((b) => <rect key={b} className={b === 0 || b === 2 ? "g-hollow" : "g-sheet"} x={CX - 54 + b * 28} y={CY - 2} width={24} height={26} rx={4} />)}
          {range(8).map((i) => <rect key={i} className={[2, 3, 6, 7].includes(i) ? "g-solid" : "g-hollow"} x={CX - 50 + Math.floor(i / 2) * 28 + (i % 2) * 9} y={CY + 4} width={7} height={14} rx={1.5} />)}
          <circle className="g-solid" cx={CX + 42} cy={CY - 28} r={5} />
          <path className="g-line g-thick" d={`M${CX + 42} ${CY - 20} V${CY - 6} M${CX + 34} ${CY - 28} C${CX} ${CY - 30} ${CX - 14} ${CY - 22} ${CX - 14} ${CY - 6}`} />
        </g>
      );
    case "TensorProductAttention":
      // One column times one row gives the whole table.
      return (
        <g>
          {range(4).map((r) => <rect key={r} className="g-solid" x={CX - 46} y={CY - 16 + r * 12} width={9} height={9} rx={1.5} />)}
          {range(6).map((c) => <rect key={c} className="g-solid" x={CX - 26 + c * 12} y={CY - 34} width={9} height={9} rx={1.5} />)}
          {range(24).map((i) => <rect key={i} className="g-hollow" x={CX - 26 + (i % 6) * 12} y={CY - 16 + Math.floor(i / 6) * 12} width={9} height={9} rx={1.5} />)}
        </g>
      );
    case "ForgettingAttention":
      // Older steps shrink, and drop at once where a gate closes.
      return (
        <g>
          {[5, 7, 9, 22, 27, 32, 38].map((h, i) => <rect key={i} className={i > 2 ? "g-solid" : "g-hollow"} x={CX - 50 + i * 14.5} y={CY + 20 - h} width={10} height={h} rx={2} />)}
          <path className="g-line g-thick" d={`M${CX - 9} ${CY - 26} V${CY + 26}`} />
        </g>
      );
    case "PowerRetention":
      // A square: the match times itself.
      return (
        <g>
          <path className="g-line" d={`M${CX - 46} ${CY + 26} H${CX + 46} M${CX} ${CY + 26} V${CY - 32}`} />
          <path className="g-line g-thick" d={`M${CX - 38} ${CY - 28} Q${CX} ${CY + 80} ${CX + 38} ${CY - 28}`} />
          {[-28, 28].map((x) => <circle key={x} className="g-solid" cx={CX + x} cy={CY + 1} r={4.5} />)}
        </g>
      );
    case "LetterPatches":
    case "PatchesToLetters": {
      // Four letters above, one patch below, or the other way round.
      const down = type === "LetterPatches";
      const [thin, wide] = down ? [CY - 32, CY + 16] : [CY + 18, CY - 34];
      return (
        <g>
          {range(8).map((i) => <rect key={i} className="g-hollow" x={CX - 52 + i * 13 + (i > 3 ? 3 : 0)} y={thin} width={10} height={14} rx={2} />)}
          {range(2).map((i) => <rect key={i} className="g-solid" x={CX - 52 + i * 55} y={wide} width={49} height={18} rx={3} />)}
          {range(2).map((i) => <path key={i} className="g-line g-thick" d={`M${CX - 27.5 + i * 55} ${CY - 11} v20 m-4 -4 l4 4 l4 -4`} />)}
        </g>
      );
    }
    case "PatchLocalAttention":
      // Arcs that stay inside their own patch.
      return (
        <g>
          {range(2).map((i) => (
            <g key={i} transform={`translate(${CX - 52 + i * 55} ${CY})`}>
              <rect className="g-sheet" x={-2} y={-4} width={53} height={24} rx={3} />
              {range(4).map((j) => <rect key={j} className={j === 3 ? "g-solid" : "g-hollow"} x={1 + j * 12.5} y={1} width={9.5} height={14} rx={2} />)}
              {range(3).map((j) => <path key={j} className="g-line" d={`M43 -7 Q${24.5 + j * 6} ${-34 + j * 7} ${6 + j * 12.5} -7`} />)}
            </g>
          ))}
        </g>
      );
    case "LetterGrams":
      // Longer and longer groups that end at the same letter.
      return (
        <g>
          {range(6).map((i) => <rect key={i} className={i === 5 ? "g-solid" : "g-hollow"} x={CX - 41 + i * 14} y={CY - 32} width={11} height={16} rx={2} />)}
          {range(3).map((i) => <rect key={i} className="g-sheet" x={CX + 1 - i * 14} y={CY - 6 + i * 13} width={39 + i * 14} height={8} rx={2} />)}
        </g>
      );
    case "WordPatches":
    case "WordsToLetters": {
      // Words of different lengths, joined to one block each.
      const up = type === "WordsToLetters";
      const [small, big] = up ? [CY + 18, CY - 34] : [CY - 32, CY + 16];
      return (
        <g>
          {[[0, 2], [2, 4], [6, 1]].map(([from, count]) => (
            <g key={from}>
              {range(count).map((j) => <rect key={j} className="g-hollow" x={CX - 52 + (from + j) * 13 + (from ? 6 : 0) + (from > 2 ? 6 : 0)} y={small} width={10} height={14} rx={2} />)}
              <rect className="g-solid" x={CX - 52 + [0, 34, 68][[0, 2, 6].indexOf(from)] + 3} y={big} width={28} height={18} rx={3} />
              {range(count).map((j) => <path key={j} className="g-line" d={`M${CX - 47 + (from + j) * 13 + (from ? 6 : 0) + (from > 2 ? 6 : 0)} ${up ? small - 3 : small + 17} L${CX - 35 + [0, 34, 68][[0, 2, 6].indexOf(from)]} ${up ? big + 21 : big - 3}`} />)}
            </g>
          ))}
        </g>
      );
    }
    case "DynamicChunks":
      // Dashed cuts at uneven places; the first letter of each chunk counts.
      return (
        <g>
          {range(8).map((i) => <rect key={i} className={[0, 3, 5].includes(i) ? "g-solid" : "g-hollow"} x={CX - 51 + i * 13} y={CY - 8} width={10} height={16} rx={2} />)}
          {[3, 5].map((i) => <path key={i} className="g-line g-thick" strokeDasharray="4 3" d={`M${CX - 52.5 + i * 13} ${CY - 34} v68`} />)}
        </g>
      );
    case "DynamicTanh":
      return <path className="g-line g-thick" d={`M${CX - 44} ${CY + 24} C${CX - 6} ${CY + 24} ${CX + 6} ${CY - 24} ${CX + 44} ${CY - 24}`} />;
    case "TanhTransformer":
      // Two sheets, each with a curve where the norm was.
      return (
        <g>
          {[-28, 6].map((y) => (
            <g key={y}>
              <rect className="g-sheet" x={CX - 40} y={CY + y} width={80} height={24} rx={4} />
              <path className="g-line g-thick" d={`M${CX - 30} ${CY + y + 18} C${CX - 4} ${CY + y + 18} ${CX + 4} ${CY + y + 6} ${CX + 30} ${CY + y + 6}`} />
            </g>
          ))}
        </g>
      );
    case "MixtureOfRecursions": {
      // Every step climbs as many rounds as it was given.
      const most = Math.min(5, Number(params.rounds));
      return (
        <g>
          {range(6).map((i) => range(most).map((r) => <rect key={`${i}-${r}`} className={r <= (i * 2 + 1) % most ? "g-solid" : "g-hollow"} x={CX - 47 + i * 16} y={CY + 24 - r * 15} width={12} height={11} rx={2} />))}
        </g>
      );
    }
    case "ThoughtMachine":
      // Neurons with a pulse of their own.
      return (
        <g>
          {range(4).map((i) => (
            <g key={i}>
              <circle className={i % 2 ? "g-dot" : "g-solid"} cx={CX - 42} cy={CY - 30 + i * 20} r={5} />
              <path className="g-line" d={`M${CX - 32} ${CY - 30 + i * 20} h${i % 2 ? 26 : 12} l5 -9 l6 14 l4 -5 h${i % 2 ? 37 : 51}`} />
            </g>
          ))}
        </g>
      );
    case "SeriesPatches":
      // A curve, cut into pieces that each become a column.
      return (
        <g>
          <path className="g-line g-thick" fill="none" d={`M${range(49).map((i) => `${CX - 48 + i * 2} ${(CY - 26 - 13 * Math.sin(i / 5)).toFixed(1)}`).join(" L")}`} />
          {range(3).map((i) => <path key={i} className="g-wire" d={`M${CX - 24 + i * 24} ${CY - 46} V${CY - 4}`} />)}
          {range(4).map((i) => <rect key={i} className={i % 2 ? "g-hollow" : "g-solid"} x={CX - 42 + i * 24} y={CY + 6} width={12} height={34} rx={2} />)}
        </g>
      );
    case "TimesBlock":
      // The newest piece looks back at the ones before it.
      return (
        <g>
          {range(4).map((i) => <rect key={i} className={i === 3 ? "g-solid" : "g-hollow"} x={CX - 46 + i * 24} y={CY} width={20} height={34} rx={2} />)}
          {range(4).map((i) => <path key={i} className="g-wire" fill="none" d={`M${CX - 43 + i * 24} ${CY + 22} l5 -10 l5 6 l4 -9`} />)}
          {range(3).map((i) => <path key={i} className="g-line" fill="none" d={`M${CX + 36} ${CY - 4} Q${CX + i * 12} ${CY - 46 + i * 11} ${CX - 36 + i * 24} ${CY - 4}`} />)}
        </g>
      );
    case "GroupSeriesBlock":
      // Along one series, then down through all of them.
      return (
        <g>
          {range(3).map((row) => range(5).map((i) => <rect key={`${row}-${i}`} className={row === 1 || i === 2 ? "g-solid" : "g-hollow"} x={CX - 44 + i * 18} y={CY - 32 + row * 23} width={14} height={17} rx={2} />))}
          <path className="g-line g-thick" fill="none" d={`M${CX - 48} ${CY - 12} h92 v23 h-92 Z`} />
          <path className="g-line g-thick" fill="none" d={`M${CX - 11} ${CY - 36} h20 v71 h-20 Z`} />
        </g>
      );
    case "AdaptivePatchMixer": {
      // Long pieces above, the same ones cut finer below.
      const pieces = Math.min(4, Number(params.pieces));
      return (
        <g>
          {range(3).map((i) => <rect key={i} className="g-hollow" x={CX - 46 + i * 32} y={CY - 34} width={28} height={20} rx={2} />)}
          {range(3).map((i) => <path key={i} className="g-wire" d={`M${CX - 32 + i * 32} ${CY - 12} V${CY + 8}`} />)}
          {range(3).map((i) => range(pieces).map((j) => <rect key={`${i}-${j}`} className={j % 2 ? "g-hollow" : "g-solid"} x={CX - 46 + i * 32 + (j * 28) / pieces} y={CY + 11} width={28 / pieces - 1.5} height={20} rx={1.5} />))}
        </g>
      );
    }
    case "Canon":
      // Every step leans on the few before it.
      return (
        <g>
          {range(7).map((i) => <rect key={i} className={i > 2 && i < 7 ? "g-solid" : "g-hollow"} opacity={[1, 1, 1, 0.3, 0.5, 0.7, 1][i]} x={CX - 46 + i * 13.4} y={CY - 6} width={10.5} height={36} rx={2} />)}
          {range(3).map((i) => <path key={i} className="g-line" d={`M${CX - 0.5 + i * 13.4} ${CY - 10} Q${CX + 19.5 + i * 6.7} ${CY - 34 + i * 7} ${CX + 39.5} ${CY - 10}`} />)}
        </g>
      );
    case "Mamba3":
      // The state is a clock hand that turns from step to step.
      return (
        <g>
          {range(4).map((i) => {
            const [x, turn] = [24 + i * 27, (i * Math.PI) / 3 - Math.PI / 2];
            return (
              <g key={i}>
                <rect className="g-hollow" x={x - 9} y={CY + 20} width={18} height={14} rx={2} />
                <path className="g-line" d={`M${x} ${CY + 18} V${CY + 4}`} />
                <circle className="g-sheet" cx={x} cy={CY - 8} r={11} />
                <path className="g-line g-thick" d={`M${x} ${CY - 8} L${(x + 8 * Math.cos(turn)).toFixed(1)} ${(CY - 8 + 8 * Math.sin(turn)).toFixed(1)}`} />
                {i < 3 && <path className="g-line" d={`M${x + 12} ${CY - 8} h3`} />}
              </g>
            );
          })}
        </g>
      );
    case "Engram":
      // The last letters point at one row of a table.
      return (
        <g>
          {range(3).map((i) => <rect key={i} className={i ? "g-solid" : "g-hollow"} x={CX - 50 + i * 12} y={CY - 6} width={9.5} height={13} rx={2} />)}
          <path className="g-line g-thick" d={`M${CX - 12} ${CY} C${CX - 2} ${CY} ${CX - 6} ${CY + 12} ${CX + 6} ${CY + 12}`} />
          {range(6).map((i) => <rect key={i} className={i === 4 ? "g-solid" : "g-hollow"} x={CX + 9} y={CY - 41 + i * 12} width={40} height={9.5} rx={2} />)}
        </g>
      );
    case "CompressedAttention":
      // Old steps are bundled, the latest ones stay whole.
      return (
        <g>
          {range(3).map((i) => <rect key={i} className="g-solid" x={CX - 50 + i * 18} y={CY - 4} width={14} height={34} rx={2.5} />)}
          {range(4).map((i) => <rect key={i} className="g-hollow" x={CX + 6 + i * 11.5} y={CY - 4} width={8.5} height={34} rx={2} />)}
          {[CX - 43, CX - 25, CX - 7, CX + 10, CX + 22].map((x, i) => <path key={i} className="g-line" d={`M${CX + 45} ${CY - 8} Q${(CX + 45 + x) / 2} ${CY - 44 + i * 6} ${x} ${CY - 8}`} />)}
        </g>
      );
    case "HyperStreams": {
      const lanes = Math.min(6, Number(params.streams));
      const y = (i: number) => CY - 30 + (i * 60) / Math.max(1, lanes - 1);
      return (
        <g>
          {range(lanes).map((i) => <path key={i} className="g-line" d={params.mix ? `M${CX - 50} ${y(i)} H${CX - 26} C${CX - 10} ${y(i)} ${CX - 14} ${y((i + 1) % lanes)} ${CX + 2} ${y((i + 1) % lanes)} H${CX + 50}` : `M${CX - 50} ${y(i)} H${CX + 50}`} />)}
          <rect className="g-solid" x={CX + 12} y={CY - 38} width={16} height={76} rx={4} />
        </g>
      );
    }
    case "LoopedTransformer":
      return (
        <g>
          {range(Math.min(4, Number(params.layers))).map((i, _, all) => <rect key={i} className="g-sheet" x={CX - 24} y={CY - (all.length * 13) / 2 + i * 13} width={48} height={10} rx={3} />)}
          <path className="g-line g-thick" d={`M${CX - 32} ${CY + 24} A40 40 0 1 1 ${CX + 32} ${CY + 24}`} />
          <path className="g-line g-thick" d={`M${CX + 38} ${CY + 17} l-6 7 l-7.5 -5`} />
          {range(Math.min(8, Number(params.loops))).map((i, _, all) => <circle key={i} className="g-dot" cx={CX + (i - (all.length - 1) / 2) * 9} cy={CY + 44} r={2.6} />)}
        </g>
      );
    case "RecursiveReasoner":
      // Two sheets, passed back and forth.
      return (
        <g>
          <rect className="g-sheet" x={CX - 46} y={CY - 24} width={34} height={46} rx={4} />
          <path className="g-line" d={`M${CX - 40} ${CY - 14} h22 m-22 9 h16 m-16 9 h20 m-20 9 h11`} />
          <rect className="g-solid" x={CX + 12} y={CY - 24} width={34} height={46} rx={4} />
          <path className="g-line g-thick" d={`M${CX - 28} ${CY - 29} Q${CX} ${CY - 48} ${CX + 28} ${CY - 30} m-7.5 -3 l7.5 3 l-2 -8 M${CX + 28} ${CY + 28} Q${CX} ${CY + 47} ${CX - 28} ${CY + 28} m7.5 3 l-7.5 -3 l2 8`} />
        </g>
      );
    case "PictureTransformer": {
      const spare = Math.min(4, Number(params.registers));
      return (
        <g>
          {range(16).map((i) => <rect key={i} className={i === 5 ? "g-solid" : "g-sheet"} x={CX - 44 + (i % 4) * 16} y={CY - 32 + Math.floor(i / 4) * 16} width={13} height={13} rx={2} />)}
          <path className="g-line" d={[0, 3, 10, 12, 15].map((i) => `M${CX - 21.5} ${CY - 9.5} L${CX - 37.5 + (i % 4) * 16} ${CY - 25.5 + Math.floor(i / 4) * 16}`).join(" ")} />
          {range(spare).map((i) => <rect key={i} className="g-hollow" x={CX + 30} y={CY - 32 + i * 16} width={13} height={13} rx={2} />)}
        </g>
      );
    }
    case "Unpatchify":
      return (
        <g>
          {range(5).map((i) => <rect key={i} className="g-sheet" x={10 + i * 9} y={CY - 24} width={7} height={48} rx={1.5} />)}
          <path className="g-line" d={`M59 ${CY} H70 m-4 -4 l4 4 l-4 4`} />
          {range(9).map((i) => <rect key={i} className="g-sheet" x={78 + (i % 3) * 14} y={CY - 20 + Math.floor(i / 3) * 14} width={11.5} height={11.5} rx={1.5} />)}
        </g>
      );
    case "MambaVisionMixer":
      // One half is handed along, the other looks at both neighbors.
      return (
        <g>
          {range(4).map((i) => (
            <g key={i}>
              <circle className="g-solid" cx={24 + i * 27} cy={CY - 16} r={8} />
              {i < 3 && <path className="g-line g-thick" d={`M${34 + i * 27} ${CY - 16} h7 m-3 -3 l3 3 l-3 3`} />}
              <rect className="g-hollow" x={16 + i * 27} y={CY + 10} width={16} height={16} rx={2} />
              {i < 3 && <path className="g-line" d={`M${34 + i * 27} ${CY + 18} h7`} />}
            </g>
          ))}
        </g>
      );
    case "Match":
      // Every picture against every caption; the right pairs lie on the diagonal.
      return (
        <g>
          {range(16).map((i) => {
            const [row, col] = [Math.floor(i / 4), i % 4];
            return <rect key={i} className={row === col ? "g-solid" : "g-hollow"} x={CX - 26 + col * 15} y={CY - 22 + row * 15} width={12} height={12} rx={2} />;
          })}
          {range(4).map((i) => <circle key={i} className="g-dot" cx={CX - 36} cy={CY - 16 + i * 15} r={3.2} />)}
          {range(4).map((i) => <path key={i} className="g-line g-thick" d={`M${CX - 24 + i * 15} ${CY - 32} h8`} />)}
        </g>
      );
    case "Captions":
      return (
        <g>
          {[0, 1, 2].map((i) => (
            <g key={i}>
              <rect className="g-sheet" x={CX - 42} y={CY - 38 + i * 27} width={84} height={22} rx={5} />
              <path className="g-line" d={`M${CX - 34} ${CY - 27 + i * 27} h30`} />
              <path className="g-line g-thick" d={`M${CX + 2} ${CY - 27 + i * 27} h${[30, 20, 26][i]}`} />
            </g>
          ))}
        </g>
      );
    case "LastStep":
      return (
        <g>
          {range(7).map((i) => <rect key={i} className={i === 6 ? "g-solid" : "g-hollow"} opacity={i === 6 ? 1 : 0.55} x={CX - 46 + i * 13.4} y={CY - 26} width={10.5} height={52} rx={2} />)}
        </g>
      );
    case "Hyena":
      // One filter as long as everything it reads.
      return (
        <g>
          {range(9).map((i) => <rect key={i} className="g-hollow" x={CX - 48 + i * 11} y={CY + 10} width={8} height={26} rx={1.5} />)}
          <path className="g-window" d={`M${CX + 48} ${CY + 2} V${CY - 36} ${range(24).map((i) => `L${CX + 44 - i * 4} ${(CY - 2 - (16 + 12 * Math.cos(i * 0.9)) * Math.exp(-i / 12)).toFixed(1)}`).join(" ")} V${CY + 2} Z`} />
        </g>
      );
    case "RWKVTime":
    case "RWKVChannel":
      // The present step, blended with the one before.
      return (
        <g>
          {range(5).map((i) => (
            <g key={i}>
              <rect className="g-sheet" x={CX - 48 + i * 20} y={CY - 32} width={14} height={type === "RWKVTime" ? 34 : 60} rx={2} />
              <rect className="g-solid" opacity={0.4 + i * 0.12} x={CX - 48 + i * 20} y={CY - 32} width={14} height={type === "RWKVTime" ? 17 : 30} rx={2} />
              {i < 4 && <path className="g-line" d={`M${CX - 34 + i * 20} ${CY - 10} l6 -8`} />}
            </g>
          ))}
          {type === "RWKVTime" && <path className="g-line g-thick" d={`M${CX - 46} ${CY + 24} H${CX + 46} m-6 -5 l6 5 l-6 5`} />}
        </g>
      );
    case "Retention":
      // How much each earlier step still counts.
      return (
        <g>
          {range(8).map((i) => {
            const tall = 8 + 52 * 0.72 ** (7 - i);
            return <rect key={i} className="g-solid" x={CX - 46 + i * 12} y={CY + 32 - tall} width={9} height={tall} rx={1.5} opacity={0.35 + 0.08 * i} />;
          })}
          <path className="g-axis" d={`M${CX - 48} ${CY + 36} H${CX + 50}`} />
          <path className="g-line" d={`M${CX - 44} ${CY + 14} C${CX} ${CY + 10} ${CX + 24} ${CY - 2} ${CX + 42} ${CY - 36}`} />
        </g>
      );
    case "DiffAttention":
      return (
        <g>
          {[CX - 34, CX + 34].map((cx, k) => (
            <g key={cx}>
              {range(16).map((i) => {
                const [row, col] = [Math.floor(i / 4), i % 4];
                return <rect key={i} className={col > row ? "g-hollow" : "g-solid"} opacity={col > row ? 0.4 : k ? 0.35 : col === row - 1 || (row === 3 && col === 0) ? 1 : 0.35} x={cx - 24 + col * 12} y={CY - 24 + row * 12} width={10} height={10} rx={1.5} />;
              })}
            </g>
          ))}
          <path className="g-line g-thick" d={`M${CX - 4} ${CY} h8`} />
        </g>
      );
    case "GriffinBlock":
      // Buckets that leak at different speeds.
      return (
        <g>
          {[0.8, 0.35, 0.6, 0.2].map((full, i) => {
            const bx = CX - 48 + i * 25;
            return (
              <g key={i}>
                <rect className="g-solid" x={bx + 2} y={CY + 18 - 38 * full} width={17} height={38 * full} rx={1.5} />
                <path className="g-line g-thick" d={`M${bx} ${CY - 24} V${CY + 20} H${bx + 21} V${CY - 24}`} />
                {range(4 - Math.round(full * 4)).map((d) => <circle key={d} className="g-dot" cx={bx + 10.5} cy={CY + 27 + d * 6} r={1.8} />)}
              </g>
            );
          })}
        </g>
      );
    case "MatrixLSTM":
      return (
        <g>
          <rect className="g-sheet" x={CX - 30} y={CY - 30} width={60} height={60} rx={6} />
          {range(16).map((i) => <rect key={i} className="g-solid" opacity={0.2 + (((i * 7) % 9) / 9) * 0.75} x={CX - 24 + (i % 4) * 12.4} y={CY - 24 + Math.floor(i / 4) * 12.4} width={10.6} height={10.6} rx={1.5} />)}
          <path className="g-line g-thick" d={`M${CX + 34} ${CY} h10 v-42 h-88 v42 h8 m-4.5 -4 l4.5 4 l-4.5 4`} />
        </g>
      );
    case "MixerBlock":
      return (
        <Grid shape={out.shape}>
          {(b) => (
            <g>
              <rect className="g-solid" x={b.x + 3 * b.cell + 0.75} y={b.y} width={b.cell - 1.5} height={b.rows * b.cell} rx={1.5} />
              <rect className="g-line g-thick" x={b.x - 2} y={b.y + 2 * b.cell} width={b.cols * b.cell + 4} height={b.cell} rx={1.5} />
            </g>
          )}
        </Grid>
      );
    case "Mamba":
    case "Mamba2":
      // One state handed from step to step, with a dial that fades it.
      return (
        <g>
          {range(4).map((i) => (
            <g key={i}>
              <rect className="g-hollow" x={15 + i * 27} y={CY + 20} width={18} height={14} rx={2} />
              <path className="g-line" d={`M${24 + i * 27} ${CY + 18} V${CY + 4}`} />
              <circle className="g-sheet" cx={24 + i * 27} cy={CY - 8} r={11} />
              <path className="g-solid" d={`M${24 + i * 27} ${CY - 8} v-8 a8 8 0 0 1 ${[0, 6.9, 6.9, -8][i]} ${[16, 12, 4, 8][i]} z`} />
              {i < 3 && <path className="g-line g-thick" d={`M${36 + i * 27} ${CY - 8} h3`} />}
            </g>
          ))}
        </g>
      );
    case "PyramidPool":
      return (
        <Sheets shape={out.shape}>
          {({ x, y, w, h }) => (
            <g>
              {[0.8, 0.52, 0.24].map((s) => (
                <rect key={s} className="g-line" x={x + (w * (1 - s)) / 2} y={y + (h * (1 - s)) / 2} width={w * s} height={h * s} rx={1.5} />
              ))}
            </g>
          )}
        </Sheets>
      );
    case "UpConv":
    case "Upsample":
      return (
        <Sheets shape={out.shape}>
          {({ x, y, w, h }) => (
            <path
              className="g-line"
              d={`M${x + w * 0.36} ${y + h * 0.64} L${x + w * 0.14} ${y + h * 0.86} m0 ${-h * 0.18} v${h * 0.18} h${w * 0.18} M${x + w * 0.64} ${y + h * 0.36} L${x + w * 0.86} ${y + h * 0.14} m${-w * 0.18} 0 h${w * 0.18} v${h * 0.18}`}
            />
          )}
        </Sheets>
      );
    case "PatchEmbed":
      return (
        <g>
          {range(9).map((i) => (
            <rect key={i} className="g-sheet" x={12 + (i % 3) * 14} y={CY - 20 + Math.floor(i / 3) * 14} width={11.5} height={11.5} rx={1.5} />
          ))}
          <path className="g-line" d={`M59 ${CY} H70 m-4 -4 l4 4 l-4 4`} />
          {range(5).map((i) => (
            <rect key={i} className="g-sheet" x={77 + i * 9} y={CY - 24} width={7} height={48} rx={1.5} />
          ))}
        </g>
      );
    case "MaxPool2d":
    case "AvgPool2d":
      return (
        <Sheets shape={out.shape}>
          {({ x, y, w, h }) => (
            <g>
              {range(3).map((i) => (
                <path key={i} className="g-gap" d={`M${x + ((i + 1) * w) / 4} ${y} V${y + h} M${x} ${y + ((i + 1) * h) / 4} H${x + w}`} />
              ))}
            </g>
          )}
        </Sheets>
      );
    case "Linear":
      return out.shape.length === 1 ? <Neurons count={out.shape[0]} x={CX + 20} fan={input?.shape[0] ?? 0} /> : <Shape out={out} />;
    case "GlobalMaxPool":
    case "GlobalAvgPool":
      return (
        <g>
          {input && input.shape.length === 3 ? <g transform="translate(12 22) scale(.66)"><Sheets shape={input.shape} /></g> : input && <g transform="translate(4 22) scale(.66)"><Grid shape={input.shape} /></g>}
          <path className="g-line" d="M88 64 H100 M96 60 L100 64 L96 68" />
          <g transform="translate(44 0)">
            <Neurons count={out.shape[0]} />
          </g>
        </g>
      );
    case "LSTM":
    case "GRU": {
      const both = Boolean(params.bidirectional);
      return (
        <g>
          {range(4).map((i) => (
            <g key={i}>
              <rect className="g-sheet" x={14 + i * 27} y={CY - 13} width={21} height={26} rx={4} />
              {i < 3 && <path className="g-line" d={`M${36 + i * 27} ${CY - (both ? 5 : 0)} h4`} />}
              {i < 3 && both && <path className="g-line" d={`M${36 + i * 27} ${CY + 5} h4`} />}
              <path className="g-line" d={`M${24.5 + i * 27} ${CY + 28} v-12`} />
              {(params.output === "all" || i === 3) && <path className="g-line" d={`M${24.5 + i * 27} ${CY - 16} v-12 m-3 3.5 l3 -3.5 l3 3.5`} />}
            </g>
          ))}
        </g>
      );
    }
    case "LinearAttention":
    case "DeltaNet":
    case "GatedDeltaNet":
    case "KimiDelta":
      return <Board type={type} />;
    case "LatentAttention":
      return (
        <g>
          {range(7).map((i) => (
            <g key={i}>
              <rect className="g-hollow" x={CX - 49 + i * 14} y={CY - 12} width={10} height={48} rx={1.5} />
              <rect className="g-solid" x={CX - 49 + i * 14} y={CY + 22} width={10} height={14} rx={1.5} />
              {i < 6 && <path className="g-line" d={`M${CX + 40} ${CY - 14} Q${(CX + 40 + CX - 44 + i * 14) / 2} ${CY - 22 - (6 - i) * 7} ${CX - 44 + i * 14} ${CY - 14}`} />}
            </g>
          ))}
          <circle className="g-solid" cx={CX + 40} cy={CY - 14} r={2.4} />
        </g>
      );
    case "FeedForward": {
      const small = range(4).map((i) => CY - 21 + i * 14);
      const wide = range(7).map((i) => CY - 39 + i * 13);
      return (
        <g>
          <path className="g-wire" fill="none" d={small.flatMap((a) => wide.map((b) => `M${CX - 38} ${a} L${CX} ${b} L${CX + 38} ${a}`)).join("")} />
          {small.map((a) => <circle key={a} className="g-dot" cx={CX - 38} cy={a} r={3} />)}
          {wide.map((b) => <circle key={b} className="g-neuron" cx={CX} cy={b} r={5} />)}
          {small.map((a) => <circle key={a} className="g-dot" cx={CX + 38} cy={a} r={3} />)}
        </g>
      );
    }
    case "MixtureOfExperts": {
      const shown = Math.min(6, Number(params.experts));
      const busy = Math.min(shown - 1, Number(params.active));
      return (
        <g>
          <circle className="g-solid" cx={CX - 44} cy={CY} r={5} />
          {range(shown).map((i) => {
            const y = CY - ((shown - 1) * 15) / 2 + i * 15;
            const on = i % Math.max(2, Math.floor(shown / busy)) === 1 && Math.floor(i / Math.max(2, Math.floor(shown / busy))) < busy;
            return (
              <g key={i}>
                <path className={on ? "g-line" : "g-wire"} fill="none" d={`M${CX - 38} ${CY} L${CX - 12} ${y}`} />
                <rect className={on ? "g-solid" : "g-hollow"} x={CX - 10} y={y - 5.5} width={48} height={11} rx={3} />
              </g>
            );
          })}
        </g>
      );
    }
    case "CausalAttention":
    case "GroupedAttention":
    case "MultiheadAttention":
    case "TransformerEncoder":
    case "TransformerDecoder":
      return (
        <g transform="translate(0 10)">
          <Grid shape={out.shape}>{(b) => <Arcs box={b} causal={type === "TransformerDecoder" || type === "CausalAttention" || type === "GroupedAttention"} />}</Grid>
          {type === "GroupedAttention" && Boolean(params.rotary) && <path className="g-line g-thick" d="M58 96 a9 9 0 1 0 9 -9 m-4 -3.5 l4 3.5 l-4 3.5" />}
        </g>
      );
    case "LoopBlock":
      return (
        <g>
          <g transform="translate(16.5 16) scale(.75)">
            {out.shape.length === 2 ? <Grid shape={out.shape}>{(b) => <Arcs box={b} />}</Grid> : <Shape out={out} />}
          </g>
          <path className="g-line g-thick" d="M20 88 A52 52 0 1 1 112 88" strokeDasharray="4 5" />
          <path className="g-line g-thick" d="M118 82 L112 88 L105 83" />
        </g>
      );
    case "Output":
      return params.goal !== "rebuild" && out.shape.length === 3 ? <Boxes shape={out.shape} /> : params.goal === "rebuild" || out.shape.length === 2 ? <Shape out={out} /> : <Labels names={classNames} />;
    case "Input":
      if (out.shape.length === 1 && out.shape[0] === 2 && !out.tokens) {
        return (
          <g>
            <path className="g-axis" d={`M${CX - 38} ${CY} H${CX + 38} M${CX} ${CY - 38} V${CY + 38}`} />
            {[[-24, -8], [-14, 16], [10, -22], [22, 10], [4, 24], [-8, -26], [28, -14], [-30, 20], [12, 6]].map(([x, y], i) => (
              <circle key={i} className={i % 2 ? "g-solid" : "g-hollow"} cx={CX + x} cy={CY + y} r={3.4} />
            ))}
          </g>
        );
      }
      return <Shape out={out} />;
    default:
      return <Shape out={out} />;
  }
}

export function Glyph(props: GlyphProps) {
  const def = LAYERS[props.type];
  return <g data-kind={def.category}>{def.slim ? <Slim {...props} /> : <Regular {...props} />}</g>;
}

/** Small square icon for lists. */
export function LayerIcon({ type, size = 30 }: { type: LayerType; size?: number }) {
  const def = LAYERS[type];
  const sample: Record<string, Tensor> = {
    conv: { shape: type === "Conv1d" ? [8, 6] : [8, 28, 28] },
    pool: { shape: [8, 12, 12] },
    dense: { shape: [5] },
    sequence: { shape: [6, 12] },
    llm: { shape: [6, 12] },
    combine: { shape: [4, 20, 20] },
    io: { shape: [1, 28, 28] },
  };
  const out = type === "GlobalAvgPool" || type === "GlobalMaxPool" ? { shape: [5] } : (sample[def.category] ?? { shape: [4] });
  const ins = [type === "Linear" ? { shape: [4] } : { shape: [4, 20, 20] }];
  return (
    <svg className="glyph" width={size} height={size} viewBox={def.slim ? "14 4 48 48" : "6 4 120 120"} aria-hidden>
      <Glyph type={type} params={def.defaults} ins={ins} out={out} classNames={["A", "B"]} />
    </svg>
  );
}
