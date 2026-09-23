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
  } else if (type === "BatchNorm" || type === "LayerNorm") {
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
    case "MultiheadAttention":
    case "TransformerEncoder":
    case "TransformerDecoder":
      return (
        <g transform="translate(0 10)">
          <Grid shape={out.shape}>{(b) => <Arcs box={b} causal={type === "TransformerDecoder"} />}</Grid>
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
    combine: { shape: [4, 20, 20] },
    io: { shape: [1, 28, 28] },
  };
  const out = type === "GlobalAvgPool" ? { shape: [5] } : (sample[def.category] ?? { shape: [4] });
  const ins = [type === "Linear" ? { shape: [4] } : { shape: [4, 20, 20] }];
  return (
    <svg className="glyph" width={size} height={size} viewBox={def.slim ? "14 4 48 48" : "6 4 120 120"} aria-hidden>
      <Glyph type={type} params={def.defaults} ins={ins} out={out} classNames={["A", "B"]} />
    </svg>
  );
}
