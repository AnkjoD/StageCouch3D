import React, { useEffect, useMemo, useState } from "react";
import type { GraphEdge, GraphNode } from "../types";

interface BoxPos {
  x: number;
  y: number;
  w: number;
  h: number;
}

interface Props {
  graph: {
    nodes: GraphNode[];
    edges: GraphEdge[];
  };
}

const NODE_COLORS: Record<GraphNode["node_type"], { border: string; bg: string; badge: string }> = {
  CLAIM: { border: "#38bdf8", bg: "rgba(56, 189, 248, 0.12)", badge: "#38bdf8" },
  FLUFF: { border: "#facc15", bg: "rgba(250, 204, 21, 0.12)", badge: "#facc15" },
  EVIDENCE: { border: "#4ade80", bg: "rgba(74, 222, 128, 0.12)", badge: "#4ade80" },
  GAP: { border: "#f97316", bg: "rgba(249, 115, 22, 0.12)", badge: "#f97316" },
  CONTRADICTION: { border: "#ef4444", bg: "rgba(239, 68, 68, 0.16)", badge: "#f87171" },
};

const EDGE_COLORS: Record<string, string> = {
  SUPPORTED_BY: "#4ade80",
  MISSING_EVIDENCE: "#f97316",
  CONTRADICTS: "#ef4444",
};

/**
 * 2-Column Layered DAG Layout:
 * - Left column (x = 20): CLAIM / FLUFF
 * - Right column (x = 380): EVIDENCE / GAP / CONTRADICTION (aligned to parent Y without overlap)
 */
export function computeGraphLayout(
  nodes: GraphNode[],
  edges: GraphEdge[],
): { positions: Record<string, BoxPos>; svgWidth: number; svgHeight: number } {
  const ROW_GAP = 76;
  const TOP_PAD = 18;
  const LEFT_X = 20;
  const LEFT_W = 240;
  const RIGHT_X = 380;
  const RIGHT_W = 250;
  const BOX_H = 58;

  const leftNodes = nodes.filter((n) => n.node_type === "CLAIM" || n.node_type === "FLUFF");
  const rightNodes = nodes.filter((n) => n.node_type !== "CLAIM" && n.node_type !== "FLUFF");

  const positions: Record<string, BoxPos> = {};

  leftNodes.forEach((n, idx) => {
    positions[n.id] = {
      x: LEFT_X,
      y: TOP_PAD + idx * ROW_GAP,
      w: LEFT_W,
      h: BOX_H,
    };
  });

  let nextRightY = TOP_PAD;
  rightNodes.forEach((n) => {
    const incoming = edges.find((e) => e.target === n.id && positions[e.source]);
    const desiredY = incoming ? positions[incoming.source].y : nextRightY;
    const y = Math.max(desiredY, nextRightY);
    positions[n.id] = {
      x: RIGHT_X,
      y,
      w: RIGHT_W,
      h: BOX_H,
    };
    nextRightY = y + ROW_GAP;
  });

  const maxBottom = Object.values(positions).reduce((acc, p) => Math.max(acc, p.y + p.h), 120);
  return {
    positions,
    svgWidth: 650,
    svgHeight: maxBottom + 24,
  };
}

/** Build smooth horizontal S-curve (Cubic Bézier) between source right-edge and target left-edge. */
export function buildBezierPath(src: BoxPos, dst: BoxPos): string {
  const x1 = src.x + src.w;
  const y1 = src.y + src.h / 2;
  const x2 = dst.x;
  const y2 = dst.y + dst.h / 2;
  const midX = (x1 + x2) / 2;
  return `M ${x1} ${y1} C ${midX} ${y1}, ${midX} ${y2}, ${x2} ${y2}`;
}

/** Collect 1-hop neighborhood IDs around the selected node for focus highlighting. */
export function getConnectedNodeIds(selectedId: string | null, edges: GraphEdge[]): Set<string> | null {
  if (!selectedId) return null;
  const connected = new Set<string>([selectedId]);
  for (const e of edges) {
    if (e.source === selectedId) connected.add(e.target);
    if (e.target === selectedId) connected.add(e.source);
  }
  return connected;
}

export const ClaimEvidenceGraphView: React.FC<Props> = ({ graph }) => {
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(
    () => graph.nodes.find((n) => n.node_type === "CONTRADICTION")?.id ?? graph.nodes[0]?.id ?? null,
  );

  useEffect(() => {
    setSelectedNodeId(
      graph.nodes.find((n) => n.node_type === "CONTRADICTION")?.id ?? graph.nodes[0]?.id ?? null,
    );
  }, [graph.nodes]);

  const { positions, svgWidth, svgHeight } = useMemo(
    () => computeGraphLayout(graph.nodes, graph.edges),
    [graph.nodes, graph.edges],
  );

  const connectedIds = useMemo(
    () => getConnectedNodeIds(selectedNodeId, graph.edges),
    [selectedNodeId, graph.edges],
  );

  const selectedNode = graph.nodes.find((n) => n.id === selectedNodeId) || null;

  if (graph.nodes.length === 0) {
    return (
      <div style={{ fontSize: 13, color: "#94a3b8" }}>
        Chưa có đủ câu khẳng định hoặc dẫn chứng để dựng đồ thị.
      </div>
    );
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      <div style={{ fontSize: 12, color: "#94a3b8" }}>
        Bấm vào từng nút trên đồ thị để tô sáng nhánh liên quan và đối chiếu nguyên văn với <code>report.pdf</code>.
      </div>

      <div style={{ overflowX: "auto", background: "#020617", border: "1px solid #1e293b", borderRadius: 10, padding: 8 }}>
        <svg width={svgWidth} height={svgHeight} viewBox={`0 0 ${svgWidth} ${svgHeight}`} style={{ display: "block", margin: "0 auto" }}>
          <defs>
            <marker id="arrow-green" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
              <path d="M 0 1 L 7 4 L 0 7 z" fill="#4ade80" />
            </marker>
            <marker id="arrow-orange" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
              <path d="M 0 1 L 7 4 L 0 7 z" fill="#f97316" />
            </marker>
            <marker id="arrow-red" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
              <path d="M 0 1 L 7 4 L 0 7 z" fill="#ef4444" />
            </marker>
          </defs>

          {/* Render edges first so lines stay underneath node boxes */}
          {graph.edges.map((e, idx) => {
            const src = positions[e.source];
            const dst = positions[e.target];
            if (!src || !dst) return null;
            const color = EDGE_COLORS[e.relation] || "#64748b";
            const markerId =
              e.relation === "SUPPORTED_BY"
                ? "url(#arrow-green)"
                : e.relation === "CONTRADICTS"
                  ? "url(#arrow-red)"
                  : "url(#arrow-orange)";
            const isHighlighted = !selectedNodeId || e.source === selectedNodeId || e.target === selectedNodeId;
            return (
              <path
                key={`${e.source}-${e.target}-${idx}`}
                d={buildBezierPath(src, dst)}
                fill="none"
                stroke={color}
                strokeWidth={isHighlighted ? 2.2 : 1.5}
                strokeDasharray={e.relation === "MISSING_EVIDENCE" ? "5 4" : undefined}
                markerEnd={markerId}
                opacity={isHighlighted ? 0.92 : 0.2}
              />
            );
          })}

          {/* Render clickable node boxes */}
          {graph.nodes.map((n) => {
            const pos = positions[n.id];
            if (!pos) return null;
            const palette = NODE_COLORS[n.node_type];
            const isSelected = n.id === selectedNodeId;
            const isDimmed = connectedIds !== null && !connectedIds.has(n.id);
            const shortText = n.label.length > 34 ? `${n.label.slice(0, 34)}...` : n.label;

            return (
              <g
                key={n.id}
                onClick={() => setSelectedNodeId(isSelected ? null : n.id)}
                style={{ cursor: "pointer", transition: "opacity 0.15s ease" }}
                opacity={isDimmed ? 0.25 : 1}
              >
                <rect
                  x={pos.x}
                  y={pos.y}
                  width={pos.w}
                  height={pos.h}
                  rx={10}
                  fill={palette.bg}
                  stroke={palette.border}
                  strokeWidth={isSelected ? 2.6 : 1.3}
                />
                <text x={pos.x + 10} y={pos.y + 18} fontSize={10} fontWeight={700} fill={palette.badge}>
                  [{n.node_type}] {n.timestamp_sec !== undefined ? `• ${n.timestamp_sec}s` : ""}
                </text>
                <text x={pos.x + 10} y={pos.y + 39} fontSize={12} fill="#f8fafc">
                  {shortText}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      {/* Side-by-side comparison inspector */}
      {selectedNode && (
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
          <div style={{ background: "#1e293b", border: "1px solid #334155", borderRadius: 10, padding: 12 }}>
            <div style={{ fontSize: 11, fontWeight: 700, color: NODE_COLORS[selectedNode.node_type].badge, marginBottom: 6 }}>
              Câu bạn nói ({selectedNode.timestamp_sec ?? 0}s) — [{selectedNode.node_type}]
            </div>
            <div style={{ fontSize: 13, color: "#f8fafc", lineHeight: 1.5 }}>
              {selectedNode.full_text || selectedNode.label}
            </div>
          </div>

          <div style={{
            background: "#1e293b",
            border: `1px solid ${
              selectedNode.node_type === "CONTRADICTION"
                ? "#ef4444"
                : selectedNode.node_type === "EVIDENCE" && selectedNode.report_ref
                  ? "#4ade80"
                  : "#334155"
            }`,
            borderRadius: 10,
            padding: 12,
          }}>
            <div style={{ fontSize: 11, fontWeight: 700, color: "#94a3b8", marginBottom: 6 }}>
              Đối chiếu trong report.pdf
            </div>
            <div style={{ fontSize: 13, color: selectedNode.report_ref ? "#f8fafc" : "#64748b", lineHeight: 1.5 }}>
              {selectedNode.report_ref
                ? selectedNode.report_ref
                : "Nút này không gắn câu đối chiếu trực tiếp từ báo cáo."}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
