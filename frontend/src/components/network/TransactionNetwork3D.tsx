import React, { useMemo, useRef, useEffect } from 'react';
import * as THREE from 'three';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { OrbitControls, Line } from '@react-three/drei';
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib';
import { GraphNode, GraphEdge, EdgeStatus } from '../../utils/networkGraphBuilder';

interface TransactionNetwork3DProps {
  nodes: GraphNode[];
  edges: GraphEdge[];
  selectedNodeId: string | null;
  hoveredNodeId: string | null;
  selectedEdgeId?: string | null;
  hoveredEdgeId?: string | null;
  onSelectNode: (nodeId: string | null) => void;
  onHoverNode: (nodeId: string | null) => void;
  onSelectEdge?: (edgeId: string | null) => void;
  onHoverEdge?: (edgeId: string | null) => void;
  resetTrigger: number;
  zoomTrigger?: { seq: number; factor: number } | null;
  focusTarget?: { seq: number; position: [number, number, number] } | null;
  reducedMotion: boolean;
}

const EDGE_COLORS: Record<EdgeStatus, string> = {
  FRAUD: '#EF5350',
  HIGH_RISK: '#F97316',
  MEDIUM_RISK: '#F0A44B',
  GENUINE: '#22B8CF',
  UNSCORED: '#64748B',
};

export function getNodeVisualColor(node: GraphNode): string {
  switch (node.entityClassification) {
    case 'HIGH_RISK':
      return '#EF5350'; // Fraud red for entities meeting high-risk aggregation rule
    case 'FRAUD_ASSOCIATED':
      return '#F97316'; // Orange-red for mixed entities with isolated fraud links
    case 'RISK_ASSOCIATED':
      return '#F0A44B'; // Amber for medium-risk association (0 fraud)
    case 'UNSCORED':
      return '#64748B'; // Slate grey for unscored entities
    case 'GENUINE':
    default:
      return node.role === 'MERCHANT' || node.role === 'RECEIVER' ? '#22B8CF' : '#00BFA5';
  }
}

interface CameraControllerProps {
  resetTrigger: number;
  zoomTrigger?: { seq: number; factor: number } | null;
  focusTarget?: { seq: number; position: [number, number, number] } | null;
  controlsRef: React.RefObject<OrbitControlsImpl | null>;
}

const CameraController: React.FC<CameraControllerProps> = ({
  resetTrigger,
  zoomTrigger,
  focusTarget,
  controlsRef,
}) => {
  const { camera } = useThree();

  useEffect(() => {
    if (resetTrigger > 0) {
      camera.position.set(0, 6.2, 13.5);
      camera.lookAt(0, 0, 0);
      if (controlsRef.current) {
        controlsRef.current.target.set(0, 0, 0);
        controlsRef.current.update();
      }
    }
  }, [resetTrigger, camera, controlsRef]);

  useEffect(() => {
    if (!zoomTrigger || zoomTrigger.seq <= 0) return;
    const target = controlsRef.current
      ? controlsRef.current.target.clone()
      : new THREE.Vector3(0, 0, 0);
    const offset = camera.position.clone().sub(target);
    const currentDist = Math.max(offset.length(), 0.1);
    const nextDist = Math.max(4, Math.min(23, currentDist * zoomTrigger.factor));
    offset.setLength(nextDist);
    camera.position.copy(target).add(offset);
    if (controlsRef.current) {
      controlsRef.current.update();
    }
  }, [zoomTrigger, camera, controlsRef]);

  useEffect(() => {
    if (!focusTarget || focusTarget.seq <= 0) return;
    const [tx, ty, tz] = focusTarget.position;
    const targetVec = new THREE.Vector3(tx, ty, tz);
    camera.position.set(tx + 3.4, ty + 2.4, tz + 4.8);
    camera.lookAt(targetVec);
    if (controlsRef.current) {
      controlsRef.current.target.copy(targetVec);
      controlsRef.current.update();
    }
  }, [focusTarget, camera, controlsRef]);

  return null;
};

interface EdgeMeshProps {
  edge: GraphEdge;
  sourcePos: [number, number, number];
  targetPos: [number, number, number];
  isHighlighted: boolean;
  isSelected: boolean;
  isDimmed: boolean;
  reducedMotion: boolean;
  animatePulse: boolean;
  onSelect?: (id: string) => void;
  onHover?: (id: string | null) => void;
}

const DirectedEdge: React.FC<EdgeMeshProps> = ({
  edge,
  sourcePos,
  targetPos,
  isHighlighted,
  isSelected,
  isDimmed,
  reducedMotion,
  animatePulse,
  onSelect,
  onHover,
}) => {
  const pulseRef = useRef<THREE.Mesh>(null);
  const progressRef = useRef<number>((edge.parallelIndex * 0.23 + (edge.id.charCodeAt(0) % 7) * 0.11) % 1);

  const color = EDGE_COLORS[edge.edgeStatus];
  const opacity = isSelected ? 1 : isDimmed ? 0.12 : isHighlighted ? 0.95 : edge.edgeStatus === 'UNSCORED' ? 0.35 : 0.58;

  // Fan out parallel edges between the same (source, target) pair so genuine & fraud paths stay distinct
  const { points, curve, arrowPos, arrowQuat } = useMemo(() => {
    const start = new THREE.Vector3(...sourcePos);
    const end = new THREE.Vector3(...targetPos);
    const dir = new THREE.Vector3().subVectors(end, start);
    const len = Math.max(dir.length(), 0.01);

    const mid = new THREE.Vector3().addVectors(start, end).multiplyScalar(0.5);
    const spreadIdx = edge.parallelIndex - (edge.parallelCount - 1) / 2;
    const clampedSpread = Math.max(-4, Math.min(4, spreadIdx));

    // Lateral perpendicular vector in XZ plane for horizontal fan-out
    const up = new THREE.Vector3(0, 1, 0);
    const perp = new THREE.Vector3().crossVectors(dir, up);
    if (perp.lengthSq() < 0.001) perp.set(1, 0, 0);
    perp.normalize();

    mid.y += Math.min(1.5, len * 0.16) + Math.abs(clampedSpread) * 0.18;
    mid.addScaledVector(perp, clampedSpread * 0.42);

    const qCurve = new THREE.QuadraticBezierCurve3(start, mid, end);
    const pts = qCurve.getPoints(16).map((v) => [v.x, v.y, v.z] as [number, number, number]);

    const aPos = qCurve.getPoint(0.82);
    const tangent = qCurve.getTangent(0.82).normalize();
    const quat = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), tangent);

    return { points: pts, curve: qCurve, arrowPos: aPos, arrowQuat: quat };
  }, [sourcePos, targetPos, edge.parallelIndex, edge.parallelCount]);

  useFrame((_, delta) => {
    if (!pulseRef.current || reducedMotion || !animatePulse || isDimmed) return;
    if (edge.edgeStatus === 'UNSCORED' && !isSelected) return;
    const speed = isSelected || edge.edgeStatus === 'FRAUD' ? 0.42 : 0.24;
    progressRef.current = (progressRef.current + delta * speed) % 1;
    const pt = curve.getPoint(progressRef.current);
    pulseRef.current.position.copy(pt);
  });

  return (
    <group>
      <Line
        points={points}
        color={isSelected ? '#EAF0F5' : color}
        lineWidth={isSelected ? 3.2 : isHighlighted ? 2.1 : edge.edgeStatus === 'FRAUD' ? 1.5 : 1.0}
        transparent
        opacity={opacity}
      />

      {/* Wide invisible hit tube so directed edges can be hovered/clicked reliably in 3D */}
      <mesh
        onClick={(e) => {
          e.stopPropagation();
          onSelect?.(edge.id);
        }}
        onPointerOver={(e) => {
          e.stopPropagation();
          document.body.style.cursor = 'pointer';
          onHover?.(edge.id);
        }}
        onPointerOut={(e) => {
          e.stopPropagation();
          document.body.style.cursor = 'auto';
          onHover?.(null);
        }}
      >
        <tubeGeometry args={[curve, 16, 0.14, 6, false]} />
        <meshBasicMaterial transparent opacity={0} depthWrite={false} />
      </mesh>

      {!isDimmed && (
        <mesh
          position={arrowPos}
          quaternion={arrowQuat}
          onClick={(e) => {
            e.stopPropagation();
            onSelect?.(edge.id);
          }}
        >
          <coneGeometry args={[isSelected ? 0.11 : 0.085, isSelected ? 0.28 : 0.22, 6]} />
          <meshBasicMaterial color={isSelected ? '#EAF0F5' : color} transparent opacity={Math.min(1, opacity + 0.2)} />
        </mesh>
      )}

      {!reducedMotion && animatePulse && !isDimmed && (edge.edgeStatus !== 'UNSCORED' || isSelected) && (
        <mesh ref={pulseRef} position={sourcePos}>
          <sphereGeometry args={[isSelected ? 0.095 : edge.edgeStatus === 'FRAUD' ? 0.08 : 0.055, 8, 8]} />
          <meshBasicMaterial color={isSelected ? '#EAF0F5' : color} />
        </mesh>
      )}
    </group>
  );
};

interface NodeMeshProps {
  node: GraphNode;
  isSelected: boolean;
  isNeighbor: boolean;
  isDimmed: boolean;
  isHovered: boolean;
  reducedMotion: boolean;
  onSelect: (id: string) => void;
  onHover: (id: string | null) => void;
}

const NetworkNodeMesh: React.FC<NodeMeshProps> = ({
  node,
  isSelected,
  isNeighbor,
  isDimmed,
  isHovered,
  reducedMotion,
  onSelect,
  onHover,
}) => {
  const ringRef = useRef<THREE.Mesh>(null);
  const color = getNodeVisualColor(node);
  const isElevated =
    node.entityClassification === 'HIGH_RISK' || node.entityClassification === 'FRAUD_ASSOCIATED';
  const baseScale = isSelected ? 0.44 : isHovered ? 0.38 : isElevated ? 0.34 : 0.27;
  const opacity = isDimmed ? 0.2 : 1.0;

  useFrame((state) => {
    if (ringRef.current && !reducedMotion && (isElevated || isSelected)) {
      const t = state.clock.getElapsedTime();
      const s = 1 + Math.sin(t * 2.6) * 0.12;
      ringRef.current.scale.set(s, s, s);
    }
  });

  return (
    <group position={node.position}>
      <mesh
        onClick={(e) => {
          e.stopPropagation();
          onSelect(node.id);
        }}
        onPointerOver={(e) => {
          e.stopPropagation();
          document.body.style.cursor = 'pointer';
          onHover(node.id);
        }}
        onPointerOut={(e) => {
          e.stopPropagation();
          document.body.style.cursor = 'auto';
          onHover(null);
        }}
      >
        {node.role === 'MERCHANT' ? (
          <boxGeometry args={[baseScale * 1.45, baseScale * 1.45, baseScale * 1.45]} />
        ) : node.role === 'MULE_SUSPECT' ? (
          <octahedronGeometry args={[baseScale * 1.15, 0]} />
        ) : (
          <sphereGeometry args={[baseScale, 20, 20]} />
        )}
        <meshStandardMaterial
          color={color}
          emissive={color}
          emissiveIntensity={isSelected ? 0.72 : isElevated ? 0.4 : 0.18}
          roughness={0.35}
          metalness={0.25}
          transparent
          opacity={opacity}
        />
      </mesh>

      {(isSelected || isElevated || isNeighbor) && !isDimmed && (
        <mesh ref={ringRef} rotation={[-Math.PI / 2, 0, 0]}>
          <ringGeometry args={[baseScale * 1.45, baseScale * 1.68, 28]} />
          <meshBasicMaterial
            color={isSelected ? '#EAF0F5' : color}
            side={THREE.DoubleSide}
            transparent
            opacity={isSelected ? 0.9 : 0.5}
          />
        </mesh>
      )}
    </group>
  );
};

const RadarFloorGrid: React.FC = () => {
  const meshRef = useRef<THREE.InstancedMesh>(null);
  const count = 36;

  useEffect(() => {
    if (!meshRef.current) return;
    const dummy = new THREE.Object3D();
    for (let i = 0; i < count; i++) {
      const angle = (i / count) * Math.PI * 2;
      const r = 8.6;
      dummy.position.set(Math.cos(angle) * r, -4.3, Math.sin(angle) * r);
      dummy.updateMatrix();
      meshRef.current.setMatrixAt(i, dummy.matrix);
    }
    meshRef.current.instanceMatrix.needsUpdate = true;
  }, []);

  return (
    <group>
      <gridHelper args={[18, 18, '#243C52', '#102438']} position={[0, -4.35, 0]} />
      <instancedMesh ref={meshRef} args={[undefined, undefined, count]}>
        <sphereGeometry args={[0.04, 6, 6]} />
        <meshBasicMaterial color="#00BFA5" transparent opacity={0.45} />
      </instancedMesh>
    </group>
  );
};

export const TransactionNetwork3D: React.FC<TransactionNetwork3DProps> = ({
  nodes,
  edges,
  selectedNodeId,
  hoveredNodeId,
  selectedEdgeId = null,
  hoveredEdgeId = null,
  onSelectNode,
  onHoverNode,
  onSelectEdge,
  onHoverEdge,
  resetTrigger,
  zoomTrigger,
  focusTarget,
  reducedMotion,
}) => {
  const controlsRef = useRef<OrbitControlsImpl | null>(null);

  const nodePosMap = useMemo(() => {
    const m = new Map<string, [number, number, number]>();
    nodes.forEach((n) => m.set(n.id, n.position));
    return m;
  }, [nodes]);

  const activeEdge = useMemo(() => {
    const eid = selectedEdgeId || hoveredEdgeId;
    if (!eid) return null;
    return edges.find((e) => e.id === eid) || null;
  }, [selectedEdgeId, hoveredEdgeId, edges]);

  const connectedNodeIds = useMemo(() => {
    const activeId = selectedNodeId || hoveredNodeId;
    if (activeId) {
      const set = new Set<string>([activeId]);
      edges.forEach((e) => {
        if (e.source === activeId) set.add(e.target);
        if (e.target === activeId) set.add(e.source);
      });
      return set;
    }
    if (activeEdge) {
      return new Set<string>([activeEdge.source, activeEdge.target]);
    }
    return null;
  }, [selectedNodeId, hoveredNodeId, activeEdge, edges]);

  return (
    <Canvas
      dpr={[1, 1.75]}
      camera={{ position: [0, 6.2, 13.5], fov: 46, near: 0.1, far: 100 }}
      onPointerMissed={() => {
        onSelectNode(null);
        onSelectEdge?.(null);
      }}
      gl={{ antialias: true, powerPreference: 'high-performance' }}
    >
      <color attach="background" args={['#071321']} />
      <fog attach="fog" args={['#071321', 16, 32]} />

      <ambientLight intensity={0.65} />
      <pointLight position={[10, 12, 10]} intensity={1.1} color="#22B8CF" />
      <pointLight position={[-10, -6, -10]} intensity={0.6} color="#00BFA5" />

      <RadarFloorGrid />

      {/* Transaction-level colored edges (capped animated pulses at 40) */}
      {edges.map((edge, idx) => {
        const sPos = nodePosMap.get(edge.source);
        const tPos = nodePosMap.get(edge.target);
        if (!sPos || !tPos) return null;
        const activeId = selectedNodeId || hoveredNodeId;
        const edgeSelected = selectedEdgeId === edge.id;
        const edgeHovered = hoveredEdgeId === edge.id;
        const isHighlighted = activeId
          ? edge.source === activeId || edge.target === activeId
          : edgeSelected || edgeHovered;
        const isDimmed = activeId
          ? !isHighlighted
          : Boolean(selectedEdgeId && selectedEdgeId !== edge.id);

        return (
          <DirectedEdge
            key={edge.id}
            edge={edge}
            sourcePos={sPos}
            targetPos={tPos}
            isHighlighted={isHighlighted}
            isSelected={edgeSelected}
            isDimmed={isDimmed}
            reducedMotion={reducedMotion}
            animatePulse={idx < 40}
            onSelect={(id) => onSelectEdge?.(selectedEdgeId === id ? null : id)}
            onHover={onHoverEdge}
          />
        );
      })}

      {/* Entity-level colored nodes */}
      {nodes.map((node) => {
        const isSelected = selectedNodeId === node.id;
        const isHovered = hoveredNodeId === node.id;
        const isNeighbor = connectedNodeIds ? connectedNodeIds.has(node.id) : false;
        const isDimmed = connectedNodeIds ? !isNeighbor : false;

        return (
          <NetworkNodeMesh
            key={node.id}
            node={node}
            isSelected={isSelected}
            isNeighbor={isNeighbor}
            isDimmed={isDimmed}
            isHovered={isHovered}
            reducedMotion={reducedMotion}
            onSelect={(id) => onSelectNode(selectedNodeId === id ? null : id)}
            onHover={onHoverNode}
          />
        );
      })}

      <OrbitControls
        ref={controlsRef}
        enableDamping
        dampingFactor={0.07}
        minDistance={4}
        maxDistance={23}
        maxPolarAngle={Math.PI * 0.82}
        autoRotate={!reducedMotion && !selectedNodeId && !hoveredNodeId && !selectedEdgeId && !hoveredEdgeId}
        autoRotateSpeed={0.35}
      />

      <CameraController
        resetTrigger={resetTrigger}
        zoomTrigger={zoomTrigger}
        focusTarget={focusTarget}
        controlsRef={controlsRef}
      />
    </Canvas>
  );
};

export default TransactionNetwork3D;
