import React, { useRef, useState } from 'react';
import * as THREE from 'three';
import { Canvas, useFrame } from '@react-three/fiber';
import { RoundedBox, Text, OrbitControls } from '@react-three/drei';

interface PaymentCard3DProps {
  bankLabel: string;
  railLabel: string;
  vpaHandle: string;
  instrumentType: 'RuPay Credit on UPI' | 'UPI Bank Account' | 'UPI AutoPay Mandate';
}

const CardMesh: React.FC<PaymentCard3DProps> = ({
  bankLabel,
  railLabel,
  vpaHandle,
  instrumentType,
}) => {
  const groupRef = useRef<THREE.Group>(null);
  const [hovered, setHovered] = useState(false);

  useFrame((state) => {
    if (!groupRef.current) return;
    const t = state.clock.getElapsedTime();
    if (!hovered) {
      groupRef.current.rotation.y = Math.sin(t * 0.6) * 0.22;
      groupRef.current.rotation.x = Math.cos(t * 0.4) * 0.08;
    }
  });

  const accentColor =
    instrumentType === 'RuPay Credit on UPI'
      ? '#F0A44B'
      : instrumentType === 'UPI AutoPay Mandate'
      ? '#22B8CF'
      : '#00BFA5';

  return (
    <group
      ref={groupRef}
      onPointerOver={() => setHovered(true)}
      onPointerOut={() => setHovered(false)}
    >
      {/* Card Body */}
      <RoundedBox args={[3.6, 2.2, 0.08]} radius={0.12} smoothness={4}>
        <meshStandardMaterial
          color="#102438"
          metalness={0.55}
          roughness={0.3}
        />
      </RoundedBox>

      {/* Border / Accent Trim */}
      <mesh position={[0, 1.05, 0.045]}>
        <planeGeometry args={[3.4, 0.04]} />
        <meshBasicMaterial color={accentColor} />
      </mesh>

      {/* EMV Simulated Chip */}
      <RoundedBox args={[0.45, 0.34, 0.02]} radius={0.04} position={[-1.2, 0.22, 0.045]}>
        <meshStandardMaterial color="#B28A58" metalness={0.8} roughness={0.25} />
      </RoundedBox>

      {/* Front Labels */}
      <Text
        position={[-1.55, 0.78, 0.05]}
        anchorX="left"
        fontSize={0.14}
        color="#EAF0F5"
      >
        {bankLabel}
      </Text>

      <Text
        position={[1.55, 0.78, 0.05]}
        anchorX="right"
        fontSize={0.11}
        color={accentColor}
      >
        ILLUSTRATIVE ONLY
      </Text>

      <Text
        position={[-1.55, -0.18, 0.05]}
        anchorX="left"
        fontSize={0.13}
        color="#8FA3B8"
      >
        VPA: {vpaHandle}
      </Text>

      <Text
        position={[-1.55, -0.46, 0.05]}
        anchorX="left"
        fontSize={0.16}
        color="#EAF0F5"
      >
        •••• •••• •••• TOKENIZED
      </Text>

      <Text
        position={[-1.55, -0.82, 0.05]}
        anchorX="left"
        fontSize={0.1}
        color="#8FA3B8"
      >
        {instrumentType.toUpperCase()}
      </Text>

      <Text
        position={[1.55, -0.82, 0.05]}
        anchorX="right"
        fontSize={0.13}
        color={accentColor}
      >
        {railLabel}
      </Text>
    </group>
  );
};

export const PaymentCard3D: React.FC<PaymentCard3DProps> = (props) => {
  const [webglOk] = useState<boolean>(() => {
    try {
      const c = document.createElement('canvas');
      return !!(window.WebGLRenderingContext && (c.getContext('webgl') || c.getContext('webgl2')));
    } catch {
      return false;
    }
  });

  if (!webglOk) {
    return (
      <div className="rounded-lg p-6 bg-gradient-to-br from-[#142B40] via-[#0B1B2B] to-[#071321] border border-[#243C52] font-mono space-y-4">
        <div className="flex items-center justify-between">
          <span className="text-xs font-bold text-[#EAF0F5]">{props.bankLabel}</span>
          <span className="px-2 py-0.5 rounded-xs bg-[#F0A44B]/20 border border-[#F0A44B]/40 text-[9px] text-[#F0A44B]">
            ILLUSTRATIVE SAMPLE
          </span>
        </div>
        <div className="text-sm text-[#EAF0F5] tracking-widest">•••• •••• •••• TOKENIZED</div>
        <div className="flex justify-between text-[10px] text-[#8FA3B8]">
          <span>{props.vpaHandle}</span>
          <span className="text-[#00BFA5]">{props.railLabel}</span>
        </div>
      </div>
    );
  }

  return (
    <div className="relative h-56 w-full rounded-sm border border-[#243C52] bg-[#071321] overflow-hidden">
      <div className="pointer-events-none absolute top-2 right-2 z-10 px-2 py-0.5 rounded-xs bg-[#F0A44B]/15 border border-[#F0A44B]/40 font-mono text-[9px] font-bold text-[#F0A44B]">
        3D ILLUSTRATIVE TOKEN — NO REAL CREDENTIALS
      </div>
      <Canvas camera={{ position: [0, 0, 4.1], fov: 42 }}>
        <color attach="background" args={['#071321']} />
        <ambientLight intensity={0.85} />
        <directionalLight position={[4, 5, 5]} intensity={1.2} color="#EAF0F5" />
        <pointLight position={[-4, -3, 3]} intensity={0.7} color="#00BFA5" />
        <CardMesh {...props} />
        <OrbitControls enableZoom={false} enablePan={false} />
      </Canvas>
    </div>
  );
};

export default PaymentCard3D;
