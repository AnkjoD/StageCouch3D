import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { OutputPass } from "three/examples/jsm/postprocessing/OutputPass.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/examples/jsm/postprocessing/UnrealBloomPass.js";
import { VRM, VRMLoaderPlugin } from "@pixiv/three-vrm";
import type { AudienceState, SessionMode } from "../types";

interface Props {
  mode: SessionMode;
  audienceState: AudienceState;
  engagement: number;
  slideImageUrl: string | null;
  speakingJudgeIndex: number | null;
  mouthOpenValue: number; // 0..1 driven by WebAudio Analyser
  vrmFile: File | null;
  onPopoutSlide?: () => void;
}

type CameraPreset = "overview" | "jury" | "screen";

interface ProceduralAvatar {
  root: THREE.Group;
  head: THREE.Group;
  mouth: THREE.Mesh;
  leftArm: THREE.Group;
  rightArm: THREE.Group;
  baseY: number;
}

function createBusinessAvatar(shirtColor: number, suitColor: number, hairColor: number, hasGlasses = true): ProceduralAvatar {
  const root = new THREE.Group();

  const suitMat = new THREE.MeshStandardMaterial({ color: suitColor, roughness: 0.55, metalness: 0.15 });
  const shirtMat = new THREE.MeshStandardMaterial({ color: shirtColor, roughness: 0.45 });
  const skinMat = new THREE.MeshStandardMaterial({ color: 0xf1c27d, roughness: 0.5 });
  const hairMat = new THREE.MeshStandardMaterial({ color: hairColor, roughness: 0.65 });
  const darkMat = new THREE.MeshStandardMaterial({ color: 0x0b090e, roughness: 0.35 });
  const goldTrimMat = new THREE.MeshStandardMaterial({ color: 0xe8c472, roughness: 0.25, metalness: 0.85 });

  // Torso (Suit)
  const torso = new THREE.Mesh(new THREE.BoxGeometry(0.54, 0.65, 0.28), suitMat);
  torso.position.y = 0.85;
  torso.castShadow = true;
  root.add(torso);

  // Shirt V-neck
  const shirt = new THREE.Mesh(new THREE.BoxGeometry(0.2, 0.3, 0.29), shirtMat);
  shirt.position.set(0, 1.0, 0.01);
  root.add(shirt);

  // Gold lapel pin
  const pin = new THREE.Mesh(new THREE.SphereGeometry(0.018, 10, 10), goldTrimMat);
  pin.position.set(-0.14, 1.04, 0.145);
  root.add(pin);

  // Head Group
  const head = new THREE.Group();
  head.position.set(0, 1.38, 0);

  const cranium = new THREE.Mesh(new THREE.SphereGeometry(0.21, 24, 24), skinMat);
  cranium.castShadow = true;
  head.add(cranium);

  // Hair cap
  const hair = new THREE.Mesh(new THREE.SphereGeometry(0.22, 18, 18, 0, Math.PI * 2, 0, Math.PI * 0.55), hairMat);
  hair.position.y = 0.03;
  hair.rotation.x = -0.18;
  head.add(hair);

  // Eyes
  const eyeGeo = new THREE.SphereGeometry(0.024, 10, 10);
  const leftEye = new THREE.Mesh(eyeGeo, darkMat);
  leftEye.position.set(-0.075, 0.03, 0.185);
  const rightEye = new THREE.Mesh(eyeGeo, darkMat);
  rightEye.position.set(0.075, 0.03, 0.185);
  head.add(leftEye, rightEye);

  if (hasGlasses) {
    const rimGeo = new THREE.TorusGeometry(0.042, 0.006, 8, 16);
    const lRim = new THREE.Mesh(rimGeo, goldTrimMat);
    lRim.position.set(-0.075, 0.03, 0.195);
    const rRim = new THREE.Mesh(rimGeo, goldTrimMat);
    rRim.position.set(0.075, 0.03, 0.195);
    head.add(lRim, rRim);
  }

  // Mouth (animated for lip-sync)
  const mouth = new THREE.Mesh(
    new THREE.BoxGeometry(0.075, 0.022, 0.025),
    new THREE.MeshStandardMaterial({ color: 0x7f1d1d })
  );
  mouth.position.set(0, -0.075, 0.192);
  head.add(mouth);

  root.add(head);

  // Arms
  const leftArm = new THREE.Group();
  leftArm.position.set(-0.34, 1.12, 0);
  const lMesh = new THREE.Mesh(new THREE.BoxGeometry(0.13, 0.48, 0.13), suitMat);
  lMesh.position.y = -0.22;
  leftArm.add(lMesh);

  const rightArm = new THREE.Group();
  rightArm.position.set(0.34, 1.12, 0);
  const rMesh = new THREE.Mesh(new THREE.BoxGeometry(0.13, 0.48, 0.13), suitMat);
  rMesh.position.y = -0.22;
  rightArm.add(rMesh);

  root.add(leftArm, rightArm);

  return { root, head, mouth, leftArm, rightArm, baseY: 0 };
}

export const Stage3DCanvas: React.FC<Props> = ({
  mode,
  audienceState,
  engagement,
  slideImageUrl,
  speakingJudgeIndex,
  mouthOpenValue,
  vrmFile,
  onPopoutSlide,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [camPreset, setCamPreset] = useState<CameraPreset>("overview");
  const pointerRef = useRef({ x: 0, y: 0 });
  const stateRef = useRef({ mode, audienceState, engagement, speakingJudgeIndex, mouthOpenValue, camPreset });
  stateRef.current = { mode, audienceState, engagement, speakingJudgeIndex, mouthOpenValue, camPreset };

  const screenMeshRef = useRef<THREE.Mesh | null>(null);
  const vrmRef = useRef<VRM | null>(null);
  const leadJudgeGroupRef = useRef<THREE.Group | null>(null);
  const judgesRef = useRef<ProceduralAvatar[]>([]);

  // Update 3D Projector Slide Texture
  useEffect(() => {
    const mesh = screenMeshRef.current;
    if (!mesh) return;
    const mat = mesh.material as THREE.MeshStandardMaterial;
    if (!slideImageUrl) {
      mat.map = null;
      mat.color.setHex(0x16121c);
      mat.needsUpdate = true;
      return;
    }
    const loader = new THREE.TextureLoader();
    loader.load(slideImageUrl, (tex) => {
      tex.colorSpace = THREE.SRGBColorSpace;
      mat.map = tex;
      mat.color.setHex(0xffffff);
      mat.needsUpdate = true;
    });
  }, [slideImageUrl]);

  // Load user-uploaded .VRM (VRoid Studio) Avatar onto Lead Judge slot
  useEffect(() => {
    if (!vrmFile || !leadJudgeGroupRef.current) return;
    const url = URL.createObjectURL(vrmFile);
    const loader = new GLTFLoader();
    loader.register((parser) => new VRMLoaderPlugin(parser));
    loader.load(
      url,
      (gltf) => {
        const vrm = gltf.userData.vrm as VRM | undefined;
        if (!vrm || !leadJudgeGroupRef.current) return;
        if (judgesRef.current[0]) {
          judgesRef.current[0].root.visible = false;
        }
        if (vrmRef.current) {
          leadJudgeGroupRef.current.remove(vrmRef.current.scene);
        }
        vrm.scene.position.set(0, 0, 0);
        vrm.scene.rotation.y = Math.PI;
        leadJudgeGroupRef.current.add(vrm.scene);
        vrmRef.current = vrm;
        URL.revokeObjectURL(url);
      },
      undefined,
      () => URL.revokeObjectURL(url)
    );
  }, [vrmFile]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x06040c);
    scene.fog = new THREE.FogExp2(0x06040c, 0.04);

    const w = container.clientWidth || 1280;
    const h = Math.max(container.clientHeight, 1);
    const camera = new THREE.PerspectiveCamera(46, w / h, 0.1, 60);
    camera.position.set(0, 2.35, 5.1);
    camera.lookAt(0, 1.35, -1.6);

    const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    renderer.setSize(w, h);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.shadowMap.enabled = true;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;
    container.appendChild(renderer.domElement);

    const composer = new EffectComposer(renderer);
    composer.addPass(new RenderPass(scene, camera));
    const bloomPass = new UnrealBloomPass(new THREE.Vector2(w, h), 0.38, 0.5, 0.76);
    composer.addPass(bloomPass);
    composer.addPass(new OutputPass());

    // Ave Mujica Gothic Theater Lighting
    const ambient = new THREE.AmbientLight(0xd8ccf8, 0.45);
    scene.add(ambient);

    const spot = new THREE.SpotLight(0xf3ebff, 56, 24, Math.PI / 3.4, 0.45, 1.1);
    spot.position.set(0, 6.8, 3.2);
    spot.castShadow = true;
    scene.add(spot);

    const violetRim = new THREE.DirectionalLight(0xa855f7, 1.35);
    violetRim.position.set(-4.5, 4.2, -4.5);
    scene.add(violetRim);

    const crimsonFill = new THREE.PointLight(0xe11d48, 9.0, 15);
    crimsonFill.position.set(4.2, 2.5, -2.5);
    scene.add(crimsonFill);

    // Polished Obsidian Stage Floor + 3 Concentric Violet-Silver Rings
    const floor = new THREE.Mesh(
      new THREE.PlaneGeometry(28, 28),
      new THREE.MeshPhysicalMaterial({
        color: 0x07050c,
        roughness: 0.16,
        metalness: 0.45,
        clearcoat: 0.9,
        clearcoatRoughness: 0.1,
      })
    );
    floor.rotation.x = -Math.PI / 2;
    floor.receiveShadow = true;
    scene.add(floor);

    const brassRingMat = new THREE.MeshStandardMaterial({
      color: 0xc4b5fd,
      emissive: 0x7e22ce,
      emissiveIntensity: 0.55,
      roughness: 0.22,
      metalness: 0.9,
    });
    [2.3, 3.5, 4.9].forEach((radius) => {
      const ring = new THREE.Mesh(new THREE.RingGeometry(radius - 0.025, radius, 64), brassRingMat);
      ring.rotation.x = -Math.PI / 2;
      ring.position.set(0.3, 0.004, -1.8);
      scene.add(ring);
    });

    // Back Wall & Crimson Velvet Theater Curtains + Gold Columns
    const backWall = new THREE.Mesh(
      new THREE.PlaneGeometry(26, 9),
      new THREE.MeshStandardMaterial({ color: 0x0b090e, roughness: 0.85 })
    );
    backWall.position.set(0, 4.5, -5.8);
    scene.add(backWall);

    const curtainMat = new THREE.MeshStandardMaterial({ color: 0x3b0a14, roughness: 0.78 });
    const colMat = new THREE.MeshStandardMaterial({ color: 0x1a1510, roughness: 0.35, metalness: 0.65 });
    [-4.9, 5.1].forEach((xPos) => {
      for (let i = 0; i < 3; i++) {
        const fold = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.36, 7.2, 14), curtainMat);
        fold.position.set(xPos + (xPos < 0 ? i * 0.42 : -i * 0.42), 3.6, -4.7 - i * 0.15);
        scene.add(fold);
      }
      const col = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.22, 7.0, 16), colMat);
      col.position.set(xPos + (xPos < 0 ? 1.15 : -1.15), 3.5, -4.3);
      scene.add(col);
      const cap = new THREE.Mesh(new THREE.CylinderGeometry(0.25, 0.2, 0.18, 16), brassRingMat);
      cap.position.set(col.position.x, 0.1, col.position.z);
      scene.add(cap);
    });

    // 3 Volumetric Spotlight Cones
    const beamMat = new THREE.MeshBasicMaterial({
      color: 0xc4b5fd,
      transparent: true,
      opacity: 0.065,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const beamPositions = [
      { x: 0.6, z: -1.8, r: 1.5 },
      { x: -2.4, z: -4.1, r: 1.9 },
      { x: 2.1, z: -2.0, r: 1.2 },
    ];
    const beams: THREE.Mesh[] = [];
    beamPositions.forEach((bp) => {
      const cone = new THREE.Mesh(new THREE.ConeGeometry(bp.r, 6.8, 24, 1, true), beamMat.clone());
      cone.position.set(bp.x, 3.4, bp.z);
      scene.add(cone);
      beams.push(cone);
    });

    // Floating 3D Golden Dust / Bokeh Particles
    const particleCount = 180;
    const pPositions = new Float32Array(particleCount * 3);
    for (let i = 0; i < particleCount; i++) {
      pPositions[i * 3] = (Math.random() - 0.5) * 12.0;
      pPositions[i * 3 + 1] = Math.random() * 5.2 + 0.2;
      pPositions[i * 3 + 2] = (Math.random() - 0.5) * 9.0 - 1.5;
    }
    const pGeo = new THREE.BufferGeometry();
    pGeo.setAttribute("position", new THREE.BufferAttribute(pPositions, 3));
    const pMat = new THREE.PointsMaterial({
      color: 0xe2d9f3,
      size: 0.045,
      transparent: true,
      opacity: 0.65,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const particles = new THREE.Points(pGeo, pMat);
    scene.add(particles);

    // Floating Brass-Framed 3D Holographic Projector Screen
    const screenGroup = new THREE.Group();
    screenGroup.position.set(-2.35, 2.55, -4.25);
    screenGroup.rotation.y = 0.28;
    const screenFrame = new THREE.Mesh(new THREE.BoxGeometry(4.32, 2.48, 0.08), brassRingMat);
    screenGroup.add(screenFrame);

    const screenMesh = new THREE.Mesh(
      new THREE.PlaneGeometry(4.14, 2.3),
      new THREE.MeshStandardMaterial({ color: 0x16121c, roughness: 0.35, emissive: 0x0c0910, emissiveIntensity: 0.35 })
    );
    screenMesh.position.z = 0.05;
    screenGroup.add(screenMesh);
    scene.add(screenGroup);
    screenMeshRef.current = screenMesh;

    // Walnut & Brass Jury Desk
    const desk = new THREE.Mesh(
      new THREE.BoxGeometry(5.6, 0.78, 1.0),
      new THREE.MeshStandardMaterial({ color: 0x2a1408, roughness: 0.42, metalness: 0.15 })
    );
    desk.position.set(0.6, 0.39, -1.6);
    desk.castShadow = true;
    desk.receiveShadow = true;
    scene.add(desk);

    const deskGlowMat = new THREE.MeshStandardMaterial({
      color: 0xf43f5e,
      emissive: 0xe11d48,
      emissiveIntensity: 0.85,
    });
    const deskStrip = new THREE.Mesh(new THREE.BoxGeometry(5.5, 0.04, 0.04), deskGlowMat);
    deskStrip.position.set(0.6, 0.76, -1.09);
    scene.add(deskStrip);

    // 3 Judges
    const judgeConfigs = [
      { x: 0.6, shirt: 0xfaf6ee, suit: 0x141118, hair: 0x1e1b4b, glasses: true },
      { x: -0.9, shirt: 0xfef3c7, suit: 0x1c1722, hair: 0x451a03, glasses: true },
      { x: 2.1, shirt: 0xfaf6ee, suit: 0x0f0d12, hair: 0x09090b, glasses: false },
    ];
    const judges: ProceduralAvatar[] = [];
    const leadGroup = new THREE.Group();
    leadGroup.position.set(judgeConfigs[0].x, 0, -2.25);
    scene.add(leadGroup);
    leadJudgeGroupRef.current = leadGroup;

    judgeConfigs.forEach((cfg, idx) => {
      const av = createBusinessAvatar(cfg.shirt, cfg.suit, cfg.hair, cfg.glasses);
      if (idx === 0) {
        av.root.position.set(0, 0, 0);
        leadGroup.add(av.root);
      } else {
        av.root.position.set(cfg.x, 0, -2.25);
        scene.add(av.root);
      }
      judges.push(av);
    });
    judgesRef.current = judges;

    // 10 Audience Members in tiered rows behind desk
    const audienceGroup = new THREE.Group();
    const audienceAvatars: ProceduralAvatar[] = [];
    for (let row = 0; row < 2; row++) {
      for (let col = 0; col < 5; col++) {
        const av = createBusinessAvatar(0xe5e7eb, row === 0 ? 0x1c1917 : 0x0f0d12, 0x18181b, col % 2 === 0);
        av.root.position.set(-2.0 + col * 1.25, row * 0.24, -3.45 - row * 0.95);
        audienceGroup.add(av.root);
        audienceAvatars.push(av);
      }
    }
    scene.add(audienceGroup);

    const handlePointerMove = (ev: PointerEvent) => {
      const rect = container.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      pointerRef.current.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
      pointerRef.current.y = ((ev.clientY - rect.top) / rect.height) * 2 - 1;
    };
    container.addEventListener("pointermove", handlePointerMove);

    const clock = new THREE.Clock();
    let rafId = 0;

    const animate = () => {
      rafId = requestAnimationFrame(animate);
      const t = clock.getElapsedTime();
      const dt = clock.getDelta();
      const {
        mode: curMode,
        audienceState: curState,
        engagement: curEng,
        speakingJudgeIndex: spkIdx,
        mouthOpenValue: mouthVal,
        camPreset: preset,
      } = stateRef.current;

      // Mode visibility
      const is1v1 = curMode === "interview_1v1";
      audienceGroup.visible = !is1v1;
      if (judges[1]) judges[1].root.visible = !is1v1;
      if (judges[2]) judges[2].root.visible = !is1v1;

      // Engagement-reactive spotlight & desk accent
      const accentHex = curEng >= 0.72 ? 0xe8c472 : curEng >= 0.5 ? 0xfbbf24 : 0xfb7185;
      deskGlowMat.emissive.setHex(accentHex);
      beams.forEach((b, i) => {
        const m = b.material as THREE.MeshBasicMaterial;
        m.color.setHex(accentHex);
        m.opacity = 0.055 + Math.sin(t * 1.2 + i) * 0.012;
      });

      // Subtle screen levitation
      screenGroup.position.y = 2.55 + Math.sin(t * 1.1) * 0.035;

      // Drift golden particles
      const posAttr = pGeo.getAttribute("position") as THREE.BufferAttribute;
      for (let i = 0; i < particleCount; i++) {
        let py = posAttr.getY(i) + dt * 0.14;
        if (py > 5.4) py = 0.2;
        posAttr.setY(i, py);
      }
      posAttr.needsUpdate = true;
      particles.rotation.y = Math.sin(t * 0.1) * 0.04;

      // Smooth 60fps Camera Preset + Mouse Parallax
      const px = pointerRef.current.x * 0.45;
      const py = -pointerRef.current.y * 0.22;
      let baseCam = new THREE.Vector3(0, 2.35, 5.05);
      let lookTarget = new THREE.Vector3(0.15, 1.32, -2.0);
      if (is1v1 || preset === "jury") {
        baseCam = new THREE.Vector3(0.6, 1.88, 1.45);
        lookTarget = new THREE.Vector3(0.6, 1.32, -2.25);
      } else if (preset === "screen") {
        baseCam = new THREE.Vector3(-1.35, 2.35, 0.85);
        lookTarget = new THREE.Vector3(-2.35, 2.45, -4.25);
      } else if (spkIdx !== null && judges[spkIdx]) {
        baseCam = new THREE.Vector3(judgeConfigs[spkIdx].x, 1.95, 1.85);
        lookTarget = new THREE.Vector3(judgeConfigs[spkIdx].x, 1.32, -2.25);
      }

      const targetCamPos = new THREE.Vector3(
        baseCam.x + px + Math.sin(t * 0.45) * 0.05,
        baseCam.y + py + Math.cos(t * 0.35) * 0.03,
        baseCam.z
      );
      camera.position.lerp(targetCamPos, 0.06);
      camera.lookAt(lookTarget);

      // Animate Judges + Lip-sync
      judges.forEach((j, idx) => {
        if (idx === spkIdx) {
          j.head.rotation.x = Math.sin(t * 3.0) * 0.05;
          j.mouth.scale.y = 1.0 + mouthVal * 3.5;
        } else {
          j.mouth.scale.y = 1.0;
          if (curState === "nodding") {
            j.head.rotation.x = Math.sin(t * 2.4 + idx) * 0.08;
            j.head.rotation.y = 0;
          } else if (curState === "drowsy") {
            j.head.rotation.x = 0.28 + Math.sin(t * 0.8 + idx) * 0.05;
          } else if (curState === "taking_notes") {
            j.head.rotation.x = 0.22;
            j.rightArm.rotation.x = -0.6 + Math.sin(t * 6.0) * 0.08;
          } else {
            j.head.rotation.x = Math.sin(t * 1.2 + idx) * 0.03;
            j.rightArm.rotation.x = 0;
          }
        }
      });

      if (vrmRef.current) {
        vrmRef.current.update(dt);
        if (vrmRef.current.expressionManager) {
          const v = spkIdx === 0 ? mouthVal : 0;
          vrmRef.current.expressionManager.setValue("aa", v);
        }
      }

      audienceAvatars.forEach((av, idx) => {
        if (curState === "nodding") {
          av.head.rotation.x = Math.sin(t * 2.5 + idx * 0.5) * 0.1;
          av.head.rotation.y = 0;
        } else if (curState === "drowsy") {
          av.head.rotation.x = 0.35 + Math.sin(t * 0.9 + idx) * 0.06;
        } else if (curState === "checking_phone") {
          av.head.rotation.x = 0.3;
          av.head.rotation.y = Math.sin(idx) * 0.2;
        } else {
          av.head.rotation.x = Math.sin(t * 1.5 + idx) * 0.04;
        }
      });

      composer.render();
    };
    animate();

    const handleResize = () => {
      if (!container) return;
      const nw = container.clientWidth;
      const nh = Math.max(container.clientHeight, 1);
      camera.aspect = nw / nh;
      camera.updateProjectionMatrix();
      renderer.setSize(nw, nh);
      composer.setSize(nw, nh);
      bloomPass.setSize(nw, nh);
    };
    window.addEventListener("resize", handleResize);

    return () => {
      cancelAnimationFrame(rafId);
      container.removeEventListener("pointermove", handlePointerMove);
      window.removeEventListener("resize", handleResize);
      composer.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, []);

  return (
    <div style={{ position: "relative", width: "100%", height: "100%", minHeight: 420, overflow: "hidden" }}>
      <div ref={containerRef} style={{ width: "100%", height: "100%", cursor: "grab" }} />

      {/* Floating 3D Camera Preset Pill */}
      <div
        className="air-liquid-pill"
        style={{
          position: "absolute",
          top: 76,
          left: 22,
          zIndex: 20,
          padding: "5px 8px",
          display: "flex",
          alignItems: "center",
          gap: 6,
          fontSize: 11.5,
        }}
      >
        {(
          [
            ["overview", "🎥 Toàn cảnh 3D"],
            ["jury", "👥 Cận Hội đồng"],
            ["screen", "🖼️ Màn chiếu"],
          ] as const
        ).map(([key, label]) => (
          <button
            key={key}
            onClick={() => setCamPreset(key)}
            style={{
              border: camPreset === key ? "1px solid rgba(196, 181, 253, 0.72)" : "1px solid transparent",
              background: camPreset === key ? "rgba(167, 139, 250, 0.22)" : "transparent",
              color: camPreset === key ? "#e2d9f3" : "rgba(245, 240, 255, 0.78)",
              borderRadius: 999,
              padding: "4px 10px",
              fontSize: 11.5,
              fontWeight: 600,
              cursor: "pointer",
            }}
          >
            {label}
          </button>
        ))}
        {onPopoutSlide && (
          <button
            onClick={onPopoutSlide}
            style={{
              border: "1px solid rgba(255,255,255,0.22)",
              background: "rgba(255,255,255,0.08)",
              color: "#faf6ee",
              borderRadius: 999,
              padding: "4px 10px",
              fontSize: 11.5,
              fontWeight: 600,
              cursor: "pointer",
            }}
          >
            🗖 Mở rộng Slide
          </button>
        )}
      </div>
    </div>
  );
};
