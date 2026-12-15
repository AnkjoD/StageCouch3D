import React, { useEffect, useRef, useState } from "react";
import * as PIXI from "pixi.js";
import * as THREE from "three";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { OutputPass } from "three/examples/jsm/postprocessing/OutputPass.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/examples/jsm/postprocessing/UnrealBloomPass.js";
import { ExternalLink, Loader2, Maximize2, Minimize2, Volume2 } from "lucide-react";
import { API_BASE } from "../api/client";
import type { AudienceState, Live2DCharacterInfo, SessionMode } from "../types";

interface Props {
  mode: SessionMode;
  characters: Live2DCharacterInfo[];
  roster: string[];
  maskOn: boolean;
  audienceState: AudienceState;
  slideImageUrl: string | null;
  speakingJudgeIndex: number | null;
  voiceLoadingKey?: string | null;
  mouthOpenValue: number;
  onTestVoice: (charKey: string) => void;
  onPopoutSlide?: () => void;
  introTrigger?: number;
}

function createMistTexture(): THREE.CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = 128;
  canvas.height = 128;
  const ctx = canvas.getContext("2d");
  if (ctx) {
    const grad = ctx.createRadialGradient(64, 64, 6, 64, 64, 62);
    grad.addColorStop(0, "rgba(167, 139, 250, 0.24)");
    grad.addColorStop(0.5, "rgba(190, 18, 60, 0.10)");
    grad.addColorStop(1, "rgba(0, 0, 0, 0)");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 128, 128);
  }
  return new THREE.CanvasTexture(canvas);
}

function createPleatedCurtainGeometry(width: number, height: number): THREE.PlaneGeometry {
  const geo = new THREE.PlaneGeometry(width, height, 36, 28);
  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const fold = Math.sin(x * 8.0) * 0.26;
    const cinch = 1.0 - 0.12 * Math.exp(-((y - 0.5) * (y - 0.5)) / 3.0);
    pos.setX(i, x * cinch);
    pos.setZ(i, fold);
  }
  geo.computeVertexNormals();
  return geo;
}

export const AveMujicaLive2DStage: React.FC<Props> = ({
  mode,
  characters,
  roster,
  maskOn,
  audienceState,
  slideImageUrl,
  speakingJudgeIndex,
  voiceLoadingKey,
  mouthOpenValue,
  onTestVoice,
  onPopoutSlide,
  introTrigger = 1,
}) => {
  const canvasHostRef = useRef<HTMLDivElement | null>(null);
  const bg3dHostRef = useRef<HTMLDivElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [pixiReady, setPixiReady] = useState(false);
  const [slideExpanded, setSlideExpanded] = useState(false);
  const [introActive, setIntroActive] = useState(true);
  const [introOverlayVisible, setIntroOverlayVisible] = useState(true);

  const appRef = useRef<PIXI.Application | null>(null);
  const live2dClassRef = useRef<any>(null);
  const modelsRef = useRef<Array<any>>([]);
  const loadTokenRef = useRef(0);
  const mouseRef = useRef({ x: 0, y: 0 });
  const introRef = useRef({ active: true, startMs: performance.now(), durationSec: 3.4 });
  const maskPulseRef = useRef(0);
  const stateRef = useRef({ speakingJudgeIndex, mouthOpenValue, audienceState, maskOn, mode });
  stateRef.current = { speakingJudgeIndex, mouthOpenValue, audienceState, maskOn, mode };

  const skipIntro = () => {
    introRef.current.active = false;
    setIntroOverlayVisible(false);
    setIntroActive(false);
  };

  useEffect(() => {
    introRef.current = { active: true, startMs: performance.now(), durationSec: 3.4 };
    setIntroActive(true);
    setIntroOverlayVisible(true);
    const fadeTimer = window.setTimeout(() => setIntroOverlayVisible(false), 1150);
    const doneTimer = window.setTimeout(() => {
      introRef.current.active = false;
      setIntroActive(false);
    }, 3450);
    return () => {
      window.clearTimeout(fadeTimer);
      window.clearTimeout(doneTimer);
    };
  }, [introTrigger]);

  const activeSlots =
    mode === "interview_1v1"
      ? [roster[0] || "oblivionis"]
      : ["oblivionis", "doloris", "mortis", "timoris", "amoris"].map((def, i) => roster[i] || def);

  // Effect 0: Real-time Three.js 3D Black & Gold Grand Theater Stage behind Live2D
  useEffect(() => {
    const bgHost = bg3dHostRef.current;
    const container = containerRef.current;
    if (!bgHost || !container) return;

    const w = container.clientWidth || window.innerWidth || 1280;
    const h = container.clientHeight || window.innerHeight || 720;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x06040c);
    scene.fog = new THREE.FogExp2(0x06040c, 0.03);

    const camera = new THREE.PerspectiveCamera(46, w / h, 0.1, 120);
    camera.position.set(0, 2.15, 11.2);
    camera.lookAt(0, 1.45, 0);

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: "high-performance" });
    renderer.setSize(w, h);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.05;
    bgHost.innerHTML = "";
    bgHost.appendChild(renderer.domElement);
    renderer.domElement.style.width = "100%";
    renderer.domElement.style.height = "100%";
    renderer.domElement.style.display = "block";

    const composer = new EffectComposer(renderer);
    composer.addPass(new RenderPass(scene, camera));
    const bloomPass = new UnrealBloomPass(new THREE.Vector2(w, h), 0.42, 0.55, 0.72);
    composer.addPass(bloomPass);
    composer.addPass(new OutputPass());

    // Ave Mujica Gothic Moonlight & Crimson-Violet Lighting
    scene.add(new THREE.AmbientLight(0x261a3a, 1.15));
    const keyLight = new THREE.DirectionalLight(0xe8dcff, 1.55);
    keyLight.position.set(2, 9, 8);
    scene.add(keyLight);
    const rimLeft = new THREE.PointLight(0xe11d48, 2.6, 30);
    rimLeft.position.set(-7.5, 4.2, -2);
    scene.add(rimLeft);
    const rimRight = new THREE.PointLight(0x8b5cf6, 2.6, 30);
    rimRight.position.set(7.5, 4.2, -2);
    scene.add(rimRight);

    const silverMat = new THREE.MeshStandardMaterial({
      color: 0xcbd5e1,
      metalness: 0.9,
      roughness: 0.2,
    });
    const gunmetalMat = new THREE.MeshStandardMaterial({
      color: 0x475569,
      metalness: 0.85,
      roughness: 0.28,
    });

    // 1. Foreground 3D Pleated Crimson Velvet Curtains + Moonlight Silver Trim + Top Valance (z = +0.8)
    const curtainMat = new THREE.MeshStandardMaterial({
      color: 0x380814,
      roughness: 0.68,
      metalness: 0.18,
      side: THREE.DoubleSide,
    });
    const curtainGeo = createPleatedCurtainGeometry(7.6, 9.2);
    const leftCurtain = new THREE.Mesh(curtainGeo, curtainMat);
    leftCurtain.position.set(-3.7, 2.6, 0.8);
    scene.add(leftCurtain);

    const rightCurtain = new THREE.Mesh(curtainGeo, curtainMat);
    rightCurtain.position.set(3.7, 2.6, 0.8);
    scene.add(rightCurtain);

    const leftCord = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.05, 9.0, 10), silverMat);
    leftCord.position.set(-0.05, 2.6, 0.96);
    scene.add(leftCord);

    const rightCord = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.05, 9.0, 10), silverMat);
    rightCord.position.set(0.05, 2.6, 0.96);
    scene.add(rightCord);

    const valance = new THREE.Mesh(new THREE.BoxGeometry(24.0, 1.0, 0.45), curtainMat);
    valance.position.set(0, 6.3, 0.75);
    scene.add(valance);

    const prosceniumBeam = new THREE.Mesh(new THREE.BoxGeometry(24.0, 0.16, 0.5), silverMat);
    prosceniumBeam.position.set(0, 5.75, 0.78);
    scene.add(prosceniumBeam);

    // 2. Glossy Clearcoat Obsidian Stage Apron + Rotating Violet-Silver Clockwork Inlays + 7 Footlights
    const stageDeck = new THREE.Mesh(
      new THREE.CylinderGeometry(7.8, 8.0, 0.32, 64),
      new THREE.MeshPhysicalMaterial({
        color: 0x07050c,
        metalness: 0.78,
        roughness: 0.12,
        clearcoat: 1.0,
        clearcoatRoughness: 0.08,
      }),
    );
    stageDeck.position.y = -0.34;
    scene.add(stageDeck);

    // Grounding soft shadow ellipses under each of the 5 judge positions
    [-4.4, -2.2, 0, 2.2, 4.4].forEach((sx) => {
      const shadow = new THREE.Mesh(
        new THREE.CircleGeometry(0.92, 24),
        new THREE.MeshBasicMaterial({ color: 0x020104, transparent: true, opacity: 0.65 }),
      );
      shadow.rotation.x = -Math.PI / 2;
      shadow.scale.set(1.15, 0.55, 1);
      shadow.position.set(sx, -0.168, -0.8);
      scene.add(shadow);
    });

    const clockworkGroup = new THREE.Group();
    clockworkGroup.position.y = -0.17;
    [5.6, 4.2, 2.8].forEach((r, idx) => {
      const ring = new THREE.Mesh(
        new THREE.TorusGeometry(r, 0.032, 10, 96),
        new THREE.MeshBasicMaterial({
          color: idx === 1 ? 0xf43f5e : 0xa78bfa,
          transparent: true,
          opacity: 0.58,
        }),
      );
      ring.rotation.x = Math.PI / 2;
      clockworkGroup.add(ring);
    });
    for (let i = 0; i < 12; i++) {
      const spoke = new THREE.Mesh(
        new THREE.BoxGeometry(0.03, 0.01, 5.6),
        new THREE.MeshBasicMaterial({ color: 0xc4b5fd, transparent: true, opacity: 0.32 }),
      );
      spoke.rotation.y = (i / 12) * Math.PI;
      clockworkGroup.add(spoke);
    }
    scene.add(clockworkGroup);

    const bulbMat = new THREE.MeshBasicMaterial({ color: 0xe9d5ff });
    for (let i = 0; i < 7; i++) {
      const angle = -Math.PI * 0.34 + (i / 6) * (Math.PI * 0.68);
      const fx = Math.sin(angle) * 5.5;
      const fz = Math.cos(angle) * 5.5 - 1.4;
      const housing = new THREE.Mesh(new THREE.BoxGeometry(0.28, 0.12, 0.22), gunmetalMat);
      housing.position.set(fx, -0.12, fz);
      housing.lookAt(0, -0.12, 0);
      scene.add(housing);

      const bulb = new THREE.Mesh(new THREE.SphereGeometry(0.08, 12, 12), bulbMat);
      bulb.position.set(fx, -0.04, fz);
      scene.add(bulb);
    }

    // 3. Backstage Gothic Arches + Silver Pipe-Organ Array + Rotating Stained-Glass Rose Window (z = -5.2)
    [-4.4, 0, 4.4].forEach((ax) => {
      const arch = new THREE.Mesh(new THREE.TorusGeometry(1.85, 0.08, 12, 48, Math.PI), silverMat);
      arch.position.set(ax, 4.1, -5.2);
      scene.add(arch);

      [-1.85, 1.85].forEach((dx) => {
        const col = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.17, 4.4, 14), gunmetalMat);
        col.position.set(ax + dx, 1.9, -5.2);
        scene.add(col);
      });

      for (let p = -4; p <= 4; p++) {
        const pipeH = 4.6 - Math.abs(p) * 0.38;
        const pipe = new THREE.Mesh(new THREE.CylinderGeometry(0.07, 0.07, pipeH, 10), silverMat);
        pipe.position.set(ax + p * 0.32, pipeH / 2 - 0.2, -5.35);
        scene.add(pipe);
      }
    });

    const roseWindow = new THREE.Group();
    roseWindow.position.set(0, 3.6, -5.7);
    const rwOuter = new THREE.Mesh(
      new THREE.TorusGeometry(2.35, 0.045, 10, 64),
      new THREE.MeshBasicMaterial({ color: 0xa855f7, transparent: true, opacity: 0.48 }),
    );
    const rwInner = new THREE.Mesh(
      new THREE.TorusGeometry(1.65, 0.03, 10, 48),
      new THREE.MeshBasicMaterial({ color: 0xf43f5e, transparent: true, opacity: 0.42 }),
    );
    roseWindow.add(rwOuter, rwInner);
    for (let s = 0; s < 8; s++) {
      const spoke = new THREE.Mesh(
        new THREE.BoxGeometry(0.035, 4.7, 0.01),
        new THREE.MeshBasicMaterial({ color: 0xc4b5fd, transparent: true, opacity: 0.26 }),
      );
      spoke.rotation.z = (s / 8) * Math.PI;
      roseWindow.add(spoke);
    }
    scene.add(roseWindow);

    // 4. 2 Hanging 3D Silver-Platinum Chandeliers (x = ±3.8, y = 5.8, z = -2.0)
    const chandeliers: THREE.Group[] = [];
    const candleMat = new THREE.MeshBasicMaterial({ color: 0xfda4af });
    [-3.8, 3.8].forEach((cx) => {
      const ch = new THREE.Group();
      ch.position.set(cx, 5.8, -2.0);

      const chain = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, 1.3, 8), silverMat);
      chain.position.y = -0.65;
      ch.add(chain);

      const r1 = new THREE.Mesh(new THREE.TorusGeometry(0.68, 0.04, 10, 32), silverMat);
      r1.rotation.x = Math.PI / 2;
      r1.position.y = -1.25;
      ch.add(r1);

      const r2 = new THREE.Mesh(new THREE.TorusGeometry(0.4, 0.03, 10, 24), silverMat);
      r2.rotation.x = Math.PI / 2;
      r2.position.y = -1.55;
      ch.add(r2);

      for (let k = 0; k < 6; k++) {
        const a = (k / 6) * Math.PI * 2;
        const candle = new THREE.Mesh(new THREE.SphereGeometry(0.065, 10, 10), candleMat);
        candle.position.set(Math.cos(a) * 0.68, -1.14, Math.sin(a) * 0.68);
        ch.add(candle);
      }

      const pLight = new THREE.PointLight(0xc084fc, 2.2, 18);
      pLight.position.y = -1.35;
      ch.add(pLight);

      scene.add(ch);
      chandeliers.push(ch);
    });

    // 5. 5 Moonlight/Crimson Spotlights + Floor Sigil Halos + Rose Petals + Mist
    const cones: THREE.Mesh[] = [];
    const floorHalos: THREE.Mesh[] = [];
    [-5.0, -2.5, 0, 2.5, 5.0].forEach((px, idx) => {
      const cone = new THREE.Mesh(
        new THREE.ConeGeometry(1.2, 7.5, 24, 1, true),
        new THREE.MeshBasicMaterial({
          color: idx === 2 ? 0xe9d5ff : idx % 2 === 0 ? 0xa855f7 : 0xf43f5e,
          transparent: true,
          opacity: 0.08,
          side: THREE.DoubleSide,
          depthWrite: false,
        }),
      );
      cone.position.set(px, 3.4, -1.2);
      scene.add(cone);
      cones.push(cone);

      const halo = new THREE.Mesh(
        new THREE.RingGeometry(0.75, 0.92, 32),
        new THREE.MeshBasicMaterial({
          color: 0xf43f5e,
          transparent: true,
          opacity: 0,
          side: THREE.DoubleSide,
        }),
      );
      halo.rotation.x = -Math.PI / 2;
      halo.position.set(px, -0.15, -1.2);
      scene.add(halo);
      floorHalos.push(halo);
    });

    const mistTex = createMistTexture();
    const mists: Array<{ sprite: THREE.Sprite; speed: number; baseX: number }> = [];
    for (let i = 0; i < 12; i++) {
      const mat = new THREE.SpriteMaterial({
        map: mistTex,
        transparent: true,
        opacity: 0.24 + (i % 3) * 0.06,
        depthWrite: false,
      });
      const sp = new THREE.Sprite(mat);
      const baseX = (i - 6) * 2.2;
      sp.position.set(baseX, 0.25 + (i % 3) * 0.45, -3.5 + (i % 3) * 1.8);
      sp.scale.set(7.5, 2.6, 1);
      scene.add(sp);
      mists.push({ sprite: sp, speed: 0.1 + (i % 3) * 0.04, baseX });
    }

    // Drifting Crimson Rose Petals
    const petalGeo = new THREE.PlaneGeometry(0.16, 0.11);
    const petalMat = new THREE.MeshBasicMaterial({
      color: 0xe11d48,
      transparent: true,
      opacity: 0.82,
      side: THREE.DoubleSide,
    });
    const petals: Array<{ mesh: THREE.Mesh; speedY: number; swayPhase: number; rotSpeed: number }> = [];
    for (let i = 0; i < 28; i++) {
      const pm = new THREE.Mesh(petalGeo, petalMat);
      pm.position.set((Math.random() - 0.5) * 15, Math.random() * 7.5, (Math.random() - 0.5) * 6 - 0.5);
      scene.add(pm);
      petals.push({
        mesh: pm,
        speedY: 0.35 + Math.random() * 0.45,
        swayPhase: Math.random() * Math.PI * 2,
        rotSpeed: 0.8 + Math.random() * 1.4,
      });
    }

    const pCount = 180;
    const posArr = new Float32Array(pCount * 3);
    for (let i = 0; i < pCount; i++) {
      posArr[i * 3] = (Math.random() - 0.5) * 18;
      posArr[i * 3 + 1] = Math.random() * 7.5;
      posArr[i * 3 + 2] = (Math.random() - 0.5) * 10 - 1;
    }
    const pGeo = new THREE.BufferGeometry();
    pGeo.setAttribute("position", new THREE.BufferAttribute(posArr, 3));
    const particles = new THREE.Points(
      pGeo,
      new THREE.PointsMaterial({ color: 0xe2d9f3, size: 0.06, transparent: true, opacity: 0.64 }),
    );
    scene.add(particles);

    // 6. Foreground Floating Obsidian-Amethyst Crystal Shards for 3-Layer Depth Parallax
    const shardMat = new THREE.MeshStandardMaterial({
      color: 0x1e1035,
      emissive: 0x6b21a8,
      emissiveIntensity: 0.75,
      metalness: 0.9,
      roughness: 0.15,
    });
    const shards: Array<{ mesh: THREE.Mesh; baseY: number; phase: number }> = [];
    [
      { x: -6.1, y: 1.2, z: 2.8, s: 0.34 },
      { x: -5.2, y: 3.7, z: 2.3, s: 0.24 },
      { x: -6.6, y: 2.5, z: 3.4, s: 0.28 },
      { x: 6.1, y: 1.3, z: 2.8, s: 0.34 },
      { x: 5.2, y: 3.8, z: 2.3, s: 0.24 },
      { x: 6.6, y: 2.4, z: 3.4, s: 0.28 },
    ].forEach((cfg, idx) => {
      const sh = new THREE.Mesh(new THREE.OctahedronGeometry(cfg.s, 0), shardMat);
      sh.scale.set(0.62, 1.55, 0.62);
      sh.position.set(cfg.x, cfg.y, cfg.z);
      scene.add(sh);
      shards.push({ mesh: sh, baseY: cfg.y, phase: idx * 1.1 });
    });

    let rafId = 0;
    const clock = new THREE.Clock();
    const easeOutQuart = (v: number) => 1 - Math.pow(1 - Math.min(1, Math.max(0, v)), 4);
    const spotlightOrder = [2, 0, 4, 1, 3]; // rank for slot 0..4: [1,3,0,4,2] -> Oblivionis center last

    const animate = () => {
      rafId = requestAnimationFrame(animate);
      const t = clock.getElapsedTime();
      const { x: mx, y: my } = mouseRef.current;

      const intro = introRef.current;
      const elapsed = intro.active ? Math.max(0, (performance.now() - intro.startMs) / 1000) : intro.durationSec;
      const curtainP = intro.active ? easeOutQuart((elapsed - 0.85) / 1.5) : 1;
      const dollyP = intro.active ? easeOutQuart((elapsed - 0.85) / 1.7) : 1;

      const curtainX = 3.7 + curtainP * 5.0; // 3.7 (closed) -> 8.7 (open)
      leftCurtain.position.x = -curtainX;
      rightCurtain.position.x = curtainX;
      leftCord.position.x = -(curtainX - 3.65);
      rightCord.position.x = curtainX - 3.65;

      const spk = stateRef.current.speakingJudgeIndex;
      const is1v1 = stateRef.current.mode === "interview_1v1";
      const speakerX = !intro.active && spk !== null ? (is1v1 ? 0 : (spk - 2) * 1.15) : 0;
      const speakerZ = !intro.active && spk !== null ? 10.25 : 11.2;

      const baseZ = intro.active ? 16.5 - dollyP * 5.3 : speakerZ;
      const baseY = intro.active ? 3.05 - dollyP * 0.9 : 2.15 + Math.cos(t * 0.18) * 0.1;
      const idleDriftX = !intro.active && spk === null ? Math.sin(t * 0.25) * 0.35 : 0;
      const targetX = (mx * 1.35 + idleDriftX) * dollyP + speakerX;
      const targetY = baseY - my * 0.38 * dollyP;
      camera.position.x += (targetX - camera.position.x) * 0.065;
      camera.position.y += (targetY - camera.position.y) * 0.065;
      camera.position.z += (baseZ - camera.position.z) * 0.075;
      camera.lookAt(speakerX * 0.45, 1.45, 0);

      const maskPulseAge = Math.max(0, (performance.now() - maskPulseRef.current) / 1000);
      const maskBoost = maskPulseRef.current > 0 && maskPulseAge < 1.1 ? Math.exp(-maskPulseAge * 2.5) : 0;

      clockworkGroup.rotation.y = intro.active
        ? t * (0.03 + (1 - curtainP) * 0.28)
        : t * (0.035 + maskBoost * 0.45);
      roseWindow.rotation.z = -t * (0.04 + maskBoost * 0.2);

      const swayBoost = intro.active ? Math.exp(-elapsed * 0.8) * 0.075 : maskBoost * 0.04;
      chandeliers.forEach((ch, idx) => {
        ch.rotation.z = Math.sin(t * 0.7 + idx * 1.5) * (0.025 + swayBoost);
      });
      mists.forEach((m) => {
        m.sprite.position.x = ((m.baseX + t * m.speed + 14) % 28) - 14;
      });
      petals.forEach((p) => {
        p.mesh.position.y -= p.speedY * 0.016;
        p.mesh.position.x += Math.sin(t * 1.4 + p.swayPhase) * 0.008;
        p.mesh.rotation.x += p.rotSpeed * 0.018;
        p.mesh.rotation.z += p.rotSpeed * 0.012;
        if (p.mesh.position.y < -0.3) {
          p.mesh.position.y = 7.2 + Math.random() * 1.2;
          p.mesh.position.x = (Math.random() - 0.5) * 15;
        }
      });
      particles.rotation.y = t * (intro.active ? 0.08 : 0.025);
      shards.forEach((sh) => {
        sh.mesh.position.y = sh.baseY + Math.sin(t * 1.1 + sh.phase) * 0.22;
        sh.mesh.rotation.y = t * 0.45 + sh.phase;
        sh.mesh.rotation.z = Math.sin(t * 0.7 + sh.phase) * 0.14;
      });

      cones.forEach((c, idx) => {
        const mat = c.material as THREE.MeshBasicMaterial;
        const active = spk === idx;
        if (intro.active) {
          const rank = spotlightOrder[idx] ?? idx;
          const igniteT = 1.55 + rank * 0.22;
          if (elapsed < igniteT) {
            mat.opacity = 0;
          } else {
            const p = Math.min(1, (elapsed - igniteT) / 0.45);
            const flash = Math.sin(p * Math.PI) * 0.28;
            mat.opacity = 0.08 * p + flash;
          }
        } else if (spk !== null) {
          mat.opacity = active ? 0.36 : 0.032;
        } else {
          mat.opacity = 0.075 + Math.sin(t * 1.4 + idx) * 0.02 + maskBoost * 0.08;
        }
        c.rotation.z = Math.sin(t * 0.55 + idx) * 0.035;

        const halo = floorHalos[idx];
        if (halo) {
          const hMat = halo.material as THREE.MeshBasicMaterial;
          if (!intro.active && active) {
            hMat.opacity = 0.55 + Math.sin(t * 5.0) * 0.25;
            const s = 1 + Math.sin(t * 4.0) * 0.08;
            halo.scale.set(s, s, 1);
          } else {
            hMat.opacity = 0;
          }
        }
      });

      composer.render();
    };
    animate();

    const onResize = () => {
      if (!containerRef.current) return;
      const nw = containerRef.current.clientWidth || window.innerWidth;
      const nh = containerRef.current.clientHeight || window.innerHeight;
      camera.aspect = nw / nh;
      camera.updateProjectionMatrix();
      renderer.setSize(nw, nh);
      composer.setSize(nw, nh);
      bloomPass.setSize(nw, nh);
    };
    window.addEventListener("resize", onResize);

    return () => {
      cancelAnimationFrame(rafId);
      window.removeEventListener("resize", onResize);
      mistTex.dispose();
      composer.dispose();
      renderer.dispose();
    };
  }, []);

  // Effect 1: Initialize Pixi Application once on mount
  useEffect(() => {
    const host = canvasHostRef.current;
    const container = containerRef.current;
    if (!host || !container) return;

    let destroyed = false;

    const initPixi = async () => {
      (window as any).PIXI = PIXI;
      const { Live2DModel } = await import("pixi-live2d-display/cubism2");
      if (destroyed) return;

      const w = container.clientWidth || window.innerWidth || 1280;
      const h = container.clientHeight || window.innerHeight || 720;
      const app = new PIXI.Application({
        width: w,
        height: h,
        backgroundAlpha: 0,
        autoStart: true,
        antialias: true,
      });

      const viewEl = app.view as HTMLCanvasElement;
      viewEl.style.width = "100%";
      viewEl.style.height = "100%";
      viewEl.style.display = "block";
      host.innerHTML = "";
      host.appendChild(viewEl);

      app.ticker.add(() => {
        const { speakingJudgeIndex: spk, mouthOpenValue: mouth } = stateRef.current;
        const { x: mx, y: my } = mouseRef.current;
        const intro = introRef.current;
        const elapsed = intro.active ? Math.max(0, (performance.now() - intro.startMs) / 1000) : 99;
        const order = [2, 0, 4, 1, 3];

        modelsRef.current.forEach((m, idx) => {
          if (!m || !m.internalModel || !m.internalModel.coreModel) return;
          const core = m.internalModel.coreModel;
          const val = spk === idx ? Math.min(1, Math.max(0, mouth)) : 0;
          if (typeof core.setParamFloat === "function") {
            core.setParamFloat("PARAM_MOUTH_OPEN_Y", val);
          }

          const baseX = (m as any).__baseX;
          const baseY = (m as any).__baseY;
          const depthFactor = (m as any).__depthFactor ?? 1;
          if (!intro.active && typeof baseX === "number" && typeof baseY === "number") {
            const targetX = baseX - mx * 16 * depthFactor;
            const targetY = baseY + my * 6 * depthFactor;
            m.x += (targetX - m.x) * 0.12;
            m.y += (targetY - m.y) * 0.12;
          }

          const baseScale = (m as any).__baseScale;
          if (intro.active) {
            const rank = modelsRef.current.length === 1 ? 0 : (order[idx] ?? idx);
            const startT = 1.45 + rank * 0.22;
            const rawP = Math.min(1, Math.max(0, (elapsed - startT) / 0.55));
            const easeP = 1 - Math.pow(1 - rawP, 3);
            m.alpha = easeP;
            if (typeof baseScale === "number") {
              m.scale.set(baseScale * (0.94 + 0.06 * easeP));
            }
          } else {
            if (m.alpha !== 1) m.alpha = 1;
            if (typeof baseScale === "number") {
              const targetS = spk === idx ? baseScale * 1.032 : baseScale;
              m.scale.set(m.scale.x + (targetS - m.scale.x) * 0.12);
            }
          }
        });
      });

      appRef.current = app;
      live2dClassRef.current = Live2DModel;
      setPixiReady(true);
    };

    initPixi().catch((e) => setLoadError(String(e)));

    const handleResize = () => {
      if (!appRef.current || !containerRef.current) return;
      const w = containerRef.current.clientWidth || window.innerWidth;
      const h = containerRef.current.clientHeight || window.innerHeight;
      appRef.current.renderer.resize(w, h);
    };
    window.addEventListener("resize", handleResize);

    return () => {
      destroyed = true;
      window.removeEventListener("resize", handleResize);
      modelsRef.current.forEach((m) => m?.destroy?.());
      modelsRef.current = [];
      if (appRef.current) {
        appRef.current.destroy(true, { children: true });
        appRef.current = null;
      }
      setPixiReady(false);
    };
  }, []);

  // Effect 2: Load/swap Live2D models
  useEffect(() => {
    const app = appRef.current;
    const Live2DModel = live2dClassRef.current;
    const container = containerRef.current;
    if (!pixiReady || !app || !Live2DModel || !container || characters.length === 0) return;

    const token = ++loadTokenRef.current;
    setLoadError(null);

    modelsRef.current.forEach((m) => {
      if (m) {
        app.stage.removeChild(m);
        m.destroy?.();
      }
    });
    modelsRef.current = [];

    const loadModels = async () => {
      const w = container.clientWidth || window.innerWidth || 1280;
      const h = container.clientHeight || window.innerHeight || 720;
      const slots =
        mode === "interview_1v1"
          ? [roster[0] || "oblivionis"]
          : ["oblivionis", "doloris", "mortis", "timoris", "amoris"].map((def, i) => roster[i] || def);
      const loadedModels: Array<any> = [];

      for (let i = 0; i < slots.length; i++) {
        const key = slots[i];
        const info = characters.find((c) => c.key === key) || characters[0];
        if (!info) continue;
        try {
          const model = await Live2DModel.from(`${API_BASE}${info.model_url}`, { autoInteract: false });
          if (loadTokenRef.current !== token) {
            model.destroy();
            return;
          }
          const baseHeight = model.height || 1600;
          const depthScale = slots.length === 1 ? 1.25 : i === 2 ? 1.06 : i === 1 || i === 3 ? 1.0 : 0.95;
          const fitScale = (h * depthScale) / baseHeight;
          (model as any).__baseScale = fitScale;
          model.scale.set(fitScale);
          if (introRef.current.active) {
            model.alpha = 0;
          }
          model.anchor.set(0.5, 0.36);
          const xPos = slots.length === 1 ? w * 0.5 : w * (0.14 + i * 0.18);
          const yPos = h * (i === 2 ? 0.56 : 0.54);
          (model as any).__baseX = xPos;
          (model as any).__baseY = yPos;
          (model as any).__depthFactor = slots.length === 1 ? 1.15 : i === 2 ? 1.4 : i === 1 || i === 3 ? 1.0 : 0.68;
          model.x = xPos;
          model.y = yPos;
          app.stage.addChild(model as any);
          loadedModels[i] = model;

          const idleGroup = stateRef.current.maskOn && info.has_mask_motions ? "maskon_idle" : "idle";
          model.motion(idleGroup);
        } catch (err) {
          if (loadTokenRef.current === token) {
            setLoadError(`Không tải được Live2D (${info.stage_name}): ${String(err)}`);
          }
        }
      }
      if (loadTokenRef.current === token) {
        modelsRef.current = loadedModels;
      }
    };

    loadModels().catch((e) => setLoadError(String(e)));
  }, [pixiReady, mode, roster.join(","), characters.length]);

  // Effect 3: React to AI Audience State & Mask Toggle
  useEffect(() => {
    maskPulseRef.current = performance.now();
    const prefix = maskOn ? "maskon_" : "";
    let motionGroup = `${prefix}idle`;
    if (audienceState === "nodding") motionGroup = `${prefix}smile`;
    else if (audienceState === "drowsy" || audienceState === "checking_phone") motionGroup = `${prefix}serious`;

    modelsRef.current.forEach((m, idx) => {
      if (!m) return;
      const key = activeSlots[idx];
      const info = characters.find((c) => c.key === key);
      if (info?.available_motions.includes(motionGroup)) {
        m.motion(motionGroup);
      } else if (info?.available_motions.includes("idle")) {
        m.motion("idle");
      }
    });
  }, [audienceState, maskOn]);

  const handleMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const nx = ((e.clientX - rect.left) / Math.max(rect.width, 1)) * 2 - 1;
    const ny = ((e.clientY - rect.top) / Math.max(rect.height, 1)) * 2 - 1;
    mouseRef.current = { x: nx, y: ny };
  };

  return (
    <div
      ref={containerRef}
      onMouseMove={handleMouseMove}
      style={{
        position: "relative",
        width: "100vw",
        height: "100vh",
        minHeight: 640,
        background: "radial-gradient(ellipse 85% 65% at 50% 35%, #160b24 0%, #0a0610 62%, #040308 100%)",
        overflow: "hidden",
      }}
    >
      {/* Real-time 3D WebGL Animated Amphitheater */}
      <div
        ref={bg3dHostRef}
        style={{ position: "absolute", inset: 0, width: "100%", height: "100%", zIndex: 1, pointerEvents: "none" }}
      />

      {/* Slide Projector Wireframe Card (Click to expand/collapse for reading) */}
      {slideImageUrl && (
        <div
          className="air-wire-card"
          onClick={() => setSlideExpanded((v) => !v)}
          title={slideExpanded ? "Bấm để thu gọn Slide" : "Bấm để phóng to Slide cho dễ đọc"}
          style={{
            position: "absolute",
            top: slideExpanded ? "50%" : 76,
            left: slideExpanded ? "50%" : 24,
            transform: slideExpanded ? "translate(-50%, -50%)" : "none",
            width: slideExpanded ? "min(760px, 78vw)" : 290,
            overflow: "hidden",
            zIndex: slideExpanded ? 25 : 5,
            cursor: "pointer",
            transition: "all 0.22s ease",
            boxShadow: slideExpanded ? "0 28px 80px rgba(0, 0, 0, 0.85)" : undefined,
          }}
        >
          <div
            style={{
              fontSize: 10.5,
              letterSpacing: "0.06em",
              textTransform: "uppercase",
              padding: "6px 12px",
              color: "rgba(255, 255, 255, 0.88)",
              fontWeight: 600,
              borderBottom: "1px solid rgba(255,255,255,0.12)",
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
            }}
          >
            <span>Slide trình chiếu {slideExpanded ? "(Thu nhỏ)" : "(Phóng to)"}</span>
            <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
              {onPopoutSlide && (
                <button
                  onClick={(e) => {
                    e.stopPropagation();
                    onPopoutSlide();
                  }}
                  title="Mở Slide sang Tab / Cửa sổ riêng để thuyết trình"
                  style={{
                    background: "rgba(232, 196, 114, 0.16)",
                    border: "1px solid rgba(232, 196, 114, 0.35)",
                    borderRadius: 6,
                    color: "#f6dfa4",
                    cursor: "pointer",
                    padding: "2px 6px",
                    display: "inline-flex",
                    alignItems: "center",
                    gap: 4,
                    fontSize: 10,
                  }}
                >
                  <ExternalLink size={11} /> Tab riêng
                </button>
              )}
              {slideExpanded ? <Minimize2 size={13} /> : <Maximize2 size={13} />}
            </span>
          </div>
          <img src={slideImageUrl} alt="Current Slide" style={{ width: "100%", display: "block" }} />
        </div>
      )}

      {/* Live2D WebGL Canvas */}
      <div
        ref={canvasHostRef}
        style={{
          position: "relative",
          width: "100%",
          height: "100%",
          zIndex: 2,
          transition: "transform 0.08s linear",
        }}
      />

      {loadError && (
        <div
          style={{
            position: "absolute",
            bottom: 132,
            left: 24,
            zIndex: 8,
            background: "rgba(225, 29, 72, 0.9)",
            padding: "7px 12px",
            borderRadius: 10,
            fontSize: 12,
          }}
        >
          {loadError}
        </div>
      )}

      {/* 5 Floating Refractive Glass Name-Pills */}
      {activeSlots.map((key, idx) => {
        const info = characters.find((c) => c.key === key);
        const isSpeaking = speakingJudgeIndex === idx;
        const leftPct = activeSlots.length === 1 ? 50 : 14 + idx * 18;
        return (
          <div
            key={`${key}-${idx}`}
            title={`${info?.stage_name || key} — ${info?.role || ""}`}
            className="air-liquid-pill"
            style={{
              position: "absolute",
              bottom: 86,
              left: `${leftPct}%`,
              transform: introActive ? "translate(-50%, 16px)" : "translate(-50%, 0)",
              opacity: introActive ? 0 : 1,
              transition: `opacity 0.5s ease ${idx * 0.08}s, transform 0.55s cubic-bezier(0.22, 1, 0.36, 1) ${idx * 0.08}s`,
              zIndex: 6,
              display: "inline-flex",
              alignItems: "center",
              gap: 7,
              padding: "5px 11px",
              whiteSpace: "nowrap",
              borderColor: isSpeaking ? "#e8c472" : "rgba(232, 196, 114, 0.34)",
            }}
          >
            <span
              style={{
                width: 6,
                height: 6,
                borderRadius: "50%",
                background: isSpeaking ? "#4ade80" : "#f6dfa4",
                boxShadow: isSpeaking ? "0 0 8px #4ade80" : "none",
              }}
            />
            <span style={{ fontSize: 12.5, fontWeight: 600, color: "#ffffff" }}>
              {info?.stage_name || key}
            </span>
            <button
              onClick={() => onTestVoice(key)}
              disabled={Boolean(voiceLoadingKey)}
              title={`Nghe thử giọng ${info?.stage_name || key}`}
              style={{
                background: "transparent",
                border: "none",
                color: voiceLoadingKey === key ? "#e8c472" : "rgba(255,255,255,0.85)",
                cursor: voiceLoadingKey ? "wait" : "pointer",
                padding: 2,
                display: "inline-flex",
              }}
            >
              {voiceLoadingKey === key ? (
                <Loader2 size={13} strokeWidth={1.8} className="sc-spin" />
              ) : (
                <Volume2 size={13} strokeWidth={1.6} />
              )}
            </button>
          </div>
        );
      })}

      {/* Ave Mujica Grand Masquerade Opening Overlay */}
      {introActive && (
        <div
          onClick={skipIntro}
          style={{
            position: "absolute",
            inset: 0,
            zIndex: 28,
            display: "flex",
            flexDirection: "column",
            alignItems: "center",
            justifyContent: "center",
            background: introOverlayVisible
              ? "radial-gradient(circle at 50% 48%, rgba(36, 12, 38, 0.78) 0%, rgba(4, 3, 8, 0.94) 74%)"
              : "transparent",
            opacity: introOverlayVisible ? 1 : 0,
            pointerEvents: introOverlayVisible ? "auto" : "none",
            transition: "opacity 0.65s cubic-bezier(0.22, 1, 0.36, 1), background 0.65s ease",
            cursor: "pointer",
          }}
        >
          <div className="sc-intro-crest" style={{ position: "relative", width: 220, height: 220, display: "flex", alignItems: "center", justifyContent: "center" }}>
            <svg width="220" height="220" viewBox="0 0 220 220" className="sc-intro-ring-cw" style={{ position: "absolute", inset: 0 }}>
              <circle cx="110" cy="110" r="102" fill="none" stroke="rgba(196,181,253,0.42)" strokeWidth="1.2" strokeDasharray="6 6" />
              <circle cx="110" cy="110" r="88" fill="none" stroke="rgba(225,29,72,0.72)" strokeWidth="1.5" strokeDasharray="24 10 4 10" />
              {[0, 45, 90, 135, 180, 225, 270, 315].map((deg) => (
                <line
                  key={deg}
                  x1="110"
                  y1="10"
                  x2="110"
                  y2="22"
                  stroke="#e2d9f3"
                  strokeWidth="1.8"
                  transform={`rotate(${deg} 110 110)`}
                />
              ))}
            </svg>
            <svg width="164" height="164" viewBox="0 0 164 164" className="sc-intro-ring-ccw" style={{ position: "absolute" }}>
              <circle cx="82" cy="82" r="72" fill="none" stroke="rgba(196,181,253,0.6)" strokeWidth="1" strokeDasharray="14 8" />
              <polygon points="82,12 87,24 77,24" fill="#f43f5e" />
              <polygon points="82,152 87,140 77,140" fill="#f43f5e" />
            </svg>
            <div style={{ textAlign: "center", zIndex: 2 }}>
              <div style={{ fontSize: 10.5, letterSpacing: "0.34em", color: "rgba(226, 217, 243, 0.82)", textTransform: "uppercase", marginBottom: 4 }}>
                StageCoach 3D
              </div>
              <div className="sc-intro-title-shimmer" style={{ fontSize: 21, fontWeight: 800, letterSpacing: "0.18em", textTransform: "uppercase" }}>
                Ave Mujica
              </div>
              <div style={{ fontSize: 10, letterSpacing: "0.26em", color: "rgba(253, 164, 175, 0.78)", textTransform: "uppercase", marginTop: 4 }}>
                Grand Masquerade
              </div>
            </div>
          </div>

          <button
            onClick={(e) => {
              e.stopPropagation();
              skipIntro();
            }}
            className="air-btn-outline"
            style={{
              marginTop: 28,
              fontSize: 11.5,
              padding: "6px 14px",
              borderColor: "rgba(232, 196, 114, 0.48)",
            }}
          >
            Bỏ qua Intro (Skip)
          </button>
        </div>
      )}

      {introActive && !introOverlayVisible && (
        <button
          onClick={skipIntro}
          className="air-btn-outline"
          style={{
            position: "absolute",
            bottom: 24,
            right: 24,
            zIndex: 28,
            fontSize: 11.5,
            padding: "5px 12px",
          }}
        >
          Skip Intro
        </button>
      )}
    </div>
  );
};
