import type { StickmanRigConfig } from '@kineta/schema';

export interface StickmanLineSegment {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  thickness: number;
  color: string;
}

export interface StickmanGeometry {
  headCenter: [number, number];
  headRadius: number;
  segments: StickmanLineSegment[];
  vestQuad: Array<[number, number]>;
  helmetArcCenter: [number, number];
  helmetRadius: number;
  expression: StickmanRigConfig['expression'];
  inkColor: string;
  vestColor: string;
  helmetColor: string;
}

/**
 * Pure deterministic procedural stickman joint synthesizer in local metric coordinates
 * (unit height ~ 220 units, y-up, feet anchored near y = -110).
 */
export function computeStickmanGeometry(
  rig: StickmanRigConfig,
  timeSec: number,
  heightScale = 1
): StickmanGeometry {
  const speed = rig.animSpeed ?? 1;
  const t = timeSec * speed;
  const ink = rig.inkColor ?? '#F5F5F0';
  const vest = rig.vestColor ?? '#F59E0B';
  const helmet = rig.helmetColor ?? '#E2E4E9';

  const hip: [number, number] = [0, -14];
  let neck: [number, number] = [0, 56];
  let lShoulder: [number, number] = [-16, 48];
  let rShoulder: [number, number] = [16, 48];
  let lElbow: [number, number] = [-30, 22];
  let rElbow: [number, number] = [30, 22];
  let lHand: [number, number] = [-34, -4];
  let rHand: [number, number] = [34, -4];
  let lKnee: [number, number] = [-16, -62];
  let rKnee: [number, number] = [16, -62];
  let lFoot: [number, number] = [-20, -108];
  let rFoot: [number, number] = [20, -108];

  switch (rig.pose) {
    case 'walk': {
      const s = Math.sin(t * 5.2);
      const c = Math.cos(t * 5.2);
      const bob = Math.abs(c) * 6;
      hip[1] = -14 + bob;
      neck[1] = 56 + bob;
      lShoulder = [-14, 48 + bob];
      rShoulder = [14, 48 + bob];
      lKnee = [-10 + s * 22, -60 + bob * 0.5];
      rKnee = [10 - s * 22, -60 + bob * 0.5];
      lFoot = [-12 + s * 36, -108 + Math.max(0, -c * 14)];
      rFoot = [12 - s * 36, -108 + Math.max(0, c * 14)];
      lElbow = [-22 - s * 16, 20 + bob];
      rElbow = [22 + s * 16, 20 + bob];
      lHand = [-26 - s * 28, -4 + bob];
      rHand = [26 + s * 28, -4 + bob];
      break;
    }
    case 'wave': {
      const waveOsc = Math.sin(t * 7.5);
      const breathe = Math.sin(t * 2.4) * 2.5;
      neck = [2, 56 + breathe];
      lElbow = [-28, 22 + breathe];
      lHand = [-34, -6 + breathe];
      rElbow = [38, 62 + breathe];
      rHand = [48 + waveOsc * 16, 98 + breathe];
      break;
    }
    case 'point': {
      const pulse = Math.sin(t * 4) * 3;
      neck = [4, 56];
      rElbow = [44, 50];
      rHand = [78 + pulse, 54];
      lElbow = [-26, 22];
      lHand = [-22, -6];
      break;
    }
    case 'celebrate': {
      const jump = Math.abs(Math.sin(t * 5.0)) * 24;
      hip[1] = -14 + jump;
      neck[1] = 56 + jump;
      lShoulder[1] = 48 + jump;
      rShoulder[1] = 48 + jump;
      lElbow = [-34, 72 + jump];
      rElbow = [34, 72 + jump];
      lHand = [-44 + Math.sin(t * 8) * 6, 108 + jump];
      rHand = [44 - Math.sin(t * 8) * 6, 108 + jump];
      lKnee = [-18, -58 + jump * 0.85];
      rKnee = [18, -58 + jump * 0.85];
      lFoot = [-24, -104 + jump * 0.85];
      rFoot = [24, -104 + jump * 0.85];
      break;
    }
    case 'shock': {
      const jitter = Math.sin(t * 22) * 3;
      neck = [jitter, 54];
      lElbow = [-38 + jitter, 46];
      rElbow = [38 + jitter, 46];
      lHand = [-24 + jitter, 76];
      rHand = [24 + jitter, 76];
      break;
    }
    case 'drill': {
      const vib = Math.sin(t * 28) * 4;
      neck = [8, 52 + vib * 0.4];
      lElbow = [20, 32 + vib];
      rElbow = [32, 34 - vib];
      lHand = [36, 12 + vib];
      rHand = [40, 14 - vib];
      break;
    }
    case 'stand':
    default: {
      const breathe = Math.sin(t * 2.2) * 2.0;
      neck[1] = 56 + breathe;
      lShoulder[1] = 48 + breathe;
      rShoulder[1] = 48 + breathe;
      break;
    }
  }

  const headCenter: [number, number] = [neck[0], neck[1] + 24];
  const scaleCoord = (pt: [number, number]): [number, number] => [
    pt[0] * heightScale,
    pt[1] * heightScale,
  ];

  const scHip = scaleCoord(hip);
  const scNeck = scaleCoord(neck);
  const scLS = scaleCoord(lShoulder);
  const scRS = scaleCoord(rShoulder);
  const scLE = scaleCoord(lElbow);
  const scRE = scaleCoord(rElbow);
  const scLH = scaleCoord(lHand);
  const scRH = scaleCoord(rHand);
  const scLK = scaleCoord(lKnee);
  const scRK = scaleCoord(rKnee);
  const scLF = scaleCoord(lFoot);
  const scRF = scaleCoord(rFoot);

  const thick = Math.max(2.5, 5.5 * heightScale);
  const segments: StickmanLineSegment[] = [
    // Spine
    { x0: scHip[0], y0: scHip[1], x1: scNeck[0], y1: scNeck[1], thickness: thick * 1.15, color: ink },
    // Shoulders
    { x0: scLS[0], y0: scLS[1], x1: scRS[0], y1: scRS[1], thickness: thick, color: ink },
    // Left arm
    { x0: scLS[0], y0: scLS[1], x1: scLE[0], y1: scLE[1], thickness: thick, color: ink },
    { x0: scLE[0], y0: scLE[1], x1: scLH[0], y1: scLH[1], thickness: thick * 0.9, color: ink },
    // Right arm
    { x0: scRS[0], y0: scRS[1], x1: scRE[0], y1: scRE[1], thickness: thick, color: ink },
    { x0: scRE[0], y0: scRE[1], x1: scRH[0], y1: scRH[1], thickness: thick * 0.9, color: ink },
    // Left leg
    { x0: scHip[0], y0: scHip[1], x1: scLK[0], y1: scLK[1], thickness: thick * 1.05, color: ink },
    { x0: scLK[0], y0: scLK[1], x1: scLF[0], y1: scLF[1], thickness: thick, color: ink },
    // Right leg
    { x0: scHip[0], y0: scHip[1], x1: scRK[0], y1: scRK[1], thickness: thick * 1.05, color: ink },
    { x0: scRK[0], y0: scRK[1], x1: scRF[0], y1: scRF[1], thickness: thick, color: ink },
  ];

  // Safety vest torso quad
  const vestQuad: Array<[number, number]> = [
    [scLS[0] * 0.95, scLS[1] - 2 * heightScale],
    [scRS[0] * 0.95, scRS[1] - 2 * heightScale],
    [scHip[0] + 13 * heightScale, scHip[1] + 4 * heightScale],
    [scHip[0] - 13 * heightScale, scHip[1] + 4 * heightScale],
  ];

  return {
    headCenter: scaleCoord(headCenter),
    headRadius: 19 * heightScale,
    segments,
    vestQuad,
    helmetArcCenter: [headCenter[0] * heightScale, (headCenter[1] + 5) * heightScale],
    helmetRadius: 21 * heightScale,
    expression: rig.expression,
    inkColor: ink,
    vestColor: vest,
    helmetColor: helmet,
  };
}
