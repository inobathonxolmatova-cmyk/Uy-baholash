import { HouseInput, HouseRecord, LocationTier } from '../data/housingDataset';

export interface FeatureSpec {
  key: string;
  label: string;
  unitLabel: string;
  group: 'Asosiy' | 'Joylashuv' | 'Holat' | 'Jihoz';
}

export const FEATURE_SPECS: FeatureSpec[] = [
  { key: 'intercept', label: "Bazaviy qiymat (β₀)", unitLabel: 'kesishma', group: 'Asosiy' },
  { key: 'area', label: 'Umumiy maydon (m²)', unitLabel: '1 m² uchun', group: 'Asosiy' },
  { key: 'rooms', label: 'Xonalar soni', unitLabel: '1 xona uchun', group: 'Asosiy' },
  { key: 'furnished', label: 'Jihoz bilan sotilishi', unitLabel: 'jihozli (+1)', group: 'Jihoz' },
  { key: 'loc_markaz', label: 'Hudud: Toshkent markazi', unitLabel: 'tuman/qishloqqa nisbatan', group: 'Joylashuv' },
  { key: 'loc_orta', label: "Hudud: Toshkent o'rta tumanlari", unitLabel: 'tuman/qishloqqa nisbatan', group: 'Joylashuv' },
  { key: 'loc_chekka', label: 'Hudud: Toshkent chekka tumanlari', unitLabel: 'tuman/qishloqqa nisbatan', group: 'Joylashuv' },
  { key: 'loc_viloyat', label: 'Hudud: Viloyat markazlari', unitLabel: 'tuman/qishloqqa nisbatan', group: 'Joylashuv' },
  { key: 'prox_metro', label: "Joylashuv: Metro / yo'lga yaqin", unitLabel: "ichki ko'chaga nisbatan", group: 'Joylashuv' },
  { key: 'prox_qulay', label: 'Joylashuv: Qulay mahalla', unitLabel: "ichki ko'chaga nisbatan", group: 'Joylashuv' },
  { key: 'type_yangi', label: 'Uy turi: Kvartira (Yangi bino)', unitLabel: 'ikkilamchiga nisbatan', group: 'Holat' },
  { key: 'type_hovli', label: 'Uy turi: Hovli / Xususiy uy', unitLabel: 'ikkilamchiga nisbatan', group: 'Holat' },
  { key: 'cond_yevro', label: "Ta'mir: Yevro / Zamonaviy", unitLabel: "ta'mirsizga nisbatan", group: 'Holat' },
  { key: 'cond_orta', label: "Ta'mir: O'rta holat", unitLabel: "ta'mirsizga nisbatan", group: 'Holat' },
  { key: 'age_yangi', label: 'Bino yoshi: Yangi (0–5 yil)', unitLabel: 'eski binoga nisbatan', group: 'Holat' },
  { key: 'middle_floor', label: 'Qulay o‘rta qavat (2–6 qavat)', unitLabel: '1- yoki oxirgi qavatdan farqi', group: 'Holat' },
];

export function isOptimalFloor(input: HouseInput): number {
  if (input.propertyType === 'hovli') return 0;
  if (input.floor >= 2 && input.floor <= 6 && input.floor < input.totalFloors) {
    return 1;
  }
  return 0;
}

export function extractFeatureVector(input: HouseInput): number[] {
  return [
    1, // intercept
    input.area,
    input.rooms,
    input.furnished ? 1 : 0,
    input.locationTier === 'markaz' ? 1 : 0,
    input.locationTier === 'orta_tuman' ? 1 : 0,
    input.locationTier === 'chekka_tuman' ? 1 : 0,
    input.locationTier === 'viloyat_markazi' ? 1 : 0,
    input.proximity === 'metro_markaz' ? 1 : 0,
    input.proximity === 'qulay_mahalla' ? 1 : 0,
    input.propertyType === 'kvartira_yangi' ? 1 : 0,
    input.propertyType === 'hovli' ? 1 : 0,
    input.condition === 'yevro' ? 1 : 0,
    input.condition === 'orta' ? 1 : 0,
    input.buildingAge === 'yangi' ? 1 : 0,
    isOptimalFloor(input),
  ];
}

// Solves A * x = b using Gaussian elimination with partial pivoting
function solveLinearSystem(A: number[][], b: number[]): number[] {
  const n = A.length;
  const M = A.map((row, i) => [...row, b[i]]);

  for (let col = 0; col < n; col++) {
    let maxRow = col;
    let maxVal = Math.abs(M[col][col]);
    for (let row = col + 1; row < n; row++) {
      const val = Math.abs(M[row][col]);
      if (val > maxVal) {
        maxVal = val;
        maxRow = row;
      }
    }

    if (maxRow !== col) {
      const tmp = M[col];
      M[col] = M[maxRow];
      M[maxRow] = tmp;
    }

    const pivot = M[col][col];
    if (Math.abs(pivot) < 1e-10) {
      continue;
    }

    for (let j = col; j <= n; j++) {
      M[col][j] /= pivot;
    }

    for (let row = 0; row < n; row++) {
      if (row !== col && Math.abs(M[row][col]) > 1e-12) {
        const factor = M[row][col];
        for (let j = col; j <= n; j++) {
          M[row][j] -= factor * M[col][j];
        }
      }
    }
  }

  return M.map((row) => (Number.isFinite(row[n]) ? row[n] : 0));
}

export interface TrainedLinearModel {
  weights: number[];
  r2: number;
  adjustedR2: number;
  rmse: number;
  mae: number;
  sampleCount: number;
  featureCount: number;
  meanPrice: number;
  predictions: {
    id: string;
    actual: number;
    predicted: number;
    residual: number;
  }[];
  furnishedDeltaUsd: number;
}

export interface PredictionContribution {
  key: string;
  label: string;
  valueDisplay: string;
  weight: number;
  contributionUsd: number;
}

export interface DualPredictionResult {
  furnishedUsd: number;
  unfurnishedUsd: number;
  furnitureDifferenceUsd: number;
  furniturePercentageLift: number;
  furnishedPerSqm: number;
  unfurnishedPerSqm: number;
  confidenceMarginUsd: number;
  contributionsFurnished: PredictionContribution[];
  contributionsUnfurnished: PredictionContribution[];
}

export function trainLinearRegressionModel(records: HouseRecord[]): TrainedLinearModel {
  const n = records.length;
  const p = FEATURE_SPECS.length;

  if (n < 3) {
    const fallbackWeights = new Array(p).fill(0);
    return {
      weights: fallbackWeights,
      r2: 0,
      adjustedR2: 0,
      rmse: 0,
      mae: 0,
      sampleCount: n,
      featureCount: p - 1,
      meanPrice: 0,
      predictions: [],
      furnishedDeltaUsd: 0,
    };
  }

  const X = records.map((r) => extractFeatureVector(r));
  const y = records.map((r) => r.priceUsd);

  // Compute X^T * X + small ridge epsilon (1e-4 on non-intercepts) for numerical stability if user deletes records
  const XtX: number[][] = Array.from({ length: p }, () => new Array(p).fill(0));
  const Xty: number[] = new Array(p).fill(0);

  for (let i = 0; i < n; i++) {
    const xi = X[i];
    const yi = y[i];
    for (let j = 0; j < p; j++) {
      Xty[j] += xi[j] * yi;
      for (let k = 0; k < p; k++) {
        XtX[j][k] += xi[j] * xi[k];
      }
    }
  }

  for (let j = 1; j < p; j++) {
    XtX[j][j] += 1e-4;
  }

  const weights = solveLinearSystem(XtX, Xty);

  const meanPrice = y.reduce((acc, val) => acc + val, 0) / n;
  let ssRes = 0;
  let ssTot = 0;
  let absErrSum = 0;

  const predictions = records.map((record, i) => {
    const xi = X[i];
    const pred = xi.reduce((acc, val, idx) => acc + val * weights[idx], 0);
    const actual = record.priceUsd;
    const residual = actual - pred;
    ssRes += residual * residual;
    ssTot += (actual - meanPrice) * (actual - meanPrice);
    absErrSum += Math.abs(residual);

    return {
      id: record.id,
      actual,
      predicted: pred,
      residual,
    };
  });

  const r2 = ssTot > 0 ? Math.max(0, Math.min(1, 1 - ssRes / ssTot)) : 0;
  const dfDenom = Math.max(1, n - p);
  const adjustedR2 =
    n > p && ssTot > 0
      ? Math.max(0, 1 - ((1 - r2) * (n - 1)) / dfDenom)
      : r2;
  const rmse = Math.sqrt(ssRes / n);
  const mae = absErrSum / n;

  return {
    weights,
    r2,
    adjustedR2,
    rmse,
    mae,
    sampleCount: n,
    featureCount: p - 1,
    meanPrice,
    predictions,
    furnishedDeltaUsd: weights[3] ?? 0,
  };
}

function getValueDisplay(key: string, input: HouseInput): string {
  switch (key) {
    case 'intercept':
      return '1';
    case 'area':
      return `${input.area} m²`;
    case 'rooms':
      return `${input.rooms} xona`;
    case 'furnished':
      return input.furnished ? 'Ha (1)' : "Yo'q (0)";
    case 'loc_markaz':
      return input.locationTier === 'markaz' ? 'Tanlangan (1)' : '0';
    case 'loc_orta':
      return input.locationTier === 'orta_tuman' ? 'Tanlangan (1)' : '0';
    case 'loc_chekka':
      return input.locationTier === 'chekka_tuman' ? 'Tanlangan (1)' : '0';
    case 'loc_viloyat':
      return input.locationTier === 'viloyat_markazi' ? 'Tanlangan (1)' : '0';
    case 'prox_metro':
      return input.proximity === 'metro_markaz' ? 'Tanlangan (1)' : '0';
    case 'prox_qulay':
      return input.proximity === 'qulay_mahalla' ? 'Tanlangan (1)' : '0';
    case 'type_yangi':
      return input.propertyType === 'kvartira_yangi' ? 'Tanlangan (1)' : '0';
    case 'type_hovli':
      return input.propertyType === 'hovli' ? 'Tanlangan (1)' : '0';
    case 'cond_yevro':
      return input.condition === 'yevro' ? 'Tanlangan (1)' : '0';
    case 'cond_orta':
      return input.condition === 'orta' ? 'Tanlangan (1)' : '0';
    case 'age_yangi':
      return input.buildingAge === 'yangi' ? 'Tanlangan (1)' : '0';
    case 'middle_floor':
      return isOptimalFloor(input) === 1 ? 'Ha (1)' : "Yo'q (0)";
    default:
      return '0';
  }
}

export function predictSingle(
  model: TrainedLinearModel,
  input: HouseInput
): { priceUsd: number; contributions: PredictionContribution[] } {
  const vec = extractFeatureVector(input);
  let rawSum = 0;
  const contributions: PredictionContribution[] = FEATURE_SPECS.map((spec, idx) => {
    const contrib = vec[idx] * model.weights[idx];
    rawSum += contrib;
    return {
      key: spec.key,
      label: spec.label,
      valueDisplay: getValueDisplay(spec.key, input),
      weight: model.weights[idx],
      contributionUsd: contrib,
    };
  });

  return {
    priceUsd: Math.max(8000, Math.round(rawSum / 100) * 100),
    contributions,
  };
}

export function predictDual(
  model: TrainedLinearModel,
  baseInput: Omit<HouseInput, 'furnished'>
): DualPredictionResult {
  const furnishedRes = predictSingle(model, { ...baseInput, furnished: true });
  const unfurnishedRes = predictSingle(model, { ...baseInput, furnished: false });

  const diff = furnishedRes.priceUsd - unfurnishedRes.priceUsd;
  const pct =
    unfurnishedRes.priceUsd > 0 ? (diff / unfurnishedRes.priceUsd) * 100 : 0;

  return {
    furnishedUsd: furnishedRes.priceUsd,
    unfurnishedUsd: unfurnishedRes.priceUsd,
    furnitureDifferenceUsd: diff,
    furniturePercentageLift: pct,
    furnishedPerSqm: Math.round(furnishedRes.priceUsd / Math.max(1, baseInput.area)),
    unfurnishedPerSqm: Math.round(unfurnishedRes.priceUsd / Math.max(1, baseInput.area)),
    confidenceMarginUsd: Math.round((model.rmse * 1.25) / 100) * 100,
    contributionsFurnished: furnishedRes.contributions,
    contributionsUnfurnished: unfurnishedRes.contributions,
  };
}

export function compareLocationsForHouse(
  model: TrainedLinearModel,
  baseInput: Omit<HouseInput, 'furnished'>
): {
  locationTier: LocationTier;
  furnishedUsd: number;
  unfurnishedUsd: number;
  differenceUsd: number;
}[] {
  const tiers: LocationTier[] = [
    'markaz',
    'orta_tuman',
    'chekka_tuman',
    'viloyat_markazi',
    'tuman_qishloq',
  ];

  return tiers.map((tier) => {
    const res = predictDual(model, { ...baseInput, locationTier: tier });
    return {
      locationTier: tier,
      furnishedUsd: res.furnishedUsd,
      unfurnishedUsd: res.unfurnishedUsd,
      differenceUsd: res.furnitureDifferenceUsd,
    };
  });
}

export function formatUsd(amount: number): string {
  const sign = amount < 0 ? '-' : '';
  return `${sign}$${Math.abs(Math.round(amount)).toLocaleString('en-US')}`;
}

export function formatUzs(usdAmount: number, usdToUzsRate: number): string {
  const uzs = Math.round((usdAmount * usdToUzsRate) / 1000000);
  if (uzs >= 1000) {
    const mlrd = (uzs / 1000).toFixed(2);
    return `${mlrd} mlrd so'm`;
  }
  return `${uzs.toLocaleString('en-US')} mln so'm`;
}
