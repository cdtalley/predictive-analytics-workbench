export function fmtMetric(value: number | null | undefined, digits = 4): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "n/a";
  return value.toFixed(digits);
}

export function fmtDollars(value: number): string {
  const abs = Math.abs(value);
  const sign = value < 0 ? "-" : "";
  if (abs >= 1_000_000) return `${sign}$${(abs / 1_000_000).toFixed(2)}M`;
  if (abs >= 1_000) return `${sign}$${(abs / 1_000).toFixed(1)}k`;
  return `${sign}$${abs.toFixed(0)}`;
}

export function stageLabel(stage: string): string {
  switch (stage) {
    case "raw_baseline":
      return "Raw baseline";
    case "plus_temporal":
      return "+ Temporal / lag";
    case "plus_interaction_oof":
      return "+ Interaction / OOF";
    case "plus_calibration":
      return "+ Calibration";
    default:
      return stage;
  }
}

export function computeRoiAtThreshold(
  yTrue: number[],
  yProb: number[],
  threshold: number,
  config: {
    false_positive_cost: number;
    false_negative_cost: number;
    true_positive_savings: number;
    intervention_success_rate: number;
    population_size: number;
  },
) {
  let tp = 0;
  let fp = 0;
  let fn = 0;
  let tn = 0;
  for (let i = 0; i < yTrue.length; i++) {
    const hat = yProb[i] >= threshold ? 1 : 0;
    if (hat === 1 && yTrue[i] === 1) tp += 1;
    else if (hat === 1 && yTrue[i] === 0) fp += 1;
    else if (hat === 0 && yTrue[i] === 1) fn += 1;
    else tn += 1;
  }
  const n = Math.max(yTrue.length, 1);
  const scale = config.population_size / n;
  const tpS = tp * scale;
  const fpS = fp * scale;
  const fnS = fn * scale;
  const gross = config.true_positive_savings * config.intervention_success_rate * tpS;
  const intervention = config.false_positive_cost * (fpS + tpS);
  const missed = config.false_negative_cost * fnS;
  const net = gross - intervention - missed;
  return {
    threshold,
    tp,
    fp,
    fn,
    tn,
    precision: tp + fp ? tp / (tp + fp) : null,
    recall: tp + fn ? tp / (tp + fn) : null,
    gross,
    intervention,
    missed,
    net,
  };
}
