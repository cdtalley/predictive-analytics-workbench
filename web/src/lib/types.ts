export type VerticalId = "supply_chain" | "churn" | "healthcare";

export interface MetricMap {
  [key: string]: number | null | undefined;
}

export interface AblationStage {
  stage: string;
  description: string;
  feature_groups: string[];
  n_features: number;
  features: string[];
  metrics: MetricMap;
  lift_vs_previous_primary: number | null;
  primary_metric: string;
}

export interface RoiPoint {
  threshold: number;
  true_positives: number;
  false_positives: number;
  false_negatives: number;
  true_negatives: number;
  precision: number | null;
  recall: number | null;
  gross_savings: number;
  intervention_cost: number;
  missed_cost: number;
  net_dollars: number;
  config: {
    false_positive_cost: number;
    false_negative_cost: number;
    true_positive_savings: number;
    intervention_success_rate: number;
    population_size: number;
  };
}

export interface ShapDriver {
  feature: string;
  shap_value: number;
  feature_value: number;
}

export interface VerticalArtifact {
  vertical: VerticalId;
  problem: {
    title: string;
    client_problem: string;
    what_results_mean: string;
  };
  provenance: {
    vertical: string;
    data_source: string;
    n_rows: number;
    n_columns: number;
    target_col: string;
    time_col: string;
    entity_col: string;
    note?: string;
    clearly_labeled?: boolean;
    generator?: string;
    seed?: number;
    license_note?: string;
    url?: string;
  };
  task: "classification" | "regression";
  final_metrics: MetricMap;
  leakage_comparison: {
    protocol: { leak_free: string; leaky: string };
    leak_free_metrics: MetricMap;
    leaky_metrics: MetricMap;
    inflation: Record<
      string,
      { leak_free: number; leaky: number; abs_delta_leaky_minus_leakfree: number }
    >;
    cutoffs: { train_end: string; valid_end: string };
    n_train: number;
    n_valid: number;
    n_test: number;
  };
  ablation: {
    primary_metric: string;
    stages: AblationStage[];
  };
  shap: {
    global_importance: { feature: string; importance: number }[];
    local_waterfalls: {
      entity_id: string | null;
      label: number | null;
      base_value: number;
      drivers: ShapDriver[];
    }[];
    backend: string;
    note: string | null;
  };
  roi: {
    curve: RoiPoint[];
    default_threshold: number;
    y_prob_sample: number[];
    y_true_sample: number[];
    note?: string;
  } | null;
  integrity: {
    metrics_source: string;
    no_fabricated_numbers: boolean;
    temporal_split: boolean;
    point_in_time_features: boolean;
  };
}

export interface IndexArtifact {
  generated_at_utc: string;
  command: string;
  verticals: Record<
    string,
    {
      path: string;
      data_source: string;
      task: string;
      n_rows: number;
      final_metrics: MetricMap;
    }
  >;
  integrity: { rule: string };
}
