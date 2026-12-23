import i18n from "@/i18n/i18n";

export const FOUNDRY_RANK_MODEL = "auto_router/model_router_rank";
export const FOUNDRY_RANK_MODES = ["quality", "balanced", "cost"] as const;
export const FOUNDRY_RANK_DEFAULT_TIMEOUT = 3;

export type ModelRouterRankMode = (typeof FOUNDRY_RANK_MODES)[number];

/** What the Model Router Rank form edits. Maps one to one onto `model_router_rank_config`. */
export interface ModelRouterRankConfig {
  projectEndpoint: string;
  /** A pasted key or an `os.environ/NAME` reference. Empty means the proxy authenticates with Entra ID. */
  apiKey: string;
  /** Model group names, all from the proxy's Rank-supported deployments. */
  models: string[];
  defaultModel: string;
  mode: ModelRouterRankMode;
  maxCandidate: 1 | 2 | 3;
  requireParameters: boolean;
  timeout: number;
  sessionAffinity: "adaptive" | "none";
}

export const emptyModelRouterRankConfig: ModelRouterRankConfig = {
  projectEndpoint: "",
  apiKey: "",
  models: [],
  defaultModel: "",
  mode: "balanced",
  maxCandidate: 3,
  requireParameters: true,
  timeout: FOUNDRY_RANK_DEFAULT_TIMEOUT,
  sessionAffinity: "none",
};

export const isFoundryProjectEndpoint = (endpoint: string): boolean => endpoint.trim().startsWith("https://");
// The proxy rejects secret references in request bodies, so these keys can be saved but not used to load models.
export const isSecretReference = (apiKey: string): boolean => apiKey.trim().startsWith("os.environ/");

/** Why the form cannot be saved yet, or null when it can. */
export const modelRouterRankSaveError = (name: string, config: ModelRouterRankConfig): string | null => {
  if (!name.trim()) return i18n.t("addModel.modelRouterRankForm.errors.name");
  if (!isFoundryProjectEndpoint(config.projectEndpoint)) return i18n.t("addModel.modelRouterRankForm.errors.endpoint");
  if (config.models.length === 0) return i18n.t("addModel.modelRouterRankForm.errors.models");
  if (!config.defaultModel) return i18n.t("addModel.modelRouterRankForm.errors.defaultModel");
  if (!(config.timeout > 0 && config.timeout <= 60)) return i18n.t("addModel.modelRouterRankForm.errors.timeout");
  return null;
};

/** The `/model/new` body for an `auto_router/model_router_rank` deployment. The default timeout is omitted. */
export const modelRouterRankPayload = (name: string, config: ModelRouterRankConfig) => {
  const apiKey = config.apiKey.trim();
  return {
    model_name: name.trim(),
    litellm_params: {
      model: FOUNDRY_RANK_MODEL,
      model_router_rank_default_model: config.defaultModel,
      model_router_rank_config: {
        project_endpoint: config.projectEndpoint.trim(),
        ...(apiKey ? { api_key: apiKey } : {}),
        ...(config.timeout === FOUNDRY_RANK_DEFAULT_TIMEOUT ? {} : { timeout: config.timeout }),
        routing_config: {
          models: config.models,
          mode: config.mode,
          max_candidate: config.maxCandidate,
          require_parameters: config.requireParameters,
          session_affinity: { strategy: config.sessionAffinity },
        },
      },
    },
  };
};
