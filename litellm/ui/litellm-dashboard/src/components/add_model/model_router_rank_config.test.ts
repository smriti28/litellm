import { describe, expect, it } from "vitest";

import { reconcileWithCatalog } from "./ModelRouterRankForm";
import {
  emptyModelRouterRankConfig,
  type ModelRouterRankConfig,
  modelRouterRankPayload,
  modelRouterRankSaveError,
} from "./model_router_rank_config";

const ready: ModelRouterRankConfig = {
  ...emptyModelRouterRankConfig,
  projectEndpoint: " https://example.services.ai.azure.com/api/projects/demo ",
  models: ["gpt-5.1", "claude-sonnet-5"],
  defaultModel: "gpt-5-mini",
};

describe("modelRouterRankPayload", () => {
  it("builds a model_router_rank deployment that sends require_parameters=true and no session affinity by default", () => {
    expect(modelRouterRankPayload(" model-router-rank ", ready)).toEqual({
      model_name: "model-router-rank",
      litellm_params: {
        model: "auto_router/model_router_rank",
        model_router_rank_default_model: "gpt-5-mini",
        model_router_rank_config: {
          project_endpoint: "https://example.services.ai.azure.com/api/projects/demo",
          routing_config: {
            models: ["gpt-5.1", "claude-sonnet-5"],
            mode: "balanced",
            max_candidate: 3,
            require_parameters: true,
            session_affinity: { strategy: "none" },
          },
        },
      },
    });
  });

  it("includes the key, a non-default timeout and the chosen require_parameters and session affinity", () => {
    const chosen: ModelRouterRankConfig = {
      ...ready,
      apiKey: "os.environ/FOUNDRY_KEY",
      timeout: 5,
      requireParameters: false,
      sessionAffinity: "adaptive",
    };
    const config = modelRouterRankPayload("r", chosen).litellm_params.model_router_rank_config;

    expect(config).toMatchObject({
      api_key: "os.environ/FOUNDRY_KEY",
      timeout: 5,
      routing_config: { require_parameters: false, session_affinity: { strategy: "adaptive" } },
    });
  });
});

describe("modelRouterRankSaveError", () => {
  it.each([
    ["no name", "", ready],
    ["a non-https endpoint", "r", { ...ready, projectEndpoint: "http://169.254.169.254" }],
    ["no models", "r", { ...ready, models: [] }],
    ["no default model", "r", { ...ready, defaultModel: "" }],
    ["a zero timeout", "r", { ...ready, timeout: 0 }],
  ])("blocks a save with %s", (_case, name, config) => {
    expect(modelRouterRankSaveError(name, config)).not.toBeNull();
  });

  it("allows a complete form", () => {
    expect(modelRouterRankSaveError("r", ready)).toBeNull();
  });
});

describe("reconcileWithCatalog", () => {
  it("drops chosen models Rank no longer supports and a default model that is no longer deployed", () => {
    const reconciled = reconcileWithCatalog(
      { ...ready, models: ["gpt-5.1", "claude-sonnet-5"], defaultModel: "retired" },
      { supported: ["gpt-5.1"], unsupported: ["claude-sonnet-5"] },
    );

    expect(reconciled.models).toEqual(["gpt-5.1"]);
    expect(reconciled.defaultModel).toBe("");
  });

  it("keeps a default model that is deployed but not rankable", () => {
    const reconciled = reconcileWithCatalog(
      { ...ready, defaultModel: "in-house" },
      { supported: ["gpt-5.1"], unsupported: ["in-house"] },
    );

    expect(reconciled.defaultModel).toBe("in-house");
  });
});
