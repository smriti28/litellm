"use client";

import { useId, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Combobox, ComboboxContent, ComboboxEmpty, ComboboxInput, ComboboxItem, ComboboxList } from "@/components/ui/combobox";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { type ModelRouterRankModels, listModelRouterRankModels } from "@/components/networking";
import {
  emptyModelRouterRankConfig,
  FOUNDRY_RANK_MODES,
  type ModelRouterRankConfig,
  isFoundryProjectEndpoint,
  isSecretReference,
} from "./model_router_rank_config";
import {
  type AutoRouterCreated,
  handleAddModelRouterRankSubmit,
  type SwitchyardModelInfo,
} from "./handle_add_auto_router_submit";

interface FieldsProps {
  accessToken: string;
  value: ModelRouterRankConfig;
  onChange: (update: (current: ModelRouterRankConfig) => ModelRouterRankConfig) => void;
}

/** The deployed model groups Rank can rank, the ones it cannot, and everything the default model may be. */
export const splitDeployedModels = (catalog: ModelRouterRankModels) => {
  const { supported, unsupported } = catalog;
  return { supported, unsupported, deployed: [...supported, ...unsupported] };
};

/** Keeps only choices the latest catalog still allows, so a reload never leaves a stale selection behind. */
export const reconcileWithCatalog = (config: ModelRouterRankConfig, catalog: ModelRouterRankModels): ModelRouterRankConfig => {
  const { supported, deployed } = splitDeployedModels(catalog);
  return {
    ...config,
    models: config.models.filter((model) => supported.includes(model)),
    defaultModel: deployed.includes(config.defaultModel) ? config.defaultModel : "",
  };
};

export function ModelRouterRankFields({ accessToken, value, onChange }: FieldsProps) {
  const { t } = useTranslation();
  const id = useId();
  const set = (patch: Partial<ModelRouterRankConfig>) => onChange((current) => ({ ...current, ...patch }));
  const load = useMutation({
    mutationFn: () =>
      listModelRouterRankModels(accessToken, {
        project_endpoint: value.projectEndpoint.trim(),
        ...(value.apiKey.trim() ? { api_key: value.apiKey.trim() } : {}),
      }),
    onSuccess: (catalog) => onChange((current) => reconcileWithCatalog(current, catalog)),
  });
  const keyIsReference = isSecretReference(value.apiKey);
  const catalog = load.data ? splitDeployedModels(load.data) : null;
  const [modelQuery, setModelQuery] = useState("");
  const matchesQuery = (model: string) => model.toLowerCase().includes(modelQuery.trim().toLowerCase());
  const shownSupported = catalog?.supported.filter(matchesQuery) ?? [];
  const shownUnsupported = catalog?.unsupported.filter(matchesQuery) ?? [];
  const toggle = (model: string, checked: boolean) =>
    onChange((current) => ({
      ...current,
      models: checked ? [...current.models, model] : current.models.filter((chosen) => chosen !== model),
    }));

  return (
    <div className="space-y-6">
      <p className="text-sm text-muted-foreground">{t("addModel.modelRouterRankForm.description")}</p>

      <div className="grid gap-4 sm:grid-cols-2">
        <div className="space-y-2">
          <Label htmlFor={`${id}-endpoint`}>{t("addModel.modelRouterRankForm.projectEndpoint")}</Label>
          <Input
            id={`${id}-endpoint`}
            placeholder="https://<resource>.services.ai.azure.com/api/projects/<project>"
            value={value.projectEndpoint}
            onChange={(event) => set({ projectEndpoint: event.target.value })}
          />
        </div>
        <div className="space-y-2">
          <Label htmlFor={`${id}-key`}>{t("addModel.modelRouterRankForm.apiKey")}</Label>
          <Input
            id={`${id}-key`}
            type="password"
            autoComplete="off"
            placeholder={t("addModel.modelRouterRankForm.apiKeyPlaceholder")}
            value={value.apiKey}
            onChange={(event) => set({ apiKey: event.target.value })}
          />
          <p className="text-xs text-muted-foreground">
            {t(keyIsReference ? "addModel.modelRouterRankForm.envKeyLoadHint" : "addModel.modelRouterRankForm.apiKeyHelp")}
          </p>
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-3">
        <Button
          type="button"
          variant="outline"
          disabled={!isFoundryProjectEndpoint(value.projectEndpoint) || keyIsReference || load.isPending}
          onClick={() => load.mutate()}
        >
          {load.isPending ? t("addModel.modelRouterRankForm.loadingModels") : t("addModel.modelRouterRankForm.loadModels")}
        </Button>
        {catalog && (
          <span className="text-sm text-muted-foreground">
            {t("addModel.modelRouterRankForm.supportedCount", {
              supported: catalog.supported.length,
              deployed: catalog.deployed.length,
            })}
          </span>
        )}
      </div>
      {load.isError && (
        <p role="alert" className="text-sm text-destructive">
          {load.error instanceof Error ? load.error.message : t("addModel.modelRouterRankForm.loadFailed")}
        </p>
      )}

      {catalog && (
        <fieldset className="space-y-3">
          <legend className="flex w-full items-center justify-between gap-3 text-sm font-medium">
            {t("addModel.modelRouterRankForm.models")}
            <span className="flex gap-2">
              <Button type="button" variant="ghost" size="sm" onClick={() => set({ models: catalog.supported })}>
                {t("addModel.modelRouterRankForm.selectAll")}
              </Button>
              <Button type="button" variant="ghost" size="sm" onClick={() => set({ models: [] })}>
                {t("addModel.modelRouterRankForm.clear")}
              </Button>
            </span>
          </legend>
          <p className="text-xs text-muted-foreground">{t("addModel.modelRouterRankForm.modelsHelp")}</p>
          <Input
            type="search"
            aria-label={t("addModel.modelRouterRankForm.searchModels")}
            placeholder={t("addModel.modelRouterRankForm.searchModels")}
            value={modelQuery}
            onChange={(event) => setModelQuery(event.target.value)}
          />
          <div className="grid max-h-64 grid-cols-2 gap-2 overflow-y-auto rounded-lg border p-3">
            {shownSupported.length + shownUnsupported.length === 0 && (
              <p className="col-span-2 text-sm text-muted-foreground">{t("addModel.modelRouterRankForm.noModelsMatch")}</p>
            )}
            {shownSupported.map((model) => (
              <Label key={model} className="items-start gap-2 font-normal">
                <Checkbox
                  checked={value.models.includes(model)}
                  onCheckedChange={(checked) => toggle(model, checked === true)}
                />
                <span className="block">{model}</span>
              </Label>
            ))}
            {shownUnsupported.map((model) => (
              <Label key={model} className="items-start gap-2 font-normal text-muted-foreground">
                <Checkbox checked={false} disabled />
                <span>
                  <span className="block">{model}</span>
                  <span className="block text-xs">{t("addModel.modelRouterRankForm.notInCatalog")}</span>
                </span>
              </Label>
            ))}
          </div>
        </fieldset>
      )}

      {catalog && (
        <div className="grid gap-4 sm:grid-cols-3">
          <div className="space-y-2">
            <Label htmlFor={`${id}-default`}>{t("addModel.modelRouterRankForm.defaultModel")}</Label>
            <Combobox
              items={catalog.deployed}
              value={value.defaultModel || null}
              onValueChange={(next: string | null) => set({ defaultModel: next ?? "" })}
            >
              <ComboboxInput
                id={`${id}-default`}
                placeholder={t("addModel.modelRouterRankForm.selectDefaultModel")}
                className="w-full"
              />
              <ComboboxContent>
                <ComboboxEmpty>{t("addModel.modelRouterRankForm.noModelsMatch")}</ComboboxEmpty>
                <ComboboxList>
                  {(model: string) => (
                    <ComboboxItem key={model} value={model}>
                      {model}
                    </ComboboxItem>
                  )}
                </ComboboxList>
              </ComboboxContent>
            </Combobox>
            <p className="text-xs text-muted-foreground">{t("addModel.modelRouterRankForm.defaultModelHelp")}</p>
          </div>
          <div className="space-y-2">
            <Label htmlFor={`${id}-mode`}>{t("addModel.modelRouterRankForm.mode")}</Label>
            <Select
              items={FOUNDRY_RANK_MODES.map((mode) => ({
                value: mode,
                label: t(`addModel.modelRouterRankForm.modes.${mode}`),
              }))}
              value={value.mode}
              onValueChange={(next) => {
                if (FOUNDRY_RANK_MODES.includes(next as never)) set({ mode: next as ModelRouterRankConfig["mode"] });
              }}
            >
              <SelectTrigger id={`${id}-mode`} className="w-full">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {FOUNDRY_RANK_MODES.map((mode) => (
                  <SelectItem key={mode} value={mode}>
                    {t(`addModel.modelRouterRankForm.modes.${mode}`)}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
          <div className="space-y-2">
            <Label htmlFor={`${id}-candidates`}>{t("addModel.modelRouterRankForm.maxCandidate")}</Label>
            <Select
              items={["1", "2", "3"].map((count) => ({ value: count, label: count }))}
              value={String(value.maxCandidate)}
              onValueChange={(next) => {
                if (next === "1" || next === "2" || next === "3") set({ maxCandidate: Number(next) as 1 | 2 | 3 });
              }}
            >
              <SelectTrigger id={`${id}-candidates`} className="w-full">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {["1", "2", "3"].map((count) => (
                  <SelectItem key={count} value={count}>
                    {count}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            <p className="text-xs text-muted-foreground">{t("addModel.modelRouterRankForm.maxCandidateHelp")}</p>
          </div>
        </div>
      )}

      {catalog && (
        <details className="rounded-lg border p-4">
          <summary className="cursor-pointer text-sm font-medium">{t("addModel.modelRouterRankForm.advanced")}</summary>
          <div className="mt-4 grid gap-4 sm:grid-cols-3">
            <div className="space-y-2">
              <Label htmlFor={`${id}-require`}>{t("addModel.modelRouterRankForm.requireParameters")}</Label>
              <Select
                items={[
                  { value: "true", label: t("addModel.modelRouterRankForm.true") },
                  { value: "false", label: t("addModel.modelRouterRankForm.false") },
                ]}
                value={String(value.requireParameters)}
                onValueChange={(next) => set({ requireParameters: next === "true" })}
              >
                <SelectTrigger id={`${id}-require`} className="w-full">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="true">{t("addModel.modelRouterRankForm.true")}</SelectItem>
                  <SelectItem value="false">{t("addModel.modelRouterRankForm.false")}</SelectItem>
                </SelectContent>
              </Select>
              <p className="text-xs text-muted-foreground">{t("addModel.modelRouterRankForm.requireParametersHelp")}</p>
            </div>
            <div className="space-y-2">
              <Label htmlFor={`${id}-timeout`}>{t("addModel.modelRouterRankForm.timeout")}</Label>
              <Input
                id={`${id}-timeout`}
                type="number"
                min={0.1}
                max={60}
                step={0.5}
                value={value.timeout}
                onChange={(event) => set({ timeout: Number(event.target.value) })}
              />
              <p className="text-xs text-muted-foreground">{t("addModel.modelRouterRankForm.timeoutHelp")}</p>
            </div>
            <div className="space-y-2">
              <Label htmlFor={`${id}-affinity`}>{t("addModel.modelRouterRankForm.sessionAffinity")}</Label>
              <Select
                items={[
                  { value: "none", label: t("addModel.modelRouterRankForm.none") },
                  { value: "adaptive", label: t("addModel.modelRouterRankForm.adaptive") },
                ]}
                value={value.sessionAffinity}
                onValueChange={(next) => set({ sessionAffinity: next === "adaptive" ? "adaptive" : "none" })}
              >
                <SelectTrigger id={`${id}-affinity`} className="w-full">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="none">{t("addModel.modelRouterRankForm.none")}</SelectItem>
                  <SelectItem value="adaptive">{t("addModel.modelRouterRankForm.adaptive")}</SelectItem>
                </SelectContent>
              </Select>
              <p className="text-xs text-muted-foreground">{t("addModel.modelRouterRankForm.sessionAffinityHelp")}</p>
            </div>
          </div>
        </details>
      )}
    </div>
  );
}

/** A strategy card that also deselects another card with its own form when it is picked. */
export const withDeselect = <T extends { onSelect: () => void }>(
  option: T | undefined,
  deselect: () => void,
): T | undefined =>
  option && {
    ...option,
    onSelect: () => {
      deselect();
      option.onSelect();
    },
  };

/** The Model Router Rank card for the Add Auto Router dialog. Proxy admins only, like Switchyard. */
export function useModelRouterRankOption(accessToken: string, enabled: boolean) {
  const [selected, setSelected] = useState(false);
  const [config, setConfig] = useState(emptyModelRouterRankConfig);
  return {
    selected,
    deselect: () => setSelected(false),
    option: (onSelect: () => void) =>
      enabled
        ? {
            selected,
            onSelect: () => {
              onSelect();
              setSelected(true);
            },
            fields: <ModelRouterRankFields accessToken={accessToken} value={config} onChange={setConfig} />,
          }
        : undefined,
    submit: (name: string, modelInfo: SwitchyardModelInfo, resetForm: () => void, onSuccess: AutoRouterCreated) =>
      handleAddModelRouterRankSubmit(
        { name, config, modelInfo },
        accessToken,
        () => {
          resetForm();
          setConfig(emptyModelRouterRankConfig);
        },
        onSuccess,
      ),
  };
}
