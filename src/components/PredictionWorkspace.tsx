import React, { useMemo, useState } from 'react';
import {
  ArrowRight,
  Building2,
  Check,
  Home,
  MapPin,
  Package,
  PackageOpen,
  RotateCcw,
} from 'lucide-react';
import {
  AGE_OPTIONS,
  BuildingAge,
  CONDITION_OPTIONS,
  ConditionLevel,
  HouseInput,
  LOCATION_OPTIONS,
  LocationTier,
  PROPERTY_TYPE_OPTIONS,
  PROXIMITY_OPTIONS,
  PropertyType,
  ProximityLevel,
  QUICK_PRESETS,
} from '../data/housingDataset';
import {
  TrainedLinearModel,
  compareLocationsForHouse,
  formatUsd,
  formatUzs,
  predictDual,
} from '../ml/linearRegression';

interface PredictionWorkspaceProps {
  model: TrainedLinearModel;
  input: Omit<HouseInput, 'furnished'>;
  onChangeInput: (next: Omit<HouseInput, 'furnished'>) => void;
  usdRate: number;
  onChangeUsdRate: (rate: number) => void;
  onOpenCharts: () => void;
}

export const PredictionWorkspace: React.FC<PredictionWorkspaceProps> = ({
  model,
  input,
  onChangeInput,
  usdRate,
  onChangeUsdRate,
  onOpenCharts,
}) => {
  const [breakdownMode, setBreakdownMode] = useState<'furnished' | 'unfurnished'>('furnished');
  const [showZeroContributions, setShowZeroContributions] = useState(false);

  const prediction = useMemo(() => predictDual(model, input), [model, input]);
  const locationComparison = useMemo(
    () => compareLocationsForHouse(model, input),
    [model, input]
  );

  const selectedLocationObj = LOCATION_OPTIONS.find((l) => l.value === input.locationTier);
  const selectedProximityObj = PROXIMITY_OPTIONS.find((p) => p.value === input.proximity);
  const selectedTypeObj = PROPERTY_TYPE_OPTIONS.find((t) => t.value === input.propertyType);
  const selectedCondObj = CONDITION_OPTIONS.find((c) => c.value === input.condition);

  const activeContributions =
    breakdownMode === 'furnished'
      ? prediction.contributionsFurnished
      : prediction.contributionsUnfurnished;

  const visibleContributions = showZeroContributions
    ? activeContributions
    : activeContributions.filter((c) => c.key === 'intercept' || Math.abs(c.contributionUsd) >= 1);

  const updateField = <K extends keyof Omit<HouseInput, 'furnished'>>(
    field: K,
    value: Omit<HouseInput, 'furnished'>[K]
  ) => {
    const next = { ...input, [field]: value };
    if (field === 'propertyType' && value === 'hovli') {
      next.floor = 1;
      if (next.totalFloors > 3) next.totalFloors = 2;
      if (next.area < 90) next.area = 140;
      if (next.rooms < 3) next.rooms = 4;
    }
    if (field === 'totalFloors' && next.floor > (value as number)) {
      next.floor = value as number;
    }
    onChangeInput(next);
  };

  const maxComparisonPrice = Math.max(
    ...locationComparison.map((item) => item.furnishedUsd),
    1
  );

  return (
    <div className="space-y-8">
      {/* Quick Presets Row */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between border-b border-slate-200 pb-5">
        <div>
          <h1 className="font-display text-2xl sm:text-3xl font-semibold tracking-tight text-slate-900 [text-wrap:balance]">
            Uy narxlari bashorati: jihozli va jihozsiz
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Uyning joylashuvi, maydoni va holatini kiriting — chiziqli regressiya modeli ikkala sotuv variantini real vaqtda hisoblab beradi.
          </p>
        </div>

        <div className="flex items-center gap-3 shrink-0">
          <label className="flex items-center gap-2 text-xs text-slate-600">
            <span className="whitespace-nowrap">1 USD kursi:</span>
            <input
              type="number"
              min={10000}
              max={20000}
              step={50}
              value={usdRate}
              onChange={(e) => {
                const val = Number(e.target.value);
                if (val >= 5000 && val <= 30000) onChangeUsdRate(val);
              }}
              className="w-24 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-right font-mono text-xs text-slate-900 tabular-nums focus:border-sky-600 focus:outline-none"
            />
            <span className="text-slate-500">so'm</span>
          </label>
        </div>
      </div>

      {/* Quick Presets */}
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-xs font-medium text-slate-500 mr-1">Tezkor namunalar:</span>
        {QUICK_PRESETS.map((preset) => {
          const isActive =
            preset.input.locationTier === input.locationTier &&
            preset.input.area === input.area &&
            preset.input.propertyType === input.propertyType;
          return (
            <button
              key={preset.id}
              type="button"
              onClick={() => onChangeInput({ ...preset.input })}
              className={`rounded-lg border px-3 py-1.5 text-left text-xs transition-colors whitespace-nowrap shrink-0 ${
                isActive
                  ? 'border-sky-600 bg-sky-50 text-sky-900 font-medium'
                  : 'border-slate-200 bg-white text-slate-700 hover:border-slate-300 hover:bg-slate-50'
              }`}
            >
              {preset.label}
            </button>
          );
        })}
        <button
          type="button"
          onClick={() => onChangeInput({ ...QUICK_PRESETS[0].input })}
          className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs text-slate-500 hover:text-slate-800 transition-colors whitespace-nowrap shrink-0"
          title="Standart holatga qaytarish"
        >
          <RotateCcw className="h-3.5 w-3.5" />
          Tiklash
        </button>
      </div>

      {/* Two-Column Main Split: Parameters (Left) + Dual Prediction & Analysis (Right) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
        {/* LEFT COLUMN: Input Form */}
        <section className="lg:col-span-5 rounded-xl border border-slate-200 bg-white p-6 space-y-6">
          <div className="flex items-center justify-between border-b border-slate-100 pb-4">
            <h2 className="font-display text-base font-semibold text-slate-900">
              Uy parametrlari
            </h2>
            <span className="text-xs text-slate-500 tabular-nums">
              {model.sampleCount} ta namuna asosida
            </span>
          </div>

          {/* 1. Location Tier */}
          <div className="space-y-2.5">
            <label className="flex items-center justify-between text-sm font-medium text-slate-800">
              <span className="inline-flex items-center gap-1.5">
                <MapPin className="h-4 w-4 text-sky-600" />
                Hudud va shahar joylashuvi
              </span>
            </label>
            <div className="space-y-2">
              {LOCATION_OPTIONS.map((opt) => {
                const selected = input.locationTier === opt.value;
                return (
                  <button
                    key={opt.value}
                    type="button"
                    onClick={() => updateField('locationTier', opt.value as LocationTier)}
                    className={`w-full rounded-lg border px-3.5 py-2.5 text-left transition-colors ${
                      selected
                        ? 'border-sky-600 bg-sky-50/70'
                        : 'border-slate-200 bg-white hover:border-slate-300 hover:bg-slate-50/60'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span
                        className={`text-sm font-medium ${
                          selected ? 'text-sky-950' : 'text-slate-900'
                        }`}
                      >
                        {opt.label}
                      </span>
                      {selected && <Check className="h-4 w-4 text-sky-600 shrink-0" />}
                    </div>
                    <p className="mt-0.5 text-xs text-slate-500">{opt.examples}</p>
                  </button>
                );
              })}
            </div>
          </div>

          {/* 2. Proximity / Neighborhood quality */}
          <div className="space-y-2 pt-2 border-t border-slate-100">
            <label className="block text-sm font-medium text-slate-800">
              Joylashuv qulayligi (infratuzilma)
            </label>
            <div className="grid grid-cols-1 gap-2">
              {PROXIMITY_OPTIONS.map((opt) => {
                const selected = input.proximity === opt.value;
                return (
                  <button
                    key={opt.value}
                    type="button"
                    onClick={() => updateField('proximity', opt.value as ProximityLevel)}
                    className={`rounded-lg border px-3.5 py-2 text-left transition-colors ${
                      selected
                        ? 'border-sky-600 bg-sky-50/70'
                        : 'border-slate-200 bg-white hover:border-slate-300'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span
                        className={`text-sm font-medium ${
                          selected ? 'text-sky-950' : 'text-slate-800'
                        }`}
                      >
                        {opt.label}
                      </span>
                      {selected && <Check className="h-4 w-4 text-sky-600 shrink-0" />}
                    </div>
                    <p className="text-xs text-slate-500 mt-0.5">{opt.description}</p>
                  </button>
                );
              })}
            </div>
          </div>

          {/* 3. Property Type */}
          <div className="space-y-2 pt-2 border-t border-slate-100">
            <label className="block text-sm font-medium text-slate-800">Uy turi</label>
            <div className="grid grid-cols-3 gap-1.5 rounded-lg bg-slate-100 p-1">
              {PROPERTY_TYPE_OPTIONS.map((opt) => {
                const selected = input.propertyType === opt.value;
                return (
                  <button
                    key={opt.value}
                    type="button"
                    onClick={() => updateField('propertyType', opt.value as PropertyType)}
                    className={`rounded-md px-2 py-2 text-xs font-medium transition-colors whitespace-nowrap truncate ${
                      selected
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {opt.shortLabel}
                  </button>
                );
              })}
            </div>
          </div>

          {/* 4. Area Slider */}
          <div className="space-y-2.5 pt-2 border-t border-slate-100">
            <div className="flex items-center justify-between">
              <label htmlFor="area-slider" className="text-sm font-medium text-slate-800">
                Umumiy maydon
              </label>
              <div className="flex items-center gap-1.5">
                <input
                  type="number"
                  min={25}
                  max={350}
                  value={input.area}
                  onChange={(e) => {
                    const val = Number(e.target.value);
                    if (!Number.isNaN(val)) {
                      updateField('area', Math.min(350, Math.max(20, val)));
                    }
                  }}
                  className="w-16 rounded-md border border-slate-200 px-2 py-1 text-right font-mono text-sm font-semibold text-slate-900 tabular-nums focus:border-sky-600 focus:outline-none"
                />
                <span className="text-xs font-medium text-slate-500">m²</span>
              </div>
            </div>
            <input
              id="area-slider"
              type="range"
              min={25}
              max={300}
              step={1}
              value={Math.min(300, input.area)}
              onChange={(e) => updateField('area', Number(e.target.value))}
              className="range-slider w-full"
            />
            <div className="flex justify-between text-[11px] text-slate-400 tabular-nums">
              <span>25 m²</span>
              <span>100 m²</span>
              <span>200 m²</span>
              <span>300+ m²</span>
            </div>
          </div>

          {/* 5. Rooms */}
          <div className="space-y-2 pt-2 border-t border-slate-100">
            <div className="flex items-center justify-between">
              <label className="text-sm font-medium text-slate-800">Xonalar soni</label>
              <span className="font-mono text-xs font-medium text-slate-600 tabular-nums">
                {input.rooms} xona
              </span>
            </div>
            <div className="grid grid-cols-6 gap-1.5">
              {[1, 2, 3, 4, 5, 6].map((roomCount) => {
                const selected = input.rooms === roomCount;
                return (
                  <button
                    key={roomCount}
                    type="button"
                    onClick={() => updateField('rooms', roomCount)}
                    className={`rounded-lg border py-2 font-mono text-sm font-medium transition-colors tabular-nums ${
                      selected
                        ? 'border-sky-600 bg-sky-600 text-white'
                        : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                    }`}
                  >
                    {roomCount === 6 ? '6+' : roomCount}
                  </button>
                );
              })}
            </div>
          </div>

          {/* 6. Floor & Total Floors (hidden or adapted for Hovli) */}
          <div className="grid grid-cols-2 gap-4 pt-2 border-t border-slate-100">
            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1.5">
                {input.propertyType === 'hovli' ? 'Uy qavati' : 'Qavati'}
              </label>
              <div className="flex items-center gap-2">
                <input
                  type="range"
                  min={1}
                  max={input.propertyType === 'hovli' ? 3 : input.totalFloors}
                  value={input.floor}
                  onChange={(e) => updateField('floor', Number(e.target.value))}
                  className="range-slider w-full"
                />
                <span className="w-8 text-right font-mono text-sm font-semibold text-slate-900 tabular-nums">
                  {input.floor}
                </span>
              </div>
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1.5">
                Jami qavatlar
              </label>
              <div className="flex items-center gap-2">
                <input
                  type="range"
                  min={1}
                  max={input.propertyType === 'hovli' ? 3 : 20}
                  value={input.totalFloors}
                  onChange={(e) => updateField('totalFloors', Number(e.target.value))}
                  className="range-slider w-full"
                />
                <span className="w-8 text-right font-mono text-sm font-semibold text-slate-900 tabular-nums">
                  {input.totalFloors}
                </span>
              </div>
            </div>
          </div>

          {/* 7. Condition */}
          <div className="space-y-2 pt-2 border-t border-slate-100">
            <label className="block text-sm font-medium text-slate-800">Ta'mir holati</label>
            <div className="grid grid-cols-3 gap-1.5 rounded-lg bg-slate-100 p-1">
              {CONDITION_OPTIONS.map((opt) => {
                const selected = input.condition === opt.value;
                return (
                  <button
                    key={opt.value}
                    type="button"
                    onClick={() => updateField('condition', opt.value as ConditionLevel)}
                    className={`rounded-md px-2 py-2 text-xs font-medium transition-colors whitespace-nowrap truncate ${
                      selected
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {opt.value === 'yevro'
                      ? "Yevro ta'mir"
                      : opt.value === 'orta'
                        ? "O'rta ta'mir"
                        : "Ta'mirsiz"}
                  </button>
                );
              })}
            </div>
            <p className="text-xs text-slate-500">{selectedCondObj?.description}</p>
          </div>

          {/* 8. Building Age */}
          <div className="space-y-2 pt-2 border-t border-slate-100">
            <label className="block text-sm font-medium text-slate-800">Bino qurilgan davri</label>
            <div className="grid grid-cols-3 gap-1.5 rounded-lg bg-slate-100 p-1">
              {AGE_OPTIONS.map((opt) => {
                const selected = input.buildingAge === opt.value;
                return (
                  <button
                    key={opt.value}
                    type="button"
                    onClick={() => updateField('buildingAge', opt.value as BuildingAge)}
                    className={`rounded-md px-2 py-2 text-xs font-medium transition-colors whitespace-nowrap truncate ${
                      selected
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {opt.label}
                  </button>
                );
              })}
            </div>
          </div>
        </section>

        {/* RIGHT COLUMN: Dual Prediction Output & Analysis */}
        <div className="lg:col-span-7 space-y-6">
          {/* Selected House Summary Line (Zero-pill clean metadata) */}
          <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 text-xs text-slate-600">
            <span className="font-medium text-slate-900">{selectedLocationObj?.label}</span>
            <span aria-hidden="true">·</span>
            <span>{selectedProximityObj?.label}</span>
            <span aria-hidden="true">·</span>
            <span>{selectedTypeObj?.label}</span>
            <span aria-hidden="true">·</span>
            <span className="tabular-nums">{input.area} m², {input.rooms} xona</span>
            <span aria-hidden="true">·</span>
            <span className="tabular-nums">{input.floor}/{input.totalFloors} qavat</span>
          </div>

          {/* PRIMARY RESULT: Dual Side-by-Side Comparison (Furnished vs Unfurnished) */}
          <div className="rounded-xl border border-slate-200 bg-white overflow-hidden">
            <div className="grid grid-cols-1 md:grid-cols-2 divide-y md:divide-y-0 md:divide-x divide-slate-200">
              {/* Furnished Card Section */}
              <div className="p-6 bg-sky-50/40">
                <div className="flex items-center justify-between gap-2">
                  <span className="inline-flex items-center gap-2 text-sm font-semibold text-sky-950">
                    <Package className="h-4 w-4 text-sky-600" />
                    Jihozlar bilan sotilsa
                  </span>
                  <span className="text-xs font-medium text-sky-700">Mebel va texnika</span>
                </div>

                <div className="mt-4">
                  <div className="font-display text-3xl sm:text-4xl font-bold tracking-tight text-slate-900 tabular-nums">
                    {formatUsd(prediction.furnishedUsd)}
                  </div>
                  <div className="mt-1 font-mono text-sm font-medium text-slate-600 tabular-nums">
                    ≈ {formatUzs(prediction.furnishedUsd, usdRate)}
                  </div>
                </div>

                <div className="mt-5 pt-4 border-t border-sky-200/70 flex items-center justify-between text-xs text-slate-600 tabular-nums">
                  <span>1 m² narxi: <strong className="text-slate-900">{formatUsd(prediction.furnishedPerSqm)}</strong></span>
                  <span>
                    Oraliq: {formatUsd(Math.max(8000, prediction.furnishedUsd - prediction.confidenceMarginUsd))} –{' '}
                    {formatUsd(prediction.furnishedUsd + prediction.confidenceMarginUsd)}
                  </span>
                </div>
              </div>

              {/* Unfurnished Card Section */}
              <div className="p-6 bg-white">
                <div className="flex items-center justify-between gap-2">
                  <span className="inline-flex items-center gap-2 text-sm font-semibold text-slate-900">
                    <PackageOpen className="h-4 w-4 text-slate-500" />
                    Jihozsiz sotilsa
                  </span>
                  <span className="text-xs text-slate-500">Bo'sh uy holati</span>
                </div>

                <div className="mt-4">
                  <div className="font-display text-3xl sm:text-4xl font-bold tracking-tight text-slate-900 tabular-nums">
                    {formatUsd(prediction.unfurnishedUsd)}
                  </div>
                  <div className="mt-1 font-mono text-sm font-medium text-slate-600 tabular-nums">
                    ≈ {formatUzs(prediction.unfurnishedUsd, usdRate)}
                  </div>
                </div>

                <div className="mt-5 pt-4 border-t border-slate-100 flex items-center justify-between text-xs text-slate-600 tabular-nums">
                  <span>1 m² narxi: <strong className="text-slate-900">{formatUsd(prediction.unfurnishedPerSqm)}</strong></span>
                  <span>
                    Oraliq: {formatUsd(Math.max(8000, prediction.unfurnishedUsd - prediction.confidenceMarginUsd))} –{' '}
                    {formatUsd(prediction.unfurnishedUsd + prediction.confidenceMarginUsd)}
                  </span>
                </div>
              </div>
            </div>

            {/* Marginal Furniture Difference Strip */}
            <div className="border-t border-slate-200 bg-slate-50/70 px-6 py-4 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
              <div>
                <p className="text-xs font-medium text-slate-500">
                  Jihozlar qo'shadigan qiymat (regressiya koeffitsienti β₃)
                </p>
                <p className="mt-0.5 text-sm text-slate-800">
                  Uyni mebel va maishiy texnika bilan sotish narxni o‘rtacha{' '}
                  <strong className="font-mono text-emerald-700 tabular-nums">
                    +{formatUsd(prediction.furnitureDifferenceUsd)}
                  </strong>{' '}
                  ({formatUzs(prediction.furnitureDifferenceUsd, usdRate)},{' '}
                  <span className="tabular-nums">+{prediction.furniturePercentageLift.toFixed(1)}%</span>) ga oshiradi.
                </p>
              </div>
              <button
                type="button"
                onClick={onOpenCharts}
                className="inline-flex items-center gap-1.5 text-xs font-medium text-sky-700 hover:text-sky-900 transition-colors whitespace-nowrap shrink-0"
              >
                Grafikda ko'rish
                <ArrowRight className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>

          {/* Model Accuracy Summary Strip (Clean 4-column unboxed stats) */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 rounded-xl border border-slate-200 bg-white px-6 py-4">
            <div>
              <div className="text-xs text-slate-500">Model aniqligi (R²)</div>
              <div className="mt-1 font-mono text-lg font-semibold text-slate-900 tabular-nums">
                {(model.r2 * 100).toFixed(1)}%
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">O'rtacha xatolik (MAE)</div>
              <div className="mt-1 font-mono text-lg font-semibold text-slate-900 tabular-nums">
                ±{formatUsd(model.mae)}
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">Kvadratik xato (RMSE)</div>
              <div className="mt-1 font-mono text-lg font-semibold text-slate-900 tabular-nums">
                {formatUsd(model.rmse)}
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">1 m² ta'sir vazni (β₁)</div>
              <div className="mt-1 font-mono text-lg font-semibold text-slate-900 tabular-nums">
                +{formatUsd(model.weights[1] ?? 0)}
              </div>
            </div>
          </div>

          {/* Location Comparison: Same house across all 5 zones */}
          <section className="rounded-xl border border-slate-200 bg-white p-6 space-y-4">
            <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
              <div>
                <h3 className="font-display text-base font-semibold text-slate-900">
                  Joylashuv bo'yicha narxlar taqqoslanishi
                </h3>
                <p className="text-xs text-slate-500 mt-0.5">
                  Aynan shu parametrli uy ({input.area} m², {input.rooms} xona) turli hududlarda qanchaga baholanishi
                </p>
              </div>
              <div className="flex items-center gap-4 text-xs text-slate-600 shrink-0">
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-xs bg-sky-600" />
                  Jihoz bilan
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-xs bg-slate-300" />
                  Jihozsiz
                </span>
              </div>
            </div>

            <div className="space-y-3 pt-1">
              {locationComparison.map((row) => {
                const loc = LOCATION_OPTIONS.find((l) => l.value === row.locationTier);
                const isCurrent = row.locationTier === input.locationTier;
                const furnishedPct = Math.max(8, (row.furnishedUsd / maxComparisonPrice) * 100);
                const unfurnishedPct = Math.max(6, (row.unfurnishedUsd / maxComparisonPrice) * 100);

                return (
                  <button
                    key={row.locationTier}
                    type="button"
                    onClick={() => updateField('locationTier', row.locationTier)}
                    className={`w-full text-left rounded-lg border p-3 transition-colors ${
                      isCurrent
                        ? 'border-sky-600 bg-sky-50/40'
                        : 'border-slate-100 hover:border-slate-200 hover:bg-slate-50/50'
                    }`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2 text-sm">
                      <span className="font-medium text-slate-900 inline-flex items-center gap-1.5">
                        {row.locationTier === 'markaz' || row.locationTier === 'orta_tuman' ? (
                          <Building2 className="h-3.5 w-3.5 text-slate-400" />
                        ) : (
                          <Home className="h-3.5 w-3.5 text-slate-400" />
                        )}
                        {loc?.label}
                        {isCurrent && (
                          <span className="text-xs font-normal text-sky-700">· Tanlangan</span>
                        )}
                      </span>
                      <div className="flex items-center gap-3 font-mono text-xs tabular-nums">
                        <span className="text-slate-500">
                          Jihozsiz: <strong className="text-slate-800">{formatUsd(row.unfurnishedUsd)}</strong>
                        </span>
                        <span className="text-sky-700 font-semibold">
                          Jihozli: {formatUsd(row.furnishedUsd)}
                        </span>
                      </div>
                    </div>

                    <div className="mt-2 space-y-1">
                      <div className="h-2 w-full rounded-full bg-slate-100 overflow-hidden">
                        <div
                          className="h-full rounded-full bg-sky-600 transition-all duration-200"
                          style={{ width: `${furnishedPct}%` }}
                        />
                      </div>
                      <div className="h-1.5 w-full rounded-full bg-slate-100 overflow-hidden">
                        <div
                          className="h-full rounded-full bg-slate-400 transition-all duration-200"
                          style={{ width: `${unfurnishedPct}%` }}
                        />
                      </div>
                    </div>
                  </button>
                );
              })}
            </div>
          </section>

          {/* Linear Regression Contribution Breakdown */}
          <section className="rounded-xl border border-slate-200 bg-white p-6 space-y-4">
            <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
              <div>
                <h3 className="font-display text-base font-semibold text-slate-900">
                  Chiziqli regressiya hisob-kitobi (omillar hissasi)
                </h3>
                <p className="text-xs text-slate-500 mt-0.5">
                  Har bir xususiyatning yakuniy narx shakllanishiga qo'shgan aniq hissasi (ŷ = β₀ + Σ βᵢxᵢ)
                </p>
              </div>

              <div className="flex items-center gap-1 rounded-lg bg-slate-100 p-1 shrink-0">
                <button
                  type="button"
                  onClick={() => setBreakdownMode('furnished')}
                  className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                    breakdownMode === 'furnished'
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  Jihozli hisob
                </button>
                <button
                  type="button"
                  onClick={() => setBreakdownMode('unfurnished')}
                  className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                    breakdownMode === 'unfurnished'
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  Jihozsiz hisob
                </button>
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-2 pr-3 font-medium">Omil (xᵢ)</th>
                    <th className="py-2 px-3 font-medium">Qiymati</th>
                    <th className="py-2 px-3 text-right font-medium">Koeffitsient (βᵢ)</th>
                    <th className="py-2 pl-3 text-right font-medium">Narxga ta'siri</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {visibleContributions.map((item) => {
                    const isPositive = item.contributionUsd >= 0;
                    return (
                      <tr key={item.key} className="hover:bg-slate-50/70">
                        <td className="py-2.5 pr-3 font-medium text-slate-800">{item.label}</td>
                        <td className="py-2.5 px-3 text-slate-600">{item.valueDisplay}</td>
                        <td className="py-2.5 px-3 text-right font-mono text-slate-500 tabular-nums">
                          {item.weight >= 0 ? '+' : ''}
                          {formatUsd(item.weight)}
                        </td>
                        <td
                          className={`py-2.5 pl-3 text-right font-mono font-semibold tabular-nums ${
                            item.key === 'intercept'
                              ? 'text-slate-700'
                              : isPositive
                                ? 'text-emerald-700'
                                : 'text-rose-700'
                          }`}
                        >
                          {item.contributionUsd >= 0 && item.key !== 'intercept' ? '+' : ''}
                          {formatUsd(item.contributionUsd)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
                <tfoot>
                  <tr className="border-t border-slate-200 bg-slate-50/80 font-semibold">
                    <td colSpan={3} className="py-3 pr-3 text-slate-900">
                      Yakuniy bashorat ({breakdownMode === 'furnished' ? 'Jihozlar bilan' : 'Jihozsiz'})
                    </td>
                    <td className="py-3 pl-3 text-right font-mono text-sm text-sky-700 tabular-nums">
                      {formatUsd(
                        breakdownMode === 'furnished'
                          ? prediction.furnishedUsd
                          : prediction.unfurnishedUsd
                      )}
                    </td>
                  </tr>
                </tfoot>
              </table>
            </div>

            <div className="flex justify-end">
              <button
                type="button"
                onClick={() => setShowZeroContributions((prev) => !prev)}
                className="text-xs font-medium text-slate-500 hover:text-slate-800 transition-colors"
              >
                {showZeroContributions
                  ? "Faqat faol omillarni ko'rsatish"
                  : "Barcha 16 ta model koeffitsientini ko'rsatish"}
              </button>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
};
