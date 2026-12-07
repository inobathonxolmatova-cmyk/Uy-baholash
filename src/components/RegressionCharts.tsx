import React, { useMemo, useState } from 'react';
import {
  HouseInput,
  HouseRecord,
  LOCATION_OPTIONS,
  LocationTier,
} from '../data/housingDataset';
import {
  FEATURE_SPECS,
  TrainedLinearModel,
  formatUsd,
  predictDual,
  predictSingle,
} from '../ml/linearRegression';

interface RegressionChartsProps {
  dataset: HouseRecord[];
  model: TrainedLinearModel;
  currentInput: Omit<HouseInput, 'furnished'>;
}

export const RegressionCharts: React.FC<RegressionChartsProps> = ({
  dataset,
  model,
  currentInput,
}) => {
  const [locationFilter, setLocationFilter] = useState<'all' | LocationTier>('all');
  const [hoveredId, setHoveredId] = useState<string | null>(null);

  const filteredRecords = useMemo(() => {
    if (locationFilter === 'all') return dataset;
    return dataset.filter((r) => r.locationTier === locationFilter);
  }, [dataset, locationFilter]);

  const currentPrediction = useMemo(
    () => predictDual(model, currentInput),
    [model, currentInput]
  );

  // Scatter plot dimensions
  const width = 760;
  const height = 400;
  const pad = { top: 24, right: 28, bottom: 48, left: 72 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const areas = dataset.map((d) => d.area).concat([currentInput.area]);
  const prices = dataset
    .map((d) => d.priceUsd)
    .concat([currentPrediction.furnishedUsd, currentPrediction.unfurnishedUsd]);

  const minArea = Math.max(20, Math.floor((Math.min(...areas) - 10) / 10) * 10);
  const maxArea = Math.ceil((Math.max(...areas) + 15) / 10) * 10;
  const minPrice = 0;
  const maxPrice = Math.ceil((Math.max(...prices) * 1.08) / 25000) * 25000;

  const xScale = (area: number) =>
    pad.left + ((area - minArea) / Math.max(1, maxArea - minArea)) * plotW;
  const yScale = (price: number) =>
    pad.top + plotH - ((price - minPrice) / Math.max(1, maxPrice - minPrice)) * plotH;

  // Regression lines for the active location (either filtered location or currentInput.locationTier)
  const lineContextInput: Omit<HouseInput, 'furnished'> = {
    ...currentInput,
    locationTier: locationFilter === 'all' ? currentInput.locationTier : locationFilter,
  };

  const lineStartArea = minArea;
  const lineEndArea = Math.min(maxArea, 210);

  const lineStartFurnished = predictSingle(model, {
    ...lineContextInput,
    area: lineStartArea,
    furnished: true,
  }).priceUsd;
  const lineEndFurnished = predictSingle(model, {
    ...lineContextInput,
    area: lineEndArea,
    furnished: true,
  }).priceUsd;

  const lineStartUnfurnished = predictSingle(model, {
    ...lineContextInput,
    area: lineStartArea,
    furnished: false,
  }).priceUsd;
  const lineEndUnfurnished = predictSingle(model, {
    ...lineContextInput,
    area: lineEndArea,
    furnished: false,
  }).priceUsd;

  const yTicks = 5;
  const xTicks = 5;

  const hoveredRecord = hoveredId ? dataset.find((r) => r.id === hoveredId) : null;
  const hoveredPred = hoveredId
    ? model.predictions.find((p) => p.id === hoveredId)
    : null;

  // Diagnostic plot (Actual vs Predicted)
  const diagW = 460;
  const diagH = 320;
  const diagPad = { top: 20, right: 20, bottom: 44, left: 68 };
  const diagPlotW = diagW - diagPad.left - diagPad.right;
  const diagPlotH = diagH - diagPad.top - diagPad.bottom;
  const diagMax = Math.ceil((Math.max(...prices) * 1.05) / 25000) * 25000;
  const dxScale = (v: number) => diagPad.left + (v / diagMax) * diagPlotW;
  const dyScale = (v: number) => diagPad.top + diagPlotH - (v / diagMax) * diagPlotH;

  // Sort feature weights excluding intercept for bar chart
  const weightItems = FEATURE_SPECS.slice(1)
    .map((spec, idx) => ({
      ...spec,
      weight: model.weights[idx + 1] ?? 0,
    }))
    .sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight));

  const maxAbsWeight = Math.max(...weightItems.map((w) => Math.abs(w.weight)), 1);

  const activeLineLocationLabel = LOCATION_OPTIONS.find(
    (l) => l.value === lineContextInput.locationTier
  )?.shortLabel;

  return (
    <div className="space-y-8">
      <div className="border-b border-slate-200 pb-5">
        <h1 className="font-display text-2xl sm:text-3xl font-semibold tracking-tight text-slate-900">
          Regressiya grafigi va model tahlili
        </h1>
        <p className="mt-1 text-sm text-slate-600">
          O'quv to'plamidagi uylar taqsimoti, jihozli va jihozsiz chiziqli regressiya chiziqlari hamda har bir omilning vazni.
        </p>
      </div>

      {/* Main Scatter + Dual Regression Lines */}
      <section className="rounded-xl border border-slate-200 bg-white p-6 space-y-5">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
          <div>
            <h2 className="font-display text-base font-semibold text-slate-900">
              Maydon (m²) va uy narxi ($) bog'liqligi
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Regressiya chiziqlari <strong className="text-slate-700">{activeLineLocationLabel}</strong> hududi uchun chizilgan · Nuqtaga kursorni olib boring
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => setLocationFilter('all')}
              className={`rounded-lg px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                locationFilter === 'all'
                  ? 'bg-slate-900 text-white'
                  : 'bg-slate-100 text-slate-600 hover:bg-slate-200'
              }`}
            >
              Barcha hududlar ({dataset.length})
            </button>
            {LOCATION_OPTIONS.map((loc) => (
              <button
                key={loc.value}
                type="button"
                onClick={() => setLocationFilter(loc.value)}
                className={`rounded-lg px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                  locationFilter === loc.value
                    ? 'bg-sky-600 text-white'
                    : 'bg-slate-100 text-slate-600 hover:bg-slate-200'
                }`}
              >
                {loc.shortLabel}
              </button>
            ))}
          </div>
        </div>

        {/* Legend */}
        <div className="flex flex-wrap items-center gap-x-6 gap-y-2 text-xs text-slate-600 border-b border-slate-100 pb-3">
          <span className="inline-flex items-center gap-2">
            <span className="h-3 w-3 rounded-full bg-sky-600 inline-block" />
            Haqiqiy uy (Jihoz bilan)
          </span>
          <span className="inline-flex items-center gap-2">
            <span className="h-3 w-3 rotate-45 border-2 border-slate-600 bg-white inline-block" />
            Haqiqiy uy (Jihozsiz)
          </span>
          <span className="inline-flex items-center gap-2">
            <span className="h-0.5 w-6 bg-sky-600 inline-block" />
            Regressiya chizig'i (Jihoz bilan)
          </span>
          <span className="inline-flex items-center gap-2">
            <span className="h-0.5 w-6 border-b-2 border-dashed border-emerald-600 inline-block" />
            Regressiya chizig'i (Jihozsiz)
          </span>
          <span className="inline-flex items-center gap-2 font-medium text-slate-900">
            <span className="h-3 w-3 rounded-full border-2 border-amber-600 bg-amber-400 inline-block" />
            Sizning joriy bashoratingiz
          </span>
        </div>

        <div className="relative overflow-x-auto">
          <svg
            viewBox={`0 0 ${width} ${height}`}
            className="w-full min-w-[600px] h-auto select-none"
            role="img"
            aria-label="Maydon va uy narxi regressiya grafigi"
          >
            {/* Horizontal grid & Y axis labels */}
            {Array.from({ length: yTicks + 1 }).map((_, idx) => {
              const val = (maxPrice / yTicks) * idx;
              const y = yScale(val);
              return (
                <g key={`y-${idx}`}>
                  <line
                    x1={pad.left}
                    y1={y}
                    x2={width - pad.right}
                    y2={y}
                    stroke="#e2e8f0"
                    strokeWidth={1}
                  />
                  <text
                    x={pad.left - 10}
                    y={y + 4}
                    textAnchor="end"
                    className="fill-slate-500 text-[11px] font-mono"
                  >
                    ${Math.round(val / 1000)}k
                  </text>
                </g>
              );
            })}

            {/* Vertical grid & X axis labels */}
            {Array.from({ length: xTicks + 1 }).map((_, idx) => {
              const val = minArea + ((maxArea - minArea) / xTicks) * idx;
              const x = xScale(val);
              return (
                <g key={`x-${idx}`}>
                  <line
                    x1={x}
                    y1={pad.top}
                    x2={x}
                    y2={height - pad.bottom}
                    stroke="#f1f5f9"
                    strokeWidth={1}
                  />
                  <text
                    x={x}
                    y={height - pad.bottom + 18}
                    textAnchor="middle"
                    className="fill-slate-500 text-[11px] font-mono"
                  >
                    {Math.round(val)} m²
                  </text>
                </g>
              );
            })}

            {/* Axis lines */}
            <line
              x1={pad.left}
              y1={height - pad.bottom}
              x2={width - pad.right}
              y2={height - pad.bottom}
              stroke="#94a3b8"
              strokeWidth={1.2}
            />
            <line
              x1={pad.left}
              y1={pad.top}
              x2={pad.left}
              y2={height - pad.bottom}
              stroke="#94a3b8"
              strokeWidth={1.2}
            />

            {/* Axis Titles */}
            <text
              x={pad.left + plotW / 2}
              y={height - 10}
              textAnchor="middle"
              className="fill-slate-600 text-xs font-medium"
            >
              Umumiy maydon (m²)
            </text>
            <text
              x={16}
              y={pad.top + plotH / 2}
              textAnchor="middle"
              transform={`rotate(-90 16 ${pad.top + plotH / 2})`}
              className="fill-slate-600 text-xs font-medium"
            >
              Narx (USD)
            </text>

            {/* Regression Line: Unfurnished (dashed emerald) */}
            <line
              x1={xScale(lineStartArea)}
              y1={yScale(Math.max(0, lineStartUnfurnished))}
              x2={xScale(lineEndArea)}
              y2={yScale(Math.min(maxPrice, lineEndUnfurnished))}
              stroke="#059669"
              strokeWidth={2.2}
              strokeDasharray="6 4"
            />

            {/* Regression Line: Furnished (solid sky) */}
            <line
              x1={xScale(lineStartArea)}
              y1={yScale(Math.max(0, lineStartFurnished))}
              x2={xScale(lineEndArea)}
              y2={yScale(Math.min(maxPrice, lineEndFurnished))}
              stroke="#0284c7"
              strokeWidth={2.5}
            />

            {/* Dataset Points */}
            {filteredRecords.map((rec) => {
              const cx = xScale(rec.area);
              const cy = yScale(rec.priceUsd);
              const isHovered = hoveredId === rec.id;

              if (rec.furnished) {
                return (
                  <circle
                    key={rec.id}
                    cx={cx}
                    cy={cy}
                    r={isHovered ? 7 : 5}
                    className="fill-sky-600/85 stroke-white cursor-pointer transition-all"
                    strokeWidth={1.5}
                    onMouseEnter={() => setHoveredId(rec.id)}
                    onMouseLeave={() => setHoveredId(null)}
                  />
                );
              }

              return (
                <rect
                  key={rec.id}
                  x={cx - (isHovered ? 5.5 : 4)}
                  y={cy - (isHovered ? 5.5 : 4)}
                  width={isHovered ? 11 : 8}
                  height={isHovered ? 11 : 8}
                  transform={`rotate(45 ${cx} ${cy})`}
                  className="fill-white stroke-slate-700 cursor-pointer transition-all"
                  strokeWidth={1.8}
                  onMouseEnter={() => setHoveredId(rec.id)}
                  onMouseLeave={() => setHoveredId(null)}
                />
              );
            })}

            {/* Current User Prediction Pair (Furnished & Unfurnished connected) */}
            <line
              x1={xScale(currentInput.area)}
              y1={yScale(currentPrediction.furnishedUsd)}
              x2={xScale(currentInput.area)}
              y2={yScale(currentPrediction.unfurnishedUsd)}
              stroke="#d97706"
              strokeWidth={2}
              strokeDasharray="3 3"
            />
            <circle
              cx={xScale(currentInput.area)}
              cy={yScale(currentPrediction.furnishedUsd)}
              r={7}
              fill="#f59e0b"
              stroke="#78350f"
              strokeWidth={2}
            />
            <circle
              cx={xScale(currentInput.area)}
              cy={yScale(currentPrediction.unfurnishedUsd)}
              r={6}
              fill="#ffffff"
              stroke="#d97706"
              strokeWidth={2.2}
            />
          </svg>

          {/* Hover Inspection Strip */}
          <div className="mt-3 min-h-[44px] rounded-lg border border-slate-200 bg-slate-50 px-4 py-2.5 flex flex-wrap items-center justify-between gap-3 text-xs">
            {hoveredRecord && hoveredPred ? (
              <>
                <div className="flex flex-wrap items-center gap-2 text-slate-700">
                  <span className="font-semibold text-slate-900">{hoveredRecord.title}</span>
                  <span aria-hidden="true">·</span>
                  <span>{hoveredRecord.districtLabel}</span>
                  <span aria-hidden="true">·</span>
                  <span className="tabular-nums">{hoveredRecord.area} m²</span>
                  <span aria-hidden="true">·</span>
                  <span>{hoveredRecord.furnished ? 'Jihoz bilan' : 'Jihozsiz'}</span>
                </div>
                <div className="flex items-center gap-4 font-mono tabular-nums">
                  <span>
                    Haqiqiy: <strong className="text-slate-900">{formatUsd(hoveredRecord.priceUsd)}</strong>
                  </span>
                  <span>
                    Model bashorati:{' '}
                    <strong className="text-sky-700">{formatUsd(hoveredPred.predicted)}</strong>
                  </span>
                </div>
              </>
            ) : (
              <div className="flex flex-wrap items-center justify-between w-full gap-2 text-slate-500">
                <span>
                  Grafikdagi ixtiyoriy nuqta ustiga kursorni olib borsangiz, uyning haqiqiy va regressiya bashorati ko'rinadi.
                </span>
                <span className="font-mono text-slate-700 tabular-nums">
                  Joriy uy ({currentInput.area} m²): Jihozli {formatUsd(currentPrediction.furnishedUsd)} / Jihozsiz {formatUsd(currentPrediction.unfurnishedUsd)}
                </span>
              </div>
            )}
          </div>
        </div>
      </section>

      {/* Bottom 2-column row: Feature Weights + Actual vs Predicted */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        {/* Feature Weights Horizontal Bar Chart */}
        <section className="lg:col-span-7 rounded-xl border border-slate-200 bg-white p-6 space-y-4">
          <div>
            <h2 className="font-display text-base font-semibold text-slate-900">
              Regressiya koeffitsientlari (βᵢ) va omillar ta'siri
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Har bir parametrning uy narxiga qo'shadigan musbat yoki manfiy qiymati
            </p>
          </div>

          <div className="space-y-2.5 pt-1">
            {weightItems.map((item) => {
              const isPos = item.weight >= 0;
              const widthPct = Math.max(3, (Math.abs(item.weight) / maxAbsWeight) * 100);
              return (
                <div key={item.key} className="space-y-1">
                  <div className="flex items-center justify-between text-xs gap-2">
                    <span className="font-medium text-slate-800 truncate">{item.label}</span>
                    <span
                      className={`font-mono font-semibold tabular-nums shrink-0 ${
                        isPos ? 'text-sky-700' : 'text-rose-700'
                      }`}
                    >
                      {isPos ? '+' : ''}
                      {formatUsd(item.weight)}
                    </span>
                  </div>
                  <div className="h-2 w-full rounded-full bg-slate-100 overflow-hidden">
                    <div
                      className={`h-full rounded-full transition-all duration-200 ${
                        isPos ? 'bg-sky-600' : 'bg-rose-500'
                      }`}
                      style={{ width: `${widthPct}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </section>

        {/* Actual vs Predicted Scatter */}
        <section className="lg:col-span-5 rounded-xl border border-slate-200 bg-white p-6 space-y-4">
          <div>
            <h2 className="font-display text-base font-semibold text-slate-900">
              Haqiqiy va bashorat narxlari (R² = {(model.r2 * 100).toFixed(1)}%)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Nuqtalar diagonal chiziqqa qanchalik yaqin bo'lsa, model shunchalik aniq ishlaydi
            </p>
          </div>

          <svg
            viewBox={`0 0 ${diagW} ${diagH}`}
            className="w-full h-auto select-none"
            role="img"
            aria-label="Haqiqiy va bashorat narxlar mosligi grafigi"
          >
            {[0, 0.25, 0.5, 0.75, 1].map((t, i) => {
              const val = diagMax * t;
              return (
                <g key={i}>
                  <line
                    x1={diagPad.left}
                    y1={dyScale(val)}
                    x2={diagW - diagPad.right}
                    y2={dyScale(val)}
                    stroke="#f1f5f9"
                  />
                  <text
                    x={diagPad.left - 8}
                    y={dyScale(val) + 4}
                    textAnchor="end"
                    className="fill-slate-500 text-[10px] font-mono"
                  >
                    ${Math.round(val / 1000)}k
                  </text>
                  <text
                    x={dxScale(val)}
                    y={diagH - diagPad.bottom + 16}
                    textAnchor="middle"
                    className="fill-slate-500 text-[10px] font-mono"
                  >
                    ${Math.round(val / 1000)}k
                  </text>
                </g>
              );
            })}

            {/* Axes */}
            <line
              x1={diagPad.left}
              y1={diagH - diagPad.bottom}
              x2={diagW - diagPad.right}
              y2={diagH - diagPad.bottom}
              stroke="#94a3b8"
            />
            <line
              x1={diagPad.left}
              y1={diagPad.top}
              x2={diagPad.left}
              y2={diagH - diagPad.bottom}
              stroke="#94a3b8"
            />

            {/* Ideal y = x diagonal */}
            <line
              x1={dxScale(0)}
              y1={dyScale(0)}
              x2={dxScale(diagMax)}
              y2={dyScale(diagMax)}
              stroke="#0f172a"
              strokeWidth={1.5}
              strokeDasharray="5 4"
            />

            {model.predictions.map((p) => (
              <circle
                key={p.id}
                cx={dxScale(p.actual)}
                cy={dyScale(Math.max(0, p.predicted))}
                r={4}
                className="fill-sky-600/75 stroke-white"
                strokeWidth={1}
              />
            ))}

            <text
              x={diagPad.left + diagPlotW / 2}
              y={diagH - 8}
              textAnchor="middle"
              className="fill-slate-600 text-[11px] font-medium"
            >
              Haqiqiy narx (USD)
            </text>
            <text
              x={14}
              y={diagPad.top + diagPlotH / 2}
              textAnchor="middle"
              transform={`rotate(-90 14 ${diagPad.top + diagPlotH / 2})`}
              className="fill-slate-600 text-[11px] font-medium"
            >
              Bashorat (USD)
            </text>
          </svg>

          <div className="grid grid-cols-3 gap-3 border-t border-slate-100 pt-3 text-xs tabular-nums">
            <div>
              <div className="text-slate-500">Adjusted R²</div>
              <div className="font-mono font-semibold text-slate-900">
                {(model.adjustedR2 * 100).toFixed(1)}%
              </div>
            </div>
            <div>
              <div className="text-slate-500">MAE</div>
              <div className="font-mono font-semibold text-slate-900">
                {formatUsd(model.mae)}
              </div>
            </div>
            <div>
              <div className="text-slate-500">RMSE</div>
              <div className="font-mono font-semibold text-slate-900">
                {formatUsd(model.rmse)}
              </div>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
};
